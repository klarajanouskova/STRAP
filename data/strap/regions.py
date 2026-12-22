"""Turning STRAP records into region/text training pairs.

A STRAP record is not a training sample: it is an inventory of every object in
an image, at every naming granularity, with alternatives the annotator
considered. Deciding *which* of those become (box, text) pairs is a recipe, and
this module is the one used for the paper's checkpoints.

The recipe in one paragraph
---------------------------

Filter out objects that carry no usable pixels (occluded, degenerate
boxes), keep at most **6 regions per image** — a *random* 6 at train time so
that over epochs the model also sees the small and background objects, the
*most salient* 6 at eval time so the metric is stable. Caption each region by
drawing uniformly between three registers: the templated basic label ("a photo
of dog"), the finest name in its hierarchy ("a photo of golden retriever"), and
the annotator's free-text description ("a large brown dog on the left"); these
are the three ways a region gets queried at test time, so the model should see
all three. Finally, add up to **2 hard negatives** per region from its
``confusable_with`` classes — rendered in the *same register* as the positive,
so the negative differs only in class and not in surface form — and drop any
that collide with a true label of some region in the batch.

Everything is pure Python (``random`` only), so a sampler is cheap to run
inside a dataloader worker and easy to read end to end.

Every default in :class:`RegionSampler` is the value used for the paper's
stage-1/stage-2 runs; :meth:`RegionSampler.for_eval` returns the deterministic
counterpart.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, replace

from strap.schema import StrapObject, StrapRecord

#: How the ``max_regions_per_image`` cap picks survivors.
#:
#: ``"random"``   — a uniform subset of the objects that passed filtering. The
#:                  train-time augmentation: an image with 20 objects shows a
#:                  different 6 every epoch, so low-salience and small objects
#:                  contribute too, instead of only the same top-6 forever.
#: ``"salience"`` — the highest-salience objects (ties broken by ``id``).
#:                  Deterministic, so it is what eval uses.
SELECTIONS = ("random", "salience")

#: How a region's caption is worded.
#:
#: ``"template"``    — the basic label through :attr:`RegionSampler.template`,
#:                     e.g. ``"a photo of dog"``. The short class-name query.
#: ``"finest"``      — the last rung of :meth:`StrapObject.label_ladder`
#:                     through the same template, e.g. ``"a photo of golden
#:                     retriever"``. Degrades to the basic label when the object
#:                     has no finer hierarchy.
#: ``"brief"``       — ``brief_description`` verbatim, e.g. ``"a large brown dog
#:                     on the left"``. Free text, no template.
#: ``"random_form"`` — a uniform draw between the three above, per region. The
#:                     train-time default: it varies the *register*, not just
#:                     the granularity, so the same region is seen described in
#:                     each of the ways it will later be queried.
REGISTERS = ("template", "finest", "brief")
TEXT_SOURCES = REGISTERS + ("random_form",)

#: What ``"random_form"`` (the one text source with a per-region draw) collapses
#: to at eval time. ``"brief"`` is the one
#: member of the trio that needs no template and no hierarchy, so it renders
#: identically for every object.
EVAL_TEXT_SOURCE = "brief"


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _clean(label: str) -> str:
    """Normalise a label's surface form: ``"german_shepherd"`` → ``"german shepherd"``.

    Applied to positives and hard negatives alike, so the two can never differ
    by spelling convention alone — which would make the "hard" negative trivial
    to tell apart for the wrong reason.
    """
    return re.sub(r"\s+", " ", (label or "").replace("_", " ")).strip()


def _dedup_key(text: str) -> str:
    """Collision key for captions: casing- and underscore-insensitive."""
    return re.sub(r"\s+", " ", text.replace("_", " ")).strip().lower()


def _swap_label(text: str, old: str, new: str) -> tuple[str, int]:
    """Replace whole-word ``old`` with ``new`` in ``text`` (case-insensitive).

    Used to build a ``"brief"``-register hard negative: same free-text
    description, with a confusable class in place of the basic label. Returns
    ``(text, number of replacements)``; zero means ``old`` does not occur in
    ``text`` and there is no negative to build.

    ``new`` may repeat the word right next to the replaced label: "drum kit" in
    place of "kit" in "the drum kit" would give "the drum drum kit", and "oven"
    in place of "microwave" in "the microwave oven" would give "the oven oven".
    Only that seam is de-duplicated ("the drum kit", "the oven"); repeated words
    elsewhere in the text ("Duran Duran") are left alone.
    """
    words = new.split()
    pieces: list[str] = []
    pos = 0
    count = 0
    for match in re.finditer(rf"\b{re.escape(old)}\b", text, flags=re.IGNORECASE):
        start, end = match.span()
        out = list(words)
        before = re.search(r"(\w+)(\s+)$", text[pos:start])
        after = re.match(r"(\s+)(\w+)", text[end:])
        if out and before and out[0].lower() == before.group(1).lower():
            out = out[1:]
        if out and after and out[-1].lower() == after.group(2).lower():
            out = out[:-1]
        if not out:
            # The new label is already spelled out next to the old one: remove the
            # old word together with one of the spaces around it.
            if after:
                end += len(after.group(1))
            elif before:
                start -= len(before.group(2))
        pieces += [text[pos:start], " ".join(out)]
        pos = end
        count += 1
    pieces.append(text[pos:])
    return "".join(pieces), count


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Region:
    """One (box, text) training pair, plus the provenance to trace it back."""

    #: :attr:`StrapRecord.key` of the image this region came from.
    image_key: str
    #: Index of that image within the batch passed to :meth:`RegionSampler.sample`.
    image_index: int
    object_id: int
    #: Normalised ``(x0, y0, x1, y1)``; multiply by the image size for pixels.
    box: tuple[float, float, float, float]
    #: The rendered caption — this is the text the model is trained against.
    text: str
    #: Which of :data:`REGISTERS` produced :attr:`text`.
    register: str
    basic_label: str
    salience: float


@dataclass(frozen=True, slots=True)
class RegionBatch:
    """The regions of a batch of images, with the batch's shared negative pool.

    Several regions often share a caption — two musicians are both "a photo of
    musician", and across a batch "a photo of person" repeats constantly. Treating
    every other region's caption as a negative would then push a region away from
    its own, correct caption. So encode :attr:`unique_texts` (each caption once)
    plus :attr:`hard_negative_texts`; the similarity matrix is ``(R, U + H)`` and
    region ``i``'s positive is column :attr:`text_index` ``[i]``. For a loss over
    all ``R`` captions instead, :meth:`positive_mask` marks the duplicates.

    Only identical captions (up to case and spacing) are merged. Different
    captions of the same kind of thing, e.g. "a photo of microphone" and "A
    microphone on a stand." in two registers, remain negatives of each other.
    """

    regions: tuple[Region, ...] = ()
    #: Extra text columns that are negatives for *every* region in the batch.
    #: Empty at eval time.
    hard_negative_texts: tuple[str, ...] = ()

    def __iter__(self):
        return iter(self.regions)

    def __len__(self) -> int:
        return len(self.regions)

    @property
    def texts(self) -> tuple[str, ...]:
        """Positive captions, aligned with :attr:`regions`; may contain duplicates."""
        return tuple(r.text for r in self.regions)

    @property
    def unique_texts(self) -> tuple[str, ...]:
        """Each distinct positive caption once, in order of first appearance."""
        first: dict[str, str] = {}
        for r in self.regions:
            first.setdefault(_dedup_key(r.text), r.text)
        return tuple(first.values())

    @property
    def text_index(self) -> tuple[int, ...]:
        """Per region, the index of its caption in :attr:`unique_texts`."""
        column: dict[str, int] = {}
        return tuple(column.setdefault(_dedup_key(r.text), len(column)) for r in self.regions)

    def positive_mask(self) -> tuple[tuple[bool, ...], ...]:
        """``R x R``: ``[i][j]`` is True when regions ``i`` and ``j`` share a caption.

        The diagonal is always True. For a loss over the ``R`` columns of
        :attr:`texts`, every True entry is a positive, not a negative.
        """
        index = self.text_index
        return tuple(tuple(a == b for b in index) for a in index)

    @property
    def boxes(self) -> tuple[tuple[float, float, float, float], ...]:
        """Normalised boxes, aligned with :attr:`regions`."""
        return tuple(r.box for r in self.regions)


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RegionSampler:
    """The paper's region-sampling recipe. Defaults are the training values.

    Call it on a list of records to get a :class:`RegionBatch`::

        sampler = RegionSampler()                  # train
        batch = sampler.sample(records, rng=random.Random(0))

        eval_sampler = RegionSampler.for_eval()    # deterministic
    """

    # --- which objects survive ---
    #: Drop objects below this salience. ``0.0`` keeps everything, including
    #: background objects — deliberate: they are real regions with real labels,
    #: and dropping them biases the model toward big foreground things.
    min_salience: float = 0.0
    #: Drop boxes whose normalised area is below this. Filters out degenerate
    #: and sub-patch boxes that would map to one or zero vision patches.
    min_box_area: float = 0.005
    #: Drop objects whose ``visibility`` is ``"occluded"`` — the lowest level of
    #: the annotator's visibility scale, so there are few pixels to learn from.
    #: Rare in the release (16 of ~10.35M objects).
    drop_occluded: bool = True

    # --- how many ---
    #: At most this many regions per image. 6 for the paper's runs.
    max_regions_per_image: int = 6
    #: One of :data:`SELECTIONS`. ``"random"`` at train, ``"salience"`` at eval.
    selection: str = "random"

    # --- how they are worded ---
    #: One of :data:`TEXT_SOURCES`.
    text_source: str = "random_form"
    #: ``str.format`` template for the label-based registers.
    template: str = "a photo of {basic_label}"
    #: Used when a register renders to an empty string.
    fallback: str = "an object"
    #: Captions longer than this are truncated.
    max_chars: int = 200

    # --- negatives ---
    #: Add ``confusable_with`` classes as extra negative-only text columns.
    #: A train-time augmentation: it enriches the negative pool with genuinely
    #: confusable classes, which is what a bigger batch would buy you, without
    #: more images. Off at eval, so the metric stays a clean (R, U) matrix.
    hard_negatives: bool = True
    #: At most this many per region. 2 for the paper's runs.
    max_hard_negatives_per_region: int = 2

    def __post_init__(self) -> None:
        if self.selection not in SELECTIONS:
            raise ValueError(f"selection {self.selection!r} not in {SELECTIONS}")
        if self.text_source not in TEXT_SOURCES:
            raise ValueError(f"text_source {self.text_source!r} not in {TEXT_SOURCES}")

    @classmethod
    def for_eval(cls, **overrides) -> RegionSampler:
        """The deterministic counterpart: same filters, no stochastic knobs.

        Two runs over the same records produce byte-identical batches, so a
        validation metric moves only when the model does. Concretely: the
        ``"salience"`` top-K instead of a random subset, a pinned caption
        register instead of a per-region draw, and no hard negatives.

        Any other setting can be passed through and is kept. Passing one that
        contradicts the above — ``selection="random"``, ``hard_negatives=True``
        or ``text_source="random_form"`` — raises
        ``ValueError`` instead of being silently replaced; build a
        :class:`RegionSampler` directly if you want those.
        """
        conflicts = []
        if overrides.get("selection", "salience") != "salience":
            conflicts.append(f"selection={overrides['selection']!r} (eval always uses 'salience')")
        if overrides.get("hard_negatives", False):
            conflicts.append("hard_negatives=True (eval uses none)")
        if overrides.get("text_source") == "random_form":
            conflicts.append(f"text_source={overrides['text_source']!r} (eval needs a fixed "
                             f"register, e.g. {EVAL_TEXT_SOURCE!r})")
        if conflicts:
            raise ValueError(
                "RegionSampler.for_eval() is deterministic and cannot take "
                + "; ".join(conflicts)
                + ". Use RegionSampler(...) directly for a sampler with these settings."
            )
        base = cls(**overrides)
        return replace(
            base,
            selection="salience",
            text_source=(
                EVAL_TEXT_SOURCE
                if base.text_source == "random_form"
                else base.text_source
            ),
            hard_negatives=False,
        )

    # ----- filtering -----

    def keeps(self, obj: StrapObject) -> bool:
        """Whether this object is eligible to become a region."""
        if obj.salience < self.min_salience:
            return False
        if self.drop_occluded and obj.visibility == "occluded":
            return False
        if obj.box_area < self.min_box_area:
            return False
        return True

    def select(self, record: StrapRecord, rng: random.Random) -> list[StrapObject]:
        """Filtered objects, capped to :attr:`max_regions_per_image`."""
        kept = [o for o in record if self.keeps(o)]
        if len(kept) <= self.max_regions_per_image:
            return kept
        if self.selection == "random":
            return rng.sample(kept, self.max_regions_per_image)
        ranked = sorted(kept, key=lambda o: (-o.salience, o.id))
        return sorted(ranked[: self.max_regions_per_image], key=lambda o: o.id)

    # ----- captions -----

    def _render_template(self, label: str) -> str:
        """Put a bare label into the template's ``{basic_label}`` slot."""
        text = self.template.format(basic_label=_clean(label)).strip() or self.fallback
        return text[: self.max_chars].rstrip()

    def draw_register(self, rng: random.Random) -> str:
        """Resolve :attr:`text_source` to a concrete register for one region."""
        if self.text_source == "random_form":
            return rng.choice(REGISTERS)
        return self.text_source

    def caption(self, obj: StrapObject, register: str) -> str:
        """Render ``obj``'s caption in ``register``."""
        if register == "brief":
            return (obj.brief_description.strip() or self.fallback)[: self.max_chars].rstrip()
        ladder = obj.label_ladder()
        if not ladder:
            return self.fallback
        # "finest" takes the last rung, "template" the first (the basic label);
        # a single-rung ladder makes them the same string, which is correct.
        return self._render_template(ladder[-1] if register == "finest" else ladder[0])

    def negatives(self, obj: StrapObject, register: str) -> list[tuple[str, str]]:
        """``confusable_with`` classes rendered as hard negatives for ``obj``.

        Returns ``(class_label, rendered_text)`` pairs — the caller needs the
        bare class to check it against the batch's true labels, and the text to
        feed the model.

        Rendered in the positive's own register. For the two label registers
        that is the same template slot. For ``"brief"`` there is no template, so
        instead the object's own ``basic_label`` is swapped out of its own
        ``brief_description`` — "same description, confusable class". When the swap
        has nothing to work with, the negative is skipped rather than emitted in
        a different style, which would give the model a shortcut.
        """
        # Not every confusable class is wrong. The annotator sometimes lists a
        # correct, more specific label: the bundled record's trombone-playing
        # musician gets "trombonist", with the reason "a more specific and
        # accurate label". Such a negative is a false negative, and the
        # true-label filter in sample() does not catch it unless some region's
        # hierarchy contains that label. This is known and deliberately left as
        # is: it is the recipe the paper's checkpoints were trained with.
        out: list[tuple[str, str]] = []
        basic = _clean(obj.basic_label)
        for conf in obj.confusable_with[: self.max_hard_negatives_per_region]:
            label = _clean(conf.label)
            if not label:
                continue
            if register == "brief":
                brief = obj.brief_description.strip()
                if not brief or not basic:
                    continue
                swapped, n = _swap_label(brief, basic, label)
                if n == 0:
                    continue  # the basic label is not in the description: nothing to swap
                out.append((label, swapped[: self.max_chars].rstrip()))
            else:
                out.append((label, self._render_template(label)))
        return out

    # ----- the whole thing -----

    def sample(
        self, records: list[StrapRecord], rng: random.Random | None = None
    ) -> RegionBatch:
        """Sample a region batch from a batch of records.

        Args:
            records: the images in this batch.
            rng: seed the randomness explicitly. Required for reproducibility
                when :attr:`selection` is ``"random"`` or :attr:`text_source` is
                ``"random_form"``; in a dataloader, seed it per worker per epoch.
        """
        rng = rng or random.Random()
        regions: list[Region] = []
        # Every label a batch region is *truthfully* called, at any granularity —
        # not just the one rung that happened to get rendered. Only basic and
        # finer: coarser levels ("animal") are shared by unrelated siblings, so
        # matching on them would suppress exactly the dog-vs-cat negatives that
        # are worth having.
        true_labels: set[str] = set()
        candidates: list[tuple[str, str]] = []

        for image_index, record in enumerate(records):
            for obj in self.select(record, rng):
                register = self.draw_register(rng)
                regions.append(
                    Region(
                        image_key=record.key,
                        image_index=image_index,
                        object_id=obj.id,
                        box=obj.bounding_box,
                        text=self.caption(obj, register),
                        register=register,
                        basic_label=obj.basic_label,
                        salience=obj.salience,
                    )
                )
                true_labels.update(_dedup_key(lbl) for lbl in obj.label_ladder() if lbl)
                if self.hard_negatives:
                    candidates.extend(self.negatives(obj, register))

        # Drop a negative naming something a batch region genuinely IS. A region
        # captioned "a photo of labrador" is still truthfully a dog, so a "dog"
        # negative raised by some other region would be a false negative —
        # silently teaching the model that this dog is not a dog.
        positives = {_dedup_key(r.text) for r in regions}
        negatives: list[str] = []
        seen: set[str] = set()
        for label, text in candidates:
            key = _dedup_key(text)
            if _dedup_key(label) in true_labels or key in positives or key in seen:
                continue
            seen.add(key)
            negatives.append(text)

        return RegionBatch(regions=tuple(regions), hard_negative_texts=tuple(negatives))

    __call__ = sample
