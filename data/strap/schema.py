"""Typed view over one STRAP record.

The parquet columns are deeply nested dicts and lists; these frozen dataclasses
give them names, defaults for the many nullable fields, and a handful of
accessors the region sampler and the examples actually use.

One dataclass per node, mirroring the **parquet columns** — not the raw model
output. The two differ (see :attr:`StrapRecord.raw`):

===========================  =========================================
parquet column               field inside ``annotation_json``
===========================  =========================================
``anchor_point``             ``location.anchor_point``
``bounding_box``             ``location.bounding_box``
``confusable_with[].label``  ``confusable_with[].class``
``uncertain_items``          ``uncertain_or_ambiguous_items``
===========================  =========================================

Every collection is a tuple, so a parsed record is immutable and safe to share
across dataloader workers.

The numeric columns are float32 on disk and are normalised back to the decimal
the annotator emitted on the way in — see :func:`_f32`. Without that,
``salience >= 0.9`` matches nothing on an object scored 0.9.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterator

#: Salience at or above which the annotator fills in the "salient object" fields
#: (``hierarchy``, ``context_typicality``, ``confusable_with``). Below it those
#: are ``None`` / empty — the object is still a perfectly good region, it just
#: carries a basic label and a box.
SALIENT_THRESHOLD = 0.5


def _tuple(seq: Any) -> tuple:
    """``None``-tolerant tuple(): parquet writes an absent list as ``None``."""
    return tuple(seq) if seq else ()


def _f32(value: Any, default: float = 0.0) -> float:
    """Undo the float32 quantisation of a numeric parquet column.

    The numeric columns are stored as float32, so the ``0.9`` the annotator
    emitted comes back as ``0.8999999761581421`` — which is *below* the float64
    literal ``0.9``. Left alone, that turns every threshold comparison into a
    coin toss decided by which way the value happened to round:
    ``salience >= 0.9`` silently matches nothing, while ``>= 0.3`` matches fine
    because float32 rounds 0.3 *up*. Both are wrong for the same reason and only
    one of them looks it.

    A float32 carries about 7 significant decimal digits, so everything past the
    7th is quantisation noise rather than annotation. Re-reading the value at
    that width recovers the decimal that was actually written, and makes the
    parsed value compare equal to the literal a caller would write.
    """
    if value is None:
        return default
    return float(f"{float(value):.7g}")


# ---------------------------------------------------------------------------
# Leaf / small composite types
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class LabelConfidence:
    """One rung of the naming hierarchy, with the annotator's visual certainty."""
    label: str
    confidence: float


@dataclass(frozen=True, slots=True)
class Hierarchy:
    """Variable-depth naming ladder above and below ``basic_label``.

    ``coarser_levels`` runs basic → broadest ("dog" → mammal, animal);
    ``finer_levels`` runs basic → most specific ("dog" → Golden Retriever).
    Either may be empty. ``None`` on the object for low-salience objects.
    """
    coarser_levels: tuple[LabelConfidence, ...] = ()
    basic_confidence: float = 0.0
    finer_levels: tuple[LabelConfidence, ...] = ()
    confidence_note: str | None = None

    @classmethod
    def from_row(cls, d: dict | None) -> Hierarchy | None:
        if not d:
            return None
        return cls(
            coarser_levels=tuple(
                LabelConfidence(x["label"], _f32(x["confidence"]))
                for x in _tuple(d.get("coarser_levels"))
            ),
            basic_confidence=_f32(d.get("basic_confidence")),
            finer_levels=tuple(
                LabelConfidence(x["label"], _f32(x["confidence"]))
                for x in _tuple(d.get("finer_levels"))
            ),
            confidence_note=d.get("confidence_note"),
        )


@dataclass(frozen=True, slots=True)
class Rendition:
    """Set when the object *depicts* something rather than being the real thing.

    ``basic_label`` is then the physical medium ("sculpture") and ``depicts``
    the subject ("horse"). ``None`` for real objects, which is most of them.
    """
    medium: str
    depicts: str


@dataclass(frozen=True, slots=True)
class Confusable:
    """A class this object could be mistaken for, with the annotator's reasoning.

    Usually a different class (a trumpet's ``"cornet"``), but sometimes a correct,
    more specific label (a trombone-playing musician's ``"trombonist"``); the
    ``reason`` says which. The source of the hard negatives in
    :mod:`strap.regions`. Empty for low-salience objects. Named ``class`` in
    ``annotation_json``.
    """
    label: str
    reason: str


@dataclass(frozen=True, slots=True)
class ContextTypicality:
    """Whether the object sits in an expected setting. ``None`` when not salient."""
    is_typical_context: bool
    context_note: str | None = None


@dataclass(frozen=True, slots=True)
class Attributes:
    """Free-form visual attributes. Every field is optional and often empty."""
    colors: tuple[str, ...] = ()
    materials: tuple[str, ...] = ()
    pose_or_state: str | None = None
    size_cue: str | None = None
    expression: str | None = None
    markings: tuple[str, ...] = ()
    clothing: tuple[str, ...] = ()
    condition: str | None = None
    other: tuple[str, ...] = ()

    @classmethod
    def from_row(cls, d: dict | None) -> Attributes:
        d = d or {}
        return cls(
            colors=_tuple(d.get("colors")),
            materials=_tuple(d.get("materials")),
            pose_or_state=d.get("pose_or_state"),
            size_cue=d.get("size_cue"),
            expression=d.get("expression"),
            markings=_tuple(d.get("markings")),
            clothing=_tuple(d.get("clothing")),
            condition=d.get("condition"),
            other=_tuple(d.get("other")),
        )


@dataclass(frozen=True, slots=True)
class AssociatedItem:
    """Something worn/carried/mounted on the object — not a structural part.

    ``relation`` is one of ``worn_on``, ``carried_on``, ``carried_in_hand``,
    ``mounted_on``, ``attached_to``, ``tied_to``, ``held_by``. ``covers`` names
    the ``intrinsic_parts`` it hides. ``object_id`` points at another annotated
    object when the item was itself annotated (else ``None``).
    """
    item: str
    relation: str
    covers: tuple[str, ...] = ()
    object_id: int | None = None


@dataclass(frozen=True, slots=True)
class TextSpan:
    """Readable text in the image.

    Used for both ``object.text_on_object`` (where ``location`` holds the
    ``location_on_object`` value) and the image-level ``global_text``.
    ``legibility`` is ``clear`` | ``partial`` | ``uncertain``.
    """
    text: str
    location: str | None = None
    legibility: str = "uncertain"


@dataclass(frozen=True, slots=True)
class Direction:
    from_object_id: int | None = None
    to_object_id: int | None = None
    is_directional: bool = False


@dataclass(frozen=True, slots=True)
class Interaction:
    """A relation between annotated objects, e.g. ``kind="playing", ids=(1, 2)``."""
    object_ids: tuple[int, ...] = ()
    kind: str = ""
    direction: Direction = field(default_factory=Direction)
    note: str | None = None


@dataclass(frozen=True, slots=True)
class UncertainItem:
    """Something visible the annotator could not confidently name."""
    description: str
    possible_classes: tuple[str, ...] = ()
    reason: str | None = None


# ---------------------------------------------------------------------------
# Object
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class StrapObject:
    """One annotated object: a box, a name at several granularities, and context."""

    # --- identity ---
    id: int
    basic_label: str
    brief_description: str
    salience: float

    # --- geometry (normalised 0-1, origin top-left) ---
    bounding_box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    anchor_point: tuple[float, float] = (0.0, 0.0)
    bounding_description: str | None = None
    visibility: str = "fully_visible"

    # --- multiplicity / relations to other objects ---
    count: int = 1
    group_id: int | None = None
    occluded_by_id: int | None = None

    # --- salient-object fields (None / empty when salience < 0.5) ---
    hierarchy: Hierarchy | None = None
    confusable_with: tuple[Confusable, ...] = ()
    context_typicality: ContextTypicality | None = None

    # --- description ---
    rendition: Rendition | None = None
    intrinsic_parts: tuple[str, ...] = ()
    associated_items: tuple[AssociatedItem, ...] = ()
    attributes: Attributes = field(default_factory=Attributes)
    text_on_object: tuple[TextSpan, ...] = ()
    recognition_requires_text: bool = False
    recognition_requires_context: bool = False

    @classmethod
    def from_row(cls, d: dict) -> StrapObject:
        rend = d.get("rendition")
        ctx = d.get("context_typicality")
        return cls(
            id=d["id"],
            basic_label=d.get("basic_label") or "",
            brief_description=d.get("brief_description") or "",
            salience=_f32(d.get("salience")),
            bounding_box=tuple(_f32(v) for v in (d.get("bounding_box") or (0.0,) * 4)),
            anchor_point=tuple(_f32(v) for v in (d.get("anchor_point") or (0.0, 0.0))),
            bounding_description=d.get("bounding_description"),
            visibility=d.get("visibility") or "fully_visible",
            count=d.get("count") or 1,
            group_id=d.get("group_id"),
            occluded_by_id=d.get("occluded_by_id"),
            hierarchy=Hierarchy.from_row(d.get("hierarchy")),
            confusable_with=tuple(
                Confusable(c["label"], c.get("reason") or "") for c in _tuple(d.get("confusable_with"))
            ),
            context_typicality=(
                ContextTypicality(ctx["is_typical_context"], ctx.get("context_note")) if ctx else None
            ),
            rendition=Rendition(rend["medium"], rend["depicts"]) if rend else None,
            intrinsic_parts=_tuple(d.get("intrinsic_parts")),
            associated_items=tuple(
                AssociatedItem(a["item"], a["relation"], _tuple(a.get("covers")), a.get("object_id"))
                for a in _tuple(d.get("associated_items"))
            ),
            attributes=Attributes.from_row(d.get("attributes")),
            text_on_object=tuple(
                TextSpan(t["text"], t.get("location_on_object"), t.get("legibility") or "uncertain")
                for t in _tuple(d.get("text_on_object"))
            ),
            recognition_requires_text=bool(d.get("recognition_requires_text")),
            recognition_requires_context=bool(d.get("recognition_requires_context")),
        )

    # ----- convenience -----

    @property
    def is_salient(self) -> bool:
        """True when ``salience >= 0.5`` — i.e. the hierarchy fields are filled in."""
        return self.salience >= SALIENT_THRESHOLD

    def label_ladder(self) -> tuple[str, ...]:
        """``basic_label`` then the finer levels, coarse → fine.

        The granularity ladder the region sampler draws captions from: index 0
        is always the basic label, index -1 the finest name available. Returns
        just ``(basic_label,)`` when there is no finer hierarchy.
        """
        levels = [self.basic_label.strip()] if self.basic_label.strip() else []
        if self.hierarchy is not None:
            levels += [lbl for lc in self.hierarchy.finer_levels if (lbl := lc.label.strip())]
        return tuple(levels)

    def all_labels(self) -> tuple[str, ...]:
        """Every name for this object, broadest → finest (coarser + basic + finer)."""
        if self.hierarchy is None:
            return self.label_ladder()
        coarser = tuple(lc.label for lc in reversed(self.hierarchy.coarser_levels))
        return coarser + self.label_ladder()

    def anchor_pixels(self, image_w: int, image_h: int) -> tuple[int, int]:
        """``anchor_point`` in pixel coordinates ``(x, y)``, rounded."""
        x, y = self.anchor_point
        return round(x * image_w), round(y * image_h)

    @property
    def box_area(self) -> float:
        """Normalised box area in ``[0, 1]`` — the ``min_box_area`` filter's input."""
        x0, y0, x1, y1 = self.bounding_box
        return max(0.0, x1 - x0) * max(0.0, y1 - y0)


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class StrapRecord:
    """One image's annotation. Iterating a record iterates its objects."""

    # --- image identity: which of these is set depends on the config ---
    #: ``cc3m`` only — 0-based row index into the Conceptual Captions
    #: ``Train_GCC-training.tsv`` (3,318,333 rows). The portable CC3M join key.
    tsv_index: int | None = None
    #: ``cc3m`` only — the image's key inside the authors' own webdataset build.
    #: Kept for provenance; a fresh download will not reproduce it, so join on
    #: :attr:`url` or :attr:`tsv_index` instead.
    cc3m_wds_key: str | None = None
    #: ``datacomp`` only — 32-char DataComp-1B sample uid.
    uid: str | None = None
    #: Position of this row in its config's ``train`` split, set by
    #: :func:`~strap.load.iter_records`. It is what :func:`~strap.images.image_path`
    #: needs, and unlike a position in your own list it survives skipping,
    #: filtering and shuffling. ``None`` when unknown, e.g. a record built from a
    #: raw row with :meth:`from_row` alone.
    row_index: int | None = field(default=None, compare=False)

    url: str = ""
    original_caption: str = ""
    width: int = 0
    height: int = 0

    # --- scene level ---
    image_summary: str | None = None
    scene_context: str | None = None
    objects: tuple[StrapObject, ...] = ()
    interactions: tuple[Interaction, ...] = ()
    global_text: tuple[TextSpan, ...] = ()
    uncertain_items: tuple[UncertainItem, ...] = ()

    #: The verbatim annotator output, as the JSON string stored in the dataset.
    #: Parsed on demand by :attr:`raw`.
    annotation_json: str = field(default="", repr=False, compare=False)

    _by_id: dict[int, StrapObject] = field(init=False, repr=False, compare=False)
    _raw: dict | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_id", {o.id: o for o in self.objects})

    @classmethod
    def from_row(cls, row: dict, row_index: int | None = None) -> StrapRecord:
        """Build a record from one raw dataset row (a plain dict from ``datasets``).

        Pass ``row_index``, the row's position in the split, if you know it; the
        raw row does not carry it. :func:`~strap.load.iter_records` does this.
        """
        raw = row.get("annotation_json")
        return cls(
            tsv_index=row.get("tsv_index"),
            cc3m_wds_key=row.get("cc3m_wds_key"),
            uid=row.get("uid"),
            row_index=row_index,
            url=row.get("url") or "",
            original_caption=row.get("original_caption") or "",
            width=row.get("width") or 0,
            height=row.get("height") or 0,
            image_summary=row.get("image_summary"),
            scene_context=row.get("scene_context"),
            objects=tuple(StrapObject.from_row(o) for o in _tuple(row.get("objects"))),
            interactions=tuple(
                Interaction(
                    object_ids=_tuple(i.get("object_ids")),
                    kind=i.get("kind") or "",
                    direction=Direction(**(i.get("direction") or {})),
                    note=i.get("note"),
                )
                for i in _tuple(row.get("interactions"))
            ),
            global_text=tuple(
                TextSpan(t["text"], t.get("location"), t.get("legibility") or "uncertain")
                for t in _tuple(row.get("global_text"))
            ),
            uncertain_items=tuple(
                UncertainItem(u["description"], _tuple(u.get("possible_classes")), u.get("reason"))
                for u in _tuple(row.get("uncertain_items"))
            ),
            annotation_json=raw or "",
        )

    @property
    def raw(self) -> dict:
        """The verbatim annotator output, parsed. Escape hatch only; prefer the typed fields.

        Field names differ from the columns above — see the module docstring.
        Parsed on first access and then cached: parsing it for every record
        would roughly double both :meth:`from_row`'s time and a record's memory,
        for a field most code never reads.
        """
        if self._raw is None:
            object.__setattr__(self, "_raw",
                               json.loads(self.annotation_json) if self.annotation_json else {})
        return self._raw

    # ----- identity -----

    @property
    def key(self) -> str:
        """A stable id for this image: the DataComp ``uid``, or the CC3M ``tsv_index``.

        Deliberately not ``cc3m_wds_key`` — that one is only meaningful inside
        the authors' own webdataset build.
        """
        return self.uid or str(self.tsv_index)

    @property
    def image_size(self) -> tuple[int, int]:
        """``(width, height)`` of the original image, in pixels."""
        return self.width, self.height

    # ----- objects -----

    def __iter__(self) -> Iterator[StrapObject]:
        return iter(self.objects)

    def __len__(self) -> int:
        return len(self.objects)

    def get(self, object_id: int) -> StrapObject:
        """The object with this ``id``; raises ``KeyError`` if there is none."""
        try:
            return self._by_id[object_id]
        except KeyError:
            raise KeyError(
                f"object_id {object_id} not in record {self.key} (ids: {sorted(self._by_id)})"
            ) from None

    def find(self, object_id: int) -> StrapObject | None:
        """Soft :meth:`get` — ``None`` instead of raising."""
        return self._by_id.get(object_id)

    def salient(self, threshold: float = SALIENT_THRESHOLD) -> tuple[StrapObject, ...]:
        """Objects with ``salience >= threshold`` (default 0.5, the schema's own cut).

        ``threshold`` compares against the annotator's own decimal, so
        ``salient(0.9)`` returns the objects scored 0.9 — see :func:`_f32` for
        why that needs saying.
        """
        return tuple(o for o in self.objects if o.salience >= threshold)

    def boxes_xyxy(self) -> dict[int, tuple[float, float, float, float]]:
        """``object_id`` → normalised box. For pixels use :func:`strap.box_to_pixels`."""
        return {o.id: o.bounding_box for o in self.objects}

    def interactions_of(self, object_id: int) -> tuple[Interaction, ...]:
        """Every interaction this object takes part in."""
        return tuple(i for i in self.interactions if object_id in i.object_ids)
