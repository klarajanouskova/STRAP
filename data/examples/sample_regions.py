#!/usr/bin/env python3
"""Turn records into region/text pairs, and show how train mode differs from eval.

Runs the same records through :class:`strap.RegionSampler` twice — once with the
training recipe, once with :meth:`~strap.RegionSampler.for_eval` — and prints
both region sets, so the three augmentations (which boxes, how each is worded,
what negatives come along) are visible side by side.

    python examples/sample_regions.py               # bundled sample record
    python examples/sample_regions.py --seed 7      # a different draw: same image,
                                                    # different boxes and wordings
    python examples/sample_regions.py --config cc3m --limit 4
"""
from __future__ import annotations

import argparse
import random

from _shared import add_source_args, load_records, rule

from strap.regions import RegionBatch, RegionSampler
from strap.schema import StrapRecord


def show_candidates(records: list[StrapRecord], sampler: RegionSampler) -> None:
    rule("WHAT THE FILTERS SEE")
    print(
        f"Filters: salience >= {sampler.min_salience}, normalised box area >= "
        f"{sampler.min_box_area},\n"
        f"drop occluded = {sampler.drop_occluded}. Then at most "
        f"{sampler.max_regions_per_image} per image.\n"
    )
    for record in records:
        print(f"{record.key}  ({len(record)} objects, keeping "
              f"{sum(1 for o in record if sampler.keeps(o))})")
        for obj in record:
            mark = "keep" if sampler.keeps(obj) else "DROP"
            ladder = " -> ".join(obj.label_ladder())
            confusable = ", ".join(c.label for c in obj.confusable_with) or "-"
            print(
                f"  [{mark}] id={obj.id:<3} sal={obj.salience:.2f} "
                f"area={obj.box_area:.4f} {obj.visibility:<18} "
                f"{ladder:<28} confusable: {confusable}"
            )


def show_batch(title: str, batch: RegionBatch, sampler: RegionSampler) -> None:
    rule(title)
    print(
        f"selection={sampler.selection}   text_source={sampler.text_source}   "
        f"hard_negatives={sampler.hard_negatives}"
        + (f" (max {sampler.max_hard_negatives_per_region}/region)" if sampler.hard_negatives else "")
    )
    print(f"\n{len(batch)} regions:")
    for r in batch:
        box = "[" + ", ".join(f"{v:.2f}" for v in r.box) + "]"
        print(f"  {r.image_key}#{r.object_id:<3} sal={r.salience:.2f} {box:<28} "
              f"{r.register:<9} {r.text!r}")
    if batch.hard_negative_texts:
        print(f"\n{len(batch.hard_negative_texts)} hard negatives — negative for every "
              f"region above, not just the one that raised them:")
        for text in batch.hard_negative_texts:
            print(f"  {text!r}")
    elif sampler.hard_negatives:
        print("\nno hard negatives survived (all collided with a true label in the batch)")


def show_dropped_negatives(batch: RegionBatch, records: list[StrapRecord],
                           sampler: RegionSampler) -> None:
    """Report the confusables that were proposed but suppressed, and why."""
    kept = set(batch.hard_negative_texts)
    dropped: list[tuple[str, str]] = []
    for r in batch:
        obj = next(rec for rec in records if rec.key == r.image_key).get(r.object_id)
        for label, text in sampler.negatives(obj, r.register):
            if text not in kept:
                dropped.append((f"{r.image_key}#{r.object_id}", f"{label!r} -> {text!r}"))
    if not dropped:
        return
    plural = "s were" if len(dropped) > 1 else " was"
    print(f"\n{len(dropped)} proposed negative{plural} dropped — each one either duplicates "
          f"another\nnegative, or names something a region in this batch truthfully IS:")
    for origin, what in dropped:
        print(f"  from {origin:<14} {what}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_source_args(parser, default_limit=1)
    parser.add_argument("--seed", type=int, default=3, help="seed for the train-mode draws")
    args = parser.parse_args()

    records = load_records(args)
    train = RegionSampler()
    evaluation = RegionSampler.for_eval()

    show_candidates(records, train)

    batch = train.sample(records, random.Random(args.seed))
    show_batch(f"TRAIN — stochastic (seed {args.seed})", batch, train)
    show_dropped_negatives(batch, records, train)

    show_batch("EVAL — deterministic, identical on every run", evaluation.sample(records), evaluation)

    rule("WHY THEY DIFFER")
    print("""\
Three knobs change, and each one is a train-time augmentation that would make a
validation metric noisy:

  selection      random -> salience   With more objects than the cap, train mode
                 takes a different subset every epoch, so the small and
                 background objects get seen too. Eval takes the top-K by
                 salience, so the same image always yields the same regions.

  text_source    random_form -> brief Train mode words each region as one of
                 three registers, drawn per region: the templated basic label,
                 the finest name in its hierarchy, or the annotator's free-text
                 description. Those are the three ways a region gets queried at
                 test time. Eval pins the one that needs neither a template nor
                 a hierarchy, so every object renders the same way every run.

  hard_negatives True -> False        Confusable classes are extra negative-only
                 text columns: cheap, genuinely difficult distractors that make
                 the batch behave like a larger one. At eval they would corrupt
                 a retrieval metric, so the matrix stays a clean (R, U).

Re-run with a different --seed: the train block changes, the eval block does not.""")


if __name__ == "__main__":
    main()
