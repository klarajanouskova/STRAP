#!/usr/bin/env python3
"""A minimal PyTorch Dataset + collate function over STRAP.

The pieces you need for region-level contrastive training, and nothing else: a
``Dataset`` that yields records (and images, if you have them), and a
``collate_fn`` that applies :class:`strap.RegionSampler` to each batch.

Sampling belongs in the **collate function**, not in ``__getitem__``: hard
negatives are shared across the whole batch, and the region rows of different
images have to end up indexed into one stack of pixels.

    python examples/torch_dataset.py                        # bundled record, no images
    python examples/torch_dataset.py --config cc3m --limit 32
    python examples/torch_dataset.py --config cc3m --limit 32 --images-root /data/cc3m
    python examples/torch_dataset.py --eval                 # deterministic mode

Without ``--images-root`` the batch carries boxes and captions but no pixels,
which is enough to see the shapes line up.
"""
from __future__ import annotations

import argparse
import random
from collections.abc import Sequence

import torch
from _shared import add_source_args, load_rows, rule
from torch.utils.data import DataLoader, Dataset

from strap.images import image_path
from strap.regions import RegionBatch, RegionSampler
from strap.schema import StrapRecord

#: Side length images are resized to. Swap for your backbone's input size.
IMAGE_SIZE = 224


class StrapRegionDataset(Dataset):
    """Yields ``(record, image_or_None)``. All the sampling happens in collate.

    Holds the raw rows and parses one record per ``__getitem__``. For a real run
    pass the downloaded config itself::

        dataset = StrapRegionDataset(load_strap("cc3m"), images_root="images/cc3m")

    ``load_strap`` returns a ``datasets.Dataset`` backed by memory-mapped Arrow
    files, so its million rows cost almost no RAM and each dataloader worker reads
    only the rows it is given. Parsing everything up front into a list of
    :class:`StrapRecord` would not scale: about 28 KiB each, some 27 GiB per
    config.

    Args:
        rows: the raw dataset rows, indexable — a ``datasets.Dataset`` or a list of
            row dicts.
        images_root: root of an ``img2dataset`` tree built from
            :func:`strap.write_url_list`, so image keys follow dataset row
            indices. ``None`` to run without pixels.
        first_row: dataset row index of ``rows[0]``: 0 for a whole config as
            ``load_strap(config)`` returns it, ``a`` for ``split="train[a:b]"``.
            Each record's ``row_index`` is ``first_row + index``, and that is what
            locates its image.
    """

    def __init__(self, rows: Sequence[dict], images_root: str | None = None,
                 first_row: int = 0):
        self.rows = rows
        self.images_root = images_root
        self.first_row = first_row

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        record = StrapRecord.from_row(self.rows[index], row_index=self.first_row + index)
        if self.images_root is None:
            return record, None

        import numpy as np
        from PIL import Image

        path = image_path(record.row_index, self.images_root)
        if not path.is_file():
            # Ordinary, not exceptional: CC3M and DataComp URLs rot, so a real
            # run always has holes. Emitting None keeps the batch alive; the
            # collator drops the record.
            return record, None
        image = Image.open(path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        pixels = torch.from_numpy(np.asarray(image).copy())
        return record, pixels.permute(2, 0, 1).float().div_(255.0)


def make_collate(sampler: RegionSampler, *, seed: int = 0):
    """Build a ``collate_fn`` that region-samples each batch.

    The returned dict is one region *per row*, not one image per row, so
    ``region_image_idx`` is what ties a region back to its pixels::

        image_features = vision_tower(batch["pixel_values"])       # (B, ...)
        region_features = pool(image_features, batch["boxes"], batch["region_image_idx"])
        text_features = text_tower(batch["texts"] + batch["hard_negative_texts"])
        logits = region_features @ text_features.T                   # (R, U + H)
        loss = cross_entropy(logits, batch["text_index"])
        # "texts" holds each distinct caption once (U <= R), so two regions that
        # are both "a photo of musician" share a column instead of being each
        # other's negatives. The extra H columns are negative for every row.

    Randomness: every batch draws new regions and registers, and a run is
    reproducible. Without workers, one ``random.Random(seed)`` serves the whole
    run. In a worker, the generator is seeded from the worker's own torch seed
    (``get_worker_info().seed``), which the DataLoader derives from the main
    process's torch generator anew every epoch, plus the worker id — so workers
    and epochs differ, and ``torch.manual_seed(...)`` in the main process makes
    the run reproducible. One generator with a fixed seed per batch would instead
    make every batch draw the same random numbers.
    """
    generators: dict[int | None, random.Random] = {}

    def batch_rng() -> random.Random:
        info = torch.utils.data.get_worker_info()
        key = None if info is None else info.seed       # changes every epoch
        if key not in generators:
            generators.clear()                          # last epoch's generator
            generators[key] = random.Random(seed if info is None else info.seed)
        return generators[key]

    def collate(samples: list[tuple[StrapRecord, torch.Tensor | None]]) -> dict:
        rng = batch_rng()
        records = [record for record, _ in samples]
        batch = sampler.sample(records, rng)

        # Only images that survived the join get stacked, so region rows have to
        # be remapped onto the compacted stack — and regions whose image is
        # missing are dropped.
        image_row: dict[int, int] = {}
        images: list[torch.Tensor] = []
        for i, (_, image) in enumerate(samples):
            if image is not None:
                image_row[i] = len(images)
                images.append(image)
        pixel_values = torch.stack(images) if images else None

        regions = [r for r in batch if not image_row or r.image_index in image_row]
        # Merge identical captions over the regions that are left, so each one
        # is a single column (see RegionBatch.unique_texts / text_index).
        kept = RegionBatch(regions=tuple(regions), hard_negative_texts=batch.hard_negative_texts)
        return {
            "pixel_values": pixel_values,
            "boxes": torch.tensor([r.box for r in regions], dtype=torch.float32).reshape(-1, 4),
            "region_image_idx": torch.tensor(
                [image_row.get(r.image_index, r.image_index) for r in regions], dtype=torch.long
            ),
            "texts": list(kept.unique_texts),
            "text_index": torch.tensor(kept.text_index, dtype=torch.long),
            "hard_negative_texts": list(batch.hard_negative_texts),
            "registers": [r.register for r in regions],
        }

    return collate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_source_args(parser, default_limit=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--images-root", help="img2dataset tree; omit to run without pixels")
    parser.add_argument("--eval", action="store_true", help="use the deterministic recipe")
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    torch.manual_seed(args.seed)    # the shuffle order and the workers' seeds
    sampler = RegionSampler.for_eval() if args.eval else RegionSampler()
    rows, first_row = load_rows(args)
    dataset = StrapRegionDataset(rows, args.images_root, first_row=first_row)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=not args.eval,
        collate_fn=make_collate(sampler, seed=args.seed),
        num_workers=0,        # keep the example single-process and deterministic
    )

    rule(f"{'EVAL' if args.eval else 'TRAIN'} batches — {len(dataset)} records, "
         f"batch_size={args.batch_size}")
    for step, batch in enumerate(loader):
        pixels = tuple(batch["pixel_values"].shape) if batch["pixel_values"] is not None else None
        print(f"\nbatch {step}")
        print(f"  pixel_values        {pixels}"
              f"{'   (no --images-root, so no pixels)' if pixels is None else ''}")
        print(f"  boxes               {tuple(batch['boxes'].shape)}   normalised xyxy, one row per region")
        print(f"  region_image_idx    {batch['region_image_idx'].tolist()}")
        print(f"                      which image each region belongs to")
        print(f"  texts               {len(batch['texts'])} distinct positives "
              f"for {len(batch['text_index'])} regions")
        for column, register in zip(batch["text_index"].tolist(), batch["registers"]):
            print(f"      [{register:<8}] column {column}: {batch['texts'][column]!r}")
        print(f"  hard_negative_texts {len(batch['hard_negative_texts'])} "
              f"extra negative-only columns")
        for text in batch["hard_negative_texts"]:
            print(f"      {text!r}")

    rule("SHAPES")
    print("""\
R = number of regions, U = number of distinct positive captions (U <= R),
H = number of hard negatives.

  pixel_values        (B, 3, H, W)   one row per image that had pixels
  boxes               (R, 4)         normalised xyxy
  region_image_idx    (R,)           row of pixel_values each region came from
  texts               U strings      the distinct positive captions
  text_index          (R,)           column of texts holding each region's positive
  hard_negative_texts H strings      negative for every one of the R rows

Encode `texts + hard_negative_texts` together and the similarity matrix is
(R, U + H). Row i's positive is column text_index[i]; every other column is a
negative. Regions with identical captions share one column, so they are never
each other's negatives.""")


if __name__ == "__main__":
    main()
