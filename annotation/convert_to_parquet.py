#!/usr/bin/env python3
"""
Convert filtered predictions into the released STRAP parquet format.

Input is the output directory of filter_predictions.py run on run_dataset.py results:
one JSON per image holding the raw model `prediction` plus the webdataset sidecar
metadata (key, caption, url, width, height). Output is what the Hugging Face release
`vrg-prague/STRAP` ships per config: `train-XXXXX-of-YYYYY.parquet` shards, one row
per image, ordered by shard and then key.

What changes between the model output and the released columns:
  - objects[].location {anchor_point, bounding_box} -> objects[].anchor_point,
    objects[].bounding_box (flattened), and object fields reordered;
  - objects[].confusable_with[].class               -> .label;
  - uncertain_or_ambiguous_items                     -> uncertain_items;
  - caption                                          -> original_caption;
  - plus per-config join columns:
      cc3m:     tsv_index (row in Google's Train_GCC-training.tsv, see --cc3m-tsv)
                and cc3m_wds_key (the webdataset key);
      datacomp: uid = md5(caption + url), DataComp-1B's sample ID.
The verbatim prediction is kept in `annotation_json`.

Records without a prediction, url or caption are skipped and listed in
<out-dir>/skipped_missing_metadata.txt (e.g. run.py output, which has no sidecar
metadata).

Usage:
    python convert_to_parquet.py --filtered-dir results/datacomp/filtered \\
        --config datacomp --out-dir release/datacomp
    python convert_to_parquet.py --filtered-dir results/cc3m/filtered \\
        --config cc3m --cc3m-tsv Train_GCC-training.tsv --out-dir release/cc3m
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

# ── release schema ─────────────────────────────────────────────────────────
# Mirrors the parquet schema of the HF release exactly (types and field order).

_str_list = pa.list_(pa.string())
_level = pa.struct([("label", pa.string()), ("confidence", pa.float32())])

OBJECT = pa.struct([
    ("id", pa.int32()),
    ("basic_label", pa.string()),
    ("salience", pa.float32()),
    ("brief_description", pa.string()),
    ("visibility", pa.string()),
    ("anchor_point", pa.list_(pa.float32())),
    ("bounding_box", pa.list_(pa.float32())),
    ("bounding_description", pa.string()),
    ("count", pa.int32()),
    ("group_id", pa.int32()),
    ("occluded_by_id", pa.int32()),
    ("rendition", pa.struct([("medium", pa.string()), ("depicts", pa.string())])),
    ("hierarchy", pa.struct([
        ("coarser_levels", pa.list_(_level)),
        ("basic_confidence", pa.float32()),
        ("finer_levels", pa.list_(_level)),
        ("confidence_note", pa.string()),
    ])),
    ("confusable_with", pa.list_(pa.struct([("label", pa.string()), ("reason", pa.string())]))),
    ("context_typicality", pa.struct([("is_typical_context", pa.bool_()),
                                      ("context_note", pa.string())])),
    ("intrinsic_parts", _str_list),
    ("associated_items", pa.list_(pa.struct([
        ("item", pa.string()), ("relation", pa.string()),
        ("covers", _str_list), ("object_id", pa.int32()),
    ]))),
    ("attributes", pa.struct([
        ("colors", _str_list), ("materials", _str_list), ("pose_or_state", pa.string()),
        ("size_cue", pa.string()), ("expression", pa.string()), ("markings", _str_list),
        ("clothing", _str_list), ("condition", pa.string()), ("other", _str_list),
    ])),
    ("text_on_object", pa.list_(pa.struct([
        ("text", pa.string()), ("location_on_object", pa.string()), ("legibility", pa.string()),
    ]))),
    ("recognition_requires_text", pa.bool_()),
    ("recognition_requires_context", pa.bool_()),
])

ANNOTATION_FIELDS = [
    pa.field("image_summary", pa.string()),
    pa.field("scene_context", pa.string()),
    pa.field("objects", pa.list_(OBJECT)),
    pa.field("interactions", pa.list_(pa.struct([
        ("object_ids", pa.list_(pa.int32())),
        ("kind", pa.string()),
        ("direction", pa.struct([("from_object_id", pa.int32()), ("to_object_id", pa.int32()),
                                 ("is_directional", pa.bool_())])),
        ("note", pa.string()),
    ]))),
    pa.field("global_text", pa.list_(pa.struct([
        ("text", pa.string()), ("location", pa.string()), ("legibility", pa.string()),
    ]))),
    pa.field("uncertain_items", pa.list_(pa.struct([
        ("description", pa.string()), ("possible_classes", _str_list), ("reason", pa.string()),
    ]))),
    pa.field("annotation_json", pa.string()),
]

_SOURCE = [pa.field("url", pa.string()), pa.field("original_caption", pa.string()),
           pa.field("width", pa.int32()), pa.field("height", pa.int32())]

SCHEMAS = {
    "cc3m": pa.schema([pa.field("tsv_index", pa.int64()), *_SOURCE,
                       pa.field("cc3m_wds_key", pa.string()), *ANNOTATION_FIELDS]),
    "datacomp": pa.schema([pa.field("uid", pa.string()), *_SOURCE, *ANNOTATION_FIELDS]),
}

# ── record -> row ──────────────────────────────────────────────────────────


def convert_object(o: dict) -> dict:
    """One model-output object -> one release object (flat location, class -> label)."""
    loc = o.get("location") or {}
    cw = o.get("confusable_with")
    return {
        "id": o.get("id"),
        "basic_label": o.get("basic_label"),
        "salience": o.get("salience"),
        "brief_description": o.get("brief_description"),
        "visibility": o.get("visibility"),
        "anchor_point": loc.get("anchor_point"),
        "bounding_box": loc.get("bounding_box"),
        "bounding_description": o.get("bounding_description"),
        "count": o.get("count"),
        "group_id": o.get("group_id"),
        "occluded_by_id": o.get("occluded_by_id"),
        "rendition": o.get("rendition"),
        "hierarchy": o.get("hierarchy"),
        "confusable_with": None if cw is None else
            [{"label": c.get("class"), "reason": c.get("reason")} for c in cw],
        "context_typicality": o.get("context_typicality"),
        "intrinsic_parts": o.get("intrinsic_parts"),
        "associated_items": o.get("associated_items"),
        "attributes": o.get("attributes"),
        "text_on_object": o.get("text_on_object"),
        "recognition_requires_text": o.get("recognition_requires_text"),
        "recognition_requires_context": o.get("recognition_requires_context"),
    }


def convert_record(record: dict, config: str, tsv_lookup: dict | None) -> dict:
    """One filtered record (prediction + sidecar metadata) -> one release row."""
    pred = record["prediction"]
    url, caption = record["url"], record["caption"]
    if config == "cc3m":
        ids = {"tsv_index": tsv_lookup.get((url, caption)) if tsv_lookup is not None else None}
    else:
        ids = {"uid": hashlib.md5((caption + url).encode("utf-8")).hexdigest()}
    row = {
        **ids,
        "url": url,
        "original_caption": caption,
        "width": record.get("width"),
        "height": record.get("height"),
    }
    if config == "cc3m":
        row["cc3m_wds_key"] = record.get("key")
    objects = pred.get("objects")
    row.update({
        "image_summary": pred.get("image_summary"),
        "scene_context": pred.get("scene_context"),
        "objects": None if objects is None else [convert_object(o) for o in objects],
        "interactions": pred.get("interactions"),
        "global_text": pred.get("global_text"),
        "uncertain_items": pred.get("uncertain_or_ambiguous_items"),
        "annotation_json": json.dumps(pred),
    })
    return row


# ── CC3M tsv_index lookup ─────────────────────────────────────────────────


def load_tsv_lookup(path: Path) -> dict[tuple[str, str], int]:
    """(url, caption) -> 0-based row of Google's Train_GCC-training.tsv.

    Accepts the TSV itself (caption<TAB>url, no header) or a parquet file/directory
    with the same rows in the same order, e.g. the `unlabeled` train split of
    google-research-datasets/conceptual_captions on the HF Hub (columns caption,
    image_url). A (url, caption) pair that occurs more than once maps to its first
    row, which is what the release does.
    """
    lookup: dict[tuple[str, str], int] = {}
    if path.suffix == ".tsv":
        with path.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                caption, url = line.rstrip("\n").split("\t")
                lookup.setdefault((url, caption), i)
        return lookup
    files = sorted(path.glob("train-*.parquet")) if path.is_dir() else [path]
    if not files:
        raise SystemExit(f"No train-*.parquet in {path}")
    i = 0
    for f in files:
        t = pq.read_table(f, columns=["image_url", "caption"])
        for url, caption in zip(t.column("image_url").to_pylist(), t.column("caption").to_pylist()):
            lookup.setdefault((url, caption), i)
            i += 1
    return lookup


# ── driver ────────────────────────────────────────────────────────────────


def write_shard(rows: list[dict], schema: pa.Schema, path: Path, row_group_size: int) -> None:
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path, compression="zstd", row_group_size=row_group_size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--filtered-dir", type=Path, required=True,
                        help="Output directory of filter_predictions.py")
    parser.add_argument("--config", choices=sorted(SCHEMAS), required=True,
                        help="Release config; decides the join columns")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Where to write train-XXXXX-of-YYYYY.parquet")
    parser.add_argument("--cc3m-tsv", type=Path, default=None,
                        help="cc3m only: Train_GCC-training.tsv, or the parquet split of "
                             "google-research-datasets/conceptual_captions (unlabeled), to fill "
                             "tsv_index. Without it tsv_index is null.")
    parser.add_argument("--rows-per-shard", type=int, default=50_000,
                        help="Rows per parquet shard (default: 50000, as in the release)")
    parser.add_argument("--row-group-size", type=int, default=2048,
                        help="Parquet row-group size (default: 2048, as in the release)")
    args = parser.parse_args()

    if not args.filtered_dir.is_dir():
        raise SystemExit(f"No such directory: {args.filtered_dir}")
    if args.cc3m_tsv is not None and args.config != "cc3m":
        raise SystemExit("--cc3m-tsv only applies to --config cc3m")
    if args.config == "cc3m" and args.cc3m_tsv is None:
        print("warning: no --cc3m-tsv given, tsv_index will be null")
    tsv_lookup = load_tsv_lookup(args.cc3m_tsv) if args.cc3m_tsv is not None else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for old in args.out_dir.glob("train-*.parquet*"):
        old.unlink()  # left over from an earlier conversion
    schema = SCHEMAS[args.config]

    # Shards are written as they fill; their total count is only known at the end,
    # so they get their final train-XXXXX-of-YYYYY names afterwards.
    rows: list[dict] = []
    written: list[Path] = []
    skipped: list[str] = []
    no_tsv_index = 0
    total = 0
    for path in sorted(args.filtered_dir.rglob("*.json")):
        rel = str(path.relative_to(args.filtered_dir))
        try:
            record = json.loads(path.read_text())
        except ValueError:
            skipped.append(rel)
            continue
        if not record.get("prediction") or record.get("url") is None or record.get("caption") is None:
            skipped.append(rel)
            continue
        row = convert_record(record, args.config, tsv_lookup)
        if tsv_lookup is not None and row["tsv_index"] is None:
            no_tsv_index += 1
        rows.append(row)
        total += 1
        if len(rows) == args.rows_per_shard:
            written.append(args.out_dir / f"train-{len(written):05d}.parquet.part")
            write_shard(rows, schema, written[-1], args.row_group_size)
            rows = []
    if rows:
        written.append(args.out_dir / f"train-{len(written):05d}.parquet.part")
        write_shard(rows, schema, written[-1], args.row_group_size)

    n = len(written)
    for i, part in enumerate(written):
        part.rename(args.out_dir / f"train-{i:05d}-of-{n:05d}.parquet")
    (args.out_dir / "skipped_missing_metadata.txt").write_text("".join(f"{p}\n" for p in skipped))

    print(f"rows={total} shards={n} skipped={len(skipped)} (no prediction, url or caption)")
    if no_tsv_index:
        print(f"warning: {no_tsv_index} rows not found in --cc3m-tsv, their tsv_index is null")
    print(f"Written to {args.out_dir}")


if __name__ == "__main__":
    main()
