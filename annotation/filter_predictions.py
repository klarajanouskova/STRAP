#!/usr/bin/env python3
"""
Filter raw predictions from run.py / run_dataset.py into a clean set of annotations.

Drops records that
  - are suspiciously long: on some images the model degenerates into describing the
    same objects over and over. Normal annotations take roughly 3k-10k completion
    tokens, repetitive ones 30k-50k or more. The drivers cap requests at max_tokens
    (config/qwen.yaml, same default as --max-tokens), so these now usually arrive as
    error records cut off at the cap; they still count as repetitive here.
  - have an error or no prediction.

Everything else is copied to <out-dir>/ under the same relative path as in
<results-dir>/predictions/. Each file is the whole raw record: the prediction plus
the metadata next to it (shard, key, caption, url, width, height from
run_dataset.py; key and path from run.py), which convert_to_parquet.py
needs for the release columns. The raw files are never modified. Safe to re-run:
the output is brought in line with the current raw files and threshold.

Usage:
    python filter_predictions.py --results-dir results/wds-shards
    python filter_predictions.py --results-dir results/wds-shards --max-tokens 20000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def classify(path: Path, max_tokens: int) -> tuple[str, dict | None]:
    """Return ("ok", record), ("no_prediction", None) or ("repetitive", None)."""
    try:
        record = json.loads(path.read_text())
    except ValueError:
        return "no_prediction", None  # e.g. a half-written file from a killed run
    tokens = (record.get("metrics") or {}).get("completion_tokens")
    if tokens is not None and tokens >= max_tokens:
        return "repetitive", None
    if record.get("error") or not record.get("prediction"):
        return "no_prediction", None
    return "ok", record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, required=True,
                        help="Output directory of run.py / run_dataset.py (contains predictions/)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Where to write filtered annotations (default: <results-dir>/filtered)")
    parser.add_argument("--max-tokens", type=int, default=15000,
                        help="Drop predictions with at least this many completion tokens "
                             "(default: 15000)")
    args = parser.parse_args()

    src = args.results_dir / "predictions"
    if not src.is_dir():
        raise SystemExit(f"No predictions/ directory in {args.results_dir}")
    out_dir = args.out_dir or args.results_dir / "filtered"
    if src.resolve() in (out_dir.resolve(), *out_dir.resolve().parents):
        raise SystemExit("--out-dir must not be inside predictions/ (raw files would be overwritten)")
    out_dir.mkdir(parents=True, exist_ok=True)

    kept = 0
    skipped: dict[str, list[str]] = {"no_prediction": [], "repetitive": []}
    for path in sorted(src.rglob("*.json")):
        rel = path.relative_to(src)
        dst = out_dir / rel
        status, record = classify(path, args.max_tokens)
        if status != "ok":
            skipped[status].append(str(rel))
            dst.unlink(missing_ok=True)  # left over from a run with other settings
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(record, indent=2, default=str))
        kept += 1

    for status, paths in skipped.items():
        (out_dir / f"skipped_{status}.txt").write_text("".join(f"{p}\n" for p in paths))

    print(f"kept={kept} no_prediction={len(skipped['no_prediction'])} "
          f"repetitive={len(skipped['repetitive'])} (>= {args.max_tokens} completion tokens)")
    print(f"Written to {out_dir}")


if __name__ == "__main__":
    main()
