#!/usr/bin/env python3
"""
Annotate loose image files with Qwen VLM inference.

--images is either a directory, searched recursively for .jpg/.jpeg/.png/.webp
files, or a text file listing image paths, one per line (blank lines and lines
starting with # are ignored; relative paths are relative to the current
directory).

Each image becomes <out-dir>/predictions/<key>.json, where the key is the image's
path relative to the directory, or for a list, its absolute path without the
leading "/". Keys are stable, so reruns resume: an image is skipped once its result
file holds a prediction or a permanent failure, and retried after a transient one
(server unreachable, timeout, 429, 5xx). After --max-consecutive-errors transient
failures in a row the run stops with exit status 1. SIGTERM/SIGINT stop it
gracefully. These rules are shared with run_dataset.py (see driver.py).

Usage:
    python run.py --images photos/
    python run.py --images my_images.txt --concurrency 8 --out-dir results/run1
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

from client.qwen import QwenInference
from driver import (IMAGE_MIME, ErrorStreak, add_common_args, annotate, check_common_args,
                    fail, install_stop_handlers, load_cfg, new_result, out_dir_for,
                    result_is_final, run_pool, save_result, setup_logging)

logger = logging.getLogger(__name__)


# ── image discovery ────────────────────────────────────────────────────────

def _absolute(path: Path) -> Path:
    """Absolute and normalised ("a/../b" -> "b"), without resolving symlinks."""
    return Path(os.path.normpath(path.absolute()))


def discover_images(source: Path) -> list[dict]:
    """[{"key", "path"}] for a directory of images or a text file listing them."""
    if source.is_dir():
        files = sorted(p for p in source.rglob("*")
                       if p.is_file() and p.suffix.lower().lstrip(".") in IMAGE_MIME)
        return [{"key": p.relative_to(source).as_posix(), "path": _absolute(p)} for p in files]
    if source.is_file():
        entries, seen = [], set()
        for line in source.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            path = _absolute(Path(line))
            key = path.as_posix().lstrip("/")
            if key not in seen:
                seen.add(key)
                entries.append({"key": key, "path": path})
        return entries
    raise SystemExit(f"--images: no such file or directory: {source}")


def result_path(entry: dict, results_dir: Path) -> Path:
    return results_dir / f"{entry['key']}.json"


# ── async runner ───────────────────────────────────────────────────────────

async def async_main(todo: list[dict], qwen: QwenInference, results_dir: Path,
                     concurrency: int, max_consecutive_errors: int) -> int:
    """Annotate the todo entries. Returns the exit status: 1 if the server looked down."""
    stop_event = asyncio.Event()
    streak = ErrorStreak(max_consecutive_errors)
    install_stop_handlers(stop_event)

    async def handle(entry: dict) -> dict:
        path: Path = entry["path"]
        r = new_result(key=entry["key"], path=str(path))
        if not path.is_file():
            fail(r, f"File not found: {path}")
        elif path.stat().st_size == 0:
            fail(r, f"Empty file (0 bytes): {path}")
        else:
            mime = IMAGE_MIME.get(path.suffix.lower().lstrip("."), "jpeg")
            await annotate(qwen, r, path.read_bytes(), mime)
        save_result(r, result_path(entry, results_dir))
        return r

    results = await run_pool(todo, handle, concurrency=concurrency,
                             stop_event=stop_event, streak=streak)

    n_transient = sum(r["error_kind"] == "transient" for r in results)
    n_permanent = sum(r["error_kind"] == "permanent" for r in results)
    logger.info("This run: %d ok, %d transient errors (rerun to retry), %d permanent errors, "
                "%d not attempted",
                len(results) - n_transient - n_permanent, n_transient, n_permanent,
                len(todo) - len(results))
    return 1 if streak.tripped else 0


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", required=True,
                        help="Directory of images (searched recursively), or a text file "
                             "with one image path per line")
    add_common_args(parser, default_concurrency=4)
    args = parser.parse_args()
    check_common_args(parser, args)

    source = Path(args.images)
    entries = discover_images(source)
    if not entries:
        raise SystemExit(f"--images: no images found in {source} ({'/'.join(IMAGE_MIME)})")

    cfg = load_cfg(args)
    input_name = source.resolve().name if source.is_dir() else source.stem
    results_dir = out_dir_for(args, cfg, input_name) / "predictions"

    todo = [e for e in entries if not result_is_final(result_path(e, results_dir))]
    logger.info("Images: %d (%d done, %d remaining) | Server: %s | Output: %s",
                len(entries), len(entries) - len(todo), len(todo), cfg.server_url,
                results_dir.parent)
    if not todo:
        logger.info("All %d images already done.", len(entries))
        return

    qwen = QwenInference(cfg)
    sys.exit(asyncio.run(async_main(todo, qwen, results_dir, args.concurrency,
                                    args.max_consecutive_errors)))


if __name__ == "__main__":
    main()
