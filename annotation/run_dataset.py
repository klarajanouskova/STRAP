#!/usr/bin/env python3
"""
Stream webdataset .tar shards from a directory and run Qwen VLM inference on each image.

Unlike run.py (which reads loose image files), this reads images directly out of
.tar shards (webdataset format: <key>.jpg/.jpeg/.png/.webp plus an optional
<key>.json sidecar with caption/url/width/height metadata) without ever extracting
them to disk. Resumable at two levels: a shard is skipped entirely once its
`_complete` marker exists; within an in-progress shard, individual images are skipped
once their result file holds a prediction or a permanent failure. Transient failures
(server unreachable, timeout, 429, 5xx) are retried on the next run, and the marker is
only written once a shard has none left. This makes the driver safe to kill
(SIGTERM/SIGINT) and restart later.

If the server dies, every request fails. After --max-consecutive-errors transient
failures in a row the driver stops and exits with status 1, instead of walking the
remaining shards and recording an error for every image.

One driver process = one client talking to one qwen server, at a fixed concurrency.
To parallelize across multiple server+client pairs, launch several independent
invocations with non-overlapping --shard-start/--shard-end ranges.

Usage:
    python run_dataset.py --src-dir /path/to/wds-shards
    python run_dataset.py --src-dir /path/to/wds-shards --shard-start 0 --shard-end 50 --concurrency 16
    python run_dataset.py --src-dir /path/to/wds-shards --server-url http://gpu-host:8000/v1
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import tarfile
import time
from pathlib import Path

from client.qwen import QwenInference
from driver import (IMAGE_MIME, ErrorStreak, add_common_args, annotate, check_common_args,
                    fail, install_stop_handlers, load_cfg, new_result, out_dir_for,
                    result_is_final, run_pool, save_result, setup_logging)

logger = logging.getLogger(__name__)


# ── shard discovery ───────────────────────────────────────────────────────

def discover_shards(src_dir: Path, start: int | None, end: int | None,
                    glob_pattern: str = "*.tar") -> list[Path]:
    shards = sorted(src_dir.glob(glob_pattern))
    if not shards:
        raise SystemExit(f"No shards matching {glob_pattern!r} found in {src_dir}")
    selected = shards[start:end]
    if not selected:
        raise SystemExit(f"--shard-start/--shard-end selects no shards: {src_dir} has {len(shards)} "
                         f"matching {glob_pattern!r}")
    return selected


# ── per-shard tar reading ─────────────────────────────────────────────────

def shard_entries(tar_path: Path, results_dir: Path) -> tuple[tarfile.TarFile, list[dict], int]:
    """Open a shard and return (open TarFile, todo entries, total images).

    Keys whose result file holds a prediction or a permanent failure are skipped up
    front and never touched in the tar (no bytes read for already-done images). Keys
    whose result file recorded a transient error (e.g. a connection error) are
    retried. The TarFile is left open so member bytes can be extracted on demand as
    each entry is dispatched.
    """
    tf = tarfile.open(tar_path, "r")
    by_key: dict[str, dict] = {}
    for member in tf.getmembers():
        if not member.isfile():
            continue
        stem, _, suffix = member.name.rpartition(".")
        by_key.setdefault(stem, {})[suffix.lower()] = member

    todo = []
    n_images = 0
    for key in sorted(by_key):
        members = by_key[key]
        ext = next((e for e in IMAGE_MIME if e in members), None)
        if ext is None:
            continue
        n_images += 1
        if result_is_final(results_dir / f"{key}.json"):
            continue
        todo.append({"key": key, "image": members[ext], "mime": IMAGE_MIME[ext],
                     "json": members.get("json")})
    if n_images < len(by_key):
        logger.warning("Shard %s: %d/%d keys have no supported image (%s), ignoring them",
                       tar_path.stem, len(by_key) - n_images, len(by_key), "/".join(IMAGE_MIME))
    return tf, todo, n_images


def read_sidecar(tf: tarfile.TarFile, member: tarfile.TarInfo | None) -> dict:
    """caption/url/width/height from the <key>.json sidecar; best-effort."""
    meta = {"caption": None, "url": None, "width": None, "height": None}
    if member is not None:
        try:
            data = json.loads(tf.extractfile(member).read())
            meta.update({k: data.get(k) for k in meta})
        except Exception:
            pass  # a missing/broken sidecar shouldn't block the prediction
    return meta


# ── per-shard dispatch ───────────────────────────────────────────────────

async def process_shard(tar_path: Path, out_dir: Path, qwen: QwenInference,
                        concurrency: int, stop_event: asyncio.Event,
                        streak: ErrorStreak) -> bool:
    """Process one shard. Returns False if a stop was requested before it finished.

    The `_complete` marker is written only when every image has a prediction or a
    permanent failure. A shard left with transient failures stays unmarked, so the
    next run retries them.
    """
    shard_name = tar_path.stem
    results_dir = out_dir / "predictions" / shard_name
    results_dir.mkdir(parents=True, exist_ok=True)
    complete_marker = results_dir / "_complete"

    if complete_marker.exists():
        logger.info("Shard %s already complete, skipping", shard_name)
        return True

    tf, todo, n_images = shard_entries(tar_path, results_dir)
    try:
        if n_images == 0:
            logger.error("Shard %s: no supported images found, not marking it complete", shard_name)
            return True

        if not todo:
            logger.info("Shard %s: all %d images already done", shard_name, n_images)
            complete_marker.write_text(str(time.time()))
            return True

        logger.info("Shard %s: %d/%d images remaining", shard_name, len(todo), n_images)

        async def handle(entry: dict) -> dict:
            r = new_result(shard=shard_name, key=entry["key"], **read_sidecar(tf, entry["json"]))
            try:
                image_bytes = tf.extractfile(entry["image"]).read()
            except Exception as exc:
                fail(r, f"Failed to read tar member: {exc}")
            else:
                await annotate(qwen, r, image_bytes, entry["mime"])
            save_result(r, results_dir / f"{entry['key']}.json")
            return r

        results = await run_pool(todo, handle, concurrency=concurrency,
                                 stop_event=stop_event, streak=streak, label=shard_name)

        if stop_event.is_set():
            logger.info("Stop requested mid-shard %s (%d/%d done this run)",
                        shard_name, len(results), len(todo))
            return False

        n_transient = sum(r["error_kind"] == "transient" for r in results)
        if n_transient:
            logger.warning("Shard %s: %d images failed with transient errors, not marking it "
                           "complete; rerun to retry them", shard_name, n_transient)
            return True

        complete_marker.write_text(str(time.time()))
        logger.info("Shard %s complete", shard_name)
        return True
    finally:
        tf.close()


# ── top-level async loop ────────────────────────────────────────────────

async def async_main(shards: list[Path], out_dir: Path, qwen: QwenInference, concurrency: int,
                     max_consecutive_errors: int) -> int:
    """Process the shards in order. Returns the exit status: 1 if the server looked down."""
    stop_event = asyncio.Event()
    streak = ErrorStreak(max_consecutive_errors)
    install_stop_handlers(stop_event)

    for tar_path in shards:
        if stop_event.is_set():
            logger.info("Stopping before shard %s (stop requested)", tar_path.stem)
            break
        completed = await process_shard(tar_path, out_dir, qwen, concurrency, stop_event, streak)
        if not completed:
            break

    if streak.tripped:
        logger.error("Exiting (aborted: %d consecutive transient errors).", streak.count)
        return 1
    logger.info("Exiting (%s).", "stop signal" if stop_event.is_set() else "all assigned shards processed")
    return 0


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src-dir", required=True,
                        help="Directory containing webdataset tar shards")
    parser.add_argument("--glob", default="*.tar",
                        help="Glob for shard files inside --src-dir, to exclude sibling "
                             "non-shard files (default: *.tar)")
    parser.add_argument("--shard-start", type=int, default=None,
                        help="Start index (inclusive) into the sorted shard list")
    parser.add_argument("--shard-end", type=int, default=None,
                        help="End index (exclusive) into the sorted shard list")
    add_common_args(parser, default_concurrency=16)
    args = parser.parse_args()
    check_common_args(parser, args)

    src_dir = Path(args.src_dir)
    shards = discover_shards(src_dir, args.shard_start, args.shard_end, args.glob)
    logger.info("Assigned range: %d shards (%s .. %s)", len(shards), shards[0].name, shards[-1].name)

    cfg = load_cfg(args)
    out_dir = out_dir_for(args, cfg, src_dir.resolve().name)
    logger.info("Server: %s | Concurrency: %d | Output: %s", cfg.server_url, args.concurrency, out_dir)

    qwen = QwenInference(cfg)
    sys.exit(asyncio.run(async_main(shards, out_dir, qwen, args.concurrency,
                                    args.max_consecutive_errors)))


if __name__ == "__main__":
    main()
