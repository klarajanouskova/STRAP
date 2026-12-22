"""Shared by the two drivers, run.py and run_dataset.py.

Config and common command-line options, the result record, error classification
and resume rules, and the concurrent request loop.

Resume rule: a result file records one image. On a rerun the image is skipped
when its file holds a prediction or a *permanent* failure, and retried otherwise,
including after a *transient* failure (the server was down, timed out or
overloaded).

Relative paths on the command line and in the config's `output_dir` resolve
against the current directory.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import signal
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
from omegaconf import OmegaConf

from client.qwen import QwenInference

logger = logging.getLogger(__name__)

ANNOTATION_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = ANNOTATION_DIR / "config" / "qwen.yaml"

#: Supported image extensions -> MIME subtype, in order of preference.
IMAGE_MIME = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "webp": "webp"}


# ── config and command line ────────────────────────────────────────────────

def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")


def add_common_args(parser: argparse.ArgumentParser, default_concurrency: int) -> None:
    parser.add_argument("--out-dir", default=None,
                        help="Output directory (default: <output_dir from the config>/<input name>)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                        help="Runtime config (default: config/qwen.yaml)")
    parser.add_argument("--server-url", default=None,
                        help="Override server_url from the config, e.g. http://gpu-host:8000/v1")
    parser.add_argument("--concurrency", type=int, default=default_concurrency,
                        help=f"Concurrent in-flight requests (default: {default_concurrency})")
    parser.add_argument("--max-consecutive-errors", type=int, default=32,
                        help="Stop (exit status 1) after this many transient errors in a "
                             "row, e.g. when the server died (default: 32)")


def check_common_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.max_consecutive_errors < 1:
        parser.error("--max-consecutive-errors must be at least 1")


def load_cfg(args: argparse.Namespace) -> SimpleNamespace:
    """The runtime config from --config, with --server-url applied."""
    r = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    return SimpleNamespace(
        model=r.get("model", "qwen"),
        server_url=args.server_url or r.get("server_url", "http://localhost:8000/v1"),
        system_prompt_filename=r["system_prompt_filename"],
        detail_mode=r.get("detail_mode", "high"),
        temperature=float(r.get("temperature", 0.0)),
        enable_thinking=bool(r.get("enable_thinking", False)),
        max_tokens=r.get("max_tokens"),
        output_dir=r.get("output_dir", "results"),
    )


def out_dir_for(args: argparse.Namespace, cfg: SimpleNamespace, input_name: str) -> Path:
    """--out-dir, else <config output_dir>/<input name>; relative to the current directory."""
    out_dir = Path(args.out_dir) if args.out_dir else Path(cfg.output_dir) / input_name
    out_dir = out_dir.absolute()
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


# ── result records ─────────────────────────────────────────────────────────

#: Failures of the server, not of the image: retry them on a later run.
_TRANSIENT_ERRORS = (openai.APIConnectionError, openai.RateLimitError,
                     openai.InternalServerError, httpx.HTTPError, ConnectionError,
                     asyncio.TimeoutError)


def error_kind(exc: Exception) -> str:
    """"transient" (worth retrying later) or "permanent" (would fail the same way).

    Permanent: a 4xx rejection of the request, or a response cut off at the token
    limit or otherwise not valid JSON. With temperature 0 a retry reproduces those.
    Anything unrecognised counts as transient, so an image is never given up on by
    accident.
    """
    if isinstance(exc, _TRANSIENT_ERRORS):
        return "transient"
    if isinstance(exc, (openai.APIStatusError, ValueError)):
        return "permanent"
    return "transient"


def new_result(**fields) -> dict:
    """A result record: the driver's own fields, then the outcome fields."""
    return {**fields, "timestamp": time.time(), "prediction": None, "metrics": None,
            "error": None,
            "error_kind": None}  # "transient" (retried on the next run) or "permanent"


def fail(result: dict, message: str) -> dict:
    """Record a permanent failure that happened before any request was made."""
    result["error"] = message
    result["error_kind"] = "permanent"
    return result


def result_is_final(result_path: Path) -> bool:
    """True if the image needs no more work: a prediction, or a permanent failure.

    A missing or unreadable file, and a record without an error_kind (written
    before it existed), mean the image is retried.
    """
    try:
        record = json.loads(result_path.read_text())
    except Exception:
        return False
    return bool(record.get("prediction")) or record.get("error_kind") == "permanent"


def save_result(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, default=str))


# ── requests ───────────────────────────────────────────────────────────────

async def annotate(qwen: QwenInference, result: dict, image_bytes: bytes, mime: str) -> dict:
    """Send one image and fill in the result's prediction, metrics and error fields."""
    data_uri = f"data:image/{mime};base64,{base64.b64encode(image_bytes).decode()}"
    try:
        result["prediction"], result["metrics"] = await qwen.predict_async([data_uri])
    except Exception as exc:
        result["error"] = str(exc) or type(exc).__name__
        result["error_kind"] = error_kind(exc)
        result["metrics"] = getattr(exc, "metrics", None)  # set for cut-off/invalid JSON
    return result


class ErrorStreak:
    """Counts consecutive transient failures across all in-flight requests."""

    def __init__(self, limit: int):
        self.limit = limit
        self.count = 0

    def record(self, kind: str | None) -> bool:
        """Record one finished request; return True once the limit is reached."""
        self.count = self.count + 1 if kind == "transient" else 0
        return self.count >= self.limit

    @property
    def tripped(self) -> bool:
        return self.count >= self.limit


def install_stop_handlers(stop_event: asyncio.Event) -> None:
    """SIGTERM/SIGINT: let in-flight requests finish, start no new ones."""
    def on_signal() -> None:
        if not stop_event.is_set():
            logger.warning("Stop signal received, finishing in-flight requests and stopping...")
            stop_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, on_signal)


async def run_pool(entries: list, handle: Callable[[object], Awaitable[dict]], *,
                   concurrency: int, stop_event: asyncio.Event, streak: ErrorStreak,
                   label: str = "") -> list[dict]:
    """Run `handle(entry)` for each entry, at most `concurrency` at a time.

    `handle` returns the (already saved) result record. Each result is logged, and
    after `streak.limit` transient failures in a row `stop_event` is set: entries not
    yet started are skipped. Returns the results of the entries that ran.
    """
    sem = asyncio.Semaphore(concurrency)
    results: list[dict] = []
    prefix = f"{label} " if label else ""

    async def one(entry) -> None:
        if stop_event.is_set():
            return
        async with sem:
            if stop_event.is_set():
                return
            r = await handle(entry)
        results.append(r)
        status = "OK" if not r["error"] else f"ERR ({r['error_kind']}) {r['error'][:60]}"
        logger.info("[%s%d/%d] %s -> %s", prefix, len(results), len(entries), r["key"], status)
        if streak.record(r["error_kind"]) and not stop_event.is_set():
            logger.error("%d consecutive transient errors, the server looks down: "
                         "stopping. Rerun once it is back; failed images are retried.",
                         streak.count)
            stop_event.set()

    await asyncio.gather(*(one(e) for e in entries))
    return results
