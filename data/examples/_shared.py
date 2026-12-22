"""Argument plumbing shared by the examples.

Every example reads either the bundled ``sample_record.json`` (the default, so
the examples run with no Hub access and no images) or a slice of the real
dataset with ``--config``. The examples import the installed ``strap`` package:
run ``pip install -e ".[examples]"`` in ``data/`` first.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from strap.load import CONFIGS
from strap.schema import StrapRecord

SAMPLE_RECORD = Path(__file__).resolve().parent / "sample_record.json"
#: The bundled sample's row in the ``cc3m`` train split (``tsv_index`` 912075).
SAMPLE_ROW_INDEX = 5


def add_source_args(parser: argparse.ArgumentParser, *, default_limit: int = 1) -> None:
    """Add the ``--config`` / ``--skip`` / ``--limit`` trio to a parser."""
    parser.add_argument(
        "--config",
        choices=CONFIGS,
        help=(
            "stream this config from the Hub instead of using the bundled sample "
            "record (needs the dataset gate accepted and `hf auth login`)"
        ),
    )
    parser.add_argument("--skip", type=int, default=0, help="skip this many records first")
    parser.add_argument(
        "--limit", type=int, default=default_limit, help="how many records to read"
    )


def load_rows(args: argparse.Namespace) -> tuple[list[dict], int]:
    """Raw rows for this run, and the dataset row index of the first one.

    The bundled sample (row 5 of ``cc3m``), or ``--limit`` rows streamed from the
    Hub after skipping ``--skip``.
    """
    if args.config is None:
        if getattr(args, "limit", 1) > 1:
            print(
                f"note: the bundled sample is a single record; pass --config "
                f"{CONFIGS[0]} to read {args.limit} real ones.\n",
                file=sys.stderr,
            )
        return [json.loads(SAMPLE_RECORD.read_text(encoding="utf-8"))], SAMPLE_ROW_INDEX

    from strap.load import load_strap

    skip, limit = getattr(args, "skip", 0), getattr(args, "limit", 1)
    rows = []
    for i, row in enumerate(load_strap(args.config, streaming=True)):
        if i >= skip + limit:
            break
        if i >= skip:
            rows.append(row)
    return rows, skip


def load_records(args: argparse.Namespace) -> list[StrapRecord]:
    """Records for this run: the bundled sample, or a slice streamed from the Hub."""
    rows, first_row = load_rows(args)
    return [StrapRecord.from_row(row, row_index=first_row + i) for i, row in enumerate(rows)]


def rule(title: str, char: str = "=") -> None:
    """A titled horizontal rule, for readable console output."""
    print(f"\n{char * 78}\n{title}\n{char * 78}")
