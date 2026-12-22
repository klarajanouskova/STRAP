"""Shared fixtures: the bundled sample record, so the tests need no network."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from strap.schema import StrapRecord

SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "sample_record.json"
#: Row of the bundled sample in the cc3m train split.
SAMPLE_ROW_INDEX = 5


@pytest.fixture
def row() -> dict:
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


@pytest.fixture
def record(row) -> StrapRecord:
    return StrapRecord.from_row(row, row_index=SAMPLE_ROW_INDEX)
