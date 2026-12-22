from __future__ import annotations

import json

import importlib

import pytest
from datasets.exceptions import DatasetNotFoundError
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

from strap.load import _looks_gated, _split_offset
from strap.schema import StrapRecord


@pytest.mark.parametrize("split, offset", [
    ("train", 0), ("train[:50]", 0), ("train[1000:2000]", 1000), ("train[10%:]", None), ("train[-5:]", None),
])
def test_split_offset(split, offset):
    assert _split_offset(split) == offset


def _hub_error(cls, status):
    # huggingface_hub 1.x builds on httpx, 2.x on httpx2: use whichever it imports.
    from huggingface_hub import errors
    http = importlib.import_module(errors.Response.__module__.split(".")[0])
    request = http.Request("GET", "https://huggingface.co/x")
    return cls("x", response=http.Response(status, request=request))


@pytest.mark.parametrize("err, gated", [
    (ValueError("expected 401 rows, got 403"), False),
    (OSError("no access to /cache"), False),
    (_hub_error(HfHubHTTPError, 500), False),
    (_hub_error(GatedRepoError, 401), True),
    (_hub_error(HfHubHTTPError, 403), True),
    (DatasetNotFoundError("Dataset 'a/b' is a gated dataset on the Hub."), True),
])
def test_looks_gated(err, gated):
    assert _looks_gated(err) is gated


def test_from_row(row, record):
    assert record.row_index == 5 and record.tsv_index == 912075
    assert StrapRecord.from_row(row).row_index is None
    assert record.raw == json.loads(row["annotation_json"])       # parsed lazily
    assert record == StrapRecord.from_row(row, row_index=7)        # row_index is not content
