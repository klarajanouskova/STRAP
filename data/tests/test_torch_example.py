from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
from torch_dataset import StrapRegionDataset, make_collate  # noqa: E402

from strap.regions import RegionSampler  # noqa: E402


def _draws(row, seed):
    loader = torch.utils.data.DataLoader(StrapRegionDataset([row] * 8), batch_size=1,
                                         collate_fn=make_collate(RegionSampler(), seed=seed))
    return [tuple(b["texts"]) + tuple(b["registers"]) for b in loader]


def test_collate_draws_differ_per_batch_and_are_reproducible(row):
    draws = _draws(row, seed=3)
    assert len(set(draws)) > 1               # the same image, but new random draws every batch
    assert draws == _draws(row, seed=3)
