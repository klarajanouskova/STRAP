"""Downloading STRAP from the Hugging Face Hub.

A thin wrapper around ``datasets.load_dataset`` that (a) knows the repo id and
the two config names, (b) turns raw rows into :class:`~strap.schema.StrapRecord`
objects, and (c) turns the gated-repo 401/403 into a message that says what to
do about it — that being the most likely way a first run fails.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from strap.schema import StrapRecord

#: The dataset repo on the Hub.
REPO_ID = "vrg-prague/STRAP"

#: The two configs. Both hold 1M images with a single ``train`` split; they
#: differ in the source image corpus and therefore in the join key —
#: ``cc3m`` rows carry ``tsv_index``/``cc3m_wds_key``, ``datacomp`` rows ``uid``.
CONFIGS = ("cc3m", "datacomp")

_GATED_HINT = f"""\
Could not read {REPO_ID}. It is a gated dataset, so you need to:

  1. open https://huggingface.co/datasets/{REPO_ID} and accept the access
     conditions;
  2. authenticate locally:  hf auth login
     (or set the HF_TOKEN environment variable to an access token).

Original error: {{err}}"""


def load_strap(
    config: str = "cc3m",
    split: str = "train",
    *,
    streaming: bool = False,
    **kwargs: Any,
):
    """Load a STRAP config as a raw ``datasets`` dataset.

    Args:
        config: ``"cc3m"`` or ``"datacomp"``.
        split: only ``"train"`` exists. Slices work too, e.g. ``"train[:1000]"``
            (not with ``streaming=True``) — but a slice is **not** a cheap way to
            read a few rows. ``datasets`` downloads the whole config and builds
            the full 1M-row split *before* the slice is applied, so
            ``"train[:4]"`` costs the same first run as ``"train"``: the full
            2.4 GB and a couple of minutes. Slice to get a reproducible subset of
            data you were going to download anyway; to peek, use
            ``streaming=True`` or :func:`iter_records`, which pay per row.
        streaming: iterate the parquet files over the network instead of
            downloading them. Costs nothing up front, which is what you want to
            look around; a real training run should download once (2.4 GB for
            ``cc3m``, 2.0 GB for ``datacomp``) and read locally.
        **kwargs: forwarded to ``datasets.load_dataset``.

    Returns:
        A ``Dataset`` (or ``IterableDataset`` when streaming) of raw rows. Use
        :func:`iter_records` if you want :class:`~strap.schema.StrapRecord`s.
    """
    from datasets import load_dataset

    if config not in CONFIGS:
        raise ValueError(f"config {config!r} not in {CONFIGS}")
    try:
        return load_dataset(REPO_ID, config, split=split, streaming=streaming, **kwargs)
    except Exception as err:  # noqa: BLE001 — re-raised below with the hint
        if _looks_gated(err):
            raise PermissionError(_GATED_HINT.format(err=err)) from err
        raise


def iter_records(
    config: str = "cc3m",
    split: str = "train",
    *,
    limit: int | None = None,
    streaming: bool = True,
    **kwargs: Any,
) -> Iterator[StrapRecord]:
    """Iterate STRAP as parsed :class:`~strap.schema.StrapRecord` objects.

    Streams by default, so ``limit=10`` reads only what it needs::

        for record in iter_records("cc3m", limit=10):
            print(record.key, len(record), record.image_summary)

    Each record's :attr:`~strap.schema.StrapRecord.row_index` is its position in
    the full ``train`` split, also for an integer slice such as
    ``"train[1000:2000]"``. For other slices (percentages, negative bounds) it is
    ``None``.
    """
    offset = _split_offset(split)
    dataset = load_strap(config, split, streaming=streaming, **kwargs)
    rows = iter(dataset)
    i = 0
    while limit is None or i < limit:
        try:
            row = next(rows)
        except StopIteration:
            return
        except Exception as err:  # noqa: BLE001 — streaming fetches files lazily
            if _looks_gated(err):
                raise PermissionError(_GATED_HINT.format(err=err)) from err
            raise
        yield StrapRecord.from_row(row, row_index=None if offset is None else offset + i)
        i += 1


def _split_offset(split: str) -> int | None:
    """Row of the full split that a split spec starts at, or None if not known.

    ``"train"`` -> 0, ``"train[1000:2000]"`` -> 1000, ``"train[:50]"`` -> 0;
    percentages and negative bounds -> None.
    """
    spec = split.replace(" ", "")
    if "[" not in spec:
        return 0
    match = re.fullmatch(r"[^\[]+\[(\d*):(\d*)\]", spec)
    return int(match.group(1) or 0) if match else None


def _looks_gated(err: BaseException) -> bool:
    """Whether an exception means "no access to the gated repo", not some other failure.

    Walks the exception chain and accepts only the Hub's own signals: a
    ``GatedRepoError``, or a Hub HTTP error with status 401/403. ``datasets``
    (checked against 5.0.1, ``load.py``) catches the ``GatedRepoError`` and
    re-raises it as ``DatasetNotFoundError("Dataset '...' is a gated dataset on
    the Hub. ...")`` with the original exception discarded (``raise ... from
    None``), so that specific exception type with that specific phrase is
    accepted too. Text in any other exception is never inspected.
    """
    from datasets.exceptions import DatasetNotFoundError
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    seen: set[int] = set()
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        if isinstance(err, GatedRepoError):
            return True
        if isinstance(err, HfHubHTTPError):
            status = getattr(err.response, "status_code", None)
            if status in (401, 403):
                return True
        if isinstance(err, DatasetNotFoundError) and "is a gated dataset on the Hub" in str(err):
            return True
        err = err.__cause__ or err.__context__
    return False
