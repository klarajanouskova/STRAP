"""Joining STRAP annotations to image files.

STRAP ships annotations only — no pixels. The images belong to Conceptual
Captions 3M and DataComp-1B and have to be fetched from the web; see "Getting
the images" in the README.

There are two ways to end up with a tree you can join against, and this module
supports both:

**You download for STRAP** (recommended). :func:`write_url_list` dumps the
config's ``url`` / ``original_caption`` columns in dataset order; hand that file
to ``img2dataset`` and its keys are a function of the STRAP row index (equal to it
with the default 10,000 images per shard), so :func:`image_path` is a formula and
no index is needed. You also download only
the million images STRAP annotates rather than the whole source corpus.

**You already have the images.** Then the keys in your tree came from whatever
input list you used and have nothing to do with STRAP's row order, so the join
has to go through the per-image JSON sidecars ``img2dataset`` writes.
:func:`build_key_index` walks them once, keyed on ``url`` (works for both
configs) or ``uid`` (DataComp), and caches the result.

Plus the two pixel-space helpers: :func:`box_to_pixels` and :func:`crop_object`.
Nothing here imports Pillow at module level; only :func:`crop_object` needs it.
"""
from __future__ import annotations

import csv
import json
import math
import warnings
from pathlib import Path
from typing import Any, Iterable

from strap.schema import StrapObject, StrapRecord

#: Columns :func:`write_url_list` adds after ``url`` and ``caption``. Not ``key``:
#: ``img2dataset`` reserves that name for its own image key and refuses to save a
#: column called ``key``.
ID_COLUMNS = ("row_index", "tsv_index", "uid")

#: ``img2dataset``'s default ``--number_sample_per_shard``. It splits its *input
#: rows* into shards of this size, in order, so row ``r`` lands in shard
#: ``r // n`` at position ``r % n``. Keys are assigned before download, which is
#: why a shard directory holds fewer files than keys — the gaps are the URLs that
#: failed.
IMAGES_PER_SHARD = 10_000


def write_url_list(
    records: Iterable[StrapRecord], path: str | Path, *, include_ids: bool = True
) -> int:
    """Write a ``img2dataset``-ready CSV of a config's images, in dataset order.

    Columns: ``url``, ``caption``, and (unless ``include_ids=False``) the
    :data:`ID_COLUMNS` ``row_index``, ``tsv_index`` and ``uid``. The last two are
    the source-dataset IDs (``tsv_index`` for ``cc3m``, ``uid`` for ``datacomp``;
    the other is left empty), so you can always get back from a downloaded image
    to its annotation. ``img2dataset`` copies them into each image's JSON sidecar
    only when asked to with ``--save_additional_columns``.

    Feed it to ``img2dataset`` unshuffled, and row *i* of this file becomes
    input row *i*, which is exactly what :func:`image_path` assumes::

        img2dataset --url_list strap_cc3m.csv --input_format csv \\
            --url_col url --caption_col caption \\
            --save_additional_columns '["row_index","tsv_index","uid"]' \\
            --output_folder images/cc3m --output_format files \\
            --number_sample_per_shard 10000 --processes_count 16

    Args:
        records: the config's records, **in dataset order** from row 0 — do not
            skip, filter or shuffle, or the row index no longer matches the image
            key. Records that carry a :attr:`~strap.schema.StrapRecord.row_index`
            (all from :func:`~strap.load.iter_records`) are checked, and a gap or
            reordering raises ``ValueError``.
        path: CSV file to write.
        include_ids: also write the :data:`ID_COLUMNS`.

    Returns:
        Number of rows written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["url", "caption"] + (list(ID_COLUMNS) if include_ids else [])
    count = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for record in records:
            if record.row_index is not None and record.row_index != count:
                raise ValueError(
                    f"write_url_list: CSV row {count} would hold dataset row "
                    f"{record.row_index}. Pass the records in dataset order from row 0 "
                    f"(no skipping, filtering or shuffling), so that image key i is "
                    f"dataset row i."
                )
            row = [record.url, record.original_caption]
            if include_ids:
                row += [count, record.tsv_index, record.uid]  # None -> empty cell
            writer.writerow(row)
            count += 1
    return count


def image_path(
    row_index: int | None,
    root: str | Path,
    *,
    images_per_shard: int = IMAGES_PER_SHARD,
    oom_shard_count: int = 5,
    extension: str = ".jpg",
) -> Path:
    """Path of the image for STRAP row *row_index*, in an ``img2dataset`` tree.

    Assumes the tree was built from a :func:`write_url_list` export, so input row
    *i* is STRAP row *i*. The layout is ``<root>/<shard>/<key>.jpg``, computed the
    way ``img2dataset`` does it (``downloader.compute_key``, checked against
    1.47.0): with ``n = images_per_shard`` and ``d = ceil(log10(n))``, row ``r`` is
    shard ``r // n`` and key ``(r // n) * 10**d + r % n``, padded to
    ``oom_shard_count + d`` digits. With the default 10,000 per shard the key
    equals the row: row 912075 → ``.../00091/000912075.jpg``. With 5,000 it does
    not: row 12345 → ``.../00002/000022345.jpg``.

    The path is deliberately **not** checked for existence. Download recall
    against CC3M and DataComp is well under 100% and falls every year (see the
    README), so a missing image is an ordinary event to skip, not an error.

    Pass :attr:`StrapRecord.row_index <strap.schema.StrapRecord.row_index>`, not
    the record's position in your own list: after any skip, filter or shuffle the
    two differ, and the wrong image would be returned without any error.

    Args:
        row_index: the record's row in the dataset (and in your export).
        root: root of the image tree — for img2dataset, its ``--output_folder``.
        images_per_shard: must match the ``--number_sample_per_shard`` you used.
        oom_shard_count: must match ``img2dataset``'s ``--oom_shard_count``
            (default 5): the zero-padding of the shard directory.
        extension: image extension your download produced.
    """
    if row_index is None:
        raise ValueError(
            "image_path: the record has no row_index, so its image cannot be located. "
            "Records from iter_records() carry one; one built with "
            "StrapRecord.from_row() needs row_index= passed explicitly."
        )
    shard_id, position = divmod(row_index, images_per_shard)
    oom_sample_per_shard = math.ceil(math.log10(images_per_shard))  # as img2dataset
    key = shard_id * 10**oom_sample_per_shard + position
    key_digits = oom_sample_per_shard + oom_shard_count
    return (Path(root) / f"{shard_id:0{oom_shard_count}d}"
            / f"{key:0{key_digits}d}{extension}")


def build_key_index(
    root: str | Path,
    *,
    field: str = "url",
    cache: str | Path | None = None,
    extension: str = ".jpg",
) -> dict[str, str]:
    """Scan an existing ``img2dataset`` tree once, mapping a sidecar field to paths.

    For joining against a download you did *not* build from STRAP. ``img2dataset``
    writes a ``<key>.json`` sidecar next to every image holding the input row it
    came from: always ``url`` and ``caption``, plus any input columns the download
    named in ``--save_additional_columns`` — e.g. ``uid`` for a DataComp download
    that saved it, or the :data:`ID_COLUMNS` for a :func:`write_url_list`
    download that saved them. A field the download did not save is simply absent,
    and the index comes back empty.

    Match the result against :attr:`StrapRecord.url` (either config),
    :attr:`StrapRecord.uid` (``datacomp``) or ``str(record.tsv_index)``
    (``cc3m``; the index keys are strings). Note that
    :attr:`StrapRecord.cc3m_wds_key` will **not** help here: it is the key inside
    the authors' own webdataset build, not something a fresh download reproduces.

    ``url`` is an exact string match — ``img2dataset`` records the input URL
    verbatim — but it is not quite a unique key: 513 URLs occur more than once
    among Conceptual Captions' 3,318,333 rows (0.03%), usually the same image
    with different captions. Those collapse to one entry here, last one wins.
    Prefer ``uid`` on ``datacomp``, where it is unique by construction.

    Args:
        root: root of the image tree; sidecars are found recursively.
        field: sidecar field to key on — ``"url"``, or a saved column such as
            ``"uid"`` or ``"tsv_index"``.
        cache: JSON file to read the index from / write it to. Without it the
            tree is re-walked every run, which for a million files is slow. The
            file records the ``root``, ``field`` and ``extension`` it was built
            for and is only reused when all three match; otherwise the tree is
            re-scanned and the file overwritten, with a warning. It does not
            notice images added to the tree later: delete it after downloading
            more.
        extension: image extension to pair each sidecar with.

    Returns:
        ``{field value: image path}``, containing only entries whose image file
        is actually present.
    """
    root = Path(root)
    cache_path = Path(cache) if cache else None
    built_for = {"root": str(root.resolve()), "field": field, "extension": extension}
    if cache_path is not None and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cached = None
        if isinstance(cached, dict) and all(cached.get(k) == v for k, v in built_for.items()):
            return cached["index"]
        was = ({k: cached.get(k) for k in built_for} if isinstance(cached, dict) else None)
        warnings.warn(
            f"build_key_index: cache {cache_path} was built for {was}, not {built_for}; "
            f"re-scanning and overwriting it",
            stacklevel=2,
        )

    index: dict[str, str] = {}
    for sidecar in root.rglob("*.json"):
        if sidecar.name.startswith("_") or sidecar.name.endswith("_stats.json"):
            continue  # img2dataset's per-shard stats, not per-image sidecars
        image = sidecar.with_suffix(extension)
        if not image.is_file():
            continue
        try:
            value = json.loads(sidecar.read_text(encoding="utf-8")).get(field)
        except (json.JSONDecodeError, OSError):
            continue
        if value is not None and value != "":  # 0 is a valid row_index
            index[str(value)] = str(image)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({**built_for, "index": index}), encoding="utf-8")
    return index


def box_to_pixels(
    box: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int]:
    """Normalised ``(x0, y0, x1, y1)`` → pixel coordinates, clamped to the image.

    Pass the size of the file you actually loaded, not the record's ``width`` /
    ``height``: those describe the image as the annotator saw it, and a resized
    or re-encoded copy will not match.
    """
    x0, y0, x1, y1 = box
    return (
        max(0, min(round(x0 * width), width)),
        max(0, min(round(y0 * height), height)),
        max(0, min(round(x1 * width), width)),
        max(0, min(round(y1 * height), height)),
    )


def crop_object(image: Any, obj: StrapObject, *, padding: float = 0.0) -> Any:
    """Crop a PIL image to one object's bounding box.

    Args:
        image: a ``PIL.Image.Image``.
        obj: the object whose ``bounding_box`` to crop to.
        padding: fraction of the box's own size to expand by on each side. A
            little context usually helps a crop-based model.

    Returns:
        The cropped ``PIL.Image.Image``.
    """
    width, height = image.size
    x0, y0, x1, y1 = obj.bounding_box
    if padding:
        dx, dy = (x1 - x0) * padding, (y1 - y0) * padding
        x0, y0, x1, y1 = x0 - dx, y0 - dy, x1 + dx, y1 + dy
    return image.crop(box_to_pixels((x0, y0, x1, y1), width, height))
