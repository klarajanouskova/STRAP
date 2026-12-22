from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

import pytest

from strap.images import build_key_index, image_path, write_url_list


@pytest.mark.parametrize("row, per_shard, expected", [
    (912075, 10_000, "00091/000912075.jpg"),
    (12345, 5_000, "00002/000022345.jpg"),     # img2dataset keys are not the row here
    (4_999, 5_000, "00000/000004999.jpg"),
    (5_000, 5_000, "00001/000010000.jpg"),
])
def test_image_path_follows_img2dataset(row, per_shard, expected):
    assert image_path(row, "root", images_per_shard=per_shard) == Path("root") / expected


def test_image_path_needs_a_row_index():
    with pytest.raises(ValueError):
        image_path(None, "root")


def test_write_url_list(record, tmp_path):
    first = dataclasses.replace(record, row_index=0, original_caption="Café 東京")
    second = dataclasses.replace(record, row_index=1)
    assert write_url_list([first, second], tmp_path / "urls.csv") == 2
    rows = list(csv.DictReader(open(tmp_path / "urls.csv", encoding="utf-8")))
    assert list(rows[0]) == ["url", "caption", "row_index", "tsv_index", "uid"]
    assert (rows[0]["caption"], rows[1]["row_index"], rows[0]["tsv_index"]) == ("Café 東京", "1", "912075")
    with pytest.raises(ValueError):                       # out of dataset order
        write_url_list([second, first], tmp_path / "bad.csv")


def test_build_key_index_cache_is_per_field(tmp_path):
    shard = tmp_path / "tree" / "00000"
    shard.mkdir(parents=True)
    for i, (url, uid) in enumerate([("http://a", "u0"), ("http://b", "u1")]):
        (shard / f"{i:09d}.jpg").write_bytes(b"x")
        (shard / f"{i:09d}.json").write_text(json.dumps({"url": url, "uid": uid, "row_index": i}))
    cache = tmp_path / "cache.json"
    assert set(build_key_index(tmp_path / "tree", field="url", cache=cache)) == {"http://a", "http://b"}
    with pytest.warns(UserWarning):
        by_uid = build_key_index(tmp_path / "tree", field="uid", cache=cache)
    assert set(by_uid) == {"u0", "u1"}
    assert set(build_key_index(tmp_path / "tree", field="row_index")) == {"0", "1"}   # 0 counts
