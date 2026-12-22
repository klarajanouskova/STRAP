from __future__ import annotations

import dataclasses
import random

import pytest

from strap.regions import RegionSampler, _dedup_key, _swap_label


def test_filters(record):
    obj = record.objects[0]
    sampler = RegionSampler()
    assert sampler.keeps(obj)
    assert not sampler.keeps(dataclasses.replace(obj, visibility="occluded"))
    assert RegionSampler(drop_occluded=False).keeps(dataclasses.replace(obj, visibility="occluded"))
    assert not sampler.keeps(dataclasses.replace(obj, bounding_box=(0.5, 0.5, 0.51, 0.51)))
    assert not RegionSampler(min_salience=0.99).keeps(dataclasses.replace(obj, salience=0.5))


def test_cap_and_selection(record):
    batch = RegionSampler.for_eval(max_regions_per_image=3).sample([record])
    assert len(batch) == 3
    top3 = sorted((o for o in record.objects if RegionSampler().keeps(o)),
                  key=lambda o: (-o.salience, o.id))[:3]
    assert [r.object_id for r in batch] == sorted(o.id for o in top3)   # top-K, in id order


def test_eval_is_deterministic(record):
    a = RegionSampler.for_eval().sample([record, record])
    b = RegionSampler.for_eval().sample([record, record], random.Random(123))
    assert a == b
    assert not a.hard_negative_texts


def test_train_is_reproducible_with_a_seed(record):
    sampler = RegionSampler(max_regions_per_image=3)
    assert sampler.sample([record], random.Random(1)) == sampler.sample([record], random.Random(1))


@pytest.mark.parametrize("override", [
    {"selection": "random"}, {"hard_negatives": True}, {"text_source": "random_form"},
])
def test_for_eval_rejects_stochastic_overrides(override):
    with pytest.raises(ValueError):
        RegionSampler.for_eval(**override)


def test_for_eval_keeps_other_overrides():
    sampler = RegionSampler.for_eval(text_source="finest", max_regions_per_image=8)
    assert (sampler.text_source, sampler.max_regions_per_image, sampler.selection) == ("finest", 8, "salience")


def test_hard_negatives_are_deduplicated_and_never_true_labels(record):
    for seed in range(20):
        batch = RegionSampler(max_regions_per_image=99).sample([record, record], random.Random(seed))
        keys = [_dedup_key(t) for t in batch.hard_negative_texts]
        assert len(keys) == len(set(keys))
        assert not set(keys) & {_dedup_key(t) for t in batch.texts}
        true_labels = {_dedup_key(lbl) for o in record.objects for lbl in o.label_ladder() if lbl}
        assert not any(_dedup_key(f"a photo of {lbl}") in keys for lbl in true_labels)


def test_identical_captions_share_a_column(record):
    batch = RegionSampler(text_source="template", max_regions_per_image=99).sample([record])
    assert len(batch.unique_texts) < len(batch)          # the sample has two musicians
    for i, region in enumerate(batch):
        assert batch.unique_texts[batch.text_index[i]] == region.text
    mask = batch.positive_mask()
    assert all(mask[i][j] == (batch.texts[i] == batch.texts[j])
               for i in range(len(batch)) for j in range(len(batch)))


@pytest.mark.parametrize("text, old, new, expected", [
    ("A Duran Duran poster on a wall.", "poster", "sign", ("A Duran Duran sign on a wall.", 1)),
    ("A large red banner.", "flag", "sign", ("A large red banner.", 0)),
    ("A red drum kit on stage.", "kit", "drum kit", ("A red drum kit on stage.", 1)),
    ("The microwave oven above the stove.", "microwave", "oven", ("The oven above the stove.", 1)),
    ("A Musician on stage.", "musician", "singer", ("A singer on stage.", 1)),
])
def test_swap_label(text, old, new, expected):
    assert _swap_label(text, old, new) == expected


def test_brief_negative_skipped_when_label_absent(record):
    obj = dataclasses.replace(record.objects[0], brief_description="Something else entirely.")
    assert RegionSampler().negatives(obj, "brief") == []
