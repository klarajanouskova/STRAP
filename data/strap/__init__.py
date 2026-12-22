"""STRAP — loading the STructured Region Annotations single Pass dataset.

    from strap import iter_records, RegionSampler

    sampler = RegionSampler()                       # the paper's training recipe
    batch = sampler.sample(list(iter_records("cc3m", limit=8)))
    for region in batch:
        print(region.box, region.text)

See the README for the record fields and what the sampler's knobs mean.
"""
from strap.images import (
    box_to_pixels,
    build_key_index,
    crop_object,
    image_path,
    write_url_list,
)
from strap.load import CONFIGS, REPO_ID, iter_records, load_strap
from strap.regions import REGISTERS, Region, RegionBatch, RegionSampler
from strap.schema import SALIENT_THRESHOLD, StrapObject, StrapRecord

__all__ = [
    "CONFIGS",
    "REGISTERS",
    "REPO_ID",
    "SALIENT_THRESHOLD",
    "Region",
    "RegionBatch",
    "RegionSampler",
    "StrapObject",
    "StrapRecord",
    "box_to_pixels",
    "build_key_index",
    "crop_object",
    "image_path",
    "iter_records",
    "load_strap",
    "write_url_list",
]
