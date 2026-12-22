# Loading STRAP

Download the STRAP dataset from the Hugging Face Hub, understand what is in a
record, and turn records into region/text training pairs using the same recipe
as the paper's checkpoints.

| | `cc3m` | `datacomp` |
|---|---|---|
| images | 1,000,000 | 1,000,000 |
| annotated objects | 6,229,195 (6.2 / image) | 4,121,158 (4.1 / image) |
| source corpus | Conceptual Captions 3M | DataComp-1B |
| download / on disk | 2.4 GB / 11.5 GB | 2.0 GB / 8.6 GB |
| split | `train` | `train` |

The two configs are annotated by the same pipeline with the same schema and
differ only in the image corpus. **Annotations only — no image pixels.** See
[Getting the images](#getting-the-images).

## Quick start

Python ≥ 3.10. From this directory:

```bash
pip install -e .                 # the strap package, plus datasets and huggingface_hub
pip install -e ".[examples]"     # also torch, numpy and pillow, for the examples
```

```python
from strap import RegionSampler, iter_records

records = list(iter_records("cc3m", limit=8))       # streams; no full download

record = records[0]
print(record.image_summary)                          # the scene in one sentence
for obj in record:
    print(obj.id, obj.basic_label, obj.bounding_box, list(obj.label_ladder()))

sampler = RegionSampler()                            # the paper's training recipe
batch = sampler.sample(records)
for region in batch:
    print(region.box, region.text)                   # what you train on
print(batch.hard_negative_texts)                     # extra negative columns
```

Everything below is also runnable — the [examples](examples/) work offline
against a bundled record, so nothing here needs Hub access to try:

| script | shows |
|---|---|
| [`examples/inspect_record.py`](examples/inspect_record.py) | every field of one record, with a note on what it is for |
| [`examples/sample_regions.py`](examples/sample_regions.py) | the training recipe vs. the evaluation recipe, side by side |
| [`examples/torch_dataset.py`](examples/torch_dataset.py) | a minimal PyTorch `Dataset` + `collate_fn` |

```bash
python examples/inspect_record.py                    # bundled sample record
python examples/sample_regions.py --seed 7           # a different random draw
python examples/inspect_record.py --config datacomp  # stream a real one
```

## Access and download

The annotations are released under **CC BY 4.0**. The Hugging Face repo is
**gated**, so you need to request access once before downloading:

1. Accept the access conditions at
   [huggingface.co/datasets/vrg-prague/STRAP](https://huggingface.co/datasets/vrg-prague/STRAP).
2. Authenticate: `hf auth login` (or set `HF_TOKEN`).

```python
from strap import load_strap, iter_records

ds = load_strap("cc3m", streaming=True)      # iterate over the network, free
ds = load_strap("cc3m")                      # download once (2.4 GB), then local
ds = load_strap("cc3m", split="train[:1000]")   # a slice: still downloads all 2.4 GB first

for record in iter_records("datacomp", limit=100):   # same, but parsed
    ...
```

`load_strap` returns raw `datasets` rows; `iter_records` parses each into a
[`StrapRecord`](strap/schema.py). Streaming is right for looking around; a
training run should download once and read locally. A slice is applied *after*
the download, so it pins a reproducible subset rather than saving you anything.

**A streaming read spanning more than one parquet shard may not exit cleanly.**
Every record arrives, then the interpreter aborts in `PyGILState_Release` (exit
code 134) or wedges — PyArrow prefetches on native threads that outlive the
reader. It reproduces with plain `datasets` on 4.0 and 5.0, so this package
cannot fix it. It only matters where the exit code is read (`set -e`, CI): end
such a script with `sys.stdout.flush(); os._exit(0)`, or download once and read
locally, which exits cleanly.

## What a record looks like

One image, trimmed to two of its eight objects — the bundled
[`examples/sample_record.json`](examples/sample_record.json):

```jsonc
{
  "tsv_index": 912075,                    // CC3M TSV row (the portable join key)
  "url": "http://media.morristechnology.com/.../Summer_Meltdown_dw_02.jpg",
  "original_caption": "members of the band person perform on one of stages ...",
  "width": 640, "height": 480,

  "image_summary": "A medium shot of two male musicians performing on an outdoor
                    stage. The musician on the left plays a trumpet, ...",
  "scene_context": "An outdoor music festival stage during the daytime, ...",

  "objects": [
    {
      "id": 1,
      "basic_label": "musician",
      "brief_description": "A male musician playing a trumpet.",
      "salience": 0.9,
      "bounding_box": [0.18, 0.32, 0.46, 0.94],     // normalised xyxy
      "anchor_point": [0.32, 0.55],
      "bounding_description": "center-left foreground",
      "visibility": "fully_visible",
      "hierarchy": {
        "coarser_levels": [{"label": "person", "confidence": 1.0},
                           {"label": "human",  "confidence": 1.0},
                           {"label": "adult",  "confidence": 0.95}],
        "basic_confidence": 1.0,
        "finer_levels":   [{"label": "male", "confidence": 0.95}],
        "confidence_note": null
      },
      "confusable_with": [
        {"label": "singer",    "reason": "Both are performing on stage with ..."},
        {"label": "trumpeter", "reason": "More specific and accurate, but ..."}
      ],
      "intrinsic_parts": ["head", "torso", "left_arm", "right_arm", "face"],
      "associated_items": [
        {"item": "silver trumpet", "relation": "held_by",
         "covers": ["left_hand", "right_hand"], "object_id": 2},
        {"item": "sunglasses", "relation": "worn_on", "covers": ["face"],
         "object_id": null}
      ],
      "attributes": {
        "colors": ["black", "skin tone", "silver"],
        "materials": ["metal", "fabric", "plastic"],
        "pose_or_state": "standing, playing instrument",
        "expression": "focused", "markings": ["tattoo on left forearm"], ...
      },
      "text_on_object": [{"text": "Autism Speaks",
                          "location_on_object": "on the banner behind ...",
                          "legibility": "partial"}],
      "context_typicality": {"is_typical_context": true, "context_note": null},
      "count": 1, "group_id": null, "occluded_by_id": null, "rendition": null,
      "recognition_requires_text": false, "recognition_requires_context": false
    },
    {
      "id": 7,
      "basic_label": "banner",                  // salience < 0.5, so the
      "salience": 0.3,                          // salient-object fields are
      "hierarchy": null,                        // left empty. Still a good
      "confusable_with": [],                    // region with a real label.
      "context_typicality": null,
      ...
    }
  ],

  "interactions": [
    {"kind": "playing", "object_ids": [1, 2],
     "direction": {"from_object_id": 1, "to_object_id": 2, "is_directional": true},
     "note": null},
    {"kind": "standing_next_to", "object_ids": [1, 3], ...}
  ],
  "global_text": [{"text": "SUMMER", "location": "on the background banner",
                   "legibility": "partial"}],
  "uncertain_items": [],
  "annotation_json": "{...}"                    // the verbatim annotator output
}
```

`python examples/inspect_record.py` prints all of it, annotated.

## Record fields

### Image level

| field | meaning |
|---|---|
| `tsv_index` | **`cc3m` only.** 0-based row index into Conceptual Captions' `Train_GCC-training.tsv` (3,318,333 rows). The portable CC3M join key. |
| `cc3m_wds_key` | **`cc3m` only.** The image's key inside *our* webdataset build. Provenance only — your own download will not reproduce it. |
| `uid` | **`datacomp` only.** The 32-char DataComp-1B sample uid. |
| `row_index` | Not a dataset column: the record's row in its config, set by `iter_records`. What `image_path` takes; survives skipping, filtering and shuffling. |
| `url` | Source URL. Present in both configs; the join key that always works. |
| `original_caption` | The caption that shipped with the source dataset. Web alt-text, **not** annotator output — noisy, and often only loosely related to the image. |
| `width`, `height` | Size of the image as annotated. Boxes are normalised, so you only need this to convert to pixels — and then only if you loaded the image at that size. |
| `image_summary` | One-sentence visual summary of the whole image. |
| `scene_context` | The setting and environment, independent of any one object ("dimly lit restaurant interior"). `null` when the scene is too featureless to characterise. |
| `objects` | The object inventory — see below. |
| `interactions` | Relations *between* annotated objects. |
| `global_text` | Readable text not attached to one object. |
| `uncertain_items` | Things the annotator saw but could not confidently name. |
| `annotation_json` | The verbatim annotator output — see [the note below](#annotation_json). |

### Object level

Every object has an identity, a box, and a description. Only the *salient* ones
(`salience >= 0.5`) get the naming hierarchy and the confusable classes.

**Identity**

| field | meaning |
|---|---|
| `id` | Unique within the image, starting at 1. Referenced by `interactions`, `group_id`, `occluded_by_id`, `associated_items[].object_id`. |
| `basic_label` | The name most people reach for first: dog, chair, mug. |
| `brief_description` | Free text that distinguishes *this* object from the others: "the red chair in the foreground". |
| `salience` | 0–1. 1.0 = the subject of the image, near 0.0 = minor background. |
| `count` | Number of instances. `> 1` only for indistinguishable identical groups. |
| `group_id` | Shared id linking objects that form a natural group. `null` if ungrouped. |
| `rendition` | `{medium, depicts}` when the object *depicts* something rather than being it — a sculpture of a horse. Then `basic_label` is the medium ("sculpture") and `depicts` the subject ("horse"). `null` for real objects. |

**Geometry** — normalised to `[0, 1]`, origin top-left.

| field | meaning |
|---|---|
| `bounding_box` | `[x0, y0, x1, y1]`. |
| `anchor_point` | `[x, y]` on the object's visible mass — the most solid, central part. Reliable even where the box is loose, so it is the better supervision signal for point-based tasks. |
| `bounding_description` | Where the object is, in words: "center-left foreground". |
| `visibility` | `fully_visible` \| `mostly_visible` \| `partially_visible` \| `small_or_distant` \| `occluded`. In practice almost every object is `fully_visible` (~71%) or `partially_visible` (~28%). `mostly_visible` is rare, `occluded` appears 16 times, and `small_or_distant` never appears. |
| `occluded_by_id` | `id` of whatever hides it, if any. |

**Naming hierarchy** — `null` when `salience < 0.5`.

| field | meaning |
|---|---|
| `hierarchy.coarser_levels` | `[{label, confidence}]` above the basic level, nearest parent first: dog → mammal → animal. |
| `hierarchy.basic_confidence` | Confidence in `basic_label`. |
| `hierarchy.finer_levels` | `[{label, confidence}]` below the basic level, nearest child first: dog → Golden Retriever; car → sedan → Tesla Model 3. Empty when no finer distinction is visible. |
| `hierarchy.confidence_note` | Set when the level assignment needed explaining. |

`StrapObject.label_ladder()` gives you `basic + finer` (what the region sampler
draws from); `all_labels()` gives you the whole ladder, broadest to finest.

**Alternatives and context** — empty / `null` when `salience < 0.5`.

| field | meaning |
|---|---|
| `confusable_with` | `[{label, reason}]` — classes the object could be mistaken for, and why. Usually a different class (a trumpet's "cornet"), occasionally a correct, more specific label (a trombone-playing musician's "trombonist"); the `reason` says which. The source of hard negatives. |
| `context_typicality` | `{is_typical_context, context_note}` — whether the object is somewhere you would expect to find it. |

**Description**

| field | meaning |
|---|---|
| `intrinsic_parts` | Structural parts **of** the object: `["head", "torso", "left_arm"]`. |
| `associated_items` | `[{item, relation, covers, object_id}]` — things worn, carried or mounted on it, which are *not* parts. `relation` ∈ `worn_on`, `carried_on`, `carried_in_hand`, `mounted_on`, `attached_to`, `tied_to`, `held_by`. `covers` names the `intrinsic_parts` it hides; `object_id` points at the item's own annotation when it has one. |
| `attributes` | `colors`, `materials`, `pose_or_state`, `size_cue`, `expression`, `markings`, `clothing`, `condition`, `other`. Every field optional and frequently empty. |
| `text_on_object` | `[{text, location_on_object, legibility}]`, `legibility` ∈ `clear`, `partial`, `uncertain`. |
| `recognition_requires_text` | The object can only be identified by reading text on it. |
| `recognition_requires_context` | It can only be identified from the surrounding scene. Both flags are worth filtering on for crop-based training — a crop of such an object does not contain what identifies it. |

### Scene level

| field | meaning |
|---|---|
| `interactions` | `[{object_ids, kind, direction, note}]`. `kind` is free-form ("playing", "standing_next_to"); `direction` is `{from_object_id, to_object_id, is_directional}` and is only meaningful when `is_directional`. |
| `global_text` | `[{text, location, legibility}]` — text in the image not tied to one object. |
| `uncertain_items` | `[{description, possible_classes, reason}]` — the annotator's own record of what it could not resolve. Useful as a filter, or as data about ambiguity. |

### `annotation_json`

Each row also carries the annotator's **verbatim** output as a JSON string, kept
for provenance. It is the same content, but three field names differ:

| column | in `annotation_json` |
|---|---|
| `anchor_point`, `bounding_box` | nested under `location` |
| `confusable_with[].label` | `confusable_with[].class` (`class` is a Python keyword) |
| `uncertain_items` | `uncertain_or_ambiguous_items` |

**Use the columns.** `StrapRecord.raw` holds the parsed original if you need it.

## Getting the images

STRAP annotates images from Conceptual Captions 3M and DataComp-1B, neither of
which redistributes pixels — both hand out URL lists, and so do we. Getting the
images means downloading them yourself with
[`img2dataset`](https://github.com/rom1504/img2dataset).

**Expect gaps.** These URL lists are years old and decay steadily; a fresh CC3M
download today lands well under 100% recall, and DataComp is no better. Plan for
missing images rather than treating one as an error — the loader in
[`examples/torch_dataset.py`](examples/torch_dataset.py) skips them.

### The straightforward way: download for STRAP

Build the URL list out of STRAP itself. You then download only the million
images STRAP annotates instead of the whole source corpus, and — because
`img2dataset` numbers its output by input row — the image key is a function of
the STRAP row (with the default 10,000 per shard, **image key `i` is STRAP row
`i`**), so the annotation-to-image join is a formula rather than an index.

```python
from strap import iter_records, write_url_list

write_url_list(iter_records("cc3m"), "strap_cc3m.csv")   # keep the order!
```

```bash
img2dataset --url_list strap_cc3m.csv --input_format csv \
    --url_col url --caption_col caption \
    --save_additional_columns '["row_index","tsv_index","uid"]' \
    --output_folder images/cc3m --output_format files \
    --number_sample_per_shard 10000 --processes_count 16
```

The CSV carries each image's STRAP `row_index` and its source ID (`tsv_index`
for CC3M, `uid` for DataComp; the other column is empty), and
`--save_additional_columns` copies them into every image's JSON sidecar.
Without that flag `img2dataset` keeps only `url` and `caption`, so the IDs would
be lost. The same command works for both configs.

That writes `images/cc3m/<shard>/<key>.jpg` plus a `<key>.json` sidecar per
image, and each record knows its row:

```python
from strap import image_path

image_path(record.row_index, "images/cc3m")   # row 912075 -> images/cc3m/00091/000912075.jpg
```

If you change `--number_sample_per_shard` (or `--oom_shard_count`), pass the same
value to `image_path(..., images_per_shard=...)` (or `oom_shard_count=`). For
shard sizes that are not a power of ten, `img2dataset`'s keys no longer equal the
row; `image_path` follows its formula either way.

Always pass `record.row_index`, never the record's position in your own list:
after skipping, filtering or shuffling the two differ, and you would silently
get another row's image. `write_url_list` likewise refuses records that are out
of dataset order.

### If you already have the images

Then your keys came from whatever input list you used and have nothing to do
with STRAP's row order, so the join has to go through the per-image JSON
sidecars `img2dataset` writes. Match on `url` (both configs, always in the
sidecar) or `uid` (DataComp; only if your download saved it with
`--save_additional_columns`, otherwise `build_key_index(field="uid")` finds
nothing):

```python
from strap import build_key_index, iter_records

index = build_key_index("images/cc3m", field="url", cache="url_index.json")
for record in iter_records("cc3m"):
    path = index.get(record.url)
    if path is None:
        continue        # not in your download
```

The scan is slow for a million files, hence `cache=`. The cache remembers the
tree and `field` it was built for and is rebuilt when either differs, but it
does not notice images downloaded later: delete it after downloading more.
`cc3m_wds_key` will not
help here — it is our own build's key, not something a download reproduces. For
CC3M you can also go through `tsv_index`, which indexes the canonical
`Train_GCC-training.tsv` directly, if your download came from that file
unshuffled.

`url` joins exactly — `img2dataset` records the input URL verbatim, so the two
strings are byte-identical — but it is not *quite* a unique key: 513 URLs occur
more than once among CC3M's 3,318,333 rows (0.03%), typically the same image
with different captions, and those collapse to one entry. On `datacomp`, prefer
`field="uid"`, which is unique by construction.

### Boxes to pixels

Boxes are normalised, so they survive any resize. To get pixels, use the size of
the image you actually loaded:

```python
from strap import box_to_pixels, crop_object, image_path, iter_records
from PIL import Image

for record in iter_records("cc3m"):
    path = image_path(record.row_index, "images/cc3m")
    if not path.is_file():
        continue        # not downloaded (see above)

    image = Image.open(path).convert("RGB")
    for obj in record.objects:
        x0, y0, x1, y1 = box_to_pixels(obj.bounding_box, *image.size)
        crop = crop_object(image, obj, padding=0.1)     # 10% context around the box
```

## Loading for training

A record is an inventory, not a training sample. Deciding which objects become
(box, text) pairs, how they are worded, and what they are contrasted against is
a recipe — [`strap.RegionSampler`](strap/regions.py) is the one behind the
paper's checkpoints, and its defaults are that recipe's values.

```python
import random
from strap import RegionSampler, iter_records

sampler = RegionSampler()
batch = sampler.sample(list(iter_records("cc3m", limit=8)), random.Random(0))

batch.regions              # one (box, text) pair per row
batch.unique_texts         # each distinct caption once: the positive columns
batch.text_index           # per region, its column in unique_texts
batch.hard_negative_texts  # extra text columns, negative for every row
```

| knob | train | eval | what it does |
|---|---|---|---|
| `min_salience` | `0.0` | `0.0` | Keep everything, background objects included: that is where the long tail of the label distribution lives. |
| `min_box_area` | `0.005` | `0.005` | Drop degenerate boxes that would cover one vision patch or none. |
| `drop_occluded` | `True` | `True` | Drop `visibility == "occluded"` objects, the lowest visibility level, which leaves few pixels to learn from. Only 16 objects in the release have it. |
| `max_regions_per_image` | `6` | `6` | The cap. |
| `selection` | `random` | `salience` | Which regions survive the cap. |
| `text_source` | `random_form` | `brief` | How each region is worded. |
| `template` | `"a photo of {basic_label}"` | same | Wrapper for the label-based registers. |
| `fallback` | `"an object"` | same | Used when a register renders to an empty string. |
| `max_chars` | `200` | same | Captions (and hard negatives) longer than this are truncated. |
| `hard_negatives` | `True` | `False` | Extra negative-only text columns. |
| `max_hard_negatives_per_region` | `2` | — | Per region, before deduplication. |

Three of those are augmentations, and they are the interesting ones.

**`selection=random` — a different 6 boxes every epoch.** An image with 20
annotated objects has more regions than the cap. Taking the top 6 by salience
every time means the model only ever sees the same few foreground objects;
taking a random 6 means that over epochs it also sees the small, partially
visible, background ones — which is most of the dataset's label diversity.

**`text_source=random_form` — a different wording every time.** Each region
draws one of three registers, uniformly:

| register | example |
|---|---|
| `template` | `"a photo of musician"` — the basic label |
| `finest` | `"a photo of male"` — the last rung of the hierarchy |
| `brief` | `"A male musician playing a trumpet."` — the annotator's free text |

These are the three ways a region gets queried at test time — a short class
name, a fine-grained class name, a free-text description — so the model should
see all three. Note this varies the *register*; to vary granularity within one
register instead, set `text_source="finest"` or `"template"`.

**`hard_negatives=True` — cheap, genuinely difficult distractors.** Each
region's `confusable_with` classes become extra negative-only columns in the
similarity matrix. The annotator picked them precisely because they are visually
plausible, so they do the job a much larger batch would do, without any more
images. They are rendered in the **same register as the positive** — a
`template` positive gets a `template` negative, and a `brief` positive gets its
own description with the class swapped out ("A male **singer** playing a
trombone.") — because a negative in a different style is separable on style
alone, which teaches the model nothing.

Two things then get dropped:

- duplicates, after normalising case and underscores;
- any negative naming something a region in the batch **truthfully is**, at any
  level of its hierarchy. A region captioned `"a photo of labrador"` is still a
  dog, so a `"dog"` negative raised elsewhere in the batch would quietly teach
  the model that this dog is not a dog. The check is against the whole label
  ladder, not against the rendered caption. Coarser-than-basic levels are
  deliberately excluded: "dog" and "cat" are both "animal", and matching on the
  shared ancestor would suppress exactly the sibling negatives worth having.

`python examples/sample_regions.py` prints all of this for one image, including
which proposed negatives were dropped and why.

### In a DataLoader

Sample in the **collate function**, not in `__getitem__`: hard negatives are
shared across the batch, and regions from different images have to index into
one stack of pixels.

```python
dataset = StrapRegionDataset(load_strap("cc3m"), images_root="images/cc3m")
loader = DataLoader(dataset, batch_size=64, collate_fn=make_collate(sampler))
```

The dataset holds the downloaded config itself — memory-mapped Arrow, so a
million rows cost almost no RAM — and parses one record per `__getitem__`. A
list of a million parsed records would need about 27 GiB.

The batch is one row per **region**, not per image:

| key | shape | |
|---|---|---|
| `pixel_values` | `(B, 3, H, W)` | one row per image that had pixels |
| `boxes` | `(R, 4)` | normalised xyxy |
| `region_image_idx` | `(R,)` | which `pixel_values` row each region belongs to |
| `texts` | `U` strings | the distinct positive captions (`U ≤ R`) |
| `text_index` | `(R,)` | which column of `texts` is each region's positive |
| `hard_negative_texts` | `H` strings | negative for every one of the `R` rows |

Encode `texts + hard_negative_texts` together and the similarity matrix is
`(R, U + H)`. Row `i`'s positive is column `text_index[i]`, so the target for a
cross-entropy loss is `text_index`; every other column is a negative.

Why not one column per region, with the positives on the diagonal? Regions
often share a caption: two musicians are both "a photo of musician", and across
a batch "a photo of person" repeats constantly. With one column per region,
those duplicates would be each other's negatives, and the loss would push a
region away from its own, correct caption. `RegionBatch` merges identical
captions (ignoring case and spacing): `batch.unique_texts` and
`batch.text_index` give the layout above, and `batch.positive_mask()` gives the
`R × R` mask of shared captions if you want to keep one column per region.
Only identical captions are merged; "a photo of microphone" and "A microphone
on a stand." remain negatives of each other.
[`examples/torch_dataset.py`](examples/torch_dataset.py) is a complete working
version.

The sampler's randomness has to differ per batch, per worker and per epoch, or
batches repeat the same draws. `make_collate` handles it: without workers it
keeps one `random.Random(seed)` for the whole run; in a worker it seeds from
`torch.utils.data.get_worker_info().seed`, which the DataLoader derives anew
every epoch from the main process's torch generator plus the worker id. Call
`torch.manual_seed(...)` once in the main process and the run is reproducible.

## Loading for evaluation

`RegionSampler.for_eval()` keeps every filter and turns off every source of
randomness, so two runs over the same records give byte-identical batches and a
validation metric moves only when the model does:

```python
sampler = RegionSampler.for_eval()
batch = sampler.sample(records)          # no rng needed
```

It pins `selection="salience"` (the top-K, ties by `id`), collapses a stochastic
`text_source` to `"brief"` — the one register that needs neither a template nor
a hierarchy, so it renders identically for every object — and turns off hard
negatives, which would otherwise corrupt a retrieval metric by adding columns
that are not in the label space you are measuring over.

Identical captions repeat at eval time too (the bundled record's two
microphones are both "A microphone on a stand."), so score retrieval against
`batch.unique_texts` with `batch.text_index` as the ground truth. Otherwise a
region that picks the other microphone's identical caption counts as wrong.

Anything else you pass through is kept, so `RegionSampler.for_eval(text_source="finest",
max_regions_per_image=8)` is a deterministic sampler with those settings. A
setting that would undo the determinism — `selection="random"`,
`hard_negatives=True` or `text_source="random_form"` — raises `ValueError`
rather than being silently replaced; build a `RegionSampler(...)` directly for
those.

## Module reference

| module | |
|---|---|
| [`strap/load.py`](strap/load.py) | `load_strap`, `iter_records` — Hub download and streaming |
| [`strap/schema.py`](strap/schema.py) | `StrapRecord`, `StrapObject` and the nested types |
| [`strap/regions.py`](strap/regions.py) | `RegionSampler`, `Region`, `RegionBatch` — the recipe |
| [`strap/images.py`](strap/images.py) | `write_url_list`, `image_path`, `build_key_index`, `box_to_pixels`, `crop_object` |

`strap.schema` and `strap.regions` are pure standard library, so you can vendor
them into a training repo without pulling in `datasets`.

## Citation

If you use STRAP, please cite the paper; see the [BibTeX](../README.md#citation).

## License

The code in this directory is released under the [Apache License 2.0](../LICENSE).
The annotations are released under CC BY 4.0. The images are not part of STRAP:
they remain under the terms of their source datasets (CC3M, DataComp-1B).
