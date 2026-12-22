# Qwen annotation pipeline

The prompts and a basic implementation of the Qwen-based annotation pipeline
used to create the STRAP dataset. The workflow has two halves:

1. **Server** — one GPU machine runs a vLLM server holding
   Qwen3.6-35B-A3B (a mixture-of-experts vision-language model, 35B
   parameters total, ~3B active per token) as an INT4 AutoRound checkpoint —
   a single 40GB A100 is enough. The full, reproducible serving setup lives
   in [`server/`](server/).
2. **Client** — the code here connects to it over HTTP using the standard
   **OpenAI Chat Completions API** (the plain `openai` package pointed at a
   local URL), sends images inline as base64 data URIs together with the
   annotation system prompt, and receives schema-conforming JSON back.

Any OpenAI-compatible endpoint serving the model under the name `qwen` works
for the clients — `server/` documents the exact deployment used for the real
annotation runs.

## Quick start

**1. Start the server** on a GPU machine (a single 40GB A100 is enough):

```bash
cd server
./install.sh    # first time only: downloads the checkpoint, builds the image
./serve.sh      # starts vLLM in the foreground (tmux recommended)
curl http://localhost:8000/health   # HTTP 200 = ready (~5 min model load)
```

**2. Run a client** — on the same machine, or any machine that can reach it:

```bash
pip install -r requirements.txt
python examples/annotate_single.py --image examples/nash.png   # one image, server on localhost
python run.py --images examples/                               # a folder of images
python run_dataset.py --src-dir /path/to/wds-shards \
    --server-url http://gpu-host:8000/v1                       # webdataset shards, server elsewhere
```

Both drivers take `--server-url`; without it they use `server_url` from
`config/qwen.yaml`.

## The prompt and schema

[`prompts/`](prompts/) holds the two assets that define the annotation itself:

- **`prompt.txt`** — the system prompt: a structured single-pass annotation
  of everything in the image — object inventory with salience tiers,
  hierarchical naming, intrinsic parts and associated items, groupings and
  renditions, attributes, per-object location/bounding descriptions, text,
  interactions, scene context, and explicit uncertainty.
- **`schema.json`** — the JSON Schema the output must conform to. It is
  auto-discovered by the client (any `schema.json` sitting next to the
  configured prompt file) and enforced **server-side** via
  `response_format: {"type": "json_schema", ...}`. The one exception is a
  response cut off at the token limit, which is incomplete JSON; the
  drivers record it as an error.

## Client setup

Python ≥ 3.10:

```bash
pip install -r requirements.txt
```

Runtime settings live in [`config/qwen.yaml`](config/qwen.yaml):
`server_url`, `model` (always `qwen`), `system_prompt_filename` (relative to
`prompts/`), `detail_mode`, `temperature`, `enable_thinking`, `max_tokens`
(the completion cap, see [Filtering](#filtering--filter_predictionspy)), and
`output_dir`, the default output root. Relative paths, in the config and on the
command line, resolve against the directory you run from.

The core client is [`client/qwen.py`](client/qwen.py) (`QwenInference` —
message building, structured output, async predict, per-request
metrics) on top of [`client/api_client.py`](client/api_client.py)
(`VLLMClient` — an AsyncOpenAI client with retries). The clients send the key
from the `VLLM_API_KEY` environment variable, or a dummy key when it is unset;
see [server/README.md](server/README.md#shared-machines-api-key) for when to
set one.

## Minimal example

[`examples/annotate_single.py`](examples/annotate_single.py) is a
single-request version of exactly what the pipeline does per image — the
annotation system prompt plus one image in, schema-enforced JSON out — using
only the plain `openai` client:

```bash
python examples/annotate_single.py --image examples/nash.png
python examples/annotate_single.py --image photo.jpg --server http://gpu-host:8000/v1
```

A sample image ([`examples/nash.png`](examples/nash.png)) is bundled, so the
smoke test needs no path editing.

Note the server implements **Chat Completions only**
(`client.chat.completions.create`), not the newer Responses API.

## Image files — `run.py`

Annotates loose image files. `--images` is either a directory, searched
recursively for `.jpg`, `.jpeg`, `.png` and `.webp` files, or a text file with
one image path per line (blank lines and `#` comments are ignored):

```bash
python run.py --images photos/
python run.py --images my_images.txt --concurrency 8 --out-dir results/run1
```

Without `--out-dir`, results go to `<output_dir>/<input name>`, e.g.
`results/photos/`. Each image becomes `<out-dir>/predictions/<key>.json`. The key
is the image's path relative to the directory, or for a list, its absolute path
without the leading `/`:

```json
{"key": "beach/IMG_0012.jpg", "path": "/data/photos/beach/IMG_0012.jpg",
 "timestamp": ..., "prediction": {...}, "metrics": {...},
 "error": null, "error_kind": null}
```

`prediction` is the schema-conforming annotation. On failure it is `null`, and
`error` and `error_kind` are set; missing files and connection errors produce
error records, not crashes. `metrics` records wall time and token counts per
request. They are kept even when the response is cut off and therefore recorded
as an error.

Errors, resume and `--max-consecutive-errors` work the same as in webdataset
mode (below). On a rerun, an image is skipped if its result file holds a
prediction or a permanent failure, and retried after a transient failure. A
missing or empty image file counts as permanent; delete its result file after
fixing the image.

## Webdataset mode — `run_dataset.py`

The mode used for the real annotation runs: streams webdataset `.tar` shards
(`<key>.jpg`, `.jpeg`, `.png` or `.webp`, plus an optional `<key>.json`
sidecar with caption/url/width/height metadata) without ever extracting them to disk:

```bash
python run_dataset.py --src-dir /path/to/wds-shards
python run_dataset.py --src-dir /path/to/wds-shards --shard-start 0 --shard-end 50 --concurrency 16
python run_dataset.py --src-dir /path/to/wds-shards --server-url http://gpu-host:8000/v1
```

`--glob` (default `*.tar`) picks shard files out of directories that also
hold non-shard siblings. Output is one JSON per image,
`<out-dir>/predictions/<shard>/<key>.json`, and a `_complete` marker file per
finished shard. Each JSON has `shard`, `key` and the sidecar `caption`, `url`,
`width` and `height` in place of `run.py`'s `path`;
the other fields are the same.

A failed image gets an `error` and an `error_kind`. Both drivers share these
rules ([`driver.py`](driver.py)):

- **`transient`**: the server was unreachable, timed out, or answered 429/5xx.
  The image is retried on the next run.
- **`permanent`**: a 4xx rejection, a response cut off at `max_tokens` or not
  valid JSON, or an unreadable tar member. At temperature 0 a retry
  would fail the same way, so the image is not retried. Delete its result file
  to force a retry.

Resume works at two levels. A shard with a `_complete` marker is skipped
without opening the tar. Within an unmarked shard, images whose result file
holds a prediction or a permanent failure are skipped, and everything else is
retried. The marker is written only when no transient failures are left in the
shard.

If the server dies, the driver stops after `--max-consecutive-errors`
(default 32) transient failures in a row and exits with status 1, instead of
recording an error for every remaining image. Restart it once the server is
back.

SIGTERM/SIGINT trigger a graceful stop (in-flight requests finish, then the
process exits), so the driver is safe to kill and restart. To scale out, run
several invocations with non-overlapping `--shard-start/--shard-end` ranges,
each against its own server.

## Filtering — `filter_predictions.py`

On a small share of images the model degenerates into describing the same
objects over and over. The output can still be valid JSON, so it has to be
filtered by length: normal annotations take roughly 3k–10k completion tokens,
repetitive ones 30k–50k or more. The drivers therefore cap every request at
`max_tokens` (15000 in [`config/qwen.yaml`](config/qwen.yaml)), so a degenerate
generation is stopped there instead of running on; it is recorded as a permanent
error and not retried. Because decoding is greedy, the cap doesn't change any
response shorter than it. Run the filter on the output directory of either driver:

```bash
python filter_predictions.py --results-dir results/wds-shards
python filter_predictions.py --results-dir results/wds-shards --max-tokens 20000
```

It drops records with at least `--max-tokens` completion tokens (default 15000,
the value used for STRAP; keep it equal to `max_tokens` in the config), whether
they were cut off at the cap or ran to completion, and records that have any other
error or no prediction. The
remaining records are copied to `<results-dir>/filtered/` (or `--out-dir`)
under the same relative paths, unchanged: the `prediction` together with its
metadata (`key`, `caption`, `url`, `width`, `height`, …), which the conversion
step below needs. Dropped records are listed in `skipped_no_prediction.txt` and
`skipped_repetitive.txt` there. The raw files in `predictions/` are never modified.

## Conversion to the release format — `convert_to_parquet.py`

Turns the filtered `run_dataset.py` output into the parquet layout of the
[Hugging Face release](https://huggingface.co/datasets/vrg-prague/STRAP):
`train-XXXXX-of-YYYYY.parquet` shards with one row per image, ordered by shard
and then key, and the same column types as the release. The script also
reshapes the model output on the way:

| model output (`schema.json`) | released column |
|---|---|
| `objects[].location.{anchor_point, bounding_box}` | `objects[].anchor_point`, `objects[].bounding_box` |
| `objects[].confusable_with[].class` | `objects[].confusable_with[].label` |
| `uncertain_or_ambiguous_items` | `uncertain_items` |
| sidecar `caption`, `url`, `width`, `height` | `original_caption`, `url`, `width`, `height` |
| the whole prediction, verbatim | `annotation_json` |

Each config also gets its own join columns:

- **`datacomp`**: `uid` = `md5(caption + url)`, DataComp-1B's sample ID.
- **`cc3m`**: `cc3m_wds_key` = the webdataset key, and `tsv_index` = the row of
  Google's `Train_GCC-training.tsv` with the same `(url, caption)`. If several
  rows match, the first one is used. Pass the TSV, or the `unlabeled` split of
  [`google-research-datasets/conceptual_captions`](https://huggingface.co/datasets/google-research-datasets/conceptual_captions),
  which has the same rows in the same order, as `--cc3m-tsv`. Without it,
  `tsv_index` is null.

```bash
python convert_to_parquet.py --filtered-dir results/datacomp/filtered \
    --config datacomp --out-dir release/datacomp
python convert_to_parquet.py --filtered-dir results/cc3m/filtered \
    --config cc3m --cc3m-tsv Train_GCC-training.tsv --out-dir release/cc3m
```

Records without a prediction, `url` or `caption` are skipped and listed in
`skipped_missing_metadata.txt`. This includes `run.py` output, which has no
sidecar metadata. Existing `train-*.parquet` files in `--out-dir` are replaced.

## Throughput tip

The server batches concurrent requests very well — sequential one-at-a-time
calls leave most of the GPU idle. Both drivers already parallelize with
`AsyncOpenAI`; 8–16 requests in flight is a good range. Since Apptainer has no
background daemon, a server started over SSH dies with the session — run it
inside `tmux` (or let a scheduler manage it).

## Quick troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `Connection refused` | Server not started (or still starting), or wrong host/port — check `curl http://<host>:8000/health` |
| Health check fails for minutes after launch | Normal — the model takes ~5 min to load; wait |
| API error: model not found | Use `model="qwen"`, not a path |
| Out-of-memory at startup | Another process is using that GPU, or lower `--gpu-memory-utilization` (see `server/README.md`) |
