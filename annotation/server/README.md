# Serving Qwen3.6-35B-A3B on A100 (INT4 AutoRound)

[![Hardware](https://img.shields.io/badge/GPU-A100_40GB-76B900?style=flat&logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/a100/)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97-Qwen3.6--35B--A3B-yellow)](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
[![Quantization](https://img.shields.io/badge/Quant-INT4_AutoRound-purple)](https://huggingface.co/Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound)
[![Runtime](https://img.shields.io/badge/Runtime-Apptainer-blueviolet?style=flat)](https://apptainer.org/)

This is the model-serving setup used for the STRAP annotation runs: a vLLM
OpenAI-compatible server on a single 40GB A100, serving Intel's INT4 AutoRound
checkpoint of Qwen3.6-35B-A3B with MTP-2 speculative decoding and a
Triton-autotuned INT8 LM-head kernel. Everything is built from public sources
by `install.sh` — no GPU needed for the build itself, and no Docker daemon or
root privilege of any kind (Apptainer `pull` + `overlay` only).

The client half lives one level up (see [`../README.md`](../README.md)); any
OpenAI-compatible endpoint serving the model under the name `qwen` works for
the clients, so this directory is a reference for reproducing the exact
deployment, not a hard dependency.

## Why plain INT4/Marlin

A100 is Ampere (SM80) — no native FP8 tensor cores, so FP8-based quantization
recipes buy nothing here. But Marlin (GPTQ INT4) is Ampere-*native*: A100 gets
the real Marlin kernels vLLM ships out of the box, no source build required.
So this build serves `Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound` directly.
Despite the name, that is *not* an FP8 hybrid checkpoint — "mixed" is Intel's
own AutoRound recipe: INT4 everywhere except MoE router/gate layers, kept at
FP16 (standard practice for small, precision-sensitive router weights). An
ordinary INT4/Marlin checkpoint as far as A100 is concerned.

On top of it, two platform-independent tricks (pure Python/checkpoint changes,
no CUDA-arch dependency):

- **MTP-2 speculative decoding** — the Intel checkpoint ships `mtp.*` draft
  tensors; Step 1 registers them into the model index with
  [`patches/mtp-speculative/add-mtp-weights.py`](patches/mtp-speculative/add-mtp-weights.py).
- **INT8 LM Head v2** — a Triton-autotuned INT8 GEMV for the (large) LM head,
  applied as a source patch by
  [`patches/int8-lm-head/patch_int8_lmhead.py`](patches/int8-lm-head/patch_int8_lmhead.py).

Both patches are copied from albond's
[Qwen3.5-122B DGX Spark repo](https://github.com/albond/DGX_Spark_Qwen3.5-122B-A10B-AR-INT4)
(Apache 2.0), a setup for serving Qwen3.5-122B-A10B on DGX Spark, with small
changes noted at the top of each file. Many thanks to the author for publishing
them.

## CUDA/driver compatibility: why `-cu129`, not `latest`

`vllm/vllm-openai:latest` currently ships `torch+cu130` (CUDA **13.0**, a
major-version bump from CUDA 12.x). NVIDIA's "CUDA minor version
compatibility" lets any 12.x driver run an app built against *any* 12.x CUDA
toolkit, but that guarantee does not cross the 12→13 major boundary — on a
12.x-generation driver (as the A100 fleet this was built on had), `latest`
fails at startup with:

```
RuntimeError: The NVIDIA driver on your system is too old (found version ...).
```

`install.sh` therefore stays on the `-cu129` tag line, which keeps CUDA 12.9
and the 12.x compatibility guarantee. Don't override `--vllm-base` to a plain
`latest`/`-cu130` tag unless your driver supports CUDA 13.

The default is additionally pinned to the exact `v0.24.0-cu129` — the version
the annotation runs used — because the INT8 LM-head patch string-matches
vLLM's `logits_processor.py` source as of 0.24.0; vLLM 0.27 refactored that
method, making the patch fail with "pattern not found" on newer tags.

## Why Apptainer

Simply because it sidesteps root-rights headaches: no daemon, and both the
image pull and the overlay customization run fully unprivileged. Pick whatever
your infrastructure supports — the base image is stock `vllm/vllm-openai`, so
the same steps translate directly to a Docker setup.

## Quick Start

```bash
./install.sh    # build: Steps 0-3 below
./serve.sh      # launch, on a GPU host (see "Launch" below)
```

`install.sh` runs the whole build; re-running it skips steps that are already
done. Flags:

```bash
./install.sh --no-cache           # force re-pull of the .sif and rebake of the overlay
./install.sh --vllm-base=<image>  # override the pinned base image (see "CUDA/driver compatibility")
./install.sh --help
```

`install.sh` only needs Apptainer + internet — it does **not** need a GPU. Run
it on any host with Apptainer, then start the server on a GPU host with
`./serve.sh`.

### Step 0: Download model

Downloads `Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound` (~21 GB,
group_size=128) to the HuggingFace cache.

### Step 1: Working copy + MTP weights

Copies the checkpoint to `~/models/qwen36-35b-a100-int4` (dereferencing the
HF cache's symlinked blobs so the shared cache isn't mutated in place), then
registers the `model_extra_tensors.safetensors` MTP tensors in the index via
`patches/mtp-speculative/add-mtp-weights.py` (pure JSON/file-copy logic).

> If the checkpoint has no `model_extra_tensors.safetensors`, install.sh stops
> with an error. Speculative decoding is unconditional in `config.sh` — there
> is no fallback — so a checkpoint missing MTP weights needs fixing here at
> Step 1 (usually by re-running the download), not worked around at launch.

### Step 2: Pull the base vLLM image

```bash
apptainer pull vllm-qwen36-35b-a100.sif docker://vllm/vllm-openai:v0.24.0-cu129
```

(or whatever `--vllm-base` points to) — no source build, no Docker daemon.

### Step 3: Bake the overlay

```bash
apptainer overlay create --size 2048 vllm-qwen36-35b-a100-overlay.img
apptainer exec --overlay vllm-qwen36-35b-a100-overlay.img \
  --bind patches/int8-lm-head/patch_int8_lmhead.py:/opt/patch_int8_lmhead.py:ro \
  vllm-qwen36-35b-a100.sif \
  bash -c 'pip install --no-cache-dir fastsafetensors && python3 /opt/patch_int8_lmhead.py'
```

~1-2 min. Installs `fastsafetensors` and bakes in the INT8 LM Head v2 Triton
kernel directly into the overlay — no `--fakeroot`, no root, no sudo.
`install.sh` then re-enters the overlay read-only and verifies both landed.

### Launch (Step 4, on a GPU host)

```bash
./serve.sh
```

starts the server in the foreground (run it inside `tmux` for anything
long-lived), taking every parameter from `config.sh`. It expands to:

```bash
apptainer exec --nv \
  --overlay vllm-qwen36-35b-a100-overlay.img:ro \
  --bind ~/models:/models \
  vllm-qwen36-35b-a100.sif \
  vllm serve /models/qwen36-35b-a100-int4 --port 8000 \
    --served-model-name qwen \
    --max-model-len 65536 \
    --gpu-memory-utilization 0.9 \
    --load-format fastsafetensors \
    --enable-chunked-prefill \
    --override-generation-config '{"temperature":0.0,"top_p":1.0,"top_k":-1,"repetition_penalty":1.0}' \
    --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
```

(The serve flags come from `config.sh`'s `VLLM_SERVE_ARGS` — edit them there,
not here.) Model load + warmup takes ~5 min; then:

```bash
curl http://localhost:8000/health
```

### Shared machines: API key

The server has no authentication by default, and `vllm serve` listens on all
network interfaces. So on a shared cluster, anyone who can reach the GPU host
can use your server. To require a key, export one before starting the server
and before running the clients:

```bash
export VLLM_API_KEY=$(openssl rand -hex 16)   # or any secret string
./serve.sh                                    # the server reads VLLM_API_KEY
```

Apptainer passes your environment into the container, and vLLM reads
`VLLM_API_KEY` as if it were `--api-key`. The clients (`run.py`,
`run_dataset.py`, `examples/annotate_single.py`) send the same variable, so set
it in the client's shell too. `/health` stays open without a key.

If the clients run on the GPU host itself, you can also add
`--host 127.0.0.1` to `VLLM_SERVE_ARGS` in `config.sh` so the server is not
reachable from other machines at all.
