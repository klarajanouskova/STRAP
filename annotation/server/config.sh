#!/usr/bin/env bash
# config.sh — single source of truth for the A100 Qwen deployment: where the
# model/.sif/overlay live, and the vLLM serve flags. Sourced by install.sh.
# Self-locating via BASH_SOURCE — just `source` it, no variables need to be set
# beforehand.
#
# Serves Intel's INT4 AutoRound checkpoint via Ampere-native Marlin kernels,
# plus MTP-2 speculative decoding and an INT8 LM-head Triton kernel (see
# README.md).

_A100_CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL_DIR="${HOME}/models/qwen36-35b-a100-int4"
FINAL_SIF="${_A100_CONFIG_DIR}/vllm-qwen36-35b-a100.sif"
OVERLAY_IMG="${_A100_CONFIG_DIR}/vllm-qwen36-35b-a100-overlay.img"
# Change if 8000 is already taken on your host.
PORT=8000

# Speculative decoding (MTP-2) is always on — no runtime toggle. install.sh's Step 1
# always tries to bake MTP weights into the checkpoint and warns loudly if a given
# AutoRound snapshot doesn't ship them; a checkpoint missing MTP weights is a Step 1
# problem to fix, not something to special-case here at launch.
#
# --max-model-len 65536 is more than enough for this pipeline's prompt + image:
# a normal annotation request never uses more than ~35k context tokens. Requests
# that grew past that were a symptom of the model hallucinating — describing
# roughly the same objects again and again — not of genuinely longer content.
VLLM_SERVE_ARGS=(
    --served-model-name qwen
    --max-model-len 65536
    --gpu-memory-utilization 0.9
    --load-format fastsafetensors
    --enable-chunked-prefill
    --override-generation-config '{"temperature":0.0,"top_p":1.0,"top_k":-1,"repetition_penalty":1.0}'
    --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
)
