#!/usr/bin/env bash
# serve.sh — start the vLLM server on this (GPU) host, in the foreground.
# All parameters come from config.sh (model dir, .sif/overlay paths, port, serve
# flags) — edit them there. Run ./install.sh first; it builds everything this
# script needs.
#
# The process dies with your session — run it inside tmux (or under your
# scheduler) for anything long-lived. Ready when
# `curl http://localhost:<PORT>/health` returns HTTP 200 (~5 min model load).

set -euo pipefail

_SERVER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${_SERVER_DIR}/config.sh"   # MODEL_DIR, FINAL_SIF, OVERLAY_IMG, PORT, VLLM_SERVE_ARGS

[ -f "${FINAL_SIF}" ]   || { echo "error: ${FINAL_SIF} not found — run ./install.sh first" >&2; exit 1; }
[ -f "${OVERLAY_IMG}" ] || { echo "error: ${OVERLAY_IMG} not found — run ./install.sh first" >&2; exit 1; }
[ -d "${MODEL_DIR}" ]   || { echo "error: model dir ${MODEL_DIR} not found — run ./install.sh first" >&2; exit 1; }
command -v nvidia-smi >/dev/null 2>&1 \
    || echo "warning: nvidia-smi not found — 'apptainer exec --nv' needs a GPU host" >&2

exec apptainer exec --nv \
    --overlay "${OVERLAY_IMG}:ro" \
    --bind "$(realpath "$(dirname "${MODEL_DIR}")"):/models" \
    "${FINAL_SIF}" \
    vllm serve "/models/$(basename "${MODEL_DIR}")" \
    --port "${PORT}" \
    "${VLLM_SERVE_ARGS[@]}"
