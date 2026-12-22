#!/usr/bin/env bash
#
# install.sh — automated build pipeline for Qwen3.6-35B-A3B on A100 (Steps 0-3).
#
# A100 is Ampere (SM80): no native FP8 tensor cores, so FP8-hybrid checkpoint
# tricks buy nothing here — but Marlin (GPTQ INT4) is Ampere-native, so A100
# gets the *real* Marlin kernels vLLM ships out of the box, no source build
# required. MTP-2 speculative decoding and the INT8 LM Head v2 Triton kernel
# are pure Python/checkpoint tricks with no CUDA-arch dependency.
#
# The checkpoint this script downloads, Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound,
# is not an FP8 hybrid despite the name: its "mixed" refers to Intel's own
# AutoRound recipe of INT4 everywhere except MoE router/gate layers (kept at
# FP16 — standard practice, routers are small and precision-sensitive). No FP8
# involved, so it's a perfectly ordinary INT4/Marlin checkpoint on A100. (There
# is no plain "Intel/Qwen3.6-35B-A3B-int4-AutoRound" repo on HF — only the
# "-mixed-" name exists.)
#
# Uses Apptainer (not Docker) — no daemon and no root rights needed: the
# fastsafetensors + INT8 LM Head customizations are baked into a writable
# overlay image (apptainer overlay create + exec, works fully unprivileged).
#
# Steps:
#   0. Download Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound   (~21 GB)
#   1. Copy checkpoint + add MTP speculative decoding weights
#   2. Pull the base vLLM image as a .sif (vllm/vllm-openai:v0.24.0-cu129 by default --
#      see the VLLM_BASE_IMAGE comment below for why the version and CUDA tag are pinned)
#   3. Bake fastsafetensors + INT8 LM Head v2 patch into a writable overlay
#      (skipped if already baked)
#
# Flags:
#   --no-cache            Force a clean rebuild of the .sif and overlay.
#   --vllm-base <image>   Override the base vLLM image (default vllm/vllm-openai:v0.24.0-cu129 --
#                         newer vLLM breaks the INT8 LM Head patch and plain "latest"/
#                         "-cu130" tags need a CUDA 13.x driver, see VLLM_BASE_IMAGE).
#   -h | --help            Print this help and exit.
#
# Idempotent: re-running skips steps whose outputs already exist.
#
# NOTE: install.sh only builds; it needs Apptainer + internet (to download the
# checkpoint and pull the base image) but NOT a GPU. Run it on any host with
# Apptainer, then start the server on a GPU host with ./serve.sh. See README.md.

set -euo pipefail

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCHES_DIR="${PROJECT_DIR}/patches"         # vendored MTP + INT8 LM-head patches
INTEL_REPO="Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound"
# shellcheck disable=SC1091
source "${PROJECT_DIR}/config.sh"      # MODEL_DIR, FINAL_SIF, OVERLAY_IMG, PORT, VLLM_SERVE_ARGS
OVERLAY_SIZE_MB=2048
# Pinned to an exact version for two independent reasons:
#
# 1. CUDA: plain "latest" ships torch+cu130 (CUDA 13.0) -- a MAJOR version bump that
#    breaks on hosts whose driver predates CUDA 13 (as the A100 fleet this was built
#    on did). NVIDIA's "CUDA minor version compatibility" lets any 12.x driver run
#    any 12.x-built app, but never a 13.x one -- so stay on a "-cu12x" tag.
# 2. The INT8 LM Head patch string-matches _get_logits in
#    vllm/model_executor/layers/logits_processor.py as it exists in v0.24.0. vLLM
#    0.27 refactored that method (the quant apply moved into a new _apply_head
#    helper), which makes the patch fail with "pattern not found" on newer tags.
#
# v0.24.0 is the exact version the annotation runs used.
VLLM_BASE_IMAGE="vllm/vllm-openai:v0.24.0-cu129"
INT8_PATCH="${PROJECT_DIR}/patches/int8-lm-head/patch_int8_lmhead.py"

# ── Flags ─────────────────────────────────────────────────────────────────────
NO_CACHE=0
for arg in "$@"; do
    case "$arg" in
        --no-cache)     NO_CACHE=1 ;;
        --vllm-base)    echo "--vllm-base requires a value, e.g. --vllm-base=vllm/vllm-openai:v0.9.1" >&2; exit 2 ;;
        --vllm-base=*)  VLLM_BASE_IMAGE="${arg#--vllm-base=}" ;;
        -h|--help)
            sed -n '2,42p' "${BASH_SOURCE[0]}" | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "unknown flag: $arg (use --help)" >&2; exit 2 ;;
    esac
done

# ── Pretty output ─────────────────────────────────────────────────────────────
if [ -t 1 ]; then
    C_RED=$'\033[0;31m'; C_GRN=$'\033[0;32m'; C_YEL=$'\033[1;33m'
    C_BLU=$'\033[0;34m'; C_CYN=$'\033[0;36m'; C_DIM=$'\033[2m'; C_OFF=$'\033[0m'
else
    C_RED=""; C_GRN=""; C_YEL=""; C_BLU=""; C_CYN=""; C_DIM=""; C_OFF=""
fi

START_TS=$(date +%s)
STEP_TS=$START_TS
STEP_NUM=0
TOTAL_STEPS=6   # prereq + venv + Step 0 + Step 1 + Step 2 + Step 3

fmt_time() {
    local s=$1
    if [ "$s" -ge 3600 ]; then printf '%dh%02dm%02ds' $((s/3600)) $(((s%3600)/60)) $((s%60))
    elif [ "$s" -ge 60 ]; then printf '%dm%02ds' $((s/60)) $((s%60))
    else printf '%ds' "$s"; fi
}

log()  { echo "${C_BLU}[install]${C_OFF} $*"; }
note() { echo "${C_DIM}          $*${C_OFF}"; }
ok()   { echo "${C_GRN}[ ok ]${C_OFF}    $*"; }
warn() { echo "${C_YEL}[warn]${C_OFF}    $*"; }
err()  { echo "${C_RED}[err ]${C_OFF}    $*" >&2; }

step_begin() {
    STEP_NUM=$((STEP_NUM + 1))
    STEP_TS=$(date +%s)
    echo
    log "${C_CYN}▶ [${STEP_NUM}/${TOTAL_STEPS}] $1${C_OFF}"
    [ -n "${2:-}" ] && note "$2"
}

step_end() {
    local now elapsed total
    now=$(date +%s)
    elapsed=$((now - STEP_TS))
    total=$((now - START_TS))
    ok "step done in $(fmt_time $elapsed)  ${C_DIM}(total $(fmt_time $total))${C_OFF}"
}

step_skip() {
    local now total
    now=$(date +%s)
    total=$((now - START_TS))
    ok "step skipped: $1  ${C_DIM}(total $(fmt_time $total))${C_OFF}"
}

abort() { err "$1"; exit 1; }

# ── Prerequisites ─────────────────────────────────────────────────────────────
step_begin "Checking prerequisites" "scans for everything needed; prints exact install commands and exits if anything is missing"

missing=()
have_check() {
    local label="$1" present="$2" fix="$3"
    if [ "$present" = "1" ]; then
        echo "  ${C_GRN}✓${C_OFF} ${label}"
    else
        echo "  ${C_RED}✗${C_OFF} ${label}   ${C_DIM}— missing${C_OFF}"
        missing+=("${label}"$'\t'"${fix}")
    fi
}

present=0; command -v python3 >/dev/null 2>&1 && present=1
have_check "python3" "$present" "sudo apt update && sudo apt install -y python3"

present=0
if command -v python3 >/dev/null 2>&1 && python3 -c 'import venv, ensurepip' 2>/dev/null; then
    present=1
fi
have_check "python3-venv + ensurepip" "$present" "sudo apt install -y python3-venv python3-pip"

present=0; command -v curl >/dev/null 2>&1 && present=1
have_check "curl" "$present" "sudo apt install -y curl"

present=0; command -v apptainer >/dev/null 2>&1 && present=1
have_check "apptainer (binary on PATH)" "$present" \
    "Install Apptainer: https://apptainer.org/docs/admin/main/installation.html (on HPC clusters, check your module system)"

if [ "$present" = "1" ]; then
    note "apptainer version: $(apptainer version 2>/dev/null)"
    if apptainer config fakeroot --help >/dev/null 2>&1 && ! grep -q "^${USER}:" /etc/subuid 2>/dev/null; then
        note "no /etc/subuid entry for \$USER — fakeroot builds aren't available, but that's fine:"
        note "this script only uses 'apptainer pull' + 'apptainer overlay', neither needs fakeroot"
    fi
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "  ${C_GRN}✓${C_OFF} nvidia-smi found (needed for --nv at launch time)"
else
    echo "  ${C_YEL}~${C_OFF} nvidia-smi not found on this host   ${C_DIM}— OK for build, required for launch${C_OFF}"
    note "launch (apptainer exec --nv ...) must run on a GPU node; this build step doesn't need one"
fi

present=0
[ -f "${PATCHES_DIR}/mtp-speculative/add-mtp-weights.py" ] && present=1
have_check "MTP patch at ${PATCHES_DIR}/mtp-speculative/add-mtp-weights.py" "$present" \
    "Ensure server/patches/ is intact"

need_gb=60
free_gb=$(df -BG "${HOME}" 2>/dev/null | awk 'NR==2 {gsub("G","",$4); print $4}')
free_gb=${free_gb:-0}
if [ "$free_gb" -ge "$need_gb" ]; then
    echo "  ${C_GRN}✓${C_OFF} free disk in \$HOME: ${free_gb} GB (need ~${need_gb})"
else
    echo "  ${C_YEL}~${C_OFF} free disk in \$HOME: ${free_gb} GB   ${C_DIM}— recommended ${need_gb} GB, will try anyway${C_OFF}"
fi

if [ "${#missing[@]}" -gt 0 ]; then
    echo
    err "${#missing[@]} prerequisite(s) missing. Please install them and re-run ./install.sh:"
    echo
    n=1
    for item in "${missing[@]}"; do
        what="${item%%$'\t'*}"
        fix="${item#*$'\t'}"
        echo "  ${C_YEL}${n}.${C_OFF} ${what}"
        echo "     ${C_CYN}${fix}${C_OFF}"
        n=$((n + 1))
    done
    echo
    err "Install the item(s) above, then re-run ./install.sh."
    exit 1
fi

note "all prerequisites OK"
step_end

# ── venv + host-side deps ─────────────────────────────────────────────────────
step_begin "Setting up Python venv and host-side deps" \
           "python3 -m venv .venv && pip install huggingface_hub  (no torch/safetensors needed — no hybrid checkpoint step here)"

py_minor_ok() {
    "$1" -c 'import sys; sys.exit(0 if sys.version_info[:2] >= (3, 8) else 1)' 2>/dev/null
}

# Some clusters' bare `python3` is ancient (3.6-era) — too old for a current huggingface_hub
# (pip silently resolves to huggingface_hub==0.4.0, which predates the `hf` CLI and is
# broken on 3.6 anyway, missing the stdlib `dataclasses` backport). Load a real interpreter
# via the Lmod module system, when present, instead of trusting whatever `python3` happens
# to resolve to.
if ! py_minor_ok python3 && command -v module >/dev/null 2>&1; then
    best_py_module=$(module -t avail Python/ 2>&1 | grep -E '^Python/3\.' | grep -v -- '-bare' | sort -V | tail -1)
    if [ -n "$best_py_module" ]; then
        note "system python3 is $(python3 --version 2>&1 | awk '{print $2}') (too old) — loading module ${best_py_module}"
        # NOTE: must run directly, not through a pipe/$(...) — `module load` is a shell
        # function that mutates PATH etc. in the *current* shell; piping it (as this line
        # used to) forks a subshell and silently discards the environment change.
        module load "$best_py_module" || true
    fi
fi
py_minor_ok python3 \
    || abort "no Python >= 3.8 available (system python3 is $(python3 --version 2>&1 | awk '{print $2}')) — 'module load Python/<version>' before running this script"

cd "${PROJECT_DIR}"
if [ -d .venv ] && ! py_minor_ok .venv/bin/python3; then
    warn "existing .venv was built with a pre-3.8 Python — deleting and recreating it"
    rm -rf .venv
fi
if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -U pip
pip install -q huggingface_hub
note "venv: $(python3 -c 'import sys;print(sys.prefix)') (python $(python3 --version 2>&1 | awk '{print $2}'))"
note "hf:   $(hf --version 2>/dev/null || echo 'not present')"
step_end

# ── Step 0: hf download ───────────────────────────────────────────────────────
step_begin "Step 0 — Downloading ${INTEL_REPO}" \
           "INT4 AutoRound checkpoint (\"mixed\" = Intel's mixed-bit-width recipe: INT4 main weights + FP16 MoE router gates, not an FP8 hybrid), ~21 GB first time; cached: instant"

hf download "${INTEL_REPO}"
INTEL_DIR=$(hf download "${INTEL_REPO}" --quiet)
[ -d "$INTEL_DIR" ] || abort "INTEL_DIR not found after hf download: '${INTEL_DIR}' is not a directory. Check your HF cache config (HF_HOME, HF_HUB_CACHE)."
note "INTEL_DIR=${INTEL_DIR}"
# Speculative decoding is always on (config.sh's --speculative-config), so missing
# MTP weights are fatal here, before Step 1 copies ~21 GB, rather than a server
# that fails at launch. The Intel checkpoint ships them in
# model_extra_tensors.safetensors; if that file is missing, the download is
# incomplete or not the checkpoint this setup was built for.
[ -f "${INTEL_DIR}/model_extra_tensors.safetensors" ] \
    || abort "no model_extra_tensors.safetensors in ${INTEL_DIR}: no MTP weights, which config.sh's --speculative-config requires. Check that ${INTEL_REPO} downloaded completely (re-run 'hf download ${INTEL_REPO}')."
step_end

# ── Step 1: working copy + MTP weights ────────────────────────────────────────
add_mtp_weights() {
    python "${PATCHES_DIR}/mtp-speculative/add-mtp-weights.py" \
        --source "${INTEL_DIR}" \
        --target "${MODEL_DIR}"
}

if [ -f "${MODEL_DIR}/model_extra_tensors.safetensors" ] \
    && grep -q '"mtp\.' "${MODEL_DIR}/model.safetensors.index.json" 2>/dev/null; then
    STEP_NUM=$((STEP_NUM + 1))
    step_skip "Step 1 — working copy + MTP weights already present at ${MODEL_DIR}"
elif [ -d "${MODEL_DIR}" ] && [ -f "${MODEL_DIR}/model.safetensors.index.json" ]; then
    step_begin "Step 1 — Adding MTP speculative decoding weights" \
               "${MODEL_DIR} already populated — just registering MTP tensors"
    add_mtp_weights
    step_end
else
    step_begin "Step 1 — Copying checkpoint + adding MTP speculative decoding weights" \
               "cp -rL ${INTEL_DIR} -> ${MODEL_DIR} (~21 GB, dereferences the HF cache's symlinked blobs so we don't mutate the shared cache), then registers MTP tensors"
    mkdir -p "$(dirname "${MODEL_DIR}")"
    rm -rf "${MODEL_DIR}.tmp"
    cp -rL "${INTEL_DIR}" "${MODEL_DIR}.tmp"
    mv "${MODEL_DIR}.tmp" "${MODEL_DIR}"
    add_mtp_weights
    step_end
fi

# ── --no-cache: nuke the .sif and overlay ─────────────────────────────────────
if [ "$NO_CACHE" = "1" ]; then
    log "${C_YEL}--no-cache: removing existing .sif and overlay${C_OFF}"
    rm -f "${FINAL_SIF}" "${OVERLAY_IMG}"
    note "both will be rebuilt from scratch below"
fi

# ── Step 2: pull the base vLLM image as a .sif ────────────────────────────────
if [ -f "${FINAL_SIF}" ]; then
    STEP_NUM=$((STEP_NUM + 1))
    step_skip "Step 2 — ${FINAL_SIF} already present (pass --no-cache to re-pull)"
else
    step_begin "Step 2 — Pulling base vLLM image: docker://${VLLM_BASE_IMAGE}" \
               "apptainer converts the OCI image straight to a .sif — no Docker daemon involved"
    apptainer pull "${FINAL_SIF}" "docker://${VLLM_BASE_IMAGE}"
    step_end
fi

# ── Step 3: bake fastsafetensors + INT8 LM Head v2 patch into an overlay ──────
overlay_is_patched() {
    [ -f "${OVERLAY_IMG}" ] || return 1
    apptainer exec --overlay "${OVERLAY_IMG}:ro" "${FINAL_SIF}" \
        python3 -c "
import fastsafetensors  # noqa: F401
import vllm.model_executor.layers.logits_processor as m
assert 'DGX_SPARK_INT8_LMHEAD_V2' in open(m.__file__).read()
" >/dev/null 2>&1
}

if overlay_is_patched; then
    STEP_NUM=$((STEP_NUM + 1))
    step_skip "Step 3 — ${OVERLAY_IMG} already has fastsafetensors + INT8 LM Head v2 (delete it or pass --no-cache to rebake)"
else
    step_begin "Step 3 — Baking fastsafetensors + INT8 LM Head v2 into overlay" \
               "no Docker layer, no fakeroot — apptainer overlay create + exec write straight into a backing image. ~1-2 min."
    [ -f "${OVERLAY_IMG}" ] || apptainer overlay create --size "${OVERLAY_SIZE_MB}" "${OVERLAY_IMG}"
    apptainer exec \
        --overlay "${OVERLAY_IMG}" \
        --bind "${INT8_PATCH}:/opt/patch_int8_lmhead.py:ro" \
        "${FINAL_SIF}" \
        bash -c '
            set -euo pipefail
            pip install --no-cache-dir fastsafetensors 2>/tmp/pip-err.log \
                || pip install --no-cache-dir --break-system-packages fastsafetensors
            python3 /opt/patch_int8_lmhead.py
        '
    overlay_is_patched \
        || abort "overlay verification failed after baking — fastsafetensors or the INT8 LM Head patch did not apply. Check the output above."
    step_end
fi

# ── Done ──────────────────────────────────────────────────────────────────────
TOTAL=$(( $(date +%s) - START_TS ))
echo
echo "${C_GRN}════════════════════════════════════════════════════════════════════${C_OFF}"
ok "All build steps complete in $(fmt_time $TOTAL)"
echo "${C_GRN}════════════════════════════════════════════════════════════════════${C_OFF}"
echo
log "Image (base, read-only):"
echo "   ${FINAL_SIF}  ($(du -h "${FINAL_SIF}" 2>/dev/null | cut -f1))"
echo
log "Overlay (fastsafetensors + INT8 LM Head v2 patch):"
echo "   ${OVERLAY_IMG}  ($(du -h "${OVERLAY_IMG}" 2>/dev/null | cut -f1))"
echo
log "Model:"
echo "   ${MODEL_DIR}"
echo

# ── Next: launch ──────────────────────────────────────────────────────────────
log "Next: start the server on a GPU host with ${C_CYN}./serve.sh${C_OFF}"
note "It runs in the foreground (use tmux for long runs) and is ready after ~5 min,"
note "when  curl http://localhost:${PORT}/health  returns HTTP 200."
