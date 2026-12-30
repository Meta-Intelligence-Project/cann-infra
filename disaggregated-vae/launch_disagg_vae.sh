#!/usr/bin/env bash
set -euo pipefail

# Parameterized launcher for Out-of-Process Disaggregated Async VAE + 8-NPU DiT FSDP2 training.
# Usage:
#   VEOMNI_REPO=/path/to/Causal-WAM-Veomni \
#   VAE_PATH=/path/to/Cosmos3-Edge/vae \
#   bash launch_disagg_vae.sh <NUM_VAE:4|8> <TRAIN_YAML> <OUTPUT_DIR>

NUM_VAE=${1:?Usage: launch_disagg_vae.sh <NUM_VAE:4|8> <TRAIN_YAML> <OUTPUT_DIR>}
YAML_CFG=${2:?Missing TRAIN_YAML}
OUT_DIR=${3:?Missing OUTPUT_DIR}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VEOMNI_REPO="${VEOMNI_REPO:?Set VEOMNI_REPO=/path/to/Causal-WAM-Veomni}"
VAE_PATH="${VAE_PATH:?Set VAE_PATH=/path/to/Cosmos3-Edge/vae}"
VAE_SERVICE_PY="${VAE_SERVICE_PY:-${SCRIPT_DIR}/vae_async_service.py}"
PY="${PYTHON:-$(command -v python3)}"
DIT_DEVICES="${DIT_DEVICES:-8,9,10,11,12,13,14,15}"
NPROC_DIT="${NPROC_DIT:-8}"

export PYTHONPATH="${VEOMNI_REPO}:${PYTHONPATH:-}"
export CAUSAL_WAM_ASCENDC="${CAUSAL_WAM_ASCENDC:-1}"
export COSMOS3_VAE_BATCH_SIZE="${COSMOS3_VAE_BATCH_SIZE:-8}"

VAE_PIDS=()
SOCK_LIST=""
cleanup() {
    for pid in "${VAE_PIDS[@]:-}"; do
        kill -9 "$pid" 2>/dev/null || true
    done
    rm -f /tmp/c3_vae_*.sock 2>/dev/null || true
}
trap cleanup EXIT

rm -f /tmp/c3_vae_*.sock
for ((i=0; i<NUM_VAE; i++)); do
    SOCK="/tmp/c3_vae_${i}.sock"
    ASCEND_RT_VISIBLE_DEVICES=$i "$PY" "$VAE_SERVICE_PY" \
        --sock "$SOCK" \
        --vae-path "$VAE_PATH" \
        --device-id 0 --dtype bfloat16 \
        > "/tmp/c3_vae_${i}.log" 2>&1 &
    VAE_PIDS+=($!)
    if [ -z "$SOCK_LIST" ]; then SOCK_LIST="$SOCK"; else SOCK_LIST="${SOCK_LIST},${SOCK}"; fi
done

echo "[Disagg-VAE] Waiting for $NUM_VAE VAE server sockets..."
for ((i=0; i<NUM_VAE; i++)); do
    for ((w=0; w<600; w++)); do
        [ -S "/tmp/c3_vae_${i}.sock" ] && break
        sleep 0.1
    done
    if [ ! -S "/tmp/c3_vae_${i}.sock" ]; then
        echo "ERROR: VAE server $i failed to start. Check /tmp/c3_vae_${i}.log" >&2
        exit 1
    fi
done
echo "[Disagg-VAE] All $NUM_VAE VAE servers READY: $SOCK_LIST"

mkdir -p "$OUT_DIR"
cd "$VEOMNI_REPO"
ASCEND_RT_VISIBLE_DEVICES="$DIT_DEVICES" \
PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}" \
MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-2}" \
COSMOS3_VAE_PARALLEL_MODE=offload_server \
COSMOS3_VAE_SERVER_SOCKS="$SOCK_LIST" \
torchrun --standalone --nproc_per_node="$NPROC_DIT" \
    tasks/train_causal_cosmos3.py "$YAML_CFG" \
    --train.checkpoint.output_dir "$OUT_DIR"
