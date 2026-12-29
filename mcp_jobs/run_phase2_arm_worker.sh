#!/usr/bin/env bash
# Phase-2 Causal Intervention 8xH200 Training Worker.
# Usage: bash mcp_jobs/run_phase2_arm_worker.sh --arm <ARM_ID>
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
LAB_ROOT=$(cd "$REPO_ROOT/../.." && pwd)

PYTHON_BIN="${PDP_PYTHON:-$LAB_ROOT/envs/va-opd-qwen35-v090-cu132-r595-v1/bin/python}"
CUDA_HOME_DIR="${CUDA_HOME:-$LAB_ROOT/envs/cuda132-toolchain}"
ARM_ID=""
NUM_GPUS=8
OUTPUT_ROOT="$LAB_ROOT/fc-opd-storage/outputs/phase2-t4-interventions-20261226"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arm) ARM_ID="$2"; shift 2 ;;
        --num-gpus) NUM_GPUS="$2"; shift 2 ;;
        --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
        --python) PYTHON_BIN="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "$ARM_ID" ]]; then
    echo "[Phase2][FAIL] --arm is required" >&2
    exit 2
fi

ARM_DIR="$OUTPUT_ROOT/$ARM_ID"
mkdir -p "$ARM_DIR"
LOG_FILE="$ARM_DIR/worker.log"
exec > >(tee -a "$LOG_FILE") 2>&1

trap 'rc=$?; echo "[Phase2][EXIT] Arm=$ARM_ID rc=$rc at $(date -u +%FT%TZ)" >&2; exit $rc' EXIT

TRAIN_LOG="$ARM_DIR/train.log"
TRAIN_LOG_INODE=0
TRAIN_LOG_OFFSET=0
if [[ -f "$TRAIN_LOG" ]]; then
    read -r TRAIN_LOG_INODE TRAIN_LOG_OFFSET < <(stat -c '%i %s' -- "$TRAIN_LOG")
fi
echo "[Phase2][ATTEMPT] started=$(date -u +%FT%TZ) inode=$TRAIN_LOG_INODE offset=$TRAIN_LOG_OFFSET"

echo "============================================================"
echo "[Phase2] Arm: $ARM_ID | GPUs: $NUM_GPUS"
echo "[Phase2] Host: $(hostname) | Time: $(date -u +%FT%TZ)"
echo "[Phase2] Repo: $REPO_ROOT (commit: $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "[Phase2] Output: $ARM_DIR"
echo "============================================================"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_DATASETS_CACHE="$ARM_DIR/hf_cache/datasets"
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export NCCL_NVLS_ENABLE=0
export OMP_NUM_THREADS=1

ENV_BIN="$(dirname -- "$PYTHON_BIN")"
export PATH="$ENV_BIN:$PATH"
if [[ -d "$CUDA_HOME_DIR" ]]; then
    export CUDA_HOME="$CUDA_HOME_DIR"
    export PATH="$ENV_BIN:$CUDA_HOME/bin:$PATH"
    export LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib64/stubs:$CUDA_HOME/lib:$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:$CUDA_HOME/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

df -h "$ARM_DIR"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader

cd "$REPO_ROOT"
"$PYTHON_BIN" interventions/phase2_launch.py \
    --config "$REPO_ROOT/configs/phase2_t4_interventions.yaml" \
    --arm "$ARM_ID" \
    --output-dir "$ARM_DIR" \
    --gpus "$NUM_GPUS" \
    --execute
