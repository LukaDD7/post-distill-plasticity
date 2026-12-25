#!/usr/bin/env bash
# M0 Dry-Run GPU Entrypoint (16 prompts: 8 math + 8 comp, n=8, 1xH200)
# Strictly enforces pre-flight smoke test, Job 1 -> Gate 1, Job 2 -> Gate 2, and CPU probe sanity checks.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
LAB_ROOT=$(cd "$REPO_ROOT/../.." && pwd)

PYTHON_BIN="${PDP_PYTHON:-$LAB_ROOT/envs/va-opd-qwen35-v090-cu132-r595-v1/bin/python}"
CUDA_HOME_DIR="${CUDA_HOME:-$LAB_ROOT/envs/cuda132-toolchain}"
CHECKPOINT_ID="t4_mopd_step351"
DATASET_PATH="$REPO_ROOT/artifacts/m0/t4_val_m0_16.parquet"
OUT_DIR="$REPO_ROOT/artifacts/m0/t4_mopd_step351"
N_ROLLOUTS=8
SEED=42
TEMPERATURE=1.0
TOP_P=0.95
MAX_NEW_TOKENS=8192
CHUNK_SIZE=256

while [[ $# -gt 0 ]]; do
    case "$1" in
        --checkpoint-id) CHECKPOINT_ID="$2"; shift 2 ;;
        --dataset) DATASET_PATH="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --n) N_ROLLOUTS="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --temperature) TEMPERATURE="$2"; shift 2 ;;
        --top-p) TOP_P="$2"; shift 2 ;;
        --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
        --chunk-size) CHUNK_SIZE="$2"; shift 2 ;;
        --python) PYTHON_BIN="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/m0_dry_run.log"
exec > >(tee -a "$LOG_FILE") 2>&1

trap 'rc=$?; echo "[M0][FAIL] Exited with status $rc at $(date -u +%FT%TZ)" >&2; exit $rc' ERR

echo "============================================================"
echo "[M0] Host: $(hostname) | Time: $(date -u +%FT%TZ)"
echo "[M0] Repo: $REPO_ROOT (commit: $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "[M0] Python: $PYTHON_BIN"
echo "[M0] Checkpoint: $CHECKPOINT_ID | Dataset: $DATASET_PATH | Out: $OUT_DIR"
echo "============================================================"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export NCCL_NVLS_ENABLE=0
export OMP_NUM_THREADS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

ENV_BIN="$(dirname -- "$PYTHON_BIN")"
export PATH="$ENV_BIN:$PATH"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$LAB_ROOT/.cache/flashinfer}"
mkdir -p "$FLASHINFER_WORKSPACE_BASE"

if [[ -d "$CUDA_HOME_DIR" ]]; then
    export CUDA_HOME="$CUDA_HOME_DIR"
    export PATH="$ENV_BIN:$CUDA_HOME/bin:$PATH"
    export LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib64/stubs:$CUDA_HOME/lib:$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:$CUDA_HOME/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

echo "[M0] Toolchain: ninja=$(command -v ninja || echo MISSING) nvcc=$(command -v nvcc || echo MISSING) flashinfer_cache=$FLASHINFER_WORKSPACE_BASE"

cd "$REPO_ROOT"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
else
    echo "[M0][FAIL] nvidia-smi not found; refusing to run GPU job on non-GPU host." >&2
    exit 1
fi

# Step 0: Pre-Flight CPU Smoke Test
echo "[M0] Step 0: Running pre-flight smoke test..."
"$PYTHON_BIN" tests/test_probes_smoke.py

# Ensure deterministic 16-prompt M0 dataset exists
if [[ ! -f "$DATASET_PATH" ]]; then
    echo "[M0] Materializing 16-prompt M0 subset at $DATASET_PATH..."
    "$PYTHON_BIN" mcp_jobs/prepare_m0_subset.py --out "$DATASET_PATH" --seed "$SEED"
fi

ROLLOUTS_PATH="$OUT_DIR/rollouts.parquet"
TOKEN_STATS_PATH="$OUT_DIR/token_stats.parquet"

# Step 1: Job 1 (rollout_passk)
echo "[M0] Step 1: Running Job 1 (rollout_passk, n=$N_ROLLOUTS)..."
"$PYTHON_BIN" mcp_jobs/job1_rollout_passk.py \
    --checkpoint-id "$CHECKPOINT_ID" \
    --dataset "$DATASET_PATH" \
    --out "$ROLLOUTS_PATH" \
    --n "$N_ROLLOUTS" \
    --temperature "$TEMPERATURE" \
    --top-p "$TOP_P" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --tensor-parallel-size 1 \
    --seed "$SEED"

# Gate 1: Verify rollouts invariants
echo "[M0] Gate 1: Verifying rollouts invariants (expected-n=$N_ROLLOUTS)..."
"$PYTHON_BIN" mcp_jobs/verify_invariants.py \
    --artifact "$ROLLOUTS_PATH" \
    --kind rollouts \
    --expected-n "$N_ROLLOUTS"

# Step 2: Job 2 (logprob_entropy, exact float32 full-vocab)
echo "[M0] Step 2: Running Job 2 (logprob_entropy, exact float32 full-vocab)..."
"$PYTHON_BIN" mcp_jobs/job2_logprob_entropy.py \
    --checkpoint-id "$CHECKPOINT_ID" \
    --dataset "$DATASET_PATH" \
    --rollouts "$ROLLOUTS_PATH" \
    --out "$TOKEN_STATS_PATH" \
    --max-rollouts-per-prompt "$N_ROLLOUTS" \
    --chunk-size "$CHUNK_SIZE"

# Gate 2: Verify token_stats invariants
echo "[M0] Gate 2: Verifying token_stats invariants..."
"$PYTHON_BIN" mcp_jobs/verify_invariants.py \
    --artifact "$TOKEN_STATS_PATH" \
    --kind token_stats

# Step 3: Downstream CPU Probe Sanity Check
echo "[M0] Step 3: Running downstream Probe A/B/C dry-run sanity checks..."
"$PYTHON_BIN" probes/support_matrix.py \
    --src "$ROLLOUTS_PATH" \
    --dst "$ROLLOUTS_PATH" \
    --ks 1,4,8 \
    --bootstrap 200 \
    --out "$OUT_DIR/probe_a_self_check.json"

"$PYTHON_BIN" probes/forking_covariance.py \
    --baseline "$TOKEN_STATS_PATH" \
    --out "$OUT_DIR/probe_b_m0.json"

"$PYTHON_BIN" probes/suffix_drift.py \
    --steps "0:$ROLLOUTS_PATH:$TOKEN_STATS_PATH" \
    --out "$OUT_DIR/probe_c_m0.json"

# Write completion receipt
"$PYTHON_BIN" - "$OUT_DIR" "$CHECKPOINT_ID" "$DATASET_PATH" "$ROLLOUTS_PATH" "$TOKEN_STATS_PATH" "$N_ROLLOUTS" "$SEED" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path
from mcp_jobs.common import atomic_write_json, file_sha256

out_dir = Path(sys.argv[1])
receipt = {
    "status": "passed",
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    "checkpoint_id": sys.argv[2],
    "dataset": str(Path(sys.argv[3]).resolve()),
    "dataset_sha256": file_sha256(Path(sys.argv[3])),
    "n_rollouts": int(sys.argv[6]),
    "seed": int(sys.argv[7]),
    "artifacts": {
        "rollouts": str(Path(sys.argv[4]).resolve()),
        "rollouts_sha256": file_sha256(Path(sys.argv[4])),
        "token_stats": str(Path(sys.argv[5]).resolve()),
        "token_stats_sha256": file_sha256(Path(sys.argv[5])),
    },
    "gates": {
        "smoke_test": "pass",
        "verify_rollouts": "pass",
        "verify_token_stats": "pass",
        "probes_abc_dry_check": "pass",
    },
}
atomic_write_json(out_dir / "m0_completed.json", receipt)
print("[M0][PASS] Receipt written to", out_dir / "m0_completed.json", flush=True)
PY
