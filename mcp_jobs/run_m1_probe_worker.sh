#!/usr/bin/env bash
# M1 Multi-GPU Probe Runner (8xH200 data-parallel shards for Job 1 + Job 2, or Job 4).
# Supports:
#   --mode rollout_and_entropy : 8-GPU sharded Job 1 -> merge -> Gate 1 -> 8-GPU sharded Job 2 -> merge -> Gate 2
#   --mode rollout_only        : 8-GPU sharded Job 1 -> merge -> Gate 1
#   --mode iso_entropy_rollout : 1-GPU Job 1B binary search T -> 8-GPU sharded Job 1 (n=64 at T_cal) -> merge -> Gate 1
#   --mode grad_geometry       : 1-GPU (or multi-checkpoint parallel on N GPUs) Job 4 -> Probe D
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
LAB_ROOT=$(cd "$REPO_ROOT/../.." && pwd)

PYTHON_BIN="${PDP_PYTHON:-$LAB_ROOT/envs/va-opd-qwen35-v090-cu132-r595-v1/bin/python}"
CUDA_HOME_DIR="${CUDA_HOME:-$LAB_ROOT/envs/cuda132-toolchain}"
MODE="rollout_and_entropy"
CHECKPOINT_ID="t4_mopd_step351"
CHECKPOINT_PATH=""
BASE_CHECKPOINT_ID="qwen3_vl_8b_base"
BASE_MEAN_ENTROPY=""
ALLOW_PG_SKIP_ON_COLLAPSE=0
DATASET_PATH="/inspire/hdd/global_user/mengweicheng-240108120092/lzy/fc-opd-storage/outputs/t4-targeted-rl-20261218/data"
OUT_DIR="$REPO_ROOT/artifacts/m1/$CHECKPOINT_ID"
ROLLOUTS_IN=""
NUM_GPUS=8
N_ROLLOUTS=64
ENTROPY_N=8
SEED=42
TEMPERATURE=1.0
TOP_P=0.95
MAX_NEW_TOKENS=8192
CHUNK_SIZE=256
BATCH_SIZE=64
SHARPNESS_DRAWS=8
SHARPNESS_SAMPLES=32

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        --checkpoint-id) CHECKPOINT_ID="$2"; shift 2 ;;
        --checkpoint-path) CHECKPOINT_PATH="$2"; shift 2 ;;
        --base-checkpoint-id) BASE_CHECKPOINT_ID="$2"; shift 2 ;;
        --base-mean-entropy) BASE_MEAN_ENTROPY="$2"; shift 2 ;;
        --allow-pg-skip-on-collapse) ALLOW_PG_SKIP_ON_COLLAPSE=1; shift 1 ;;
        --dataset) DATASET_PATH="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --rollouts-in) ROLLOUTS_IN="$2"; shift 2 ;;
        --num-gpus) NUM_GPUS="$2"; shift 2 ;;
        --n) N_ROLLOUTS="$2"; shift 2 ;;
        --entropy-n) ENTROPY_N="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --temperature) TEMPERATURE="$2"; shift 2 ;;
        --top-p) TOP_P="$2"; shift 2 ;;
        --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
        --chunk-size) CHUNK_SIZE="$2"; shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --sharpness-draws) SHARPNESS_DRAWS="$2"; shift 2 ;;
        --sharpness-samples) SHARPNESS_SAMPLES="$2"; shift 2 ;;
        --python) PYTHON_BIN="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "$OUT_DIR/shards"
LOG_FILE="$OUT_DIR/m1_${MODE}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

trap 'rc=$?; echo "[M1][FAIL] Mode=$MODE exited with status $rc at $(date -u +%FT%TZ)" >&2; exit $rc' ERR

echo "============================================================"
echo "[M1] Mode: $MODE | Checkpoint: $CHECKPOINT_ID | GPUs: $NUM_GPUS"
echo "[M1] Host: $(hostname) | Time: $(date -u +%FT%TZ)"
echo "[M1] Repo: $REPO_ROOT (commit: $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "[M1] Dataset: $DATASET_PATH | Out: $OUT_DIR"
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

echo "[M1] Toolchain: ninja=$(command -v ninja || echo MISSING) nvcc=$(command -v nvcc || echo MISSING) flashinfer_cache=$FLASHINFER_WORKSPACE_BASE"

cd "$REPO_ROOT"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
else
    echo "[M1] nvidia-smi unavailable (non-GPU host)"
fi

run_sharded_job1() {
    local temp_val="$1"
    local out_parquet="$2"
    echo "[M1] Launching $NUM_GPUS parallel shards of Job 1 (n=$N_ROLLOUTS, T=$temp_val)..."
    local pids=()
    local shard_files=()
    for ((i=0; i<NUM_GPUS; i++)); do
        local s_out="$OUT_DIR/shards/rollouts_shard_${i}.parquet"
        local s_log="$OUT_DIR/shards/rollouts_shard_${i}.log"
        local s_cache="/tmp/pdp_m1_${CHECKPOINT_ID}_shard_${i}"
        mkdir -p "$s_cache/vllm" "$s_cache/triton" "$s_cache/inductor"
        shard_files+=("$s_out")
        if [[ -f "$s_out" ]]; then
            echo "[M1] Shard $i already exists ($s_out), reusing."
            continue
        fi
        local ckpt_path_args=()
        if [[ -n "$CHECKPOINT_PATH" ]]; then
            ckpt_path_args+=(--checkpoint-path "$CHECKPOINT_PATH")
        fi
        CUDA_VISIBLE_DEVICES="$i" \
        VLLM_CACHE_ROOT="$s_cache/vllm" \
        TRITON_CACHE_DIR="$s_cache/triton" \
        TORCHINDUCTOR_CACHE_DIR="$s_cache/inductor" \
        "$PYTHON_BIN" mcp_jobs/job1_rollout_passk.py \
            --checkpoint-id "$CHECKPOINT_ID" \
            "${ckpt_path_args[@]}" \
            --dataset "$DATASET_PATH" \
            --out "$s_out" \
            --n "$N_ROLLOUTS" \
            --temperature "$temp_val" \
            --top-p "$TOP_P" \
            --max-new-tokens "$MAX_NEW_TOKENS" \
            --tensor-parallel-size 1 \
            --seed "$SEED" \
            --shard-idx "$i" \
            --num-shards "$NUM_GPUS" > "$s_log" 2>&1 &
        pids+=($!)
        sleep 3
    done

    local failed=0
    if [[ ${#pids[@]} -gt 0 ]]; then
        for pid in "${pids[@]}"; do
            if ! wait "$pid"; then
                failed=1
            fi
        done
    fi
    if [[ "$failed" -ne 0 ]]; then
        echo "[M1][FAIL] One or more Job 1 shards failed; check $OUT_DIR/shards/rollouts_shard_*.log" >&2
        for ((i=0; i<NUM_GPUS; i++)); do
            echo "--- tail rollouts_shard_${i}.log ---" >&2
            tail -n 20 "$OUT_DIR/shards/rollouts_shard_${i}.log" >&2 || true
        done
        exit 1
    fi

    echo "[M1] Merging $NUM_GPUS rollout shards -> $out_parquet"
    "$PYTHON_BIN" mcp_jobs/merge_shards.py \
        --inputs "${shard_files[@]}" \
        --out "$out_parquet" \
        --kind rollouts \
        --expected-n "$N_ROLLOUTS"

    echo "[M1] Gate 1: Running verify_invariants.py on $out_parquet"
    "$PYTHON_BIN" mcp_jobs/verify_invariants.py \
        --artifact "$out_parquet" \
        --kind rollouts \
        --expected-n "$N_ROLLOUTS"
}

run_sharded_job2() {
    local rollouts_pq="$1"
    local out_ts_pq="$2"
    echo "[M1] Launching $NUM_GPUS parallel shards of Job 2 (exact float32 full-vocab entropy, n=$ENTROPY_N)..."
    local pids=()
    local shard_files=()
    for ((i=0; i<NUM_GPUS; i++)); do
        local s_out="$OUT_DIR/shards/token_stats_shard_${i}.parquet"
        local s_log="$OUT_DIR/shards/token_stats_shard_${i}.log"
        shard_files+=("$s_out")
        if [[ -f "$s_out" ]]; then
            echo "[M1] Token stats shard $i already exists ($s_out), reusing."
            continue
        fi
        local ckpt_path_args=()
        if [[ -n "$CHECKPOINT_PATH" ]]; then
            ckpt_path_args+=(--checkpoint-path "$CHECKPOINT_PATH")
        fi
        CUDA_VISIBLE_DEVICES="$i" "$PYTHON_BIN" mcp_jobs/job2_logprob_entropy.py \
            --checkpoint-id "$CHECKPOINT_ID" \
            "${ckpt_path_args[@]}" \
            --dataset "$DATASET_PATH" \
            --rollouts "$rollouts_pq" \
            --out "$s_out" \
            --max-rollouts-per-prompt "$ENTROPY_N" \
            --chunk-size "$CHUNK_SIZE" \
            --shard-idx "$i" \
            --num-shards "$NUM_GPUS" > "$s_log" 2>&1 &
        pids+=($!)
    done

    local failed=0
    if [[ ${#pids[@]} -gt 0 ]]; then
        for pid in "${pids[@]}"; do
            if ! wait "$pid"; then
                failed=1
            fi
        done
    fi
    if [[ "$failed" -ne 0 ]]; then
        echo "[M1][FAIL] One or more Job 2 shards failed; check $OUT_DIR/shards/token_stats_shard_*.log" >&2
        for ((i=0; i<NUM_GPUS; i++)); do
            echo "--- tail token_stats_shard_${i}.log ---" >&2
            tail -n 20 "$OUT_DIR/shards/token_stats_shard_${i}.log" >&2 || true
        done
        exit 1
    fi

    echo "[M1] Merging $NUM_GPUS token_stats shards -> $out_ts_pq"
    "$PYTHON_BIN" mcp_jobs/merge_shards.py \
        --inputs "${shard_files[@]}" \
        --out "$out_ts_pq" \
        --kind token_stats

    echo "[M1] Gate 2: Running verify_invariants.py on $out_ts_pq"
    "$PYTHON_BIN" mcp_jobs/verify_invariants.py \
        --artifact "$out_ts_pq" \
        --kind token_stats
}

case "$MODE" in
    rollout_only)
        run_sharded_job1 "$TEMPERATURE" "$OUT_DIR/rollouts.parquet"
        ;;
    rollout_and_entropy)
        run_sharded_job1 "$TEMPERATURE" "$OUT_DIR/rollouts.parquet"
        run_sharded_job2 "$OUT_DIR/rollouts.parquet" "$OUT_DIR/token_stats.parquet"
        ;;
    iso_calibrate_only)
        CALIB_JSON="$OUT_DIR/iso_entropy_calibration.json"
        echo "[M1] Running Job 1B Iso-Entropy Calibration on GPU 0 (64 prompts)..."
        CALIB_ARGS=(
            --target-checkpoint-id "$CHECKPOINT_ID"
            --base-checkpoint-id "$BASE_CHECKPOINT_ID"
            --dataset "$DATASET_PATH"
            --n-math 32
            --n-comp 32
            --n-rollouts 2
            --top-p "$TOP_P"
            --max-new-tokens "$MAX_NEW_TOKENS"
            --chunk-size "$CHUNK_SIZE"
            --t-low 0.5
            --t-init 1.0
            --t-high 2.0
            --seed "$SEED"
            --out "$CALIB_JSON"
        )
        if [[ -n "$BASE_MEAN_ENTROPY" ]]; then
            CALIB_ARGS+=(--base-mean-entropy "$BASE_MEAN_ENTROPY")
        fi
        CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" mcp_jobs/job1b_iso_entropy_calibrate.py "${CALIB_ARGS[@]}"
        ;;
    iso_entropy_rollout)
        CALIB_JSON="$OUT_DIR/iso_entropy_calibration.json"
        if [[ ! -f "$CALIB_JSON" ]]; then
            echo "[M1] Running Job 1B Iso-Entropy Calibration on GPU 0 (64 prompts)..."
            CALIB_ARGS=(
                --target-checkpoint-id "$CHECKPOINT_ID"
                --base-checkpoint-id "$BASE_CHECKPOINT_ID"
                --dataset "$DATASET_PATH"
                --n-math 32
                --n-comp 32
                --n-rollouts 2
                --top-p "$TOP_P"
                --max-new-tokens "$MAX_NEW_TOKENS"
                --chunk-size "$CHUNK_SIZE"
                --t-low 0.5
                --t-init 1.0
                --t-high 2.0
                --seed "$SEED"
                --out "$CALIB_JSON"
            )
            if [[ -n "$BASE_MEAN_ENTROPY" ]]; then
                CALIB_ARGS+=(--base-mean-entropy "$BASE_MEAN_ENTROPY")
            fi
            CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" mcp_jobs/job1b_iso_entropy_calibrate.py "${CALIB_ARGS[@]}"
        fi
        CAL_TEMP=$("$PYTHON_BIN" -c "import json,sys; d=json.load(open('$CALIB_JSON')); assert d.get('converged'), f'Iso-entropy calibration did not converge: {d}'; print(d['best_temperature'])")
        echo "[M1] Calibrated temperature T=$CAL_TEMP -> launching Job 1B rollouts (n=$N_ROLLOUTS)..."
        run_sharded_job1 "$CAL_TEMP" "$OUT_DIR/rollouts.parquet"
        ;;
    grad_geometry)
        if [[ -z "$ROLLOUTS_IN" ]]; then
            echo "[M1][FAIL] --rollouts-in is required for mode=grad_geometry" >&2
            exit 2
        fi
        GRAD_JSON="$OUT_DIR/grad_stats_${CHECKPOINT_ID}.json"
        GRAD_EXTRA_ARGS=()
        if [[ -n "$CHECKPOINT_PATH" ]]; then
            GRAD_EXTRA_ARGS+=(--checkpoint-path "$CHECKPOINT_PATH")
        fi
        if [[ "$ALLOW_PG_SKIP_ON_COLLAPSE" -eq 1 ]]; then
            GRAD_EXTRA_ARGS+=(--allow-pg-skip-on-collapse)
        fi
        CUDA_VISIBLE_DEVICES="${M1_GPU_ID:-0}" "$PYTHON_BIN" mcp_jobs/job4_grad_geometry.py \
            --checkpoint-id "$CHECKPOINT_ID" \
            "${GRAD_EXTRA_ARGS[@]}" \
            --dataset "$DATASET_PATH" \
            --rollouts "$ROLLOUTS_IN" \
            --out "$GRAD_JSON" \
            --batch-size "$BATCH_SIZE" \
            --sharpness-draws "$SHARPNESS_DRAWS" \
            --sharpness-samples "$SHARPNESS_SAMPLES" \
            --chunk-size "$CHUNK_SIZE" \
            --seed "$SEED"
        "$PYTHON_BIN" probes/domain_geometry.py \
            --input "$GRAD_JSON" \
            --out "$OUT_DIR/probe_d_${CHECKPOINT_ID}.json"
        ;;
    *)
        echo "Unsupported --mode: $MODE" >&2
        exit 2
        ;;
esac

echo "[M1][PASS] Mode=$MODE Checkpoint=$CHECKPOINT_ID completed at $(date -u +%FT%TZ)"
