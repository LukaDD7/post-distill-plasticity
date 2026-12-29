#!/usr/bin/env bash
# Phase-2 Track 3 Mechanism Probes Worker (8xH200).
# Runs sequential 8-GPU rollout_and_entropy (n=8, entropy_n=8) for each target step,
# then runs 1-GPU grad_geometry (Probe D) in parallel across separate GPUs.
# Usage: bash mcp_jobs/run_phase2_probes_worker.sh --arm I2_base_dapo --steps 100,200,300
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
LAB_ROOT=$(cd "$REPO_ROOT/../.." && pwd)

ARM_ID=""
STEPS_CSV="100,200,300"
NUM_GPUS=8
SEED=42
OUTPUT_ROOT="$LAB_ROOT/fc-opd-storage/outputs/phase2-t4-interventions-20261226"
DATASET_PATH="$LAB_ROOT/fc-opd-storage/outputs/t4-targeted-rl-20261218/data"
PROBE_OUT_ROOT=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arm) ARM_ID="$2"; shift 2 ;;
        --steps) STEPS_CSV="$2"; shift 2 ;;
        --num-gpus) NUM_GPUS="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
        --dataset) DATASET_PATH="$2"; shift 2 ;;
        --probe-out-root) PROBE_OUT_ROOT="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "$ARM_ID" ]]; then
    echo "[Phase2-Probes][FAIL] --arm is required" >&2
    exit 2
fi

if [[ -z "$PROBE_OUT_ROOT" ]]; then
    PROBE_OUT_ROOT="$REPO_ROOT/artifacts/phase2/$ARM_ID"
fi

IFS=',' read -r -a STEPS <<< "$STEPS_CSV"
mkdir -p "$PROBE_OUT_ROOT"
LOG_FILE="$PROBE_OUT_ROOT/phase2_probes_worker.log"
exec > >(tee -a "$LOG_FILE") 2>&1

trap 'rc=$?; echo "[Phase2-Probes][EXIT] Arm=$ARM_ID rc=$rc at $(date -u +%FT%TZ)" >&2; exit $rc' EXIT

echo "============================================================"
echo "[Phase2-Probes] Arm: $ARM_ID | Steps: ${STEPS[*]} | GPUs: $NUM_GPUS"
echo "[Phase2-Probes] Host: $(hostname) | Time: $(date -u +%FT%TZ)"
echo "[Phase2-Probes] Repo: $REPO_ROOT (commit: $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "[Phase2-Probes] Output: $PROBE_OUT_ROOT"
echo "============================================================"

CKPT_ROOT="$OUTPUT_ROOT/$ARM_ID/checkpoints"
for s in "${STEPS[@]}"; do
    ckpt="$CKPT_ROOT/global_step_${s}/actor/huggingface_merged"
    if [[ ! -d "$ckpt" ]]; then
        echo "[Phase2-Probes][FAIL] Missing HF checkpoint: $ckpt" >&2
        exit 1
    fi
done

WORKER_SH="$REPO_ROOT/mcp_jobs/run_m1_probe_worker.sh"

# Stage 1: Sequential 8-GPU rollout_and_entropy per step (n=8, exact float32 full-vocab entropy)
for s in "${STEPS[@]}"; do
    cid="${ARM_ID}_step${s}"
    ckpt="$CKPT_ROOT/global_step_${s}/actor/huggingface_merged"
    step_out="$PROBE_OUT_ROOT/step_${s}"
    if [[ -f "$step_out/rollouts.parquet" && -f "$step_out/token_stats.parquet" ]]; then
        echo "[Phase2-Probes] Stage 1 step=$s already complete ($step_out), skipping."
        continue
    fi
    echo "[Phase2-Probes] Stage 1 rollout_and_entropy: $cid"
    bash "$WORKER_SH" \
        --mode rollout_and_entropy \
        --checkpoint-id "$cid" \
        --checkpoint-path "$ckpt" \
        --dataset "$DATASET_PATH" \
        --out-dir "$step_out" \
        --num-gpus "$NUM_GPUS" \
        --n 8 \
        --entropy-n 8 \
        --seed "$SEED"
done

# Stage 2: Parallel 1-GPU grad_geometry (Probe D) across separate GPUs
pids=()
gpu_idx=0
for s in "${STEPS[@]}"; do
    cid="${ARM_ID}_step${s}"
    ckpt="$CKPT_ROOT/global_step_${s}/actor/huggingface_merged"
    step_out="$PROBE_OUT_ROOT/step_${s}"
    if [[ -f "$step_out/probe_d_${cid}.json" ]]; then
        echo "[Phase2-Probes] Stage 2 step=$s already complete ($step_out/probe_d_${cid}.json), skipping."
        continue
    fi
    echo "[Phase2-Probes] Stage 2 grad_geometry on GPU $gpu_idx: $cid"
    M1_GPU_ID="$gpu_idx" bash "$WORKER_SH" \
        --mode grad_geometry \
        --checkpoint-id "$cid" \
        --checkpoint-path "$ckpt" \
        --allow-pg-skip-on-collapse \
        --dataset "$DATASET_PATH" \
        --rollouts-in "$step_out/rollouts.parquet" \
        --out-dir "$step_out" \
        --num-gpus 1 \
        --batch-size 64 \
        --sharpness-draws 8 \
        --sharpness-samples 32 \
        --seed "$SEED" &
    pids+=($!)
    gpu_idx=$(( (gpu_idx + 1) % NUM_GPUS ))
done

failed=0
if [[ ${#pids[@]} -gt 0 ]]; then
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then
            failed=1
        fi
    done
fi
if [[ "$failed" -ne 0 ]]; then
    echo "[Phase2-Probes][FAIL] One or more grad_geometry workers failed." >&2
    exit 1
fi

echo "[Phase2-Probes][PASS] Arm=$ARM_ID steps=${STEPS[*]} completed at $(date -u +%FT%TZ)"
