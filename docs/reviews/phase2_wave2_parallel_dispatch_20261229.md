# Phase-2 Wave-2 Parallel Dispatch (`2026-12-29`)

**From**: Research Architect (Mac)  
**To**: Server `agy`  
**Base Commit**: `b5fbfa0` (P1 `I2_base_dapo` completed through Step 300; historical `t4_dapo_step100` B6 synced)  
**Execution Mode**: **Parallel Launch** — all 4 GPU tracks below write to isolated output directories and have zero mutual dependencies. Submit concurrently on separate 8×H200 jobs up to available cluster concurrency.

## Status Recap (`b5fbfa0`)

- **P1 (`I2_base_dapo`)**: Training & 600-prompt greedy validation **completed** (`59.83% -> 75.33%`, `fmt 99.67%`, `mean_tok 446`, `4k_8k+ 0.33%`, zero collapse). HF exports ready at Steps `100, 150, 200, 250, 300`.
- **Historical `t4_dapo_step100` B6**: Verified 48/48 shards (`6-task acceptance avg = 61.36`, beating `ISO+MOPD 60.80` by `+0.56 pp`, ReMI `58.19%`).

## Parallel Track A — P1 Mechanism Probes (`I2_base_dapo`, Steps 100 / 200 / 300)

Run the exact M1 `n=8` Probe B + Probe C + Probe D (`modules_pg` + `modules_nll` + basin sharpness) pipeline on the already-exported P1 HF checkpoints:

- `.../phase2-t4-interventions-20261226/I2_base_dapo/checkpoints/global_step_100/actor/huggingface_merged`
- `.../phase2-t4-interventions-20261226/I2_base_dapo/checkpoints/global_step_200/actor/huggingface_merged`
- `.../phase2-t4-interventions-20261226/I2_base_dapo/checkpoints/global_step_300/actor/huggingface_merged`

**Goal**: Complete the `Base + DAPO` vs. `MOPD + DAPO` paired dynamical comparison (`fork_token_fraction`, `logical_fork` entropy, $\kappa_{0.001}/\kappa_{0.0005}$, suffix drift, basin sharpness $\Delta L/L_0$, RLVR PG alignment).

## Parallel Tracks B / C / D — Phase-2 Causal Intervention Training (3 Independent 8×H200 Jobs)

All three arms start from `t4_mopd_step351` and write to isolated directories under `.../outputs/phase2-t4-interventions-20261226/<ARM_ID>`. Launch in parallel (if cluster quota caps concurrency at 2–3 jobs, prioritize `P1 Probes` + `P2` + `P3`, then `P4`):

| Parallel Job | Priority | Arm ID | Command | Causal Question |
| :---: | :---: | :--- | :--- | :--- |
| **Job B** | **P2** | `C0_overlong_mask` | `bash mcp_jobs/run_phase2_arm_worker.sh --arm C0_overlong_mask` | Engineering control: does pure truncation masking stop non-truncated `4k_8k+_eos` BPE collapse? |
| **Job C** | **P3** | `I3a_tail_cov_gate` | `bash mcp_jobs/run_phase2_arm_worker.sh --arm I3a_tail_cov_gate` | Primary mechanism fix: does masking top-0.1% tail-covariance tokens prevent collapse and unlock `val acc > 80.5%`? |
| **Job D** | **P4** | `I4_iso_temp_kl` | `bash mcp_jobs/run_phase2_arm_worker.sh --arm I4_iso_temp_kl` | Basin/suffix stabilization: does rollout $T^*=0.8145$ + light reverse-KL (`0.01`) stop collapse without hurting peak? |

### Pre-Launch Engineering Check (Carry Over P1 Recovery Hardening)
- In `b5fbfa0`, `I2_base_dapo` enabled `dapo_drain_timeout_seconds: 2700` and `math_reward_in_process: true` (plus intermediate recovery checkpoints) to prevent reward-worker timeout/hangs during long steps.
- Before submitting `C0_overlong_mask`, `I3a_tail_cov_gate`, and `I4_iso_temp_kl`, verify whether those same stability flags should be enabled on P2/P3/P4 in `configs/phase2_t4_interventions.yaml` (keeping all RL/algorithm hyperparameters 100% frozen).
- Retain HF exports at `step 100, 150, 200, 250, 300` and dump 600-prompt greedy validation JSONLs every 50 steps (`0, 50, 100, 150, 200, 250, 300`).
- Apply the existing early-stop guard strictly (`format_survival < 0.05` for 2 consecutive validation dumps at `step >= 100`).

## Incremental Reporting & B6 Gate

1. **Push incrementally as each job finishes** (do not wait for all 4 jobs):
   - Run `probes/parse_val_jsonl_curve.py` and `probes/summarize_phase2.py`, updating `results/phase2/<ARM_ID>/val_jsonl_curve.json` and `results/phase2/phase2_summary.{json,md}` (never commit `.parquet` or model weights).
2. **Post-training Track 3 Probes**: As each of `C0_overlong_mask`, `I3a_tail_cov_gate`, and `I4_iso_temp_kl` finishes, run Probe B + Probe C + Probe D on its saved `step 100`, `step 200`, and `step 300` checkpoints and push updates.
3. **Formal B6 Promotion Rule**: If `I3a_tail_cov_gate` or `I4_iso_temp_kl` remains healthy through Step 300 and exceeds the `78.50%` greedy validation peak (or `78.28%` equal-domain mean), queue `project15-think-seed43-v1` formal 7-task B6 evaluation on its best validation checkpoint.
