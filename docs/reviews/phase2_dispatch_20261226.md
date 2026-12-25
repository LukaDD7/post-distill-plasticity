# Phase-1 Closeout Patches + Phase-2 Causal Interventions Dispatch (`2026-12-26`)

**From**: Research Architect (Mac)  
**To**: Server `agy`  
**Base Commit**: `e56297d` (10/10 M1 GPU jobs + `phase1_gate_report` verified)  
**Status**: **Phase-1 GO NMI Confirmed**. Execute Track 1 (CPU, ~3 min) immediately and push; then launch Track 2 (Phase-2 Causal Interventions on T4 DAPO) in strict priority order.

## Track 1 — Phase-1 Closeout Patches (Pure CPU, ~3 min — Run & Push First)

Close the 4 remaining reviewer-proofing gaps from M1 using already-computed local artifacts (zero GPU cost):

### Patch 1A — Base vs. MOPD Probe C Positional & Depth Entropy
`probe_c_t4.json` covers T4 Steps `0/100/300` but omits `qwen3_vl_8b_base`. Run Probe C on the existing Base + MOPD parquets to confirm whether `4k_8k+` suffix entropy detonation (`3.45–4.95 nat`) is uniquely induced by MOPD and absent in Base:

```bash
python3 probes/suffix_drift.py \
  --steps -1:artifacts/m1/qwen3_vl_8b_base/rollouts.parquet:artifacts/m1/qwen3_vl_8b_base/token_stats.parquet \
          0:artifacts/m1/t4_mopd_step351/rollouts.parquet:artifacts/m1/t4_mopd_step351/token_stats.parquet \
  --out results/m1/probe_c_base_vs_mopd.json
```

### Patch 1B — Collapse Forensics Casebook (Quantitative Text Pathology + Excerpts)
Run our newly added CPU forensic script on `0/100/200/250/300.jsonl` to document the `chars/token` jump (`2.94 -> 5.88`), BPE loop taxonomy (`ToolStripMenuItem` / `Prostitunity` / `Câmara`), cross-step stratum migration matrix, and `</think>` tag schema:

```bash
python3 probes/inspect_collapse_samples.py \
  --steps 0,100,200,250,300 \
  --samples-per-group 5 \
  --out-json results/m1/probe_c_collapse_forensics.json \
  --out-md results/m1/probe_c_collapse_forensics.md
```

### Patch 1C — Step-300 `mean_logprob = -93.92` vs. `H < 1e-6` Sanity Audit
At `t4_dapo_step300`, `97.53%` of tokens have `H < 1e-6` while `37.03%` have `logprob < -50` (`mean_logprob = -93.92`). Write a lightweight audit script (`probes/audit_step300_logprob.py`) that inspects 10 collapsed `4k_8k+_trunc` rollouts from `artifacts/m1/t4_dapo_step300/{rollouts,token_stats}.parquet` and saves `results/m1/step300_logprob_audit.json`:
- Verify there is **no** off-by-one token shift or chat-template mismatch (compare against `0_2k_eos` rollouts in the exact same `t4_dapo_step300` parquet: confirm `0_2k_eos` has normal `mean_logprob` around `-0.1` to `-0.3`).
- Report per-stratum (`0_2k_eos` vs `4k_8k+_trunc`) `mean_logprob`, `frac_logprob_lt_neg50`, and `frac_entropy_lt_1e6` so we can verify whether the `-93.92` anomaly is strictly isolated to the degenerate BPE loop under extreme basin sharpness (`slope = 743.4`).

### Patch 1D — Disambiguate `active_var_zone_rate` Naming
In `results/m1/phase1_gate_report.md` (and report JSON), explicitly note the two definitions so downstream paper tables never conflict:
- `nonzero_var_rate` ($0 < p_i < 1$, from `rollouts_summary.json`): Base `62.33%` → MOPD `39.67%`
- `active_var_zone_rate` (strict active band from `probe_a_base_vs_mopd.json`): Base `39.33%` → MOPD `23.55%` (iso `21.63%`)

**Checkpoint**: Commit and push Track 1 outputs (`probe_c_base_vs_mopd.json`, `probe_c_collapse_forensics.{json,md}`, `step300_logprob_audit.json`) before launching long GPU training.

## Track 2 — Phase-2 Causal Interventions on T4 DAPO (8×H200 GPU)

### Pre-Flight Requirements (Mandatory Before Any Arm Launches)
1. Locate the exact baseline T4 DAPO training script/config used for `run-public-20261220-rolling/dapo/full` on the cluster.
2. Freeze **all** shared hyperparameters (`seed`, `lr`, `batch_size`, `n=8`, `max_response_length=8192`, `clip_ratio_high`, dataset, `t4_reward.compute_score`) and commit the exact baseline-vs-arm diff to `configs/phase2_t4_interventions.yaml`.
3. **Critical retention rule**: Save HF checkpoints at **`step 100, 150, 200, 250, 300`** (disable rolling deletion for these steps) and dump 600-prompt greedy validation JSONLs every 50 steps (`0, 50, 100, 150, 200, 250, 300`).
4. Horizon: **300 steps per arm** (matching the collapsed baseline). Implement any custom loss-masking / clipping hook cleanly under `interventions/` with unit tests before submitting to QZ.

### Strict Priority Order of Arms (Single-Variable Causal Isolation)

| Priority | Arm ID | Init Checkpoint | Single Controlled Intervention | Causal Question Tested |
| :---: | :--- | :--- | :--- | :--- |
| **P1** | **`I2_base_dapo`** | `qwen3_vl_8b_base` | Exact baseline T4 DAPO recipe (zero MOPD) | Is Step-200 BPE collapse (`ToolStripMenuItem`/`Câmara`) specifically caused by MOPD pre-conditioning, or does Base also collapse? |
| **P2** | **`C0_overlong_mask`** | `t4_mopd_step351` | Exact baseline T4 DAPO + standard overlong truncation loss masking (`loss_mask=0` on `truncated` rollouts) | Engineering kill-switch control: does pure truncation masking stop non-truncated `4k_8k+_eos` BPE collapse? |
| **P3** | **`I3a_tail_cov_gate`** | `t4_mopd_step351` | `C0` + **Top-0.1% Tail-Covariance Token Masking** (`loss_mask=0` on the top `q=0.001` tokens by $\|(\log\pi_\theta(y_t)-\overline{\log\pi})(\hat{A}_t-\bar{A})\|$ per batch; single-variable lever directly targeting Probe B's $\kappa_{0.001}=78.5 / \kappa_{0.0005}=116.1$) | Primary mechanism test: does suppressing extreme tail-covariance outliers prevent Step-100 fork collapse & Step-200 BPE attractor lock-in, unlocking `val acc > 80.5%`? |
| **P4** | **`I4_iso_temp_kl`** | `t4_mopd_step351` | `C0` + **Rollout $T = 0.8145$** (converged iso-entropy temp suppressing Step-0 suffix detonation) + light reverse-KL anchor (`beta_kl = 0.01` to `t4_mopd_step351`) | Basin/suffix stabilization test: does removing Step-0 suffix entropy inflation + anchoring basin curvature stop collapse without hurting peak accuracy? |

### Early-Stop / Safety Rules (Save GPU Hours)
- Do **not** abort an arm just because accuracy dips slightly at step 50; let it run to 300 steps unless `format_survival < 0.05` for two consecutive validation dumps (e.g., step 200 and step 250 both `< 5%`), in which case log the early stop and still run Probes B/C/D on the last saved healthy + collapsed checkpoints.

## Track 3 — Standardized Post-Run Probes (Run After Each Arm Finishes)

For every completed Phase-2 arm (`I2`, `C0`, `I3a`, `I4`):
1. Run `probes/parse_val_jsonl_curve.py` on its `0,50,100,150,200,250,300.jsonl` validation dumps.
2. Run **Probe B + Probe C + Probe D (`modules_pg` + `modules_nll` + basin sharpness)** on its saved checkpoints at `step 100`, `step 200`, and `step 300` (using the exact M1 `n=8` pipeline).
3. Update `results/phase2/phase2_summary.json` and `results/phase2/phase2_summary.md` and push after each arm finishes (never commit `.parquet` or model weights).

## Acceptance Criteria
- [ ] Track 1 pushed: `probe_c_base_vs_mopd.json`, `probe_c_collapse_forensics.{json,md}`, `step300_logprob_audit.json`
- [ ] `configs/phase2_t4_interventions.yaml` committed with exact baseline DAPO config diff + unit tests passing for `interventions/`
- [ ] Phase-2 arms executed in priority order (`P1 -> P2 -> P3 -> P4`), pushing validation curves and Probe B/C/D summaries as each arm completes
