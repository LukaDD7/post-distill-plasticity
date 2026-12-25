# Coding Agent (`agy`) Implementation & Phase-1 Runbook v0.2

**Purpose**: Zero-ambiguity execution contract for CPU-side `agy` orchestrating GPU jobs via MCP. Follow every schema, CLI flag, and gate verbatim—do NOT improvise formulas, approximate full-vocabulary entropy silently, or skip dry-runs.

## 1. Grounded T4 Baseline Assets (Reuse from `HW-SFT-RL-Eval`)

- **Evaluation / Probe Dataset**: Held-out T4 validation set (**600 prompts**: `320 math` + `280 comp`), deterministic `sample_id` = first 16 hex chars of `SHA256(dataset_name + "::" + prompt_id)`.
- **Verifier**: Reuse the exact binary `<answer>...</answer>` extractor and grader from `HW-SFT-RL-Eval/src/dual_track_opd/training/t4_reward.py` (never rewrite a custom regex grader).
- **Primary Checkpoints (Phase 1 First Wave)**:
  1. `t4_mopd_step351` (Step 0 before RL: val `74.98%`)
  2. `t4_dapo_step100` (Peak val `78.28%`, format `98.83%`)
  3. `t4_dapo_step200` (Collapse onset: val `54.38%`, format `62.50%`)
  4. `t4_dapo_step250` (Full collapse: val `22.86%`, format `25.50%`)
- **Required Controls (Phase 1 Second Wave)**: Base Qwen3-VL-8B, RS-SFT baseline, `M3OPD-Reasoner` (Qwen3.5-9B), and a non-Qwen multimodal family (**Gemma 4** `E4B`/`31B` or **InternVL**).

## 2. Exact GPU MCP Job Contracts (4 Jobs Only)

### Job 1: `rollout_passk` (Feeds Probe A & Probe C)
- **GPU Payload**: vLLM generation on the 600-prompt val set (`max_new_tokens=8192`, `top_p=0.95`).
  - Run 1A (Standard): `temperature=1.0`, `n=64` on `t4_mopd_step351` and `Base` (and `n=8` on `t4_dapo_step{100,200,250}`).
  - Run 1B (Iso-Entropy Calibration — Mandatory for Probe A): Tune `temperature > 1.0` on `t4_mopd_step351` via binary search on a 64-prompt subset until mean token entropy matches `Base` within `±0.01` nat, then run `n=64` rollouts.
- **Required Output**: `rollouts.parquet` (or `.jsonl`) with exact columns: `sample_id`, `domain`, `checkpoint_id`, `rollout_idx`, `response_text`, `response_tokens`, `truncated`, `format_valid`, `correct`.

### Job 2: `logprob_entropy` (Feeds Probe B & Probe C)
- **GPU Payload**: Single teacher-forced forward pass over saved rollouts (`n=8` per prompt) to record exact full-vocabulary entropy $H_t = -\sum_{v\in\mathcal{V}} p_v \log p_v$ and chosen-token $\log \pi_\theta(y_t|x,y_{<t})$ in `float32`.
  - **Hard Rule**: Compute exact full-vocab entropy in PyTorch (`torch.distributions.Categorical(logits=...).entropy()`), NEVER top-$k$ approximation.
  - Also export `token_text` (decoded single token string) and group-normalized `advantage` (computed from the `n=8` binary rewards of the same prompt: `(r_i - mean(r)) / (std(r) + 1e-8)`).
- **Required Output**: `token_stats.parquet` with exact columns: `sample_id`, `checkpoint_id`, `rollout_idx`, `token_pos`, `token_text`, `logprob`, `entropy`, `advantage`.

### Job 3: `counterfactual_branch` (Optional Refinement for Probe B)
- **GPU Payload**: On 100 randomly sampled Top-20% high-entropy positions (50 `logical_fork` + 50 `lexical_surface`), force-decode Top-1 vs Top-2 token and roll out 64 continuation tokens at `temperature=0.0`. Record whether the two continuations diverge in semantic embedding / final answer.

### Job 4: `grad_geometry` (Feeds Probe D)
- **GPU Payload**: Zero optimizer mutation. Sample two disjoint mini-batches (`B=64` prompts each, fixed seeds) per domain (`math`, `comp`).
  - Compute per-module flattened gradients separately for 4 module groups: `vision_projector`, `early_attn` (layers 0–7), `late_mlp` (last 8 layers), and `lm_head`.
  - Export within-domain self-cosine $\Gamma_{d,d}^{\text{self}}$, cross-domain cosine $\Gamma_{d,d'}$, and total response token counts per domain.
  - Compute **Filter-Wise Relative-Norm Basin Sharpness**: for $\rho \in \{0.005, 0.01, 0.02\}$, draw `K=8` random Gaussian perturbations normalized per layer ($\|\epsilon_l\|_2 = \rho \|\theta_l\|_2$) and record validation NLL deltas.
- **Required Output**: `grad_stats_<checkpoint_id>.json` matching `probes/domain_geometry.py`.

## 3. Mandatory Execution Order & Hard Gates for `agy`

`agy` MUST execute in strict order and halt immediately on any non-zero exit code:

1. **Pre-Flight Smoke Test (CPU, 5 seconds)**:
   ```bash
   python3 tests/test_probes_smoke.py
   ```
2. **M0 Dry-Run (16 prompts, 1 GPU via MCP)**:
   - Run Jobs 1 & 2 on 16 prompts (`8 math + 8 comp`, `n=8`) for `t4_mopd_step351`.
   - Gate check:
     ```bash
     python3 mcp_jobs/verify_invariants.py --artifact <dry_rollouts> --kind rollouts --expected-n 8
     python3 mcp_jobs/verify_invariants.py --artifact <dry_token_stats> --kind token_stats
     ```
   - Do NOT submit 8-GPU full jobs until both exit `0`.
3. **M1 Full Phase-1 Probes (8×H200 via MCP → CPU Analysis)**:
   - Run Jobs 1, 2, 4 across `t4_mopd_step351` and `t4_dapo_step{100,200,250}` (plus `Base` for Probe A/D).
   - Run `verify_invariants.py` on every artifact.
   - Run CPU analysis scripts:
     ```bash
     python3 probes/support_matrix.py --src <base_r> --dst <mopd_r> --ks 1,8,16,64 --out outputs/probe_a_base_vs_mopd.json
     python3 probes/forking_covariance.py --baseline <step0_ts> --targets <step100_ts> <step200_ts> <step250_ts> --out outputs/probe_b_t4.json
     python3 probes/suffix_drift.py --steps 0:<s0_r>:<s0_ts> 100:<s100_r>:<s100_ts> 200:<s200_r>:<s200_ts> 250:<s250_r>:<s250_ts> --out outputs/probe_c_t4.json
     python3 probes/domain_geometry.py --input <grad_json> --out outputs/probe_d_t4.json
     ```
4. **Phase-1 Go / Pivot / Kill Gate**:
   - **KILL NMI / FIX ENG**: `probe_c_t4.json` shows `truncation_only_engineering_alarm == true` AND Probes A/B/D show no non-truncated degradation → fix overlong masking in T4 immediately, do not pitch as NMI.
   - **GO NMI**: Iso-entropy Probe A shows genuine support erosion OR Probe B shows leading $\kappa_\alpha$ spike at Step 100 (`R_fork` drop on `logical_fork`) AND Probe D shows normalized negative cross-domain alignment / steeper sharpness → proceed to Gemma 4 / M³OPD-Reasoner replication & Phase 2 causal interventions.
