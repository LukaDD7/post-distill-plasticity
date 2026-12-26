# Phase-1 Go / Pivot / Kill Gate Report (M1 Full Suite)

- **Date (UTC)**: 2026-12-25
- **Scope**: 10/10 M1 GPU jobs completed & verified on the 600-prompt held-out T4 validation set (`320 math + 280 comp`) across `qwen3_vl_8b_base`, `t4_mopd_step351`, `t4_mopd_step351_iso_entropy`, `t4_dapo_step100`, and `t4_dapo_step300`, supplemented by greedy validation JSONL trajectories (`steps 0/100/200/250/300`).
- **Machine-Readable Report**: `results/m1/phase1_gate_report.json`

## Gate Verdict: **GO NMI (with Mechanism 1 Refinement)**

- **KILL NMI / FIX ENG Gate**: **NOT triggered**. Although stochastic `probe_c_t4.json` raises `truncation_only_engineering_alarm = true`, that flag is a survivorship artifact of missing pruned checkpoints (`steps 200/250`) combined with `step300` degenerate repetition loops hitting the 8192-token cap. Independent non-truncated degradation is decisive across **Probe B** (Step 100), **Probe C greedy val JSONL** (Step 200 onset), and **Probe D** (Step 100).
- **GO NMI Gate**: **STRONGLY MET**.
  1. **Probe B (Leading Warning at Peak Step 100)**: While validation accuracy peaks (`80.23%`, format `99.25%`, truncation `0.63%`), tail-covariance concentration spikes sharply ($\kappa_{0.001} = 78.47$, **1.74x MOPD / 2.55x Base**; $\kappa_{0.0005} = 116.07$, **2.29x MOPD / 3.20x Base**), `fork_token_fraction` collapses `20.00% -> 3.69%` ($R_{\text{fork}} = 0.433$), and `logical_fork` mean entropy drops **-51.2%** (`1.898 -> 0.926` nat) 100 steps before collapse.
  2. **Probe D (Basin Sharpening & PG Alignment Flip)**: Filter-wise relative-norm sharpness steepens monotonically (`Base -> MOPD -> Step 100 -> Step 300`, $\rho=0.02$ slope `0.426 -> 0.510 -> 0.842 -> 743.42`; relative $\Delta L / L_0$ at $\rho=0.02$ jumps **2.69x Base / 3.12x MOPD** at Step 100). Simultaneously, RLVR PG cross-domain cosine flips negative in 3/4 modules at Step 100 (`early_attn -0.0321`, `late_mlp -0.0124`, `lm_head -0.0015`) alongside negative within-domain self-cosine (PG signal-to-noise collapse).
  3. **Mechanism 1 Refinement (Probe A)**: On T4, MOPD does **not** cause net `Pass@64` support collapse (even at converged iso-entropy $T=0.8145$: `91.83%` vs Base `91.33%`; erosion `2.50%` < gain `3.00%`). Instead, MOPD shrinks the **active RL variance zone $\mathcal{Z}_{\text{var}}$** by **-15.8 to -17.7 pp** (`39.33% -> 23.55% / 21.63%`) while inflating long-tail suffix entropy (`3.45-4.95` nat at `4k_8k+`), directly validating that global mean entropy is a confounded proxy.

---

## 1. Probe A — Support Coverage & Iso-Entropy Calibration (`n=64`)

Bidirectional calibration (`t_low=0.5, t_init=1.0, t_high=2.0`) converged **downward** at $T^* = 0.814453125$ (`best_H = 0.358903` vs `Base target_H = 0.358868`, $\Delta = +3.48 \times 10^{-5}$ nat) because MOPD at $T=1.0$ had higher global mean entropy (`0.8727` nat on full 600 prompts) than Base (`0.3476` nat) due to high-entropy long-tail suffixes (`4k_8k+`).

| Checkpoint | Temp | Pass@1 | Pass@8 | Pass@64 | All-Zero | All-Correct | Nonzero-Var ($0 < p_i < 1$) | Active $\mathcal{Z}_{\text{var}}$ ($n=8$) | Format Rate | Erosion vs Base (95% CI) | Gain vs Base (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen3_vl_8b_base` | 1.0000 | 64.99% | 83.82% | 91.33% | 8.67% | 29.00% | 62.33% | 39.33% | 92.67% | — | — |
| `t4_mopd_step351` | 1.0000 | 77.40% | 88.76% | 92.67% | 7.33% | 53.00% | 39.67% | 23.55% | 97.16% | 2.00% `[1.00%, 3.17%]` | 3.33% `[2.00%, 4.83%]` |
| `t4_mopd_step351_iso` | 0.8145 | 78.29% | 88.43% | 91.83% | 8.17% | 55.67% | 36.17% | 21.63% | 98.65% | 2.50% `[1.33%, 3.83%]` | 3.00% `[1.83%, 4.33%]` |

- **Metric Naming Disambiguation**:
  - `nonzero_var_rate` (fraction of prompts with $0 < \hat{p}_i < 1$ over $n=64$ rollouts, reported as `active_var_zone_rate` in `rollouts_summary.json` / `rollouts_and_entropy_summary.json`): Base **62.33%** → MOPD **39.67%** (iso **36.17%**).
  - `active_var_zone_rate` (strict expected $n=8$ RL group nonzero-variance probability $\mathbb{E}[1 - \hat{p}_i^8 - (1-\hat{p}_i)^8]$, reported in `probe_a_base_vs_mopd.json`): Base **39.33%** → MOPD **23.55%** (iso **21.63%**).
- **Takeaway**: Update Mechanism 1 from "hard `Pass@64` erasure" to **Active Gradient Zone ($\mathcal{Z}_{\text{var}}$) depletion** (all-correct jumps `29.0% -> 53.0-55.7%`, cutting nonzero-advantage prompts nearly in half) paired with **long-tail suffix entropy inflation**.

---

## 2. Probe B — Forking-Token Entropy & Tail Covariance (`n=8`, exact float32 full-vocab)

Baseline threshold: `t4_mopd_step351` local $Q_{0.80}(H) = 1.1560$ nat.

| Checkpoint | Tokens | Global Mean $H$ | Local $Q_{0.80}$ | Fork Frac ($>1.156$) | Fork Mean $H$ ($R_{\text{fork}}$) | `logical_fork` Share / $H$ | $\kappa_{0.01}$ | $\kappa_{0.001}$ | $\kappa_{0.0005}$ | Mean Logprob |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen3_vl_8b_base` | 8.52M | 0.3476 | 0.7379 | 9.84% | 1.5614 (0.459) | 10.13% / 1.331 | 13.14 | 30.77 | 36.25 | -0.306 |
| `t4_mopd_step351` (Step 0) | 7.36M | 0.8727 | 1.1560 | 20.00% | 3.3985 (1.000) | 8.88% / 1.898 | 25.01 | 45.15 | 50.70 | -0.802 |
| `t4_dapo_step100` (Peak) | 7.39M | 0.2051 | 0.4219 | **3.69%** | **1.4716 (0.433)** | 8.10% / **0.926** | 20.11 | **78.47** | **116.07** | -0.209 |
| `t4_dapo_step300` (Collapsed) | 34.40M | 0.0140 | $5.6\times 10^{-15}$ | 0.32% | 3.2571 (0.958) | **0.23%** / 0.337 | 18.32 | 38.93 | 44.87 | **-93.92** |

- **Takeaway**: At Step 100—when standard validation metrics are still improving—$\kappa_{0.0005}$ spikes to **116.07** and `fork_token_fraction` collapses 5.4x (`20.0% -> 3.69%`). By Step 300, `97.53%` of all tokens have $H < 10^{-6}$ while `37.03%` have $\log\pi < -50$ (`mean_abs_cov` explodes 85.6x from `0.112` to `9.583`).

---

## 3. Probe C — Suffix Drift & Stochastic vs. Greedy Reconciliation

### 3.1 Stochastic Rollouts (`n=8`, `probe_c_t4.json`)
- **Step 0 -> Step 100**: Suffix positional entropy drift (`|delta_H| = 1.366` nat) is **6.95x** prefix drift (`0.197` nat). Absolute-depth entropy in `4k_8k+` plunges from `3.449` (`eos`) / `4.954` (`trunc`) down to `0.108` / `0.061` nat.
- **Step 300**: `truncation_rate = 87.27%` (`math 98.32%`, `comp 74.64%`), `Pass@1 = 10.79%` (`math 1.17%`, `comp 21.79%`). Only the `611/4800` (`12.73%`) easy short prompts (`0_2k_eos`) finish without degenerating, preserving `98.36%` format survival and triggering the heuristic `truncation_only_engineering_alarm = true`.

### 3.2 Greedy Validation Curve (`n=1`, `probe_c_val_jsonl_curve.json`, bridging pruned Steps 200/250)

| Step | Acc | Format Survival | Hard Truncation ($\ge 8192$) | EOS Format Survival | Missing `</answer>` | Mean Tokens | `4k_8k+` Share | `4k_8k+` Format Survival |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 75.17% | 95.50% | 3.83% | 99.31% | 3.83% | 1,594 | 10.17% | 62.30% |
| 100 | 78.50% | 98.83% | 0.33% | 99.16% | 0.67% | 1,499 | 8.17% | 89.80% |
| **200** | **53.83%** | **62.50%** | **1.17%** | **63.24%** | **29.50%** | 3,216 | 34.67% | **1.44%** (`eos: 1.49%`) |
| 250 | 22.17% | 25.50% | 0.00% | 25.50% | 73.50% | 5,538 | 74.33% | 0.00% |
| 300 | 10.17% | 12.17% | 0.00% | 12.17% | 87.50% | 5,274 | 87.33% | 0.00% |

- **Forensic Reconciliation**: Inspection of raw outputs confirms collapse is **not** a truncation-only artifact. At **Step 200**, `201/600` prompts land in `4k_8k+_eos` (non-truncated) with only **1.49%** format survival: outputs begin with coherent reasoning prefixes and then enter degenerate BPE repetition loops (`ToolStripMenuItem`, `Prostitunity`, later locking onto `Câmara` at Steps 250-300). Under stochastic sampling at Step 300, those loops run continuously to the 8192-token hard cap; overlong masking alone is an engineering control, not the root cause.

---

## 4. Probe D — Cross-Domain Geometry (NLL & RLVR PG) & Basin Sharpness

### 4.1 Filter-Wise Relative-Norm Basin Sharpness (`K=8` draws per $\rho$)

| Checkpoint | Base Loss $L_0$ | Slope ($\rho=0.005$) | Slope ($\rho=0.01$) | Slope ($\rho=0.02$) | Rel. $\Delta L / L_0$ ($\rho=0.02$) | Raw Untruncated Tokens (`math : comp`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen3_vl_8b_base` | 0.2900 | 0.1058 | 0.2420 | 0.4262 | 2.94% | `255,096 : 167,362` (`1.52:1`) |
| `t4_mopd_step351` | 0.4025 | 0.1495 | 0.2925 | 0.5099 | 2.53% | `227,705 : 164,274` (`1.39:1`) |
| `t4_dapo_step100` | 0.2130 | 0.1531 | 0.2826 | **0.8424** | **7.91%** | `227,769 : 166,932` (`1.36:1`) |
| `t4_dapo_step300` | **88.5328** | **617.42** | **733.44** | **743.42** | **16.79%** | `1,032,414 : 774,506` (`1.33:1`) |

### 4.2 Cross-Domain Alignment (`math` vs `comp`, raw cosine / normalized alignment)

| Checkpoint | Mode | `vision_projector` | `early_attn` | `late_mlp` | `lm_head` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `qwen3_vl_8b_base` | NLL | `+0.2037` (`1.100`) | `+0.3771` (`1.105`) | `+0.5004` (`0.974`) | `+0.1676` (`0.931`) |
| `t4_mopd_step351` | NLL | `+0.2582` (`0.852`) | `+0.4058` (`0.950`) | `+0.6233` (`1.000`) | `+0.3081` (`0.939`) |
| `t4_dapo_step100` | NLL | `+0.3061` (`0.980`) | `+0.0179` (`null`*) | `+0.3505` (`0.924`) | `+0.0906` (`0.592`) |
| `t4_dapo_step300` | NLL | `-0.0213` (`null`*) | `-0.0329` (`null`*) | `+0.9935` (`0.997`) | `+0.9997` (`1.000`) |
| `qwen3_vl_8b_base` | RLVR PG | `+0.0088` (`0.418`) | `+0.0287` (`1.452`) | `-0.0165` (`-0.737`) | `-0.0392` (`-1.340`) |
| `t4_mopd_step351` | RLVR PG | `-0.0099` (`null`*) | `+0.0050` (`null`*) | `+0.0816` (`2.925`) | `+0.0787` (`null`*) |
| `t4_dapo_step100` | RLVR PG | `+0.0238` (`null`*) | **`-0.0321`** (`null`*) | **`-0.0124`** (`null`*) | **`-0.0015`** (`null`*) |
| `t4_dapo_step300` | RLVR PG | *skipped (`<8` nonzero-adv prompts: `math_A=4/64, math_B=0/64, comp_B=4/64`)* | — | — | — |

*\*`normalized_alignment = null` occurs when at least one disjoint within-domain self-cosine $\Gamma_{d,d}^{\text{self}} \le 0$, itself a direct diagnostic of noisy/unstable gradient SNR (notably `early_attn` at Step 100: NLL `math` self-cos `-0.058`, PG `math/comp` self-cos `-0.048 / -0.078`).*

---

## 5. Recommended Next Steps (Phase 1 Wave 2 & Phase 2)

1. **Refine Research Protocol v0.2**:
   - Update Mechanism 1 to separate **$\mathcal{Z}_{\text{var}}$ depletion + suffix entropy inflation** from hard `Pass@64` support loss (keep testing `Pass@64` erosion on harder/OOD regimes).
   - Note that on T4 (`math` vs `comp`), raw token-share skew is modest (`1.36:1`), so Step-100 instability is driven primarily by **tail-covariance concentration ($\kappa_{0.0005}=116$)**, **basin sharpening**, and **RLVR PG SNR/alignment collapse** rather than extreme length skew alone.
2. **Phase 1 Wave-2 Controls**: Replicate Probes A-D on **RS-SFT baseline**, **`M3OPD-Reasoner` (Qwen3.5-9B)**, and a non-Qwen multimodal family (**Gemma 4 / InternVL**).
3. **Phase 2 Causal Interventions on T4 DAPO**:
   - Include overlong/repetition masking as an explicit engineering control.
   - Run controlled causal tests for **(I1) MOPD stopping-step sweep**, **(I2) RS-SFT vs Reverse-KL vs JSD/Skew-KL handoff**, **(I3) Top-0.05% tail-covariance masking/reweighting ($\kappa_{0.0005}$ control)**, and **(I4) pre-RL basin-flattening tempering / SAM-style regularization**.
