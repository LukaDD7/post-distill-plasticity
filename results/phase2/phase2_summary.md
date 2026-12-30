# Phase-2 Causal Interventions Summary (T4 DAPO)

- **Updated (UTC)**: `2026-12-30T07:48:35.424877+00:00`
- **Protocol**: `phase2_v1_20261226` (`configs/phase2_t4_interventions.yaml`)

## 1. Greedy Validation Trajectory (600-Prompt T4 Val, Steps 0 -> 300)

| Priority | Arm ID | Init | Status | Peak Acc (Step) | Final Acc (Step) | Final Fmt | Final EOS Fmt | Final Trunc | 4k-8k+ Share | 4k-8k+ Fmt |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ref | `baseline_t4_dapo` | `t4_mopd_step351` | completed | 78.50% (@100) | 10.17% (@300) | 12.17% | 12.17% | 0.00% | 87.33% | 0.00% |
| P1 | `I2_base_dapo` | `qwen3_vl_8b_base` | completed | 75.33% (@300) | 75.33% (@300) | 99.67% | 99.83% | 0.17% | 0.33% | 50.00% |
| P2 | `C0_overlong_mask` | `t4_mopd_step351` | probed_partial | 79.67% (@150) | 6.17% (@250) | 7.50% | 100.00% | 92.50% | 92.50% | 0.00% |
| P3 | `I3a_tail_cov_gate` | `t4_mopd_step351` | completed | 78.83% (@100) | 73.50% (@300) | 93.67% | 94.61% | 1.00% | 6.50% | 2.56% |
| P4 | `I4_iso_temp_kl` | `t4_mopd_step351` | probed_partial | 77.33% (@100) | 77.33% (@100) | 94.00% | 99.65% | 5.67% | 15.67% | 63.83% |

## 2. Track 3 Mechanism Probes (Probe B / C / D at Saved Checkpoints)

| Arm ID | Step | Global H | Fork Frac | kappa_0.001 | kappa_0.0005 | Probe C EOS Fmt | Basin Base Loss | Sharpness Slope (rho=0.02) | NLL lm_head cos | PG lm_head cos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_t4_dapo` | 100 | 0.205 | 3.69% | 78.47 | 116.07 | 99.87% | 0.213 | 0.84 | 0.091 | -0.002 |
| `baseline_t4_dapo` | 300 | 0.014 | 0.32% | 38.93 | 44.87 | 98.36% | 88.533 | 743.42 | 1.000 | skipped |
| `I2_base_dapo` | 100 | 0.065 | 2.89% | 49.48 | 66.10 | 99.82% | 0.091 | 0.38 | 0.041 | -0.019 |
| `I2_base_dapo` | 200 | 0.086 | 3.41% | 66.92 | 88.65 | 99.77% | 0.097 | 0.71 | 0.093 | -0.022 |
| `I2_base_dapo` | 300 | 0.047 | 1.36% | 125.75 | 185.60 | 99.81% | 0.099 | 3.51 | -0.035 | -0.066 |
| `I3a_tail_cov_gate` | 100 | 0.474 | 14.75% | 59.05 | 80.15 | 99.79% | 0.372 | 0.57 | 0.303 | -0.010 |
| `I3a_tail_cov_gate` | 200 | 1.620 | 23.28% | 18.54 | 19.32 | 97.63% | 1.474 | 1.03 | 0.184 | 0.038 |
| `I3a_tail_cov_gate` | 300 | 0.635 | 17.64% | 67.04 | 87.98 | 99.52% | 0.780 | 2.82 | 0.329 | 0.566 |
