# Phase-2 Causal Interventions Summary (T4 DAPO)

- **Updated (UTC)** `2026-12-27T05:18:34.936929+00:00`
- **Protocol** `phase2_v1_20261226` (`configs/phase2_t4_interventions.yaml`)

## P1 Validation Through Step 150

Each listed step was evaluated with one greedy response on the same 600 T4 prompts, including 320 math and 280 comprehensive prompts.

| Step | Accuracy | Format survival | Math accuracy | Comprehensive accuracy | Mean response tokens |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 59.83% | 84.50% | 64.69% | 54.29% | 2040 |
| 50 | 70.33% | 83.83% | 70.94% | 69.64% | 2067 |
| 100 | 69.33% | 91.67% | 66.56% | 72.50% | 1160 |
| 150 | 74.17% | 97.83% | 74.06% | 74.29% | 683 |

Response lengths use the Base tokenizer on the saved decoded text. Truncation is inferred at 8192 tokens. The full validation curve includes per-domain format survival and length buckets. [P1 validation data](I2_base_dapo/val_jsonl_curve.json)

The first job stopped at training step 184 on December 26 at 23:46 UTC after exhausting its credits. The continuation job was submitted to resume from the verified step 150 training checkpoint. HF checkpoints were retained at steps 100 and 150.

The next validation point is scheduled at step 200. The P1 checkpoint-based Probes B, C, and D are pending.

## Greedy Validation Across Arms

| Priority | Arm ID | Init | Status | Peak Acc (Step) | Latest Acc (Step) | Latest Fmt | Latest Nontruncated Fmt | Latest Trunc | 4k-8k+ Share | 4k-8k+ Fmt |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ref | `baseline_t4_dapo` | `t4_mopd_step351` | completed | 78.50% (@100) | 10.17% (@300) | 12.17% | 12.17% | 0.00% | 87.33% | 0.00% |
| P1 | `I2_base_dapo` | `qwen3_vl_8b_base` | partial validation | 74.17% (@150) | 74.17% (@150) | 97.83% | 99.83% | 2.00% | 2.17% | 7.69% |
| P2 | `C0_overlong_mask` | `t4_mopd_step351` | pending | - | - | - | - | - | - | - |
| P3 | `I3a_tail_cov_gate` | `t4_mopd_step351` | pending | - | - | - | - | - | - | - |
| P4 | `I4_iso_temp_kl` | `t4_mopd_step351` | pending | - | - | - | - | - | - | - |

## Track 3 Mechanism Probes at Saved Checkpoints

| Arm ID | Step | Global H | Fork Frac | kappa_0.001 | kappa_0.0005 | Probe C EOS Fmt | Basin Base Loss | Sharpness Slope (rho=0.02) | NLL lm_head cos | PG lm_head cos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_t4_dapo` | 100 | 0.205 | 3.69% | 78.47 | 116.07 | 99.87% | 0.213 | 0.84 | 0.091 | -0.002 |
| `baseline_t4_dapo` | 300 | 0.014 | 0.32% | 38.93 | 44.87 | 98.36% | 88.533 | 743.42 | 1.000 | skipped |
