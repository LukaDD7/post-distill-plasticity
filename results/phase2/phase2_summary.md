# Phase-2 Causal Interventions Summary (T4 DAPO)

- **Updated (UTC)** `2026-12-29T00:47:59.033796+00:00`
- **Protocol** `phase2_v1_20261226` (`configs/phase2_t4_interventions.yaml`)

## P1 Validation Through Step 300

Each step used one greedy response on the same 600 T4 prompts, including 320 math and 280 comprehensive prompts.

| Step | Accuracy | Format survival | Math accuracy | Comprehensive accuracy | Mean response tokens |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 59.83% | 84.50% | 64.69% | 54.29% | 2040 |
| 50 | 70.33% | 83.83% | 70.94% | 69.64% | 2067 |
| 100 | 69.33% | 91.67% | 66.56% | 72.50% | 1160 |
| 150 | 72.33% | 98.33% | 70.00% | 75.00% | 668 |
| 200 | 75.00% | 98.83% | 75.94% | 73.93% | 604 |
| 250 | 74.50% | 99.50% | 74.06% | 75.00% | 395 |
| 300 | 75.33% | 99.67% | 74.38% | 76.43% | 446 |

The curve uses the latest complete validation at each step. The JSON also preserves the earlier validation metrics for steps 150, 200 and 250. Response lengths use the base tokenizer on decoded text, with truncation inferred at 8192 tokens. [P1 validation and run record](I2_base_dapo/val_jsonl_curve.json)

The final job resumed at step 250 and completed step 300 on December 28 at 10:02 UTC. It ran symbolic math scoring in separate processes and saved intermediate training state at steps 270 and 285. HF exports are available at steps 100, 150, 200, 250 and 300. The worker exited with code 0 after a DataLoader cleanup warning. [QZ task](https://qz.sii.edu.cn/jobs/distributedTrainingDetail/job-14e99f1c-d3bf-4ab6-a8ba-183b307ffb35?spaceId=ws-9dcc0e1f-80a4-4af2-bc2f-0e352e7b17e6)

P1 checkpoint-based Probes B, C and D are pending.

## Historical T4 + DAPO B6

The earlier T4 + DAPO training finished at step 300. The formal Think seed-43 B6 evaluation used the validation-best step 100 checkpoint and passed 48 of 48 shards. Step 300 has greedy validation and M1 Probe B, C and D records. [Formal T4 report](https://github.com/LukaDD7/HW-SFT-RL-Eval/blob/90fe03211ba402bc6b830eeb94c79561b6691ca6/docs/t4_targeted_rl_progress_20261222.md)

Step 100 scored **59.67%** on the math pair, **74.27%** on the comprehensive pair and **66.44%** as the seven-task macro average. [Per-benchmark scores](../m1/t4_dapo_step100/b6_think_seed43.json)

## Greedy Validation Across Arms

| Priority | Arm ID | Init | Status | Peak Acc (Step) | Final Acc (Step) | Final Fmt | Final EOS Fmt | Final Trunc | 4k-8k+ Share | 4k-8k+ Fmt |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ref | `baseline_t4_dapo` | `t4_mopd_step351` | completed | 78.50% (@100) | 10.17% (@300) | 12.17% | 12.17% | 0.00% | 87.33% | 0.00% |
| P1 | `I2_base_dapo` | `qwen3_vl_8b_base` | completed | 75.33% (@300) | 75.33% (@300) | 99.67% | 99.83% | 0.17% | 0.33% | 50.00% |
| P2 | `C0_overlong_mask` | `t4_mopd_step351` | pending | - | - | - | - | - | - | - |
| P3 | `I3a_tail_cov_gate` | `t4_mopd_step351` | pending | - | - | - | - | - | - | - |
| P4 | `I4_iso_temp_kl` | `t4_mopd_step351` | pending | - | - | - | - | - | - | - |

## Track 3 Mechanism Probes at Saved Checkpoints

| Arm ID | Step | Global H | Fork Frac | kappa_0.001 | kappa_0.0005 | Probe C EOS Fmt | Basin Base Loss | Sharpness Slope (rho=0.02) | NLL lm_head cos | PG lm_head cos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_t4_dapo` | 100 | 0.205 | 3.69% | 78.47 | 116.07 | 99.87% | 0.213 | 0.84 | 0.091 | -0.002 |
| `baseline_t4_dapo` | 300 | 0.014 | 0.32% | 38.93 | 44.87 | 98.36% | 88.533 | 743.42 | 1.000 | skipped |
