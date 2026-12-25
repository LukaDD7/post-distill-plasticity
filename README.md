# Post-Distillation Plasticity (`post-distill-plasticity`)

Mechanistic diagnosis, controlled causal interventions, and principled reinforcement learning algorithms for resolving **The Post-Distillation Plasticity Paradox** after Multi-Teacher On-Policy Distillation (MOPD) in multimodal reasoning models.

## Core Scientific Question

Why does reinforcement learning (RLVR / DAPO / GSPO) stall or catastrophically collapse after Multi-Teacher On-Policy Distillation (MOPD)—even when global policy entropy appears healthy and single-sample accuracy (`Pass@1`) is high—and how can post-distillation plasticity be restored without sacrificing distilled accuracy or incurring online multi-teacher GPU overhead?

## Repository Layout

```text
post-distill-plasticity/
├── docs/
│   ├── research_protocol_v0.1.md      # Full NMI research protocol, mathematical formalization & Fig 1–5 plan
│   └── agy_impl_spec_v0.1.md          # Strictly constrained Coding Agent (agy) implementation & MCP spec
├── configs/
│   ├── checkpoints.yaml               # Model/checkpoint registry (Base, RS-SFT, T4 MOPD/DAPO, M3OPD-Reasoner)
│   └── mcp_gpu_profiles.yaml          # GPU cluster resource profiles for MCP job submission
├── probes/                            # Phase 1: Diagnostic probe ladder (Support, Forking Cov, Suffix Drift, Geometry)
├── interventions/                     # Phase 2: Controlled causal intervention configs & scripts
├── rl_core/                           # Phase 3: Principled plasticity-preserving post-MOPD RL patches
├── mcp_jobs/                          # CPU-orchestrated GPU job manifests & non-degeneracy invariant gates
│   ├── submit_manifest.schema.json
│   └── verify_invariants.py
└── analysis/                          # Multi-seed inferential statistics & publication figure generation
```

## CPU (`agy`) + GPU (MCP) Execution Contract

- **CPU instance (`agy`)**: Owns dataset stratification, prompt manifests, invariant verification (`mcp_jobs/verify_invariants.py`), statistical aggregation, and figure generation.
- **GPU cluster (via MCP)**: Executes heavy vLLM rollouts, full-vocabulary logprob/entropy extraction, gradient-cosine probes, and veRL RL training runs.
- **Mandatory Gate**: Every GPU job must pass a 16-sample dry-run and `verify_invariants.py` before full-scale submission. See `docs/agy_impl_spec_v0.1.md`.

## Status

- **v0.1 (2026-12-25)**: Initialized research protocol, mathematical formalization, cross-disciplinary algorithmic hypotheses, `agy` implementation spec, and invariant verification gate.
