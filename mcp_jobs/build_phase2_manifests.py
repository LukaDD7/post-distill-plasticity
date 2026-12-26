#!/usr/bin/env python3
"""Generate QZ submit configs for Phase-2 training arms (P1 -> P4) and Track 3 probes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from interventions.phase2_launch import DEFAULT_PHASE2_YAML, load_phase2_config  # noqa: E402
from mcp_jobs.common import DEFAULT_PROFILES_YAML, atomic_write_json, load_yaml  # noqa: E402


def _make_qz_args(
    *,
    name: str,
    command: str,
    runtime: dict[str, Any],
    prof: dict[str, Any],
    priority: int = 4,
    compute_group_override: str | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "command": command,
        "workspace": runtime.get("workspace_id"),
        "project": runtime.get("project_id"),
        "compute_group": compute_group_override or prof.get("compute_group_id"),
        "spec": prof.get("spec_id"),
        "image": runtime.get("image"),
        "image_type": runtime.get("image_type", "SOURCE_PUBLIC"),
        "instances": 1,
        "shm": int(prof.get("shm_gi", 64)),
        "priority": int(priority),
        "framework": "pytorch",
        "gpu_count": int(prof.get("gpus", 1)),
        "cpu": int(prof.get("cpu", 20)),
        "mem_gi": int(prof.get("mem_gi", 200)),
    }


def build_phase2_train_manifests(
    *,
    phase2_yaml: Path = DEFAULT_PHASE2_YAML,
    profiles_yaml: Path = DEFAULT_PROFILES_YAML,
    out_dir: Path | None = None,
    priority: int = 4,
    compute_group_override: str | None = None,
) -> dict[str, Path]:
    cfg = load_phase2_config(phase2_yaml)
    profiles_cfg = load_yaml(profiles_yaml)
    runtime = profiles_cfg["runtime"]
    prof_train = profiles_cfg["profiles"]["rl_train_8gpu"]

    output_root = Path(cfg["metadata"]["phase2_output_root"]).resolve()
    worker_sh = (REPO_ROOT / "mcp_jobs" / "run_phase2_arm_worker.sh").resolve()
    manifest_root = (out_dir or (REPO_ROOT / "artifacts" / "phase2" / "manifests")).resolve()

    written: dict[str, Path] = {}
    for arm_id, arm_spec in cfg["arms"].items():
        prio_tag = str(arm_spec["priority"]).lower()
        cmd = f"bash {worker_sh} --arm {arm_id} --num-gpus 8 --output-root {output_root}"
        qz_args = _make_qz_args(
            name=f"pdp-p2-{prio_tag}-{arm_id.lower().replace('_', '-')}",
            command=cmd,
            runtime=runtime,
            prof=prof_train,
            priority=priority,
            compute_group_override=compute_group_override,
        )
        dst = manifest_root / arm_id / f"qz_submit_train_{arm_id}.json"
        atomic_write_json(dst, qz_args)
        written[arm_id] = dst
    return written


def build_phase2_probe_manifests(
    arm_id: str,
    *,
    steps: list[int] | None = None,
    phase2_yaml: Path = DEFAULT_PHASE2_YAML,
    profiles_yaml: Path = DEFAULT_PROFILES_YAML,
    probe_out_root: Path | None = None,
    priority: int = 4,
    seed: int = 42,
    compute_group_8gpu: str | None = None,
    compute_group_1gpu: str | None = None,
) -> dict[str, Path]:
    cfg = load_phase2_config(phase2_yaml)
    if arm_id not in cfg["arms"]:
        raise KeyError(f"Unknown arm_id {arm_id!r}")
    profiles_cfg = load_yaml(profiles_yaml)
    runtime = profiles_cfg["runtime"]
    prof_8gpu = profiles_cfg["profiles"]["probe_rollout_8gpu"]
    prof_1gpu = profiles_cfg["profiles"]["dry_run_1gpu"]

    arm_dir = (Path(cfg["metadata"]["phase2_output_root"]) / arm_id).resolve()
    ds_path = Path(cfg["metadata"]["t4_data_dir"]).resolve()
    worker_sh = (REPO_ROOT / "mcp_jobs" / "run_m1_probe_worker.sh").resolve()
    probe_root = (probe_out_root or (REPO_ROOT / "artifacts" / "phase2" / arm_id)).resolve()

    target_steps = steps or [int(s) for s in cfg["retention_and_safety"]["probe_steps"]]
    written: dict[str, Path] = {}
    for step in target_steps:
        ckpt_path = arm_dir / "checkpoints" / f"global_step_{step}" / "actor" / "huggingface_merged"
        if not ckpt_path.is_dir():
            raise FileNotFoundError(f"Retained HF checkpoint missing for {arm_id} step={step}: {ckpt_path}")
        cid = f"{arm_id}_step{step}"
        step_out = probe_root / f"step_{step}"
        cmd_rollout = (
            f"bash {worker_sh} "
            f"--mode rollout_and_entropy "
            f"--checkpoint-id {cid} "
            f"--checkpoint-path {ckpt_path} "
            f"--dataset {ds_path} "
            f"--out-dir {step_out} "
            f"--num-gpus 8 "
            f"--n 8 "
            f"--entropy-n 8 "
            f"--seed {seed}"
        )
        cmd_grad = (
            f"bash {worker_sh} "
            f"--mode grad_geometry "
            f"--checkpoint-id {cid} "
            f"--checkpoint-path {ckpt_path} "
            f"--allow-pg-skip-on-collapse "
            f"--dataset {ds_path} "
            f"--rollouts-in {step_out / 'rollouts.parquet'} "
            f"--out-dir {step_out} "
            f"--num-gpus 1 "
            f"--batch-size 64 "
            f"--sharpness-draws 8 "
            f"--sharpness-samples 32 "
            f"--seed {seed}"
        )
        r_dst = step_out / f"qz_submit_{cid}_rollout_entropy.json"
        g_dst = step_out / "grad_geometry" / f"qz_submit_{cid}_grad_geometry.json"
        atomic_write_json(
            r_dst,
            _make_qz_args(
                name=f"pdp-p2-{arm_id.lower().replace('_', '-')}-s{step}-r8",
                command=cmd_rollout,
                runtime=runtime,
                prof=prof_8gpu,
                priority=priority,
                compute_group_override=compute_group_8gpu,
            ),
        )
        atomic_write_json(
            g_dst,
            _make_qz_args(
                name=f"pdp-p2-{arm_id.lower().replace('_', '-')}-s{step}-grad",
                command=cmd_grad,
                runtime=runtime,
                prof=prof_1gpu,
                priority=priority,
                compute_group_override=compute_group_1gpu,
            ),
        )
        written[f"step_{step}_rollout_entropy"] = r_dst
        written[f"step_{step}_grad_geometry"] = g_dst
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_train = sub.add_parser("train", help="Write QZ submit JSONs for all 4 Phase-2 arms")
    p_train.add_argument("--out-dir", type=Path, default=None)
    p_train.add_argument("--priority", type=int, default=4)
    p_train.add_argument("--compute-group", default=None)

    p_probe = sub.add_parser("probes", help="Write QZ submit JSONs for Track 3 probes on a completed arm")
    p_probe.add_argument("--arm", required=True)
    p_probe.add_argument("--steps", default=None, help="Comma-separated steps (default: 100,200,300)")
    p_probe.add_argument("--probe-out-root", type=Path, default=None)
    p_probe.add_argument("--priority", type=int, default=4)
    p_probe.add_argument("--seed", type=int, default=42)
    p_probe.add_argument("--compute-group-8gpu", default=None)
    p_probe.add_argument("--compute-group-1gpu", default=None)

    args = parser.parse_args()
    if args.mode == "train":
        written = build_phase2_train_manifests(
            out_dir=args.out_dir,
            priority=args.priority,
            compute_group_override=args.compute_group,
        )
    else:
        steps = [int(x.strip()) for x in args.steps.split(",") if x.strip()] if args.steps else None
        written = build_phase2_probe_manifests(
            args.arm,
            steps=steps,
            probe_out_root=args.probe_out_root,
            priority=args.priority,
            seed=args.seed,
            compute_group_8gpu=args.compute_group_8gpu,
            compute_group_1gpu=args.compute_group_1gpu,
        )
    print(json.dumps({k: str(v) for k, v in written.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
