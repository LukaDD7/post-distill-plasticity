#!/usr/bin/env python3
"""Generate schema-validated M1 Phase-1 probe manifests and QZ submit configs.

Builds submission bundles for the Phase-1 First Wave (available on-disk checkpoints):
  1. qwen3_vl_8b_base : Job 1A (n=64) + Job 2 (n=8) [8xH200] + Job 4 (grad_geometry) [1xH200]
  2. t4_mopd_step351  : Job 1A (n=64) + Job 2 (n=8) [8xH200] + Job 4 (grad_geometry) [1xH200]
  3. t4_mopd_step351_iso : Job 1B Iso-Entropy Calibration [1xH200] + Job 1B Rollout (n=64) [8xH200]
  4. t4_dapo_step100  : Job 1A (n=8)  + Job 2 (n=8) [8xH200] + Job 4 (grad_geometry) [1xH200]
  5. t4_dapo_step300  : Job 1A (n=8)  + Job 2 (n=8) [8xH200] + Job 4 (grad_geometry) [1xH200]

Also enforces the M0 hard gate: refuses to emit M1 submit files unless M0 dry-run receipt
(`artifacts/m0/t4_mopd_step351/m0_completed.json`) has status == "passed" (unless --allow-before-m0
is explicitly passed for offline testing/pre-staging).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp_jobs.common import (
    DEFAULT_CHECKPOINTS_YAML,
    DEFAULT_MANIFEST_SCHEMA,
    DEFAULT_PROFILES_YAML,
    atomic_write_json,
    load_yaml,
    resolve_checkpoint_path,
    validate_submit_manifest,
)

DEFAULT_M0_RECEIPT = REPO_ROOT / "artifacts" / "m0" / "t4_mopd_step351" / "m0_completed.json"


def check_m0_gate(receipt_path: Path) -> dict[str, Any]:
    if not receipt_path.is_file():
        raise RuntimeError(
            f"M0 hard gate blocked: receipt not found at {receipt_path}. "
            "Complete M0 dry-run and invariant checks before submitting M1 jobs."
        )
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    if data.get("status") != "passed":
        raise RuntimeError(
            f"M0 hard gate blocked: receipt status is {data.get('status')!r}, expected 'passed'."
        )
    gates = data.get("gates", {})
    for req in ("smoke_test", "verify_rollouts", "verify_token_stats"):
        if gates.get(req) != "pass":
            raise RuntimeError(f"M0 hard gate blocked: gate {req!r}={gates.get(req)!r} != 'pass'.")
    return data


def _make_qz_args(
    *,
    name: str,
    command: str,
    runtime: dict[str, Any],
    prof: dict[str, Any],
    priority: int = 4,
) -> dict[str, Any]:
    return {
        "name": name,
        "command": command,
        "workspace": runtime.get("workspace_id"),
        "project": runtime.get("project_id"),
        "compute_group": prof.get("compute_group_id"),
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


def build_m1_plan(
    *,
    output_root: Path,
    dataset_path: Path | None = None,
    seed: int = 42,
    priority: int = 4,
    checkpoints_yaml: Path = DEFAULT_CHECKPOINTS_YAML,
    profiles_yaml: Path = DEFAULT_PROFILES_YAML,
    schema_path: Path = DEFAULT_MANIFEST_SCHEMA,
) -> dict[str, Any]:
    ckpt_cfg = load_yaml(checkpoints_yaml)
    profiles_cfg = load_yaml(profiles_yaml)
    runtime = profiles_cfg.get("runtime", {})
    profiles = profiles_cfg.get("profiles", {})

    prof_8gpu = profiles["probe_rollout_8gpu"]
    prof_1gpu = profiles["dry_run_1gpu"]

    ds_path = (dataset_path or Path(ckpt_cfg["assets"]["t4_data_dir"])).resolve()
    out_root = output_root.resolve()
    worker_sh = (REPO_ROOT / "mcp_jobs" / "run_m1_probe_worker.sh").resolve()

    wave1_specs = [
        {"checkpoint_id": "qwen3_vl_8b_base", "n": 64, "entropy_n": 8, "mode": "rollout_and_entropy"},
        {"checkpoint_id": "t4_mopd_step351", "n": 64, "entropy_n": 8, "mode": "rollout_and_entropy"},
        {"checkpoint_id": "t4_dapo_step100", "n": 8, "entropy_n": 8, "mode": "rollout_and_entropy"},
        {"checkpoint_id": "t4_dapo_step300", "n": 8, "entropy_n": 8, "mode": "rollout_and_entropy"},
    ]

    jobs: dict[str, Any] = {}

    for spec in wave1_specs:
        cid = spec["checkpoint_id"]
        ckpt_path = resolve_checkpoint_path(cid, registry_path=checkpoints_yaml)
        run_dir = out_root / cid
        n_rollouts = int(spec["n"])
        ent_n = int(spec["entropy_n"])

        m_job1 = {
            "job_id": f"m1_{cid}_rollout_n{n_rollouts}_s{seed}",
            "job_type": "rollout_passk",
            "profile": "probe_rollout_8gpu",
            "checkpoint_id": cid,
            "checkpoint_path": str(ckpt_path),
            "input_dataset": str(ds_path),
            "output_dir": str(run_dir),
            "output_artifact": str(run_dir / "rollouts.parquet"),
            "dry_run": False,
            "seed": int(seed),
            "expected_rollouts_per_prompt": n_rollouts,
            "sampling": {"n": n_rollouts, "temperature": 1.0, "top_p": 0.95, "max_new_tokens": 8192},
        }
        m_job2 = {
            "job_id": f"m1_{cid}_logprob_entropy_n{ent_n}_s{seed}",
            "job_type": "logprob_entropy",
            "profile": "probe_rollout_8gpu",
            "checkpoint_id": cid,
            "checkpoint_path": str(ckpt_path),
            "input_dataset": str(ds_path),
            "rollouts_artifact": str(run_dir / "rollouts.parquet"),
            "output_dir": str(run_dir),
            "output_artifact": str(run_dir / "token_stats.parquet"),
            "dry_run": False,
            "seed": int(seed),
            "expected_rollouts_per_prompt": ent_n,
            "entropy_precision": "float32_full_vocab_exact",
        }
        m_job4 = {
            "job_id": f"m1_{cid}_grad_geometry_s{seed}",
            "job_type": "grad_geometry",
            "profile": "dry_run_1gpu",
            "checkpoint_id": cid,
            "checkpoint_path": str(ckpt_path),
            "input_dataset": str(ds_path),
            "rollouts_artifact": str(run_dir / "rollouts.parquet"),
            "output_dir": str(run_dir),
            "output_artifact": str(run_dir / f"grad_stats_{cid}.json"),
            "dry_run": False,
            "seed": int(seed),
        }

        for tag, mf in (("job1", m_job1), ("job2", m_job2), ("job4", m_job4)):
            errs = validate_submit_manifest(mf, schema_path=schema_path)
            if errs:
                raise ValueError(f"Manifest validation failed for {cid}/{tag}: {errs}")

        cmd_rollout = (
            f"bash {worker_sh} "
            f"--mode {spec['mode']} "
            f"--checkpoint-id {cid} "
            f"--dataset {ds_path} "
            f"--out-dir {run_dir} "
            f"--num-gpus 8 "
            f"--n {n_rollouts} "
            f"--entropy-n {ent_n} "
            f"--seed {seed}"
        )
        cmd_grad = (
            f"bash {worker_sh} "
            f"--mode grad_geometry "
            f"--checkpoint-id {cid} "
            f"--dataset {ds_path} "
            f"--rollouts-in {run_dir / 'rollouts.parquet'} "
            f"--out-dir {run_dir} "
            f"--num-gpus 1 "
            f"--batch-size 64 "
            f"--sharpness-draws 8 "
            f"--sharpness-samples 32 "
            f"--seed {seed}"
        )

        jobs[f"{cid}_rollout_entropy"] = {
            "out_dir": str(run_dir),
            "manifests": {"job1": m_job1, "job2": m_job2},
            "qz_submit_args": _make_qz_args(
                name=f"pdp-m1-{cid.replace('_', '-')}-r{n_rollouts}",
                command=cmd_rollout,
                runtime=runtime,
                prof=prof_8gpu,
                priority=priority,
            ),
        }
        jobs[f"{cid}_grad_geometry"] = {
            "out_dir": str(run_dir / "grad_geometry"),
            "depends_on": f"{cid}_rollout_entropy",
            "manifests": {"job4": m_job4},
            "qz_submit_args": _make_qz_args(
                name=f"pdp-m1-{cid.replace('_', '-')}-grad",
                command=cmd_grad,
                runtime=runtime,
                prof=prof_1gpu,
                priority=priority,
            ),
        }

    iso_dir = out_root / "t4_mopd_step351_iso_entropy"
    mopd_ckpt = resolve_checkpoint_path("t4_mopd_step351", registry_path=checkpoints_yaml)
    m_job1b = {
        "job_id": f"m1_t4_mopd_step351_iso_entropy_n64_s{seed}",
        "job_type": "rollout_passk",
        "profile": "probe_rollout_8gpu",
        "checkpoint_id": "t4_mopd_step351",
        "checkpoint_path": str(mopd_ckpt),
        "input_dataset": str(ds_path),
        "output_dir": str(iso_dir),
        "output_artifact": str(iso_dir / "rollouts.parquet"),
        "dry_run": False,
        "seed": int(seed),
        "expected_rollouts_per_prompt": 64,
        "sampling": {
            "n": 64,
            "temperature": "iso_entropy_calibrated",
            "top_p": 0.95,
            "max_new_tokens": 8192,
        },
    }
    errs_1b = validate_submit_manifest(m_job1b, schema_path=schema_path)
    if errs_1b:
        raise ValueError(f"Manifest validation failed for job1b: {errs_1b}")

    cmd_calib = (
        f"bash {worker_sh} "
        f"--mode iso_calibrate_only "
        f"--checkpoint-id t4_mopd_step351 "
        f"--base-checkpoint-id qwen3_vl_8b_base "
        f"--dataset {ds_path} "
        f"--out-dir {iso_dir} "
        f"--num-gpus 1 "
        f"--seed {seed}"
    )
    cmd_iso_rollout = (
        f"bash {worker_sh} "
        f"--mode iso_entropy_rollout "
        f"--checkpoint-id t4_mopd_step351 "
        f"--base-checkpoint-id qwen3_vl_8b_base "
        f"--dataset {ds_path} "
        f"--out-dir {iso_dir} "
        f"--num-gpus 8 "
        f"--n 64 "
        f"--seed {seed}"
    )
    jobs["t4_mopd_step351_iso_calibrate"] = {
        "out_dir": str(iso_dir / "calibrate"),
        "manifests": {"job1b_calibrate": m_job1b},
        "qz_submit_args": _make_qz_args(
            name="pdp-m1-t4-mopd-iso-calib",
            command=cmd_calib,
            runtime=runtime,
            prof=prof_1gpu,
            priority=priority,
        ),
    }
    jobs["t4_mopd_step351_iso_rollout"] = {
        "out_dir": str(iso_dir),
        "depends_on": "t4_mopd_step351_iso_calibrate",
        "manifests": {"job1b": m_job1b},
        "qz_submit_args": _make_qz_args(
            name="pdp-m1-t4-mopd-iso-r64",
            command=cmd_iso_rollout,
            runtime=runtime,
            prof=prof_8gpu,
            priority=priority,
        ),
    }

    return {
        "dataset": str(ds_path),
        "output_root": str(out_root),
        "seed": int(seed),
        "jobs": jobs,
    }


def write_m1_plan(plan: dict[str, Any]) -> list[Path]:
    written: list[Path] = []
    out_root = Path(plan["output_root"])
    atomic_write_json(out_root / "m1_plan.json", plan)
    written.append(out_root / "m1_plan.json")
    for job_key, job_spec in plan["jobs"].items():
        jdir = Path(job_spec["out_dir"])
        submit_path = jdir / f"qz_submit_{job_key}.json"
        atomic_write_json(submit_path, job_spec["qz_submit_args"])
        written.append(submit_path)
        for m_name, mf in job_spec.get("manifests", {}).items():
            m_path = jdir / f"manifest_{m_name}.json"
            atomic_write_json(m_path, mf)
            written.append(m_path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "artifacts" / "m1")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--priority", type=int, default=4)
    parser.add_argument("--m0-receipt", type=Path, default=DEFAULT_M0_RECEIPT)
    parser.add_argument(
        "--allow-before-m0",
        action="store_true",
        help="Allow pre-staging M1 manifest files before M0 receipt passes (NEVER submit before M0 passes).",
    )
    args = parser.parse_args()

    if not args.allow_before_m0:
        check_m0_gate(args.m0_receipt)

    plan = build_m1_plan(
        output_root=args.out_root,
        dataset_path=args.dataset,
        seed=args.seed,
        priority=args.priority,
    )
    written = write_m1_plan(plan)
    print(
        json.dumps(
            {
                "num_jobs": len(plan["jobs"]),
                "jobs": sorted(plan["jobs"].keys()),
                "files_written": len(written),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
