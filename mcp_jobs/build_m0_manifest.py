#!/usr/bin/env python3
"""Generate schema-validated M0 submit manifests and QZ cluster payload JSON."""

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


def build_m0_manifests(
    *,  
    checkpoint_id: str = "t4_mopd_step351",
    input_dataset: Path,
    output_dir: Path,
    seed: int = 42,
    n_rollouts: int = 8,
    profile_name: str = "dry_run_1gpu",
    profiles_yaml: Path = DEFAULT_PROFILES_YAML,
    checkpoints_yaml: Path = DEFAULT_CHECKPOINTS_YAML,
    schema_path: Path = DEFAULT_MANIFEST_SCHEMA,
) -> dict[str, Any]:
    # Ensure checkpoint exists on disk before emitting manifests.
    ckpt_path = resolve_checkpoint_path(checkpoint_id, registry_path=checkpoints_yaml)
    profiles_cfg = load_yaml(profiles_yaml)
    runtime = profiles_cfg.get("runtime", {})
    profiles = profiles_cfg.get("profiles", {})
    if profile_name not in profiles:
        raise KeyError(f"Profile {profile_name!r} not found in {profiles_yaml}")
    prof = profiles[profile_name]

    out_dir = output_dir.resolve()
    ds_path = input_dataset.resolve()

    job1_manifest: dict[str, Any] = {
        "job_id": f"m0_{checkpoint_id}_rollout_passk_s{seed}",
        "job_type": "rollout_passk",
        "profile": profile_name,
        "checkpoint_id": checkpoint_id,
        "checkpoint_path": str(ckpt_path),
        "input_dataset": str(ds_path),
        "output_dir": str(out_dir),
        "output_artifact": str(out_dir / "rollouts.parquet"),
        "dry_run": True,
        "seed": int(seed),
        "expected_rollouts_per_prompt": int(n_rollouts),
        "sampling": {
            "n": int(n_rollouts),
            "temperature": 1.0,
            "top_p": 0.95,
            "max_new_tokens": 8192,
        },
    }

    job2_manifest: dict[str, Any] = {
        "job_id": f"m0_{checkpoint_id}_logprob_entropy_s{seed}",
        "job_type": "logprob_entropy",
        "profile": profile_name,
        "checkpoint_id": checkpoint_id,
        "checkpoint_path": str(ckpt_path),
        "input_dataset": str(ds_path),
        "rollouts_artifact": str(out_dir / "rollouts.parquet"),
        "output_dir": str(out_dir),
        "output_artifact": str(out_dir / "token_stats.parquet"),
        "dry_run": True,
        "seed": int(seed),
        "expected_rollouts_per_prompt": int(n_rollouts),
        "entropy_precision": "float32_full_vocab_exact",
    }

    for name, mf in (("job1_rollout_passk", job1_manifest), ("job2_logprob_entropy", job2_manifest)):
        errors = validate_submit_manifest(mf, schema_path=schema_path)
        if errors:
            raise ValueError(f"Manifest validation failed for {name}: {errors}")

    runner_script = (REPO_ROOT / "mcp_jobs" / "run_m0_dry_run.sh").resolve()
    command = (
        f"bash {runner_script} "
        f"--checkpoint-id {checkpoint_id} "
        f"--dataset {ds_path} "
        f"--out-dir {out_dir} "
        f"--n {n_rollouts} "
        f"--seed {seed}"
    )

    qz_submit_args: dict[str, Any] = {
        "name": f"pdp-m0-{checkpoint_id.replace('_', '-')}-dryrun",
        "command": command,
        "workspace": runtime.get("workspace_id"),
        "project": runtime.get("project_id"),
        "compute_group": prof.get("compute_group_id"),
        "spec": prof.get("spec_id"),
        "image": runtime.get("image"),
        "image_type": runtime.get("image_type", "SOURCE_PRIVATE"),
        "instances": 1,
        "shm": int(prof.get("shm_gi", 128)),
        "priority": 6,
        "framework": "pytorch",
        "gpu_count": int(prof.get("gpus", 1)),
        "cpu": int(prof.get("cpu", 20)),
        "mem_gi": int(prof.get("mem_gi", 200)),
    }

    return {
        "job1_manifest": job1_manifest,
        "job2_manifest": job2_manifest,
        "qz_submit_args": qz_submit_args,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-id", default="t4_mopd_step351")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPO_ROOT / "artifacts" / "m0" / "t4_val_m0_16.parquet",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "m0" / "t4_mopd_step351",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--profile", default="dry_run_1gpu")
    parser.add_argument("--profiles-yaml", type=Path, default=DEFAULT_PROFILES_YAML)
    parser.add_argument("--checkpoints-yaml", type=Path, default=DEFAULT_CHECKPOINTS_YAML)
    args = parser.parse_args()

    bundle = build_m0_manifests(
        checkpoint_id=args.checkpoint_id,
        input_dataset=args.dataset,
        output_dir=args.out_dir,
        seed=args.seed,
        n_rollouts=args.n,
        profile_name=args.profile,
        profiles_yaml=args.profiles_yaml,
        checkpoints_yaml=args.checkpoints_yaml,
    )

    out_dir = args.out_dir.resolve()
    atomic_write_json(out_dir / "manifest_job1_rollout_passk.json", bundle["job1_manifest"])
    atomic_write_json(out_dir / "manifest_job2_logprob_entropy.json", bundle["job2_manifest"])
    atomic_write_json(out_dir / "qz_submit_m0.json", bundle["qz_submit_args"])
    print(json.dumps(bundle, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
