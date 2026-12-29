#!/usr/bin/env python3
"""Phase-2 causal intervention launcher for T4 DAPO arms (P1 -> P2 -> P3 -> P4).

Reads `configs/phase2_t4_interventions.yaml`, freezes all shared baseline T4 DAPO
hyperparameters, applies only the selected arm's single-variable diff, builds the
run-specific veRL overlay, enforces step {100,150,200,250,300} HF retention, and
runs `verl.trainer.main_ppo` with resume safety.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from interventions.phase2_checkpoints import (  # noqa: E402
    EARLY_STOP_FILE,
    export_hf_checkpoint,
    latest_step,
    prepare_resume,
    prune_checkpoints,
    write_json,
)
from interventions.phase2_overlay import prepare_phase2_verl_overlay  # noqa: E402
from mcp_jobs.common import resolve_hw_eval_src  # noqa: E402

DEFAULT_PHASE2_YAML = REPO_ROOT / "configs" / "phase2_t4_interventions.yaml"
PROCESS_REWARD = REPO_ROOT / "interventions" / "phase2_reward.py"


def load_phase2_config(config_path: Path = DEFAULT_PHASE2_YAML) -> dict[str, Any]:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def build_arm_overrides(
    cfg: dict[str, Any],
    arm_id: str,
    *,
    files: dict[str, list[str]],
    output_dir: Path,
    gpus: int = 8,
) -> tuple[list[str], dict[str, str], Path]:
    arms = cfg["arms"]
    if arm_id not in arms:
        raise KeyError(f"Unknown arm_id {arm_id!r}. Available: {sorted(arms.keys())}")
    arm = arms[arm_id]
    init_ckpt_id = arm["init_checkpoint_id"]
    init_ckpt_path = Path(cfg["checkpoints"][init_ckpt_id]).resolve()

    meta = cfg["metadata"]
    reward_path = PROCESS_REWARD if arm.get("math_reward_in_process") else Path(meta["t4_reward_py"]).resolve()
    values: dict[str, Any] = dict(cfg["frozen_baseline_dapo"])
    values.update(
        {
            "data.train_files": files["train"],
            "data.val_files": files["validation"],
            "actor_rollout_ref.model.path": str(init_ckpt_path),
            "reward.custom_reward_function.path": f"file://{reward_path}",
            "reward.custom_reward_function.name": str(meta["t4_reward_fn"]),
            "trainer.n_gpus_per_node": int(gpus),
            "trainer.experiment_name": f"phase2_{arm_id}",
            "trainer.default_local_dir": str((output_dir / "checkpoints").resolve()),
            "trainer.validation_data_dir": str((output_dir / "validation").resolve()),
        }
    )
    # Apply single-variable arm overrides
    for k, v in (arm.get("overrides") or {}).items():
        values[k] = v

    cli_args = [f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in values.items()]

    ret = cfg["retention_and_safety"]
    inter = arm.get("interventions") or {}
    arm_env: dict[str, str] = {
        "PDP_PHASE2_ARM": arm_id,
        "PDP_OVERLONG_MASK": "1" if inter.get("overlong_mask", False) else "0",
        "PDP_TAIL_COV_Q": str(inter.get("tail_cov_q", 0.001)),
        "PDP_RETAIN_HF_STEPS": ",".join(str(int(s)) for s in ret["retain_hf_steps"]),
        "PDP_EARLY_STOP_FORMAT_THRESHOLD": str(ret["early_stop_format_threshold"]),
        "PDP_EARLY_STOP_CONSECUTIVE": str(ret["early_stop_consecutive_vals"]),
        "PDP_EARLY_STOP_MIN_STEP": str(ret["early_stop_min_step"]),
        "PDP_EOS_TOKEN_IDS": ",".join(str(int(x)) for x in ret["eos_token_ids"]),
    }
    if drain_timeout := arm.get("dapo_drain_timeout_seconds"):
        arm_env["PDP_DAPO_DRAIN_TIMEOUT_SECONDS"] = str(drain_timeout)
    if extra_steps := arm.get("extra_checkpoint_steps"):
        arm_env["PDP_EXTRA_CHECKPOINT_STEPS"] = ",".join(str(int(step)) for step in extra_steps)
    return cli_args, arm_env, init_ckpt_path


def build_training_env(overlay: Path, hw_eval_src: Path, arm_env: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
        NCCL_NVLS_ENABLE="0",
        OMP_NUM_THREADS="1",
    )
    env.update(arm_env)
    py_paths = [str(overlay), str(REPO_ROOT), str(hw_eval_src)]
    if existing := env.get("PYTHONPATH"):
        py_paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    if cuda := env.get("CUDA_HOME"):
        toolkit = Path(cuda)
        env["PATH"] = os.pathsep.join((str(toolkit / "bin"), env.get("PATH", "")))
        libs = [toolkit / "lib", toolkit / "lib64", toolkit / "targets/x86_64-linux/lib"]
        if torch_spec := find_spec("torch"):
            if torch_spec.origin:
                libs.append(Path(torch_spec.origin).parent / "lib")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (*map(str, libs), env.get("LD_LIBRARY_PATH"))))
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_PHASE2_YAML)
    parser.add_argument("--arm", required=True, help="Arm ID from configs/phase2_t4_interventions.yaml")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override arm output dir")
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--execute", action="store_true", help="Run training (default: dry-run print command)")
    args = parser.parse_args(argv)

    cfg = load_phase2_config(args.config)
    meta = cfg["metadata"]
    hw_eval_src = resolve_hw_eval_src()
    if str(hw_eval_src) not in sys.path:
        sys.path.insert(0, str(hw_eval_src))
    from dual_track_opd.training.t4_launch import checked_files, checkpoint_record, compose
    from dual_track_opd.training.t4_exclusions import file_sha256

    data_dir = Path(meta["t4_data_dir"]).resolve()
    recipe_path = Path(meta["t4_recipe_yaml"]).resolve()
    files, manifest_sha = checked_files(data_dir, recipe_path)
    if manifest_sha != meta["manifest_sha256"]:
        raise ValueError(f"Data manifest SHA mismatch: {manifest_sha} != {meta['manifest_sha256']}")

    output_dir = (args.output_dir or (Path(meta["phase2_output_root"]) / args.arm)).resolve()
    cli_overrides, arm_env, init_ckpt = build_arm_overrides(
        cfg, args.arm, files=files, output_dir=output_dir, gpus=args.gpus
    )
    checkpoint_record(init_ckpt)
    command = [sys.executable, "-m", "verl.trainer.main_ppo", *cli_overrides]

    verl_spec = find_spec("verl")
    if verl_spec is None or verl_spec.origin is None:
        raise RuntimeError("Pinned veRL package not found in current Python environment.")
    verl_source = Path(verl_spec.origin).resolve().parent

    if not args.execute:
        print(json.dumps({"arm": args.arm, "init_checkpoint": str(init_ckpt), "arm_env": arm_env}, indent=2))
        print(shlex.join(command))
        return 0

    import torch

    if torch.cuda.device_count() != args.gpus:
        raise ValueError(f"Expected {args.gpus} GPUs, found {torch.cuda.device_count()}")

    output_dir.mkdir(parents=True, exist_ok=True)
    overlay = prepare_phase2_verl_overlay(verl_source, output_dir)
    env = build_training_env(overlay, hw_eval_src, arm_env)
    resolved = compose(command, env)

    retain_steps = {int(s) for s in cfg["retention_and_safety"]["retain_hf_steps"]}
    target_steps = int(cfg["frozen_baseline_dapo"]["trainer.total_training_steps"])

    with ExitStack() as stack:
        lock_f = stack.enter_context((output_dir / ".lock").open("a", encoding="utf-8"))
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ckpt_dir = output_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        completed_path = output_dir / "completed.json"
        if completed_path.is_file():
            print(f"[Phase2] Arm {args.arm} already completed: {completed_path}", flush=True)
            return 0

        resumed_step = prepare_resume(ckpt_dir, args.gpus, retain_steps=retain_steps)
        print(f"[Phase2] Arm={args.arm} init={init_ckpt} resumed_step={resumed_step}", flush=True)

        identity = {
            "arm_id": args.arm,
            "priority": cfg["arms"][args.arm]["priority"],
            "launched_at_utc": datetime.now(timezone.utc).isoformat(),
            "argv": command,
            "arm_env": arm_env,
            "checkpoint": checkpoint_record(init_ckpt, digest=False),
            "manifest_sha256": manifest_sha,
            "verifier_sha256": file_sha256(Path(meta["t4_reward_py"]).resolve()),
            "versions": {name: version(name) for name in ("verl", "vllm", "torch", "transformers", "math-verify")},
        }
        if cfg["arms"][args.arm].get("math_reward_in_process"):
            identity["reward_adapter_sha256"] = file_sha256(PROCESS_REWARD)
        write_json(output_dir / "launch.json", identity)
        (output_dir / "resolved.yaml").write_text(resolved, encoding="utf-8")

        train_log = output_dir / "train.log"
        print(f"[Phase2] Streaming veRL output -> {train_log}", flush=True)
        with train_log.open("a", encoding="utf-8") as stream:
            subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

        early_stop_path = ckpt_dir / EARLY_STOP_FILE
        early_stopped = early_stop_path.is_file()
        final_step = latest_step(ckpt_dir)
        if final_step is None:
            raise RuntimeError(f"No checkpoint published in {ckpt_dir}")
        if not early_stopped and final_step != target_steps:
            raise RuntimeError(
                f"Training ended at step {final_step} != expected {target_steps} without early_stopped.json"
            )

        # Ensure final step has verified HF export and prune FSDP .pt shards if configured
        final_folder = ckpt_dir / f"global_step_{final_step}"
        final_hf = export_hf_checkpoint(final_folder)
        if cfg["retention_and_safety"].get("prune_final_fsdp_after_completion", True):
            prune_checkpoints(ckpt_dir, retain_steps=retain_steps | {final_step}, prune_latest_fsdp=True)

        retained_exports: dict[str, str] = {}
        for s in sorted(retain_steps | {final_step}):
            cand = ckpt_dir / f"global_step_{s}" / "actor" / "huggingface_merged"
            if cand.is_dir():
                retained_exports[str(s)] = str(cand)

        completed = {
            "arm_id": args.arm,
            "priority": cfg["arms"][args.arm]["priority"],
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "final_step": final_step,
            "early_stopped": early_stopped,
            "early_stop_info": json.loads(early_stop_path.read_text(encoding="utf-8")) if early_stopped else None,
            "final_hf_export": str(final_hf),
            "retained_hf_exports": retained_exports,
            "validation_dir": str(output_dir / "validation"),
        }
        write_json(completed_path, completed)
        print(f"[Phase2][DONE] Arm={args.arm} final_step={final_step} early_stopped={early_stopped}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
