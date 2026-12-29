"""Build a verified, run-specific veRL overlay for Phase-2 causal interventions.

Never mutates the installed veRL checkout. Copies veRL into `<run_root>/verl-phase2-overlay/verl`
and applies exact, assertion-checked hooks for:
1. `constants_ppo.py`: forward `PYTHONPATH` and all `PDP_*` env vars to Ray workers.
2. `fsdp_checkpoint_manager.py`: serialized GPFS-safe rank archive writes.
3. `core_algos.py`: lazy registration of `tail_cov_gate` in `POLICY_LOSS_REGISTRY`.
4. `trainer_base.py`:
   - Retained HF checkpoint export at steps 100/150/200/250/300 (no rolling deletion).
   - Overlong truncation loss masking (`PDP_OVERLONG_MASK=1`) syncing `response_mask` and `loss_mask`.
   - Consecutive-collapse early-stop check (`format_survival < 0.05` twice in a row at step >= 100).
5. `replay_buffer.py`: optional timeout when synchronous DAPO waits for remaining rollouts.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

OVERLAY_VERSION = "phase2_overlay_v4"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _replace_once(text: str, old: str, new: str, *, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"Overlay patch {label!r} expected 1 occurrence, found {count}.")
    return text.replace(old, new, 1)


def _patch_constants_ppo(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    src = _replace_once(
        src,
        "    for key in (\n"
        "        \"PYTHONHASHSEED\",\n"
        "        \"CUBLAS_WORKSPACE_CONFIG\",\n"
        "        \"FLASH_ATTENTION_DETERMINISTIC\",\n"
        "        \"NCCL_DETERMINISTIC\",\n"
        "        \"NCCL_ALGO\",\n"
        "    ):\n"
        "        val = os.environ.get(key)\n"
        "        if val is not None:\n"
        "            runtime_env[\"env_vars\"][key] = val\n"
        "    return runtime_env",
        "    for key in (\n"
        "        \"PYTHONHASHSEED\",\n"
        "        \"CUBLAS_WORKSPACE_CONFIG\",\n"
        "        \"FLASH_ATTENTION_DETERMINISTIC\",\n"
        "        \"NCCL_DETERMINISTIC\",\n"
        "        \"NCCL_ALGO\",\n"
        "        \"PYTHONPATH\",\n"
        "    ):\n"
        "        val = os.environ.get(key)\n"
        "        if val is not None:\n"
        "            runtime_env[\"env_vars\"][key] = val\n"
        "    for key, val in os.environ.items():\n"
        "        if key.startswith(\"PDP_\"):\n"
        "            runtime_env[\"env_vars\"][key] = val\n"
        "    return runtime_env",
        label="constants_ppo_forward_pdp_env",
    )
    path.write_text(src, encoding="utf-8")


def _patch_fsdp_checkpoint_manager(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    src = _replace_once(
        src,
        "from .checkpoint_manager import BaseCheckpointManager",
        "from interventions.phase2_checkpoints import save_rank_archive\n\nfrom .checkpoint_manager import BaseCheckpointManager",
        label="fsdp_ckpt_import",
    )
    src = _replace_once(
        src,
        "                    torch.save(model_state_dict, model_path)",
        "                    save_rank_archive(model_state_dict, model_path)",
        label="fsdp_ckpt_model_save",
    )
    src = _replace_once(
        src,
        "                    torch.save(optimizer_state_dict, optim_path)",
        "                    save_rank_archive(optimizer_state_dict, optim_path)",
        label="fsdp_ckpt_optim_save",
    )
    src = _replace_once(
        src,
        "                    torch.save(extra_state_dict, extra_path)",
        "                    save_rank_archive(extra_state_dict, extra_path)",
        label="fsdp_ckpt_extra_save",
    )
    path.write_text(src, encoding="utf-8")


def _patch_core_algos(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    target = (
        "def get_policy_loss_fn(name):\n"
        "    \"\"\"Get the policy loss with a given name."
    )
    if target not in src:
        raise ValueError("Could not locate get_policy_loss_fn in core_algos.py")
    src = _replace_once(
        src,
        "    loss_name = name\n    if loss_name not in POLICY_LOSS_REGISTRY:",
        (
            "    loss_name = name\n"
            "    if loss_name == 'tail_cov_gate' and loss_name not in POLICY_LOSS_REGISTRY:\n"
            "        from interventions.tail_cov_gate import register_with_verl\n"
            "        register_with_verl()\n"
            "    if loss_name not in POLICY_LOSS_REGISTRY:"
        ),
        label="core_algos_tail_cov_gate",
    )
    path.write_text(src, encoding="utf-8")


def _patch_trainer_base(path: Path) -> None:
    src = path.read_text(encoding="utf-8")

    # 1. Imports
    src = _replace_once(
        src,
        "from pprint import pprint\nfrom typing import Any, Optional",
        (
            "from pathlib import Path\n"
            "from pprint import pprint\n"
            "from typing import Any, Optional"
        ),
        label="trainer_base_path_import",
    )
    src = _replace_once(
        src,
        "from verl.checkpoint_engine import CheckpointEngineManager",
        (
            "from interventions.overlong_mask import apply_overlong_loss_mask\n"
            "from interventions.phase2_checkpoints import (\n"
            "    begin_checkpoint,\n"
            "    publish_checkpoint,\n"
            "    record_validation_and_check_early_stop,\n"
            ")\n\n"
            "from verl.checkpoint_engine import CheckpointEngineManager"
        ),
        label="trainer_base_pdp_imports",
    )

    # 2. Initial validation logging hook
    src = _replace_once(
        src,
        (
            "            pprint(f\"Initial validation metrics: {val_metrics}\")\n"
            "            self.logger.log(data=val_metrics, step=self.global_steps)"
        ),
        (
            "            pprint(f\"Initial validation metrics: {val_metrics}\")\n"
            "            record_validation_and_check_early_stop(\n"
            "                Path(self.config.trainer.default_local_dir), self.global_steps, val_metrics\n"
            "            )\n"
            "            self.logger.log(data=val_metrics, step=self.global_steps)"
        ),
        label="trainer_base_init_val",
    )

    # 3. Periodic validation + early-stop check
    src = _replace_once(
        src,
        (
            "                    self.on_validate_begin()\n"
            "                    val_metrics: dict = self._validate()\n"
            "                    self.on_validate_end()\n"
            "                    if is_last_step:\n"
            "                        last_val_metrics = val_metrics\n"
            "                metrics.update(val_metrics)"
        ),
        (
            "                    self.on_validate_begin()\n"
            "                    val_metrics: dict = self._validate()\n"
            "                    self.on_validate_end()\n"
            "                    early_stopped = record_validation_and_check_early_stop(\n"
            "                        Path(self.config.trainer.default_local_dir), self.global_steps, val_metrics\n"
            "                    )\n"
            "                    if early_stopped:\n"
            "                        is_last_step = True\n"
            "                    if is_last_step:\n"
            "                        last_val_metrics = val_metrics\n"
            "                metrics.update(val_metrics)"
        ),
        label="trainer_base_periodic_val",
    )

    # 4. Atomic checkpoint publish + retained HF export at steps 100/150/200/250/300
    old_save_start = (
        "    def _save_checkpoint(self):\n"
        "        \"\"\"Save actor, critic, and dataloader checkpoints to local (and optionally remote) storage.\"\"\"\n"
        "        from verl.utils.fs import local_mkdir_safe\n\n"
        "        local_global_step_folder = os.path.join(\n"
        "            self.config.trainer.default_local_dir, f\"global_step_{self.global_steps}\"\n"
        "        )"
    )
    new_save_start = (
        "    def _save_checkpoint(self):\n"
        "        \"\"\"Save actor and dataloader state into a staging dir, then publish & export retained HF steps.\"\"\"\n"
        "        checkpoint_root = Path(self.config.trainer.default_local_dir)\n"
        "        stage = begin_checkpoint(checkpoint_root, self.global_steps)\n"
        "        local_global_step_folder = str(stage)"
    )
    src = _replace_once(src, old_save_start, new_save_start, label="trainer_base_save_start")

    old_save_data = (
        "        # save dataloader state\n"
        "        local_mkdir_safe(local_global_step_folder)\n"
        "        dataloader_local_path = os.path.join(local_global_step_folder, \"data.pt\")"
    )
    new_save_data = (
        "        # save dataloader state\n"
        "        dataloader_local_path = os.path.join(local_global_step_folder, \"data.pt\")"
    )
    src = _replace_once(src, old_save_data, new_save_data, label="trainer_base_save_data")

    old_save_end = (
        "        # write latest checkpointed iteration tracker for atomic resume\n"
        "        actor_ckpt_cfg = self.config.actor_rollout_ref.actor.get(\"checkpoint\", {})\n"
        "        if actor_ckpt_cfg.get(\"async_save\", False):\n"
        "            logger.info(\"skip write latest_checkpointed_iteration.txt when async_save is True\")\n"
        "            return\n"
        "        local_latest_checkpointed_iteration = os.path.join(\n"
        "            self.config.trainer.default_local_dir, \"latest_checkpointed_iteration.txt\"\n"
        "        )\n"
        "        with open(local_latest_checkpointed_iteration, \"w\") as f:\n"
        "            f.write(str(self.global_steps))"
    )
    new_save_end = (
        "        publish_checkpoint(checkpoint_root, stage, self.global_steps, self.config.trainer.n_gpus_per_node)"
    )
    src = _replace_once(src, old_save_end, new_save_end, label="trainer_base_save_end")
    src = _replace_once(
        src,
        "        self.on_train_begin()\n        last_val_metrics = None",
        (
            "        extra_checkpoint_steps = {\n"
            "            int(step) for step in os.getenv(\"PDP_EXTRA_CHECKPOINT_STEPS\", \"\").split(\",\") if step\n"
            "        }\n"
            "        self.on_train_begin()\n"
            "        last_val_metrics = None"
        ),
        label="trainer_base_extra_checkpoint_steps",
    )
    src = _replace_once(
        src,
        "                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0",
        (
            "                    is_last_step\n"
            "                    or self.global_steps % self.config.trainer.save_freq == 0\n"
            "                    or self.global_steps in extra_checkpoint_steps"
        ),
        label="trainer_base_extra_checkpoint_due",
    )

    # 5. Overlong truncation loss masking in _compute_advantage (when PDP_OVERLONG_MASK=1)
    old_adv_fetch = (
        "    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:\n"
        "        \"\"\"Compute the advantage of the batch.\"\"\"\n"
        "        fields = [\"uid\", \"response_mask\", \"rm_scores\", \"rollout_log_probs\", \"old_log_probs\", \"ref_log_prob\", \"values\"]"
    )
    new_adv_fetch = (
        "    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:\n"
        "        \"\"\"Compute the advantage of the batch.\"\"\"\n"
        "        overlong_mask_enabled = os.environ.get(\"PDP_OVERLONG_MASK\", \"0\") == \"1\"\n"
        "        fields = [\"uid\", \"response_mask\", \"rm_scores\", \"rollout_log_probs\", \"old_log_probs\", \"ref_log_prob\", \"values\"]\n"
        "        if overlong_mask_enabled:\n"
        "            fields.append(\"responses\")"
    )
    src = _replace_once(src, old_adv_fetch, new_adv_fetch, label="trainer_base_adv_fetch")

    old_adv_write = (
        "        # 4. write nested advantages and returns back to TransferQueue\n"
        "        fields = [\"advantages\", \"returns\"]\n"
        "        if self.config.algorithm.use_kl_in_reward:\n"
        "            fields.append(\"token_level_rewards\")\n"
        "        if rollout_correction:\n"
        "            fields.append(\"response_mask\")\n"
        "            if \"rollout_is_weights\" in data.batch:\n"
        "                fields.append(\"rollout_is_weights\")\n\n"
        "        output = {}\n"
        "        for field in fields:\n"
        "            output[field] = response_to_nested(data.batch[field], response_mask)"
    )
    new_adv_write = (
        "        # 3b. Phase-2 C0 overlong truncation loss masking (after group advantage normalization)\n"
        "        if overlong_mask_enabled:\n"
        "            eos_env = os.environ.get(\"PDP_EOS_TOKEN_IDS\", \"151645,151643\")\n"
        "            eos_ids = [int(x.strip()) for x in eos_env.split(\",\") if x.strip()]\n"
        "            masked_rmask, ol_metrics = apply_overlong_loss_mask(\n"
        "                responses=data.batch[\"responses\"],\n"
        "                response_mask=data.batch[\"response_mask\"],\n"
        "                max_response_length=int(self.config.data.max_response_length),\n"
        "                eos_token_ids=eos_ids,\n"
        "            )\n"
        "            metrics.update(ol_metrics)\n"
        "            if masked_rmask.bool().sum().item() > 0:\n"
        "                data.batch[\"response_mask\"] = masked_rmask\n"
        "                data.batch[\"advantages\"] = data.batch[\"advantages\"] * masked_rmask.to(data.batch[\"advantages\"].dtype)\n"
        "                data.batch[\"returns\"] = data.batch[\"returns\"] * masked_rmask.to(data.batch[\"returns\"].dtype)\n"
        "            else:\n"
        "                data.batch[\"advantages\"] = torch.zeros_like(data.batch[\"advantages\"])\n"
        "                data.batch[\"returns\"] = torch.zeros_like(data.batch[\"returns\"])\n\n"
        "        # 4. write nested advantages and returns back to TransferQueue\n"
        "        fields = [\"advantages\", \"returns\"]\n"
        "        if self.config.algorithm.use_kl_in_reward:\n"
        "            fields.append(\"token_level_rewards\")\n"
        "        if rollout_correction or overlong_mask_enabled:\n"
        "            fields.append(\"response_mask\")\n"
        "            if rollout_correction and \"rollout_is_weights\" in data.batch:\n"
        "                fields.append(\"rollout_is_weights\")\n\n"
        "        output = {}\n"
        "        for field in fields:\n"
        "            output[field] = response_to_nested(data.batch[field], response_mask)\n"
        "        if overlong_mask_enabled and \"response_mask\" in output:\n"
        "            output[\"loss_mask\"] = output[\"response_mask\"]"
    )
    src = _replace_once(src, old_adv_write, new_adv_write, label="trainer_base_adv_write")

    path.write_text(src, encoding="utf-8")


def _patch_replay_buffer(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    src = _replace_once(
        src,
        "        draining = False\n        max_inflight_prompts = 0",
        (
            "        draining = False\n"
            "        drain_timeout = int(os.getenv(\"PDP_DAPO_DRAIN_TIMEOUT_SECONDS\", \"0\"))\n"
            "        last_inflight = frozenset()\n"
            "        drain_progress_at = 0.0\n"
            "        max_inflight_prompts = 0"
        ),
        label="sync_dapo_drain_timeout_config",
    )
    src = _replace_once(
        src,
        "            last_debug_time = self._wait_for_next_poll(partition_id, last_debug_time)\n\n"
        "        selected_uids = set(selected_prompt_uids)",
        (
            "            if drain_timeout > 0 and draining and inflight_count:\n"
            "                inflight = frozenset(self.pending_keys[partition_id] | self.running_keys[partition_id])\n"
            "                now = time.monotonic()\n"
            "                if inflight != last_inflight:\n"
            "                    last_inflight = inflight\n"
            "                    drain_progress_at = now\n"
            "                elif now - drain_progress_at >= drain_timeout:\n"
            "                    raise TimeoutError(\n"
            "                        f\"[Phase2][DAPO_DRAIN_TIMEOUT] step={global_steps} \"\n"
            "                        f\"no rollout group completed for {drain_timeout}s \"\n"
            "                        f\"finished={len(sampleable_keys)} inflight={sorted(inflight)}\"\n"
            "                    )\n\n"
            "            last_debug_time = self._wait_for_next_poll(partition_id, last_debug_time)\n\n"
            "        selected_uids = set(selected_prompt_uids)"
        ),
        label="sync_dapo_drain_timeout",
    )
    path.write_text(src, encoding="utf-8")


def prepare_phase2_verl_overlay(verl_source: Path, run_root: Path) -> Path:
    """Create or reuse a verified veRL overlay under `<run_root>/verl-phase2-overlay`."""
    verl_source = verl_source.resolve()
    run_root = run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)

    patched_relpaths = (
        "trainer/constants_ppo.py",
        "utils/checkpoint/fsdp_checkpoint_manager.py",
        "trainer/ppo/core_algos.py",
        "trainer/ppo/v1/trainer_base.py",
        "trainer/ppo/v1/replay_buffer.py",
    )
    identity = {
        "overlay_version": OVERLAY_VERSION,
        "source": str(verl_source),
        "overlay_script_sha256": _file_sha256(Path(__file__).resolve()),
        "files": {rel: _file_sha256(verl_source / rel) for rel in patched_relpaths},
    }
    overlay = run_root / "verl-phase2-overlay"
    receipt = overlay / "identity.json"

    with (run_root / ".verl-phase2-overlay.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if overlay.exists():
            if receipt.is_file() and json.loads(receipt.read_text(encoding="utf-8")) == identity:
                return overlay
            shutil.rmtree(overlay)
        with tempfile.TemporaryDirectory(dir=run_root, prefix=".verl-phase2-build-") as tmp:
            stage = Path(tmp) / "overlay"
            shutil.copytree(
                verl_source,
                stage / "verl",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            _patch_constants_ppo(stage / "verl" / "trainer" / "constants_ppo.py")
            _patch_fsdp_checkpoint_manager(stage / "verl" / "utils" / "checkpoint" / "fsdp_checkpoint_manager.py")
            _patch_core_algos(stage / "verl" / "trainer" / "ppo" / "core_algos.py")
            _patch_trainer_base(stage / "verl" / "trainer" / "ppo" / "v1" / "trainer_base.py")
            _patch_replay_buffer(stage / "verl" / "trainer" / "ppo" / "v1" / "replay_buffer.py")
            (stage / "identity.json").write_text(
                json.dumps(identity, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            stage.rename(overlay)
    return overlay
