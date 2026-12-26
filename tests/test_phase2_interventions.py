"""Unit tests for Phase-2 causal interventions, frozen config, overlay, and checkpoint retention."""

from __future__ import annotations

import json
import os
import py_compile
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from interventions.overlong_mask import apply_overlong_loss_mask, detect_truncated_rollouts
from interventions.phase2_checkpoints import (  # noqa: E402
    EARLY_STOP_FILE,
    compute_weighted_accuracy,
    compute_weighted_format_survival,
    prune_checkpoints,
    record_validation_and_check_early_stop,
)
from interventions.phase2_launch import DEFAULT_PHASE2_YAML, build_arm_overrides, load_phase2_config
from interventions.phase2_overlay import prepare_phase2_verl_overlay
from interventions.tail_cov_gate import (  # noqa: E402
    compute_policy_loss_tail_cov_gate,
    compute_tail_covariance_mask,
    register_with_verl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_phase2_config_frozen_and_single_variable_diffs() -> None:
    cfg = load_phase2_config(DEFAULT_PHASE2_YAML)
    base = cfg["frozen_baseline_dapo"]
    assert base["actor_rollout_ref.actor.optim.lr"] == pytest.approx(1e-6)
    assert base["data.train_batch_size"] == 64
    assert base["actor_rollout_ref.rollout.n"] == 8
    assert base["data.max_response_length"] == 8192
    assert base["actor_rollout_ref.actor.clip_ratio_low"] == pytest.approx(0.2)
    assert base["actor_rollout_ref.actor.clip_ratio_high"] == pytest.approx(0.28)
    assert base["trainer.total_training_steps"] == 300
    assert base["trainer.save_freq"] == 50
    assert base["trainer.test_freq"] == 50
    assert base["trainer.val_before_train"] is True

    ret = cfg["retention_and_safety"]
    assert ret["retain_hf_steps"] == [100, 150, 200, 250, 300]
    assert ret["validation_steps"] == [0, 50, 100, 150, 200, 250, 300]

    arms = cfg["arms"]
    assert list(arms.keys()) == ["I2_base_dapo", "C0_overlong_mask", "I3a_tail_cov_gate", "I4_iso_temp_kl"]
    assert [arms[k]["priority"] for k in arms] == ["P1", "P2", "P3", "P4"]
    assert arms["I2_base_dapo"]["init_checkpoint_id"] == "qwen3_vl_8b_base"
    assert arms["I2_base_dapo"]["overrides"] == {}
    assert arms["C0_overlong_mask"]["interventions"]["overlong_mask"] is True
    assert arms["I3a_tail_cov_gate"]["overrides"]["actor_rollout_ref.actor.policy_loss.loss_mode"] == "tail_cov_gate"
    assert arms["I3a_tail_cov_gate"]["overrides"]["actor_rollout_ref.actor.policy_loss.clip_cov_ratio"] == pytest.approx(0.001)
    assert arms["I4_iso_temp_kl"]["overrides"]["actor_rollout_ref.rollout.temperature"] == pytest.approx(0.814453125)
    assert arms["I4_iso_temp_kl"]["overrides"]["actor_rollout_ref.actor.use_kl_loss"] is True
    assert arms["I4_iso_temp_kl"]["overrides"]["actor_rollout_ref.actor.kl_loss_coef"] == pytest.approx(0.01)

    dummy_files = {"train": ["/tmp/train.parquet"], "validation": ["/tmp/val.parquet"]}
    args_p3, env_p3, _ = build_arm_overrides(cfg, "I3a_tail_cov_gate", files=dummy_files, output_dir=Path("/tmp/p3"))
    assert env_p3["PDP_OVERLONG_MASK"] == "1"
    assert env_p3["PDP_TAIL_COV_Q"] == "0.001"
    assert any("actor_rollout_ref.actor.policy_loss.loss_mode=\"tail_cov_gate\"" == a for a in args_p3)


def test_overlong_mask_detection_and_zeroing() -> None:
    # 4 rollouts, max_response_length=8
    # row 0: length 5, ended with EOS (151645) -> keep
    # row 1: length 8, ended with non-EOS (999) -> truncated -> mask=0
    # row 2: length 8, ended with EOS (151645) -> hit cap WITH EOS -> keep
    # row 3: length 8, ended with EOS2 (151643) -> hit cap WITH EOS -> keep
    responses = torch.tensor(
        [
            [10, 11, 12, 13, 151645, 0, 0, 0],
            [10, 11, 12, 13, 14, 15, 16, 999],
            [10, 11, 12, 13, 14, 15, 16, 151645],
            [10, 11, 12, 13, 14, 15, 16, 151643],
        ],
        dtype=torch.long,
    )
    rmask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.int64,
    )
    trunc = detect_truncated_rollouts(responses, rmask, max_response_length=8)
    assert trunc.tolist() == [False, True, False, False]

    masked, metrics = apply_overlong_loss_mask(responses, rmask, max_response_length=8)
    assert masked[0].sum().item() == 5
    assert masked[1].sum().item() == 0
    assert masked[2].sum().item() == 8
    assert masked[3].sum().item() == 8
    assert metrics["phase2/overlong_masked_rollouts"] == pytest.approx(1.0)
    assert metrics["phase2/overlong_masked_rollout_frac"] == pytest.approx(0.25)
    assert metrics["phase2/overlong_masked_token_frac"] == pytest.approx(8.0 / 29.0)


def test_tail_cov_gate_masks_exact_top_q_and_zeros_grad() -> None:
    torch.manual_seed(0)
    bsz, seq = 4, 250  # 1000 valid tokens -> q=0.002 masks exactly 2 tokens
    log_prob = torch.randn(bsz, seq, requires_grad=True)
    old_log_prob = log_prob.detach().clone()
    advantages = torch.randn(bsz, seq)
    rmask = torch.ones(bsz, seq, dtype=torch.bool)

    # Inject 2 extreme covariance outliers (one positive, one negative covariance)
    with torch.no_grad():
        log_prob[0, 10] = -80.0
        advantages[0, 10] = 3.0
        log_prob[2, 77] = -70.0
        advantages[2, 77] = -3.5
        old_log_prob[0, 10] = -80.0
        old_log_prob[2, 77] = -70.0

    eff_mask, diag = compute_tail_covariance_mask(log_prob, advantages, rmask, q=0.002)
    assert int(eff_mask.sum().item()) == 998
    assert not bool(eff_mask[0, 10].item())
    assert not bool(eff_mask[2, 77].item())
    assert diag["actor/tail_cov_masked_frac"] == pytest.approx(0.002)
    assert diag["actor/tail_cov_kappa_q"] > 50.0

    # Verify full veRL policy loss forward + backward zeroes gradient on the 2 masked tokens
    register_with_verl()
    from verl.trainer.ppo.core_algos import get_policy_loss_fn

    fn = get_policy_loss_fn("tail_cov_gate")
    assert fn is compute_policy_loss_tail_cov_gate

    cfg = SimpleNamespace(
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
        clip_ratio_c=3.0,
        policy_loss=SimpleNamespace(clip_cov_ratio=0.002),
        global_batch_info={"dp_size": 1, "batch_num_tokens": 1000},
    )
    os.environ.pop("PDP_TAIL_COV_Q", None)
    loss, metrics = fn(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=rmask,
        loss_agg_mode="token-mean",
        config=cfg,
    )
    loss.backward()
    assert log_prob.grad is not None
    assert float(log_prob.grad[0, 10].item()) == 0.0
    assert float(log_prob.grad[2, 77].item()) == 0.0
    assert float(log_prob.grad[1, 5].abs().item()) > 0.0
    assert "actor/tail_cov_kappa_q" in metrics


def test_early_stop_consecutive_rule_and_checkpoint_retention(tmp_path: Path) -> None:
    # Step 50 low format should NOT trigger early stop (min_step=100)
    m_low = {
        "val-aux/t4_math/format_ok/mean@1": 0.02,
        "val-aux/t4_comprehensive/format_ok/mean@1": 0.03,
        "val-core/t4_math/acc/mean@1": 0.01,
        "val-core/t4_comprehensive/acc/mean@1": 0.01,
    }
    m_ok = {
        "val-aux/t4_math/format_ok/mean@1": 0.95,
        "val-aux/t4_comprehensive/format_ok/mean@1": 0.95,
        "val-core/t4_math/acc/mean@1": 0.78,
        "val-core/t4_comprehensive/acc/mean@1": 0.76,
    }
    assert compute_weighted_format_survival(m_low) == pytest.approx((320 * 0.02 + 280 * 0.03) / 600)
    assert compute_weighted_accuracy(m_ok) == pytest.approx((320 * 0.78 + 280 * 0.76) / 600)

    assert record_validation_and_check_early_stop(tmp_path, 0, m_ok) is False
    assert record_validation_and_check_early_stop(tmp_path, 50, m_low) is False
    assert record_validation_and_check_early_stop(tmp_path, 100, m_ok) is False
    assert record_validation_and_check_early_stop(tmp_path, 150, m_low) is False
    assert not (tmp_path / EARLY_STOP_FILE).exists()
    # Second consecutive < 0.05 at step 200 triggers early stop
    assert record_validation_and_check_early_stop(tmp_path, 200, m_low) is True
    assert (tmp_path / EARLY_STOP_FILE).is_file()
    stop_data = json.loads((tmp_path / EARLY_STOP_FILE).read_text(encoding="utf-8"))
    assert stop_data["stop_step"] == 200


def test_phase2_verl_overlay_applies_and_compiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import verl

    verl_src = Path(verl.__file__).resolve().parent
    overlay = prepare_phase2_verl_overlay(verl_src, tmp_path)
    for rel in (
        "verl/trainer/constants_ppo.py",
        "verl/utils/checkpoint/fsdp_checkpoint_manager.py",
        "verl/trainer/ppo/core_algos.py",
        "verl/trainer/ppo/v1/trainer_base.py",
    ):
        target = overlay / rel
        assert target.is_file()
        py_compile.compile(str(target), doraise=True)

    # Verify patched constants_ppo forwards PYTHONPATH and PDP_* env vars to Ray workers
    spec = importlib.util.spec_from_file_location("pdp_test_constants_ppo", overlay / "verl/trainer/constants_ppo.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setenv("PYTHONPATH", "/overlay:/repo:/hw")
    monkeypatch.setenv("PDP_OVERLONG_MASK", "1")
    monkeypatch.setenv("PDP_TAIL_COV_Q", "0.001")
    monkeypatch.setenv("PDP_RETAIN_HF_STEPS", "100,150,200,250,300")
    renv = mod.get_ppo_ray_runtime_env()
    assert renv["env_vars"]["PYTHONPATH"] == "/overlay:/repo:/hw"
    assert renv["env_vars"]["PDP_OVERLONG_MASK"] == "1"
    assert renv["env_vars"]["PDP_TAIL_COV_Q"] == "0.001"
    assert renv["env_vars"]["PDP_RETAIN_HF_STEPS"] == "100,150,200,250,300"

    # Re-calling with same inputs reuses existing overlay cleanly
    overlay2 = prepare_phase2_verl_overlay(verl_src, tmp_path)
    assert overlay2 == overlay


def test_phase2_train_manifests_builder(tmp_path: Path) -> None:
    from mcp_jobs.build_phase2_manifests import build_phase2_train_manifests

    written = build_phase2_train_manifests(out_dir=tmp_path)
    assert list(written.keys()) == ["I2_base_dapo", "C0_overlong_mask", "I3a_tail_cov_gate", "I4_iso_temp_kl"]
    for arm_id, path in written.items():
        assert path.is_file()
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["gpu_count"] == 8
        assert f"--arm {arm_id}" in payload["command"]


def test_phase2_summary_aggregator_includes_m1_baseline(tmp_path: Path) -> None:
    from probes.summarize_phase2 import build_phase2_summary, render_phase2_summary_md

    summary = build_phase2_summary(
        results_root=tmp_path / "phase2_res",
        m1_results_dir=REPO_ROOT / "results" / "m1",
        output_root=tmp_path / "phase2_out",
    )
    assert summary["arms"][0]["arm_id"] == "baseline_t4_dapo"
    assert summary["arms"][0]["val_summary"]["peak_step"] == 100
    assert summary["arms"][0]["val_summary"]["peak_accuracy"] == pytest.approx(0.785)
    md = render_phase2_summary_md(summary)
    assert "baseline_t4_dapo" in md
    assert "I2_base_dapo" in md
