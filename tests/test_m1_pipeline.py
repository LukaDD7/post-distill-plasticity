#!/usr/bin/env python3
"""CPU unit and integration tests for M1 Phase-1 probe jobs (no GPU required)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcp_jobs.build_m1_manifests import build_m1_plan, check_m0_gate
from mcp_jobs.common import compute_group_advantages, compute_sample_id, shutdown_vllm_and_exit
from mcp_jobs.job1_rollout_passk import write_rollouts
from mcp_jobs.job1b_iso_entropy_calibrate import (
    binary_search_temperature,
    compute_exact_scaled_entropy_from_hidden,
)
from mcp_jobs.job2_logprob_entropy import write_token_stats
from mcp_jobs.job4_grad_geometry import (
    MODULE_GROUPS,
    _build_modules_payload,
    accumulate_group_gradients,
    accumulate_pg_group_gradients,
    build_module_param_groups,
    classify_param_group,
    compute_filter_wise_sharpness,
    cosine_similarity_cpu,
    select_disjoint_domain_batches,
)
from mcp_jobs.merge_shards import merge_shard_files
from probes.forking_covariance import analyze_token_stats, analyze_token_stats_parquet
from probes.parse_val_jsonl_curve import build_val_jsonl_curve
from probes.suffix_drift import analyze_step, analyze_step_parquet


class DummyQwen3VLConfig:
    class TextCfg:
        num_hidden_layers = 12

    text_config = TextCfg()


class DummySelfAttn(torch.nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(d, d, bias=False)
        self.o_proj = torch.nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(torch.tanh(self.q_proj(x)))


class DummyMLP(torch.nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.up_proj = torch.nn.Linear(d, d, bias=False)
        self.down_proj = torch.nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.relu(self.up_proj(x)))


class DummyLayer(torch.nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.self_attn = DummySelfAttn(d)
        self.mlp = DummyMLP(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.self_attn(x) + 0.1 * self.mlp(x)


class DummyVisual(torch.nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.merger = torch.nn.Sequential()
        self.merger.add_module("linear_fc1", torch.nn.Linear(d, d))


class DummyLangModel(torch.nn.Module):
    def __init__(self, vocab: int, d: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab, d)
        self.layers = torch.nn.ModuleList([DummyLayer(d) for _ in range(num_layers)])


class DummyQwen3VLBackbone(torch.nn.Module):
    def __init__(self, vocab: int, d: int, num_layers: int) -> None:
        super().__init__()
        self.visual = DummyVisual(d)
        self.language_model = DummyLangModel(vocab, d, num_layers)

    def forward(self, input_ids: torch.Tensor, **kwargs) -> tuple[torch.Tensor]:
        h = self.language_model.embed_tokens(input_ids)
        h = h + 0.05 * self.visual.merger.linear_fc1(h)
        for layer in self.language_model.layers:
            h = layer(h)
        return (h,)


class DummyQwen3VLForCG(torch.nn.Module):
    def __init__(self, vocab: int = 32, d: int = 12, num_layers: int = 12) -> None:
        super().__init__()
        self.config = DummyQwen3VLConfig()
        self.model = DummyQwen3VLBackbone(vocab, d, num_layers)
        self.lm_head = torch.nn.Linear(d, vocab, bias=False)


def test_param_group_classification() -> None:
    assert classify_param_group("lm_head.weight", 36) == "lm_head"
    assert classify_param_group("model.visual.merger.linear_fc1.weight", 36) == "vision_projector"
    assert classify_param_group("model.visual.deepstack_merger_list.2.linear_fc2.bias", 36) == "vision_projector"
    assert classify_param_group("model.language_model.layers.0.self_attn.q_proj.weight", 36) == "early_attn"
    assert classify_param_group("model.language_model.layers.7.self_attn.v_proj.weight", 36) == "early_attn"
    assert classify_param_group("model.language_model.layers.8.self_attn.q_proj.weight", 36) is None
    assert classify_param_group("model.language_model.layers.27.mlp.down_proj.weight", 36) is None
    assert classify_param_group("model.language_model.layers.28.mlp.gate_proj.weight", 36) == "late_mlp"
    assert classify_param_group("model.language_model.layers.35.mlp.down_proj.weight", 36) == "late_mlp"
    assert classify_param_group("model.language_model.layers.35.self_attn.q_proj.weight", 36) is None


def test_grad_geometry_zero_mutation_and_probe_d() -> None:
    torch.manual_seed(123)
    model = DummyQwen3VLForCG(vocab=32, d=12, num_layers=12).eval()
    groups = build_module_param_groups(model)
    for g in MODULE_GROUPS:
        assert len(groups[g]) > 0, f"Empty group {g}"

    before_weights = {n: p.detach().clone() for n, p in model.named_parameters()}

    def _make_items(seed_offset: int, n_items: int = 4) -> list[dict]:
        gen = torch.Generator().manual_seed(seed_offset)
        items = []
        for i in range(n_items):
            p_ids = torch.randint(0, 32, (1, 6), generator=gen)
            r_ids = torch.randint(0, 32, (1, 5), generator=gen)
            items.append(
                {
                    "sample_id": f"s_{seed_offset}_{i}",
                    "domain": "math" if seed_offset < 10 else "comp",
                    "input_ids": torch.cat([p_ids, r_ids], dim=1),
                    "prompt_len": 6,
                    "resp_len": 5,
                    "target_ids": r_ids[0],
                    "extra": {},
                }
            )
        return items

    math_a = _make_items(1)
    math_b = _make_items(2)
    comp_a = _make_items(11)
    comp_b = _make_items(12)

    g_ma, tok_ma, _ = accumulate_group_gradients(model, math_a, groups, device=torch.device("cpu"), chunk_size=2)
    g_mb, tok_mb, _ = accumulate_group_gradients(model, math_b, groups, device=torch.device("cpu"), chunk_size=2)
    g_ca, tok_ca, _ = accumulate_group_gradients(model, comp_a, groups, device=torch.device("cpu"), chunk_size=2)
    g_cb, tok_cb, _ = accumulate_group_gradients(model, comp_b, groups, device=torch.device("cpu"), chunk_size=2)

    assert tok_ma == 20 and tok_ca == 20
    for g in MODULE_GROUPS:
        assert abs(cosine_similarity_cpu(g_ma[g], g_ma[g]) - 1.0) < 1e-6
        assert -1.0001 <= cosine_similarity_cpu(g_ma[g], g_ca[g]) <= 1.0001

    sharp = compute_filter_wise_sharpness(
        model,
        math_a[:2] + comp_a[:2],
        rhos=[0.005, 0.01, 0.02],
        num_draws=3,
        seed=42,
        device=torch.device("cpu"),
        chunk_size=2,
    )
    assert len(sharp["perturbations"]) == 3
    assert all(len(e["losses"]) == 3 for e in sharp["perturbations"])

    for n, p in model.named_parameters():
        assert torch.equal(before_weights[n], p.detach()), f"Weight mutated for {n}!"

    payload = {
        "checkpoint_id": "dummy_ckpt",
        "modules": {
            g: {
                "self_cosine": {
                    "math": cosine_similarity_cpu(g_ma[g], g_mb[g]),
                    "comp": cosine_similarity_cpu(g_ca[g], g_cb[g]),
                },
                "cross_cosine": {"math__comp": cosine_similarity_cpu(g_ma[g], g_ca[g])},
                "token_counts": {"math": tok_ma + tok_mb, "comp": tok_ca + tok_cb},
            }
            for g in MODULE_GROUPS
        },
        "sharpness": sharp,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        in_p = Path(tmpdir) / "grad_stats.json"
        out_p = Path(tmpdir) / "probe_d.json"
        in_p.write_text(json.dumps(payload), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "probes/domain_geometry.py", "--input", str(in_p), "--out", str(out_p)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        rep = json.loads(out_p.read_text())
        assert set(rep["module_alignments"].keys()) == set(MODULE_GROUPS)
        assert "module_alignments_pg" not in rep
        assert len(rep["basin_sharpness"]["by_rho"]) == 3


def test_grad_geometry_modules_pg_and_untruncated_token_share() -> None:
    torch.manual_seed(321)
    model = DummyQwen3VLForCG(vocab=32, d=12, num_layers=12).eval()
    groups = build_module_param_groups(model)
    group_param_counts = {g: sum(p.numel() for _, p in plist) for g, plist in groups.items()}
    before_weights = {n: p.detach().clone() for n, p in model.named_parameters()}

    def _make_pg_batch(seed_offset: int, dom: str, n_prompts: int = 10, n_zero_var: int = 2) -> list[dict]:
        gen = torch.Generator().manual_seed(seed_offset)
        rollout_meta = []
        for p_idx in range(n_prompts):
            sid = f"{dom}_{seed_offset}_p{p_idx}"
            for r_idx in range(8):
                if p_idx < n_zero_var:
                    correct = True  # zero-variance prompt -> advantage 0
                else:
                    correct = r_idx < 4
                rollout_meta.append({"sample_id": sid, "rollout_idx": r_idx, "correct": correct})
        adv_map = compute_group_advantages(rollout_meta)
        items = []
        for rec in rollout_meta:
            sid = rec["sample_id"]
            r_idx = rec["rollout_idx"]
            p_ids = torch.randint(0, 32, (1, 5), generator=gen)
            r_ids = torch.randint(0, 32, (1, 4), generator=gen)
            items.append(
                {
                    "sample_id": sid,
                    "domain": dom,
                    "rollout_idx": r_idx,
                    "input_ids": torch.cat([p_ids, r_ids], dim=1),
                    "prompt_len": 5,
                    "resp_len": 4,
                    "raw_resp_len": 6000 if dom == "math" else 1000,
                    "advantage": adv_map[(sid, r_idx)],
                    "target_ids": r_ids[0],
                    "extra": {},
                }
            )
        return items

    math_a = _make_pg_batch(101, "math", n_prompts=10, n_zero_var=2)
    math_b = _make_pg_batch(102, "math", n_prompts=10, n_zero_var=2)
    comp_a = _make_pg_batch(201, "comp", n_prompts=10, n_zero_var=2)
    comp_b = _make_pg_batch(202, "comp", n_prompts=10, n_zero_var=2)

    pg_grads = {}
    for key, batch in (
        (("math", "A"), math_a),
        (("math", "B"), math_b),
        (("comp", "A"), comp_a),
        (("comp", "B"), comp_b),
    ):
        g_pg, stats = accumulate_pg_group_gradients(
            model,
            batch,
            groups,
            device=torch.device("cpu"),
            chunk_size=2,
            min_nonzero_adv_prompts=8,
        )
        pg_grads[key] = g_pg
        assert stats["nonzero_adv_prompts"] == 8
        assert stats["active_rollouts"] == 64
        assert stats["skipped_rollouts"] == 16
        assert stats["active_tokens"] == 64 * 4

    # Zero-advantage rollouts must not alter PG gradients.
    active_only_math_a = [it for it in math_a if abs(it["advantage"]) >= 1e-8]
    g_active_only, _ = accumulate_pg_group_gradients(
        model,
        active_only_math_a,
        groups,
        device=torch.device("cpu"),
        chunk_size=2,
        min_nonzero_adv_prompts=8,
    )
    for g in MODULE_GROUPS:
        assert torch.allclose(pg_grads[("math", "A")][g], g_active_only[g], atol=1e-6)

    # Fewer than 8 non-zero-advantage prompts must raise explicit ValueError.
    too_few = _make_pg_batch(301, "math", n_prompts=10, n_zero_var=4)  # only 6 nonzero prompts
    try:
        accumulate_pg_group_gradients(
            model,
            too_few,
            groups,
            device=torch.device("cpu"),
            chunk_size=2,
            min_nonzero_adv_prompts=8,
        )
    except ValueError as exc:
        assert "at least 8" in str(exc)
    else:
        raise AssertionError("Expected ValueError when non-zero-advantage prompts < 8")

    for n, p in model.named_parameters():
        assert torch.equal(before_weights[n], p.detach()), f"Weight mutated for {n} during PG!"

    # Raw untruncated token counts (math 6x comp) must drive token_share rather than truncated counts (1:1).
    raw_counts = {"math": 60000, "comp": 10000}
    trunc_counts = {"math": 512, "comp": 512}
    modules_nll = _build_modules_payload(pg_grads, group_param_counts, raw_counts, trunc_counts, grad_mode="nll")
    modules_pg = _build_modules_payload(pg_grads, group_param_counts, raw_counts, trunc_counts, grad_mode="pg")
    assert modules_pg["late_mlp"]["grad_mode"] == "pg"
    assert modules_pg["late_mlp"]["token_counts"] == raw_counts
    assert modules_pg["late_mlp"]["raw_untruncated_token_counts"] == raw_counts
    assert modules_pg["late_mlp"]["truncated_grad_token_counts"] == trunc_counts

    with tempfile.TemporaryDirectory() as tmpdir:
        in_p = Path(tmpdir) / "grad_stats_pg.json"
        out_p = Path(tmpdir) / "probe_d_pg.json"
        in_p.write_text(
            json.dumps({"checkpoint_id": "dummy_pg", "modules": modules_nll, "modules_pg": modules_pg}),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "probes/domain_geometry.py", "--input", str(in_p), "--out", str(out_p)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        rep = json.loads(out_p.read_text())
        assert set(rep["module_alignments"].keys()) == set(MODULE_GROUPS)
        assert set(rep["module_alignments_pg"].keys()) == set(MODULE_GROUPS)
        assert rep["module_alignments"]["late_mlp"]["grad_mode"] == "nll"
        assert rep["module_alignments_pg"]["late_mlp"]["grad_mode"] == "pg"
        math_share = rep["module_alignments_pg"]["late_mlp"]["token_share"]["math"]
        assert abs(math_share - (60000.0 / 70000.0)) < 1e-6


def test_disjoint_domain_batches() -> None:
    prompts = []
    rollouts = {}
    for dom in ("math", "comp"):
        for i in range(10):
            sid = compute_sample_id(f"t4_{dom}", f"id_{i}")
            prompts.append({"sample_id": sid, "domain": dom})
            rollouts[sid] = [{"sample_id": sid, "rollout_idx": 0}]
    batches = select_disjoint_domain_batches(prompts, rollouts, batch_size=4, seed=42)
    for dom in ("math", "comp"):
        a, b = batches[dom]
        ids_a = {r["sample_id"] for r in a}
        ids_b = {r["sample_id"] for r in b}
        assert len(ids_a) == 4 and len(ids_b) == 4
        assert ids_a.isdisjoint(ids_b)


def test_iso_entropy_binary_search_and_scaled_entropy() -> None:
    torch.manual_seed(9)
    hidden = torch.randn(10, 8)
    head = torch.nn.Linear(8, 32, bias=False)
    e05, _ = compute_exact_scaled_entropy_from_hidden(hidden, head, temperature=0.5, chunk_size=4)
    e1, cnt1 = compute_exact_scaled_entropy_from_hidden(hidden, head, temperature=1.0, chunk_size=4)
    e2, cnt2 = compute_exact_scaled_entropy_from_hidden(hidden, head, temperature=2.0, chunk_size=4)
    assert cnt1 == 10 and cnt2 == 10
    assert (e05 / 10.0) < (e1 / cnt1) < (e2 / cnt2)

    eval_fn = lambda t: compute_exact_scaled_entropy_from_hidden(hidden, head, temperature=t, chunk_size=4)[0] / 10.0

    # Upward search (T > 1.0)
    target_hi = 0.5 * (e1 / cnt1 + e2 / cnt2)
    res_up = binary_search_temperature(
        eval_fn,
        target_entropy=target_hi,
        tol=0.005,
        t_low=0.5,
        t_init=1.0,
        t_high=2.0,
        max_iters=12,
    )
    assert res_up["converged"] is True
    assert res_up["search_direction"] == "upward"
    assert 1.0 < res_up["best_temperature"] < 2.0
    assert abs(res_up["best_entropy"] - target_hi) <= 0.005

    # Downward search (T < 1.0 when ent(1.0) > target_entropy)
    target_lo = 0.5 * (e05 / 10.0 + e1 / cnt1)
    res_down = binary_search_temperature(
        eval_fn,
        target_entropy=target_lo,
        tol=0.005,
        t_low=0.5,
        t_init=1.0,
        t_high=2.0,
        max_iters=12,
    )
    assert res_down["converged"] is True
    assert res_down["search_direction"] == "downward"
    assert 0.5 < res_down["best_temperature"] < 1.0
    assert abs(res_down["best_entropy"] - target_lo) <= 0.005

    # Unreachable target must return converged=False
    res_fail = binary_search_temperature(
        lambda t: 1.5,
        target_entropy=0.3,
        tol=0.01,
        t_low=0.5,
        t_init=1.0,
        t_high=2.0,
        max_expand=2,
        max_iters=4,
    )
    assert res_fail["converged"] is False
    assert res_fail["search_direction"] == "downward"


def test_iso_entropy_rollout_non_converged_gate_fails_fast() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "iso_fail_gate"
        out_dir.mkdir(parents=True, exist_ok=True)
        calib_json = out_dir / "iso_entropy_calibration.json"
        calib_json.write_text(
            json.dumps(
                {
                    "converged": False,
                    "best_temperature": 1.0,
                    "best_entropy": 1.002,
                    "target_entropy": 0.359,
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                "bash",
                "mcp_jobs/run_m1_probe_worker.sh",
                "--mode",
                "iso_entropy_rollout",
                "--checkpoint-id",
                "t4_mopd_step351",
                "--out-dir",
                str(out_dir),
                "--num-gpus",
                "1",
                "--python",
                sys.executable,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0, "Non-converged iso-entropy calibration must fail fast!"
        combined = proc.stdout + "\n" + proc.stderr
        assert "Iso-entropy calibration did not converge" in combined
        assert not list((out_dir / "shards").glob("*.parquet"))


def test_parse_val_jsonl_curve() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        val_dir = tmp / "validation"
        val_dir.mkdir()

        step_specs = {
            0: [
                {"output": "a" * 800 + "</think><answer>1</answer>", "acc": 1.0, "format_ok": 1.0},
                {"output": "b" * 10000 + "</think><answer>2</answer>", "acc": 1.0, "format_ok": 1.0},
            ],
            100: [
                {"output": "a" * 800 + "</think><answer>1</answer>", "acc": 1.0, "format_ok": 1.0},
                {"output": "b" * 10000 + "</think><answer>2</answer>", "acc": 1.0, "format_ok": 1.0},
            ],
            200: [
                {"output": "a" * 800 + "</think><answer>1</answer>", "acc": 1.0, "format_ok": 1.0},
                {"output": "c" * 33000, "acc": 0.0, "format_ok": 0.0},
            ],
            250: [
                {"output": "c" * 20000, "acc": 0.0, "format_ok": 0.0},
                {"output": "c" * 34000, "acc": 0.0, "format_ok": 0.0},
            ],
            300: [
                {"output": "c" * 22000, "acc": 0.0, "format_ok": 0.0},
                {"output": "c" * 34000, "acc": 0.0, "format_ok": 0.0},
            ],
        }
        for step, rows in step_specs.items():
            (val_dir / f"{step}.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n",
                encoding="utf-8",
            )

        report = build_val_jsonl_curve(val_dir, steps=[0, 100, 200, 250, 300], tokenizer_path=None, max_new_tokens=8192)
        assert report["steps_order"] == [0, 100, 200, 250, 300]
        assert report["eval_mode"] == "greedy_val_jsonl"
        assert abs(report["steps"]["0"]["format_survival"] - 1.0) < 1e-6
        assert abs(report["steps"]["200"]["truncation_rate"] - 0.5) < 1e-6
        assert "0_2k" in report["steps"]["200"]["by_length_bucket"]
        assert "4k_8k+" in report["steps"]["200"]["by_length_bucket"]
        assert report["steps"]["200"]["by_length_bucket"]["4k_8k+"]["format_survival"] == 0.0
        assert report["steps"]["250"]["eos_format_survival"] == 0.0

        out_json = tmp / "val_curve.json"
        proc = subprocess.run(
            [
                sys.executable,
                "probes/parse_val_jsonl_curve.py",
                "--val-dir",
                str(val_dir),
                "--steps",
                "0,100,200,250,300",
                "--approx-tokens",
                "--out",
                str(out_json),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        cli_rep = json.loads(out_json.read_text(encoding="utf-8"))
        assert len(cli_rep["trajectory"]) == 5


def test_shutdown_vllm_and_exit_bounded() -> None:
    import threading

    class _FastCore:
        def __init__(self) -> None:
            self.called = False

        def shutdown(self) -> None:
            self.called = True

    class _FastLLM:
        def __init__(self) -> None:
            self.llm_engine = type("Eng", (), {"engine_core": _FastCore()})()

    fast_llm = _FastLLM()
    res_fast = shutdown_vllm_and_exit(fast_llm, grace_seconds=2.0, exit_process=False)
    assert res_fast["completed_gracefully"] is True
    assert fast_llm.llm_engine.engine_core.called is True

    release_evt = threading.Event()

    class _HungCore:
        def shutdown(self) -> None:
            release_evt.wait(timeout=5.0)

    class _HungLLM:
        def __init__(self) -> None:
            self.llm_engine = type("Eng", (), {"engine_core": _HungCore()})()

    try:
        res_hung = shutdown_vllm_and_exit(_HungLLM(), grace_seconds=0.2, exit_process=False)
        assert res_hung["completed_gracefully"] is False
    finally:
        release_evt.set()


def test_merge_shards_parquet_fast() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        s0, s1 = [], []
        ts0, ts1 = [], []
        for idx in range(4):
            sid = f"sample_{idx:02d}"
            target_r = s0 if idx % 2 == 0 else s1
            target_ts = ts0 if idx % 2 == 0 else ts1
            for r_idx in range(4):
                target_r.append(
                    {
                        "sample_id": sid,
                        "domain": "math" if idx < 2 else "comp",
                        "checkpoint_id": "t4_mopd_step351",
                        "rollout_idx": r_idx,
                        "response_text": "<answer>42</answer>",
                        "response_tokens": 5,
                        "truncated": False,
                        "format_valid": True,
                        "correct": r_idx < 2,
                        "response_token_ids": [1, 2, 3, 4, 5],
                        "finish_reason": "stop",
                        "temperature": 1.0,
                        "top_p": 0.95,
                    }
                )
                for pos in range(5):
                    target_ts.append(
                        {
                            "sample_id": sid,
                            "checkpoint_id": "t4_mopd_step351",
                            "rollout_idx": r_idx,
                            "token_pos": pos,
                            "token_text": f"t{pos}",
                            "logprob": -0.1 * (pos + 1),
                            "entropy": 0.05 * (pos + 1) + 0.01 * idx,
                            "advantage": 1.0 if r_idx < 2 else -1.0,
                        }
                    )

        p_r0, p_r1 = tmp / "r0.parquet", tmp / "r1.parquet"
        write_rollouts(p_r0, s0)
        write_rollouts(p_r1, s1)
        out_r = tmp / "merged_r.parquet"
        res_r = merge_shard_files([p_r0, p_r1], out_r, kind="rollouts", expected_n=4)
        assert res_r["num_rows"] == 16 and res_r["num_samples"] == 4

        p_t0, p_t1 = tmp / "t0.parquet", tmp / "t1.parquet"
        write_token_stats(p_t0, ts0)
        write_token_stats(p_t1, ts1)
        out_t = tmp / "merged_t.parquet"
        res_t = merge_shard_files([p_t0, p_t1], out_t, kind="token_stats")
        assert res_t["num_rows"] == 80 and res_t["num_samples"] == 4

        # Vectorized Probe B & Probe C parquet paths must match reference record-list analyzers.
        b_ref = analyze_token_stats(ts0 + ts1)
        b_fast = analyze_token_stats_parquet(out_t)
        for k in (
            "global_mean_entropy",
            "local_q80_entropy",
            "fork_token_fraction",
            "fork_mean_entropy",
            "non_fork_mean_entropy",
            "mean_logprob",
        ):
            assert abs(b_ref[k] - b_fast[k]) < 1e-6, f"Probe B mismatch on {k}: {b_ref[k]} vs {b_fast[k]}"
        assert abs(b_ref["tail_covariance"]["kappa_0.01"] - b_fast["tail_covariance"]["kappa_0.01"]) < 1e-5

        c_ref = analyze_step(s0 + s1, ts0 + ts1)
        c_fast = analyze_step_parquet(out_r, out_t, batch_size=17)
        assert c_ref["num_rollouts"] == c_fast["num_rollouts"]
        assert abs(c_ref["eos_format_survival"] - c_fast["eos_format_survival"]) < 1e-6
        for grp, bins in c_ref["pos10_entropy"].items():
            for bk, val in bins.items():
                assert abs(val - c_fast["pos10_entropy"][grp][bk]) < 1e-6

        try:
            merge_shard_files([p_t0, p_t0], tmp / "bad.parquet", kind="token_stats")
        except ValueError:
            pass
        else:
            raise AssertionError("Overlapping token_stats shards should raise ValueError")


def test_m1_manifest_builder_and_m0_gate() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        try:
            check_m0_gate(tmp / "missing.json")
        except RuntimeError:
            pass
        else:
            raise AssertionError("Missing M0 receipt must block gate")

        rec = tmp / "m0_completed.json"
        rec.write_text(
            json.dumps(
                {
                    "status": "passed",
                    "gates": {
                        "smoke_test": "pass",
                        "verify_rollouts": "pass",
                        "verify_token_stats": "pass",
                    },
                }
            ),
            encoding="utf-8",
        )
        assert check_m0_gate(rec)["status"] == "passed"

        plan = build_m1_plan(output_root=tmp / "m1", seed=42)
        assert len(plan["jobs"]) == 10
        assert "t4_mopd_step351_rollout_entropy" in plan["jobs"]
        assert "t4_mopd_step351_iso_calibrate" in plan["jobs"]
        assert "qwen3_vl_8b_base_grad_geometry" in plan["jobs"]


class TestM1Pipeline(unittest.TestCase):
    def test_param_group_classification(self) -> None:
        test_param_group_classification()

    def test_grad_geometry_zero_mutation_and_probe_d(self) -> None:
        test_grad_geometry_zero_mutation_and_probe_d()

    def test_grad_geometry_modules_pg_and_untruncated_token_share(self) -> None:
        test_grad_geometry_modules_pg_and_untruncated_token_share()

    def test_disjoint_domain_batches(self) -> None:
        test_disjoint_domain_batches()

    def test_iso_entropy_binary_search_and_scaled_entropy(self) -> None:
        test_iso_entropy_binary_search_and_scaled_entropy()

    def test_iso_entropy_rollout_non_converged_gate_fails_fast(self) -> None:
        test_iso_entropy_rollout_non_converged_gate_fails_fast()

    def test_parse_val_jsonl_curve(self) -> None:
        test_parse_val_jsonl_curve()

    def test_shutdown_vllm_and_exit_bounded(self) -> None:
        test_shutdown_vllm_and_exit_bounded()

    def test_merge_shards_parquet_fast(self) -> None:
        test_merge_shards_parquet_fast()

    def test_m1_manifest_builder_and_m0_gate(self) -> None:
        test_m1_manifest_builder_and_m0_gate()


def main() -> int:
    test_param_group_classification()
    test_grad_geometry_zero_mutation_and_probe_d()
    test_grad_geometry_modules_pg_and_untruncated_token_share()
    test_disjoint_domain_batches()
    test_iso_entropy_binary_search_and_scaled_entropy()
    test_iso_entropy_rollout_non_converged_gate_fails_fast()
    test_parse_val_jsonl_curve()
    test_shutdown_vllm_and_exit_bounded()
    test_merge_shards_parquet_fast()
    test_m1_manifest_builder_and_m0_gate()
    print("[PASS] All M1 Phase-1 probe CPU unit & integration tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
