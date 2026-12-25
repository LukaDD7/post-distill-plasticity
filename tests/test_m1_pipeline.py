#!/usr/bin/env python3
"""CPU unit and integration tests for M1 Phase-1 probe jobs (no GPU required)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcp_jobs.build_m1_manifests import build_m1_plan, check_m0_gate
from mcp_jobs.common import compute_sample_id
from mcp_jobs.job1_rollout_passk import write_rollouts
from mcp_jobs.job1b_iso_entropy_calibrate import (
    binary_search_temperature,
    compute_exact_scaled_entropy_from_hidden,
)
from mcp_jobs.job2_logprob_entropy import write_token_stats
from mcp_jobs.job4_grad_geometry import (
    MODULE_GROUPS,
    accumulate_group_gradients,
    build_module_param_groups,
    classify_param_group,
    compute_filter_wise_sharpness,
    cosine_similarity_cpu,
    select_disjoint_domain_batches,
)
from mcp_jobs.merge_shards import merge_shard_files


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
        assert len(rep["basin_sharpness"]["by_rho"]) == 3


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
    e1, cnt1 = compute_exact_scaled_entropy_from_hidden(hidden, head, temperature=1.0, chunk_size=4)
    e2, cnt2 = compute_exact_scaled_entropy_from_hidden(hidden, head, temperature=2.0, chunk_size=4)
    assert cnt1 == 10 and cnt2 == 10
    assert (e2 / cnt2) > (e1 / cnt1)

    target = 0.5 * (e1 / cnt1 + e2 / cnt2)
    res = binary_search_temperature(
        lambda t: compute_exact_scaled_entropy_from_hidden(hidden, head, temperature=t, chunk_size=4)[0] / 10.0,
        target_entropy=target,
        tol=0.005,
        t_low=1.0,
        t_high=2.0,
        max_iters=12,
    )
    assert res["converged"] is True
    assert abs(res["best_entropy"] - target) <= 0.005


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


def main() -> int:
    test_param_group_classification()
    test_grad_geometry_zero_mutation_and_probe_d()
    test_disjoint_domain_batches()
    test_iso_entropy_binary_search_and_scaled_entropy()
    test_merge_shards_parquet_fast()
    test_m1_manifest_builder_and_m0_gate()
    print("[PASS] All M1 Phase-1 probe CPU unit & integration tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
