#!/usr/bin/env python3
"""CPU unit and integration tests for M0 dry-run pipeline (no GPU required)."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcp_jobs.build_m0_manifest import build_m0_manifests
from mcp_jobs.common import (
    DEFAULT_CHECKPOINTS_YAML,
    build_qwen_vl_messages,
    compute_group_advantages,
    compute_sample_id,
    load_prompt_dataset,
    load_t4_compute_score,
    load_yaml,
    normalize_domain,
    validate_submit_manifest,
)
from mcp_jobs.job1_rollout_passk import build_rollout_record, write_rollouts
from mcp_jobs.job2_logprob_entropy import (
    compute_exact_token_metrics_from_hidden,
    teacher_force_rollout,
    write_token_stats,
)
from mcp_jobs.prepare_m0_subset import build_m0_subset, select_stratified_subset


class DummyTokenizer:
    def __init__(self) -> None:
        self.vocab = {0: "Wait", 1: "check", 2: "42", 3: "however", 4: "<answer>", 5: "</answer>", 6: "<|im_end|>"}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(self.vocab.get(i, f"tok{i}") for i in ids)


class DummyBackbone(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab_size, hidden_size)
        self.proj = torch.nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, **kwargs) -> tuple[torch.Tensor]:
        # Simple deterministic sequence transform incorporating position
        h = self.emb(input_ids)
        pos = torch.arange(input_ids.shape[1], device=input_ids.device, dtype=h.dtype).view(1, -1, 1)
        return (torch.tanh(self.proj(h) + 0.05 * pos),)


class DummyVLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16) -> None:
        super().__init__()
        self.model = DummyBackbone(vocab_size, hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)


def run_py(args: list[str]) -> None:
    proc = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"Command failed ({args}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def test_sample_id_and_domain() -> None:
    expected = hashlib.sha256(b"t4_math::virl:Processed:123").hexdigest()[:16]
    assert compute_sample_id("t4_math", "virl:Processed:123") == expected
    assert normalize_domain("math") == "math"
    assert normalize_domain("comprehensive") == "comp"
    assert normalize_domain("t4_comprehensive") == "comp"
    try:
        normalize_domain("unknown_domain")
    except ValueError:
        pass
    else:
        raise AssertionError("normalize_domain should reject invalid domain")


def test_qwen_vl_message_conversion() -> None:
    prompt = [
        {"role": "system", "content": "Solve it."},
        {"role": "user", "content": "<image>\nCompare with <image> and answer."},
    ]
    msgs = build_qwen_vl_messages(prompt, num_images=2)
    assert msgs[0] == {"role": "system", "content": "Solve it."}
    assert msgs[1]["content"] == [
        {"type": "image"},
        {"type": "text", "text": "\nCompare with "},
        {"type": "image"},
        {"type": "text", "text": " and answer."},
    ]
    try:
        build_qwen_vl_messages(prompt, num_images=1)
    except ValueError:
        pass
    else:
        raise AssertionError("build_qwen_vl_messages should fail on image count mismatch")


def test_real_t4_verifier() -> None:
    compute_score = load_t4_compute_score()
    ok = compute_score("t4_math", "<think>2+2=4</think><answer>4</answer>", "4", extra_info={"reward_type": "math"})
    assert ok["format_ok"] == 1.0 and ok["acc"] == 1.0
    bad_fmt = compute_score("t4_math", "<think>2+2=4", "4", extra_info={"reward_type": "math"})
    assert bad_fmt["format_ok"] == 0.0 and bad_fmt["acc"] == 0.0
    choice_ok = compute_score("t4_comprehensive", "<think>pick A</think><answer>A</answer>", "A", extra_info={"reward_type": "choice"})
    assert choice_ok["format_ok"] == 1.0 and choice_ok["acc"] == 1.0


def test_group_advantages() -> None:
    rollouts = [
        {"sample_id": "s1", "rollout_idx": i, "correct": i < 2}
        for i in range(8)
    ] + [
        {"sample_id": "s2", "rollout_idx": i, "correct": False}
        for i in range(8)
    ]
    advs = compute_group_advantages(rollouts)
    # s1: mean=0.25, std=sqrt(0.1875)
    std_s1 = math.sqrt(0.25 * 0.75)
    assert abs(advs[("s1", 0)] - (1.0 - 0.25) / (std_s1 + 1e-8)) < 1e-9
    assert abs(advs[("s1", 7)] - (0.0 - 0.25) / (std_s1 + 1e-8)) < 1e-9
    # s2: all zero -> advantage is 0.0 (no NaN)
    assert all(advs[("s2", i)] == 0.0 for i in range(8))


def test_exact_float32_entropy_and_invariants() -> None:
    torch.manual_seed(7)
    model = DummyVLM(vocab_size=32, hidden_size=16).eval()
    prompt_inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long),
        "mm_token_type_ids": torch.tensor([[0, 1, 1, 0, 0]], dtype=torch.long),
    }
    resp_ids = [0, 1, 2, 3, 4, 2, 5, 6]

    # Compare teacher_force_rollout (chunked) against direct float32 reference
    lps_c2, ents_c2 = teacher_force_rollout(model, prompt_inputs, resp_ids, device=torch.device("cpu"), chunk_size=3)
    lps_c99, ents_c99 = teacher_force_rollout(model, prompt_inputs, resp_ids, device=torch.device("cpu"), chunk_size=99)
    for a, b in zip(lps_c2, lps_c99):
        assert abs(a - b) < 1e-6
    for a, b in zip(ents_c2, ents_c99):
        assert abs(a - b) < 1e-6

    # Manual reference calculation
    full_ids = torch.cat([prompt_inputs["input_ids"], torch.tensor([resp_ids])], dim=1)
    with torch.inference_mode():
        h = model.model(full_ids)[0]
        logits = model.lm_head(h[0, 4 : 4 + len(resp_ids), :]).to(torch.float32)
        log_p = torch.log_softmax(logits, dim=-1)
        p = log_p.exp()
        ref_ent = (-(p * log_p).sum(dim=-1)).tolist()
        ref_lp = [log_p[i, tid].item() for i, tid in enumerate(resp_ids)]
    for i in range(len(resp_ids)):
        assert abs(ents_c2[i] - ref_ent[i]) < 1e-5, f"entropy mismatch at {i}: {ents_c2[i]} vs {ref_ent[i]}"
        assert abs(lps_c2[i] - ref_lp[i]) < 1e-5, f"logprob mismatch at {i}: {lps_c2[i]} vs {ref_lp[i]}"

    # Verify full parquet round-trip through verify_invariants.py and Probes A/B/C
    compute_score = load_t4_compute_score()
    tok = DummyTokenizer()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        rollout_rows = []
        for s_idx in range(4):
            dom = "math" if s_idx < 2 else "comp"
            row = {
                "sample_id": compute_sample_id(f"t4_{dom}", f"p{s_idx}"),
                "domain": dom,
                "data_source": f"t4_{dom}",
                "reward_model": {"ground_truth": "42"},
                "extra_info": {"reward_type": "math"},
            }
            for r_idx in range(8):
                raw_text = "<think>Wait check</think><answer>42</answer>" if r_idx < 4 else "<think>Wait</think><answer>0</answer>"
                rollout_rows.append(
                    build_rollout_record(
                        row=row,
                        checkpoint_id="t4_mopd_step351",
                        rollout_idx=r_idx,
                        raw_text=raw_text,
                        token_ids=resp_ids,
                        finish_reason="stop",
                        max_new_tokens=8192,
                        temperature=1.0,
                        top_p=0.95,
                        tokenizer=tok,
                        compute_score=compute_score,
                    )
                )
        r_path = tmp / "rollouts.parquet"
        write_rollouts(r_path, rollout_rows)
        run_py(["mcp_jobs/verify_invariants.py", "--artifact", str(r_path), "--kind", "rollouts", "--expected-n", "8"])

        advs = compute_group_advantages(rollout_rows)
        ts_rows = []
        for r in rollout_rows:
            sid = r["sample_id"]
            ridx = r["rollout_idx"]
            for pos, (tid, lp, ent) in enumerate(zip(resp_ids, lps_c2, ents_c2)):
                ts_rows.append(
                    {
                        "sample_id": sid,
                        "checkpoint_id": "t4_mopd_step351",
                        "rollout_idx": ridx,
                        "token_pos": pos,
                        "token_text": tok.decode([tid]),
                        "logprob": float(lp),
                        "entropy": float(ent),
                        "advantage": float(advs[(sid, ridx)]),
                    }
                )
        ts_path = tmp / "token_stats.parquet"
        write_token_stats(ts_path, ts_rows)
        run_py(["mcp_jobs/verify_invariants.py", "--artifact", str(ts_path), "--kind", "token_stats"])

        run_py(["probes/support_matrix.py", "--src", str(r_path), "--dst", str(r_path), "--ks", "1,4,8", "--bootstrap", "50", "--out", str(tmp / "a.json")])
        run_py(["probes/forking_covariance.py", "--baseline", str(ts_path), "--out", str(tmp / "b.json")])
        run_py(["probes/suffix_drift.py", "--steps", f"0:{r_path}:{ts_path}", "--out", str(tmp / "c.json")])


def test_real_t4_subset_and_manifest() -> None:
    t4_data = Path(load_yaml(DEFAULT_CHECKPOINTS_YAML)["assets"]["t4_data_dir"])
    if not t4_data.is_dir():
        print("[SKIP] T4 data dir not present on this host; skipping real subset test.")
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        out_pq = tmp / "t4_val_m0_16.parquet"
        mf = build_m0_subset(t4_data, out_pq, n_math=8, n_comp=8, seed=42)
        assert mf["num_prompts"] == 16
        assert mf["domains"] == {"math": 8, "comp": 8}
        loaded = load_prompt_dataset(out_pq)
        assert len(loaded) == 16
        # Determinism check
        out_pq2 = tmp / "t4_val_m0_16_b.parquet"
        mf2 = build_m0_subset(t4_data, out_pq2, n_math=8, n_comp=8, seed=42)
        assert [s["sample_id"] for s in mf["samples"]] == [s["sample_id"] for s in mf2["samples"]]

        bundle = build_m0_manifests(
            checkpoint_id="t4_mopd_step351",
            input_dataset=out_pq,
            output_dir=tmp / "run_m0",
            seed=42,
            n_rollouts=8,
        )
        assert validate_submit_manifest(bundle["job1_manifest"]) == []
        assert validate_submit_manifest(bundle["job2_manifest"]) == []
        assert bundle["qz_submit_args"]["gpu_count"] == 1


class TestM0Pipeline(unittest.TestCase):
    def test_sample_id_and_domain(self) -> None:
        test_sample_id_and_domain()

    def test_qwen_vl_message_conversion(self) -> None:
        test_qwen_vl_message_conversion()

    def test_real_t4_verifier(self) -> None:
        test_real_t4_verifier()

    def test_group_advantages(self) -> None:
        test_group_advantages()

    def test_exact_float32_entropy_and_invariants(self) -> None:
        test_exact_float32_entropy_and_invariants()

    def test_real_t4_subset_and_manifest(self) -> None:
        test_real_t4_subset_and_manifest()


def main() -> int:
    test_sample_id_and_domain()
    test_qwen_vl_message_conversion()
    test_real_t4_verifier()
    test_group_advantages()
    test_exact_float32_entropy_and_invariants()
    test_real_t4_subset_and_manifest()
    print("[PASS] All M0 dry-run pipeline CPU unit & integration tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
