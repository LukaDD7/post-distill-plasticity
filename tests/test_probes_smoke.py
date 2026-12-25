#!/usr/bin/env python3
"""End-to-end smoke tests for verify_invariants.py and Probes A–D."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_cmd(args: list[str]) -> None:
    proc = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"Command failed ({args}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        src_rollouts = []
        dst_rollouts = []
        for s_idx in range(4):
            sid = f"s{s_idx:03d}"
            dom = "math" if s_idx < 2 else "comp"
            for r_idx in range(8):
                src_rollouts.append(
                    {
                        "sample_id": sid,
                        "domain": dom,
                        "checkpoint_id": "t4_mopd_step351",
                        "rollout_idx": r_idx,
                        "response_text": "Wait, let us check <answer>42</answer>",
                        "response_tokens": 1200 if s_idx < 2 else 600,
                        "truncated": False,
                        "format_valid": True,
                        "correct": r_idx < 4,
                    }
                )
                dst_rollouts.append(
                    {
                        "sample_id": sid,
                        "domain": dom,
                        "checkpoint_id": "t4_dapo_step200",
                        "rollout_idx": r_idx,
                        "response_text": "Long reasoning..." if s_idx == 0 else "Ok <answer>42</answer>",
                        "response_tokens": 8192 if s_idx == 0 else 1500,
                        "truncated": s_idx == 0,
                        "format_valid": s_idx != 0,
                        "correct": (s_idx != 0) and (r_idx < 2),
                    }
                )

        src_r_path = tmp / "src_rollouts.jsonl"
        dst_r_path = tmp / "dst_rollouts.jsonl"
        write_jsonl(src_r_path, src_rollouts)
        write_jsonl(dst_r_path, dst_rollouts)

        run_cmd(["mcp_jobs/verify_invariants.py", "--artifact", str(src_r_path), "--kind", "rollouts", "--expected-n", "8"])
        run_cmd(["mcp_jobs/verify_invariants.py", "--artifact", str(dst_r_path), "--kind", "rollouts", "--expected-n", "8"])

        probe_a_out = tmp / "probe_a.json"
        run_cmd(["probes/support_matrix.py", "--src", str(src_r_path), "--dst", str(dst_r_path), "--ks", "1,4,8", "--bootstrap", "100", "--out", str(probe_a_out)])
        a_res = json.loads(probe_a_out.read_text())
        assert a_res["transitions"]["num_common_samples"] == 4

        base_ts = []
        step200_ts = []
        toks = ["Wait", "let", "us", "compute", "42", "=", "42", "however", "check", "done"]
        for s_idx in range(4):
            sid = f"s{s_idx:03d}"
            for pos, tok in enumerate(toks):
                base_ts.append(
                    {
                        "sample_id": sid,
                        "checkpoint_id": "t4_mopd_step351",
                        "rollout_idx": 0,
                        "token_pos": pos * 100,
                        "token_text": tok,
                        "logprob": -0.2 - 0.05 * pos,
                        "entropy": 0.1 + 0.08 * pos,
                        "advantage": 0.5 if s_idx < 2 else -0.5,
                    }
                )
                step200_ts.append(
                    {
                        "sample_id": sid,
                        "checkpoint_id": "t4_dapo_step200",
                        "rollout_idx": 0,
                        "token_pos": pos * 100,
                        "token_text": tok,
                        "logprob": -0.3 - 0.15 * pos,
                        "entropy": 0.12 + 0.14 * pos,
                        "advantage": 1.2 if pos == 9 else -0.3,
                    }
                )

        base_ts_path = tmp / "base_ts.jsonl"
        step200_ts_path = tmp / "step200_ts.jsonl"
        write_jsonl(base_ts_path, base_ts)
        write_jsonl(step200_ts_path, step200_ts)

        run_cmd(["mcp_jobs/verify_invariants.py", "--artifact", str(base_ts_path), "--kind", "token_stats"])
        run_cmd(["mcp_jobs/verify_invariants.py", "--artifact", str(step200_ts_path), "--kind", "token_stats"])

        probe_b_out = tmp / "probe_b.json"
        run_cmd(["probes/forking_covariance.py", "--baseline", str(base_ts_path), "--targets", str(step200_ts_path), "--out", str(probe_b_out)])
        b_res = json.loads(probe_b_out.read_text())
        assert b_res["targets"]["step200_ts"]["tail_covariance"]["available"] is True

        probe_c_out = tmp / "probe_c.json"
        run_cmd([
            "probes/suffix_drift.py",
            "--steps",
            f"0:{src_r_path}:{base_ts_path}",
            f"200:{dst_r_path}:{step200_ts_path}",
            "--out",
            str(probe_c_out),
        ])
        c_res = json.loads(probe_c_out.read_text())
        assert "truncation_only_engineering_alarm" in c_res

        grad_in = tmp / "grad_stats.json"
        grad_in.write_text(
            json.dumps(
                {
                    "checkpoint_id": "t4_mopd_step351",
                    "modules": {
                        "late_mlp": {
                            "self_cosine": {"math": 0.25, "comp": 0.16},
                            "cross_cosine": {"math__comp": -0.05},
                            "token_counts": {"math": 50000, "comp": 10000},
                        }
                    },
                    "sharpness": {
                        "base_loss": 1.20,
                        "perturbations": [{"rho": 0.01, "losses": [1.30, 1.32]}],
                    },
                }
            ),
            encoding="utf-8",
        )
        probe_d_out = tmp / "probe_d.json"
        run_cmd(["probes/domain_geometry.py", "--input", str(grad_in), "--out", str(probe_d_out)])
        d_res = json.loads(probe_d_out.read_text())
        assert abs(d_res["module_alignments"]["late_mlp"]["alignments"]["math__comp"]["normalized_alignment"] - (-0.25)) < 1e-6

    print("[PASS] All invariant gates and Probes A–D passed end-to-end smoke tests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
