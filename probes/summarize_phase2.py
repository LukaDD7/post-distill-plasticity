#!/usr/bin/env python3
"""Aggregate Phase-2 Track 3 validation curves and Probe B/C/D results into phase2_summary.{json,md}."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from interventions.phase2_launch import DEFAULT_PHASE2_YAML, load_phase2_config  # noqa: E402
from mcp_jobs.common import atomic_write_json  # noqa: E402


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{100.0 * float(val):.2f}%"


def _fmt_num(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "-"
    return f"{float(val):.{digits}f}"


def _extract_val_summary(val_curve: dict[str, Any] | None) -> dict[str, Any] | None:
    if not val_curve:
        return None
    traj = val_curve.get("trajectory") or []
    if not traj:
        return None
    best = max(traj, key=lambda r: float(r.get("accuracy") or -1.0))
    last = traj[-1]
    by_step = {str(int(r["step"])): r for r in traj}
    return {
        "steps": [int(r["step"]) for r in traj],
        "peak_step": int(best["step"]),
        "peak_accuracy": float(best["accuracy"]),
        "final_step": int(last["step"]),
        "final_accuracy": float(last["accuracy"]),
        "final_format_survival": float(last["format_survival"]),
        "final_eos_format_survival": last.get("eos_format_survival"),
        "final_truncation_rate": float(last["truncation_rate"]),
        "final_share_4k_8k+": float(last.get("share_4k_8k+", 0.0)),
        "final_format_4k_8k+": last.get("format_survival_4k_8k+"),
        "by_step": by_step,
    }


def _extract_probe_d_summary(probe_d: dict[str, Any] | None) -> dict[str, Any] | None:
    if not probe_d:
        return None
    sharp = probe_d.get("basin_sharpness") or {}
    by_rho = {float(r["rho"]): r for r in sharp.get("by_rho") or []}
    rho_002 = by_rho.get(0.02)
    nll_mods = probe_d.get("module_alignments") or {}
    pg_mods = probe_d.get("module_alignments_pg") or {}
    return {
        "base_loss": sharp.get("base_loss"),
        "sharpness_slope_002": rho_002.get("sharpness_slope") if rho_002 else None,
        "nll_late_mlp_cos": ((nll_mods.get("late_mlp") or {}).get("alignments") or {}).get("math__comp", {}).get("raw_cosine"),
        "nll_lm_head_cos": ((nll_mods.get("lm_head") or {}).get("alignments") or {}).get("math__comp", {}).get("raw_cosine"),
        "pg_late_mlp_cos": ((pg_mods.get("late_mlp") or {}).get("alignments") or {}).get("math__comp", {}).get("raw_cosine"),
        "pg_lm_head_cos": ((pg_mods.get("lm_head") or {}).get("alignments") or {}).get("math__comp", {}).get("raw_cosine"),
        "pg_skipped_reason": probe_d.get("pg_skipped_reason"),
    }


def _extract_baseline_m1(m1_results_dir: Path) -> dict[str, Any]:
    val_curve = _load_json_if_exists(m1_results_dir / "probe_c_val_jsonl_curve.json")
    probe_b = _load_json_if_exists(m1_results_dir / "probe_b_t4.json")
    probe_c = _load_json_if_exists(m1_results_dir / "probe_c_t4.json")
    d100 = _load_json_if_exists(m1_results_dir / "t4_dapo_step100" / "probe_d_t4_dapo_step100.json")
    d300 = _load_json_if_exists(m1_results_dir / "t4_dapo_step300" / "probe_d_t4_dapo_step300.json")

    b_targets = (probe_b or {}).get("targets") or {}
    c_steps = (probe_c or {}).get("steps") or {}
    probe_b_steps: dict[str, Any] = {}
    for step, key in (("100", "t4_dapo_step100"), ("300", "t4_dapo_step300")):
        if key in b_targets:
            t = b_targets[key]
            tc = t.get("tail_covariance") or {}
            probe_b_steps[step] = {
                "global_mean_entropy": t.get("global_mean_entropy"),
                "fork_token_fraction": t.get("fork_token_fraction"),
                "R_fork_vs_baseline": t.get("R_fork_vs_baseline"),
                "kappa_0.001": tc.get("kappa_0.001"),
                "kappa_0.0005": tc.get("kappa_0.0005"),
            }
    probe_c_steps: dict[str, Any] = {}
    for step in ("100", "300"):
        if step in c_steps:
            s = c_steps[step]
            probe_c_steps[step] = {
                "eos_format_survival": s.get("eos_format_survival"),
                "truncation_rate": s.get("truncation_rate"),
                "stratum_4k_8k_eos": (s.get("format_by_stratum") or {}).get("4k_8k+_eos"),
            }

    return {
        "arm_id": "baseline_t4_dapo",
        "priority": "Ref",
        "status": "completed",
        "init_checkpoint_id": "t4_mopd_step351",
        "description": "M1 collapsed baseline T4 DAPO (run-public-20261220-rolling/dapo/full).",
        "val_summary": _extract_val_summary(val_curve),
        "probe_b": probe_b_steps,
        "probe_c": probe_c_steps,
        "probe_d": {
            "100": _extract_probe_d_summary(d100),
            "300": _extract_probe_d_summary(d300),
        },
    }


def _extract_phase2_arm(
    arm_id: str,
    arm_spec: dict[str, Any],
    *,
    results_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    arm_res_dir = results_root / arm_id
    arm_out_dir = output_root / arm_id
    completed = _load_json_if_exists(arm_out_dir / "completed.json")
    val_curve = _load_json_if_exists(arm_res_dir / "val_jsonl_curve.json")
    probe_b = _load_json_if_exists(arm_res_dir / f"probe_b_{arm_id}.json")
    probe_c = _load_json_if_exists(arm_res_dir / f"probe_c_{arm_id}.json")

    probe_b_steps: dict[str, Any] = {}
    for tgt_key, tgt in ((probe_b or {}).get("targets") or {}).items():
        step_label = tgt_key.replace("step_", "") if tgt_key.startswith("step_") else tgt_key
        tc = tgt.get("tail_covariance") or {}
        probe_b_steps[step_label] = {
            "global_mean_entropy": tgt.get("global_mean_entropy"),
            "fork_token_fraction": tgt.get("fork_token_fraction"),
            "R_fork_vs_baseline": tgt.get("R_fork_vs_baseline"),
            "kappa_0.001": tc.get("kappa_0.001"),
            "kappa_0.0005": tc.get("kappa_0.0005"),
        }

    probe_c_steps: dict[str, Any] = {}
    for step_key, s in ((probe_c or {}).get("steps") or {}).items():
        if str(step_key) == "0":
            continue
        probe_c_steps[str(step_key)] = {
            "eos_format_survival": s.get("eos_format_survival"),
            "truncation_rate": s.get("truncation_rate"),
            "stratum_4k_8k_eos": (s.get("format_by_stratum") or {}).get("4k_8k+_eos"),
        }

    probe_d_steps: dict[str, Any] = {}
    for step in (100, 150, 200, 250, 300):
        cand = arm_res_dir / f"probe_d_{arm_id}_step{step}.json"
        if not cand.is_file():
            cand = arm_res_dir / f"step_{step}" / f"probe_d_{arm_id}_step{step}.json"
        d_obj = _load_json_if_exists(cand)
        if d_obj is not None:
            probe_d_steps[str(step)] = _extract_probe_d_summary(d_obj)

    if completed:
        status = "early_stopped" if completed.get("early_stopped") else "completed"
    elif val_curve:
        status = "probed_partial"
    elif arm_out_dir.is_dir():
        status = "running_or_queued"
    else:
        status = "pending"

    return {
        "arm_id": arm_id,
        "priority": arm_spec["priority"],
        "status": status,
        "init_checkpoint_id": arm_spec["init_checkpoint_id"],
        "description": arm_spec["description"],
        "causal_question": arm_spec["causal_question"],
        "completed": completed,
        "val_summary": _extract_val_summary(val_curve),
        "probe_b": probe_b_steps,
        "probe_c": probe_c_steps,
        "probe_d": probe_d_steps,
    }


def render_phase2_summary_md(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Phase-2 Causal Interventions Summary (T4 DAPO)",
        "",
        f"- **Updated (UTC)**: `{summary['updated_at_utc']}`",
        f"- **Protocol**: `{summary['protocol_version']}` (`configs/phase2_t4_interventions.yaml`)",
        "",
        "## 1. Greedy Validation Trajectory (600-Prompt T4 Val, Steps 0 -> 300)",
        "",
        "| Priority | Arm ID | Init | Status | Peak Acc (Step) | Final Acc (Step) | Final Fmt | Final EOS Fmt | Final Trunc | 4k-8k+ Share | 4k-8k+ Fmt |",
        "| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in summary["arms"]:
        vs = row.get("val_summary")
        if vs:
            peak = f"{_fmt_pct(vs['peak_accuracy'])} (@{vs['peak_step']})"
            final = f"{_fmt_pct(vs['final_accuracy'])} (@{vs['final_step']})"
            f_fmt = _fmt_pct(vs["final_format_survival"])
            eos_fmt = _fmt_pct(vs.get("final_eos_format_survival"))
            trunc = _fmt_pct(vs["final_truncation_rate"])
            s4k = _fmt_pct(vs.get("final_share_4k_8k+"))
            f4k = _fmt_pct(vs.get("final_format_4k_8k+"))
        else:
            peak = final = f_fmt = eos_fmt = trunc = s4k = f4k = "-"
        lines.append(
            f"| {row['priority']} | `{row['arm_id']}` | `{row['init_checkpoint_id']}` | {row['status']} | "
            f"{peak} | {final} | {f_fmt} | {eos_fmt} | {trunc} | {s4k} | {f4k} |"
        )

    lines.extend(
        [
            "",
            "## 2. Track 3 Mechanism Probes (Probe B / C / D at Saved Checkpoints)",
            "",
            "| Arm ID | Step | Global H | Fork Frac | kappa_0.001 | kappa_0.0005 | Probe C EOS Fmt | Basin Base Loss | Sharpness Slope (rho=0.02) | NLL lm_head cos | PG lm_head cos |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in summary["arms"]:
        steps = sorted(
            set(row.get("probe_b", {}).keys())
            | set(row.get("probe_c", {}).keys())
            | set(row.get("probe_d", {}).keys()),
            key=lambda x: int(x) if x.isdigit() else 999999,
        )
        for st in steps:
            pb = row.get("probe_b", {}).get(st) or {}
            pc = row.get("probe_c", {}).get(st) or {}
            pd = row.get("probe_d", {}).get(st) or {}
            pg_val = _fmt_num(pd.get("pg_lm_head_cos")) if pd.get("pg_lm_head_cos") is not None else ("skipped" if pd.get("pg_skipped_reason") else "-")
            lines.append(
                f"| `{row['arm_id']}` | {st} | {_fmt_num(pb.get('global_mean_entropy'))} | "
                f"{_fmt_pct(pb.get('fork_token_fraction'))} | {_fmt_num(pb.get('kappa_0.001'), 2)} | "
                f"{_fmt_num(pb.get('kappa_0.0005'), 2)} | {_fmt_pct(pc.get('eos_format_survival'))} | "
                f"{_fmt_num(pd.get('base_loss'))} | {_fmt_num(pd.get('sharpness_slope_002'), 2)} | "
                f"{_fmt_num(pd.get('nll_lm_head_cos'))} | {pg_val} |"
            )
    lines.append("")
    return "\n".join(lines)


def build_phase2_summary(
    *,
    config_path: Path = DEFAULT_PHASE2_YAML,
    results_root: Path = REPO_ROOT / "results" / "phase2",
    m1_results_dir: Path = REPO_ROOT / "results" / "m1",
    output_root: Path | None = None,
) -> dict[str, Any]:
    cfg = load_phase2_config(config_path)
    out_root = (output_root or Path(cfg["metadata"]["phase2_output_root"])).resolve()
    arms_list: list[dict[str, Any]] = [_extract_baseline_m1(m1_results_dir)]
    for arm_id, arm_spec in cfg["arms"].items():
        arms_list.append(
            _extract_phase2_arm(
                arm_id,
                arm_spec,
                results_root=results_root,
                output_root=out_root,
            )
        )
    return {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": cfg["metadata"]["protocol_version"],
        "arms": arms_list,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_PHASE2_YAML)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results" / "phase2")
    parser.add_argument("--m1-results-dir", type=Path, default=REPO_ROOT / "results" / "m1")
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()

    summary = build_phase2_summary(
        config_path=args.config,
        results_root=args.results_root,
        m1_results_dir=args.m1_results_dir,
        output_root=args.output_root,
    )
    args.results_root.mkdir(parents=True, exist_ok=True)
    out_json = args.results_root / "phase2_summary.json"
    out_md = args.results_root / "phase2_summary.md"
    atomic_write_json(out_json, summary)
    out_md.write_text(render_phase2_summary_md(summary), encoding="utf-8")
    print(f"[OK] Phase-2 summary written to {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
