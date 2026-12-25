#!/usr/bin/env python3
"""Probe C: Suffix-to-Prefix Entropy Drift & Truncation Avalanche Analysis."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if path.suffix == ".parquet":
        import pandas as pd

        return pd.read_parquet(path).to_dict(orient="records")
    raise ValueError(f"Unsupported file format: {path.suffix}")


def length_bucket(n_tokens: int) -> str:
    if n_tokens < 2048:
        return "0_2k"
    if n_tokens < 4096:
        return "2k_4k"
    return "4k_8k+"


def abs_depth_bucket(pos: int) -> str:
    if pos < 1024:
        return "0_1k"
    if pos < 2048:
        return "1k_2k"
    if pos < 4096:
        return "2k_4k"
    return "4k_8k+"


def analyze_step(
    rollouts: list[dict[str, Any]],
    token_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    meta: dict[tuple[str, int], dict[str, Any]] = {}
    strat_rollouts: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in rollouts:
        key = (str(r["sample_id"]), int(r["rollout_idx"]))
        meta[key] = r
        b = length_bucket(int(r["response_tokens"]))
        t_flag = "trunc" if bool(r["truncated"]) else "eos"
        strat_rollouts[f"{b}_{t_flag}"].append(r)

    format_by_stratum = {}
    for stratum, rows in sorted(strat_rollouts.items()):
        format_by_stratum[stratum] = {
            "count": len(rows),
            "format_survival": sum(1 for x in rows if bool(x["format_valid"])) / len(rows),
            "accuracy": sum(1 for x in rows if bool(x["correct"])) / len(rows),
        }

    pos_bins: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    depth_bins: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for ts in token_stats:
        key = (str(ts["sample_id"]), int(ts["rollout_idx"]))
        if key not in meta:
            continue
        r = meta[key]
        resp_len = max(1, int(r["response_tokens"]))
        pos = int(ts["token_pos"])
        ent = float(ts["entropy"])
        b_idx = min(9, int(10 * pos / resp_len))
        t_flag = "trunc" if bool(r["truncated"]) else "eos"
        stratum = f"{length_bucket(resp_len)}_{t_flag}"

        pos_bins["all"][b_idx].append(ent)
        pos_bins[t_flag][b_idx].append(ent)
        pos_bins[stratum][b_idx].append(ent)
        depth_bins[t_flag][abs_depth_bucket(pos)].append(ent)

    def _mean_bins(d: dict[int, list[float]]) -> dict[str, float]:
        return {str(k): (sum(v) / len(v)) for k, v in sorted(d.items()) if v}

    def _mean_depth(d: dict[str, list[float]]) -> dict[str, float]:
        return {k: (sum(v) / len(v)) for k, v in sorted(d.items()) if v}

    eos_rows = [r for r in rollouts if not bool(r["truncated"])]
    trunc_rows = [r for r in rollouts if bool(r["truncated"])]
    eos_fmt = sum(1 for r in eos_rows if bool(r["format_valid"])) / len(eos_rows) if eos_rows else 1.0
    trunc_fmt = sum(1 for r in trunc_rows if bool(r["format_valid"])) / len(trunc_rows) if trunc_rows else 1.0

    return {
        "num_rollouts": len(rollouts),
        "truncation_rate": len(trunc_rows) / max(1, len(rollouts)),
        "eos_format_survival": eos_fmt,
        "trunc_format_survival": trunc_fmt,
        "format_by_stratum": format_by_stratum,
        "pos10_entropy": {k: _mean_bins(v) for k, v in sorted(pos_bins.items())},
        "abs_depth_entropy": {k: _mean_depth(v) for k, v in sorted(depth_bins.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe C: Suffix-to-Prefix Drift & Truncation Analysis.")
    parser.add_argument("--steps", nargs="+", required=True)
    parser.add_argument("--drift-threshold", type=float, default=0.05)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    parsed = []
    for item in args.steps:
        step_str, r_path, t_path = item.split(":", 2)
        parsed.append((int(step_str), Path(r_path), Path(t_path)))
    parsed.sort(key=lambda x: x[0])

    step_results: dict[int, dict[str, Any]] = {}
    for step, r_path, t_path in parsed:
        step_results[step] = analyze_step(load_records(r_path), load_records(t_path))

    base_step = parsed[0][0]
    base_pos = step_results[base_step]["pos10_entropy"].get("all", {})

    s_suffix = None
    s_prefix = None
    drift_trajectory = {}
    for step, _, _ in parsed:
        cur_pos = step_results[step]["pos10_entropy"].get("all", {})
        delta = {m: cur_pos[m] - base_pos[m] for m in cur_pos if m in base_pos}
        prefix_vals = [abs(delta[str(m)]) for m in (0, 1, 2) if str(m) in delta]
        suffix_vals = [abs(delta[str(m)]) for m in (7, 8, 9) if str(m) in delta]
        prefix_drift = sum(prefix_vals) / len(prefix_vals) if prefix_vals else 0.0
        suffix_drift = sum(suffix_vals) / len(suffix_vals) if suffix_vals else 0.0
        if s_suffix is None and suffix_drift >= args.drift_threshold:
            s_suffix = step
        if s_prefix is None and prefix_drift >= args.drift_threshold:
            s_prefix = step
        drift_trajectory[str(step)] = {
            "prefix_abs_drift": prefix_drift,
            "suffix_abs_drift": suffix_drift,
            "delta_by_bin": delta,
        }

    last_res = step_results[parsed[-1][0]]
    truncation_only_alarm = (
        last_res["eos_format_survival"] >= 0.95 and last_res["truncation_rate"] >= 0.20
    )

    report = {
        "probe": "C_suffix_drift",
        "baseline_step": base_step,
        "s_suffix": s_suffix,
        "s_prefix": s_prefix,
        "delta_s_lead": (s_prefix - s_suffix) if (s_prefix is not None and s_suffix is not None) else None,
        "truncation_only_engineering_alarm": truncation_only_alarm,
        "drift_trajectory": drift_trajectory,
        "steps": {str(k): v for k, v in step_results.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Probe C written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
