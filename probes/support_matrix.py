#!/usr/bin/env python3
"""Probe A: Support Coverage Matrix (Pass@1 vs Pass@64 & Four-Quadrant Transitions)."""

from __future__ import annotations

import argparse
import json
import math
import random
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


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        raise ValueError(f"Cannot compute Pass@{k} with only n={n} rollouts.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def aggregate_checkpoint(
    records: list[dict[str, Any]],
    ks: list[int],
    rl_group_size: int = 8,
    support_eps: float = 0.05,
) -> dict[str, Any]:
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_sample[str(row["sample_id"])].append(row)

    per_sample: dict[str, dict[str, Any]] = {}
    max_k = max(ks)
    for sid, rows in by_sample.items():
        n = len(rows)
        if n < max_k:
            raise ValueError(f"Sample {sid} has n={n} rollouts < max(k)={max_k}.")
        c = sum(1 for r in rows if bool(r["correct"]))
        fmt_ok = sum(1 for r in rows if bool(r["format_valid"])) / n
        p_hat = c / n
        p_all_wrong = (1.0 - p_hat) ** rl_group_size
        p_all_right = p_hat**rl_group_size
        active_var_prob = max(0.0, 1.0 - p_all_wrong - p_all_right)

        pass_scores = {f"pass@{k}": unbiased_pass_at_k(n, c, k) for k in ks}
        in_support = pass_scores[f"pass@{max_k}"] >= (1.0 - support_eps)
        per_sample[sid] = {
            "domain": rows[0]["domain"],
            "n": n,
            "c": c,
            "format_rate": fmt_ok,
            "active_var_prob": active_var_prob,
            "in_support": in_support,
            **pass_scores,
        }

    sids = sorted(per_sample.keys())
    summary = {
        "num_samples": len(sids),
        "mean_format_rate": sum(per_sample[s]["format_rate"] for s in sids) / len(sids),
        "active_var_zone_rate": sum(per_sample[s]["active_var_prob"] for s in sids) / len(sids),
        "all_zero_rate": sum(1 for s in sids if per_sample[s]["c"] == 0) / len(sids),
        "all_correct_rate": sum(1 for s in sids if per_sample[s]["c"] == per_sample[s]["n"]) / len(sids),
        "support_coverage_rate": sum(1 for s in sids if per_sample[s]["in_support"]) / len(sids),
    }
    for k in ks:
        key = f"pass@{k}"
        summary[key] = sum(per_sample[s][key] for s in sids) / len(sids)

    by_domain: dict[str, dict[str, float]] = {}
    domains = sorted({per_sample[s]["domain"] for s in sids})
    for dom in domains:
        dom_sids = [s for s in sids if per_sample[s]["domain"] == dom]
        by_domain[dom] = {
            "num_samples": len(dom_sids),
            "active_var_zone_rate": sum(per_sample[s]["active_var_prob"] for s in dom_sids) / len(dom_sids),
            **{f"pass@{k}": sum(per_sample[s][f"pass@{k}"] for s in dom_sids) / len(dom_sids) for k in ks},
        }

    return {"summary": summary, "by_domain": by_domain, "per_sample": per_sample}


def compute_transitions(
    src: dict[str, dict[str, Any]],
    dst: dict[str, dict[str, Any]],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    common = sorted(set(src.keys()) & set(dst.keys()))
    if not common:
        raise ValueError("Zero overlapping sample_ids between source and target checkpoints.")

    def _rates(sids: list[str]) -> dict[str, float]:
        both_ok = sum(1 for s in sids if src[s]["in_support"] and dst[s]["in_support"])
        eroded = sum(1 for s in sids if src[s]["in_support"] and not dst[s]["in_support"])
        gained = sum(1 for s in sids if not src[s]["in_support"] and dst[s]["in_support"])
        both_no = sum(1 for s in sids if not src[s]["in_support"] and not dst[s]["in_support"])
        total = len(sids)
        return {
            "src_ok_dst_ok": both_ok / total,
            "src_ok_dst_fail_erosion": eroded / total,
            "src_fail_dst_ok_gain": gained / total,
            "src_fail_dst_fail": both_no / total,
        }

    point = _rates(common)
    rng = random.Random(seed)
    boot_erosion: list[float] = []
    boot_gain: list[float] = []
    n = len(common)
    for _ in range(n_bootstrap):
        sample = [common[rng.randrange(n)] for _ in range(n)]
        r = _rates(sample)
        boot_erosion.append(r["src_ok_dst_fail_erosion"])
        boot_gain.append(r["src_fail_dst_ok_gain"])

    boot_erosion.sort()
    boot_gain.sort()
    lo_idx = int(0.025 * n_bootstrap)
    hi_idx = min(n_bootstrap - 1, int(0.975 * n_bootstrap))
    return {
        "num_common_samples": n,
        "point_estimates": point,
        "erosion_95ci": [boot_erosion[lo_idx], boot_erosion[hi_idx]],
        "gain_95ci": [boot_gain[lo_idx], boot_gain[hi_idx]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe A: Support Coverage Matrix.")
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--dst", required=True, type=Path)
    parser.add_argument("--ks", default="1,8,16,64")
    parser.add_argument("--rl-group-size", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]
    src_agg = aggregate_checkpoint(load_records(args.src), ks=ks, rl_group_size=args.rl_group_size)
    dst_agg = aggregate_checkpoint(load_records(args.dst), ks=ks, rl_group_size=args.rl_group_size)
    transitions = compute_transitions(src_agg["per_sample"], dst_agg["per_sample"], n_bootstrap=args.bootstrap)

    report = {
        "probe": "A_support_matrix",
        "src_path": str(args.src),
        "dst_path": str(args.dst),
        "src_summary": src_agg["summary"],
        "dst_summary": dst_agg["summary"],
        "src_by_domain": src_agg["by_domain"],
        "dst_by_domain": dst_agg["by_domain"],
        "transitions": transitions,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Probe A written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
