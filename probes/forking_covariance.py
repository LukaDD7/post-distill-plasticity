#!/usr/bin/env python3
"""Probe B: Forking-Token Entropy Spectrum & Tail Covariance Concentration."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any


LOGICAL_PIVOT_RE = re.compile(
    r"^(wait|however|therefore|thus|hence|actually|alternatively|let|check|"
    r"suppose|assume|note|since|because|if|then|but|so|first|second|next|"
    r"finally|step|case|instead|otherwise|verify|recheck|hmm)$",
    re.IGNORECASE,
)
MATH_SYMBOL_RE = re.compile(r"^[\d\.\+\-\*/=\^<>≤≥\(\)\[\]\{\}\\\%]+$")


def load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if path.suffix == ".parquet":
        import pandas as pd

        return pd.read_parquet(path).to_dict(orient="records")
    raise ValueError(f"Unsupported file format: {path.suffix}")


def quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute quantile of empty list.")
    idx = min(len(sorted_vals) - 1, max(0, int(math.floor(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def classify_token_text(token_text: str | None) -> str:
    if token_text is None:
        return "unlabeled"
    cleaned = token_text.strip().strip(".,:;!?\"'")
    if not cleaned:
        return "lexical_surface"
    if LOGICAL_PIVOT_RE.match(cleaned):
        return "logical_fork"
    if MATH_SYMBOL_RE.match(cleaned):
        return "math_symbol"
    return "lexical_surface"


def analyze_token_stats(
    records: list[dict[str, Any]],
    frozen_q80: float | None = None,
    alphas: tuple[float, ...] = (1e-2, 1e-3, 5e-4),
) -> dict[str, Any]:
    if not records:
        raise ValueError("Empty token_stats input.")

    entropies = [float(r["entropy"]) for r in records]
    logprobs = [float(r["logprob"]) for r in records]
    sorted_ent = sorted(entropies)
    local_q80 = quantile(sorted_ent, 0.80)
    thresh = frozen_q80 if frozen_q80 is not None else local_q80

    fork_entropies = [e for e in entropies if e >= thresh]
    non_fork_entropies = [e for e in entropies if e < thresh]

    cat_entropies: dict[str, list[float]] = {
        "logical_fork": [],
        "math_symbol": [],
        "lexical_surface": [],
        "unlabeled": [],
    }
    for r, e in zip(records, entropies):
        if e >= local_q80:
            cat = classify_token_text(r.get("token_text"))
            cat_entropies[cat].append(e)

    cat_summary = {}
    top_count = max(1, sum(len(v) for v in cat_entropies.values()))
    for cat, vals in cat_entropies.items():
        if vals:
            cat_summary[cat] = {
                "count": len(vals),
                "share_of_top20": len(vals) / top_count,
                "mean_entropy": sum(vals) / len(vals),
            }

    adv_pairs = [
        (float(r["logprob"]), float(r["advantage"]))
        for r in records
        if r.get("advantage") is not None and math.isfinite(float(r["advantage"]))
    ]
    cov_summary: dict[str, Any] = {"available": False}
    if adv_pairs:
        mean_lp = sum(lp for lp, _ in adv_pairs) / len(adv_pairs)
        mean_a = sum(a for _, a in adv_pairs) / len(adv_pairs)
        c_vals = [(lp - mean_lp) * (a - mean_a) for lp, a in adv_pairs]
        mean_abs_c = sum(abs(c) for c in c_vals) / len(c_vals)
        sorted_c = sorted(c_vals)
        kappa = {}
        for alpha in alphas:
            q_val = quantile(sorted_c, 1.0 - alpha)
            tail = [c for c in c_vals if c >= q_val]
            tail_mean = sum(tail) / len(tail) if tail else 0.0
            kappa[f"kappa_{alpha:g}"] = tail_mean / mean_abs_c if mean_abs_c > 1e-12 else 0.0
        cov_summary = {
            "available": True,
            "num_adv_tokens": len(adv_pairs),
            "mean_cov": sum(c_vals) / len(c_vals),
            "mean_abs_cov": mean_abs_c,
            **kappa,
        }

    return {
        "num_tokens": len(records),
        "global_mean_entropy": sum(entropies) / len(entropies),
        "local_q80_entropy": local_q80,
        "used_q80_threshold": thresh,
        "fork_token_fraction": len(fork_entropies) / len(entropies),
        "fork_mean_entropy": sum(fork_entropies) / len(fork_entropies) if fork_entropies else 0.0,
        "non_fork_mean_entropy": sum(non_fork_entropies) / len(non_fork_entropies) if non_fork_entropies else 0.0,
        "mean_logprob": sum(logprobs) / len(logprobs),
        "top20_semantic_breakdown": cat_summary,
        "tail_covariance": cov_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe B: Forking-Token Entropy & Tail Covariance.")
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--targets", nargs="*", type=Path, default=[])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    base_res = analyze_token_stats(load_records(args.baseline))
    frozen_q80 = base_res["local_q80_entropy"]
    base_fork_h = max(1e-12, base_res["fork_mean_entropy"])

    target_results = {}
    for tgt_path in args.targets:
        res = analyze_token_stats(load_records(tgt_path), frozen_q80=frozen_q80)
        res["R_fork_vs_baseline"] = res["fork_mean_entropy"] / base_fork_h
        target_results[tgt_path.stem] = res

    report = {
        "probe": "B_forking_covariance",
        "baseline": {"path": str(args.baseline), **base_res},
        "targets": target_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Probe B written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
