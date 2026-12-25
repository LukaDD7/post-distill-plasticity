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


def analyze_token_stats_parquet(
    path: Path,
    frozen_q80: float | None = None,
    alphas: tuple[float, ...] = (1e-2, 1e-3, 5e-4),
) -> dict[str, Any]:
    """Vectorized PyArrow + NumPy implementation scaling cleanly to 30M+ token rows."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    schema = pq.read_schema(path)
    cols = [c for c in ("entropy", "logprob", "token_text", "advantage") if c in schema.names]
    table = pq.read_table(path, columns=cols)
    n = table.num_rows
    if n == 0:
        raise ValueError("Empty token_stats input.")

    ent = table["entropy"].combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    lp = table["logprob"].combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64, copy=False)

    idx_q80 = min(n - 1, max(0, int(math.floor(0.80 * (n - 1)))))
    local_q80 = float(np.partition(ent, idx_q80)[idx_q80])
    thresh = float(frozen_q80) if frozen_q80 is not None else local_q80

    fork_mask = ent >= thresh
    fork_cnt = int(np.count_nonzero(fork_mask))
    non_fork_cnt = n - fork_cnt
    fork_mean = float(ent[fork_mask].mean()) if fork_cnt > 0 else 0.0
    non_fork_mean = float(ent[~fork_mask].mean()) if non_fork_cnt > 0 else 0.0

    top_mask = ent >= local_q80
    top_ent = ent[top_mask]
    cat_names = ("logical_fork", "math_symbol", "lexical_surface", "unlabeled")
    cat_to_id = {name: i for i, name in enumerate(cat_names)}
    cat_summary: dict[str, Any] = {}
    counts = np.zeros(4, dtype=np.int64)
    sums = np.zeros(4, dtype=np.float64)
    if "token_text" in table.column_names:
        top_toks = pc.filter(table["token_text"], pa.array(top_mask))
        chunks = top_toks.chunks if hasattr(top_toks, "chunks") else [top_toks]
        offset = 0
        for chunk in chunks:
            c_len = len(chunk)
            if c_len == 0:
                continue
            dict_arr = pc.dictionary_encode(chunk)
            uniq_strs = dict_arr.dictionary.to_pylist()
            lut = np.array([cat_to_id[classify_token_text(s)] for s in uniq_strs], dtype=np.int8)
            indices_arr = dict_arr.indices
            if indices_arr.null_count > 0:
                is_null = pc.is_null(indices_arr).to_numpy(zero_copy_only=False)
                filled = pc.fill_null(indices_arr, 0).to_numpy(zero_copy_only=False)
                cat_ids = lut[filled]
                cat_ids[is_null] = cat_to_id["unlabeled"]
            else:
                cat_ids = lut[indices_arr.to_numpy(zero_copy_only=False)]
            chunk_ent = top_ent[offset : offset + c_len]
            counts += np.bincount(cat_ids, minlength=4)
            sums += np.bincount(cat_ids, weights=chunk_ent, minlength=4)
            offset += c_len
    else:
        counts[cat_to_id["unlabeled"]] = top_ent.shape[0]
        sums[cat_to_id["unlabeled"]] = float(top_ent.sum())
    top_count = max(1, int(counts.sum()))
    for i, cat in enumerate(cat_names):
        c_i = int(counts[i])
        if c_i > 0:
            cat_summary[cat] = {
                "count": c_i,
                "share_of_top20": c_i / top_count,
                "mean_entropy": float(sums[i] / c_i),
            }

    cov_summary: dict[str, Any] = {"available": False}
    if "advantage" in table.column_names:
        adv_col = table["advantage"].combine_chunks()
        if adv_col.null_count < n:
            adv_np = adv_col.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            if adv_col.null_count > 0:
                not_null = pc.invert(pc.is_null(adv_col)).to_numpy(zero_copy_only=False)
                valid = not_null & np.isfinite(adv_np)
            else:
                valid = np.isfinite(adv_np)
            n_adv = int(np.count_nonzero(valid))
            if n_adv > 0:
                lp_v = lp[valid]
                adv_v = adv_np[valid]
                c_vals = (lp_v - float(lp_v.mean())) * (adv_v - float(adv_v.mean()))
                mean_abs_c = float(np.abs(c_vals).mean())
                kappa = {}
                for alpha in alphas:
                    idx_a = min(n_adv - 1, max(0, int(math.floor((1.0 - alpha) * (n_adv - 1)))))
                    q_val = float(np.partition(c_vals, idx_a)[idx_a])
                    tail = c_vals[c_vals >= q_val]
                    tail_mean = float(tail.mean()) if tail.size > 0 else 0.0
                    kappa[f"kappa_{alpha:g}"] = tail_mean / mean_abs_c if mean_abs_c > 1e-12 else 0.0
                cov_summary = {
                    "available": True,
                    "num_adv_tokens": n_adv,
                    "mean_cov": float(c_vals.mean()),
                    "mean_abs_cov": mean_abs_c,
                    **kappa,
                }

    return {
        "num_tokens": int(n),
        "global_mean_entropy": float(ent.mean()),
        "local_q80_entropy": local_q80,
        "used_q80_threshold": thresh,
        "fork_token_fraction": fork_cnt / n,
        "fork_mean_entropy": fork_mean,
        "non_fork_mean_entropy": non_fork_mean,
        "mean_logprob": float(lp.mean()),
        "top20_semantic_breakdown": cat_summary,
        "tail_covariance": cov_summary,
    }


def analyze_token_stats_path(
    path: Path,
    frozen_q80: float | None = None,
    alphas: tuple[float, ...] = (1e-2, 1e-3, 5e-4),
) -> dict[str, Any]:
    if path.suffix == ".parquet":
        return analyze_token_stats_parquet(path, frozen_q80=frozen_q80, alphas=alphas)
    return analyze_token_stats(load_records(path), frozen_q80=frozen_q80, alphas=alphas)


def _target_key(tgt_path: Path, all_targets: list[Path], existing: dict[str, Any]) -> str:
    stems = [p.stem for p in all_targets]
    if tgt_path.stem != "token_stats" and stems.count(tgt_path.stem) == 1 and tgt_path.stem not in existing:
        return tgt_path.stem
    parent_key = tgt_path.parent.name
    if parent_key and parent_key not in existing:
        return parent_key
    cand = f"{parent_key}_{tgt_path.stem}" if parent_key else tgt_path.stem
    idx = 2
    while cand in existing:
        cand = f"{parent_key}_{tgt_path.stem}_{idx}"
        idx += 1
    return cand


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe B: Forking-Token Entropy & Tail Covariance.")
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--targets", nargs="*", type=Path, default=[])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    base_res = analyze_token_stats_path(args.baseline)
    frozen_q80 = base_res["local_q80_entropy"]
    base_fork_h = max(1e-12, base_res["fork_mean_entropy"])

    target_results = {}
    for tgt_path in args.targets:
        res = analyze_token_stats_path(tgt_path, frozen_q80=frozen_q80)
        res["path"] = str(tgt_path)
        res["R_fork_vs_baseline"] = res["fork_mean_entropy"] / base_fork_h
        target_results[_target_key(tgt_path, args.targets, target_results)] = res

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
