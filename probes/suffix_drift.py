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


def analyze_step_parquet(r_path: Path, t_path: Path, batch_size: int = 1_000_000) -> dict[str, Any]:
    """Streaming PyArrow + NumPy step analyzer scaling cleanly to 30M+ token rows."""
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    r_table = pq.read_table(
        r_path,
        columns=["sample_id", "rollout_idx", "response_tokens", "truncated", "format_valid", "correct"],
    )
    r_dict = r_table.to_pydict()
    n_rollouts = r_table.num_rows

    bucket_names = ("0_2k", "2k_4k", "4k_8k+")
    bucket_to_id = {name: i for i, name in enumerate(bucket_names)}
    depth_names = ("0_1k", "1k_2k", "2k_4k", "4k_8k+")
    tflag_names = ("eos", "trunc")

    sid_to_idx: dict[str, int] = {}
    max_ridx = 0
    for sid, ridx in zip(r_dict["sample_id"], r_dict["rollout_idx"]):
        s = str(sid)
        if s not in sid_to_idx:
            sid_to_idx[s] = len(sid_to_idx)
        ri = int(ridx)
        if ri > max_ridx:
            max_ridx = ri
    stride = max_ridx + 1
    lookup_size = max(1, len(sid_to_idx) * stride)
    key_to_m = np.full(lookup_size, -1, dtype=np.int32)

    resp_len_arr = np.empty(n_rollouts, dtype=np.int64)
    trunc_arr = np.empty(n_rollouts, dtype=np.int8)
    stratum_arr = np.empty(n_rollouts, dtype=np.int8)
    strat_names = [f"{b}_{tf}" for b in bucket_names for tf in tflag_names]

    strat_counts = [0] * 6
    strat_fmt = [0] * 6
    strat_cor = [0] * 6
    eos_cnt = 0
    eos_fmt_sum = 0
    trunc_cnt = 0
    trunc_fmt_sum = 0

    for m, (sid, ridx, rtok, tr, fmt, cor) in enumerate(
        zip(
            r_dict["sample_id"],
            r_dict["rollout_idx"],
            r_dict["response_tokens"],
            r_dict["truncated"],
            r_dict["format_valid"],
            r_dict["correct"],
        )
    ):
        ri = int(ridx)
        s_idx = sid_to_idx[str(sid)]
        key_to_m[s_idx * stride + ri] = m
        rl = max(1, int(rtok))
        t_i = 1 if bool(tr) else 0
        b_i = bucket_to_id[length_bucket(int(rtok))]
        st_i = b_i * 2 + t_i
        resp_len_arr[m] = rl
        trunc_arr[m] = t_i
        stratum_arr[m] = st_i
        strat_counts[st_i] += 1
        f_i = 1 if bool(fmt) else 0
        c_i = 1 if bool(cor) else 0
        strat_fmt[st_i] += f_i
        strat_cor[st_i] += c_i
        if t_i:
            trunc_cnt += 1
            trunc_fmt_sum += f_i
        else:
            eos_cnt += 1
            eos_fmt_sum += f_i

    format_by_stratum = {}
    for st_i, st_name in sorted(enumerate(strat_names), key=lambda x: x[1]):
        cnt = strat_counts[st_i]
        if cnt > 0:
            format_by_stratum[st_name] = {
                "count": cnt,
                "format_survival": strat_fmt[st_i] / cnt,
                "accuracy": strat_cor[st_i] / cnt,
            }

    all_cnt = np.zeros(10, dtype=np.int64)
    all_sum = np.zeros(10, dtype=np.float64)
    tf_cnt = np.zeros(20, dtype=np.int64)
    tf_sum = np.zeros(20, dtype=np.float64)
    st_cnt = np.zeros(60, dtype=np.int64)
    st_sum = np.zeros(60, dtype=np.float64)
    dp_cnt = np.zeros(8, dtype=np.int64)
    dp_sum = np.zeros(8, dtype=np.float64)

    depth_edges = np.array([1024, 2048, 4096], dtype=np.int64)
    pf = pq.ParquetFile(t_path)
    for batch in pf.iter_batches(
        batch_size=batch_size,
        columns=["sample_id", "rollout_idx", "token_pos", "entropy"],
    ):
        dict_sid = pc.dictionary_encode(batch.column("sample_id"))
        uniq_sids = dict_sid.dictionary.to_pylist()
        sid_lut = np.array([sid_to_idx.get(str(s), -1) for s in uniq_sids], dtype=np.int64)
        b_sidx = sid_lut[dict_sid.indices.to_numpy(zero_copy_only=False)]
        b_ridx = batch.column("rollout_idx").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)

        in_bounds = (b_sidx >= 0) & (b_ridx >= 0) & (b_ridx < stride)
        m_idx = np.full(b_sidx.shape[0], -1, dtype=np.int32)
        if np.any(in_bounds):
            m_idx[in_bounds] = key_to_m[b_sidx[in_bounds] * stride + b_ridx[in_bounds]]
        valid = m_idx >= 0
        if not np.any(valid):
            continue

        mv = m_idx[valid]
        pos = batch.column("token_pos").to_numpy(zero_copy_only=False)[valid].astype(np.int64, copy=False)
        ent = batch.column("entropy").to_numpy(zero_copy_only=False)[valid].astype(np.float64, copy=False)

        rl = resp_len_arr[mv]
        b_idx = np.minimum(9, np.maximum(0, (10 * pos) // rl))
        t_i = trunc_arr[mv].astype(np.int64)
        st_i = stratum_arr[mv].astype(np.int64)
        d_i = np.searchsorted(depth_edges, pos, side="right")

        all_cnt += np.bincount(b_idx, minlength=10)
        all_sum += np.bincount(b_idx, weights=ent, minlength=10)
        tf_bin = t_i * 10 + b_idx
        tf_cnt += np.bincount(tf_bin, minlength=20)
        tf_sum += np.bincount(tf_bin, weights=ent, minlength=20)
        st_bin = st_i * 10 + b_idx
        st_cnt += np.bincount(st_bin, minlength=60)
        st_sum += np.bincount(st_bin, weights=ent, minlength=60)
        dp_bin = t_i * 4 + d_i
        dp_cnt += np.bincount(dp_bin, minlength=8)
        dp_sum += np.bincount(dp_bin, weights=ent, minlength=8)

    pos10_entropy: dict[str, dict[str, float]] = {}
    all_bins = {str(k): float(all_sum[k] / all_cnt[k]) for k in range(10) if all_cnt[k] > 0}
    if all_bins:
        pos10_entropy["all"] = all_bins
    for t_i, tf_name in enumerate(tflag_names):
        bins = {
            str(k): float(tf_sum[t_i * 10 + k] / tf_cnt[t_i * 10 + k])
            for k in range(10)
            if tf_cnt[t_i * 10 + k] > 0
        }
        if bins:
            pos10_entropy[tf_name] = bins
    for st_i, st_name in enumerate(strat_names):
        bins = {
            str(k): float(st_sum[st_i * 10 + k] / st_cnt[st_i * 10 + k])
            for k in range(10)
            if st_cnt[st_i * 10 + k] > 0
        }
        if bins:
            pos10_entropy[st_name] = bins

    abs_depth_entropy: dict[str, dict[str, float]] = {}
    for t_i, tf_name in enumerate(tflag_names):
        dbins = {
            depth_names[d_i]: float(dp_sum[t_i * 4 + d_i] / dp_cnt[t_i * 4 + d_i])
            for d_i in range(4)
            if dp_cnt[t_i * 4 + d_i] > 0
        }
        if dbins:
            abs_depth_entropy[tf_name] = dict(sorted(dbins.items()))

    eos_fmt = (eos_fmt_sum / eos_cnt) if eos_cnt > 0 else 1.0
    trunc_fmt = (trunc_fmt_sum / trunc_cnt) if trunc_cnt > 0 else 1.0

    return {
        "num_rollouts": n_rollouts,
        "truncation_rate": trunc_cnt / max(1, n_rollouts),
        "eos_format_survival": eos_fmt,
        "trunc_format_survival": trunc_fmt,
        "format_by_stratum": format_by_stratum,
        "pos10_entropy": dict(sorted(pos10_entropy.items())),
        "abs_depth_entropy": dict(sorted(abs_depth_entropy.items())),
    }


def analyze_step_paths(r_path: Path, t_path: Path) -> dict[str, Any]:
    if r_path.suffix == ".parquet" and t_path.suffix == ".parquet":
        return analyze_step_parquet(r_path, t_path)
    return analyze_step(load_records(r_path), load_records(t_path))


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
        step_results[step] = analyze_step_paths(r_path, t_path)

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
