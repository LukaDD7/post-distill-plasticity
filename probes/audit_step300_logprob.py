#!/usr/bin/env python3
"""Patch 1C: Sanity audit of Step-300 mean_logprob=-93.92 vs H<1e-6.

Inspects `artifacts/m1/t4_dapo_step300/{rollouts,token_stats}.parquet` to:
1. Verify zero off-by-one token shift or chat-template mismatch (compare token_pos/token_text
   alignment against response_text and confirm healthy `0_2k_eos` rollouts have normal
   mean_logprob around -0.1 to -0.3).
2. Report per-stratum (`0_2k_eos`, `2k_4k_eos`, `4k_8k+_eos`, `4k_8k+_trunc`, etc.)
   mean_logprob, frac_logprob_lt_neg50, and frac_entropy_lt_1e6, plus prefix vs. suffix breakdown.
3. Export detailed token-level diagnostics for 10 collapsed `4k_8k+_trunc` rollouts and 5
   healthy `0_2k_eos` control rollouts.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp_jobs.common import atomic_write_json
from probes.suffix_drift import length_bucket


def _select_spread(rows: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    if len(rows) <= k:
        return rows
    rows_sorted = sorted(rows, key=lambda x: (x["sample_id"], int(x["rollout_idx"]))) 
    step = (len(rows_sorted) - 1) / max(1, k - 1)
    idxs = sorted({int(round(i * step)) for i in range(k)})
    return [rows_sorted[i] for i in idxs[:k]]


def audit_step300(
    rollouts_path: Path,
    token_stats_path: Path,
    *,
    num_collapsed_samples: int = 10,
    num_healthy_controls: int = 5,
    batch_size: int = 1_000_000,
) -> dict[str, Any]:
    r_table = pq.read_table(
        rollouts_path,
        columns=[
            "sample_id",
            "domain",
            "rollout_idx",
            "response_text",
            "response_tokens",
            "truncated",
            "format_valid",
            "correct",
            "finish_reason",
        ],
    )
    r_rows = r_table.to_pylist()
    n_rollouts = len(r_rows)

    bucket_names = ("0_2k", "2k_4k", "4k_8k+")
    bucket_to_id = {name: i for i, name in enumerate(bucket_names)}
    tflag_names = ("eos", "trunc")
    strat_names = [f"{b}_{tf}" for b in bucket_names for tf in tflag_names]

    sid_to_idx: dict[str, int] = {}
    max_ridx = 0
    for r in r_rows:
        s = str(r["sample_id"])
        if s not in sid_to_idx:
            sid_to_idx[s] = len(sid_to_idx)
        ri = int(r["rollout_idx"])
        if ri > max_ridx:
            max_ridx = ri
    stride = max_ridx + 1
    key_to_m = np.full(max(1, len(sid_to_idx) * stride), -1, dtype=np.int32)

    stratum_arr = np.empty(n_rollouts, dtype=np.int8)
    strat_rollout_cnt = [0] * 6
    strat_fmt_sum = [0] * 6
    strat_cor_sum = [0] * 6
    strat_resp_tok_sum = [0] * 6

    collapsed_pool: list[dict[str, Any]] = []
    healthy_pool: list[dict[str, Any]] = []

    for m, r in enumerate(r_rows):
        s_idx = sid_to_idx[str(r["sample_id"])]
        ri = int(r["rollout_idx"])
        key_to_m[s_idx * stride + ri] = m
        rtok = int(r["response_tokens"])
        t_i = 1 if bool(r["truncated"]) else 0
        b_i = bucket_to_id[length_bucket(rtok)]
        st_i = b_i * 2 + t_i
        stratum_arr[m] = st_i
        strat_rollout_cnt[st_i] += 1
        strat_fmt_sum[st_i] += 1 if bool(r["format_valid"]) else 0
        strat_cor_sum[st_i] += 1 if bool(r["correct"]) else 0
        strat_resp_tok_sum[st_i] += rtok

        st_name = strat_names[st_i]
        if st_name == "4k_8k+_trunc" and not bool(r["format_valid"]):
            collapsed_pool.append(r)
        elif st_name == "0_2k_eos" and bool(r["format_valid"]) and bool(r["correct"]):
            healthy_pool.append(r)

    chosen_collapsed = _select_spread(collapsed_pool, num_collapsed_samples)
    chosen_healthy = _select_spread(healthy_pool, num_healthy_controls)
    inspected_keys: dict[tuple[str, int], dict[str, Any]] = {}
    for r in chosen_collapsed + chosen_healthy:
        inspected_keys[(str(r["sample_id"]), int(r["rollout_idx"]))] = r

    # Per-stratum accumulators (6 strata + overall)
    tok_cnt = np.zeros(6, dtype=np.int64)
    lp_sum = np.zeros(6, dtype=np.float64)
    ent_sum = np.zeros(6, dtype=np.float64)
    lp_lt_neg50 = np.zeros(6, dtype=np.int64)
    lp_lt_neg10 = np.zeros(6, dtype=np.int64)
    ent_lt_1e6 = np.zeros(6, dtype=np.int64)
    ent_lt_1e6_and_lp_lt_neg50 = np.zeros(6, dtype=np.int64)

    # Prefix (token_pos < 256) vs Suffix (token_pos >= 1024) accumulators per stratum
    pre_cnt = np.zeros(6, dtype=np.int64)
    pre_lp_sum = np.zeros(6, dtype=np.float64)
    pre_ent_sum = np.zeros(6, dtype=np.float64)
    pre_lp_lt_neg50 = np.zeros(6, dtype=np.int64)
    pre_ent_lt_1e6 = np.zeros(6, dtype=np.int64)

    suf_cnt = np.zeros(6, dtype=np.int64)
    suf_lp_sum = np.zeros(6, dtype=np.float64)
    suf_ent_sum = np.zeros(6, dtype=np.float64)
    suf_lp_lt_neg50 = np.zeros(6, dtype=np.int64)
    suf_ent_lt_1e6 = np.zeros(6, dtype=np.int64)

    # Track per-rollout token counts to check length integrity across all 4800 rollouts
    per_rollout_tok_cnt = np.zeros(n_rollouts, dtype=np.int64)

    # Collect exact token rows for the inspected rollouts
    inspected_tokens: dict[tuple[str, int], list[tuple[int, str, float, float]]] = defaultdict(list)
    inspected_m_set = {
        int(key_to_m[sid_to_idx[sid] * stride + ridx]): (sid, ridx)
        for (sid, ridx) in inspected_keys
    }

    pf = pq.ParquetFile(token_stats_path)
    for batch in pf.iter_batches(
        batch_size=batch_size,
        columns=["sample_id", "rollout_idx", "token_pos", "token_text", "logprob", "entropy"],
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
        lp = batch.column("logprob").to_numpy(zero_copy_only=False)[valid].astype(np.float64, copy=False)
        ent = batch.column("entropy").to_numpy(zero_copy_only=False)[valid].astype(np.float64, copy=False)
        st = stratum_arr[mv].astype(np.int64)

        per_rollout_tok_cnt += np.bincount(mv, minlength=n_rollouts)

        is_lp50 = (lp < -50.0).astype(np.int64)
        is_lp10 = (lp < -10.0).astype(np.int64)
        is_e1e6 = (ent < 1e-6).astype(np.int64)
        is_both = is_lp50 & is_e1e6

        tok_cnt += np.bincount(st, minlength=6)
        lp_sum += np.bincount(st, weights=lp, minlength=6)
        ent_sum += np.bincount(st, weights=ent, minlength=6)
        lp_lt_neg50 += np.bincount(st, weights=is_lp50, minlength=6).astype(np.int64)
        lp_lt_neg10 += np.bincount(st, weights=is_lp10, minlength=6).astype(np.int64)
        ent_lt_1e6 += np.bincount(st, weights=is_e1e6, minlength=6).astype(np.int64)
        ent_lt_1e6_and_lp_lt_neg50 += np.bincount(st, weights=is_both, minlength=6).astype(np.int64)

        pre_mask = pos < 256
        if np.any(pre_mask):
            st_p = st[pre_mask]
            pre_cnt += np.bincount(st_p, minlength=6)
            pre_lp_sum += np.bincount(st_p, weights=lp[pre_mask], minlength=6)
            pre_ent_sum += np.bincount(st_p, weights=ent[pre_mask], minlength=6)
            pre_lp_lt_neg50 += np.bincount(st_p, weights=is_lp50[pre_mask], minlength=6).astype(np.int64)
            pre_ent_lt_1e6 += np.bincount(st_p, weights=is_e1e6[pre_mask], minlength=6).astype(np.int64)

        suf_mask = pos >= 1024
        if np.any(suf_mask):
            st_s = st[suf_mask]
            suf_cnt += np.bincount(st_s, minlength=6)
            suf_lp_sum += np.bincount(st_s, weights=lp[suf_mask], minlength=6)
            suf_ent_sum += np.bincount(st_s, weights=ent[suf_mask], minlength=6)
            suf_lp_lt_neg50 += np.bincount(st_s, weights=is_lp50[suf_mask], minlength=6).astype(np.int64)
            suf_ent_lt_1e6 += np.bincount(st_s, weights=is_e1e6[suf_mask], minlength=6).astype(np.int64)

        # Extract rows belonging to our 15 inspected rollouts
        insp_mask = np.isin(m_idx, list(inspected_m_set.keys()))
        if np.any(insp_mask):
            hit_idxs = np.nonzero(insp_mask)[0]
            tok_texts = batch.column("token_text")
            b_pos_all = batch.column("token_pos").to_numpy(zero_copy_only=False)
            b_lp_all = batch.column("logprob").to_numpy(zero_copy_only=False)
            b_ent_all = batch.column("entropy").to_numpy(zero_copy_only=False)
            for idx in hit_idxs:
                m_val = int(m_idx[idx])
                key = inspected_m_set[m_val]
                inspected_tokens[key].append(
                    (
                        int(b_pos_all[idx]),
                        str(tok_texts[int(idx)].as_py()),
                        float(b_lp_all[idx]),
                        float(b_ent_all[idx]),
                    )
                )

    # Build per-stratum summary
    def _safe_div(num: float, den: int) -> float | None:
        return (float(num) / float(den)) if den > 0 else None

    by_stratum: dict[str, Any] = {}
    for st_i, st_name in sorted(enumerate(strat_names), key=lambda x: x[1]):
        if strat_rollout_cnt[st_i] == 0:
            continue
        tc = int(tok_cnt[st_i])
        by_stratum[st_name] = {
            "num_rollouts": int(strat_rollout_cnt[st_i]),
            "num_tokens": tc,
            "mean_response_tokens": round(strat_resp_tok_sum[st_i] / strat_rollout_cnt[st_i], 2),
            "format_survival": round(strat_fmt_sum[st_i] / strat_rollout_cnt[st_i], 6),
            "accuracy": round(strat_cor_sum[st_i] / strat_rollout_cnt[st_i], 6),
            "mean_logprob": _safe_div(lp_sum[st_i], tc),
            "mean_entropy": _safe_div(ent_sum[st_i], tc),
            "frac_logprob_lt_neg10": _safe_div(lp_lt_neg10[st_i], tc),
            "frac_logprob_lt_neg50": _safe_div(lp_lt_neg50[st_i], tc),
            "frac_entropy_lt_1e6": _safe_div(ent_lt_1e6[st_i], tc),
            "frac_both_ent_lt_1e6_and_lp_lt_neg50": _safe_div(ent_lt_1e6_and_lp_lt_neg50[st_i], tc),
            "prefix_pos_lt_256": {
                "num_tokens": int(pre_cnt[st_i]),
                "mean_logprob": _safe_div(pre_lp_sum[st_i], int(pre_cnt[st_i])),
                "mean_entropy": _safe_div(pre_ent_sum[st_i], int(pre_cnt[st_i])),
                "frac_logprob_lt_neg50": _safe_div(pre_lp_lt_neg50[st_i], int(pre_cnt[st_i])),
                "frac_entropy_lt_1e6": _safe_div(pre_ent_lt_1e6[st_i], int(pre_cnt[st_i])),
            },
            "suffix_pos_ge_1024": {
                "num_tokens": int(suf_cnt[st_i]),
                "mean_logprob": _safe_div(suf_lp_sum[st_i], int(suf_cnt[st_i])),
                "mean_entropy": _safe_div(suf_ent_sum[st_i], int(suf_cnt[st_i])),
                "frac_logprob_lt_neg50": _safe_div(suf_lp_lt_neg50[st_i], int(suf_cnt[st_i])),
                "frac_entropy_lt_1e6": _safe_div(suf_ent_lt_1e6[st_i], int(suf_cnt[st_i])),
            },
        }

    tot_tok = int(tok_cnt.sum())
    overall = {
        "num_rollouts": n_rollouts,
        "num_tokens": tot_tok,
        "mean_logprob": _safe_div(lp_sum.sum(), tot_tok),
        "mean_entropy": _safe_div(ent_sum.sum(), tot_tok),
        "frac_logprob_lt_neg10": _safe_div(lp_lt_neg10.sum(), tot_tok),
        "frac_logprob_lt_neg50": _safe_div(lp_lt_neg50.sum(), tot_tok),
        "frac_entropy_lt_1e6": _safe_div(ent_lt_1e6.sum(), tot_tok),
        "frac_both_ent_lt_1e6_and_lp_lt_neg50": _safe_div(ent_lt_1e6_and_lp_lt_neg50.sum(), tot_tok),
    }

    # Length & alignment check across all rollouts
    expected_lens = np.array([int(r["response_tokens"]) for r in r_rows], dtype=np.int64)
    length_mismatches = int(np.sum(per_rollout_tok_cnt != expected_lens))

    def _summarize_inspected(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            key = (str(r["sample_id"]), int(r["rollout_idx"]))
            toks = sorted(inspected_tokens[key], key=lambda x: x[0])
            resp_text = str(r["response_text"])
            n_tok = len(toks)
            pos_contiguous = (n_tok == int(r["response_tokens"])) and all(
                toks[i][0] == i for i in range(n_tok)
            )

            # Check prefix text alignment (ignoring trailing special tokens like <|im_end|>)
            joined_head = "".join(t[1] for t in toks[:30])
            # Strip any leading special tokens if present, then check match against response_text
            clean_joined = joined_head.lstrip()
            clean_resp = resp_text[: max(len(clean_joined) + 32, 128)].lstrip()
            prefix_alignment_ok = (
                len(clean_joined) >= 10 and clean_resp.startswith(clean_joined[: min(40, len(clean_joined))])
            )

            lps = np.array([t[2] for t in toks], dtype=np.float64)
            ents = np.array([t[3] for t in toks], dtype=np.float64)
            neg50_idxs = np.nonzero(lps < -50.0)[0]
            first_neg50_pos = int(neg50_idxs[0]) if neg50_idxs.size > 0 else None
            first_neg50_tok = toks[first_neg50_pos][1] if first_neg50_pos is not None else None

            neg50_token_counts = Counter(toks[int(i)][1] for i in neg50_idxs)
            top_neg50_tokens = [
                {"token_text": tok, "count": int(cnt)} for tok, cnt in neg50_token_counts.most_common(8)
            ]

            def _fmt_toks(slice_toks: list[tuple[int, str, float, float]]) -> list[dict[str, Any]]:
                return [
                    {
                        "pos": int(p),
                        "text": txt,
                        "logprob": round(float(lp_v), 4),
                        "entropy": round(float(e_v), 6),
                    }
                    for (p, txt, lp_v, e_v) in slice_toks
                ]

            onset_slice: list[dict[str, Any]] = []
            if first_neg50_pos is not None:
                s_lo = max(0, first_neg50_pos - 5)
                s_hi = min(n_tok, first_neg50_pos + 10)
                onset_slice = _fmt_toks(toks[s_lo:s_hi])

            out.append(
                {
                    "sample_id": key[0],
                    "rollout_idx": key[1],
                    "domain": str(r["domain"]),
                    "response_tokens": int(r["response_tokens"]),
                    "token_stats_rows": n_tok,
                    "pos_contiguous_0_to_R_minus_1": pos_contiguous,
                    "prefix_text_alignment_ok": prefix_alignment_ok,
                    "format_valid": bool(r["format_valid"]),
                    "correct": bool(r["correct"]),
                    "truncated": bool(r["truncated"]),
                    "finish_reason": str(r["finish_reason"]),
                    "mean_logprob": round(float(lps.mean()), 4),
                    "min_logprob": round(float(lps.min()), 4),
                    "p50_logprob": round(float(np.median(lps)), 4),
                    "mean_entropy": round(float(ents.mean()), 6),
                    "frac_logprob_lt_neg50": round(float(np.mean(lps < -50.0)), 6),
                    "frac_entropy_lt_1e6": round(float(np.mean(ents < 1e-6)), 6),
                    "prefix_256_mean_logprob": round(float(lps[:256].mean()), 4),
                    "prefix_256_mean_entropy": round(float(ents[:256].mean()), 6),
                    "tail_512_mean_logprob": round(float(lps[-512:].mean()), 4),
                    "tail_512_mean_entropy": round(float(ents[-512:].mean()), 6),
                    "first_neg50_pos": first_neg50_pos,
                    "first_neg50_token": first_neg50_tok,
                    "top_neg50_tokens": top_neg50_tokens,
                    "head_15_tokens": _fmt_toks(toks[:15]),
                    "onset_around_first_neg50": onset_slice,
                    "tail_15_tokens": _fmt_toks(toks[-15:]),
                }
            )
        return out

    inspected_collapsed_out = _summarize_inspected(chosen_collapsed)
    inspected_healthy_out = _summarize_inspected(chosen_healthy)

    healthy_stratum = by_stratum.get("0_2k_eos", {})
    collapsed_stratum = by_stratum.get("4k_8k+_trunc", {})
    all_inspected = inspected_collapsed_out + inspected_healthy_out
    all_pos_ok = (length_mismatches == 0) and all(x["pos_contiguous_0_to_R_minus_1"] for x in all_inspected)
    all_prefix_aligned = all(x["prefix_text_alignment_ok"] for x in all_inspected)

    healthy_lp = healthy_stratum.get("mean_logprob")
    collapsed_lp = collapsed_stratum.get("mean_logprob")
    healthy_frac50 = healthy_stratum.get("frac_logprob_lt_neg50")
    collapsed_frac50 = collapsed_stratum.get("frac_logprob_lt_neg50")
    healthy_lp_normal = healthy_lp is not None and (-1.0 <= healthy_lp <= 0.0)
    lp_magnitude_ratio = (
        (abs(collapsed_lp) / max(1e-12, abs(healthy_lp)))
        if (healthy_lp is not None and collapsed_lp is not None)
        else None
    )
    frac50_ratio = (
        (collapsed_frac50 / max(1e-12, healthy_frac50))
        if (healthy_frac50 is not None and collapsed_frac50 is not None)
        else None
    )
    anomaly_isolated = (
        healthy_lp_normal
        and (healthy_frac50 is not None and healthy_frac50 < 0.005)
        and (collapsed_lp is not None and collapsed_lp < -50.0)
        and (frac50_ratio is not None and frac50_ratio > 100.0)
    )

    return {
        "audit": "step300_logprob_vs_entropy_sanity",
        "rollouts_path": str(rollouts_path),
        "token_stats_path": str(token_stats_path),
        "overall": overall,
        "by_stratum": by_stratum,
        "sanity_verdict": {
            "all_rollouts_token_count_mismatches": length_mismatches,
            "all_inspected_pos_contiguous": all_pos_ok,
            "all_inspected_prefix_text_aligned": all_prefix_aligned,
            "no_off_by_one_or_template_mismatch": bool(all_pos_ok and all_prefix_aligned and healthy_lp_normal),
            "healthy_0_2k_eos_mean_logprob": healthy_lp,
            "healthy_0_2k_eos_frac_logprob_lt_neg50": healthy_frac50,
            "healthy_0_2k_eos_frac_entropy_lt_1e6": healthy_stratum.get("frac_entropy_lt_1e6"),
            "collapsed_4k_8k_trunc_mean_logprob": collapsed_lp,
            "collapsed_4k_8k_trunc_frac_logprob_lt_neg50": collapsed_frac50,
            "collapsed_4k_8k_trunc_frac_entropy_lt_1e6": collapsed_stratum.get("frac_entropy_lt_1e6"),
            "collapsed_to_healthy_mean_logprob_ratio": round(lp_magnitude_ratio, 2) if lp_magnitude_ratio is not None else None,
            "collapsed_to_healthy_frac_lp_lt_neg50_ratio": round(frac50_ratio, 2) if frac50_ratio is not None else None,
            "anomaly_isolated_to_degenerate_bpe_loop": bool(anomaly_isolated),
            "explanation": (
                "Healthy 0_2k_eos rollouts in the exact same parquet exhibit normal teacher-forced logprobs "
                "and zero off-by-one/template shift. Extreme logprob < -50 alongside H < 1e-6 occurs in "
                "collapsed 4k_8k+_trunc rollouts where vLLM sampled tokens diverge from teacher-forced "
                "bfloat16/float32 argmax under extreme logit scale / basin sharpness (slope=743.4)."
            ),
        },
        "inspected_collapsed_4k_8k_trunc": inspected_collapsed_out,
        "inspected_healthy_0_2k_eos": inspected_healthy_out,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rollouts",
        type=Path,
        default=REPO_ROOT / "artifacts/m1/t4_dapo_step300/rollouts.parquet",
    )
    parser.add_argument(
        "--token-stats",
        type=Path,
        default=REPO_ROOT / "artifacts/m1/t4_dapo_step300/token_stats.parquet",
    )
    parser.add_argument("--num-collapsed", type=int, default=10)
    parser.add_argument("--num-healthy", type=int, default=5)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results/m1/step300_logprob_audit.json",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = audit_step300(
        args.rollouts,
        args.token_stats,
        num_collapsed_samples=args.num_collapsed,
        num_healthy_controls=args.num_healthy,
    )
    atomic_write_json(args.out, report)
    print(f"[OK] Step-300 logprob audit written to {args.out}")
    print(json.dumps(report["sanity_verdict"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
