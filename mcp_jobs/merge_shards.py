#!/usr/bin/env python3
"""Merge multi-GPU sharded rollout or token_stats parquet/jsonl files and verify invariants."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp_jobs.common import atomic_write_json, atomic_write_jsonl
from mcp_jobs.verify_invariants import (
    ALLOWED_DOMAINS,
    REQUIRED_ROLLOUT_COLS,
    REQUIRED_TOKEN_COLS,
    check_rollouts,
    check_token_stats,
    load_records,
)


def _merge_parquet_fast(
    inputs: list[Path],
    out_path: Path,
    *,
    kind: str,
    expected_n: int | None = None,
) -> dict[str, Any]:
    """Vectorized PyArrow merge + invariant checks (scales cleanly to 10M+ token rows)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    tables = [pq.read_table(p) for p in inputs]
    table = pa.concat_tables(tables, promote_options="default")
    if table.num_rows == 0:
        raise ValueError(f"Merged {kind} parquet is empty (0 rows).")

    cols = set(table.column_names)
    if kind == "rollouts":
        missing = REQUIRED_ROLLOUT_COLS - cols
        if missing:
            raise ValueError(f"Missing required rollout columns: {sorted(missing)}")
        table = table.sort_by([("sample_id", "ascending"), ("rollout_idx", "ascending")])

        # Check uniqueness of (sample_id, rollout_idx) and counts per sample
        sids = table["sample_id"].to_pylist()
        ridxs = table["rollout_idx"].to_pylist()
        doms = table["domain"].to_pylist()
        toks = table["response_tokens"].to_pylist()
        texts = table["response_text"].to_pylist()
        seen: set[tuple[str, int]] = set()
        counts: dict[str, int] = {}
        for idx, (sid, ridx, dom, tok, txt) in enumerate(zip(sids, ridxs, doms, toks, texts)):
            key = (str(sid), int(ridx))
            if key in seen:
                raise ValueError(f"Duplicate rollout key across shards: {key}")
            seen.add(key)
            counts[str(sid)] = counts.get(str(sid), 0) + 1
            if dom not in ALLOWED_DOMAINS:
                raise ValueError(f"Row {idx}: invalid domain {dom!r}")
            if tok is None or tok < 1:
                raise ValueError(f"Row {idx}: invalid response_tokens={tok!r}")
            if not isinstance(txt, str) or not txt.strip():
                raise ValueError(f"Row {idx}: empty response_text")
        if expected_n is not None:
            bad = {k: v for k, v in counts.items() if v != expected_n}
            if bad:
                raise ValueError(f"{len(bad)} samples do not match expected_n={expected_n}: {list(bad.items())[:5]}")
        num_samples = len(counts)
    elif kind == "token_stats":
        missing = REQUIRED_TOKEN_COLS - cols
        if missing:
            raise ValueError(f"Missing required token_stats columns: {sorted(missing)}")
        table = table.sort_by(
            [("sample_id", "ascending"), ("rollout_idx", "ascending"), ("token_pos", "ascending")]
        )
        lp = table["logprob"].cast(pa.float64())
        ent = table["entropy"].cast(pa.float64())
        if pc.any(pc.is_null(lp)).as_py() or pc.any(pc.invert(pc.is_finite(lp))).as_py():
            raise ValueError("Merged token_stats contains null or non-finite logprob.")
        if pc.max(lp).as_py() > 1e-5:
            raise ValueError(f"Merged token_stats has invalid max logprob={pc.max(lp).as_py()}")
        if pc.any(pc.is_null(ent)).as_py() or pc.any(pc.invert(pc.is_finite(ent))).as_py():
            raise ValueError("Merged token_stats contains null or non-finite entropy.")
        if pc.min(ent).as_py() < -1e-6:
            raise ValueError(f"Merged token_stats has invalid min entropy={pc.min(ent).as_py()}")
        if table.num_rows >= 16:
            std_e = float(pc.stddev(ent).as_py() or 0.0)
            if not math.isfinite(std_e) or std_e < 1e-6:
                raise ValueError(f"Degenerate constant entropy detected (std={std_e:.2e}).")
        # Verify no overlapping sample_ids across input shards (disjoint sharding invariant)
        seen_sids: set[str] = set()
        for p, t in zip(inputs, tables):
            shard_sids = set(pc.unique(t["sample_id"]).to_pylist())
            overlap = seen_sids & shard_sids
            if overlap:
                raise ValueError(f"Overlapping sample_ids across token_stats shards ({p}): {sorted(overlap)[:5]}")
            seen_sids.update(shard_sids)
        num_samples = len(seen_sids)
    else:
        raise ValueError(f"Unsupported kind={kind!r}; expected 'rollouts' or 'token_stats'")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, out_path)

    summary = {
        "kind": kind,
        "num_shards": len(inputs),
        "inputs": [str(p.resolve()) for p in inputs],
        "out": str(out_path.resolve()),
        "num_rows": int(table.num_rows),
        "num_samples": int(num_samples),
    }
    atomic_write_json(out_path.with_name(out_path.stem + "_merge_meta.json"), summary)
    return summary


def merge_shard_files(
    inputs: list[Path],
    out_path: Path,
    *,
    kind: str,
    expected_n: int | None = None,
) -> dict[str, Any]:
    if not inputs:
        raise ValueError("No input shard files provided.")

    if out_path.suffix == ".parquet" and all(p.suffix == ".parquet" for p in inputs):
        return _merge_parquet_fast(inputs, out_path, kind=kind, expected_n=expected_n)

    merged: list[dict[str, Any]] = []
    for path in inputs:
        merged.extend(load_records(path))

    if kind == "rollouts":
        merged.sort(key=lambda r: (str(r["sample_id"]), int(r["rollout_idx"])))
        seen: set[tuple[str, int]] = set()
        for r in merged:
            key = (str(r["sample_id"]), int(r["rollout_idx"]))
            if key in seen:
                raise ValueError(f"Duplicate rollout key across shards: {key}")
            seen.add(key)
        errors = check_rollouts(merged, expected_n=expected_n)
    elif kind == "token_stats":
        merged.sort(key=lambda r: (str(r["sample_id"]), int(r["rollout_idx"]), int(r["token_pos"])))
        seen_ts: set[tuple[str, int, int]] = set()
        for r in merged:
            key_ts = (str(r["sample_id"]), int(r["rollout_idx"]), int(r["token_pos"]))
            if key_ts in seen_ts:
                raise ValueError(f"Duplicate token_stats key across shards: {key_ts}")
            seen_ts.add(key_ts)
        errors = check_token_stats(merged)
    else:
        raise ValueError(f"Unsupported kind={kind!r}; expected 'rollouts' or 'token_stats'")

    if errors:
        raise ValueError(f"Merged {kind} failed invariants: {errors[:5]}")

    if out_path.suffix == ".parquet":
        if kind == "rollouts":
            from mcp_jobs.job1_rollout_passk import write_rollouts

            write_rollouts(out_path, merged)
        else:
            from mcp_jobs.job2_logprob_entropy import write_token_stats

            write_token_stats(out_path, merged)
    elif out_path.suffix == ".jsonl":
        atomic_write_jsonl(out_path, merged)
    else:
        raise ValueError(f"Unsupported output suffix: {out_path.suffix}")

    summary = {
        "kind": kind,
        "num_shards": len(inputs),
        "inputs": [str(p.resolve()) for p in inputs],
        "out": str(out_path.resolve()),
        "num_rows": len(merged),
        "num_samples": len({str(r["sample_id"]) for r in merged}),
    }
    atomic_write_json(out_path.with_name(out_path.stem + "_merge_meta.json"), summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--kind", required=True, choices=["rollouts", "token_stats"])
    parser.add_argument("--expected-n", type=int, default=None)
    args = parser.parse_args()

    summary = merge_shard_files(
        args.inputs,
        args.out,
        kind=args.kind,
        expected_n=args.expected_n,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
