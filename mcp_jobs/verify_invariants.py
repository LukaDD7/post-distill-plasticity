#!/usr/bin/env python3
"""Non-degeneracy invariant gate for GPU MCP job artifacts.

Run after every GPU job (and every 16-sample dry-run) before accepting results
into downstream analysis or launching subsequent training stages.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


REQUIRED_ROLLOUT_COLS = {
    "sample_id",
    "domain",
    "checkpoint_id",
    "rollout_idx",
    "response_text",
    "response_tokens",
    "truncated",
    "format_valid",
    "correct",
}

REQUIRED_TOKEN_COLS = {
    "sample_id",
    "checkpoint_id",
    "rollout_idx",
    "token_pos",
    "logprob",
    "entropy",
}

ALLOWED_DOMAINS = {"math", "comp", "perception", "table", "if", "ood_sci"}


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found: {path}")
    if path.suffix == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at line {line_no}: {exc}") from exc
        return records
    if path.suffix == ".parquet":
        import pandas as pd

        df = pd.read_parquet(path)
        return df.to_dict(orient="records")
    raise ValueError(f"Unsupported artifact format: {path.suffix} (expected .jsonl or .parquet)")


def check_rollouts(records: list[dict[str, Any]], expected_n: int | None) -> list[str]:
    errors: list[str] = []
    if not records:
        return ["Empty rollout artifact: 0 records."]

    missing = REQUIRED_ROLLOUT_COLS - set(records[0].keys())
    if missing:
        errors.append(f"Missing required rollout columns: {sorted(missing)}")
        return errors

    counts_by_sample: dict[str, int] = {}
    for idx, row in enumerate(records):
        sid = str(row["sample_id"])
        counts_by_sample[sid] = counts_by_sample.get(sid, 0) + 1
        if row["domain"] not in ALLOWED_DOMAINS:
            errors.append(f"Row {idx}: invalid domain {row['domain']!r}")
        if not isinstance(row["response_tokens"], (int, float)) or row["response_tokens"] < 1:
            errors.append(f"Row {idx}: invalid response_tokens={row['response_tokens']!r}")
        if not isinstance(row["response_text"], str) or not row["response_text"].strip():
            errors.append(f"Row {idx}: empty response_text")
        if len(errors) >= 20:
            break

    if expected_n is not None:
        bad = {k: v for k, v in counts_by_sample.items() if v != expected_n}
        if bad:
            sample_preview = list(bad.items())[:5]
            errors.append(
                f"{len(bad)} samples do not match expected_n={expected_n}: {sample_preview}"
            )
    return errors


def check_token_stats(records: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    if not records:
        return ["Empty token_stats artifact: 0 records."]

    missing = REQUIRED_TOKEN_COLS - set(records[0].keys())
    if missing:
        errors.append(f"Missing required token_stats columns: {sorted(missing)}")
        return errors

    entropies: list[float] = []
    for idx, row in enumerate(records):
        lp = row["logprob"]
        ent = row["entropy"]
        if lp is None or not math.isfinite(lp) or lp > 1e-5:
            errors.append(f"Row {idx}: invalid logprob={lp!r}")
        if ent is None or not math.isfinite(ent) or ent < -1e-6:
            errors.append(f"Row {idx}: invalid entropy={ent!r}")
        else:
            entropies.append(float(ent))
        if len(errors) >= 20:
            break

    if len(entropies) >= 16:
        mean_e = sum(entropies) / len(entropies)
        var_e = sum((e - mean_e) ** 2 for e in entropies) / len(entropies)
        if math.sqrt(var_e) < 1e-6:
            errors.append(
                f"Degenerate constant entropy detected (std={math.sqrt(var_e):.2e}); "
                "check for silent fallback or dummy values."
            )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify non-degeneracy invariants for MCP GPU artifacts.")
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--kind", required=True, choices=["rollouts", "token_stats"])
    parser.add_argument("--expected-n", type=int, default=None)
    args = parser.parse_args()

    try:
        records = load_records(args.artifact)
    except Exception as exc:
        print(f"[FAIL] Could not load artifact: {exc}", file=sys.stderr)
        return 1

    errors = (
        check_rollouts(records, args.expected_n)
        if args.kind == "rollouts"
        else check_token_stats(records)
    )
    if errors:
        print(f"[FAIL] Invariant check failed for {args.artifact} ({len(errors)} issue(s)):")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(f"[PASS] {args.artifact} passed all {args.kind} invariants ({len(records)} rows).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
