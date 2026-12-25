#!/usr/bin/env python3
"""Parse pruned/retained T4 greedy validation JSONLs (0/100/200/250/300.jsonl) for Probe C.

Provides continuous step-resolution (0 -> 100 -> 200 -> 250 -> 300) length-bucketed format
survival, accuracy, and truncation curves from veRL greedy validation dumps without re-running
DAPO on pruned checkpoints.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp_jobs.common import DEFAULT_CHECKPOINTS_YAML, atomic_write_json, load_yaml
from probes.suffix_drift import length_bucket

STEP_FILE_RE = re.compile(r"^(\d+)\.jsonl$")


def _bool_metric(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val) > 0.5
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes"}
    return False


def _infer_truncated(
    row: dict[str, Any],
    token_count: int,
    *,
    max_new_tokens: int,
) -> bool:
    if "truncated" in row and row["truncated"] is not None:
        return bool(row["truncated"])
    finish_reason = str(row.get("finish_reason") or "").strip().lower()
    if finish_reason == "length":
        return True
    if finish_reason in {"stop", "eos"}:
        return False
    return int(token_count) >= int(max_new_tokens)


def _make_token_counter(tokenizer_path: Path | None) -> tuple[Callable[[list[str]], list[int]], str]:
    if tokenizer_path is not None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)

        def _count_hf(texts: list[str]) -> list[int]:
            enc = tok(texts, add_special_tokens=False)["input_ids"]
            return [len(ids) for ids in enc]

        return _count_hf, f"hf_tokenizer:{tokenizer_path}"

    def _count_approx(texts: list[str]) -> list[int]:
        # Deterministic lightweight approximation when HF tokenizer is unavailable.
        return [max(0, (len(t) + 3) // 4) for t in texts]

    return _count_approx, "char_div4_approx"


def parse_val_jsonl_step(
    jsonl_path: Path,
    *,
    token_counter: Callable[[list[str]], list[int]],
    max_new_tokens: int = 8192,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        raise ValueError(f"Empty validation JSONL file: {jsonl_path}")

    outputs = [str(r.get("output", r.get("response_text", ""))) for r in rows]
    token_counts = token_counter(outputs)

    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    enriched: list[dict[str, Any]] = []

    for row, out_text, n_tok in zip(rows, outputs, token_counts):
        fmt_ok = _bool_metric(row.get("format_ok", row.get("format_valid", False)))
        acc_ok = _bool_metric(row.get("acc", row.get("correct", False)))
        trunc = _infer_truncated(row, n_tok, max_new_tokens=max_new_tokens)
        has_answer_close = "</answer>" in out_text
        has_think_close = "</think>" in out_text
        bucket = length_bucket(n_tok)
        t_flag = "trunc" if trunc else "eos"
        rec = {
            "tokens": int(n_tok),
            "chars": len(out_text),
            "format_valid": fmt_ok,
            "correct": acc_ok,
            "truncated": trunc,
            "has_answer_close": has_answer_close,
            "has_think_close": has_think_close,
            "bucket": bucket,
            "stratum": f"{bucket}_{t_flag}",
        }
        enriched.append(rec)
        by_bucket[bucket].append(rec)
        by_stratum[rec["stratum"]].append(rec)

    n_total = len(enriched)
    eos_rows = [r for r in enriched if not r["truncated"]]
    trunc_rows = [r for r in enriched if r["truncated"]]

    def _summarize_group(items: list[dict[str, Any]]) -> dict[str, Any]:
        cnt = len(items)
        return {
            "count": cnt,
            "fraction": cnt / n_total,
            "format_survival": sum(1 for x in items if x["format_valid"]) / cnt,
            "accuracy": sum(1 for x in items if x["correct"]) / cnt,
            "truncation_rate": sum(1 for x in items if x["truncated"]) / cnt,
            "missing_answer_close_rate": sum(1 for x in items if not x["has_answer_close"]) / cnt,
            "mean_tokens": sum(x["tokens"] for x in items) / cnt,
            "mean_chars": sum(x["chars"] for x in items) / cnt,
        }

    bucket_order = ("0_2k", "2k_4k", "4k_8k+")
    by_length_bucket = {
        b: _summarize_group(by_bucket[b]) for b in bucket_order if b in by_bucket
    }
    format_by_stratum = {
        s: _summarize_group(by_stratum[s]) for s in sorted(by_stratum.keys())
    }

    return {
        "source_file": str(jsonl_path.resolve()),
        "num_samples": n_total,
        "accuracy": sum(1 for r in enriched if r["correct"]) / n_total,
        "format_survival": sum(1 for r in enriched if r["format_valid"]) / n_total,
        "truncation_rate": len(trunc_rows) / n_total,
        "missing_answer_close_rate": sum(1 for r in enriched if not r["has_answer_close"]) / n_total,
        "missing_think_close_rate": sum(1 for r in enriched if not r["has_think_close"]) / n_total,
        "eos_format_survival": (
            sum(1 for r in eos_rows if r["format_valid"]) / len(eos_rows) if eos_rows else None
        ),
        "trunc_format_survival": (
            sum(1 for r in trunc_rows if r["format_valid"]) / len(trunc_rows) if trunc_rows else None
        ),
        "mean_tokens": sum(r["tokens"] for r in enriched) / n_total,
        "max_tokens": max(r["tokens"] for r in enriched),
        "mean_chars": sum(r["chars"] for r in enriched) / n_total,
        "by_length_bucket": by_length_bucket,
        "format_by_stratum": format_by_stratum,
    }


def build_val_jsonl_curve(
    val_dir: Path,
    *,
    steps: list[int] | None = None,
    tokenizer_path: Path | None = None,
    max_new_tokens: int = 8192,
) -> dict[str, Any]:
    val_dir = val_dir.resolve()
    if not val_dir.is_dir():
        raise FileNotFoundError(f"Validation JSONL directory not found: {val_dir}")

    if steps:
        selected_steps = sorted({int(s) for s in steps})
    else:
        discovered: list[int] = []
        for p in val_dir.iterdir():
            if p.is_file():
                m = STEP_FILE_RE.match(p.name)
                if m:
                    discovered.append(int(m.group(1)))
        selected_steps = sorted(discovered)

    if not selected_steps:
        raise FileNotFoundError(f"No <step>.jsonl files found in {val_dir}")

    token_counter, length_unit = _make_token_counter(tokenizer_path)

    step_reports: dict[str, Any] = {}
    trajectory: list[dict[str, Any]] = []
    for step in selected_steps:
        fpath = val_dir / f"{step}.jsonl"
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing requested validation JSONL for step {step}: {fpath}")
        res = parse_val_jsonl_step(fpath, token_counter=token_counter, max_new_tokens=max_new_tokens)
        step_reports[str(step)] = res
        trajectory.append(
            {
                "step": step,
                "num_samples": res["num_samples"],
                "accuracy": res["accuracy"],
                "format_survival": res["format_survival"],
                "truncation_rate": res["truncation_rate"],
                "missing_answer_close_rate": res["missing_answer_close_rate"],
                "eos_format_survival": res["eos_format_survival"],
                "mean_tokens": res["mean_tokens"],
                "share_4k_8k+": res["by_length_bucket"].get("4k_8k+", {}).get("fraction", 0.0),
                "format_survival_4k_8k+": res["by_length_bucket"].get("4k_8k+", {}).get("format_survival"),
            }
        )

    return {
        "probe": "C_val_jsonl_curve",
        "eval_mode": "greedy_val_jsonl",
        "caveat": (
            "Parsed from veRL greedy validation JSONLs (n=1, deterministic). "
            "Use to bridge pruned checkpoints (e.g. steps 200/250) alongside n=8 stochastic Probe C."
        ),
        "val_dir": str(val_dir),
        "length_unit": length_unit,
        "max_new_tokens": int(max_new_tokens),
        "steps_order": selected_steps,
        "trajectory": trajectory,
        "steps": step_reports,
    }


def _default_paths_from_config(checkpoints_yaml: Path) -> tuple[Path | None, Path | None]:
    if not checkpoints_yaml.is_file():
        return None, None
    cfg = load_yaml(checkpoints_yaml)
    val_dir_raw = cfg.get("assets", {}).get("t4_validation_jsonl_dir")
    base_ckpt_raw = cfg.get("checkpoints", {}).get("qwen3_vl_8b_base", {}).get("path")
    val_dir = Path(val_dir_raw) if val_dir_raw else None
    tok_dir = Path(base_ckpt_raw) if base_ckpt_raw and Path(base_ckpt_raw).is_dir() else None
    return val_dir, tok_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-dir", type=Path, default=None)
    parser.add_argument("--checkpoints-yaml", type=Path, default=DEFAULT_CHECKPOINTS_YAML)
    parser.add_argument(
        "--steps",
        default="0,100,200,250,300",
        help="Comma-separated step numbers, or 'all' to discover all <step>.jsonl files.",
    )
    parser.add_argument("--tokenizer", type=Path, default=None, help="Optional HF tokenizer dir for exact token counts.")
    parser.add_argument("--approx-tokens", action="store_true", help="Use fast char/4 approximation without loading HF tokenizer.")
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_val_dir, cfg_tok_dir = _default_paths_from_config(args.checkpoints_yaml)
    val_dir = args.val_dir or cfg_val_dir
    if val_dir is None:
        raise ValueError("--val-dir is required when t4_validation_jsonl_dir is not configured.")

    tokenizer_path = None if args.approx_tokens else (args.tokenizer or cfg_tok_dir)
    steps = None if args.steps.strip().lower() == "all" else [int(x.strip()) for x in args.steps.split(",") if x.strip()]

    report = build_val_jsonl_curve(
        val_dir,
        steps=steps,
        tokenizer_path=tokenizer_path,
        max_new_tokens=args.max_new_tokens,
    )
    atomic_write_json(args.out, report)
    print(f"[OK] Probe C greedy val JSONL curve ({len(report['steps_order'])} steps) written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
