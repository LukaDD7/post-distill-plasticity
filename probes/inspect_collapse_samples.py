#!/usr/bin/env python3
"""Forensic inspection of Probe C collapsed vs. surviving samples across veRL val JSONLs.

Pure-CPU diagnostic script that complements `probes/parse_val_jsonl_curve.py` by:
1. Quantifying text pathology metrics (chars/token, n-gram repetition, character class ratios,
   exact tag schema audit) stratified by length bucket & termination type across steps.
2. Tracking cross-step prompt migration (healthy `0_2k_eos` at Step 0/100 -> collapsed `4k_8k+_eos`
   at Step 200/250/300).
3. Exporting compact, commit-safe excerpts (head/mid/tail + top repeated n-grams) to JSON & Markdown
   so the actual collapsed attractor text can be audited without pushing raw multi-GB JSONLs.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp_jobs.common import DEFAULT_CHECKPOINTS_YAML, atomic_write_json
from probes.parse_val_jsonl_curve import (
    _bool_metric,
    _default_paths_from_config,
    _infer_truncated,
    _make_token_counter,
)
from probes.suffix_drift import length_bucket

TAG_PATTERNS: dict[str, str] = {
    "think_open": "<think>",
    "think_close": "</think>",
    "answer_open": "<answer>",
    "answer_close": "</answer>",
    "boxed": "\\boxed{",
    "im_end": "<|im_end|>",
    "endoftext": "<|endoftext|>",
}

WORD_RE = re.compile(r"\S+")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _text_pathology(text: str, n_tokens: int) -> dict[str, Any]:
    n_chars = len(text)
    words = WORD_RE.findall(text)
    n_words = len(words)

    if n_words >= 4:
        grams = [tuple(words[i : i + 4]) for i in range(n_words - 3)]
        distinct_4gram_ratio = len(set(grams)) / len(grams)
        top_grams = [
            {"ngram": " ".join(g), "count": int(c)}
            for g, c in Counter(grams).most_common(5)
            if c >= 2
        ]
    else:
        distinct_4gram_ratio = 1.0
        top_grams = []

    # Suffix-only repetition (last 25% of words)
    if n_words >= 16:
        tail_words = words[int(n_words * 0.75) :]
        tail_grams = [tuple(tail_words[i : i + 4]) for i in range(len(tail_words) - 3)]
        suffix_distinct_4gram_ratio = len(set(tail_grams)) / max(1, len(tail_grams))
    else:
        suffix_distinct_4gram_ratio = distinct_4gram_ratio

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    max_line_repeat = Counter(lines).most_common(1)[0][1] if lines else 0

    if n_chars > 0:
        non_ascii = sum(1 for ch in text if ord(ch) > 127) / n_chars
        cjk = len(CJK_RE.findall(text)) / n_chars
        whitespace = sum(1 for ch in text if ch.isspace()) / n_chars
        digits = sum(1 for ch in text if ch.isdigit()) / n_chars
        replacement_or_ctrl = (
            sum(1 for ch in text if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\r\t"))
            / n_chars
        )
    else:
        non_ascii = cjk = whitespace = digits = replacement_or_ctrl = 0.0

    tag_counts = {k: text.count(pat) for k, pat in TAG_PATTERNS.items()}

    return {
        "chars": n_chars,
        "tokens": int(n_tokens),
        "chars_per_token": (n_chars / n_tokens) if n_tokens > 0 else 0.0,
        "word_count": n_words,
        "distinct_4gram_ratio": round(distinct_4gram_ratio, 4),
        "suffix_distinct_4gram_ratio": round(suffix_distinct_4gram_ratio, 4),
        "max_line_repeat": int(max_line_repeat),
        "non_ascii_ratio": round(non_ascii, 4),
        "cjk_ratio": round(cjk, 4),
        "whitespace_ratio": round(whitespace, 4),
        "digit_ratio": round(digits, 4),
        "replacement_or_ctrl_ratio": round(replacement_or_ctrl, 6),
        "tag_counts": tag_counts,
        "top_4grams": top_grams,
    }


def _excerpt_text(text: str, *, head: int = 500, mid: int = 500, tail: int = 1000) -> dict[str, str]:
    n = len(text)
    if n <= head + mid + tail:
        return {"full": text}
    mid_start = max(head, (n - mid) // 2)
    return {
        "head": text[:head],
        "mid": text[mid_start : mid_start + mid],
        "tail": text[-tail:],
    }


def _aggregate_pathology(records: list[dict[str, Any]]) -> dict[str, Any]:
    cnt = len(records)
    if cnt == 0:
        return {"count": 0}

    def _mean(key: str) -> float:
        return round(sum(float(r["pathology"][key]) for r in records) / cnt, 4)

    tag_presence = {
        k: round(sum(1 for r in records if r["pathology"]["tag_counts"][k] > 0) / cnt, 4)
        for k in TAG_PATTERNS
    }
    return {
        "count": cnt,
        "mean_tokens": round(sum(r["tokens"] for r in records) / cnt, 2),
        "mean_chars": round(sum(r["chars"] for r in records) / cnt, 2),
        "mean_chars_per_token": _mean("chars_per_token"),
        "mean_distinct_4gram_ratio": _mean("distinct_4gram_ratio"),
        "mean_suffix_distinct_4gram_ratio": _mean("suffix_distinct_4gram_ratio"),
        "mean_max_line_repeat": _mean("max_line_repeat"),
        "mean_non_ascii_ratio": _mean("non_ascii_ratio"),
        "mean_cjk_ratio": _mean("cjk_ratio"),
        "mean_whitespace_ratio": _mean("whitespace_ratio"),
        "mean_replacement_or_ctrl_ratio": round(
            sum(float(r["pathology"]["replacement_or_ctrl_ratio"]) for r in records) / cnt, 6
        ),
        "tag_presence_rate": tag_presence,
    }


def inspect_val_jsonls(
    val_dir: Path,
    *,
    steps: list[int],
    tokenizer_path: Path | None = None,
    max_new_tokens: int = 8192,
    samples_per_group: int = 5,
) -> dict[str, Any]:
    val_dir = val_dir.resolve()
    token_counter, length_unit = _make_token_counter(tokenizer_path)

    step_records: dict[int, list[dict[str, Any]]] = {}
    step_summaries: dict[str, Any] = {}

    for step in steps:
        fpath = val_dir / f"{step}.jsonl"
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing validation JSONL for step {step}: {fpath}")
        raw_rows: list[dict[str, Any]] = []
        with fpath.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    raw_rows.append(json.loads(line))

        outputs = [str(r.get("output", r.get("response_text", ""))) for r in raw_rows]
        token_counts = token_counter(outputs)

        recs: list[dict[str, Any]] = []
        by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for idx, (row, out_text, n_tok) in enumerate(zip(raw_rows, outputs, token_counts)):
            fmt_ok = _bool_metric(row.get("format_ok", row.get("format_valid", False)))
            acc_ok = _bool_metric(row.get("acc", row.get("correct", False)))
            trunc = _infer_truncated(row, n_tok, max_new_tokens=max_new_tokens)
            bucket = length_bucket(n_tok)
            stratum = f"{bucket}_{'trunc' if trunc else 'eos'}"
            path_stats = _text_pathology(out_text, n_tok)
            prompt_preview = str(row.get("input", row.get("prompt", "")))[:240]
            rec = {
                "row_idx": idx,
                "data_source": str(row.get("data_source", row.get("domain", "unknown"))),
                "tokens": int(n_tok),
                "chars": len(out_text),
                "format_valid": fmt_ok,
                "correct": acc_ok,
                "truncated": trunc,
                "finish_reason": row.get("finish_reason"),
                "stratum": stratum,
                "prompt_preview": prompt_preview,
                "output_text": out_text,
                "pathology": path_stats,
            }
            recs.append(rec)
            by_stratum[stratum].append(rec)

        step_records[step] = recs
        step_summaries[str(step)] = {
            "num_samples": len(recs),
            "overall": _aggregate_pathology(recs),
            "by_stratum": {s: _aggregate_pathology(by_stratum[s]) for s in sorted(by_stratum)},
        }

    # Cross-step migration matrix (using row_idx alignment across steps of equal length)
    migration: dict[str, Any] = {}
    if len(steps) >= 2 and len({len(step_records[s]) for s in steps}) == 1:
        n_rows = len(step_records[steps[0]])
        for s_prev, s_next in zip(steps[:-1], steps[1:]):
            trans = Counter(
                f"{step_records[s_prev][i]['stratum']} -> {step_records[s_next][i]['stratum']}"
                for i in range(n_rows)
            )
            migration[f"{s_prev}_to_{s_next}"] = dict(trans.most_common())

    # Select curated casebook samples
    casebook: dict[str, list[dict[str, Any]]] = {}

    def _pack_sample(rec: dict[str, Any], *, step: int) -> dict[str, Any]:
        return {
            "step": step,
            "row_idx": rec["row_idx"],
            "data_source": rec["data_source"],
            "stratum": rec["stratum"],
            "tokens": rec["tokens"],
            "chars": rec["chars"],
            "chars_per_token": round(rec["pathology"]["chars_per_token"], 3),
            "format_valid": rec["format_valid"],
            "correct": rec["correct"],
            "truncated": rec["truncated"],
            "finish_reason": rec["finish_reason"],
            "distinct_4gram_ratio": rec["pathology"]["distinct_4gram_ratio"],
            "suffix_distinct_4gram_ratio": rec["pathology"]["suffix_distinct_4gram_ratio"],
            "max_line_repeat": rec["pathology"]["max_line_repeat"],
            "non_ascii_ratio": rec["pathology"]["non_ascii_ratio"],
            "whitespace_ratio": rec["pathology"]["whitespace_ratio"],
            "tag_counts": rec["pathology"]["tag_counts"],
            "top_4grams": rec["pathology"]["top_4grams"],
            "prompt_preview": rec["prompt_preview"],
            "excerpt": _excerpt_text(rec["output_text"]),
        }

    # 1. Step 0 seed long-suffix cases (prioritize trunc then longest 4k_8k+_eos)
    if 0 in step_records:
        s0_trunc = sorted(
            [r for r in step_records[0] if r["stratum"] == "4k_8k+_trunc"],
            key=lambda x: x["tokens"],
            reverse=True,
        )
        s0_long = sorted(
            [r for r in step_records[0] if r["stratum"] == "4k_8k+_eos"],
            key=lambda x: x["tokens"],
            reverse=True,
        )
        casebook["step0_seed_long_or_trunc"] = [
            _pack_sample(r, step=0) for r in (s0_trunc[:3] + s0_long[: max(0, samples_per_group - min(3, len(s0_trunc)))])
        ]

    # 2. Collapsed 4k_8k+_eos samples at steps 200, 250, 300 (preferring prompts that were healthy 0_2k_eos at step 0)
    s0_healthy_idxs = {r["row_idx"] for r in step_records.get(0, []) if r["stratum"] == "0_2k_eos" and r["correct"]}
    for s in (200, 250, 300):
        if s not in step_records:
            continue
        collapsed = [r for r in step_records[s] if r["stratum"] == "4k_8k+_eos" and not r["format_valid"]]
        migrated = [r for r in collapsed if r["row_idx"] in s0_healthy_idxs]
        pool = migrated if len(migrated) >= samples_per_group else collapsed
        # Pick spread across chars_per_token (highest, median, lowest distinct_4gram)
        pool_sorted = sorted(pool, key=lambda x: x["pathology"]["chars_per_token"], reverse=True)
        chosen: list[dict[str, Any]] = []
        if pool_sorted:
            idxs = sorted({0, len(pool_sorted) // 4, len(pool_sorted) // 2, (3 * len(pool_sorted)) // 4, len(pool_sorted) - 1})
            for i in idxs[:samples_per_group]:
                chosen.append(_pack_sample(pool_sorted[i], step=s))
        casebook[f"step{s}_collapsed_4k_8k_eos"] = chosen

    # 3. Surviving healthy 0_2k_eos control samples at step 300
    if 300 in step_records:
        survivors = [r for r in step_records[300] if r["stratum"] == "0_2k_eos" and r["correct"] and r["format_valid"]]
        casebook["step300_surviving_0_2k_eos_control"] = [
            _pack_sample(r, step=300) for r in survivors[:3]
        ]

    return {
        "probe": "C_collapse_forensics",
        "val_dir": str(val_dir),
        "length_unit": length_unit,
        "steps_order": steps,
        "step_summaries": step_summaries,
        "migration_matrix": migration,
        "casebook": casebook,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Probe C Collapse Forensics Casebook",
        "",
        f"- **Source dir**: `{report['val_dir']}`",
        f"- **Length unit**: `{report['length_unit']}`",
        f"- **Steps**: `{report['steps_order']}`",
        "",
        "## Pathology Summary by Step & Stratum",
        "",
        "| Step | Stratum | Count | Mean Tok | Chars/Tok | Distinct-4g (Suffix) | MaxLineRep | NonASCII | `</think>` | `</answer>` |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for step in report["steps_order"]:
        s_data = report["step_summaries"][str(step)]
        for stratum, st in s_data["by_stratum"].items():
            tp = st["tag_presence_rate"]
            lines.append(
                f"| {step} | `{stratum}` | {st['count']} | {st['mean_tokens']:.1f} | "
                f"{st['mean_chars_per_token']:.2f} | {st['mean_distinct_4gram_ratio']:.3f} "
                f"({st['mean_suffix_distinct_4gram_ratio']:.3f}) | {st['mean_max_line_repeat']:.1f} | "
                f"{st['mean_non_ascii_ratio']:.3f} | {tp['think_close']:.2f} | {tp['answer_close']:.2f} |"
            )

    if report.get("migration_matrix"):
        lines.extend(["", "## Cross-Step Stratum Migration (Top Transitions)", ""])
        for trans_key, counts in report["migration_matrix"].items():
            lines.append(f"### `{trans_key}`")
            for k, v in list(counts.items())[:8]:
                lines.append(f"- `{k}`: {v}")
            lines.append("")

    lines.extend(["## Curated Excerpts", ""])
    for group_name, samples in report["casebook"].items():
        lines.append(f"### {group_name} ({len(samples)} samples)")
        lines.append("")
        for s in samples:
            lines.append(
                f"**Step {s['step']} | row={s['row_idx']} | `{s['stratum']}` | src=`{s['data_source']}` | "
                f"tok={s['tokens']} | chars/tok={s['chars_per_token']} | "
                f"d4g={s['distinct_4gram_ratio']} (suf={s['suffix_distinct_4gram_ratio']}) | "
                f"maxRep={s['max_line_repeat']} | tags={s['tag_counts']}**"
            )
            if s["top_4grams"]:
                top_str = ", ".join(f"`{g['ngram']}` (x{g['count']})" for g in s["top_4grams"][:3])
                lines.append(f"- Top 4-grams: {top_str}")
            ex = s["excerpt"]
            if "full" in ex:
                lines.extend(["```text", ex["full"], "```", ""])
            else:
                lines.extend(
                    [
                        "**[HEAD]**",
                        "```text",
                        ex["head"],
                        "```",
                        "**[MID]**",
                        "```text",
                        ex["mid"],
                        "```",
                        "**[TAIL]**",
                        "```text",
                        ex["tail"],
                        "```",
                        "",
                    ]
                )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-dir", type=Path, default=None)
    parser.add_argument("--checkpoints-yaml", type=Path, default=DEFAULT_CHECKPOINTS_YAML)
    parser.add_argument("--steps", default="0,100,200,250,300")
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--approx-tokens", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--samples-per-group", type=int, default=5)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--out-md", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_val_dir, cfg_tok_dir = _default_paths_from_config(args.checkpoints_yaml)
    val_dir = args.val_dir or cfg_val_dir
    if val_dir is None:
        raise ValueError("--val-dir is required when t4_validation_jsonl_dir is not configured.")

    tokenizer_path = None if args.approx_tokens else (args.tokenizer or cfg_tok_dir)
    steps = [int(x.strip()) for x in args.steps.split(",") if x.strip()]

    report = inspect_val_jsonls(
        val_dir,
        steps=steps,
        tokenizer_path=tokenizer_path,
        max_new_tokens=args.max_new_tokens,
        samples_per_group=args.samples_per_group,
    )
    atomic_write_json(args.out_json, report)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"[OK] Probe C collapse forensics written to {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
