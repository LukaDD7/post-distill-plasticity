#!/usr/bin/env python3
"""Job 1 (rollout_passk): vLLM rollout generation + exact T4 binary verification.

Feeds Probe A (Support Coverage Matrix) and Probe C (Suffix-to-Prefix Drift).
Supports M0 16-prompt dry-run (1 GPU, n=8) and M1 600-prompt full runs (n=8 or n=64,
optional multi-GPU data-parallel sharding via --shard-idx / --num-shards).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Must be set before vLLM spawns EngineCore workers to avoid CUDA fork RuntimeError.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

# Ensure the active Python env bin dir (containing ninja for FlashInfer JIT) is on PATH.
_ENV_BIN = str(Path(sys.executable).resolve().parent)
_CUR_PATH = os.environ.get("PATH", "")
if _ENV_BIN not in _CUR_PATH.split(os.pathsep):
    os.environ["PATH"] = f"{_ENV_BIN}{os.pathsep}{_CUR_PATH}" if _CUR_PATH else _ENV_BIN

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp_jobs.common import (
    DEFAULT_CHECKPOINTS_YAML,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_parquet,
    build_qwen_vl_messages,
    decode_pil_images,
    load_prompt_dataset,
    load_t4_compute_score,
    resolve_checkpoint_path,
    shutdown_vllm_and_exit,
)


def format_vllm_inputs(
    rows: list[dict[str, Any]],
    processor: Any,
) -> list[dict[str, Any]]:
    """Convert T4 dataset rows into vLLM multimodal TextPrompt dicts."""
    vllm_inputs: list[dict[str, Any]] = []
    for row in rows:
        pil_images = decode_pil_images(row.get("images"))
        messages = build_qwen_vl_messages(row["prompt"], num_images=len(pil_images))
        prompt_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        item: dict[str, Any] = {"prompt": prompt_text}
        if pil_images:
            item["multi_modal_data"] = {
                "image": pil_images[0] if len(pil_images) == 1 else pil_images
            }
        vllm_inputs.append(item)
    return vllm_inputs


def score_single_rollout(
    compute_score: Any,
    row: dict[str, Any],
    raw_text: str,
) -> tuple[bool, bool]:
    """Grade a rollout using exact HW-SFT-RL-Eval t4_reward.compute_score."""
    ground_truth = str((row.get("reward_model") or {}).get("ground_truth") or "")
    extra_info = row.get("extra_info") or {}
    data_source = str(row.get("data_source") or f"t4_{row['domain']}")
    res = compute_score(data_source, raw_text, ground_truth, extra_info=extra_info)
    format_valid = bool(res.get("format_ok", 0.0) >= 0.5)
    correct = bool(res.get("acc", res.get("score", 0.0)) >= 0.5)
    return format_valid, correct


def build_rollout_record(
    *,  
    row: dict[str, Any],
    checkpoint_id: str,
    rollout_idx: int,
    raw_text: str,
    token_ids: list[int],
    finish_reason: str | None,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    tokenizer: Any,
    compute_score: Any,
) -> dict[str, Any]:
    """Build one rollout record satisfying verify_invariants.py and Job 2 exact token IDs."""
    format_valid, correct = score_single_rollout(compute_score, row, raw_text)

    clean_ids = [int(t) for t in token_ids]
    if not clean_ids:
        raise ValueError(
            f"Empty token_ids for sample_id={row['sample_id']} rollout_idx={rollout_idx}"
        )

    # Preserve exact non-empty text for verify_invariants; keep grading strictly on raw_text.
    response_text = raw_text
    if not response_text.strip():
        decoded = tokenizer.decode(clean_ids, skip_special_tokens=False)
        response_text = decoded if decoded.strip() else "<eos>"

    truncated = bool(finish_reason == "length") or (
        finish_reason is None and len(clean_ids) >= max_new_tokens
    )
    return {
        "sample_id": str(row["sample_id"]),
        "domain": str(row["domain"]),
        "checkpoint_id": str(checkpoint_id),
        "rollout_idx": int(rollout_idx),
        "response_text": response_text,
        "response_tokens": int(len(clean_ids)),
        "truncated": bool(truncated),
        "format_valid": bool(format_valid),
        "correct": bool(correct),
        "response_token_ids": clean_ids,
        "finish_reason": str(finish_reason or "unknown"),
        "temperature": float(temperature),
        "top_p": float(top_p),
    }


def write_rollouts(out_path: Path, records: list[dict[str, Any]]) -> None:
    if out_path.suffix == ".parquet":
        import pyarrow as pa

        schema = pa.schema(
            [
                ("sample_id", pa.string()),
                ("domain", pa.string()),
                ("checkpoint_id", pa.string()),
                ("rollout_idx", pa.int32()),
                ("response_text", pa.string()),
                ("response_tokens", pa.int32()),
                ("truncated", pa.bool_()),
                ("format_valid", pa.bool_()),
                ("correct", pa.bool_()),
                ("response_token_ids", pa.list_(pa.int32())),
                ("finish_reason", pa.string()),
                ("temperature", pa.float32()),
                ("top_p", pa.float32()),
            ]
        )
        atomic_write_parquet(out_path, records, schema=schema)
    elif out_path.suffix == ".jsonl":
        atomic_write_jsonl(out_path, records)
    else:
        raise ValueError(f"Unsupported output format: {out_path.suffix} (expected .parquet or .jsonl)")


def run_rollout_passk(args: argparse.Namespace, *, exit_after_vllm: bool = False) -> dict[str, Any]:
    t0 = time.monotonic()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    ckpt_path = resolve_checkpoint_path(
        args.checkpoint_id,
        checkpoint_path=args.checkpoint_path,
        registry_path=args.checkpoints_yaml,
    )
    compute_score = load_t4_compute_score(
        hw_eval_src=args.hw_eval_src,
        registry_path=args.checkpoints_yaml,
    )
    rows = load_prompt_dataset(
        args.dataset,
        split=args.split,
        verify_checksums=not args.skip_checksums,
    )
    if args.max_samples is not None and args.max_samples > 0:
        rows = rows[: args.max_samples]
    if args.num_shards > 1:
        rows = [r for idx, r in enumerate(rows) if idx % args.num_shards == args.shard_idx]
    if not rows:
        raise ValueError("Zero prompts selected after filtering/sharding.")

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    mm_kwargs = {"min_pixels": args.min_pixels, "max_pixels": args.max_pixels}
    processor = AutoProcessor.from_pretrained(
        str(ckpt_path),
        trust_remote_code=args.trust_remote_code,
        **mm_kwargs,
    )
    tokenizer = processor.tokenizer
    vllm_inputs = format_vllm_inputs(rows, processor)
    max_images = max((len(r.get("images") or []) for r in rows), default=1)
    limit_images = max(1, max_images)

    llm = LLM(
        model=str(ckpt_path),
        tensor_parallel_size=args.tensor_parallel_size,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        limit_mm_per_prompt={"image": limit_images},
        mm_processor_kwargs=mm_kwargs,
        seed=args.seed,
        trust_remote_code=args.trust_remote_code,
        enforce_eager=args.enforce_eager,
    )

    sampling_params = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )

    outputs = llm.generate(vllm_inputs, sampling_params, use_tqdm=True)
    if len(outputs) != len(rows):
        raise RuntimeError(f"Expected {len(rows)} vLLM RequestOutputs, got {len(outputs)}")

    records: list[dict[str, Any]] = []
    for row, req_out in zip(rows, outputs):
        if len(req_out.outputs) != args.n:
            raise RuntimeError(
                f"Sample {row['sample_id']} returned {len(req_out.outputs)} rollouts != expected n={args.n}"
            )
        for rollout_idx, cand in enumerate(req_out.outputs):
            records.append(
                build_rollout_record(
                    row=row,
                    checkpoint_id=args.checkpoint_id,
                    rollout_idx=rollout_idx,
                    raw_text=cand.text,
                    token_ids=list(cand.token_ids),
                    finish_reason=cand.finish_reason,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    tokenizer=tokenizer,
                    compute_score=compute_score,
                )
            )

    write_rollouts(args.out, records)
    elapsed = time.monotonic() - t0

    n_total = len(records)
    summary = {
        "job_type": "rollout_passk",
        "checkpoint_id": args.checkpoint_id,
        "checkpoint_path": str(ckpt_path),
        "dataset": str(args.dataset.resolve()),
        "out": str(args.out.resolve()),
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "num_prompts": len(rows),
        "n": args.n,
        "num_rollouts": n_total,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "mean_response_tokens": sum(r["response_tokens"] for r in records) / n_total,
        "truncation_rate": sum(1 for r in records if r["truncated"]) / n_total,
        "format_valid_rate": sum(1 for r in records if r["format_valid"]) / n_total,
        "accuracy": sum(1 for r in records if r["correct"]) / n_total,
        "elapsed_seconds": round(elapsed, 2),
    }
    meta_path = args.out.with_name(args.out.stem + "_meta.json")
    atomic_write_json(meta_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if exit_after_vllm:
        shutdown_vllm_and_exit(llm, grace_seconds=20.0, exit_process=True, exit_code=0)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--checkpoints-yaml", type=Path, default=DEFAULT_CHECKPOINTS_YAML)
    parser.add_argument("--hw-eval-src", type=Path, default=None)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--skip-checksums", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not (0 <= args.shard_idx < args.num_shards):
        raise ValueError(f"Invalid shard-idx={args.shard_idx} for num-shards={args.num_shards}")
    run_rollout_passk(args, exit_after_vllm=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
