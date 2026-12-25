#!/usr/bin/env python3
"""Job 2 (logprob_entropy): Exact full-vocabulary float32 entropy & chosen-token logprob.

Feeds Probe B (Forking-Token Entropy & Tail Covariance) and Probe C (Suffix-to-Prefix Drift).
Hard Rule: Computes exact full-vocab entropy in PyTorch float32 via
`torch.distributions.Categorical(logits=...).entropy()`, NEVER top-k approximation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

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
    compute_group_advantages,
    decode_pil_images,
    load_prompt_dataset,
    resolve_checkpoint_path,
)


def load_rollout_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Rollouts artifact not found: {path}")
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    raise ValueError(f"Unsupported rollouts format: {path.suffix} (expected .parquet or .jsonl)")


def compute_exact_token_metrics_from_hidden(
    resp_hidden: torch.Tensor,
    lm_head: torch.nn.Module,
    target_ids: torch.Tensor,
    *,  
    chunk_size: int = 256,
) -> tuple[list[float], list[float]]:
    """Compute exact full-vocab float32 entropy and chosen-token logprob in sequence chunks.

    Args:
        resp_hidden: Tensor of shape [R, hidden_size] at positions P-1 .. P+R-2.
        lm_head: Linear projection mapping hidden_size -> vocab_size.
        target_ids: LongTensor of shape [R] containing response token ids.
        chunk_size: Number of response positions materialized in float32 logits at once.
    """
    num_tokens = int(target_ids.shape[0])
    if resp_hidden.shape[0] != num_tokens:
        raise ValueError(
            f"Hidden length ({resp_hidden.shape[0]}) != target_ids length ({num_tokens})"
        )

    logprobs: list[float] = []
    entropies: list[float] = []
    with torch.inference_mode():
        for start in range(0, num_tokens, chunk_size):
            end = min(num_tokens, start + chunk_size)
            logits_f32 = lm_head(resp_hidden[start:end]).to(torch.float32)
            dist = torch.distributions.Categorical(logits=logits_f32)
            chunk_ent = dist.entropy()
            chunk_lp = dist.log_prob(target_ids[start:end])
            entropies.extend(chunk_ent.detach().cpu().tolist())
            logprobs.extend(chunk_lp.detach().cpu().tolist())
    return logprobs, entropies


def compute_exact_token_metrics_from_logits(
    resp_logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,  
    chunk_size: int = 256,
) -> tuple[list[float], list[float]]:
    """Fallback exact float32 entropy & logprob directly from full response logits [R, V]."""
    num_tokens = int(target_ids.shape[0])
    if resp_logits.shape[0] != num_tokens:
        raise ValueError(
            f"Logits length ({resp_logits.shape[0]}) != target_ids length ({num_tokens})"
        )
    logprobs: list[float] = []
    entropies: list[float] = []
    with torch.inference_mode():
        for start in range(0, num_tokens, chunk_size):
            end = min(num_tokens, start + chunk_size)
            logits_f32 = resp_logits[start:end].to(torch.float32)
            dist = torch.distributions.Categorical(logits=logits_f32)
            entropies.extend(dist.entropy().detach().cpu().tolist())
            logprobs.extend(dist.log_prob(target_ids[start:end]).detach().cpu().tolist())
    return logprobs, entropies


def teacher_force_rollout(
    model: Any,
    prompt_inputs: dict[str, torch.Tensor],
    resp_token_ids: list[int],
    *,  
    device: torch.device,
    chunk_size: int = 256,
) -> tuple[list[float], list[float]]:
    """Single teacher-forced forward pass returning exact full-vocab float32 logprobs & entropies."""
    if not resp_token_ids:
        raise ValueError("resp_token_ids must be non-empty.")

    prompt_ids = prompt_inputs["input_ids"].to(device)
    prompt_len = int(prompt_ids.shape[1])
    resp_len = len(resp_token_ids)
    resp_tensor = torch.tensor([resp_token_ids], dtype=torch.long, device=device)

    full_input_ids = torch.cat([prompt_ids, resp_tensor], dim=1)
    full_attention_mask = torch.ones_like(full_input_ids)

    model_kwargs: dict[str, Any] = {
        "input_ids": full_input_ids,
        "attention_mask": full_attention_mask,
        "use_cache": False,
    }
    for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
        if key in prompt_inputs and prompt_inputs[key] is not None:
            model_kwargs[key] = prompt_inputs[key].to(device)

    if "mm_token_type_ids" in prompt_inputs and prompt_inputs["mm_token_type_ids"] is not None:
        mm_prompt = prompt_inputs["mm_token_type_ids"].to(device)
        mm_resp = torch.zeros((1, resp_len), dtype=mm_prompt.dtype, device=device)
        model_kwargs["mm_token_type_ids"] = torch.cat([mm_prompt, mm_resp], dim=1)

    target_ids = resp_tensor[0]
    with torch.inference_mode():
        if hasattr(model, "model") and hasattr(model, "lm_head"):
            backbone_out = model.model(**model_kwargs)
            hidden_states = backbone_out[0]
            resp_hidden = hidden_states[0, prompt_len - 1 : prompt_len - 1 + resp_len, :]
            return compute_exact_token_metrics_from_hidden(
                resp_hidden, model.lm_head, target_ids, chunk_size=chunk_size
            )

        # Generic fallback for CausalLM wrappers without .model / .lm_head split
        outputs = model(**model_kwargs)
        resp_logits = outputs.logits[0, prompt_len - 1 : prompt_len - 1 + resp_len, :]
        return compute_exact_token_metrics_from_logits(
            resp_logits, target_ids, chunk_size=chunk_size
        )


def write_token_stats(out_path: Path, records: list[dict[str, Any]]) -> None:
    if out_path.suffix == ".parquet":
        import pyarrow as pa

        schema = pa.schema(
            [
                ("sample_id", pa.string()),
                ("checkpoint_id", pa.string()),
                ("rollout_idx", pa.int32()),
                ("token_pos", pa.int32()),
                ("token_text", pa.string()),
                ("logprob", pa.float32()),
                ("entropy", pa.float32()),
                ("advantage", pa.float32()),
            ]
        )
        atomic_write_parquet(out_path, records, schema=schema)
    elif out_path.suffix == ".jsonl":
        atomic_write_jsonl(out_path, records)
    else:
        raise ValueError(f"Unsupported output format: {out_path.suffix} (expected .parquet or .jsonl)")


def load_vlm_model(ckpt_path: Path, dtype: torch.dtype, device: torch.device, trust_remote_code: bool) -> Any:
    from transformers import AutoModelForImageTextToText

    load_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "trust_remote_code": trust_remote_code,
    }
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            str(ckpt_path),
            attn_implementation="flash_attention_2",
            **load_kwargs,
        )
    except Exception:
        model = AutoModelForImageTextToText.from_pretrained(
            str(ckpt_path),
            attn_implementation="sdpa",
            **load_kwargs,
        )
    model.to(device)
    model.eval()
    return model


def run_logprob_entropy(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    ckpt_path = resolve_checkpoint_path(
        args.checkpoint_id,
        checkpoint_path=args.checkpoint_path,
        registry_path=args.checkpoints_yaml,
    )
    prompt_rows = load_prompt_dataset(
        args.dataset,
        split=args.split,
        verify_checksums=not args.skip_checksums,
    )
    prompt_by_sid = {str(r["sample_id"]): r for r in prompt_rows}

    all_rollouts = load_rollout_records(args.rollouts)
    selected_rollouts: list[dict[str, Any]] = []
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rollouts:
        by_sample[str(r["sample_id"])].append(r)

    for sid in sorted(by_sample.keys()):
        if sid not in prompt_by_sid:
            raise KeyError(f"Rollout sample_id={sid} not found in dataset {args.dataset}")
        sample_rollouts = sorted(by_sample[sid], key=lambda x: int(x["rollout_idx"]))
        if args.max_rollouts_per_prompt is not None and args.max_rollouts_per_prompt > 0:
            sample_rollouts = sample_rollouts[: args.max_rollouts_per_prompt]
        selected_rollouts.extend(sample_rollouts)

    # Compute prompt-group advantages over the selected n rollouts BEFORE sharding.
    advantages = compute_group_advantages(selected_rollouts)

    sample_ids = sorted({str(r["sample_id"]) for r in selected_rollouts})
    if args.num_shards > 1:
        sample_ids = [
            sid for idx, sid in enumerate(sample_ids) if idx % args.num_shards == args.shard_idx
        ]
    if not sample_ids:
        raise ValueError("Zero samples assigned to this shard.")

    rollouts_by_sid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in selected_rollouts:
        sid = str(r["sample_id"])
        if sid in set(sample_ids):
            rollouts_by_sid[sid].append(r)

    from transformers import AutoProcessor

    mm_kwargs = {"min_pixels": args.min_pixels, "max_pixels": args.max_pixels}
    processor = AutoProcessor.from_pretrained(
        str(ckpt_path),
        trust_remote_code=args.trust_remote_code,
        **mm_kwargs,
    )
    tokenizer = processor.tokenizer
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if args.dtype not in dtype_map:
        raise ValueError(f"Unsupported dtype {args.dtype!r}; choose from {sorted(dtype_map)}")
    model = load_vlm_model(ckpt_path, dtype_map[args.dtype], device, args.trust_remote_code)

    token_text_cache: dict[int, str] = {}
    records: list[dict[str, Any]] = []
    processed_rollouts = 0

    for s_idx, sid in enumerate(sample_ids, start=1):
        p_row = prompt_by_sid[sid]
        pil_images = decode_pil_images(p_row.get("images"))
        messages = build_qwen_vl_messages(p_row["prompt"], num_images=len(pil_images))
        prompt_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_inputs = processor(
            text=[prompt_text],
            images=pil_images if pil_images else None,
            return_tensors="pt",
        )

        for r_row in sorted(rollouts_by_sid[sid], key=lambda x: int(x["rollout_idx"])):
            r_idx = int(r_row["rollout_idx"])
            saved_ids = r_row.get("response_token_ids")
            if saved_ids is not None and len(saved_ids) > 0:
                resp_ids = [int(t) for t in saved_ids]
            else:
                resp_ids = tokenizer.encode(str(r_row["response_text"]), add_special_tokens=False)
            if not resp_ids:
                raise ValueError(f"Empty response tokens for sample_id={sid} rollout_idx={r_idx}")

            logprobs, entropies = teacher_force_rollout(
                model,
                prompt_inputs,
                resp_ids,
                device=device,
                chunk_size=args.chunk_size,
            )
            adv = float(advantages[(sid, r_idx)])
            for pos, (tid, lp, ent) in enumerate(zip(resp_ids, logprobs, entropies)):
                tok_txt = token_text_cache.get(tid)
                if tok_txt is None:
                    tok_txt = tokenizer.decode([tid], skip_special_tokens=False)
                    token_text_cache[tid] = tok_txt
                records.append(
                    {
                        "sample_id": sid,
                        "checkpoint_id": args.checkpoint_id,
                        "rollout_idx": r_idx,
                        "token_pos": pos,
                        "token_text": tok_txt,
                        "logprob": float(lp),
                        "entropy": float(ent),
                        "advantage": adv,
                    }
                )
            processed_rollouts += 1

        if device.type == "cuda":
            torch.cuda.empty_cache()
        if s_idx == 1 or s_idx % 8 == 0 or s_idx == len(sample_ids):
            print(
                f"[logprob_entropy] sample {s_idx}/{len(sample_ids)} "
                f"(rollouts={processed_rollouts}, tokens={len(records)})",
                flush=True,
            )

    write_token_stats(args.out, records)
    elapsed = time.monotonic() - t0
    n_tok = len(records)
    summary = {
        "job_type": "logprob_entropy",
        "checkpoint_id": args.checkpoint_id,
        "checkpoint_path": str(ckpt_path),
        "dataset": str(args.dataset.resolve()),
        "rollouts": str(args.rollouts.resolve()),
        "out": str(args.out.resolve()),
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "num_samples": len(sample_ids),
        "num_rollouts": processed_rollouts,
        "num_tokens": n_tok,
        "mean_entropy": sum(r["entropy"] for r in records) / n_tok,
        "mean_logprob": sum(r["logprob"] for r in records) / n_tok,
        "elapsed_seconds": round(elapsed, 2),
    }
    meta_path = args.out.with_name(args.out.stem + "_meta.json")
    atomic_write_json(meta_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--checkpoints-yaml", type=Path, default=DEFAULT_CHECKPOINTS_YAML)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--skip-checksums", action="store_true")
    parser.add_argument("--rollouts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-rollouts-per-prompt", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not (0 <= args.shard_idx < args.num_shards):
        raise ValueError(f"Invalid shard-idx={args.shard_idx} for num-shards={args.num_shards}")
    run_logprob_entropy(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
