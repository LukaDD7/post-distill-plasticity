#!/usr/bin/env python3
"""Job 1B (Iso-Entropy Calibration): Binary search temperature T > 1.0 on a 64-prompt subset.

Tunes temperature on `t4_mopd_step351` (or any target checkpoint) until exact full-vocabulary
mean token entropy matches the `Base` reference within +/-0.01 nat, using PyTorch float32
`Categorical(logits=logits / T).entropy()` (NEVER top-k approximation).

Each temperature probe executes vLLM rollout generation and PyTorch exact full-vocabulary
entropy scoring in separate isolated subprocesses so vLLM's EngineCore fully releases GPU
memory before PyTorch loads the VLM weights (preventing cross-engine VRAM OOM).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

# Ensure the active Python env bin dir (containing ninja for FlashInfer JIT) is on PATH.
_ENV_BIN = str(Path(sys.executable).resolve().parent)
_CUR_PATH = os.environ.get("PATH", "")
if _ENV_BIN not in _CUR_PATH.split(os.pathsep):
    os.environ["PATH"] = f"{_ENV_BIN}{os.pathsep}{_CUR_PATH}" if _CUR_PATH else _ENV_BIN

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp_jobs.common import (
    DEFAULT_CHECKPOINTS_YAML,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    atomic_write_json,
    build_qwen_vl_messages,
    decode_pil_images,
    load_prompt_dataset,
    resolve_checkpoint_path,
    shutdown_vllm_and_exit,
)
from mcp_jobs.job1_rollout_passk import format_vllm_inputs
from mcp_jobs.job2_logprob_entropy import load_vlm_model
from mcp_jobs.prepare_m0_subset import select_stratified_subset


def binary_search_temperature(
    eval_entropy_fn: Callable[[float], float],
    target_entropy: float,
    *,
    tol: float = 0.01,
    t_low: float = 0.5,
    t_init: float = 1.0,
    t_high: float = 2.0,
    max_expand: int = 4,
    max_iters: int = 10,
    t_min: float = 0.1,
) -> dict[str, Any]:
    """Bidirectional monotonic binary search for temperature T matching target_entropy within +/- tol."""
    history: list[dict[str, float]] = []

    def _probe(t_val: float) -> float:
        ent = float(eval_entropy_fn(t_val))
        history.append({"temperature": float(t_val), "mean_entropy": ent, "delta": ent - target_entropy})
        return ent

    lo_bound = float(t_low)
    hi_bound = float(t_high)
    if lo_bound <= 0.0 or hi_bound <= 0.0 or lo_bound > hi_bound:
        raise ValueError(f"Invalid temperature bounds: t_low={lo_bound}, t_high={hi_bound}")

    t_start = min(max(float(t_init), lo_bound), hi_bound)
    ent_start = _probe(t_start)
    best_t, best_ent = t_start, ent_start
    if abs(ent_start - target_entropy) <= tol:
        return {
            "converged": True,
            "search_direction": "none",
            "best_temperature": t_start,
            "best_entropy": ent_start,
            "target_entropy": target_entropy,
            "delta": ent_start - target_entropy,
            "history": history,
        }

    def _update_best(t_val: float, ent_val: float) -> None:
        nonlocal best_t, best_ent
        if abs(ent_val - target_entropy) < abs(best_ent - target_entropy):
            best_t, best_ent = t_val, ent_val

    if ent_start > target_entropy:
        search_direction = "downward"
        hi, ent_hi = t_start, ent_start
        lo = lo_bound if lo_bound < hi else max(float(t_min), hi * 0.5)
        ent_lo = _probe(lo)
        _update_best(lo, ent_lo)
        if abs(ent_lo - target_entropy) <= tol:
            return {
                "converged": True,
                "search_direction": search_direction,
                "best_temperature": lo,
                "best_entropy": ent_lo,
                "target_entropy": target_entropy,
                "delta": ent_lo - target_entropy,
                "history": history,
            }
        expands = 0
        while ent_lo > target_entropy and expands < max_expand and lo > float(t_min) + 1e-9:
            hi, ent_hi = lo, ent_lo
            next_lo = max(float(t_min), lo * 0.5)
            if next_lo >= lo:
                break
            lo = next_lo
            ent_lo = _probe(lo)
            _update_best(lo, ent_lo)
            if abs(ent_lo - target_entropy) <= tol:
                return {
                    "converged": True,
                    "search_direction": search_direction,
                    "best_temperature": lo,
                    "best_entropy": ent_lo,
                    "target_entropy": target_entropy,
                    "delta": ent_lo - target_entropy,
                    "history": history,
                }
            expands += 1
    else:
        search_direction = "upward"
        lo, ent_lo = t_start, ent_start
        hi = hi_bound if hi_bound > lo else lo * 1.5
        ent_hi = _probe(hi)
        _update_best(hi, ent_hi)
        if abs(ent_hi - target_entropy) <= tol:
            return {
                "converged": True,
                "search_direction": search_direction,
                "best_temperature": hi,
                "best_entropy": ent_hi,
                "target_entropy": target_entropy,
                "delta": ent_hi - target_entropy,
                "history": history,
            }
        expands = 0
        while ent_hi < target_entropy and expands < max_expand:
            lo, ent_lo = hi, ent_hi
            hi = hi * 1.5
            ent_hi = _probe(hi)
            _update_best(hi, ent_hi)
            if abs(ent_hi - target_entropy) <= tol:
                return {
                    "converged": True,
                    "search_direction": search_direction,
                    "best_temperature": hi,
                    "best_entropy": ent_hi,
                    "target_entropy": target_entropy,
                    "delta": ent_hi - target_entropy,
                    "history": history,
                }
            expands += 1

    if not (ent_lo <= target_entropy <= ent_hi):
        return {
            "converged": False,
            "search_direction": search_direction,
            "note": (
                f"Could not bracket target_entropy={target_entropy:.5f} within "
                f"[{lo:.4f}, {hi:.4f}] (ent=[{ent_lo:.5f}, {ent_hi:.5f}])."
            ),
            "best_temperature": best_t,
            "best_entropy": best_ent,
            "target_entropy": target_entropy,
            "delta": best_ent - target_entropy,
            "history": history,
        }

    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        ent_mid = _probe(mid)
        _update_best(mid, ent_mid)
        if abs(ent_mid - target_entropy) <= tol:
            return {
                "converged": True,
                "search_direction": search_direction,
                "best_temperature": mid,
                "best_entropy": ent_mid,
                "target_entropy": target_entropy,
                "delta": ent_mid - target_entropy,
                "history": history,
            }
        if ent_mid < target_entropy:
            lo = mid
        else:
            hi = mid

    return {
        "converged": abs(best_ent - target_entropy) <= tol,
        "search_direction": search_direction,
        "best_temperature": best_t,
        "best_entropy": best_ent,
        "target_entropy": target_entropy,
        "delta": best_ent - target_entropy,
        "history": history,
    }


def compute_exact_scaled_entropy_from_hidden(
    resp_hidden: torch.Tensor,
    lm_head: torch.nn.Module,
    temperature: float,
    *,
    chunk_size: int = 256,
) -> tuple[float, int]:
    """Exact float32 full-vocab entropy sum and count under logits / temperature."""
    num_tokens = int(resp_hidden.shape[0])
    inv_t = 1.0 / max(1e-6, float(temperature))
    ent_sum = 0.0
    with torch.inference_mode():
        for start in range(0, num_tokens, chunk_size):
            end = min(num_tokens, start + chunk_size)
            logits_f32 = lm_head(resp_hidden[start:end]).to(torch.float32) * inv_t
            dist = torch.distributions.Categorical(logits=logits_f32)
            ent_sum += float(dist.entropy().sum().item())
    return ent_sum, num_tokens


def _worker_vllm_rollout(
    *,
    ckpt_path: Path,
    subset_parquet: Path,
    out_tokens_json: Path,
    temperature: float,
    n_rollouts: int,
    top_p: float,
    max_new_tokens: int,
    max_model_len: int,
    min_pixels: int,
    max_pixels: int,
    dtype_str: str,
    gpu_memory_utilization: float,
    seed: int,
    trust_remote_code: bool,
) -> None:
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    rows = load_prompt_dataset(subset_parquet, verify_checksums=False)
    mm_kwargs = {"min_pixels": min_pixels, "max_pixels": max_pixels}
    processor = AutoProcessor.from_pretrained(str(ckpt_path), trust_remote_code=trust_remote_code, **mm_kwargs)
    vllm_inputs = format_vllm_inputs(rows, processor)
    max_images = max(1, max((len(r.get("images") or []) for r in rows), default=1))

    llm = LLM(
        model=str(ckpt_path),
        tensor_parallel_size=1,
        dtype=dtype_str,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        limit_mm_per_prompt={"image": max_images},
        mm_processor_kwargs=mm_kwargs,
        seed=seed,
        trust_remote_code=trust_remote_code,
    )
    sp = SamplingParams(
        n=n_rollouts,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        seed=seed,
    )
    outputs = llm.generate(vllm_inputs, sp, use_tqdm=True)
    payload = [
        {
            "sample_id": str(row["sample_id"]),
            "token_id_groups": [list(cand.token_ids) for cand in req.outputs],
        }
        for row, req in zip(rows, outputs)
    ]
    atomic_write_json(out_tokens_json, payload)
    shutdown_vllm_and_exit(llm, grace_seconds=20.0, exit_process=True, exit_code=0)


def _worker_torch_entropy(
    *,
    ckpt_path: Path,
    subset_parquet: Path,
    tokens_json: Path,
    out_metric_json: Path,
    temperature: float,
    min_pixels: int,
    max_pixels: int,
    dtype_str: str,
    chunk_size: int,
    trust_remote_code: bool,
) -> None:
    from transformers import AutoProcessor

    rows = load_prompt_dataset(subset_parquet, verify_checksums=False)
    by_sid = {str(r["sample_id"]): r for r in rows}
    token_entries = json.loads(tokens_json.read_text(encoding="utf-8"))

    mm_kwargs = {"min_pixels": min_pixels, "max_pixels": max_pixels}
    processor = AutoProcessor.from_pretrained(str(ckpt_path), trust_remote_code=trust_remote_code, **mm_kwargs)
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_vlm_model(ckpt_path, dtype_map[dtype_str], device, trust_remote_code)

    total_ent = 0.0
    total_toks = 0
    for entry in token_entries:
        row = by_sid[str(entry["sample_id"])]
        pil_images = decode_pil_images(row.get("images"))
        messages = build_qwen_vl_messages(row["prompt"], num_images=len(pil_images))
        prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_inputs = processor(text=[prompt_text], images=pil_images if pil_images else None, return_tensors="pt")
        prompt_ids = prompt_inputs["input_ids"].to(device)
        prompt_len = int(prompt_ids.shape[1])

        for resp_ids in entry["token_id_groups"]:
            if not resp_ids:
                continue
            resp_len = len(resp_ids)
            resp_tensor = torch.tensor([resp_ids], dtype=torch.long, device=device)
            full_ids = torch.cat([prompt_ids, resp_tensor], dim=1)
            model_kwargs: dict[str, Any] = {
                "input_ids": full_ids,
                "attention_mask": torch.ones_like(full_ids),
                "use_cache": False,
            }
            for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
                if key in prompt_inputs and prompt_inputs[key] is not None:
                    model_kwargs[key] = prompt_inputs[key].to(device)
            if "mm_token_type_ids" in prompt_inputs and prompt_inputs["mm_token_type_ids"] is not None:
                mm_p = prompt_inputs["mm_token_type_ids"].to(device)
                mm_r = torch.zeros((1, resp_len), dtype=mm_p.dtype, device=device)
                model_kwargs["mm_token_type_ids"] = torch.cat([mm_p, mm_r], dim=1)

            with torch.inference_mode():
                backbone_out = model.model(**model_kwargs)
                resp_hidden = backbone_out[0][0, prompt_len - 1 : prompt_len - 1 + resp_len, :]
                ent_s, cnt = compute_exact_scaled_entropy_from_hidden(
                    resp_hidden, model.lm_head, temperature=temperature, chunk_size=chunk_size
                )
                total_ent += ent_s
                total_toks += cnt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if total_toks == 0:
        raise RuntimeError("Zero response tokens observed during entropy calibration.")
    atomic_write_json(
        out_metric_json,
        {
            "temperature": float(temperature),
            "total_tokens": int(total_toks),
            "mean_entropy": float(total_ent / total_toks),
        },
    )


def measure_mean_entropy_isolated(
    *,
    ckpt_path: Path,
    subset_parquet: Path,
    work_dir: Path,
    tag: str,
    temperature: float,
    n_rollouts: int,
    top_p: float,
    max_new_tokens: int,
    max_model_len: int,
    min_pixels: int,
    max_pixels: int,
    dtype_str: str,
    gpu_memory_utilization: float,
    chunk_size: int,
    seed: int,
    trust_remote_code: bool,
) -> float:
    """Run vLLM rollout and PyTorch exact entropy in separate subprocesses for clean VRAM release."""
    work_dir.mkdir(parents=True, exist_ok=True)
    tokens_json = work_dir / f"{tag}_tokens.json"
    metric_json = work_dir / f"{tag}_metric.json"
    if metric_json.is_file():
        cached = json.loads(metric_json.read_text(encoding="utf-8"))
        return float(cached["mean_entropy"])

    base_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--dataset",
        str(subset_parquet),
        "--out",
        str(metric_json),
        "--worker-ckpt",
        str(ckpt_path),
        "--worker-tokens-json",
        str(tokens_json),
        "--worker-temperature",
        str(temperature),
        "--n-rollouts",
        str(n_rollouts),
        "--top-p",
        str(top_p),
        "--max-new-tokens",
        str(max_new_tokens),
        "--max-model-len",
        str(max_model_len),
        "--min-pixels",
        str(min_pixels),
        "--max-pixels",
        str(max_pixels),
        "--dtype",
        dtype_str,
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--chunk-size",
        str(chunk_size),
        "--seed",
        str(seed),
    ]
    if trust_remote_code:
        base_cmd.append("--trust-remote-code")

    if not tokens_json.is_file():
        subprocess.run([*base_cmd, "--worker-stage", "rollout"], check=True)
    subprocess.run([*base_cmd, "--worker-stage", "entropy"], check=True)

    res = json.loads(metric_json.read_text(encoding="utf-8"))
    return float(res["mean_entropy"])


def main() -> int:
    t0 = time.monotonic()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-checkpoint-id", default="t4_mopd_step351")
    parser.add_argument("--base-checkpoint-id", default="qwen3_vl_8b_base")
    parser.add_argument("--base-mean-entropy", type=float, default=None, help="Pre-measured Base mean token entropy (nat) at T=1.0")
    parser.add_argument("--checkpoints-yaml", type=Path, default=DEFAULT_CHECKPOINTS_YAML)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--n-math", type=int, default=32)
    parser.add_argument("--n-comp", type=int, default=32)
    parser.add_argument("--n-rollouts", type=int, default=2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--t-low", type=float, default=0.5)
    parser.add_argument("--t-init", type=float, default=1.0)
    parser.add_argument("--t-high", type=float, default=2.0)
    parser.add_argument("--tol", type=float, default=0.01)
    parser.add_argument("--max-iters", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    # Internal isolated-subprocess worker flags
    parser.add_argument("--worker-stage", choices=["rollout", "entropy"], default=None)
    parser.add_argument("--worker-ckpt", type=Path, default=None)
    parser.add_argument("--worker-tokens-json", type=Path, default=None)
    parser.add_argument("--worker-temperature", type=float, default=1.0)
    args = parser.parse_args()

    if args.worker_stage == "rollout":
        _worker_vllm_rollout(
            ckpt_path=args.worker_ckpt,
            subset_parquet=args.dataset,
            out_tokens_json=args.worker_tokens_json,
            temperature=args.worker_temperature,
            n_rollouts=args.n_rollouts,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            max_model_len=args.max_model_len,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            dtype_str=args.dtype,
            gpu_memory_utilization=args.gpu_memory_utilization,
            seed=args.seed,
            trust_remote_code=args.trust_remote_code,
        )
        return 0

    if args.worker_stage == "entropy":
        _worker_torch_entropy(
            ckpt_path=args.worker_ckpt,
            subset_parquet=args.dataset,
            tokens_json=args.worker_tokens_json,
            out_metric_json=args.out,
            temperature=args.worker_temperature,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            dtype_str=args.dtype,
            chunk_size=args.chunk_size,
            trust_remote_code=args.trust_remote_code,
        )
        return 0

    import pyarrow as pa
    import pyarrow.parquet as pq

    all_rows = load_prompt_dataset(args.dataset, split=args.split)
    subset = select_stratified_subset(all_rows, n_math=args.n_math, n_comp=args.n_comp, seed=args.seed)

    work_dir = args.out.resolve().parent / "iso_calib_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    subset_parquet = work_dir / f"subset_{len(subset)}_s{args.seed}.parquet"
    if not subset_parquet.is_file():
        pq.write_table(pa.Table.from_pylist(subset), subset_parquet)

    target_ckpt = resolve_checkpoint_path(args.target_checkpoint_id, registry_path=args.checkpoints_yaml)

    if args.base_mean_entropy is not None:
        base_ent = float(args.base_mean_entropy)
    else:
        base_ckpt = resolve_checkpoint_path(args.base_checkpoint_id, registry_path=args.checkpoints_yaml)
        print(f"[iso-entropy] Measuring Base ({args.base_checkpoint_id}) reference entropy at T=1.0 on {len(subset)} prompts...", flush=True)
        base_ent = measure_mean_entropy_isolated(
            ckpt_path=base_ckpt,
            subset_parquet=subset_parquet,
            work_dir=work_dir,
            tag=f"base_{args.base_checkpoint_id}_T1.0000",
            temperature=1.0,
            n_rollouts=args.n_rollouts,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            max_model_len=args.max_model_len,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            dtype_str=args.dtype,
            gpu_memory_utilization=args.gpu_memory_utilization,
            chunk_size=args.chunk_size,
            seed=args.seed,
            trust_remote_code=args.trust_remote_code,
        )
        print(f"[iso-entropy] Base reference mean entropy = {base_ent:.5f} nat", flush=True)

    def _eval_target(temp: float) -> float:
        print(f"[iso-entropy] Probing {args.target_checkpoint_id} at T={temp:.4f}...", flush=True)
        ent = measure_mean_entropy_isolated(
            ckpt_path=target_ckpt,
            subset_parquet=subset_parquet,
            work_dir=work_dir,
            tag=f"target_{args.target_checkpoint_id}_T{temp:.4f}",
            temperature=temp,
            n_rollouts=args.n_rollouts,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            max_model_len=args.max_model_len,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            dtype_str=args.dtype,
            gpu_memory_utilization=args.gpu_memory_utilization,
            chunk_size=args.chunk_size,
            seed=args.seed,
            trust_remote_code=args.trust_remote_code,
        )
        print(f"[iso-entropy] T={temp:.4f} -> mean_entropy={ent:.5f} nat (target={base_ent:.5f}, delta={ent - base_ent:+.5f})", flush=True)
        return ent

    res = binary_search_temperature(
        _eval_target,
        target_entropy=base_ent,
        tol=args.tol,
        t_low=args.t_low,
        t_init=args.t_init,
        t_high=args.t_high,
        max_iters=args.max_iters,
    )
    report = {
        "job_type": "iso_entropy_calibration",
        "target_checkpoint_id": args.target_checkpoint_id,
        "base_checkpoint_id": args.base_checkpoint_id,
        "num_prompts": len(subset),
        "n_rollouts": args.n_rollouts,
        "t_low": args.t_low,
        "t_init": args.t_init,
        "t_high": args.t_high,
        "tol_nat": args.tol,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        **res,
    }
    atomic_write_json(args.out, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
