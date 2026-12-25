#!/usr/bin/env python3
"""Job 4 (grad_geometry): Cross-domain gradient alignment & filter-wise basin sharpness.

Feeds Probe D (probes/domain_geometry.py).
Strictly zero optimizer mutation:
  - Samples two disjoint mini-batches (B=64 prompts each, fixed seeds) per domain (math, comp).
  - Computes per-module flattened gradients separately for 4 module groups:
      1. vision_projector
      2. early_attn (language layers 0..7 self_attn)
      3. late_mlp (last 8 language layers mlp)
      4. lm_head
  - Exports within-domain self-cosine Gamma_{d,d}^{self}, cross-domain cosine Gamma_{d,d'},
    and total response token counts per domain.
  - Computes Filter-Wise Relative-Norm Basin Sharpness for rho in {0.005, 0.01, 0.02} with
    K=8 random Gaussian perturbations normalized per layer (||eps_l||_2 = rho * ||theta_l||_2),
    restoring exact original weights after every draw.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp_jobs.common import (
    DEFAULT_CHECKPOINTS_YAML,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    atomic_write_json,
    build_qwen_vl_messages,
    compute_group_advantages,
    decode_pil_images,
    load_prompt_dataset,
    resolve_checkpoint_path,
)
from mcp_jobs.job2_logprob_entropy import load_rollout_records, load_vlm_model

MODULE_GROUPS = ("vision_projector", "early_attn", "late_mlp", "lm_head")

LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:language_model\.)?layers\.(\d+)\.")


def infer_num_language_layers(model: torch.nn.Module) -> int:
    """Infer transformer layer count from model config or named parameters."""
    cfg = getattr(model, "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", cfg)
        num_layers = getattr(text_cfg, "num_hidden_layers", None)
        if isinstance(num_layers, int) and num_layers > 0:
            return num_layers

    max_idx = -1
    for name, _ in model.named_parameters():
        m = LAYER_INDEX_RE.search(name)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    if max_idx >= 0:
        return max_idx + 1
    raise ValueError("Could not infer num_hidden_layers from model config or parameter names.")


def classify_param_group(param_name: str, num_layers: int) -> str | None:
    """Map a parameter name to one of the 4 spec module groups, or None if outside scope."""
    if param_name == "lm_head.weight" or param_name.startswith("lm_head."):
        return "lm_head"

    if (
        ".visual.merger." in param_name
        or ".visual.deepstack_merger_list." in param_name
        or "multi_modal_projector" in param_name
        or "mm_projector" in param_name
        or "vision_projector" in param_name
        or param_name.startswith("visual.merger.")
        or param_name.startswith("visual.deepstack_merger_list.")
    ):
        return "vision_projector"

    m = LAYER_INDEX_RE.search(param_name)
    if m:
        layer_idx = int(m.group(1))
        early_end = min(8, num_layers)
        late_start = max(0, num_layers - 8)
        if 0 <= layer_idx < early_end and ".self_attn." in param_name:
            return "early_attn"
        if layer_idx >= late_start and ".mlp." in param_name:
            return "late_mlp"

    return None


def build_module_param_groups(model: torch.nn.Module) -> dict[str, list[tuple[str, torch.nn.Parameter]]]:
    """Partition model parameters into the 4 target module groups."""
    num_layers = infer_num_language_layers(model)
    groups: dict[str, list[tuple[str, torch.nn.Parameter]]] = {g: [] for g in MODULE_GROUPS}
    for name, param in model.named_parameters():
        grp = classify_param_group(name, num_layers)
        if grp is not None:
            groups[grp].append((name, param))
    return groups


def select_disjoint_domain_batches(
    prompt_rows: list[dict[str, Any]],
    rollouts_by_sid: dict[str, list[dict[str, Any]]],
    *,
    domains: tuple[str, ...] = ("math", "comp"),
    batch_size: int = 64,
    seed: int = 42,
) -> dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    """Sample two disjoint mini-batches (A, B) of size `batch_size` per domain."""
    rng = random.Random(seed)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(prompt_rows, key=lambda r: str(r["sample_id"])):
        sid = str(row["sample_id"])
        dom = str(row["domain"])
        if dom in domains and sid in rollouts_by_sid and rollouts_by_sid[sid]:
            by_domain[dom].append(row)

    out: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for dom in domains:
        pool = list(by_domain.get(dom, []))
        if len(pool) < 2 * batch_size:
            raise ValueError(
                f"Domain {dom!r} has only {len(pool)} eligible prompts with rollouts, "
                f"need at least 2 * {batch_size} = {2 * batch_size} for disjoint batches."
            )
        rng.shuffle(pool)
        out[dom] = (pool[:batch_size], pool[batch_size : 2 * batch_size])
    return out


def cosine_similarity_cpu(v1: torch.Tensor, v2: torch.Tensor) -> float:
    """Exact float64 cosine similarity between two 1D CPU tensors."""
    if v1.numel() == 0 or v2.numel() == 0:
        return 0.0
    a = v1.to(torch.float64)
    b = v2.to(torch.float64)
    n1 = torch.linalg.vector_norm(a).item()
    n2 = torch.linalg.vector_norm(b).item()
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    return float(torch.dot(a, b).item() / (n1 * n2))


def _raw_response_token_count(rollout_row: dict[str, Any]) -> int:
    """Return full untruncated response token count from rollout record."""
    val = rollout_row.get("response_tokens")
    if val is not None:
        return int(val)
    saved_ids = rollout_row.get("response_token_ids")
    if saved_ids is not None:
        return len(saved_ids)
    return 0


def prepare_prompt_inputs(
    prompt_row: dict[str, Any],
    processor: Any,
) -> dict[str, Any]:
    """Decode images and tokenize prompt once so multiple rollouts can share prompt tensors."""
    pil_images = decode_pil_images(prompt_row.get("images"))
    messages = build_qwen_vl_messages(prompt_row["prompt"], num_images=len(pil_images))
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
    return {
        "sample_id": str(prompt_row["sample_id"]),
        "domain": str(prompt_row["domain"]),
        "prompt_inputs": prompt_inputs,
    }


def attach_response_tensors(
    prompt_bundle: dict[str, Any],
    rollout_row: dict[str, Any],
    tokenizer: Any,
    *,
    max_response_tokens: int | None = None,
    advantage: float = 0.0,
) -> dict[str, Any]:
    """Combine a prepared prompt bundle with a rollout's response tokens."""
    prompt_inputs = prompt_bundle["prompt_inputs"]
    saved_ids = rollout_row.get("response_token_ids")
    if saved_ids is not None and len(saved_ids) > 0:
        resp_ids = [int(t) for t in saved_ids]
    else:
        resp_ids = tokenizer.encode(str(rollout_row["response_text"]), add_special_tokens=False)
    if not resp_ids:
        raise ValueError(f"Empty response tokens for sample_id={prompt_bundle['sample_id']}")
    raw_resp_len = _raw_response_token_count(rollout_row) or len(resp_ids)
    if max_response_tokens is not None and max_response_tokens > 0:
        resp_ids = resp_ids[:max_response_tokens]

    prompt_ids = prompt_inputs["input_ids"]
    prompt_len = int(prompt_ids.shape[1])
    resp_len = len(resp_ids)
    resp_tensor = torch.tensor([resp_ids], dtype=torch.long)
    full_ids = torch.cat([prompt_ids, resp_tensor], dim=1)

    extra: dict[str, torch.Tensor] = {}
    for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
        if key in prompt_inputs and prompt_inputs[key] is not None:
            extra[key] = prompt_inputs[key]
    if "mm_token_type_ids" in prompt_inputs and prompt_inputs["mm_token_type_ids"] is not None:
        mm_p = prompt_inputs["mm_token_type_ids"]
        mm_r = torch.zeros((1, resp_len), dtype=mm_p.dtype)
        extra["mm_token_type_ids"] = torch.cat([mm_p, mm_r], dim=1)

    return {
        "sample_id": prompt_bundle["sample_id"],
        "domain": prompt_bundle["domain"],
        "rollout_idx": int(rollout_row.get("rollout_idx", 0)),
        "input_ids": full_ids,
        "prompt_len": prompt_len,
        "resp_len": resp_len,
        "raw_resp_len": int(raw_resp_len),
        "advantage": float(advantage),
        "target_ids": resp_tensor[0],
        "extra": extra,
    }


def prepare_sample_tensors(
    prompt_row: dict[str, Any],
    rollout_row: dict[str, Any],
    processor: Any,
    *,
    max_response_tokens: int | None = None,
    advantage: float = 0.0,
) -> dict[str, Any]:
    """Tokenize prompt + saved response tokens into CPU tensors ready for NLL/PG forward/backward."""
    prompt_bundle = prepare_prompt_inputs(prompt_row, processor)
    return attach_response_tensors(
        prompt_bundle,
        rollout_row,
        processor.tokenizer,
        max_response_tokens=max_response_tokens,
        advantage=advantage,
    )


def forward_response_nll_sum(
    model: torch.nn.Module,
    item: dict[str, Any],
    *,
    device: torch.device,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, int]:
    """Compute exact float32 sum of negative log-likelihood over response tokens (differentiable)."""
    full_ids = item["input_ids"].to(device)
    target_ids = item["target_ids"].to(device)
    prompt_len = int(item["prompt_len"])
    resp_len = int(item["resp_len"])

    model_kwargs: dict[str, Any] = {
        "input_ids": full_ids,
        "attention_mask": torch.ones_like(full_ids),
        "use_cache": False,
    }
    for key, val in item["extra"].items():
        model_kwargs[key] = val.to(device)

    if hasattr(model, "model") and hasattr(model, "lm_head"):
        backbone_out = model.model(**model_kwargs)
        resp_hidden = backbone_out[0][0, prompt_len - 1 : prompt_len - 1 + resp_len, :]
        nll_sum = torch.zeros((), dtype=torch.float32, device=device)
        for start in range(0, resp_len, chunk_size):
            end = min(resp_len, start + chunk_size)
            logits_f32 = model.lm_head(resp_hidden[start:end]).to(torch.float32)
            nll_sum = nll_sum + F.cross_entropy(logits_f32, target_ids[start:end], reduction="sum")
        return nll_sum, resp_len

    outputs = model(**model_kwargs)
    resp_logits = outputs.logits[0, prompt_len - 1 : prompt_len - 1 + resp_len, :]
    nll_sum = torch.zeros((), dtype=torch.float32, device=device)
    for start in range(0, resp_len, chunk_size):
        end = min(resp_len, start + chunk_size)
        logits_f32 = resp_logits[start:end].to(torch.float32)
        nll_sum = nll_sum + F.cross_entropy(logits_f32, target_ids[start:end], reduction="sum")
    return nll_sum, resp_len


def accumulate_group_gradients(
    model: torch.nn.Module,
    items: list[dict[str, Any]],
    groups: dict[str, list[tuple[str, torch.nn.Parameter]]],
    *,
    device: torch.device,
    chunk_size: int = 256,
) -> tuple[dict[str, torch.Tensor], int, float]:
    """Compute token-mean NLL gradients for the 4 module groups without mutating model weights."""
    model.zero_grad(set_to_none=True)
    total_tokens = sum(int(it["resp_len"]) for it in items)
    if total_tokens <= 0:
        raise ValueError("Batch has 0 total response tokens.")

    total_loss_val = 0.0
    for idx, item in enumerate(items, start=1):
        nll_sum, _ = forward_response_nll_sum(model, item, device=device, chunk_size=chunk_size)
        total_loss_val += float(nll_sum.detach().item())
        scaled_loss = nll_sum / float(total_tokens)
        scaled_loss.backward()
        if device.type == "cuda" and (idx % 16 == 0):
            torch.cuda.empty_cache()

    flat_grads: dict[str, torch.Tensor] = {}
    for grp_name, param_list in groups.items():
        if not param_list:
            flat_grads[grp_name] = torch.empty(0, dtype=torch.float32)
            continue
        chunks: list[torch.Tensor] = []
        for _, p in param_list:
            if p.grad is None:
                chunks.append(torch.zeros(p.numel(), dtype=torch.float32))
            else:
                chunks.append(p.grad.detach().to(device="cpu", dtype=torch.float32).reshape(-1))
        flat_grads[grp_name] = torch.cat(chunks, dim=0)

    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return flat_grads, total_tokens, total_loss_val / float(total_tokens)


def accumulate_pg_group_gradients(
    model: torch.nn.Module,
    items: list[dict[str, Any]],
    groups: dict[str, list[tuple[str, torch.nn.Parameter]]],
    *,
    device: torch.device,
    chunk_size: int = 256,
    adv_eps: float = 1e-8,
    min_nonzero_adv_prompts: int = 8,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Compute exact group-advantage-weighted policy gradients without mutating model weights.

    Minimizing L_PG = (1 / N_tok) * sum_i A_hat_i * NLL_sum(y_i) increases log-prob for A_hat_i > 0
    and decreases it for A_hat_i < 0. Rollouts with |A_hat_i| < adv_eps are skipped.
    """
    active_items = [it for it in items if abs(float(it.get("advantage", 0.0))) >= adv_eps]
    nonzero_prompts = {str(it["sample_id"]) for it in active_items}
    if len(nonzero_prompts) < int(min_nonzero_adv_prompts):
        raise ValueError(
            f"PG batch has only {len(nonzero_prompts)} non-zero-advantage prompts; "
            f"require at least {min_nonzero_adv_prompts}."
        )

    total_active_tokens = sum(int(it["resp_len"]) for it in active_items)
    if total_active_tokens <= 0:
        raise ValueError("PG batch has 0 active response tokens.")

    model.zero_grad(set_to_none=True)
    total_pg_loss_val = 0.0
    for idx, item in enumerate(active_items, start=1):
        adv = float(item["advantage"])
        nll_sum, _ = forward_response_nll_sum(model, item, device=device, chunk_size=chunk_size)
        total_pg_loss_val += adv * float(nll_sum.detach().item())
        weighted_loss = (adv / float(total_active_tokens)) * nll_sum
        weighted_loss.backward()
        if device.type == "cuda" and (idx % 16 == 0):
            torch.cuda.empty_cache()

    flat_grads: dict[str, torch.Tensor] = {}
    for grp_name, param_list in groups.items():
        if not param_list:
            flat_grads[grp_name] = torch.empty(0, dtype=torch.float32)
            continue
        chunks: list[torch.Tensor] = []
        for _, p in param_list:
            if p.grad is None:
                chunks.append(torch.zeros(p.numel(), dtype=torch.float32))
            else:
                chunks.append(p.grad.detach().to(device="cpu", dtype=torch.float32).reshape(-1))
        flat_grads[grp_name] = torch.cat(chunks, dim=0)

    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    stats = {
        "active_tokens": int(total_active_tokens),
        "active_rollouts": len(active_items),
        "skipped_rollouts": len(items) - len(active_items),
        "nonzero_adv_prompts": len(nonzero_prompts),
        "mean_pg_loss": total_pg_loss_val / float(total_active_tokens),
    }
    return flat_grads, stats


def _build_modules_payload(
    grads: dict[tuple[str, str], dict[str, torch.Tensor]],
    group_param_counts: dict[str, int],
    raw_untruncated_token_counts: dict[str, int],
    truncated_grad_token_counts: dict[str, int],
    *,
    domains: tuple[str, ...] = ("math", "comp"),
    grad_mode: str = "nll",
) -> dict[str, Any]:
    modules_payload: dict[str, Any] = {}
    for grp_name in MODULE_GROUPS:
        self_cos = {
            dom: cosine_similarity_cpu(grads[(dom, "A")][grp_name], grads[(dom, "B")][grp_name])
            for dom in domains
        }
        cross_pairs = [
            cosine_similarity_cpu(grads[("math", i)][grp_name], grads[("comp", j)][grp_name])
            for i in ("A", "B")
            for j in ("A", "B")
        ]
        cross_mean = sum(cross_pairs) / len(cross_pairs)
        full_math = grads[("math", "A")][grp_name] + grads[("math", "B")][grp_name]
        full_comp = grads[("comp", "A")][grp_name] + grads[("comp", "B")][grp_name]
        cross_full = cosine_similarity_cpu(full_math, full_comp)
        modules_payload[grp_name] = {
            "grad_mode": grad_mode,
            "num_params": group_param_counts[grp_name],
            "self_cosine": self_cos,
            "cross_cosine": {"math__comp": cross_mean},
            "cross_cosine_pairs": cross_pairs,
            "cross_cosine_full_2B": cross_full,
            "token_counts": dict(raw_untruncated_token_counts),
            "raw_untruncated_token_counts": dict(raw_untruncated_token_counts),
            "truncated_grad_token_counts": dict(truncated_grad_token_counts),
        }
    return modules_payload


def evaluate_mean_nll(
    model: torch.nn.Module,
    items: list[dict[str, Any]],
    *,
    device: torch.device,
    chunk_size: int = 256,
) -> float:
    """Evaluate exact token-averaged float32 NLL over a list of prepared items."""
    total_nll = 0.0
    total_toks = 0
    with torch.inference_mode():
        for item in items:
            nll_sum, n_tok = forward_response_nll_sum(model, item, device=device, chunk_size=chunk_size)
            total_nll += float(nll_sum.item())
            total_toks += n_tok
    if total_toks == 0:
        raise ValueError("Zero tokens evaluated in evaluate_mean_nll.")
    return total_nll / float(total_toks)


def compute_filter_wise_sharpness(
    model: torch.nn.Module,
    eval_items: list[dict[str, Any]],
    *,
    rhos: list[float],
    num_draws: int,
    seed: int,
    device: torch.device,
    chunk_size: int = 256,
    target_param_names: set[str] | None = None,
) -> dict[str, Any]:
    """Filter-wise relative-norm basin sharpness with exact weight restoration (zero mutation).

    For each floating-point parameter tensor theta_l:
      - Draw Gaussian noise z_l ~ N(0, I).
      - Normalize per output filter for >=2D tensors (||eps_{l,i}||_2 = rho * ||theta_{l,i}||_2,
        which also satisfies ||eps_l||_2 = rho * ||theta_l||_2) and tensor-wise for 1D tensors.
      - Restore exact unmodified weights from CPU snapshot after each draw (zero bf16 drift).
    """
    base_loss = evaluate_mean_nll(model, eval_items, device=device, chunk_size=chunk_size)

    perturbed_params: list[tuple[str, torch.nn.Parameter, torch.Tensor]] = []
    for name, p in model.named_parameters():
        if not p.is_floating_point():
            continue
        if target_param_names is not None and name not in target_param_names:
            continue
        perturbed_params.append((name, p, p.detach().clone().to("cpu")))

    perturbations_out: list[dict[str, Any]] = []
    for rho_idx, rho in enumerate(rhos):
        rho_f = float(rho)
        losses: list[float] = []
        for draw_idx in range(num_draws):
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed) + 10007 * (rho_idx + 1) + 97 * draw_idx)

            with torch.no_grad():
                for _, param, orig_cpu in perturbed_params:
                    orig_f32 = orig_cpu.to(torch.float32)
                    noise = torch.randn(orig_f32.shape, generator=gen, dtype=torch.float32)
                    if orig_f32.ndim >= 2:
                        flat_w = orig_f32.reshape(orig_f32.shape[0], -1)
                        flat_n = noise.reshape(noise.shape[0], -1)
                        w_norm = torch.linalg.vector_norm(flat_w, dim=1, keepdim=True)
                        n_norm = torch.linalg.vector_norm(flat_n, dim=1, keepdim=True).clamp_min(1e-12)
                        eps = (flat_n * (rho_f * w_norm / n_norm)).reshape(orig_f32.shape)
                    else:
                        w_norm = torch.linalg.vector_norm(orig_f32)
                        n_norm = torch.linalg.vector_norm(noise).clamp_min(1e-12)
                        eps = noise * (rho_f * w_norm / n_norm)
                    param.copy_((orig_f32 + eps).to(device=param.device, dtype=param.dtype))

            loss_k = evaluate_mean_nll(model, eval_items, device=device, chunk_size=chunk_size)
            losses.append(float(loss_k))

            with torch.no_grad():
                for _, param, orig_cpu in perturbed_params:
                    param.copy_(orig_cpu.to(device=param.device, dtype=param.dtype))

            print(
                f"[grad_geometry][sharpness] rho={rho_f:g} draw {draw_idx + 1}/{num_draws}: "
                f"loss={loss_k:.5f} (delta={loss_k - base_loss:+.5f})",
                flush=True,
            )

        perturbations_out.append({"rho": rho_f, "losses": losses})

    return {
        "base_loss": float(base_loss),
        "num_eval_samples": len(eval_items),
        "num_perturbed_tensors": len(perturbed_params),
        "perturbations": perturbations_out,
    }


def run_grad_geometry(args: argparse.Namespace) -> dict[str, Any]:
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
    all_rollouts = load_rollout_records(args.rollouts)
    rollouts_by_sid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rollouts:
        rollouts_by_sid[str(r["sample_id"])].append(r)
    for sid in rollouts_by_sid:
        rollouts_by_sid[sid].sort(key=lambda x: int(x["rollout_idx"]))

    domains = ("math", "comp")
    disjoint_batches = select_disjoint_domain_batches(
        prompt_rows,
        rollouts_by_sid,
        domains=domains,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    from transformers import AutoProcessor

    mm_kwargs = {"min_pixels": args.min_pixels, "max_pixels": args.max_pixels}
    processor = AutoProcessor.from_pretrained(
        str(ckpt_path),
        trust_remote_code=args.trust_remote_code,
        **mm_kwargs,
    )

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    model = load_vlm_model(ckpt_path, dtype_map[args.dtype], device, args.trust_remote_code)

    groups = build_module_param_groups(model)
    target_names = {name for plist in groups.values() for name, _ in plist}

    for name, p in model.named_parameters():
        p.requires_grad_(name in target_names)

    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    group_param_counts = {
        g: sum(p.numel() for _, p in plist) for g, plist in groups.items()
    }
    print(f"[grad_geometry] Module group param counts: {group_param_counts}", flush=True)

    prompt_bundles: dict[tuple[str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    prepared: dict[tuple[str, str], list[dict[str, Any]]] = {}
    raw_tok_counts_nll_by_batch: dict[tuple[str, str], int] = {}
    for dom in domains:
        batch_a, batch_b = disjoint_batches[dom]
        for label, batch in (("A", batch_a), ("B", batch_b)):
            bundles = [(row, prepare_prompt_inputs(row, processor)) for row in batch]
            prompt_bundles[(dom, label)] = bundles
            batch_items = []
            raw_sum = 0
            for row, bundle in bundles:
                r0 = rollouts_by_sid[str(row["sample_id"])][args.rollout_idx]
                raw_sum += _raw_response_token_count(r0)
                batch_items.append(
                    attach_response_tensors(
                        bundle,
                        r0,
                        processor.tokenizer,
                        max_response_tokens=args.max_response_tokens,
                    )
                )
            prepared[(dom, label)] = batch_items
            raw_tok_counts_nll_by_batch[(dom, label)] = raw_sum

    grads: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    tok_counts_by_batch: dict[tuple[str, str], int] = {}
    batch_losses: dict[str, float] = {}
    for dom in domains:
        for label in ("A", "B"):
            items = prepared[(dom, label)]
            g_dict, n_tok, loss_v = accumulate_group_gradients(
                model,
                items,
                groups,
                device=device,
                chunk_size=args.chunk_size,
            )
            grads[(dom, label)] = g_dict
            tok_counts_by_batch[(dom, label)] = n_tok
            batch_losses[f"{dom}_{label}"] = loss_v
            print(
                f"[grad_geometry][nll] Completed {dom} batch {label}: "
                f"prompts={len(items)}, raw_tokens={raw_tok_counts_nll_by_batch[(dom, label)]}, "
                f"grad_tokens={n_tok}, mean_nll={loss_v:.5f}",
                flush=True,
            )

    raw_untruncated_token_counts = {
        dom: raw_tok_counts_nll_by_batch[(dom, "A")] + raw_tok_counts_nll_by_batch[(dom, "B")]
        for dom in domains
    }
    truncated_grad_token_counts = {
        dom: tok_counts_by_batch[(dom, "A")] + tok_counts_by_batch[(dom, "B")]
        for dom in domains
    }
    modules_payload = _build_modules_payload(
        grads,
        group_param_counts,
        raw_untruncated_token_counts,
        truncated_grad_token_counts,
        domains=domains,
        grad_mode="nll",
    )

    pg_grads: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    pg_raw_tok_by_batch: dict[tuple[str, str], int] = {}
    pg_active_raw_tok_by_batch: dict[tuple[str, str], int] = {}
    pg_trunc_tok_by_batch: dict[tuple[str, str], int] = {}
    pg_batch_stats: dict[str, dict[str, Any]] = {}
    pg_prepared_batches: dict[tuple[str, str], tuple[list[dict[str, Any]], int, int, int]] = {}
    insufficient_pg_batches: list[str] = []

    for dom in domains:
        for label in ("A", "B"):
            bundles = prompt_bundles[(dom, label)]
            selected_records: list[dict[str, Any]] = []
            for row, _ in bundles:
                sid = str(row["sample_id"])
                selected_records.extend(rollouts_by_sid[sid][: args.pg_n_rollouts])
            adv_map = compute_group_advantages(selected_records)

            pg_items: list[dict[str, Any]] = []
            raw_all_sum = 0
            raw_active_sum = 0
            nonzero_sids: set[str] = set()
            for row, bundle in bundles:
                sid = str(row["sample_id"])
                for r_rec in rollouts_by_sid[sid][: args.pg_n_rollouts]:
                    ridx = int(r_rec["rollout_idx"])
                    adv = float(adv_map.get((sid, ridx), 0.0))
                    r_raw_len = _raw_response_token_count(r_rec)
                    raw_all_sum += r_raw_len
                    if abs(adv) < 1e-8:
                        pg_items.append(
                            {
                                "sample_id": sid,
                                "domain": dom,
                                "rollout_idx": ridx,
                                "resp_len": 0,
                                "raw_resp_len": r_raw_len,
                                "advantage": adv,
                            }
                        )
                        continue
                    nonzero_sids.add(sid)
                    raw_active_sum += r_raw_len
                    pg_items.append(
                        attach_response_tensors(
                            bundle,
                            r_rec,
                            processor.tokenizer,
                            max_response_tokens=args.max_response_tokens,
                            advantage=adv,
                        )
                    )
            pg_prepared_batches[(dom, label)] = (pg_items, raw_all_sum, raw_active_sum, len(nonzero_sids))
            if len(nonzero_sids) < int(args.min_nonzero_adv_prompts):
                insufficient_pg_batches.append(
                    f"{dom}_{label}={len(nonzero_sids)}/{len(bundles)}"
                )

    pg_skipped_reason: str | None = None
    if insufficient_pg_batches and args.allow_pg_skip_on_collapse:
        pg_skipped_reason = (
            f"Skipped RLVR PG alignment due to collapsed checkpoint (< {args.min_nonzero_adv_prompts} "
            f"non-zero-advantage prompts): {', '.join(insufficient_pg_batches)}"
        )
        print(f"[grad_geometry][pg][WARN] {pg_skipped_reason}", flush=True)
        for dom in domains:
            for label in ("A", "B"):
                pg_items, raw_all_sum, raw_active_sum, nz_cnt = pg_prepared_batches[(dom, label)]
                pg_raw_tok_by_batch[(dom, label)] = raw_all_sum
                pg_active_raw_tok_by_batch[(dom, label)] = raw_active_sum
                pg_trunc_tok_by_batch[(dom, label)] = 0
                pg_batch_stats[f"{dom}_{label}"] = {
                    "skipped": True,
                    "nonzero_adv_prompts": int(nz_cnt),
                    "active_tokens": 0,
                    "active_rollouts": sum(1 for it in pg_items if abs(float(it.get("advantage", 0.0))) >= 1e-8),
                    "skipped_rollouts": sum(1 for it in pg_items if abs(float(it.get("advantage", 0.0))) < 1e-8),
                    "raw_untruncated_tokens": int(raw_all_sum),
                    "active_raw_untruncated_tokens": int(raw_active_sum),
                }
        pg_raw_untruncated_token_counts = {
            dom: pg_raw_tok_by_batch[(dom, "A")] + pg_raw_tok_by_batch[(dom, "B")]
            for dom in domains
        }
        pg_truncated_grad_token_counts = {dom: 0 for dom in domains}
        modules_pg_payload = None
    else:
        for dom in domains:
            for label in ("A", "B"):
                bundles = prompt_bundles[(dom, label)]
                pg_items, raw_all_sum, raw_active_sum, _ = pg_prepared_batches[(dom, label)]
                g_pg, stats_pg = accumulate_pg_group_gradients(
                    model,
                    pg_items,
                    groups,
                    device=device,
                    chunk_size=args.chunk_size,
                    min_nonzero_adv_prompts=args.min_nonzero_adv_prompts,
                )
                pg_grads[(dom, label)] = g_pg
                pg_raw_tok_by_batch[(dom, label)] = raw_all_sum
                pg_active_raw_tok_by_batch[(dom, label)] = raw_active_sum
                pg_trunc_tok_by_batch[(dom, label)] = int(stats_pg["active_tokens"])
                pg_batch_stats[f"{dom}_{label}"] = {
                    **stats_pg,
                    "raw_untruncated_tokens": int(raw_all_sum),
                    "active_raw_untruncated_tokens": int(raw_active_sum),
                }
                print(
                    f"[grad_geometry][pg] Completed {dom} batch {label}: "
                    f"nonzero_prompts={stats_pg['nonzero_adv_prompts']}/{len(bundles)}, "
                    f"active_rollouts={stats_pg['active_rollouts']}, "
                    f"raw_tokens={raw_all_sum}, active_grad_tokens={stats_pg['active_tokens']}, "
                    f"mean_pg_loss={stats_pg['mean_pg_loss']:.5f}",
                    flush=True,
                )

        pg_raw_untruncated_token_counts = {
            dom: pg_raw_tok_by_batch[(dom, "A")] + pg_raw_tok_by_batch[(dom, "B")]
            for dom in domains
        }
        pg_truncated_grad_token_counts = {
            dom: pg_trunc_tok_by_batch[(dom, "A")] + pg_trunc_tok_by_batch[(dom, "B")]
            for dom in domains
        }
        modules_pg_payload = _build_modules_payload(
            pg_grads,
            group_param_counts,
            pg_raw_untruncated_token_counts,
            pg_truncated_grad_token_counts,
            domains=domains,
            grad_mode="pg",
        )

    for _, p in model.named_parameters():
        p.requires_grad_(False)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    half_s = max(1, args.sharpness_samples // 2)
    eval_items = prepared[("math", "A")][:half_s] + prepared[("comp", "A")][:half_s]
    rhos = [float(x.strip()) for x in args.rhos.split(",") if x.strip()]
    sharpness_payload = compute_filter_wise_sharpness(
        model,
        eval_items,
        rhos=rhos,
        num_draws=args.sharpness_draws,
        seed=args.seed,
        device=device,
        chunk_size=args.chunk_size,
        target_param_names=None if args.perturb_all_params else target_names,
    )

    elapsed = time.monotonic() - t0
    report = {
        "job_type": "grad_geometry",
        "checkpoint_id": args.checkpoint_id,
        "checkpoint_path": str(ckpt_path),
        "dataset": str(args.dataset.resolve()),
        "rollouts": str(args.rollouts.resolve()),
        "batch_size_per_domain": int(args.batch_size),
        "rollout_idx": int(args.rollout_idx),
        "pg_n_rollouts": int(args.pg_n_rollouts),
        "min_nonzero_adv_prompts": int(args.min_nonzero_adv_prompts),
        "max_response_tokens": args.max_response_tokens,
        "seed": int(args.seed),
        "batch_mean_nll": batch_losses,
        "raw_untruncated_token_counts": raw_untruncated_token_counts,
        "truncated_grad_token_counts": truncated_grad_token_counts,
        "pg_raw_untruncated_token_counts": pg_raw_untruncated_token_counts,
        "pg_truncated_grad_token_counts": pg_truncated_grad_token_counts,
        "pg_batch_stats": pg_batch_stats,
        "sample_ids": {
            f"{dom}_{label}": [it["sample_id"] for it in prepared[(dom, label)]]
            for dom in domains
            for label in ("A", "B")
        },
        "modules": modules_payload,
        "modules_pg": modules_pg_payload,
        "pg_skipped_reason": pg_skipped_reason,
        "sharpness": sharpness_payload,
        "elapsed_seconds": round(elapsed, 2),
    }
    atomic_write_json(args.out, report)
    print(f"[OK] grad_geometry written to {args.out} ({elapsed:.1f}s)", flush=True)
    return report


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
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rollout-idx", type=int, default=0)
    parser.add_argument("--pg-n-rollouts", type=int, default=8)
    parser.add_argument("--min-nonzero-adv-prompts", type=int, default=8)
    parser.add_argument(
        "--allow-pg-skip-on-collapse",
        action="store_true",
        default=os.environ.get("PDP_ALLOW_PG_SKIP_ON_COLLAPSE", "").strip().lower() in {"1", "true", "yes"},
        help="If a terminally collapsed checkpoint has < min-nonzero-adv-prompts, skip modules_pg gracefully while keeping NLL and sharpness.",
    )
    parser.add_argument("--max-response-tokens", type=int, default=4096)
    parser.add_argument("--rhos", default="0.005,0.01,0.02")
    parser.add_argument("--sharpness-draws", type=int, default=8)
    parser.add_argument("--sharpness-samples", type=int, default=32)
    parser.add_argument("--perturb-all-params", action="store_true", default=True)
    parser.add_argument("--perturb-target-groups-only", dest="perturb_all_params", action="store_false")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default=None)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_grad_geometry(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
