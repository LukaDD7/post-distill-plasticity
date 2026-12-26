"""Overlong truncation loss masking for Phase-2 causal control (C0_overlong_mask).

Zeroes out `response_mask` / `loss_mask` (and token-level advantages) for rollouts that
hit `max_response_length` without terminating with an EOS token, while preserving the
full group's reward statistics for GRPO advantage normalization.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

DEFAULT_QWEN3_EOS_TOKEN_IDS: tuple[int, ...] = (151645, 151643)


def detect_truncated_rollouts(
    responses: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    max_response_length: int,
    eos_token_ids: Sequence[int] = DEFAULT_QWEN3_EOS_TOKEN_IDS,
) -> torch.Tensor:
    """Return a boolean tensor [B] marking rollouts truncated at max_response_length.

    A rollout is marked truncated iff its valid token count (`response_mask.sum(dim=-1)`) is
    >= `max_response_length` AND its last valid token is NOT in `eos_token_ids`.
    """
    if responses.ndim != 2 or response_mask.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors [B, L], got responses={tuple(responses.shape)} "
            f"and response_mask={tuple(response_mask.shape)}"
        )
    if responses.shape != response_mask.shape:
        raise ValueError(
            f"Shape mismatch: responses={tuple(responses.shape)} != response_mask={tuple(response_mask.shape)}"
        )

    bsz = responses.shape[0]
    if bsz == 0:
        return torch.zeros((0,), dtype=torch.bool, device=responses.device)

    valid_bool = response_mask.bool()
    lengths = valid_bool.sum(dim=-1)
    at_cap = lengths >= int(max_response_length)
    if not torch.any(at_cap):
        return torch.zeros((bsz,), dtype=torch.bool, device=responses.device)

    # Find the index of the last valid token per row (safe for right-padded or arbitrary masks).
    positions = torch.arange(responses.shape[1], device=responses.device).unsqueeze(0)
    last_valid_idx = torch.where(valid_bool, positions, torch.full_like(positions, -1)).max(dim=-1).values
    safe_idx = last_valid_idx.clamp(min=0)
    last_tokens = responses.gather(1, safe_idx.unsqueeze(1)).squeeze(1)

    eos_set = torch.tensor(list(eos_token_ids), dtype=last_tokens.dtype, device=last_tokens.device)
    ended_with_eos = (last_tokens.unsqueeze(1) == eos_set.unsqueeze(0)).any(dim=1) & (last_valid_idx >= 0)
    return at_cap & (~ended_with_eos)


def apply_overlong_loss_mask(
    responses: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    max_response_length: int,
    eos_token_ids: Sequence[int] = DEFAULT_QWEN3_EOS_TOKEN_IDS,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Zero out loss/response mask rows for truncated rollouts and return diagnostics."""
    truncated = detect_truncated_rollouts(
        responses,
        response_mask,
        max_response_length=max_response_length,
        eos_token_ids=eos_token_ids,
    )
    keep_row = (~truncated).to(dtype=response_mask.dtype).unsqueeze(1)
    masked_response_mask = response_mask * keep_row

    total_rollouts = max(1, int(responses.shape[0]))
    orig_tokens = float(response_mask.bool().sum().item())
    kept_tokens = float(masked_response_mask.bool().sum().item())
    masked_tokens = max(0.0, orig_tokens - kept_tokens)
    metrics = {
        "phase2/overlong_masked_rollouts": float(truncated.sum().item()),
        "phase2/overlong_masked_rollout_frac": float(truncated.sum().item()) / float(total_rollouts),
        "phase2/overlong_masked_token_frac": (masked_tokens / orig_tokens) if orig_tokens > 0 else 0.0,
    }
    return masked_response_mask, metrics
