"""Top-q Tail-Covariance Token Masking policy loss for Phase-2 Arm P3 (I3a_tail_cov_gate).

Targets Probe B's leading collapse indicator (kappa_0.001 = 78.5 / kappa_0.0005 = 116.1)
by zeroing out the policy-gradient loss mask on the top `q` fraction (default q = 0.001)
of valid tokens ranked by absolute token-level covariance:

    |c_t| = |(log pi_theta(y_t) - mean(log pi_theta)) * (A_t - mean(A))|

within each batch, while keeping the exact baseline DAPO dual-clip PPO objective on all
remaining tokens.
"""

from __future__ import annotations

import os
from typing import Any

import torch


def compute_tail_covariance_mask(
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    q: float = 0.001,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Mask the top `q` fraction of valid tokens by |(log_prob - mean)(adv - mean)|.

    Returns:
        effective_mask: boolean tensor of same shape as `response_mask` with top-q outliers zeroed.
        diagnostics: dict of scalar float diagnostics for logging.
    """
    if q < 0.0 or q >= 1.0:
        raise ValueError(f"tail_cov_q must be in [0.0, 1.0), got {q}")

    valid = response_mask.bool()
    n_valid = int(valid.sum().item())
    if n_valid == 0 or q == 0.0:
        return valid, {
            "actor/tail_cov_masked_frac": 0.0,
            "actor/tail_cov_threshold": 0.0,
            "actor/tail_cov_kappa_q": 0.0,
            "actor/tail_cov_mean_abs": 0.0,
        }

    with torch.no_grad():
        lp_v = log_prob.detach()[valid].to(torch.float32)
        adv_v = advantages.detach()[valid].to(torch.float32)
        abs_cov = ((lp_v - lp_v.mean()) * (adv_v - adv_v.mean())).abs()
        mean_abs_cov = float(abs_cov.mean().item())

        if n_valid == 1:
            k_mask = 0
        else:
            k_mask = min(n_valid - 1, max(1, int(round(q * n_valid))))

        effective_mask = valid.clone()
        if k_mask > 0:
            top_vals, top_local_idx = torch.topk(abs_cov, k=k_mask, largest=True, sorted=True)
            valid_flat_idx = torch.nonzero(valid.reshape(-1), as_tuple=True)[0]
            masked_flat_idx = valid_flat_idx[top_local_idx]
            effective_mask.reshape(-1)[masked_flat_idx] = False
            threshold = float(top_vals[-1].item())
            tail_mean = float(top_vals.mean().item())
            kappa_q = (tail_mean / mean_abs_cov) if mean_abs_cov > 1e-12 else 0.0
        else:
            threshold = 0.0
            kappa_q = 0.0

    return effective_mask, {
        "actor/tail_cov_masked_frac": float(k_mask) / float(n_valid),
        "actor/tail_cov_threshold": threshold,
        "actor/tail_cov_kappa_q": kappa_q,
        "actor/tail_cov_mean_abs": mean_abs_cov,
    }


def compute_policy_loss_tail_cov_gate(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
    config: Any = None,
    rollout_is_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """veRL-compatible policy loss combining DAPO dual-clip PPO with Top-q tail-cov masking."""
    import verl.utils.torch_functional as verl_F
    from verl.trainer.ppo.core_algos import agg_loss

    assert config is not None, "ActorConfig is required for tail_cov_gate policy loss."
    clip_ratio = getattr(config, "clip_ratio", 0.2)
    clip_ratio_low = config.clip_ratio_low if config.clip_ratio_low is not None else clip_ratio
    clip_ratio_high = config.clip_ratio_high if config.clip_ratio_high is not None else clip_ratio
    clip_ratio_c = config.get("clip_ratio_c", 3.0) if hasattr(config, "get") else getattr(config, "clip_ratio_c", 3.0)
    assert clip_ratio_c > 1.0, f"clip_ratio_c must be > 1.0, got {clip_ratio_c}"

    policy_loss_cfg = getattr(config, "policy_loss", None)
    q_cfg = getattr(policy_loss_cfg, "clip_cov_ratio", None) if policy_loss_cfg is not None else None
    q = float(os.environ.get("PDP_TAIL_COV_Q", q_cfg if q_cfg is not None else 0.001))

    effective_mask, tail_metrics = compute_tail_covariance_mask(
        log_prob=log_prob,
        advantages=advantages,
        response_mask=response_mask,
        q=q,
    )

    negative_approx_kl = torch.clamp(log_prob - old_log_prob, min=-20.0, max=20.0)
    ratio = torch.exp(negative_approx_kl)
    ppo_kl = verl_F.masked_mean(-negative_approx_kl, effective_mask)

    pg_losses1 = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - clip_ratio_low, 1.0 + clip_ratio_high)
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses1).float(), effective_mask)

    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_clipfrac_lower = verl_F.masked_mean(
        torch.gt(clip_pg_losses1, pg_losses3) * (advantages < 0).float(), effective_mask
    )

    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    if rollout_is_weights is not None:
        pg_losses = pg_losses * rollout_is_weights

    global_batch_info = dict(getattr(config, "global_batch_info", {}) or {})
    if global_batch_info.get("batch_num_tokens") is not None:
        global_batch_info["batch_num_tokens"] = max(
            1.0, float(global_batch_info["batch_num_tokens"]) * (1.0 - float(q))
        )

    pg_loss = agg_loss(
        loss_mat=pg_losses,
        loss_mask=effective_mask,
        loss_agg_mode=loss_agg_mode,
        **global_batch_info,
    )

    pg_metrics: dict[str, Any] = {
        "actor/pg_clipfrac": pg_clipfrac.detach().item(),
        "actor/ppo_kl": ppo_kl.detach().item(),
        "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
        **tail_metrics,
    }
    return pg_loss, pg_metrics


def register_with_verl() -> None:
    """Register `tail_cov_gate` in veRL's POLICY_LOSS_REGISTRY."""
    from verl.trainer.ppo.core_algos import register_policy_loss

    register_policy_loss("tail_cov_gate")(compute_policy_loss_tail_cov_gate)
