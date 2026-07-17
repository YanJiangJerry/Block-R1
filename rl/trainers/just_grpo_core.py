"""
JustGRPO helpers for AR-style dLLM RL.

Exact autoregressive log-probs with future positions masked, plus left-to-right
(block_length=1) rollout utilities used by :class:`JustGRPOTrainer`.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn.functional as F


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    std_eps: float = 1e-4,
) -> torch.Tensor:
    """JustGRPO group normalization: (r - mean) / (std + eps)."""
    mean = rewards.view(group_size, -1).mean(dim=0).repeat(group_size)
    std = rewards.view(group_size, -1).std(dim=0).repeat(group_size)
    return (rewards - mean) / (std + std_eps)


def ar_per_token_log_probs(
    get_logits_fn: Callable[..., torch.Tensor],
    prompt_ids: torch.Tensor,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    mask_id: int,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Compute log pi(a_t | prompt, a_<t) for each completion position.

    Args:
        get_logits_fn: callable(model, x, prompt_index) -> logits [B, L, V]
        prompt_ids: [B, P]
        completion_ids: [B, G]
        completion_mask: [B, G]
    Returns:
        log_probs: [B, G]
    """
    batch_size, prompt_length = prompt_ids.shape
    gen_length = completion_ids.size(1)
    device = prompt_ids.device
    dtype = prompt_ids.dtype

    per_token_logps = torch.zeros(batch_size, gen_length, device=device)

    for t in range(gen_length):
        if t > 0:
            past = completion_ids[:, :t]
        else:
            past = completion_ids.new_empty((batch_size, 0))

        future_len = gen_length - t
        x = torch.cat(
            [
                prompt_ids,
                past,
                torch.full((batch_size, future_len), mask_id, device=device, dtype=dtype),
            ],
            dim=1,
        )

        prompt_index = torch.zeros(x.size(1), dtype=torch.bool, device=device)
        prompt_index[:prompt_length] = True
        if t > 0:
            prompt_index[prompt_length : prompt_length + t] = True

        logits = get_logits_fn(x, prompt_index)
        if temperature not in (0.0, 1.0):
            logits = logits / temperature

        log_prob = F.log_softmax(logits[:, prompt_length + t, :].float(), dim=-1)
        per_token_logps[:, t] = log_prob.gather(
            -1, completion_ids[:, t : t + 1]
        ).squeeze(-1)

    return per_token_logps * completion_mask.float()


def just_grpo_policy_loss(
    token_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask_t: torch.Tensor,
    *,
    epsilon: float,
    old_token_log_prob: Optional[torch.Tensor],
) -> torch.Tensor:
    """
    Per-position JustGRPO / PPO clipped objective (sum over batch for one timestep).

    When ``old_token_log_prob`` is None, uses the JustGRPO trick
    ratio = exp(log p - stop_grad(log p)) so the first policy pass still gets gradients.
    """
    if old_token_log_prob is None:
        ratio = (token_log_prob - token_log_prob.detach()).exp()
    else:
        ratio = torch.exp(token_log_prob - old_token_log_prob)

    clipped_ratio = ratio.clamp(1 - epsilon, 1 + epsilon)
    per_token_loss1 = ratio * advantages
    per_token_loss2 = clipped_ratio * advantages
    per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
    return (per_token_loss * completion_mask_t).sum()
