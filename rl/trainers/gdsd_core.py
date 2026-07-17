"""GDSD helpers (forward remask, LoO advantages, clip bounds, k2 KL)."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from accelerate.utils import set_seed


def gdsd_forward_process(
    batch: torch.Tensor,
    prompt_index: torch.Tensor,
    mask_id: int,
    seed: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mask completion tokens; return ``(noisy_batch, p_mask)``."""
    if seed is not None:
        set_seed(int(seed.item()) if torch.is_tensor(seed) else int(seed))

    b, l = batch.shape
    prompt_len = int(prompt_index.sum().item())
    target_len = l - prompt_len
    if target_len <= 0:
        raise ValueError("gdsd_forward_process: empty completion region")

    k = torch.randint(0, target_len + 1, (), device=batch.device)
    x = torch.round(
        torch.linspace(
            float(k),
            k + (b - 1) * ((target_len + 1) / b),
            steps=b,
            device=batch.device,
        )
    ).long()
    x = x % (target_len + 1)

    indices = torch.arange(target_len, device=batch.device).repeat(b, 1)
    is_mask = indices < x.unsqueeze(1)
    for i in range(b):
        is_mask[i] = is_mask[i][torch.randperm(target_len, device=batch.device)]

    is_mask = torch.cat(
        (
            torch.zeros(b, prompt_len, dtype=torch.bool, device=batch.device),
            is_mask,
        ),
        dim=1,
    )
    noisy_batch = torch.where(is_mask, mask_id, batch)
    p_mask = (x.float() / (target_len + 1)).unsqueeze(1).repeat(1, l)
    return noisy_batch, p_mask


def compute_approx_kl(
    log_probs: torch.Tensor,
    log_probs_base: torch.Tensor,
    kl_estimator: str = "k2",
) -> torch.Tensor:
    log_ratio = log_probs - log_probs_base
    if kl_estimator == "k1":
        return log_ratio + (log_probs - log_probs.detach()) * (
            log_probs.detach() - log_probs_base
        )
    if kl_estimator == "k2":
        return (log_ratio**2) / 2.0
    if kl_estimator == "k3":
        neg = -log_ratio
        return neg.exp() - neg - 1
    raise ValueError(f"Unknown kl_estimator={kl_estimator!r}")


def leave_one_out_advantages(
    rewards: torch.Tensor,
    num_generations: int,
    scale_rewards: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Leave-one-out baseline within each GRPO group."""
    ng = max(2, int(num_generations))
    rewards_grouped = rewards.view(-1, ng)
    sum_group = rewards_grouped.sum(dim=1, keepdim=True)
    baseline = (sum_group - rewards_grouped) / (ng - 1)
    advantages = (rewards_grouped - baseline).view(-1)
    std_g = rewards_grouped.std(dim=1, keepdim=True)
    std_rep = std_g.repeat_interleave(ng, dim=1).view(-1)
    if scale_rewards:
        advantages = advantages / (std_rep + 1e-4)
    zero_std_count = (std_rep < 1e-6).sum().item()
    zero_std_ratio = zero_std_count / max(1, std_rep.numel())
    return advantages, std_rep, float(zero_std_ratio)


def gdsd_clip_bounds(epsilon: float, epsilon_high: Optional[float] = None):
    eps_low = float(epsilon)
    eps_high = float(epsilon_high) if epsilon_high is not None else eps_low
    eps_low = min(max(eps_low, 1e-12), 1.0 - 1e-12)
    eps_high = max(eps_high, 1e-12)
    return math.log(1.0 - eps_low), math.log(1.0 + eps_high)
