"""Nested model-site / stochastic-fill credit. No reference answers or rule-selected actions."""
import math
import os
from contextvars import ContextVar

GENERATIONS = ContextVar('mod_rollout_generations', default=0)


def fills_per_site():
    value = int(os.environ.get('MOLECULE_EDIT_FILLS_PER_SITE', '1'))
    if value < 1:
        raise ValueError('MOLECULE_EDIT_FILLS_PER_SITE must be positive')
    return value


def exploration():
    value = float(os.environ.get('MOLECULE_EDIT_INDEX_EXPLORATION', '0'))
    if not math.isfinite(value) or not 0 <= value < 1:
        raise ValueError('MOLECULE_EDIT_INDEX_EXPLORATION must be finite in [0,1)')
    return value


def validate_group(group, fills):
    if fills > 1 and (group % fills or group // fills < 2):
        raise ValueError('Nested MoD needs G=S*F, at least 2 sampled site groups and 2 fills per group')


def mixed_logps(values, temperature, epsilon):
    """Exact behavior distribution q=(1-epsilon)*p_theta+epsilon/K, also used by PPO."""
    import torch
    logp = (values / temperature).log_softmax(-1)
    if not epsilon:
        return logp
    return torch.logaddexp(logp + math.log1p(-epsilon),
                          logp.new_full(logp.shape, math.log(epsilon) - math.log(logp.shape[-1])))


def nested_advantages(rewards, group, fills):
    """Site mean vs other site groups; each fill vs the other fills at its sampled site.

    Groups are independent draws from the model policy (duplicates are legitimate). Sharing an
    action across its fills happens during sampling, not by regrouping outcomes afterwards.
    Repeating a site's advantage F times preserves the mean-over-sites categorical objective.
    """
    import torch
    validate_group(group, fills)
    if fills < 2 or rewards.numel() % group:
        raise ValueError('Nested rewards must contain complete prompt groups and F>=2')
    values = rewards.detach().float().reshape(-1, group // fills, fills)
    means = values.mean(-1)
    site = means - (means.sum(1, keepdim=True) - means) / (means.shape[1] - 1)
    token = values - (values.sum(-1, keepdim=True) - values) / (fills - 1)
    # Common prompt scale retains the variance reduction in the site means.
    std = values.flatten(1).std(1, unbiased=False)
    scale = torch.where(std > 1e-6, std, torch.ones_like(std))
    return ((site / scale[:, None]).repeat_interleave(fills, dim=1).reshape(-1),
            (token / scale[:, None, None]).reshape(-1))
