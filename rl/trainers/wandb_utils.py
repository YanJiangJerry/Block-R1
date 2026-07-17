"""Shared Weights & Biases logging helpers.

HuggingFace ``WandbCallback`` plots metrics against ``train/global_step`` (via
``define_metric``) and does **not** pass an explicit ``step=`` to ``wandb.log``.
Manual logs must follow the same pattern; otherwise eval metrics are dropped when
the internal wandb step counter drifts ahead of ``state.global_step``.
"""

from __future__ import annotations

import wandb

WANDB_STEP_METRIC = "train/global_step"
_step_axis_configured = False


def ensure_wandb_step_axis() -> None:
    """Register ``train/global_step`` as the shared x-axis (idempotent)."""
    global _step_axis_configured
    if _step_axis_configured or wandb.run is None:
        return
    if getattr(wandb, "define_metric", None):
        wandb.define_metric(WANDB_STEP_METRIC)
        wandb.define_metric("eval/*", step_metric=WANDB_STEP_METRIC, step_sync=True)
        wandb.define_metric("*", step_metric=WANDB_STEP_METRIC, step_sync=True)
    _step_axis_configured = True


def log_wandb(global_step: int, metrics: dict) -> None:
    """Log scalars/tables at ``global_step`` on the training step axis."""
    if wandb.run is None:
        return
    ensure_wandb_step_axis()
    step = int(global_step or 0)
    wandb.log({WANDB_STEP_METRIC: step, **metrics})
