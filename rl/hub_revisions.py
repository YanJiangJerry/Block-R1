"""
Pinned Hugging Face Hub revisions for models whose remote code changes often.

When ``revision`` is passed to ``from_pretrained``, Hub loads that commit snapshot
instead of the moving ``main`` branch. Pair with ``HF_HUB_OFFLINE=1`` in shell
scripts to avoid online metadata checks.
"""

from __future__ import annotations

from typing import Optional

# Update at 2026-04 to maintain stable LLaDA2-MoE remote code + weights layout.
PINNED_HUB_REVISIONS: dict[str, str] = {
    "inclusionAI/LLaDA2.1-mini": "bbb5715c881500b34234071e68dbf38c3d657c4e",
    "inclusionAI/LLaDA2.0-mini": "d23215abc5f5675daf171f6739d0386eab53f712",
}


def revision_from_model_config(model_config) -> Optional[str]:
    """TRL ``ModelConfig.model_revision``; treat default ``main`` as unset."""
    rev = getattr(model_config, "model_revision", None)
    if rev is None:
        return None
    rev = str(rev).strip()
    if not rev or rev == "main":
        return None
    return rev


def get_hub_revision(model_path: str, override: Optional[str] = None) -> Optional[str]:
    """Return explicit ``override``, else a pinned revision for ``model_path``."""
    if override:
        o = override.strip()
        if o and o != "main":
            return o
    return PINNED_HUB_REVISIONS.get(model_path)
