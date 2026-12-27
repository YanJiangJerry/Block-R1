"""
Pinned Hugging Face Hub revisions for models whose remote code changes often.

When ``revision`` is passed to ``from_pretrained``, Hub loads that commit snapshot
instead of the moving ``main`` branch. Pair with ``HF_HUB_OFFLINE=1`` in shell
scripts to avoid online metadata checks.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

# Update at 2026-04 to maintain stable LLaDA2-MoE remote code + weights layout.
PINNED_HUB_REVISIONS: dict[str, str] = {
    "inclusionAI/LLaDA2.1-mini": "bbb5715c881500b34234071e68dbf38c3d657c4e",
    "inclusionAI/LLaDA2.0-mini": "d23215abc5f5675daf171f6739d0386eab53f712",
    # Dotted repo name breaks transformers 4.x remote-code imports; pinning the
    # revision lets local_remote_code_snapshot load it from the filesystem path.
    "inclusionAI/LLaDA2.2-flash": "ee56264534721014d8e651293543f6dc3fcb1f9c",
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


# Short names accepted on the command line, mapped to their Hub ids.
MODEL_PATH_ALIASES: dict[str, str] = {
    'Qwen3-4B-Instruct-2507': 'Qwen/Qwen3-4B-Instruct-2507',
    'Qwen3-8B': 'Qwen/Qwen3-8B',
    'Qwen3-8B-Base': 'Qwen/Qwen3-8B-Base',
    'Qwen2.5-7B': 'Qwen/Qwen2.5-7B',
    'Qwen2.5-7B-Instruct': 'Qwen/Qwen2.5-7B-Instruct',
    'Qwen2.5-3B-Instruct': 'Qwen/Qwen2.5-3B-Instruct',
    "SDAR-8B-Chat-b32": "JetLM/SDAR-8B-Chat-b32",
    "TraDo-8B-Instruct": "Gen-Verse/TraDo-8B-Instruct",
    "TraDo-8B-Thinking": "Gen-Verse/TraDo-8B-Thinking",
    "LLaDA2.0-mini": "inclusionAI/LLaDA2.0-mini",
    "LLaDA2.1-mini": "inclusionAI/LLaDA2.1-mini",
    "LLaDA2.2-flash": "inclusionAI/LLaDA2.2-flash",
    "LLaDA-1.5": "GSAI-ML/LLaDA-1.5",
}


def normalize_model_path(model_path: str) -> str:
    """Resolve maintained short model names to canonical Hub repository IDs."""
    value = str(model_path or "").strip()
    if not value:
        return value
    canonical = MODEL_PATH_ALIASES.get(value)
    if canonical:
        return canonical
    casefold_aliases = {key.casefold(): target for key, target in MODEL_PATH_ALIASES.items()}
    return casefold_aliases.get(value.casefold(), value)


def is_llada2_series_path(model_path: str) -> bool:
    """True for LLaDA2.0/2.1 mini and LLaDA2.2-flash Hub ids or aliases."""
    name = normalize_model_path(model_path).replace("\\", "/").lower()
    if not name:
        return False
    leaf = name.rstrip("/").rsplit("/", 1)[-1]
    return leaf.startswith("llada2.") or "/llada2." in name


def local_remote_code_snapshot(
    model_path: str, revision: Optional[str] = None
) -> str:
    """Use the pinned local LLaDA2.2 snapshot when it is available.

    Transformers 4.x turns the dotted Hub repository name
    ``LLaDA2.2-flash`` into an invalid dynamic Python package path, breaking
    relative imports in its tokenizer/model remote code. Loading the exact
    same pinned snapshot through its filesystem path avoids that importer bug
    while the caller keeps the canonical Hub id for run/checkpoint identity.
    """

    canonical = normalize_model_path(model_path)
    if canonical != "inclusionAI/LLaDA2.2-flash":
        return canonical
    resolved_revision = str(
        revision or PINNED_HUB_REVISIONS.get(canonical, "")
    ).strip()
    if not resolved_revision:
        return canonical
    repo_cache_name = "models--" + canonical.replace("/", "--")
    repo_root = Path(__file__).resolve().parent.parent
    cache_roots = []
    explicit_cache = str(os.environ.get("HF_HUB_CACHE", "") or "").strip()
    if explicit_cache:
        cache_roots.append(Path(explicit_cache).expanduser())
    hf_home = str(os.environ.get("HF_HOME", "") or "").strip()
    if hf_home:
        cache_roots.append(Path(hf_home).expanduser() / "hub")
    cache_roots.extend(
        [
            repo_root / "data" / "cache_hugg",
            repo_root / "data" / "cache_hugg" / "hub",
            Path.home() / ".cache" / "huggingface" / "hub",
        ]
    )
    seen = set()
    for cache_root in cache_roots:
        candidate = (
            cache_root / repo_cache_name / "snapshots" / resolved_revision
        ).resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "config.json").is_file():
            return str(candidate)
    return canonical
