"""Utility functions for diffusion large language models training."""

import inspect
import math
import os
from typing import Any, Callable, Dict, List, MutableMapping, Optional

import torch


def ensure_robust_lora_config_patch() -> None:
    """
    Patch ``LoraConfig.__init__`` to ignore unknown kwargs across PEFT versions.

    Must be idempotent: ``run_train`` and ``run_multi_train`` both call this.
    A second patch that wraps the wrapper would drop all named args (e.g.
    ``target_modules``) and break ``get_peft_model``.
    """
    from peft import LoraConfig

    if getattr(LoraConfig.__init__, "_dllm_r1_lora_patch", False):
        return

    _orig_lora_init = LoraConfig.__init__

    def _robust_lora_init(self, *args, **kwargs):
        valid_params = set(inspect.signature(_orig_lora_init).parameters.keys())
        clean_kwargs = {k: v for k, v in kwargs.items() if k in valid_params}
        _orig_lora_init(self, *args, **clean_kwargs)

    _robust_lora_init._dllm_r1_lora_patch = True
    LoraConfig.__init__ = _robust_lora_init


def ensure_grpo_allow_num_generations_one() -> None:
    """
    Allow ``num_generations=1`` in TRL GRPOTrainer (required by OPSD).

    d-OPSD patches TRL to use ``range(1, ...)`` instead of ``range(2, ...)``.
    """
    import builtins

    from trl.trainer.grpo_trainer import GRPOTrainer

    if getattr(GRPOTrainer, "_dllm_opsd_ng1_patch", False):
        return

    _orig_init = GRPOTrainer.__init__
    _builtins_range = builtins.range

    class _RangeAllowOne:
        def __call__(self, start, *rest):
            if start == 2 and rest:
                start = 1
            return _builtins_range(start, *rest)

    def _wrapped_grpo_init(self, *args, **kwargs):
        builtins.range = _RangeAllowOne()
        try:
            _orig_init(self, *args, **kwargs)
        finally:
            builtins.range = _builtins_range

    GRPOTrainer.__init__ = _wrapped_grpo_init
    GRPOTrainer._dllm_opsd_ng1_patch = True


def grpo_group_normalized_advantages(
    rewards: torch.Tensor,
    num_generations: int,
    std_eps: float = 1e-4,
    zero_std_threshold: float = 1e-6,
):
    """
    Standard GRPO-style advantages per prompt group: (r - mu_g) / (sigma_g + eps).

    When group std is below ``zero_std_threshold`` (e.g. identical completions),
    advantages are forced to zero instead of amplifying noise.

    This matches HF TRL's GRPO scaling and reduces multi-domain imbalance when
    batch-level softmax reweights samples (WD1 / D1 / GDPO / RevGRPO).
    """
    mean_g = rewards.view(-1, num_generations).mean(dim=1)
    std_g = rewards.view(-1, num_generations).std(dim=1)
    mean_rep = mean_g.repeat_interleave(num_generations, dim=0)
    std_rep = std_g.repeat_interleave(num_generations, dim=0)
    low = std_rep < zero_std_threshold
    advantages = (rewards - mean_rep) / (std_rep + std_eps)
    advantages = torch.where(low, torch.zeros_like(advantages), advantages)
    num_groups = std_g.numel()
    zero_std_count = (std_g < zero_std_threshold).sum().item()
    zero_std_ratio = zero_std_count / num_groups if num_groups > 0 else 0.0
    return advantages, std_rep, zero_std_ratio


def append_per_domain_reward_metrics(
    metrics_mode: MutableMapping[str, List],
    rewards: torch.Tensor,
    domain_per_sample_local: Optional[List[Any]],
    gather_object_fn: Callable,
) -> None:
    """
    Log mean final reward per domain for multi-domain (R1 / _route) training.

    ``rewards`` must already be ``gather``-ed across processes (same convention as
    ``train/reward``). ``domain_per_sample_local`` is the per-rank list of domain
    labels aligned with the local rows that were gathered into ``rewards``.
    WandB keys: ``rewards/domain/<domain_name>``.
    """
    if not domain_per_sample_local:
        return
    try:
        domains_all: List[Any] = gather_object_fn(domain_per_sample_local)
    except Exception:
        return
    if rewards.dim() != 1 or rewards.numel() != len(domains_all):
        return
    sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    r_cpu = rewards.detach().float().cpu()
    for i, d in enumerate(domains_all):
        key = str(d) if d is not None else "general"
        v = float(r_cpu[i].item())
        if math.isnan(v):
            continue
        sums[key] = sums.get(key, 0.0) + v
        counts[key] = counts.get(key, 0) + 1
    for key in sums:
        metrics_mode[f"rewards/domain/{key}"].append(sums[key] / counts[key])


# Known mask token ids per model family
_MASK_ID_BY_MODEL_TYPE = {
    "llada2_moe": 156895,  # inclusionAI/LLaDA2.x-mini
    "dream": 151666,  # Dream-org/Dream-v0-*
    "sdar": 151669,  # JetLM/SDAR-*, Gen-Verse/TraDo-* (Qwen2 vocab, <|MASK|> = 151669)
    # LLaDA (8B / 1.5) exposes mask_token_id via tokenizer, default fallback = 126336
}


def get_mask_id(tokenizer=None, model=None, default=126336):
    """
    Auto-detect mask_id from tokenizer or model config.

    Priority order:
      1. tokenizer.mask_token_id  (set by most HF tokenizers)
      2. model.config.mask_token_id  (set in some model configs)
      3. _MASK_ID_BY_MODEL_TYPE lookup on model.config.model_type
      4. ``default`` (126336 for LLaDA 8B / 1.5)

    Args:
        tokenizer: The tokenizer object (may have mask_token_id attribute)
        model: The model object (may have config.mask_token_id attribute)
        default: Default fallback value for LLaDA (126336)

    Returns:
        int: The mask token id

    Note:
        - LLaDA2-mini (llada2_moe) uses mask_token_id=156895
        - Dream model uses mask_token_id=151666
        - LLaDA 8B / 1.5 uses mask_token_id=126336
    """
    if tokenizer is not None:
        if hasattr(tokenizer, "mask_token_id") and tokenizer.mask_token_id is not None:
            return tokenizer.mask_token_id

    if model is not None:
        # Unwrap PEFT wrapper if present
        cfg = None
        if hasattr(model, "config"):
            cfg = model.config
        elif hasattr(model, "base_model") and hasattr(model.base_model, "model"):
            inner = model.base_model.model
            if hasattr(inner, "config"):
                cfg = inner.config

        if cfg is not None:
            if hasattr(cfg, "mask_token_id") and cfg.mask_token_id is not None:
                return cfg.mask_token_id
            # Fall back to per-model-type lookup (HF configs may use e.g. "Dream" vs "dream")
            model_type = str(getattr(cfg, "model_type", "") or "").lower()
            if model_type in _MASK_ID_BY_MODEL_TYPE:
                return _MASK_ID_BY_MODEL_TYPE[model_type]

    return default


def _dream_model_type_match(cfg) -> bool:
    if cfg is None:
        return False
    return str(getattr(cfg, "model_type", "") or "").lower() == "dream"


def is_dream_model(model):
    """
    Detect if the model is a Dream model (requires logits shift and SDPA mask shape).

    Handles DDP (``.module``), PEFT (``get_base_model`` / ``base_model.model``), and
    HuggingFace configs that set ``model_type`` to ``\"Dream\"`` or ``\"dream\"``.
    """
    m = model
    if hasattr(m, "module"):
        m = m.module

    def _check_one(inner) -> bool:
        if inner.__class__.__name__ == "DreamModel":
            return True
        return _dream_model_type_match(getattr(inner, "config", None))

    if _check_one(m):
        return True

    if hasattr(m, "get_base_model"):
        try:
            if _check_one(m.get_base_model()):
                return True
        except Exception:
            pass

    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        if _check_one(m.base_model.model):
            return True

    return False


def _iter_wrapped_model_candidates(model):
    """Yield candidate modules that may hold ``config`` (DDP / PEFT / base)."""
    m = model
    if hasattr(m, "module"):
        m = m.module
    yield m
    if hasattr(m, "get_base_model"):
        try:
            yield m.get_base_model()
        except Exception:
            pass
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        yield m.base_model.model


def model_uses_block_causal_attention_injection(model) -> bool:
    """
    True for families whose forward patch injects block-causal attention when
    ``attention_mask is None`` (same contract as ``wd1_grpo`` ``_forward_with_mask``
    and ``run_train.py`` SDAR / LLaDA2 patches).

    Passing a 2D HF padding mask disables that path and breaks diffusion generation.
    """
    for cand in _iter_wrapped_model_candidates(model):
        cfg = getattr(cand, "config", None)
        if cfg is None:
            continue
        mt = str(getattr(cfg, "model_type", "") or "").lower()
        if mt == "llada2_moe":
            return True
        if "sdar" in mt:
            return True
    return False


def _model_param_dtype(model) -> torch.dtype:
    """Dtype for SDPA bias / activations (match query). Unwraps DDP ``.module``.

    Prefer ``config.torch_dtype`` (matches bf16 training even when PEFT LoRA
    weights are fp32); else first floating-point parameter.
    """
    m = model
    if hasattr(m, "module"):
        m = m.module
    for cand in _iter_wrapped_model_candidates(model):
        cfg = getattr(cand, "config", None)
        if cfg is None:
            continue
        td = getattr(cfg, "torch_dtype", None)
        if isinstance(td, str):
            td = getattr(torch, td.rsplit(".", maxsplit=1)[-1], None)
        if td is not None and isinstance(td, torch.dtype) and td.is_floating_point:
            return td
    for p in m.parameters():
        if p.is_floating_point():
            return p.dtype
    return torch.float32


def prepare_diffusion_attention_mask(model, attention_mask):
    """
    Prepare ``attention_mask`` for diffusion RL forwards (aligned with
    ``wd1_grpo_trainer.RevDiffuGRPOTrainer._forward_with_mask`` and
    ``diffu_grpo_trainer.DiffuGRPOTrainer``).

    - **LLaDA2-MoE / SDAR (TraDo)**: return ``None`` so the model patch injects
      block-causal attention (a 2D padding mask would disable it).
    - **Dream**: convert 2D padding mask to SDPA key-padding bias ``[B, 1, 1, L]``.
    - **LLaDA 8B / 1.5 / others**: keep the standard 2D HF mask unchanged.
    """
    if attention_mask is None:
        return None
    if model_uses_block_causal_attention_injection(model):
        return None
    if not is_dream_model(model):
        return attention_mask
    if attention_mask.dtype == torch.bool:
        keep = attention_mask
    else:
        keep = attention_mask.bool()
    # SDPA requires attn_mask/bias dtype to match query (bf16 in training); float32
    # triggers: "invalid dtype for bias - should match query's dtype".
    dt = _model_param_dtype(model)
    min_val = torch.finfo(dt).min
    bias = (~keep).to(dtype=dt) * min_val
    return bias[:, None, None, :].to(device=attention_mask.device)


def completion_terminator_ids(tokenizer) -> set[int]:
    stop_ids = set()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        stop_ids.add(int(eos_id))

    # LLaDA2 chat templates close assistant turns with <|role_end|>, whereas
    # eos_token_id refers to <|endoftext|>. Ignoring role_end trains/scores
    # arbitrary diffusion tokens after an already complete response.
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        role_end_id = convert("<|role_end|>")
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if (
            role_end_id is not None
            and int(role_end_id) >= 0
            and (unk_id is None or int(role_end_id) != int(unk_id))
        ):
            stop_ids.add(int(role_end_id))

    return stop_ids



def warm_start_peft_adapter(
    model,
    adapter_path: Optional[str],
    *,
    device,
    logger: Optional[Callable[[str], None]] = None,
):
    """Load an existing LoRA policy as the active trainable adapter.

    Weights only: optimizer and scheduler state are reset. Returns
    ``(model, warm_started)``; pass ``peft_config=None`` to TRL when it is true.
    """
    path = str(adapter_path or "").strip()
    if not path:
        return model, False

    config_path = os.path.join(path, "adapter_config.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(
            "--init_adapter_path must point to a PEFT checkpoint containing "
            f"adapter_config.json: {path}"
        )

    from peft import PeftModel
    from rl.llada2_compat import patch_prepare_inputs_for_generation

    patch_prepare_inputs_for_generation(model)
    model = PeftModel.from_pretrained(
        model,
        path,
        is_trainable=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    if logger is not None:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger(
            f"[CLD] Warm-started trainable policy adapter from {path} "
            f"({trainable:,} trainable parameters)"
        )
    return model, True


def register_llada_logits_slice_hook(model, sequence_slice):
    """Slice LLaDA hidden states before its large vocabulary projection.

    The official LLaDA remote-code model has no ``logits_to_keep`` argument.
    Several RL losses need only a completion suffix (or one known position) but
    otherwise materialise ``[batch, prompt + completion, vocab]`` and discard
    most of it.  A pre-hook on the untied output head is mathematically exact:
    transformer attention still sees the complete sequence, while the tokenwise
    linear head is evaluated only for ``sequence_slice``.

    Returns a removable PyTorch hook, or ``None`` for non-LLaDA/tied-head
    models.  Callers must always remove a returned hook in ``finally``.
    """
    if not isinstance(sequence_slice, slice):
        raise TypeError("sequence_slice must be a slice")

    seen = set()
    for candidate in _iter_wrapped_model_candidates(model):
        if id(candidate) in seen:
            continue
        seen.add(id(candidate))
        config = getattr(candidate, "config", None)
        if (
            str(getattr(config, "model_type", "") or "").lower() != "llada"
            or bool(getattr(config, "weight_tying", False))
        ):
            continue

        get_output_embeddings = getattr(candidate, "get_output_embeddings", None)
        if not callable(get_output_embeddings):
            continue
        output_head = get_output_embeddings()
        if not isinstance(output_head, torch.nn.Module):
            continue

        def _slice_hidden_states(_module, args):
            if not args:
                return args
            hidden_states = args[0]
            if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 3:
                return args
            sliced = hidden_states[:, sequence_slice, :]
            if sliced.size(1) == hidden_states.size(1):
                return args
            return (sliced.contiguous(), *args[1:])

        return output_head.register_forward_pre_hook(_slice_hidden_states)
    return None



def sanitize_logits_for_sampling(
    logits: torch.Tensor,
    *,
    context: str = "generation",
    min_finite_fraction: float = 0.99,
) -> torch.Tensor:
    """Exclude sparse invalid vocabulary entries and reject collapsed rows.

    ``torch.argmax`` of an all-NaN row returns token 0, which is ``!`` in both
    pinned LLaDA2 tokenizers.  This helper is therefore used before every
    LLaDA2 sampling/softmax operation as well as by the training CE.
    """
    if not logits.is_floating_point() or logits.ndim < 1:
        raise TypeError("logits must be a floating-point tensor")
    vocab_size = int(logits.shape[-1])
    if vocab_size <= 0:
        raise ValueError("logits vocabulary dimension must be non-empty")

    finite = torch.isfinite(logits)
    if bool(finite.all()):
        return logits

    finite_counts = finite.sum(dim=-1)
    minimum = max(1, int(math.ceil(vocab_size * float(min_finite_fraction))))
    bad = finite_counts < minimum
    if bool(bad.any()):
        bad_indices = torch.nonzero(bad, as_tuple=False)
        preview = bad_indices[:8].detach().cpu().tolist()
        worst = int(finite_counts[bad].min().item())
        raise FloatingPointError(
            f"{context}: catastrophic non-finite logits in rows {preview}; "
            f"worst row has {worst}/{vocab_size} finite values "
            f"(required >= {minimum})."
        )

    # A non-finite entry must never win argmax or contribute softmax mass.
    return logits.masked_fill(~finite, torch.finfo(logits.dtype).min)



def apply_dream_logits_shift(logits, model):
    """
    Apply logits shift for Dream model if necessary.

    Dream model requires shifting logits: logits[:, :1] + logits[:, :-1]
    This is because Dream uses a different prediction paradigm than LLaDA.

    Args:
        logits: The logits tensor from model forward pass
        model: The model object (to detect if Dream model)

    Returns:
        torch.Tensor: Shifted logits if Dream model, unchanged otherwise
    """
    if is_dream_model(model):
        return torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
    return logits


def _get_model_name_or_path(model):
    """Extract _name_or_path from model config, handling PEFT wrappers."""
    cfg = getattr(model, "config", None)
    if cfg is not None:
        name = getattr(cfg, "_name_or_path", "")
        if name:
            return name
    if hasattr(model, "base_model"):
        inner = getattr(model.base_model, "model", model.base_model)
        cfg = getattr(inner, "config", None)
        if cfg is not None:
            name = getattr(cfg, "_name_or_path", "")
            if name:
                return name
    if hasattr(model, "peft_config"):
        pc = model.peft_config
        if isinstance(pc, dict):
            for v in pc.values():
                name = getattr(v, "base_model_name_or_path", "")
                if name:
                    return name
    return ""


def is_llada2_mini(model):
    """Detect LLaDA2 mini models that tend to exhaust gen budget before producing answer tags."""
    name = _get_model_name_or_path(model).lower()
    return "llada2" in name and "mini" in name


def prefill_answer_structure(
    x, tokenizer, prompt_length, gen_length, mask_id, reserve_tokens=48
):
    """
    Pre-fill answer closing structure at the end of the generation sequence.

    For models that produce verbose reasoning and run out of budget before
    writing <answer> tags.  The pre-filled non-mask tokens survive diffusion
    denoising (``x0 = where(mask, x0, x)``), guaranteeing the structure.

    Layout::

        [...reasoning tokens...][</reasoning>\\n<answer>\\n][MASK * N][\\n</answer>]

    The MASK positions in the answer content zone are denoised normally so the
    model can still produce an actual answer.
    """
    answer_prefix = "\n</reasoning>\n<answer>\n"
    answer_suffix = "\n</answer>"

    prefix_ids = tokenizer.encode(answer_prefix, add_special_tokens=False)
    suffix_ids = tokenizer.encode(answer_suffix, add_special_tokens=False)

    prefix_len = len(prefix_ids)
    suffix_len = len(suffix_ids)

    answer_content_space = reserve_tokens - prefix_len - suffix_len
    if answer_content_space < 8:
        answer_content_space = 8
    total_reserve = prefix_len + answer_content_space + suffix_len

    seq_end = prompt_length + gen_length
    reserve_start = seq_end - total_reserve

    if reserve_start <= prompt_length:
        return x  # not enough space, skip

    prefix_tensor = torch.tensor(prefix_ids, dtype=x.dtype, device=x.device)
    x[:, reserve_start : reserve_start + prefix_len] = prefix_tensor

    suffix_tensor = torch.tensor(suffix_ids, dtype=x.dtype, device=x.device)
    x[:, seq_end - suffix_len : seq_end] = suffix_tensor

    return x


def fix_lr_scheduler_after_deepspeed(trainer, state, *, label: str = "Trainer") -> None:
    """Rebuild LR scheduler when DeepSpeed changes optimizer param_groups count."""
    if trainer.optimizer is None or trainer.lr_scheduler is None:
        return
    base_lrs = getattr(trainer.lr_scheduler, "base_lrs", None)
    if base_lrs is None:
        return
    n_opt = len(trainer.optimizer.param_groups)
    n_base = len(base_lrs)
    if n_opt == n_base:
        return
    num_steps = int(
        getattr(state, "max_steps", 0) or getattr(trainer.args, "max_steps", 0) or 0
    )
    if num_steps <= 0:
        return
    print(
        f"[{label}] Rebuilding lr_scheduler: optimizer param_groups={n_opt}, "
        f"scheduler base_lrs={n_base} (DeepSpeed param-group mismatch)."
    )
    trainer.lr_scheduler = None
    trainer._created_lr_scheduler = False
    trainer.create_scheduler(num_training_steps=num_steps, optimizer=trainer.optimizer)


def register_deepspeed_scheduler_fix(trainer, *, label: str = "Trainer") -> None:
    """Register on_train_begin callback to fix LR scheduler / DeepSpeed param-group mismatch."""
    if getattr(trainer, "_deepspeed_scheduler_fix_added", False):
        return
    from transformers import TrainerCallback

    class _DeepSpeedSchedulerFix(TrainerCallback):
        def __init__(self, t):
            self._trainer = t

        def on_train_begin(self, args, state, control, **kwargs):
            fix_lr_scheduler_after_deepspeed(self._trainer, state, label=label)

    trainer.add_callback(_DeepSpeedSchedulerFix(trainer))
    trainer._deepspeed_scheduler_fix_added = True


def round_trainer_log_epoch(
    logs: MutableMapping[str, Any], *, decimals: int = 6
) -> MutableMapping[str, Any]:
    """Round ``epoch`` in trainer console/WandB logs for readable output."""
    if "epoch" in logs:
        logs["epoch"] = round(float(logs["epoch"]), decimals)
    return logs
