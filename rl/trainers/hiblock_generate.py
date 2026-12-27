"""
Two-phase HiBlock generation:

  Phase 1: predict block-size prefix token(s)
  Phase 2: block_length=chosen size, generate remaining completion body
"""

from __future__ import annotations

from collections import defaultdict
from inspect import signature, Parameter
from typing import Callable, List, Optional, Sequence, Tuple

import torch

from rl.trainers.hiblock_phase1 import (
    select_size_tokens_constrained,
    teacher_size_tokens_from_forced,
)
from rl.trainers.hiblock_utils import (
    build_candidate_token_seqs,
    enforce_size_token_seqs,
    max_prefix_tokens_from_seqs,
    resolve_block_size_from_token_seq,
    snap_to_candidate,
)
from rl.llada2_compat import (
    is_llada2_moe,
    is_sdar_model,
    set_sdar_eval_block_length,
)

GenerateFn = Callable[..., torch.Tensor]


def _accepts_kwarg(fn: Callable, name: str) -> bool:
    """True if ``fn`` has ``name`` or a ``**kwargs`` catch-all."""
    try:
        sig = signature(fn)
    except (TypeError, ValueError):
        return False
    if name in sig.parameters:
        return True
    return any(p.kind == Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _completion_pad_id(tokenizer, mask_id: Optional[int] = None) -> int:
    pid = getattr(tokenizer, "pad_token_id", None)
    if pid is not None:
        return int(pid)
    if mask_id is not None:
        return int(mask_id)
    return 0


def generate_two_phase(
    *,
    generate_fn: GenerateFn,
    model,
    prompt: torch.Tensor,
    total_gen_length: int,
    steps: int,
    tokenizer,
    candidates: Sequence[int],
    forced_block_sizes: Optional[List[int]] = None,
    teacher_force_size_token: bool = True,
    fallback_block_size: int = 32,
    infer_fallback_block_size: int = 8,
    phase1_mode: str = "auto",
    mask_id: Optional[int] = None,
    temperature: float = 0.0,
    cfg_scale: float = 0.0,
    prompt_mask: Optional[torch.Tensor] = None,
    **gen_kwargs,
) -> Tuple[torch.Tensor, List[int], List[bool]]:
    """
    Returns (prompt_and_completion_ids, per_sample_block_sizes_used_for_phase2).

    ``total_gen_length`` includes the size-prefix tokens (1+ tokens depending on candidate).
    """
    cands = [int(c) for c in candidates]
    seq_map = build_candidate_token_seqs(tokenizer, cands)
    max_prefix = max_prefix_tokens_from_seqs(seq_map)
    if int(total_gen_length) < max_prefix + 1:
        raise ValueError(
            f"total_gen_length must be >= {max_prefix + 1} "
            f"(size prefix + at least one body token)."
        )

    body_len = int(total_gen_length) - max_prefix
    bs, prompt_len = prompt.shape
    device = prompt.device

    # Optional global row indices for d2-StepMerge trajectory scatter
    # (passed through from D2GRPOTrainer._generate_and_score_completions).
    base_scatter = gen_kwargs.pop("d2_scatter_indices", None)
    # DiffuGRPO / GDSD / WD1 generate() do not take d2_*; only pass when supported.
    pass_d2_scatter = _accepts_kwarg(generate_fn, "d2_scatter_indices")
    try:
        _gen_sig = signature(generate_fn)
        _gen_has_var_kw = any(
            p.kind == Parameter.VAR_KEYWORD for p in _gen_sig.parameters.values()
        )
        _gen_named = set(_gen_sig.parameters)
    except (TypeError, ValueError):
        _gen_has_var_kw = True
        _gen_named = set()

    def _filter_gen_kw(kw: dict) -> dict:
        if _gen_has_var_kw:
            return kw
        return {k: v for k, v in kw.items() if k in _gen_named}

    def _run_gen(
        gen_length,
        block_length,
        in_prompt,
        in_mask,
        n_steps,
        local_idxs=None,
        d2_skip_scatter: bool = False,
    ):
        try:
            bl = int(block_length)
            # LLaDA2 generation passes an explicit block-causal mask.  Do not
            # mutate the fallback mask here: the last rollout candidate used
            # to leak into the optimizer forward that followed generation.
            if is_sdar_model(model):
                set_sdar_eval_block_length(model, bl)
        except Exception:
            pass
        kw = dict(gen_kwargs)
        if in_mask is not None:
            kw["prompt_mask"] = in_mask
        if pass_d2_scatter and (not d2_skip_scatter) and local_idxs is not None:
            if base_scatter is not None:
                kw["d2_scatter_indices"] = [int(base_scatter[j]) for j in local_idxs]
            else:
                kw["d2_scatter_indices"] = [int(j) for j in local_idxs]
        else:
            kw.pop("d2_scatter_indices", None)
        kw = _filter_gen_kw(kw)
        return generate_fn(
            model,
            in_prompt,
            gen_length=gen_length,
            block_length=block_length,
            steps=n_steps,
            **kw,
        )

    mode = str(phase1_mode or "auto").lower()
    block_sizes: List[int] = []
    used_infer_fallback: List[bool] = []
    phase1_generation_steps = 0

    if forced_block_sizes is not None and mode in ("auto", "teacher"):
        size_tokens, block_sizes = teacher_size_tokens_from_forced(
            forced_block_sizes,
            cands,
            seq_map,
            device=device,
        )
        used_infer_fallback = [False] * len(block_sizes)
    elif forced_block_sizes is None and mode in ("auto", "constrained_logits"):
        if mask_id is None:
            from rl.trainers.train_utils import get_mask_id

            mask_id = get_mask_id(tokenizer=tokenizer, model=model)
        size_tokens, block_sizes, used_infer_fallback = select_size_tokens_constrained(
            model,
            prompt,
            tokenizer,
            cands,
            mask_id=int(mask_id),
            prompt_mask=prompt_mask,
            temperature=float(temperature),
            cfg_scale=float(cfg_scale),
            infer_fallback_block_size=int(infer_fallback_block_size),
        )
    else:
        steps_p1 = max(1, int(steps) // max(1, int(total_gen_length)))
        phase1_generation_steps = steps_p1
        p1_out = _run_gen(
            max_prefix,
            1,
            prompt,
            prompt_mask,
            steps_p1,
            local_idxs=list(range(bs)),
            d2_skip_scatter=True,
        )
        size_tokens = p1_out[:, -max_prefix:].clone()
        for i in range(bs):
            if forced_block_sizes is not None:
                b = snap_to_candidate(int(forced_block_sizes[i]), cands)
                block_sizes.append(b)
                used_infer_fallback.append(False)
            else:
                b, fb_used = resolve_block_size_from_token_seq(
                    tokenizer,
                    [int(size_tokens[i, j].item()) for j in range(max_prefix)],
                    cands,
                    token_seq_map=seq_map,
                    infer_fallback_block_size=int(infer_fallback_block_size),
                )
                block_sizes.append(int(snap_to_candidate(b, cands)))
                used_infer_fallback.append(bool(fb_used))
        enforce_size_token_seqs(
            size_tokens,
            block_sizes,
            seq_map,
            infer_fallback_block_size=int(infer_fallback_block_size),
        )

    body_slices: List[Optional[torch.Tensor]] = [None] * bs
    groups: dict[int, list[int]] = defaultdict(list)
    for j, b in enumerate(block_sizes):
        groups[int(b)].append(j)

    # Teacher injection and constrained-logit selection do not call the diffusion
    # generator, so they must not reduce the phase-2 denoising budget.
    steps_body = max(1, int(steps) - phase1_generation_steps)
    for b, idxs in groups.items():
        plen = len(seq_map.get(int(b), [1]))
        idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
        sub_prompt = prompt.index_select(0, idx_t)
        sub_size = size_tokens.index_select(0, idx_t)[:, :plen]
        sub_ext = torch.cat([sub_prompt, sub_size], dim=1)
        sub_mask = (
            prompt_mask.index_select(0, idx_t) if prompt_mask is not None else None
        )
        if sub_mask is not None:
            sub_mask = torch.cat(
                [
                    sub_mask,
                    torch.ones(len(idxs), plen, dtype=sub_mask.dtype, device=device),
                ],
                dim=1,
            )
        sub_out = _run_gen(
            body_len, int(b), sub_ext, sub_mask, steps_body, local_idxs=idxs
        )
        # Clone per row so the full group tensor can be freed immediately.
        for li, gi in enumerate(idxs):
            body_slices[gi] = sub_out[li : li + 1, -body_len:].clone()
        del sub_out, sub_prompt, sub_size, sub_ext, sub_mask, idx_t

    missing = [i for i, s in enumerate(body_slices) if s is None]
    if missing:
        fb = snap_to_candidate(int(fallback_block_size), candidates)
        plen = len(seq_map.get(int(fb), [1]))
        idx_t = torch.tensor(missing, dtype=torch.long, device=device)
        sub_prompt = prompt.index_select(0, idx_t)
        sub_size = size_tokens.index_select(0, idx_t)[:, :plen]
        sub_ext = torch.cat([sub_prompt, sub_size], dim=1)
        sub_mask = (
            prompt_mask.index_select(0, idx_t) if prompt_mask is not None else None
        )
        if sub_mask is not None:
            sub_mask = torch.cat(
                [
                    sub_mask,
                    torch.ones(len(missing), plen, dtype=sub_mask.dtype, device=device),
                ],
                dim=1,
            )
        sub_out = _run_gen(
            body_len, int(fb), sub_ext, sub_mask, steps_body, local_idxs=missing
        )
        for li, gi in enumerate(missing):
            body_slices[gi] = sub_out[li : li + 1, -body_len:].clone()
            block_sizes[gi] = int(fb)
        del sub_out, sub_prompt, sub_size, sub_ext, sub_mask, idx_t

    full_rows: List[torch.Tensor] = []
    pad_id = _completion_pad_id(tokenizer, mask_id)
    target_comp_len = int(total_gen_length)
    for i in range(bs):
        b = int(block_sizes[i])
        plen = len(seq_map.get(b, size_tokens[i, :1].tolist()))
        prefix = size_tokens[i : i + 1, :plen]
        completion = torch.cat([prefix, body_slices[i]], dim=1)
        body_slices[i] = None
        if completion.shape[1] < target_comp_len:
            pad = torch.full(
                (1, target_comp_len - completion.shape[1]),
                pad_id,
                dtype=completion.dtype,
                device=device,
            )
            completion = torch.cat([completion, pad], dim=1)
        row = torch.cat([prompt[i : i + 1], completion], dim=1)
        full_rows.append(row)
    full = torch.cat(full_rows, dim=0)
    del full_rows, body_slices, size_tokens
    return full, block_sizes, used_infer_fallback
