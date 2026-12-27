"""
Phase-1 block-size token selection for HiBlock.

Training (teacher): inject the stratified candidate digit token sequence directly.
Eval / inference: restrict to candidate token sequences (multi-token allowed, e.g. LLaDA ``16``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from rl.llada2_compat import (
    build_block_causal_mask,
    is_llada2_moe,
    is_sdar_model,
    set_sdar_eval_block_length,
)
from rl.trainers.hiblock_utils import (
    build_candidate_token_seqs,
    enforce_size_token_seqs,
    filter_prefix_free_candidates,
    max_prefix_tokens_from_seqs,
    resolve_block_size_from_token_seq,
    snap_infer_fallback,
    snap_to_candidate,
)
from rl.trainers.train_utils import apply_dream_logits_shift, prepare_diffusion_attention_mask


@dataclass
class _BlockSizeTrieNode:
    next: Dict[int, "_BlockSizeTrieNode"] = field(default_factory=dict)
    block_size: Optional[int] = None


def _build_block_size_trie(seq_map: dict[int, list[int]]) -> _BlockSizeTrieNode:
    root = _BlockSizeTrieNode()
    for b, seq in seq_map.items():
        node = root
        for tid in seq:
            node = node.next.setdefault(int(tid), _BlockSizeTrieNode())
        node.block_size = int(b)
    return root


def _forward_logits_at_append_position(
    model,
    prefix_ids: torch.Tensor,
    *,
    mask_id: int,
    prompt_mask: Optional[torch.Tensor] = None,
    cfg_scale: float = 0.0,
) -> torch.Tensor:
    """Logits predicting the next token after ``prefix_ids``, shape [bs, vocab]."""
    device = prefix_ids.device
    bs, cur_len = prefix_ids.shape
    x = torch.full((bs, cur_len + 1), int(mask_id), dtype=torch.long, device=device)
    x[:, :cur_len] = prefix_ids

    attention_mask_full = None
    if prompt_mask is not None:
        pm = prompt_mask.bool()
        if pm.shape[1] < cur_len:
            extra = torch.ones(bs, cur_len - pm.shape[1], dtype=torch.bool, device=device)
            pm = torch.cat([pm, extra], dim=1)
        elif pm.shape[1] > cur_len:
            pm = pm[:, :cur_len]
        gen_mask = torch.ones(bs, 1, dtype=torch.bool, device=device)
        attention_mask_full = torch.cat([pm, gen_mask], dim=1)

    prompt_index = x != int(mask_id)

    try:
        if is_sdar_model(model):
            set_sdar_eval_block_length(model, 1)
    except Exception:
        pass

    if float(cfg_scale) > 0.0:
        un_x = x.clone()
        un_x[prompt_index] = int(mask_id)
        x_ = torch.cat([x, un_x], dim=0)
        attn = None
        if attention_mask_full is not None:
            attn = torch.cat([attention_mask_full, attention_mask_full], dim=0)
        attn = prepare_diffusion_attention_mask(model, attn)
        if is_llada2_moe(model):
            attn = build_block_causal_mask(
                x_.shape[0], x_.shape[1], 1, x_.device
            )
        logits = model(x_, attention_mask=attn).logits
        if logits is None:
            raise RuntimeError("model forward returned logits=None")
        logits = apply_dream_logits_shift(logits, model)
        logits, un_logits = torch.chunk(logits, 2, dim=0)
        logits = un_logits + (float(cfg_scale) + 1.0) * (logits - un_logits)
    else:
        attn = prepare_diffusion_attention_mask(model, attention_mask_full)
        if is_llada2_moe(model):
            attn = build_block_causal_mask(
                x.shape[0], x.shape[1], 1, x.device
            )
        logits = model(x, attention_mask=attn).logits
        if logits is None:
            raise RuntimeError("model forward returned logits=None")
        logits = apply_dream_logits_shift(logits, model)

    return logits[:, cur_len, :]


def _pick_allowed_token(
    logits_row: torch.Tensor,
    allowed: Sequence[int],
    *,
    temperature: float,
) -> int:
    """Pick among *allowed* size-prefix token ids only.

    Phase-1 only needs the handful of candidate digit tokens.  Requiring 99% of
    the full vocabulary to be finite (via ``sanitize_logits_for_sampling``) is
    the wrong check here: a dense LLaDA-8B eval forward can transiently produce
    an all-NaN vocab row under long prompts, and should fall back to the infer
    size rather than abort the whole training job.
    """
    if not allowed:
        raise ValueError("phase1 pick requires a non-empty allowed token set")
    allowed_ids = torch.tensor(
        [int(t) for t in allowed], device=logits_row.device, dtype=torch.long
    )
    sub = logits_row.float().index_select(-1, allowed_ids)
    finite = torch.isfinite(sub)
    if not bool(finite.any()):
        raise FloatingPointError(
            "hiblock phase1 pick: all allowed candidate logits are non-finite "
            f"(allowed={list(map(int, allowed))})"
        )
    if not bool(finite.all()):
        sub = sub.masked_fill(~finite, torch.finfo(sub.dtype).min)
    temp = float(temperature)
    if temp > 0:
        pick = torch.multinomial(F.softmax(sub / temp, dim=-1), num_samples=1).item()
    else:
        pick = int(sub.argmax().item())
    return int(allowed_ids[pick].item())


def _decode_size_prefix(
    model,
    prompt: torch.Tensor,
    *,
    root: _BlockSizeTrieNode,
    seq_map: dict[int, list[int]],
    max_len: int,
    mask_id: int,
    prompt_mask: Optional[torch.Tensor],
    temperature: float,
    cfg_scale: float,
    infer_fallback_block_size: int,
    tokenizer,
    candidates: Sequence[int],
) -> Tuple[List[int], int, bool]:
    """Greedy / sampled decode of one size-prefix token sequence."""
    raw_cands = [int(c) for c in candidates if int(c) > 0]
    cands = filter_prefix_free_candidates(tokenizer, raw_cands)
    if not cands:
        cands = raw_cands
    fb = snap_infer_fallback(cands, infer_fallback_block_size)
    prefix = prompt
    pm = prompt_mask
    node = root
    chosen: List[int] = []

    for _ in range(max_len):
        if not node.next:
            break
        logits = _forward_logits_at_append_position(
            model,
            prefix,
            mask_id=int(mask_id),
            prompt_mask=pm,
            cfg_scale=float(cfg_scale),
        )
        tid = _pick_allowed_token(logits[0], sorted(node.next.keys()), temperature=temperature)
        child = node.next[tid]
        chosen.append(tid)

        if child.block_size is not None and child.next:
            cont_logits = _forward_logits_at_append_position(
                model,
                torch.cat(
                    [prefix, torch.tensor([[tid]], device=prefix.device, dtype=prefix.dtype)],
                    dim=1,
                ),
                mask_id=int(mask_id),
                prompt_mask=pm,
                cfg_scale=float(cfg_scale),
            )
            cont_allowed = sorted(child.next.keys())
            cont_tid = _pick_allowed_token(
                cont_logits[0], cont_allowed, temperature=temperature
            )
            cont_child = child.next[cont_tid]
            stop_score = logits[0, tid]
            cont_score = cont_logits[0, cont_tid]
            if cont_child.block_size is not None and cont_score > stop_score:
                chosen.append(cont_tid)
                node = cont_child
                break
            block_size = int(child.block_size)
            prefix = torch.cat(
                [prefix, torch.tensor([[tid]], device=prefix.device, dtype=prefix.dtype)],
                dim=1,
            )
            return chosen, block_size, False

        node = child
        prefix = torch.cat(
            [prefix, torch.tensor([[tid]], device=prefix.device, dtype=prefix.dtype)],
            dim=1,
        )
        if pm is not None:
            pm = torch.cat(
                [pm, torch.ones(1, 1, dtype=pm.dtype, device=pm.device)],
                dim=1,
            )
        if node.block_size is not None and not node.next:
            return chosen, int(node.block_size), False

    if chosen:
        b, used_fb = resolve_block_size_from_token_seq(
            tokenizer,
            chosen,
            cands,
            token_seq_map=seq_map,
            infer_fallback_block_size=infer_fallback_block_size,
        )
        return chosen, int(snap_to_candidate(b, cands)), used_fb
    return [], int(fb), True


@torch.no_grad()
def select_size_tokens_constrained(
    model,
    prompt: torch.Tensor,
    tokenizer,
    candidates: Sequence[int],
    *,
    mask_id: int,
    prompt_mask: Optional[torch.Tensor] = None,
    temperature: float = 0.0,
    cfg_scale: float = 0.0,
    infer_fallback_block_size: int = 8,
) -> Tuple[torch.Tensor, List[int], List[bool]]:
    """
    Pick the size-prefix token sequence by argmax (or sample) over candidate sequences.
    Supports multi-token encodings (e.g. ``16`` -> two tokens on LLaDA).
    """
    device = prompt.device
    bs = int(prompt.shape[0])
    raw_cands = [int(c) for c in candidates if int(c) > 0]
    cands = filter_prefix_free_candidates(tokenizer, raw_cands)
    if not cands:
        cands = raw_cands
    seq_map = build_candidate_token_seqs(tokenizer, cands)
    max_len = max_prefix_tokens_from_seqs(seq_map)
    fb = snap_infer_fallback(cands, infer_fallback_block_size)

    size_tokens = torch.zeros(bs, max_len, dtype=torch.long, device=device)
    block_sizes: List[int] = []
    used_fallback: List[bool] = []

    if not seq_map:
        block_sizes = [fb] * bs
        used_fallback = [True] * bs
        enforce_size_token_seqs(
            size_tokens,
            block_sizes,
            seq_map,
            infer_fallback_block_size=infer_fallback_block_size,
        )
        return size_tokens, block_sizes, used_fallback

    root = _build_block_size_trie(seq_map)

    for i in range(bs):
        try:
            seq, b, used_fb = _decode_size_prefix(
                model,
                prompt[i : i + 1],
                root=root,
                seq_map=seq_map,
                max_len=max_len,
                mask_id=int(mask_id),
                prompt_mask=prompt_mask[i : i + 1] if prompt_mask is not None else None,
                temperature=float(temperature),
                cfg_scale=float(cfg_scale),
                infer_fallback_block_size=infer_fallback_block_size,
                tokenizer=tokenizer,
                candidates=cands,
            )
        except FloatingPointError as err:
            # Fail closed for LLaDA2-MoE; other supported families may use the
            # configured inference fallback for an isolated non-finite row.
            if is_llada2_moe(model):
                raise
            print(
                f"[HiBlock phase1] non-finite size logits on row {i}; "
                f"using infer_fallback={fb}. detail={err}"
            )
            seq, b, used_fb = [], fb, True
        except Exception:
            seq, b, used_fb = [], fb, True
        block_sizes.append(int(snap_to_candidate(b, cands)))
        used_fallback.append(bool(used_fb))
        for j, tid in enumerate(seq[:max_len]):
            size_tokens[i, j] = int(tid)

    enforce_size_token_seqs(
        size_tokens,
        block_sizes,
        seq_map,
        infer_fallback_block_size=infer_fallback_block_size,
    )
    return size_tokens, block_sizes, used_fallback


def teacher_size_tokens_from_forced(
    forced_block_sizes: Sequence[int],
    candidates: Sequence[int],
    token_seq_map: dict[int, list[int]],
    *,
    device: torch.device,
) -> Tuple[torch.Tensor, List[int]]:
    """Training: inject stratified block-size token sequences."""
    cands = [int(c) for c in candidates]
    max_len = max_prefix_tokens_from_seqs(token_seq_map)
    block_sizes = [snap_to_candidate(int(b), cands) for b in forced_block_sizes]
    size_tokens = torch.zeros(len(block_sizes), max_len, dtype=torch.long, device=device)
    enforce_size_token_seqs(size_tokens, block_sizes, token_seq_map, infer_fallback_block_size=8)
    return size_tokens, block_sizes


@torch.no_grad()
def candidate_action_probs(
    model,
    prompt: torch.Tensor,
    tokenizer,
    candidates: Sequence[int],
    *,
    mask_id: int,
    prompt_mask: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    cfg_scale: float = 0.0,
) -> Tuple[torch.Tensor, List[int]]:
    """Exact probability of every candidate under the constrained phase-1 decoder.

    Returns (probs [bs, n_candidates], candidates). The decoder walks a token trie and samples
    softmax(logits / T) over the allowed children at each node, so a candidate's probability is
    the product along its path. This needs a prefix-free code: the stop-or-continue rule used
    when one candidate prefixes another is a logit comparison, not a distribution.
    """
    cands = [int(c) for c in candidates if int(c) > 0]
    seq_map = build_candidate_token_seqs(tokenizer, cands)
    if sorted(filter_prefix_free_candidates(tokenizer, cands)) != sorted(cands) or len(seq_map) != len(cands):
        raise ValueError(
            f"candidate_action_probs needs a prefix-free, fully encodable candidate set, got {cands}"
        )
    temp = float(temperature)
    if temp <= 0:
        raise ValueError("candidate_action_probs needs temperature > 0")
    root = _build_block_size_trie(seq_map)
    bs = int(prompt.shape[0])
    col = {c: i for i, c in enumerate(cands)}
    probs = torch.zeros(bs, len(cands), dtype=torch.float64, device=prompt.device)

    def walk(node: _BlockSizeTrieNode, prefix: torch.Tensor, reach: torch.Tensor) -> None:
        if node.block_size is not None:
            probs[:, col[int(node.block_size)]] = reach
            return
        allowed = sorted(node.next.keys())
        if len(allowed) == 1:
            branch = torch.ones(bs, 1, dtype=torch.float64, device=prompt.device)
        else:
            logits = _forward_logits_at_append_position(
                model, prefix, mask_id=int(mask_id), prompt_mask=prompt_mask, cfg_scale=float(cfg_scale)
            )
            ids = torch.tensor(allowed, device=logits.device, dtype=torch.long)
            sub = logits.float().index_select(-1, ids)
            if not bool(torch.isfinite(sub).all()):
                raise FloatingPointError("candidate_action_probs: non-finite candidate logits")
            branch = F.softmax(sub.double() / temp, dim=-1)
        for j, tid in enumerate(allowed):
            step = torch.full((bs, 1), int(tid), dtype=prefix.dtype, device=prefix.device)
            walk(node.next[tid], torch.cat([prefix, step], dim=1), reach * branch[:, j])

    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        walk(root, prompt, torch.ones(bs, dtype=torch.float64, device=prompt.device))
    finally:
        if was_training:
            model.train()
    return probs, cands
