"""
OPSD core: trajectory remasking, generalized JSD, and sample judges.

Shared by :class:`OPSDTrainer` for teacher/student distillation steps and
binary reward gating across gsm8k / math / countdown / sudoku / code domains.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from rl.data_utils import is_equiv, last_boxed_only_string, remove_boxed
from rl.reward_func import (
    compute_score,
    extract_answer_sudoku,
    extract_xml_answer,
    validate_sudoku_solution,
    _extract_gsm8k_answer,
    _extract_math_answer,
)


def generalized_jsd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    beta: float = 0.5,
    reduction: str = "batchmean",
    top_k: Optional[int] = None,
    token_clip: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generalized JSD between student and teacher logits (d-OPSD Eq. 1)."""
    if top_k is not None and top_k > 0:
        _, teacher_top_k_indices = torch.topk(teacher_logits, k=top_k, dim=-1)
        _, student_top_k_indices = torch.topk(student_logits, k=top_k, dim=-1)
        student_top_k_mask = student_top_k_indices.unsqueeze(-1) == teacher_top_k_indices.unsqueeze(
            -2
        )
        top_k_overlap = student_top_k_mask.any(dim=-1).float().mean(dim=-1)
        student_logits = torch.gather(student_logits, dim=-1, index=teacher_top_k_indices)
        teacher_logits = torch.gather(teacher_logits, dim=-1, index=teacher_top_k_indices)
    else:
        top_k_overlap = torch.zeros(
            student_logits.shape[:-1], dtype=student_logits.dtype, device=student_logits.device
        )

    student_log_probs = F.log_softmax(student_logits, dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)

    if beta == 0:
        jsd = F.kl_div(student_log_probs, teacher_log_probs, reduction="none", log_target=True)
    elif beta == 1:
        jsd = F.kl_div(teacher_log_probs, student_log_probs, reduction="none", log_target=True)
    else:
        beta_t = torch.tensor(beta, dtype=student_log_probs.dtype, device=student_log_probs.device)
        mixture_log_probs = torch.logsumexp(
            torch.stack([student_log_probs + torch.log1p(-beta_t), teacher_log_probs + torch.log(beta_t)]),
            dim=0,
        )
        kl_teacher = F.kl_div(mixture_log_probs, teacher_log_probs, reduction="none", log_target=True)
        kl_student = F.kl_div(mixture_log_probs, student_log_probs, reduction="none", log_target=True)
        jsd = beta_t * kl_teacher + (1 - beta_t) * kl_student

    if token_clip is not None:
        clipped_mask = jsd > token_clip
        clip_ratio = clipped_mask.float().mean()
        jsd = jsd.clamp(max=token_clip)
    else:
        clip_ratio = torch.zeros((), dtype=jsd.dtype, device=jsd.device)

    if reduction == "batchmean":
        loss = jsd.sum() / jsd.size(0)
    elif reduction == "sum":
        loss = jsd.sum()
    elif reduction == "mean":
        loss = jsd.mean()
    else:
        loss = jsd
    return loss, clip_ratio, top_k_overlap


def _parse_gsm8k_answer(generation: str, answer: Any) -> Tuple[Any, bool]:
    parsed = _extract_gsm8k_answer(generation)
    if parsed is None:
        return None, False
    gt = str(answer).strip() if answer is not None else ""
    if parsed.strip() == gt:
        return parsed, True
    try:
        return parsed, float(parsed) == float(answer)
    except (TypeError, ValueError):
        return parsed, False


def _parse_math_answer(generation: str, answer: Any) -> Tuple[Any, bool]:
    """Same extractor as GRPO ``correctness_reward_func_math`` / eval ``parse_math_answers``."""
    parsed = _extract_math_answer(generation)
    try:
        gt = remove_boxed(last_boxed_only_string(str(answer)))
    except Exception:
        gt = None
    if not gt:
        m = re.search(r"<answer>(.*?)</answer>", str(answer), re.DOTALL)
        gt = m.group(1).strip() if m else None
        if gt:
            gt = _extract_math_answer(gt) or str(gt).strip()
    ok = parsed is not None and gt is not None and is_equiv(str(parsed), str(gt))
    return parsed, ok


def _parse_countdown_answer(generation: str, row: Dict[str, Any]) -> Tuple[Any, bool]:
    gt = {"target": row.get("target"), "numbers": row.get("numbers") or row.get("nums")}
    score = compute_score(generation, gt)
    return score, score >= 1.0 - 1e-5


def _parse_sudoku_answer(generation: str, row: Dict[str, Any]) -> Tuple[Any, float]:
    solution = extract_answer_sudoku(generation)
    puzzle = row.get("puzzle") or row.get("Puzzle")
    ground_truth = row.get("solution") or row.get("Solution")
    if solution is None:
        return None, 0.0
    acc = validate_sudoku_solution(solution, ground_truth, puzzle)
    return solution, float(acc)


def _parse_knights_answer(generation: str, row: Dict[str, Any]) -> Tuple[Any, bool]:
    from rl.reward_func import knights_knaves_reward_func

    ans = row.get("answer", "")
    rewards = knights_knaves_reward_func(
        prompts=[row.get("prompt", "")],
        completions=[[{"role": "assistant", "content": generation}]],
        answer=[ans],
    )
    score = float(rewards[0]) if rewards else 0.0
    return score, score >= 0.5


def _parse_code_answer(generation: str, row: Dict[str, Any]) -> Tuple[Any, bool]:
    from rl.reward_func import code_reward, get_code_format_reward

    comp = [[{"role": "assistant", "content": generation}]]
    fmt = get_code_format_reward(language="python")(completions=comp)
    exe = code_reward(completions=comp, test_list=[row.get("test_list")], func_name_pars=[row.get("func_name_pars")])
    score = float(fmt[0] or 0.0) + float(exe[0] or 0.0)
    return score, score >= 1.0 - 1e-5


def _parse_mc_answer(generation: str, row: Dict[str, Any]) -> Tuple[Any, bool]:
    from rl.reward_func import mc_reward_func

    comp = [[{"role": "assistant", "content": generation}]]
    rewards = mc_reward_func(
        prompts=[row.get("prompt", "")],
        completions=comp,
        answer=[row.get("answer")],
        choices=[row.get("choices")],
    )
    score = float(rewards[0]) if rewards else 0.0
    return score, score >= 0.7 - 1e-5


def _parse_guru_answer(generation: str, row: Dict[str, Any]) -> Tuple[Any, bool]:
    from rl.reward_func import guru_unified_reward_func

    comp = [[{"role": "assistant", "content": generation}]]
    rewards = guru_unified_reward_func(
        prompts=[row.get("prompt", "")],
        completions=comp,
        guru_data_source=[row.get("guru_data_source")],
        guru_reward_ground_truth=[row.get("guru_reward_ground_truth")],
        guru_extra_info=[row.get("guru_extra_info")],
    )
    score = float(rewards[0]) if rewards else 0.0
    return score, score >= 0.5 - 1e-5


def judge_opsd_sample(
    row: Dict[str, Any],
    completion_text: str,
    dataset_or_domain: Optional[str] = None,
) -> Tuple[Any, Any]:
    """
    Rule-based correctness for OPSD training gate (not RL reward).

    Returns:
        parsed_answer: domain-specific parse result
        is_correct: bool for most domains; float accuracy for sudoku
    """
    domain = (row.get("domain") or dataset_or_domain or "gsm8k").strip()
    if isinstance(domain, str) and domain.startswith("guru_"):
        domain = "guru"

    if domain in ("gsm8k",):
        return _parse_gsm8k_answer(completion_text, row.get("answer"))
    if domain in ("math",):
        return _parse_math_answer(completion_text, row.get("answer") or row.get("solution"))
    if domain in ("countdown",):
        return _parse_countdown_answer(completion_text, row)
    if domain in ("sudoku",):
        return _parse_sudoku_answer(completion_text, row)
    if domain in ("kodcode", "mbpp", "humaneval"):
        return _parse_code_answer(completion_text, row)
    if domain in ("knights_and_knaves",):
        return _parse_knights_answer(completion_text, row)
    if domain in ("guru",):
        return _parse_guru_answer(completion_text, row)
    if domain in ("mmlu", "mmlu_pro", "hellaswag", "arc_c", "arc_e", "gpqa"):
        return _parse_mc_answer(completion_text, row)

    # Fallback: gsm8k-style
    if row.get("answer") is not None:
        return _parse_gsm8k_answer(completion_text, row.get("answer"))
    return None, False


@torch.no_grad()
def generate_with_trajectory(
    model,
    prompt: torch.Tensor,
    *,
    steps: int = 128,
    gen_length: int = 256,
    block_length: int = 32,
    temperature: float = 0.0,
    cfg_scale: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    eos_token_id: int = 126081,
    apply_logits_shift: Optional[Callable[[torch.Tensor, Any], torch.Tensor]] = None,
    add_gumbel_noise_fn: Optional[Callable] = None,
    get_num_transfer_tokens_fn: Optional[Callable] = None,
    record_all_steps: bool = False,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Block diffusion generation with denoising trajectory (d-OPSD style)."""
    if add_gumbel_noise_fn is None:
        raise ValueError("add_gumbel_noise_fn is required")
    if get_num_transfer_tokens_fn is None:
        raise ValueError("get_num_transfer_tokens_fn is required")

    with torch.autocast(device_type=prompt.device.type, enabled=prompt.is_cuda):
        batch_size = prompt.shape[0]
        dtype = model.dtype
        x = torch.full(
            (batch_size, prompt.shape[1] + gen_length),
            mask_id,
            dtype=torch.long,
            device=model.device,
        )
        x[:, : prompt.shape[1]] = prompt.clone()
        prompt_index = torch.zeros_like(x, dtype=torch.bool)
        prompt_index[:, : prompt.shape[1]] = True

        assert gen_length % block_length == 0, "gen_length must divide block_length"
        num_blocks = gen_length // block_length
        steps_per_block = max(1, steps // num_blocks)
        trajectory: List[torch.Tensor] = []

        for num_block in range(num_blocks):
            start_idx = prompt.shape[1] + num_block * block_length
            end_idx = prompt.shape[1] + (num_block + 1) * block_length
            block_mask_index = x[:, start_idx:end_idx] == mask_id
            num_transfer_tokens = get_num_transfer_tokens_fn(block_mask_index, steps_per_block)

            for i in range(steps_per_block):
                mask_index = x == mask_id
                current_seq = x[0]
                eos_positions = (current_seq == eos_token_id).nonzero(as_tuple=True)[0]
                if eos_positions.numel() == 0:
                    should_append = True
                else:
                    first_eos_pos = eos_positions[0].item()
                    should_append = bool((current_seq[:first_eos_pos] == mask_id).any().item())
                if num_block == num_blocks - 1:
                    should_append = False
                if record_all_steps or should_append:
                    trajectory.append(x.clone())

                if cfg_scale > 0.0:
                    un_x = x.clone()
                    un_x[prompt_index] = mask_id
                    x_ = torch.cat([x, un_x], dim=0)
                    logits = model(x_).logits
                    if apply_logits_shift is not None:
                        logits = apply_logits_shift(logits, model)
                    logits, un_logits = torch.chunk(logits, 2, dim=0)
                    logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
                else:
                    logits = model(x).logits
                    if apply_logits_shift is not None:
                        logits = apply_logits_shift(logits, model)

                logits_with_noise = add_gumbel_noise_fn(logits, temperature=temperature, dtype=dtype)
                x0 = torch.argmax(logits_with_noise, dim=-1)

                if remasking == "low_confidence":
                    p = F.softmax(logits.to(dtype), dim=-1)
                    x0_p = torch.squeeze(
                        torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
                    )
                elif remasking == "random":
                    x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
                else:
                    raise NotImplementedError(remasking)

                x0_p[:, end_idx:] = -np.inf
                x0 = torch.where(mask_index, x0, x)
                confidence = torch.where(mask_index, x0_p, torch.full_like(x0_p, float("-inf")))

                transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
                for j in range(confidence.shape[0]):
                    num_tokens = int(num_transfer_tokens[j, i].item())
                    if num_tokens > 0:
                        _, select_index = torch.topk(confidence[j], k=num_tokens)
                        transfer_index[j, select_index] = True
                x[transfer_index] = x0[transfer_index]

        if record_all_steps and (not trajectory or not torch.equal(trajectory[-1], x)):
            trajectory.append(x.clone())
        return x, trajectory
