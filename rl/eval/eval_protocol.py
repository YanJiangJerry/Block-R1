"""
Shared eval protocol for in-training callbacks and ``rl/eval/eval.py``.

Training-time eval uses the same prompts, generation hyper-parameters, and
``parse_and_get_acc`` scoring as final benchmark testing (wd1 / d1 / GRPO).
Only the subsample size differs (smaller during training for speed).
"""

from __future__ import annotations

import re
from typing import Any, Optional

_B1_BLOCK_SUFFIX = (
    "\n\nAppend the tag \\block directly to the end of the last sentence "
    "of each reasoning step without starting a new line."
)

# Domains with dedicated ``*_SYSTEM_PROMPT_BLOCK`` in ``rl/eval/``.
_B1_FULL_BLOCK_PROMPT_DOMAINS = frozenset({"gsm8k", "math", "countdown"})
# Other reasoning/code domains: append ``\\block`` instruction to the default prompt.
_B1_SUFFIX_PROMPT_DOMAINS = frozenset(
    {"sudoku", "kodcode", "mbpp", "humaneval", "knights_and_knaves"}
)


def is_b1_trainer_type(trainer_type: str) -> bool:
    """True for ``b1_d1``, ``r1_b1_wd1``, ``block_grpo_b1_d1``, etc."""
    return bool(re.search(r"(^|_)b1_", str(trainer_type or "").lower()))


def is_opsd_trainer_type(trainer_type: str) -> bool:
    """True for ``opsd``, ``b1_opsd``, etc."""
    return "opsd" in str(trainer_type or "").lower()


def resolve_opsd_eval_system_prompt(dataset_name: str) -> Optional[str]:
    """
    OPSD in-training eval should use the same system prompt as OPSD training
    (not the benchmark ESPO/default eval prompts).
    """
    dn = str(dataset_name or "").lower()
    if dn in ("gsm8k", "math"):
        from rl.data_utils import OPSD_GSM_SYSTEM_PROMPT

        return OPSD_GSM_SYSTEM_PROMPT.strip()
    if dn == "countdown":
        from rl.data_utils import OPSD_CTD_SYSTEM_PROMPT

        return str(OPSD_CTD_SYSTEM_PROMPT).strip()
    if dn == "sudoku":
        from rl.data_utils import OPSD_SUDOKU_SYSTEM_PROMPT

        return OPSD_SUDOKU_SYSTEM_PROMPT.strip()
    return None


def tokenize_eval_prompts(
    tokenizer,
    prompts,
    *,
    max_prompt_tokens: Optional[int] = None,
):
    """Left-pad and optionally left-truncate eval prompts.

    Longest-pad without a cap (GPQA DNA rows, HumanEval+tests) can blow ROCm
    LLaDA eager generate. Left truncation keeps the chat generation suffix.
    Override via ``EVAL_MAX_PROMPT_TOKENS`` (or ``GPQA_MAX_PROMPT_TOKENS``).
    """
    import os

    if max_prompt_tokens is None:
        max_prompt_tokens = int(
            os.environ.get(
                "EVAL_MAX_PROMPT_TOKENS",
                os.environ.get("GPQA_MAX_PROMPT_TOKENS", "768"),
            )
        )
    prev_trunc_side = getattr(tokenizer, "truncation_side", "right")
    tokenizer.truncation_side = "left"
    try:
        return tokenizer(
            prompts,
            padding_side="left",
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=int(max_prompt_tokens),
        ).input_ids
    finally:
        tokenizer.truncation_side = prev_trunc_side


def make_eval_subsample_indices(
    n: int, subsample: int, eval_seed: Optional[int] = None
):
    """Reproducible subsample indices (``-1`` = use full set)."""
    import numpy as np

    if subsample == -1:
        return np.arange(n)
    rng = np.random.default_rng(eval_seed)
    return rng.choice(n, subsample, replace=False)


# Fixed 256-test subset aligned with GDSD ``math_eval/eval.py`` (``init_seed(42)``,
# ``SudokuDataset(subsample=256)`` on ``dataset/4x4_test_sudoku.csv``).
SUDOKU_GDSD_EVAL_SUBSAMPLE = 256


def resolve_sudoku_eval_subsample_indices(n: int, subsample: int):
    """
    Sudoku benchmark subsample aligned with GDSD.

    When ``subsample == 256``, load the canonical index list (same 256 puzzles as
    GDSD eval). Other sizes fall back to ``make_eval_subsample_indices``; ``-1`` uses
    the full test set.
    """
    import json
    import os

    import numpy as np

    if subsample == -1:
        return np.arange(n)
    if subsample == SUDOKU_GDSD_EVAL_SUBSAMPLE:
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "dataset",
            "sudoku_eval_256_indices.json",
        )
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        indices = np.array(payload["indices"], dtype=np.int64)
        if len(indices) != SUDOKU_GDSD_EVAL_SUBSAMPLE:
            raise ValueError(
                f"Expected {SUDOKU_GDSD_EVAL_SUBSAMPLE} sudoku eval indices, got {len(indices)}"
            )
        if n != 500:
            raise ValueError(
                f"Sudoku GDSD eval indices require 500 test rows, got n={n}"
            )
        if indices.max() >= n or indices.min() < 0:
            raise ValueError("Sudoku GDSD eval indices out of range for test set")
        return indices
    return make_eval_subsample_indices(n, subsample, eval_seed=42)


def resolve_b1_eval_system_prompt(
    dataset_name: str,
    default_prompt: str = "",
) -> Optional[str]:
    """
    ``\\block``-aware system prompt for in-training b1 eval (aligns with b1 training).
    Returns ``None`` when this dataset should keep the benchmark default prompt.
    """
    dn = str(dataset_name or "").lower()
    if dn in _B1_FULL_BLOCK_PROMPT_DOMAINS:
        if dn == "gsm8k":
            from rl.eval.gsm8k import GSM_SYSTEM_PROMPT_BLOCK

            return GSM_SYSTEM_PROMPT_BLOCK
        if dn == "math":
            from rl.eval.math500 import MATH500_SYSTEM_PROMPT_BLOCK

            return MATH500_SYSTEM_PROMPT_BLOCK
        if dn == "countdown":
            from rl.eval.countdown import CTD_SYSTEM_PROMPT_BLOCK

            return CTD_SYSTEM_PROMPT_BLOCK
    if dn in _B1_SUFFIX_PROMPT_DOMAINS:
        base = str(default_prompt or "")
        if not base.strip():
            from rl.trainers.block_grpo_utils import resolve_eval_system_prompt_for_domain

            base = str(resolve_eval_system_prompt_for_domain(dn) or "")
        if "\\block" in base:
            return base
        return base + _B1_BLOCK_SUFFIX
    return None

# Faster in-training checks; final test uses full benchmark sets (see eval.py).
TRAINING_EVAL_SUBSAMPLE: dict[str, int] = {
    "countdown": -1,
    "sudoku": 256,
    "mbpp": -1,
    "humaneval": -1,
    "kodcode": -1,
    "knights_and_knaves": -1,
    "math": -1,
    "gsm8k": 500,
    "mmlu": 100,
    "mmlu_pro": 100,
    "hellaswag": 100,
    "arc_c": 100,
    "arc_e": 100,
    "gpqa": 100,
}

# Matches ``rl/eval/eval.py`` ``num_evals`` defaults.
FINAL_EVAL_SUBSAMPLE: dict[str, int] = {
    "gsm8k": -1,
    "math": -1,
    "countdown": -1,
    "mbpp": -1,
    "humaneval": -1,
    "sudoku": 256,
    "kodcode": -1,
    "mmlu": -1,
    "mmlu_pro": -1,
    "hellaswag": -1,
    "arc_c": -1,
    "arc_e": -1,
    "gpqa": -1,
    "knights_and_knaves": -1,
}


def build_eval_dataset_kwargs(
    dataset_name: str,
    *,
    seed: int = 42,
    subsample: Optional[int] = None,
    num_examples: int = 0,
    for_training: bool = False,
    trainer_type: Optional[str] = None,
    block_grpo_protocol_line: Optional[str] = None,
) -> dict[str, Any]:
    """
    Build kwargs for ``GSM8KDataset`` and siblings.

    Uses each dataset class's default ``system_prompt`` (same as legacy ``eval.py``)
    unless ``trainer_type`` is a b1 variant — then applies ``\\block`` prompts so
    eval matches b1 training / ``dynamic_generate`` (in-training and final test).

    OPSD trainers use d-OPSD training prompts during in-training eval only.
    Final benchmark testing (``eval.py`` / ``start_eval_all.sh``) keeps defaults.
    """
    if subsample is None:
        subsample = (
            TRAINING_EVAL_SUBSAMPLE.get(dataset_name, -1)
            if for_training
            else FINAL_EVAL_SUBSAMPLE.get(dataset_name, -1)
        )
    kwargs: dict[str, Any] = dict(
        subsample=subsample,
        num_examples=num_examples,
        add_reasoning=True,
        eval_seed=seed,
    )
    # In-training OPSD (including b1_opsd / block_grpo_opsd) must match OPSD
    # training prompts. Prefer this over b1 ``\block`` prompts when for_training.
    # Final benchmark eval keeps b1 prompts for b1_* (and defaults otherwise).
    if for_training and is_opsd_trainer_type(str(trainer_type or "")):
        opsd_sp = resolve_opsd_eval_system_prompt(dataset_name)
        if opsd_sp is not None:
            kwargs["system_prompt"] = opsd_sp
    elif is_b1_trainer_type(str(trainer_type or "")):
        b1_sp = resolve_b1_eval_system_prompt(dataset_name)
        if b1_sp is not None:
            kwargs["system_prompt"] = b1_sp
    if block_grpo_protocol_line is not None:
        kwargs["block_grpo_protocol_line"] = block_grpo_protocol_line
    return kwargs


def eval_generation_params(
    *,
    max_completion_length: int,
    diffusion_steps: int,
    block_length: int,
    remasking: str = "low_confidence",
    temperature: float = 0.0,
    cfg_scale: float = 0.0,
) -> dict[str, Any]:
    """Generation settings shared by training callbacks and ``eval.py``."""
    return dict(
        gen_length=int(max_completion_length),
        steps=int(diffusion_steps),
        block_length=int(block_length),
        remasking=str(remasking or "low_confidence"),
        temperature=float(temperature),
        cfg_scale=float(cfg_scale),
    )


# ``rl/eval/*.py`` dataset class name fragment -> benchmark domain key.
_CLASS_NAME_TO_DOMAIN: tuple[tuple[str, str], ...] = (
    ("mmlu_pro", "mmlu_pro"),
    ("mmluprod", "mmlu_pro"),
    ("knights", "knights_and_knaves"),
    ("knaves", "knights_and_knaves"),
    ("hellaswag", "hellaswag"),
    ("humaneval", "humaneval"),
    ("countdown", "countdown"),
    ("ctddataset", "countdown"),
    ("math500", "math"),
    ("sudoku", "sudoku"),
    ("kodcode", "kodcode"),
    ("mbpp", "mbpp"),
    ("gsm8k", "gsm8k"),
    ("mmlu", "mmlu"),
    ("arc_c", "arc_c"),
    ("arcc", "arc_c"),
    ("arc_e", "arc_e"),
    ("arced", "arc_e"),
    ("gpqa", "gpqa"),
)


def resolve_eval_domain_from_class(dataset_class_name: str) -> str:
    """Map ``GSM8KDataset``-style class names to ``--dataset`` domain keys."""
    n = str(dataset_class_name or "").lower()
    for needle, domain in _CLASS_NAME_TO_DOMAIN:
        if needle in n:
            return domain
    return n


def resolve_diffusion_steps(gen_length: int, diffusion_steps: Optional[int] = None) -> int:
    """Default ``gen_length // 2`` when steps omitted (``eval.py`` legacy rule)."""
    if diffusion_steps is not None:
        return int(diffusion_steps)
    return int(gen_length) // 2


def _score_opsd_sudoku_generations(
    all_generations: list[dict],
) -> tuple[float, Optional[int], Optional[int]]:
    """Cell accuracy with the same extractor as OPSD training (``<answer>`` tags)."""
    from rl.trainers.opsd_core import judge_opsd_sample

    total_correct_cells = 0.0
    total_empty_cells = 0
    for item in all_generations:
        question = str(item.get("question", "") or "")
        puzzle = ""
        for pattern in (
            r"Sudoku puzzle:\s*([0-9]{16})",
            r"Solve the following Sudoku puzzle:\s*([0-9]{16})",
        ):
            match = re.search(pattern, question)
            if match:
                puzzle = match.group(1)
                break
        if len(puzzle) != 16:
            continue
        empty_cells = sum(1 for ch in puzzle if ch == "0")
        if empty_cells <= 0:
            continue
        row = {
            "puzzle": puzzle,
            "solution": item.get("ground_truth"),
        }
        _, acc = judge_opsd_sample(row, str(item.get("generations", "") or ""), "sudoku")
        total_correct_cells += float(acc) * empty_cells
        total_empty_cells += empty_cells
    if total_empty_cells <= 0:
        return 0.0, 0, 0
    correct = int(round(total_correct_cells))
    return total_correct_cells / total_empty_cells, correct, total_empty_cells


def _opsd_eval_row_from_generation(item: dict, domain_key: str) -> dict[str, Any]:
    """Map eval callback records to ``judge_opsd_sample`` row fields."""
    gt = item.get("ground_truth")
    row: dict[str, Any] = {
        "answer": gt,
        "solution": gt,
        "ground_truth": gt,
        "question": item.get("question", ""),
        "prompt": item.get("prompt_input", ""),
    }
    if domain_key == "countdown":
        numbers, target = None, None
        if isinstance(gt, (list, tuple)) and len(gt) == 2:
            numbers, target = gt[0], gt[1]
        else:
            q = str(item.get("question", "") or "")
            nums_match = re.search(r"Numbers:\s*\[([\d,\s]+)\]", q)
            if nums_match:
                numbers = [int(n.strip()) for n in nums_match.group(1).split(",") if n.strip()]
            tgt_match = re.search(r"Target:\s*(\d+)", q)
            if tgt_match:
                target = int(tgt_match.group(1))
        row["numbers"] = numbers
        row["target"] = target
    if domain_key in ("kodcode", "mbpp", "humaneval"):
        row["test_list"] = item.get("test_list")
        if item.get("func_name_pars") is not None:
            row["func_name_pars"] = item.get("func_name_pars")
    if domain_key in ("mmlu", "mmlu_pro", "hellaswag", "arc_c", "arc_e", "gpqa"):
        if item.get("choices") is not None:
            row["choices"] = item.get("choices")
    return row


def _score_opsd_binary_generations(
    domain: str,
    all_generations: list[dict],
) -> tuple[float, Optional[int], Optional[int]]:
    """OPSD in-training eval: same ``judge_opsd_sample`` gate as training rollouts."""
    from rl.trainers.opsd_core import judge_opsd_sample

    domain_key = str(domain or "gsm8k").lower()
    correct = 0
    total = 0
    for item in all_generations:
        total += 1
        row = _opsd_eval_row_from_generation(item, domain_key)
        _, verdict = judge_opsd_sample(
            row, str(item.get("generations", "") or ""), domain_key
        )
        if isinstance(verdict, float):
            correct += int(verdict >= 0.999)
        else:
            correct += int(bool(verdict))
    if total <= 0:
        return 0.0, 0, 0
    return correct / total, correct, total


def score_generations(
    dataset_name: str,
    all_generations: list[dict],
    *,
    dataset_class_name: Optional[str] = None,
    trainer_type: Optional[str] = None,
) -> tuple[float, Optional[int], Optional[int]]:
    """
    Score with ``rl/eval/parse_and_get_acc.py`` (same as ``start_eval_all.sh``).

    Returns:
        (accuracy, num_correct, num_total)
    """
    from rl.eval.parse_and_get_acc import (
        parse_code_answers,
        parse_countdown_answers,
        parse_gsm_answers,
        parse_knights_knaves_answers,
        parse_math_answers,
        parse_mc_answers,
        parse_sudoku_answers,
    )

    name = (dataset_class_name or dataset_name or "").lower()
    domain_key = resolve_eval_domain_from_class(name) or str(
        dataset_name or ""
    ).strip().lower()
    json_data = {"generations": all_generations}

    if is_opsd_trainer_type(str(trainer_type or "")):
        if "sudoku" in name or domain_key == "sudoku":
            return _score_opsd_sudoku_generations(all_generations)
        scored = _score_opsd_binary_generations(domain_key, all_generations)
        if scored[2]:
            return scored

    if "gsm" in name:
        correct, processed, _, _ = parse_gsm_answers(json_data=json_data)
        return (correct / processed if processed > 0 else 0.0, correct, processed)
    if "math" in name:
        correct, processed, _, _ = parse_math_answers(json_data=json_data)
        return (correct / processed if processed > 0 else 0.0, correct, processed)
    if "countdown" in name or "ctd" in name:
        correct, processed, _, _ = parse_countdown_answers(json_data=json_data)
        return (correct / processed if processed > 0 else 0.0, correct, processed)
    if "sudoku" in name:
        correct_cells, total_empty, _, _ = parse_sudoku_answers(json_data=json_data)
        acc = correct_cells / total_empty if total_empty > 0 else 0.0
        return acc, correct_cells, total_empty
    if "mbpp" in name or "humaneval" in name or "kodcode" in name:
        correct, processed, _, _ = parse_code_answers(json_data=json_data)
        return (correct / processed if processed > 0 else 0.0, correct, processed)
    if any(k in name for k in ("mmlu", "hellaswag", "arc", "gpqa")):
        correct, processed, _, _ = parse_mc_answers(json_data=json_data)
        return (correct / processed if processed > 0 else 0.0, correct, processed)
    if "knights" in name or "knaves" in name:
        correct, processed, _, _ = parse_knights_knaves_answers(json_data=json_data)
        return (correct / processed if processed > 0 else 0.0, correct, processed)

    return 0.0, None, None
