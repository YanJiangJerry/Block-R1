"""
Shared utilities for HiBlock (dLLM-predicted block size) and Block-Memory.
"""

from __future__ import annotations

import re
from math import gcd
from typing import List, Optional, Sequence

import torch

from rl.trainers.block_r1_trainer import snap_block_size_for_gen_length

HIBLOCK_PROTOCOL_PREFIX = "Output protocol:"

_LEGACY_PROTOCOL_MARKERS = (
    "First completion line:",
    "Your first completion line must be",
    "On the very first line of your completion, output exactly one integer block size",
)

_PROTOCOL_BLOCK_RE = re.compile(
    r"Output protocol:\s*.*?(?:format above\.|required format\.)\s*",
    re.DOTALL | re.IGNORECASE,
)

_ACTIVE_HIBLOCK_CANDIDATES: List[int] = [1, 4, 8, 16, 32, 64]


def set_active_hiblock_candidates(candidates: Sequence[int]) -> None:
    global _ACTIVE_HIBLOCK_CANDIDATES
    _ACTIVE_HIBLOCK_CANDIDATES = [int(c) for c in candidates]


def get_active_hiblock_candidates() -> List[int]:
    return list(_ACTIVE_HIBLOCK_CANDIDATES)


def hiblock_protocol_line(
    candidates: Sequence[int], *, code: bool = False
) -> str:
    cand_str = ", ".join(str(int(c)) for c in candidates)
    line = (
        f"{HIBLOCK_PROTOCOL_PREFIX} begin the completion with exactly one block-size integer "
        f"from {cand_str}. Then solve the task and give the final answer"
    )
    if code:
        line += " using <reasoning>/<answer> and a ```python``` block"
    return line + ", strictly following the required format."


def append_protocol_to_content(content: str, protocol_line: Optional[str]) -> str:
    if not protocol_line:
        return content
    return f"{str(content).rstrip()}\n\n{str(protocol_line).strip()}\n"


def strip_hiblock_protocol(text: str) -> str:
    """Remove HiBlock protocol (legacy leading or standard trailing placement)."""
    t = str(text or "").strip()
    if not t:
        return ""
    while True:
        m = _PROTOCOL_BLOCK_RE.search(t)
        if not m:
            break
        t = (t[: m.start()] + t[m.end() :]).strip()
    for marker in _LEGACY_PROTOCOL_MARKERS:
        pos = t.find(marker)
        if pos >= 0:
            t = t[:pos].rstrip()
    return t


def compose_hiblock_prompt(
    task_body: str, candidates: Sequence[int], *, code: bool = False
) -> str:
    """HiBlock user message: full task first, concise protocol at the end."""
    body = str(task_body or "").strip()
    proto = hiblock_protocol_line(candidates, code=code)
    return append_protocol_to_content(body, proto) if body else f"{proto}\n"


def strip_hiblock_suffix(text: str) -> str:
    return strip_hiblock_protocol(text)


def replace_hiblock_suffix(text: str, candidates: Sequence[int]) -> str:
    return compose_hiblock_prompt(
        strip_hiblock_protocol(text), candidates
    )


def parse_candidate_str(cand: str) -> List[int]:
    return [int(x.strip()) for x in str(cand).split(",") if str(x).strip()]


def lcm_candidates(candidates: Sequence[int]) -> int:
    cands = [int(c) for c in candidates if int(c) > 0]
    if not cands:
        return 1
    out = cands[0]
    for c in cands[1:]:
        out = out * c // gcd(out, c)
    return int(out)


def align_max_completion_length(
    max_completion_length: int,
    candidates: Sequence[int],
    *,
    max_prefix_tokens: Optional[int] = None,
) -> int:
    """
    HiBlock uses a size-token prefix + body. Ensure body length is divisible by all
    candidates (required for phase-2 block diffusion). Returns adjusted max_completion_length.
    """
    mc = int(max_completion_length)
    cands = [int(c) for c in candidates if int(c) > 0]
    prefix_len = int(max_prefix_tokens or estimate_max_prefix_tokens(cands))
    if not cands or mc < prefix_len + 1:
        return max(prefix_len + 1, mc)
    step = lcm_candidates(cands)
    body = max(1, mc - prefix_len)
    if body % step != 0:
        body = ((body // step) + 1) * step
    return body + prefix_len


def estimate_max_prefix_tokens(candidates: Sequence[int]) -> int:
    """Upper bound on size-prefix token count before tokenizer is available."""
    cands = [int(c) for c in candidates if int(c) > 0]
    if not cands:
        return 1
    return max(1, max(len(str(c)) for c in cands))


def max_prefix_tokens_from_seqs(token_seq_map: dict[int, list[int]]) -> int:
    if not token_seq_map:
        return 1
    return max(len(v) for v in token_seq_map.values())


def filter_block_candidates(candidates: Sequence[int], body_gen_length: int) -> List[int]:
    gl = int(body_gen_length)
    ok = [int(b) for b in candidates if int(b) > 0 and gl % int(b) == 0]
    if ok:
        return sorted(list(dict.fromkeys(ok)))
    fb = snap_block_size_for_gen_length(32, gl, fallback=32)
    return [fb]


def snap_to_candidate(value: int, candidates: Sequence[int]) -> int:
    cands = [int(c) for c in candidates]
    if not cands:
        return max(1, int(value))
    v = int(value)
    if v in cands:
        return v
    return min(cands, key=lambda c: (abs(c - v), c))


def is_exact_single_digit_token(tokenizer, block_size: int) -> Optional[int]:
    """
    True when ``block_size`` encodes as exactly one token that decodes back to the same integer.
    No special tokens — ordinary vocab digit strings only (e.g. ``8``, ``32``).
    """
    text = str(int(block_size))
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except Exception:
        return None
    if len(ids) != 1:
        return None
    tid = int(ids[0])
    try:
        back = tokenizer.decode([tid]).strip()
    except Exception:
        return None
    if back != text:
        return None
    return tid


def block_size_to_token_id(tokenizer, block_size: int) -> Optional[int]:
    """Map a block size scalar to a single exact-digit tokenizer id, or None."""
    return is_exact_single_digit_token(tokenizer, int(block_size))


def build_candidate_token_seqs(
    tokenizer, candidates: Sequence[int]
) -> dict[int, list[int]]:
    """Exact decimal-string token sequence per candidate (multi-token allowed)."""
    out: dict[int, list[int]] = {}
    for b in candidates:
        text = str(int(b))
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except Exception:
            continue
        if not ids:
            continue
        try:
            back = tokenizer.decode(ids)
        except Exception:
            continue
        if back.strip() != text and back != text:
            continue
        out[int(b)] = [int(i) for i in ids]
    return out


def build_candidate_token_ids(tokenizer, candidates: Sequence[int]) -> dict[int, int]:
    """First-token id per candidate (single-token candidates only)."""
    out: dict[int, int] = {}
    for b, seq in build_candidate_token_seqs(tokenizer, candidates).items():
        if len(seq) == 1:
            out[int(b)] = int(seq[0])
    return out


def filter_encodable_candidates(
    tokenizer, candidates: Sequence[int]
) -> List[int]:
    """
    Keep candidates whose decimal string round-trips through encode/decode.
    Multi-token encodings (e.g. LLaDA ``16`` -> [16, 21]) are allowed.
    """
    seqs = build_candidate_token_seqs(tokenizer, candidates)
    seen: dict[tuple[int, ...], int] = {}
    ok: List[int] = []
    for b in candidates:
        b = int(b)
        if b not in seqs:
            continue
        key = tuple(seqs[b])
        if key in seen and seen[key] != b:
            continue
        seen[key] = b
        ok.append(b)
    return sorted(dict.fromkeys(ok))


def prefix_ambiguous_candidates(
    token_seq_map: dict[int, list[int]],
) -> List[int]:
    """Candidates whose token sequence is a proper prefix of another candidate."""
    ambiguous: set[int] = set()
    items = [(int(b), tuple(int(t) for t in seq)) for b, seq in token_seq_map.items()]
    for b, seq in items:
        for other_b, other_seq in items:
            if b == other_b:
                continue
            if len(seq) < len(other_seq) and other_seq[: len(seq)] == seq:
                ambiguous.add(b)
                break
    return sorted(ambiguous)


def filter_prefix_free_candidates(
    tokenizer, candidates: Sequence[int]
) -> List[int]:
    """
    Keep exactly encodable candidates that form a prefix-free token code.

    Without an explicit delimiter, a terminal candidate such as ``1`` cannot be
    distinguished reliably from a longer candidate such as ``16``. We retain the
    longer candidate and remove only terminal sequences that prefix another one.
    """
    encodable = filter_encodable_candidates(tokenizer, candidates)
    seqs = build_candidate_token_seqs(tokenizer, encodable)
    ambiguous = set(prefix_ambiguous_candidates(seqs))
    return [b for b in encodable if b not in ambiguous]


def filter_well_encoded_candidates(
    tokenizer, candidates: Sequence[int]
) -> List[int]:
    """Return candidates safe for delimiter-free constrained prefix decoding."""
    return filter_prefix_free_candidates(tokenizer, candidates)


def get_selectable_candidate_pairs(
    token_id_map: dict[int, int],
) -> List[tuple[int, int]]:
    """(block_size, token_id) pairs with unambiguous token ids (safe for constrained decoding)."""
    rev = build_unique_token_id_to_block_size(token_id_map)
    return [(int(b), int(tid)) for tid, b in sorted(rev.items(), key=lambda x: x[1])]


def build_unique_token_id_to_block_size(
    token_id_map: dict[int, int],
) -> dict[int, int]:
    """
    Reverse map token_id -> block_size, dropping ambiguous ids shared by multiple candidates.
    """
    rev: dict[int, int] = {}
    ambiguous: set[int] = set()
    for b, tid in token_id_map.items():
        tid = int(tid)
        if tid in rev and rev[tid] != int(b):
            ambiguous.add(tid)
        else:
            rev[tid] = int(b)
    for tid in ambiguous:
        rev.pop(tid, None)
    return rev


def enforce_size_token_seqs(
    size_tokens: torch.Tensor,
    block_sizes: Sequence[int],
    token_seq_map: dict[int, list[int]],
    *,
    infer_fallback_block_size: int = 8,
) -> None:
    """In-place: write each row's size prefix from ``token_seq_map``."""
    encodable = sorted(token_seq_map.keys())
    fb_b = snap_infer_fallback(encodable, infer_fallback_block_size)
    fb_seq = token_seq_map.get(int(fb_b)) or next(iter(token_seq_map.values()), None)
    for i, b in enumerate(block_sizes):
        seq = token_seq_map.get(int(snap_to_candidate(int(b), encodable or [fb_b])))
        if not seq:
            seq = fb_seq
        if not seq:
            continue
        for j, tid in enumerate(seq):
            if j < size_tokens.shape[1]:
                size_tokens[i, j] = int(tid)


def enforce_size_tokens(
    size_tokens: torch.Tensor,
    block_sizes: Sequence[int],
    token_id_map: dict[int, int],
    *,
    infer_fallback_block_size: int = 8,
) -> None:
    """In-place: force each row's size token(s) from a single-token map or 1-token prefix."""
    if size_tokens.shape[1] > 1:
        seq_map = {int(b): [int(t)] for b, t in token_id_map.items()}
        enforce_size_token_seqs(
            size_tokens,
            block_sizes,
            seq_map,
            infer_fallback_block_size=infer_fallback_block_size,
        )
        return
    rev = build_unique_token_id_to_block_size(token_id_map)
    encodable = sorted(rev.values())
    fb_b = snap_infer_fallback(encodable or list(token_id_map.keys()), infer_fallback_block_size)
    fb_tid = token_id_map.get(int(fb_b))
    if fb_tid is None and rev:
        fb_tid = next(iter(rev.keys()), None)
    for i, b in enumerate(block_sizes):
        tid = token_id_map.get(int(b))
        if tid is not None and int(tid) in rev and rev[int(tid)] == int(b):
            size_tokens[i, 0] = int(tid)
        elif fb_tid is not None:
            size_tokens[i, 0] = int(fb_tid)


def snap_infer_fallback(
    candidates: Sequence[int], infer_fallback: int = 8
) -> int:
    """Snap configured infer fallback (default 8) onto the candidate list."""
    cands = [int(c) for c in candidates if int(c) > 0]
    if not cands:
        return max(1, int(infer_fallback))
    return snap_to_candidate(int(infer_fallback), cands)


def resolve_block_size_from_token_seq(
    tokenizer,
    token_ids: Sequence[int],
    candidates: Sequence[int],
    token_seq_map: Optional[dict[int, list[int]]] = None,
    *,
    infer_fallback_block_size: int = 8,
) -> tuple[int, bool]:
    """Parse block size from a size-prefix token sequence."""
    cands = [int(c) for c in candidates if int(c) > 0]
    fb = snap_infer_fallback(cands, infer_fallback_block_size)
    seq = [int(t) for t in token_ids if int(t) >= 0]
    if token_seq_map:
        for b, ref in token_seq_map.items():
            if seq == [int(t) for t in ref]:
                return int(b), False
    if len(seq) == 1:
        return resolve_block_size_from_size_token(
            tokenizer,
            seq[0],
            cands,
            token_id_map=(
                {int(b): int(ref[0]) for b, ref in token_seq_map.items() if len(ref) == 1}
                if token_seq_map
                else None
            ),
            infer_fallback_block_size=infer_fallback_block_size,
        )
    try:
        text = tokenizer.decode(seq).strip()
    except Exception:
        return fb, True
    if text and re.fullmatch(r"\d+", text):
        val = int(text)
        if val in cands:
            return val, False
        return snap_to_candidate(val, cands), False
    return fb, True


def resolve_block_size_from_size_token(
    tokenizer,
    token_id: int,
    candidates: Sequence[int],
    token_id_map: Optional[dict[int, int]] = None,
    *,
    infer_fallback_block_size: int = 8,
) -> tuple[int, bool]:
    """
    Parse block size from the 1-token size prefix at inference / eval time.

    Returns (block_size, used_infer_fallback). When the model does not emit a
    recognizable candidate digit token, falls back to ``infer_fallback_block_size``
    (default 8), snapped to the nearest entry in ``candidates``.
    """
    cands = [int(c) for c in candidates if int(c) > 0]
    fb = snap_infer_fallback(cands, infer_fallback_block_size)
    tid = int(token_id)

    if token_id_map:
        rev = build_unique_token_id_to_block_size(token_id_map)
        if tid in rev:
            return rev[tid], False

    try:
        text = tokenizer.decode([tid]).strip()
    except Exception:
        return fb, True

    if text and re.fullmatch(r"\d+", text):
        val = int(text)
        if val in cands:
            return val, False
        return snap_to_candidate(val, cands), False

    m = re.search(r"\d+", text or "")
    if not m:
        return fb, True

    val = int(m.group())
    if val in cands:
        return val, False
    return snap_to_candidate(val, cands), False


def parse_block_size_from_token(
    tokenizer,
    token_id: int,
    candidates: Sequence[int],
    *,
    infer_fallback_block_size: int = 8,
    token_id_map: Optional[dict[int, int]] = None,
) -> int:
    """Backward-compatible wrapper; returns block size only."""
    b, _ = resolve_block_size_from_size_token(
        tokenizer,
        token_id,
        candidates,
        token_id_map=token_id_map,
        infer_fallback_block_size=infer_fallback_block_size,
    )
    return b


def warn_if_candidates_not_single_token(
    tokenizer, candidates: Sequence[int], *, main_process: bool = True
) -> List[int]:
    """
    Log dropped candidates; return the encodable subset actually used for train/eval.
    """
    if not main_process:
        return filter_well_encoded_candidates(tokenizer, candidates)
    raw = [int(c) for c in candidates]
    encodable = filter_encodable_candidates(tokenizer, raw)
    ok = filter_prefix_free_candidates(tokenizer, encodable)
    dropped_encoding = sorted(set(raw) - set(encodable))
    dropped_prefix = sorted(set(encodable) - set(ok))
    if dropped_encoding:
        print(
            "[HiBlock] Dropped candidates without exact decimal token encoding "
            f"(multi-token allowed): {dropped_encoding}."
        )
    if dropped_prefix:
        print(
            "[HiBlock] Dropped ambiguous terminal prefixes "
            f"{dropped_prefix}; their token sequence prefixes another candidate."
        )
    if dropped_encoding or dropped_prefix:
        print(f"[HiBlock] Safe candidates: {ok}")
    if not ok:
        print(
            "[HiBlock] ERROR: no encodable block-size candidates; "
            "check tokenizer and --hiblock_block_size_candidates"
        )
    return ok


def _gumbel_topk_without_replacement(logits: torch.Tensor, k: int) -> torch.Tensor:
    m = logits.shape[0]
    if k >= m:
        k = m
    u = torch.rand_like(logits)
    g = -torch.log(-torch.log(u.clamp_min(1e-9)).clamp_min(1e-9))
    return torch.topk(logits + g, k=k, dim=0).indices


def assign_stratified_block_sizes(
    batch_size: int,
    num_generations: int,
    candidates: Sequence[int],
    *,
    stratify: bool = True,
    device: Optional[torch.device] = None,
) -> List[int]:
    """Assign one block size per rollout; diversify within each GRPO group when possible."""
    cands = [int(c) for c in candidates]
    if not cands:
        cands = [32]
    ng = max(1, int(num_generations))
    out: List[int] = []
    m = len(cands)
    for start in range(0, int(batch_size), ng):
        end = min(int(batch_size), start + ng)
        k = end - start
        if stratify and k > 1:
            logits = torch.zeros(m, device=device or "cpu")
            idx = _gumbel_topk_without_replacement(logits, k=min(k, m))
            chosen = [cands[int(i)] for i in idx.tolist()]
            if k > len(chosen):
                import random

                pool = cands * ((k // m) + 1)
                random.shuffle(pool)
                chosen.extend(pool[: k - len(chosen)])
            out.extend(chosen[:k])
        else:
            import random

            out.extend([random.choice(cands) for _ in range(k)])
    return out[: int(batch_size)]


def _extract_sudoku_puzzle_16(text: str) -> Optional[str]:
    m = re.search(r"Solve the following Sudoku puzzle:\s*([0-9]{16})", str(text or ""))
    return m.group(1) if m else None


def is_code_training_prompt(text: str) -> bool:
    t = str(text or "")
    return "Function to implement:" in t or "Function signature:" in t


def is_countdown_training_prompt(text: str) -> bool:
    t = str(text or "")
    return "The provided input list is" in t and "target number is" in t


def is_sudoku_training_prompt(text: str) -> bool:
    t = str(text or "")
    return "Solve the following Sudoku puzzle:" in t or (
        "4x4 Sudoku puzzle" in t and "16-character string" in t
    )


def is_math_training_prompt(text: str) -> bool:
    if (
        is_code_training_prompt(text)
        or is_countdown_training_prompt(text)
        or is_sudoku_training_prompt(text)
    ):
        return False
    return "You are a math expert" in str(text or "")


def _math_task_body(text: str, system_prompt: str) -> str:
    base = strip_hiblock_protocol(text)
    sp = str(system_prompt).strip()
    if base.startswith(sp):
        question = base[len(sp) :].strip()
    else:
        pos = base.rfind("</answer>")
        question = base[pos + len("</answer>") :].strip() if pos >= 0 else base
    return f"{sp}\n\n{question.strip()}\n"


def _countdown_task_body(text: str, system_prompt: str) -> str:
    """Replace a legacy/b1 Countdown scaffold while preserving the actual task."""
    base = strip_hiblock_protocol(text)
    sp = str(system_prompt).strip()
    if base.startswith(sp):
        task = base[len(sp) :].strip()
    else:
        # Both the clean and b1 Countdown prompts end their format example with
        # </answer>; the numbers/target task follows it.
        pos = base.rfind("</answer>")
        task = base[pos + len("</answer>") :].strip() if pos >= 0 else base
    return f"{sp}\n\n{task.strip()}\n"


def _sudoku_task_body(text: str, system_prompt: str) -> str:
    puzzle = _extract_sudoku_puzzle_16(text)
    sp = str(system_prompt).rstrip()
    if puzzle is not None:
        return f"{sp}\n\nSolve the following Sudoku puzzle: {puzzle}\n"
    base = strip_hiblock_protocol(text)
    if "\\block" in base:
        base = "\n".join(
            ln
            for ln in base.splitlines()
            if "\\block" not in ln and "Append the tag" not in ln
        ).strip()
    return f"{base}\n" if base else ""


def rewrite_user_prompt_for_hiblock(
    text: str, candidates: Sequence[int], *, code: bool = False
) -> str:
    """
    HiBlock only (``run_train`` / refresh): task body first, protocol footer last.
    Shared ``get_*_questions`` loaders are unchanged for other trainer types.
    """
    code = code or is_code_training_prompt(text)
    if is_sudoku_training_prompt(text):
        from rl.data_utils import SUDOKU_ESPO_SYSTEM_PROMPT

        return compose_hiblock_prompt(
            _sudoku_task_body(text, SUDOKU_ESPO_SYSTEM_PROMPT), candidates
        )
    if is_countdown_training_prompt(text):
        from rl.data_utils import HIBLOCK_COUNTDOWN_SYSTEM_PROMPT

        return compose_hiblock_prompt(
            _countdown_task_body(text, HIBLOCK_COUNTDOWN_SYSTEM_PROMPT),
            candidates,
        )
    if is_math_training_prompt(text):
        # Use the immutable HiBlock prompt, not mutable GSM_SYSTEM_PROMPT.
        # The latter intentionally changes for b1 and used to leak ``\block``
        # instructions when data_utils was imported under two module names.
        from rl.data_utils import HIBLOCK_MATH_SYSTEM_PROMPT

        return compose_hiblock_prompt(
            _math_task_body(text, HIBLOCK_MATH_SYSTEM_PROMPT), candidates
        )
    return compose_hiblock_prompt(
        strip_hiblock_protocol(text), candidates, code=code
    )


def augment_system_prompt_for_hiblock(
    system_prompt: str, candidates: Sequence[int], *, code: bool = False
) -> str:
    """Eval: keep system prompt clean; protocol is appended after the question."""
    del candidates, code
    return strip_hiblock_protocol(system_prompt).rstrip()


def resolve_eval_system_prompt_for_domain(domain: str) -> Optional[str]:
    """Default eval system prompt for a benchmark (mirrors rl/eval/*.py)."""
    import importlib

    table = {
        "gsm8k": ("rl.eval.gsm8k", "GSM_SYSTEM_PROMPT"),
        "math": ("rl.eval.math500", "MATH500_SYSTEM_PROMPT"),
        "countdown": ("rl.eval.countdown", "CTD_SYSTEM_PROMPT"),
        "sudoku": ("rl.eval.sudoku", "SUDOKU_SYSTEM_PROMPT"),
        "mbpp": ("rl.eval.mbpp", "MBPP_SYSTEM_PROMPT"),
        "humaneval": ("rl.eval.humaneval", "HumanEval_SYSTEM_PROMPT"),
        "kodcode": ("rl.eval.kodcode", "KODCODE_SYSTEM_PROMPT"),
        "mmlu": ("rl.eval.mmlu", "MC_SYSTEM_PROMPT"),
        "mmlu_pro": ("rl.eval.mmlu_pro", "MC_SYSTEM_PROMPT"),
        "hellaswag": ("rl.eval.hellaswag", "HELLASWAG_SYSTEM_PROMPT"),
        "arc_c": ("rl.eval.arc_c", "ARC_C_SYSTEM_PROMPT"),
        "arc_e": ("rl.eval.arc_e", "ARC_E_SYSTEM_PROMPT"),
        "gpqa": ("rl.eval.gpqa", "MC_SYSTEM_PROMPT"),
        "knights_and_knaves": (
            "rl.eval.knights_and_knaves",
            "KNIGHTS_KNAVES_SYSTEM_PROMPT",
        ),
    }
    spec = table.get(str(domain).strip())
    if not spec:
        return None
    mod = importlib.import_module(spec[0])
    return str(getattr(mod, spec[1]))


def refresh_hiblock_prompts_in_dataset(dataset, candidates: Sequence[int]):
    """
    HiBlock training only: rewrite each user prompt (task + protocol footer).
    """
    set_active_hiblock_candidates(candidates)

    def _update(example):
        prompt = example.get("prompt")
        if not isinstance(prompt, list):
            return example
        new_prompt = []
        for msg in prompt:
            if isinstance(msg, dict) and msg.get("role") == "user":
                raw = str(msg.get("content", ""))
                new_content = rewrite_user_prompt_for_hiblock(raw, candidates)
                new_prompt.append({**msg, "content": new_content})
            else:
                new_prompt.append(msg)
        return {**example, "prompt": new_prompt}

    # Always recompute: protocol text lives in this module and changes across runs;
    # HF map disk cache keys do not track those edits.
    return dataset.map(
        _update, desc="Refresh HiBlock prompts", load_from_cache_file=False
    )


def hiblock_eval_dataset_kwargs(
    domain: str, candidates: Sequence[int]
) -> dict:
    """Kwargs for ``DATASET_MAP[domain](..., **kwargs)`` with HiBlock eval prompt."""
    base = resolve_eval_system_prompt_for_domain(domain)
    if base is None:
        return {}
    code = domain in ("kodcode", "mbpp", "humaneval")
    return {
        # HiBlock must predict the size prefix before the body begins. The
        # ordinary benchmark prefill would place <reasoning> before that prefix.
        "add_reasoning": False,
        "system_prompt": augment_system_prompt_for_hiblock(
            base, candidates, code=code
        ),
        "hiblock_protocol_line": hiblock_protocol_line(
            candidates, code=code
        ),
    }
