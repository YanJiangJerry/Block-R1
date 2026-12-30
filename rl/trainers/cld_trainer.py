"""Position-token trajectory alignment for diffusion continual RL.

CLD is installed as a runtime mixin after any native GRPO-family trainer is
constructed. The native trainer continues to compute its own RL objective.
Historical records contain immutable real diffusion states and teacher
distributions captured when a domain was learned; CLD only forwards the
current policy on those fixed states. No previous model, router, scheduler or
domain-specific expert is loaded.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import TrainerCallback
from trl.data_utils import maybe_apply_chat_template
from trl.models import unwrap_model_for_generation

from rl.cld_objective import (
    cld_component_coefficients,
    cld_is_active,
    cld_trajectory_weights,
    validate_cld_trajectory_weights,
)
from rl.llada2_compat import (
    generate_llada2_with_trajectory,
    is_llada2_moe,
    is_sdar_model,
    set_sdar_eval_block_length,
    temporary_model_block_length,
)
from rl.trainers.opsd_core import generate_with_trajectory, judge_opsd_sample
from rl.trainers.train_utils import (
    apply_dream_logits_shift,
    get_mask_id,
    register_llada_logits_slice_hook,
)


CLD_MEMORY_NAME = "dcl_memory.json"
CLD_MEMORY_KIND = "dcl_historical_trajectory_memory"
CLD_MEMORY_VERSION = 2


def _cld_checkpoint(function, *inputs):
    """Activation checkpoint for a full policy forward whose graph may differ
    on recomputation.

    MoE top-k routing is decided from bf16 hidden states, so a few near-tie
    tokens change expert on the recompute (ROCm GEMMs are not bitwise
    reproducible across calls).  The non-reentrant variant compares saved
    tensor metadata and raises ``CheckpointError`` on the changed per-expert
    token counts; the reentrant variant instead backpropagates through the
    recomputed graph itself, which is self-consistent.  Reentrant checkpoints
    only build a graph when some input requires grad, and token ids do not,
    so a scalar anchor carries that flag.
    """
    device = next(
        (tensor.device for tensor in inputs if isinstance(tensor, torch.Tensor)), None
    )
    anchor = torch.zeros((), device=device, requires_grad=True)

    def run(_anchor, *args):
        return function(*args)

    return checkpoint(run, anchor, *inputs, use_reentrant=True)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def decoding_permutation(reveal_steps: Sequence[int]) -> list[int]:
    """Unique zero-based order: reveal layer first, position second."""
    return sorted(
        range(len(reveal_steps)), key=lambda index: (int(reveal_steps[index]), index)
    )


def normalized_kendall_similarity(
    historical: Sequence[int], current: Sequence[int]
) -> float:
    """Fraction of position pairs with identical precedence (exact, no ties)."""
    if len(historical) != len(current):
        raise ValueError("Kendall permutations must have equal lengths")
    length = len(historical)
    if sorted(map(int, historical)) != list(range(length)):
        raise ValueError("historical is not a zero-based permutation")
    if sorted(map(int, current)) != list(range(length)):
        raise ValueError("current is not a zero-based permutation")
    if length < 2:
        return 1.0
    rank_a = [0] * length
    rank_b = [0] * length
    for rank, position in enumerate(historical):
        rank_a[int(position)] = rank
    for rank, position in enumerate(current):
        rank_b[int(position)] = rank
    discordant = 0
    for left in range(length):
        for right in range(left + 1, length):
            if (rank_a[left] - rank_a[right]) * (
                rank_b[left] - rank_b[right]
            ) < 0:
                discordant += 1
    return 1.0 - discordant / float(length * (length - 1) // 2)


def _trajectory_order(
    trajectory: Sequence[torch.Tensor],
    *,
    prompt_length: int,
    completion_length: int,
    block_length: int,
    mask_id: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Recover block-local reveal layers and permutations from real states."""
    reveal = [len(trajectory)] * completion_length
    for step, state in enumerate(trajectory):
        suffix = state[0, prompt_length : prompt_length + completion_length]
        for position in torch.nonzero(suffix.ne(mask_id), as_tuple=True)[0].tolist():
            if reveal[position] == len(trajectory):
                reveal[position] = int(step)
    blocks, permutations = [], []
    for start in range(0, completion_length, block_length):
        values = reveal[start : min(start + block_length, completion_length)]
        offset = min(values) if values else 0
        local = [int(value - offset) for value in values]
        blocks.append(local)
        permutations.append(decoding_permutation(local))
    return blocks, permutations


def _valid_state_record(state: Mapping[str, Any]) -> bool:
    required = (
        "input_ids", "prompt_length", "completion_length", "block_index",
        "masked_positions", "teacher_token_ids", "teacher_probs",
        "teacher_other_prob",
    )
    if any(key not in state for key in required):
        return False
    positions = state["masked_positions"]
    token_ids = state["teacher_token_ids"]
    probs = state["teacher_probs"]
    other = state["teacher_other_prob"]
    basic = bool(
        isinstance(state["input_ids"], list)
        and isinstance(positions, list)
        and isinstance(token_ids, list)
        and isinstance(probs, list)
        and isinstance(other, list)
        and len(positions) == len(token_ids) == len(probs) == len(other)
    )
    if not basic:
        return False
    prompt_length = int(state["prompt_length"])
    completion_length = int(state["completion_length"])
    if prompt_length < 0 or completion_length < 1:
        return False
    if len(state["input_ids"]) < prompt_length + completion_length:
        return False
    if any(int(position) < 0 or int(position) >= completion_length for position in positions):
        return False
    for ids, values, tail in zip(token_ids, probs, other):
        if not isinstance(ids, list) or not isinstance(values, list):
            return False
        if not ids or len(ids) != len(values) or len(set(map(int, ids))) != len(ids):
            return False
        numeric = [float(value) for value in values]
        tail = float(tail)
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in numeric):
            return False
        if not math.isfinite(tail) or not 0.0 <= tail <= 1.0:
            return False
        if abs(sum(numeric) + tail - 1.0) > 2.0e-4:
            return False
    return True


def _valid_trajectory_record(row: Mapping[str, Any]) -> bool:
    required = (
        "prompt", "domain", "completion", "block_length", "reveal_steps",
        "permutations", "states",
    )
    if any(key not in row for key in required):
        return False
    if not isinstance(row["reveal_steps"], list) or not isinstance(
        row["permutations"], list
    ):
        return False
    if len(row["reveal_steps"]) != len(row["permutations"]):
        return False
    for reveal, permutation in zip(row["reveal_steps"], row["permutations"]):
        if not isinstance(reveal, list) or not isinstance(permutation, list):
            return False
        if list(map(int, permutation)) != decoding_permutation(reveal):
            return False
    return isinstance(row["states"], list) and all(
        isinstance(state, Mapping) and _valid_state_record(state)
        for state in row["states"]
    )


def valid_cld_memory_payload(payload: Mapping[str, Any]) -> bool:
    try:
        if payload.get("kind") != CLD_MEMORY_KIND:
            return False
        if int(payload.get("version", -1)) != CLD_MEMORY_VERSION:
            return False
        if int(payload.get("capacity", 0)) <= 0:
            return False
        if not str(payload.get("stage_id", "")):
            return False
        for key in ("old_records", "next_records"):
            records = payload.get(key)
            if not isinstance(records, list):
                return False
            if len(records) > int(payload["capacity"]):
                return False
            if not all(
                isinstance(row, Mapping) and _valid_trajectory_record(row)
                for row in records
            ):
                return False
        return True
    except (TypeError, ValueError):
        return False


def _read_memory(path: Optional[str]) -> dict[str, Any]:
    text = str(path or "").strip()
    if not text:
        return {}
    candidate = Path(text).expanduser()
    if not candidate.is_file():
        return {}
    payload = json.loads(candidate.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or not valid_cld_memory_payload(payload):
        raise ValueError(f"Invalid CLD trajectory memory: {candidate}")
    return dict(payload)


def _iter_dataset_rows(dataset) -> Iterable[dict[str, Any]]:
    if dataset is None:
        return
    for index in range(len(dataset)):
        row = dataset[index]
        if isinstance(row, Mapping) and row.get("prompt") is not None:
            yield dict(_json_safe(row))


def _record_reward(row: Mapping[str, Any]) -> float:
    """Best-effort reward coercion; a malformed value is treated as unqualified."""
    try:
        return float(row.get("reward", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _domain_balanced_records(
    records: Sequence[Mapping[str, Any]], capacity: int, seed: int
) -> list[dict[str, Any]]:
    """Per-domain quota, keeping reward-qualified trajectories over fallback ones.

    Drops reward<=0 rows first, so a forgetting model can't flood memory
    with wrong trajectories for later stages to preserve.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for raw in records:
        row = dict(_json_safe(raw))
        groups[str(row.get("domain", ""))].append(row)
    domains = sorted(name for name in groups if name)
    if not domains:
        return []
    base, remainder = divmod(int(capacity), len(domains))
    output = []
    for index, domain in enumerate(domains):
        quota = base + (1 if index < remainder else 0)
        rows = groups[domain]
        if len(rows) > quota:
            rng = random.Random(seed + 1009 * (index + 1))
            successful = [row for row in rows if _record_reward(row) > 0.0]
            fallback = [row for row in rows if not _record_reward(row) > 0.0]
            rng.shuffle(successful)
            rng.shuffle(fallback)
            rows = (successful + fallback)[:quota]
        output.extend(rows)
    return output[:capacity]


class _CLDMemorySaveCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_save(self, args, state, control, **kwargs):
        checkpoint = Path(str(args.output_dir)) / f"checkpoint-{int(state.global_step)}"
        self.trainer.cld_save_memory(checkpoint, refresh=True)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        self.trainer.cld_save_memory(Path(str(args.output_dir)), refresh=True)
        self.trainer.cld_export_memory(getattr(args, "cld_memory_path", None))
        return control

    def on_evaluate(self, args, state, control, **kwargs):
        self.trainer.cld_evaluate_kendall()
        return control


class CLDMixin:
    """Fixed-state token KL plus Kendall-inspired position ranking."""
    _cld_initialized = False

    def _init_cld(self) -> None:
        if self._cld_initialized:
            return
        self._cld_initialized = True
        args = self.args
        # Fail at setup rather than silently clamping to a different objective.
        validate_cld_trajectory_weights(args)
        self._cld_enabled = bool(getattr(args, "use_cld", False))
        self._cld_alignment_memory: list[dict[str, Any]] = []
        self._cld_next_memory: list[dict[str, Any]] = []
        self._cld_current_candidates: list[dict[str, Any]] = []
        self._cld_last_refresh_step: Optional[int] = None
        if not self._cld_enabled:
            return
        for name in ("cld_lambda_token", "cld_lambda_order"):
            if float(getattr(args, name, 0.0) or 0.0) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if float(getattr(args, "cld_ranking_temperature", 0.1) or 0.1) <= 0.0:
            raise ValueError("cld_ranking_temperature must be positive")
        if int(getattr(args, "cld_memory_batch_size", 1) or 1) < 1:
            raise ValueError("cld_memory_batch_size must be positive")

        payload = _read_memory(getattr(args, "cld_memory_path", None))
        if payload and isinstance(payload.get("trajectory_config"), Mapping):
            saved = payload["trajectory_config"]
            length, block, steps = self._cld_rollout_settings()
            expected = {
                "completion_length": length,
                "block_length": block,
                "diffusion_steps": steps,
                "remasking": str(getattr(args, "remasking", "low_confidence")),
                "temperature": float(
                    getattr(args, "cld_memory_temperature", 0.0) or 0.0
                ),
            }
            mismatches = {
                key: (saved.get(key), value)
                for key, value in expected.items()
                if saved.get(key) != value
            }
            if mismatches:
                raise ValueError(
                    "CLD historical trajectory protocol differs from the current "
                    f"stage; exact fixed-state/Kendall comparison is invalid: {mismatches}"
                )
        domain = str(getattr(args, "dataset", "") or "")
        explicit_stage_id = str(getattr(args, "cld_stage_id", "") or "")
        run_name = str(getattr(args, "run_name", "standalone") or "standalone")
        stage_number = str(os.environ.get("CRL_STAGE", "") or "")
        stage_id = explicit_stage_id or (
            f"{run_name}:stage={stage_number or 'standalone'}"
        )
        self._cld_stage_id = stage_id
        same_stage = bool(payload and str(payload.get("stage_id", "")) == stage_id)
        if same_stage:
            old = payload.get("old_records", [])
            next_records = payload.get("next_records", [])
        else:
            old = payload.get("next_records", payload.get("old_records", []))
            next_records = old
        capacity = self._cld_capacity(
            [row.get("domain", "") for row in old] + ([domain] if domain else [])
        )
        self._cld_alignment_memory = [dict(row) for row in old[:capacity]]
        self._cld_next_memory = [dict(row) for row in next_records[:capacity]]

        candidate_multiplier = max(
            1, int(getattr(args, "cld_candidate_multiplier", 4) or 4)
        )
        candidate_limit = min(
            len(self.train_dataset), max(capacity, capacity * candidate_multiplier)
        )
        candidates = list(_iter_dataset_rows(self.train_dataset))
        random.Random(
            int(getattr(args, "cld_memory_seed", getattr(args, "seed", 42)))
        ).shuffle(candidates)
        self._cld_current_candidates = candidates[:candidate_limit]
        self.add_callback(_CLDMemorySaveCallback(self))
        if self.is_world_process_zero():
            alpha, lambda_trajectory = cld_trajectory_weights(args)
            token_coefficient, order_coefficient = cld_component_coefficients(args)
            print(
                "[CLD] fixed historical trajectories=%d candidates=%d "
                "alpha=%g lambda_trajectory=%g "
                "(effective token=%g order=%g)"
                % (
                    len(self._cld_alignment_memory),
                    len(self._cld_current_candidates),
                    alpha,
                    lambda_trajectory,
                    token_coefficient,
                    order_coefficient,
                )
            )

    def _cld_capacity(self, domains: Iterable[str]) -> int:
        """Fixed cld_memory_size, or cld_memory_per_domain * domains-seen-so-far.

        Keeps each domain's coverage constant as the stream lengthens.
        """
        per_domain = int(getattr(self.args, "cld_memory_per_domain", 0) or 0)
        if per_domain > 0:
            seen = {str(name) for name in domains if str(name)}
            return per_domain * max(1, len(seen))
        return max(1, int(getattr(self.args, "cld_memory_size", 256) or 256))

    def _cld_memory_payload(self) -> dict[str, Any]:
        completion_length, block_length, diffusion_steps = self._cld_rollout_settings()
        domain = str(getattr(self.args, "dataset", "") or "")
        capacity = self._cld_capacity(
            [row.get("domain", "") for row in self._cld_alignment_memory]
            + ([domain] if domain else [])
        )
        return {
            "kind": CLD_MEMORY_KIND,
            "version": CLD_MEMORY_VERSION,
            "stage_id": self._cld_stage_id,
            "stage_domain": domain,
            "capacity": capacity,
            "model": {
                "path": str(getattr(self.args, "model_path", "") or ""),
                "revision": str(getattr(self.args, "model_revision", "") or ""),
            },
            "trajectory_config": {
                "completion_length": completion_length,
                "block_length": block_length,
                "diffusion_steps": diffusion_steps,
                "remasking": str(getattr(self.args, "remasking", "low_confidence")),
                "temperature": float(
                    getattr(self.args, "cld_memory_temperature", 0.0) or 0.0
                ),
            },
            "old_records": _json_safe(self._cld_alignment_memory),
            "next_records": _json_safe(self._cld_next_memory),
        }

    def cld_save_memory(self, directory: str | Path, *, refresh: bool = False) -> None:
        if not self._cld_enabled:
            return
        if refresh:
            self._cld_refresh_current_memory()
        if not self.is_world_process_zero():
            return
        self._cld_write_memory(Path(directory) / CLD_MEMORY_NAME)

    def cld_export_memory(self, path: Optional[str]) -> None:
        if not self._cld_enabled or not str(path or "").strip():
            return
        if not self.is_world_process_zero():
            return
        self._cld_write_memory(Path(str(path)).expanduser())

    def _cld_write_memory(self, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self._cld_memory_payload(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, target)

    def _cld_encode_prompt(self, record: Mapping[str, Any]) -> torch.Tensor:
        # S_K must replay the prompt used at capture, even if the live prompt
        # template/budget has since changed. Existing v2 memories already store
        # those exact tokens in every state. no schema migration is needed.
        states = record.get("states") or []
        if states:
            first = states[0]
            length = int(first.get("prompt_length", 0))
            ids = first.get("input_ids") or []
            if 0 < length <= len(ids):
                return torch.tensor([ids[:length]], dtype=torch.long, device=self.accelerator.device)
        example = {"prompt": record["prompt"]}
        text = maybe_apply_chat_template(example, self.processing_class)["prompt"]
        encoded = self.processing_class(
            text=[text], return_tensors="pt", padding=False, add_special_tokens=False
        )["input_ids"]
        maximum = getattr(self.args, "cld_max_prompt_length", None)
        if maximum is None:
            maximum = getattr(self.args, "max_prompt_length", None)
        if maximum is not None:
            encoded = encoded[:, -int(maximum) :]
        return encoded.to(self.accelerator.device)

    def _cld_rollout_settings(self) -> tuple[int, int, int]:
        length = int(getattr(self.args, "max_completion_length", 256))
        block = int(getattr(self.args, "block_length", 32) or 32)
        steps = int(getattr(self.args, "diffusion_steps", max(1, length // 2)))
        method = str(getattr(self.args, "trainer_type", "") or "").lower()
        if "just_grpo" in method:
            block = int(getattr(self.args, "just_grpo_rollout_block_length", 1))
            steps = length
        body_length = getattr(self, "_bgp_body_gen_length", None)
        if callable(body_length) and bool(getattr(self.args, "use_block_grpo", False)):
            length = int(body_length())
        if length % block:
            divisors = [value for value in range(1, length + 1) if length % value == 0]
            block = min(divisors, key=lambda value: abs(value - block))
        return length, block, steps

    def _cld_generate_trajectory(
        self, prompt_ids: torch.Tensor, prompt_lengths=None, left_padding=None
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        length, block, steps = self._cld_rollout_settings()
        temperature = float(getattr(self.args, "cld_memory_temperature", 0.0) or 0.0)
        cfg_scale = float(getattr(self.args, "cfg_scale", 0.0) or 0.0)
        remasking = str(getattr(self.args, "remasking", "low_confidence"))
        mask_id = int(get_mask_id(tokenizer=self.processing_class, model=self.model))
        eos_id = int(
            getattr(self.processing_class, "eos_token_id", None)
            or getattr(self.args, "eos_token_id", 126081)
        )
        with torch.no_grad(), unwrap_model_for_generation(
            self.model_wrapped, self.accelerator
        ) as current:
            if is_sdar_model(current):
                set_sdar_eval_block_length(current, block)
            if is_llada2_moe(current):
                return generate_llada2_with_trajectory(
                    current, prompt_ids, tokenizer=self.processing_class,
                    steps=steps, gen_length=length, block_length=block,
                    temperature=temperature, cfg_scale=cfg_scale,
                    remasking=remasking, mask_id=mask_id, eos_token_id=eos_id,
                    prompt_lengths=prompt_lengths, left_padding=left_padding,
                )
            return generate_with_trajectory(
                current, prompt_ids, steps=steps, gen_length=length,
                block_length=block, temperature=temperature, cfg_scale=cfg_scale,
                remasking=remasking, mask_id=mask_id, eos_token_id=eos_id,
                apply_logits_shift=apply_dream_logits_shift,
                add_gumbel_noise_fn=self.add_gumbel_noise,
                get_num_transfer_tokens_fn=self._cld_num_transfer_tokens_fn(),
                record_all_steps=True,
            )

    def _cld_num_transfer_tokens_fn(self):
        function = getattr(self, "get_num_transfer_tokens", None) or getattr(
            self, "_get_num_transfer_tokens", None
        )
        if not callable(function):
            raise RuntimeError(
                "CLD could not find the native diffusion transfer-token helper"
            )
        return function

    def _cld_logits(self, model, state: torch.Tensor, completion_length: int) -> torch.Tensor:
        hook = register_llada_logits_slice_hook(
            model, slice(-int(completion_length), None)
        )
        try:
            logits = model(state).logits
        finally:
            if hook is not None:
                hook.remove()
        return apply_dream_logits_shift(logits, model)[:, -int(completion_length) :]

    @staticmethod
    def _evenly_spaced(values: Sequence[int], count: int) -> list[int]:
        if len(values) <= count:
            return list(values)
        if count <= 1:
            return [values[len(values) // 2]]
        return [
            values[round(index * (len(values) - 1) / (count - 1))]
            for index in range(count)
        ]

    def _cld_materialize_record(self, row: Mapping[str, Any], prepared=None) -> dict[str, Any]:
        if prepared is None:
            prompt_ids = self._cld_encode_prompt(row)
            final, trajectory = self._cld_generate_trajectory(prompt_ids)
        else:
            prompt_ids, final, trajectory = prepared
        length, block_length, _ = self._cld_rollout_settings()
        mask_id = int(get_mask_id(tokenizer=self.processing_class, model=self.model))
        reveal, permutations = _trajectory_order(
            trajectory, prompt_length=prompt_ids.size(1), completion_length=length,
            block_length=block_length, mask_id=mask_id,
        )
        completion_ids = final[0, prompt_ids.size(1) : prompt_ids.size(1) + length]
        completion = self.processing_class.decode(
            completion_ids.tolist(), skip_special_tokens=True
        )
        _, success = judge_opsd_sample(
            dict(row), completion, str(getattr(self.args, "dataset", "") or "")
        )
        reward = float(success) if not isinstance(success, bool) else float(bool(success))
        states_per_block = max(
            1, int(getattr(self.args, "cld_trajectory_states_per_block", 1) or 1)
        )
        teacher_top_k = max(0, int(getattr(self.args, "cld_teacher_top_k", 32) or 0))
        saved_states = []
        teacher_jobs = []
        policy = self.model
        was_training = bool(policy.training)
        policy.eval()
        try:
            with torch.no_grad(), temporary_model_block_length(policy, block_length):
                for block_index, start in enumerate(range(0, length, block_length)):
                    stop = min(start + block_length, length)
                    eligible = []
                    for state_index, state in enumerate(trajectory):
                        suffix = state[
                            0, prompt_ids.size(1) : prompt_ids.size(1) + length
                        ]
                        previous_ready = start == 0 or bool(
                            suffix[:start].ne(mask_id).all()
                        )
                        if previous_ready and bool(
                            suffix[start:stop].eq(mask_id).any()
                        ):
                            eligible.append(state_index)
                    selected = self._evenly_spaced(eligible, states_per_block)
                    for state_index in selected:
                        state = trajectory[state_index].to(self.accelerator.device)
                        suffix = state[
                            0, prompt_ids.size(1) : prompt_ids.size(1) + length
                        ]
                        positions = torch.nonzero(
                            suffix[start:stop].eq(mask_id), as_tuple=True
                        )[0] + start
                        if positions.numel() == 0:
                            continue
                        teacher_jobs.append((state, positions, block_index, state_index))
                micro = max(1, int(getattr(self.args, "cld_state_micro_batch_size", 1)))
                for offset in range(0, len(teacher_jobs), micro):
                    jobs = teacher_jobs[offset:offset + micro]
                    batch = torch.cat([job[0] for job in jobs])
                    batch_logits = self._cld_logits(policy, batch, length)
                    for index, (state, positions, block_index, state_index) in enumerate(jobs):
                        probabilities = F.softmax(batch_logits[index, positions].float(), dim=-1)
                        k = probabilities.size(-1) if teacher_top_k == 0 else min(teacher_top_k, probabilities.size(-1))
                        top_probs, top_ids = torch.topk(probabilities, k=k, dim=-1)
                        other = (1.0 - top_probs.sum(dim=-1)).clamp_min(0.0)
                        saved_states.append({
                            "input_ids": state[0].detach().cpu().tolist(),
                            "prompt_length": int(prompt_ids.size(1)),
                            "completion_length": int(length),
                            "block_index": int(block_index),
                            "trajectory_step": int(state_index),
                            "masked_positions": positions.detach().cpu().tolist(),
                            "teacher_token_ids": top_ids.detach().cpu().tolist(),
                            "teacher_probs": top_probs.detach().cpu().tolist(),
                            "teacher_other_prob": other.detach().cpu().tolist(),
                        })
                    del batch_logits
        finally:
            if was_training:
                policy.train()
        return {
            "prompt": _json_safe(row["prompt"]),
            "domain": str(row.get("experience_domain") or getattr(self.args, "dataset", "")),
            "completion": completion,
            "reward": reward,
            "block_length": int(block_length),
            "reveal_steps": reveal,
            "permutations": permutations,
            "states": saved_states,
        }

    def _cld_batched_trajectories(self, rows, capture_batch):
        """Shared capture/S_K batching and per-row trajectory reconstruction."""
        groups = defaultdict(list)
        for index, row in enumerate(rows):
            prompt = self._cld_encode_prompt(row)
            groups[0].append((index, row, prompt))
        mask_id = int(get_mask_id(tokenizer=self.processing_class, model=self.model))
        from rl.trainers.train_utils import completion_terminator_ids
        stop_ids = completion_terminator_ids(self.processing_class) or {156892}
        for group in groups.values():
            for offset in range(0, len(group), capture_batch):
                chunk = group[offset:offset + capture_batch]
                lengths = [entry[2].size(1) for entry in chunk]
                padding = [0] * len(chunk)
                if min(lengths) == max(lengths):
                    final, trajectory = self._cld_generate_trajectory(torch.cat([entry[2] for entry in chunk]))
                else:
                    from rl.llada2_decode import pack_block_aligned_prompts
                    packed, ends, pads = pack_block_aligned_prompts([entry[2][0] for entry in chunk], self._cld_rollout_settings()[1], mask_id)
                    padding = pads.tolist()
                    final, trajectory = self._cld_generate_trajectory(packed, prompt_lengths=ends, left_padding=pads)
                # One host copy per batched trajectory. reconstruct the
                # original per-row EOS recording rule and final append.
                trajectory_cpu = [state.detach().cpu() for state in trajectory]
                final_cpu = final.detach().cpu()
                for local, (index, row, prompt) in enumerate(chunk):
                    states = []
                    for state in trajectory_cpu[:-1]:
                        row_state = state[local:local+1, padding[local]:padding[local] + prompt.size(1) + self._cld_rollout_settings()[0]]
                        # User/assistant delimiters in the prompt are not
                        # completion terminators. Keep the pre-EOS denoising
                        # states even when the chat template contains role_end.
                        suffix = row_state[0, prompt.size(1):]
                        stopped = torch.zeros_like(suffix, dtype=torch.bool)
                        for token_id in stop_ids:
                            stopped |= suffix.eq(token_id)
                        eos = stopped.nonzero().flatten()
                        if not eos.numel() or bool(suffix[:int(eos[0])].eq(mask_id).any()):
                            states.append(row_state)
                    last = final_cpu[local:local+1, padding[local]:padding[local] + prompt.size(1) + self._cld_rollout_settings()[0]]
                    if not states:
                        initial = torch.full_like(last, mask_id)
                        initial[:, :prompt.size(1)] = prompt.cpu()
                        states.append(initial)
                    if not torch.equal(states[-1], last):
                        states.append(last)
                    yield index, row, (prompt, last, states)
                del final, trajectory

    def _cld_refresh_current_memory(self) -> None:
        step = int(getattr(self.state, "global_step", 0) or 0)
        if self._cld_last_refresh_step == step:
            return
        domain = str(getattr(self.args, "dataset", "") or "")
        old_domains = {str(row.get("domain", "")) for row in self._cld_alignment_memory}
        capacity = self._cld_capacity(old_domains | {domain})
        domain_count = len({name for name in old_domains | {domain} if name}) or 1
        quota = max(1, math.ceil(capacity / float(domain_count)))
        successful, fallback = [], []
        attempts = min(
            len(self._cld_current_candidates),
            max(1, int(getattr(self.args, "cld_capture_max_candidates", 100) or 100)),
        )
        # Every rank performs the same fixed number of forwards.  This is
        # required by ZeRO/DDP collectives. success-dependent early exit can
        # otherwise deadlock when ranks differ by a floating-point boundary.
        started = time.perf_counter()
        rows = [{**row, "experience_domain": domain} for row in self._cld_current_candidates[:attempts]]
        capture_batch = max(1, int(getattr(self.args, "cld_capture_batch_size", 1)))
        if capture_batch > 1 and is_llada2_moe(self.model):
            records = [None] * len(rows)
            for index, row, prepared in self._cld_batched_trajectories(rows, capture_batch):
                records[index] = self._cld_materialize_record(row, prepared)
            for record in records:
                (successful if float(record.get("reward", 0.0)) > 0.0 else fallback).append(record)
        else:
            for row in rows:
                record = self._cld_materialize_record(row)
                (successful if float(record.get("reward", 0.0)) > 0.0 else fallback).append(record)
        current = (successful + fallback)[:quota]
        seed = int(getattr(self.args, "cld_memory_seed", getattr(self.args, "seed", 42)))
        self._cld_next_memory = _domain_balanced_records(
            list(self._cld_alignment_memory) + current, capacity, seed
        )
        self._cld_last_refresh_step = step

    def _cld_sample_records(self) -> list[Mapping[str, Any]]:
        count = min(
            len(self._cld_alignment_memory),
            max(1, int(getattr(self.args, "cld_memory_batch_size", 1) or 1)),
        )
        rank = int(getattr(self.accelerator, "process_index", 0))
        step = int(getattr(self, "_step", getattr(self.state, "global_step", 0)) or 0)
        seed = int(getattr(self.args, "cld_memory_seed", 42) or 42)
        return random.Random(seed + 104729 * step + 1009 * rank).sample(
            self._cld_alignment_memory, count
        )

    def _cld_state_losses(
        self, model, record: Mapping[str, Any], state_record: Mapping[str, Any], logits=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state = torch.tensor(
            [state_record["input_ids"]], dtype=torch.long, device=self.accelerator.device
        )
        completion_length = int(state_record["completion_length"])
        positions = torch.tensor(
            state_record["masked_positions"], dtype=torch.long, device=state.device
        )
        def selected_logits(input_state):
            with temporary_model_block_length(model, int(record["block_length"])):
                return self._cld_logits(model, input_state, completion_length)[
                    0, positions
                ].float()

        if logits is None:
            if bool(getattr(self.args, "cld_gradient_checkpointing", True)):
                logits = _cld_checkpoint(selected_logits, state)
            else:
                logits = selected_logits(state)
        logp = F.log_softmax(logits, dim=-1)
        current_p = logp.exp()
        ids = torch.tensor(
            state_record["teacher_token_ids"], dtype=torch.long, device=state.device
        )
        teacher_p = torch.tensor(
            state_record["teacher_probs"], dtype=torch.float32, device=state.device
        )
        teacher_other = torch.tensor(
            state_record["teacher_other_prob"], dtype=torch.float32, device=state.device
        )
        chosen_logp = torch.gather(logp, dim=-1, index=ids)
        current_top_mass = torch.gather(current_p, dim=-1, index=ids).sum(dim=-1)
        current_other = (1.0 - current_top_mass).clamp_min(1.0e-12)
        token_terms = torch.where(
            teacher_p > 0,
            teacher_p * (teacher_p.clamp_min(1.0e-12).log() - chosen_logp),
            torch.zeros_like(teacher_p),
        ).sum(dim=-1)
        other_terms = torch.where(
            teacher_other > 0,
            teacher_other * (
                teacher_other.clamp_min(1.0e-12).log() - current_other.log()
            ),
            torch.zeros_like(teacher_other),
        )
        token_loss = (token_terms + other_terms).mean()

        confidence = current_p.max(dim=-1).values
        block_index = int(state_record["block_index"])
        permutation = list(map(int, record["permutations"][block_index]))
        rank = {position: index for index, position in enumerate(permutation)}
        block_length = int(record["block_length"])
        block_start = block_index * block_length
        local_positions = [int(value) - block_start for value in positions.tolist()]
        pairs = [
            (left, right)
            for left in range(len(local_positions))
            for right in range(len(local_positions))
            if rank[local_positions[left]] < rank[local_positions[right]]
        ]
        maximum = max(0, int(getattr(self.args, "cld_max_order_pairs", 0) or 0))
        if maximum and len(pairs) > maximum:
            pairs = random.Random(
                int(getattr(self.args, "cld_memory_seed", 42))
                + int(state_record.get("trajectory_step", 0))
            ).sample(pairs, maximum)
        if not pairs:
            order_loss = logits.sum() * 0.0
        else:
            left = torch.tensor([pair[0] for pair in pairs], device=state.device)
            right = torch.tensor([pair[1] for pair in pairs], device=state.device)
            temperature = float(getattr(self.args, "cld_ranking_temperature", 0.1))
            order_loss = F.softplus(
                -(confidence[left] - confidence[right]) / temperature
            ).mean()
        return token_loss, order_loss

    def _cld_alignment_losses(self, model) -> tuple[torch.Tensor, torch.Tensor]:
        token_losses, order_losses = [], []
        state_jobs = []
        step = int(
            getattr(self, "_step", getattr(self.state, "global_step", 0)) or 0
        )
        states_per_record = max(
            1, int(getattr(self.args, "cld_states_per_update", 1) or 1)
        )
        for record_index, record in enumerate(self._cld_sample_records()):
            states = list(record["states"])
            if not states:
                continue
            count = min(states_per_record, len(states))
            start = (step + 7919 * record_index) % len(states)
            selected_states = [
                states[(start + offset) % len(states)] for offset in range(count)
            ]
            for state_record in selected_states:
                state_jobs.append((record, state_record))
        micro = max(1, int(getattr(self.args, "cld_state_micro_batch_size", 1)))
        if micro == 1:
            for record, state_record in state_jobs:
                token, order = self._cld_state_losses(model, record, state_record)
                token_losses.append(token)
                order_losses.append(order)
        else:
            groups = defaultdict(list)
            for record, state_record in state_jobs:
                groups[(int(record["block_length"]), len(state_record["input_ids"]), int(state_record["completion_length"]))].append((record, state_record))
            for (block, _, length), jobs in groups.items():
                for offset in range(0, len(jobs), micro):
                    chunk = jobs[offset:offset+micro]
                    states = torch.tensor([state["input_ids"] for _, state in chunk], dtype=torch.long, device=self.accelerator.device)
                    # Bind loop values: checkpoint recomputation happens later.
                    def selected_batch(batch, block=block, length=length, chunk=chunk):
                        with temporary_model_block_length(model, block):
                            logits = self._cld_logits(model, batch, length)
                            return tuple(logits[i, state["masked_positions"]].float() for i, (_, state) in enumerate(chunk))
                    if bool(getattr(self.args, "cld_gradient_checkpointing", True)):
                        selected = _cld_checkpoint(selected_batch, states)
                    else:
                        selected = selected_batch(states)
                    for (record, state_record), logits in zip(chunk, selected):
                        token, order = self._cld_state_losses(model, record, state_record, logits=logits)
                        token_losses.append(token)
                        order_losses.append(order)
        zero = next(
            parameter for parameter in model.parameters() if parameter.requires_grad
        ).sum() * 0.0
        return (
            torch.stack(token_losses).mean() if token_losses else zero,
            torch.stack(order_losses).mean() if order_losses else zero,
        )

    def _cld_kendall_for_record(self, record: Mapping[str, Any], prepared=None) -> float:
        if prepared is None:
            prompt_ids = self._cld_encode_prompt(record)
            _, trajectory = self._cld_generate_trajectory(prompt_ids)
        else:
            prompt_ids, _, trajectory = prepared
        mask_id = int(get_mask_id(tokenizer=self.processing_class, model=self.model))
        _, current_permutations = _trajectory_order(
            trajectory, prompt_length=prompt_ids.size(1),
            completion_length=sum(len(block) for block in record["reveal_steps"]),
            block_length=int(record["block_length"]), mask_id=mask_id,
        )
        scores = [
            normalized_kendall_similarity(old, new)
            for old, new in zip(record["permutations"], current_permutations)
        ]
        return float(sum(scores) / len(scores)) if scores else 1.0

    def cld_evaluate_kendall(self) -> dict[str, float]:
        """Normally re-decode fixed old prompts and log exact block Kendall."""
        if not self._cld_alignment_memory:
            return {}
        count = max(
            1,
            int(
                getattr(self.args, "cld_kendall_eval_records_per_domain", 1)
                or 1
            ),
        )
        grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for record in self._cld_alignment_memory:
            grouped[str(record.get("domain", "unknown"))].append(record)
        output: dict[str, float] = {}
        all_scores = []
        for domain in sorted(grouped):
            records = grouped[domain][:count]
            micro = max(1, int(getattr(self.args, "cld_capture_batch_size", 1)))
            if micro > 1 and is_llada2_moe(getattr(self, "model", None)):
                scores = [0.0] * len(records)
                for index, record, prepared in self._cld_batched_trajectories(records, micro):
                    scores[index] = self._cld_kendall_for_record(record, prepared)
            else:
                scores = [self._cld_kendall_for_record(record) for record in records]
            score = float(sum(scores) / len(scores))
            output[f"cld/kendall_similarity/{domain.replace('/', '_')}"] = score
            all_scores.extend(scores)
        output["cld/kendall_similarity"] = float(
            sum(all_scores) / len(all_scores)
        )
        if self.is_world_process_zero():
            self.log(output)
        return output

    def _cld_log_metric(self, name: str, value: torch.Tensor | float) -> None:
        mode = "eval" if self.control.should_evaluate else "train"
        metrics = getattr(self, "_metrics", None)
        if not isinstance(metrics, Mapping) or mode not in metrics:
            return
        if isinstance(value, torch.Tensor):
            number = self.accelerator.gather_for_metrics(value.detach()).mean().item()
        else:
            number = float(value)
        metrics[mode][name].append(float(number))

    def _cld_param_grad_norm(self, model, loss_term: torch.Tensor) -> float:
        """L2 norm of d(loss_term)/d(params), without disturbing the real backward.

        Diagnostic only; raw lambda values don't reflect actual gradient
        scale. Uses a separate retained-graph backward per term, so call sparingly.
        """
        if not torch.is_tensor(loss_term) or not loss_term.requires_grad:
            return 0.0
        params = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not params:
            return 0.0
        grads = torch.autograd.grad(loss_term, params, retain_graph=True, allow_unused=True)
        total = 0.0
        for grad in grads:
            if grad is not None:
                total += float(grad.detach().float().pow(2).sum())
        return total ** 0.5

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        native = super().compute_loss(
            model, inputs, return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )
        if return_outputs:
            native_loss, outputs = native
        else:
            native_loss, outputs = native, None
        alpha, lambda_trajectory = cld_trajectory_weights(self.args)
        if (
            not self._cld_enabled or not self._cld_alignment_memory
            or self.control.should_evaluate
            or lambda_trajectory == 0.0
            or bool(getattr(self.args, "cld_capture_only", False))
        ):
            return (native_loss, outputs) if return_outputs else native_loss
        every = max(1, int(getattr(self.args, "cld_every_steps", 1) or 1))
        step = int(getattr(self, "_step", getattr(self.state, "global_step", 0)) or 0)
        if step % every:
            return (native_loss, outputs) if return_outputs else native_loss
        # One trajectory discrepancy with two components, not two losses:
        #   D_traj  = alpha * D_token + (1 - alpha) * D_order
        #   L_total = L_RL_new + lambda_trajectory * D_traj
        token_discrepancy, order_discrepancy = self._cld_alignment_losses(model)
        trajectory_discrepancy = (
            alpha * token_discrepancy + (1.0 - alpha) * order_discrepancy
        )
        trajectory_alignment_loss = lambda_trajectory * trajectory_discrepancy
        total = native_loss + trajectory_alignment_loss
        self._cld_log_metric("cld/token_discrepancy", token_discrepancy)
        self._cld_log_metric("cld/order_discrepancy", order_discrepancy)
        self._cld_log_metric("cld/trajectory_discrepancy", trajectory_discrepancy)
        self._cld_log_metric(
            "cld/trajectory_alignment_loss", trajectory_alignment_loss
        )
        self._cld_log_metric("cld/total_loss", total)
        self._cld_log_metric("cld/loss/native_rl", native_loss)
        kendall_every = max(
            1, int(getattr(self.args, "cld_kendall_every_steps", 100) or 100)
        )
        if bool(getattr(self.args, "cld_log_gradient_norms", False)) and step % kendall_every == 0:
            self._cld_log_metric(
                "cld/grad_norm/native_rl", self._cld_param_grad_norm(model, native_loss)
            )
            self._cld_log_metric(
                "cld/grad_norm/trajectory_alignment",
                self._cld_param_grad_norm(model, trajectory_alignment_loss),
            )
        if step % kendall_every == 0:
            record = self._cld_sample_records()[0]
            score = self._cld_kendall_for_record(record)
            self._cld_log_metric("cld/kendall_similarity", score)
            domain = str(record.get("domain", "unknown")).replace("/", "_")
            self._cld_log_metric(f"cld/kendall_similarity/{domain}", score)
        return (total, outputs) if return_outputs else total


_CLD_CLASS_CACHE: dict[type, type] = {}


def enable_cld_on_trainer(trainer):
    if not cld_is_active(getattr(trainer, "args", None)):
        # Disabled, or lambda_trajectory == 0: strict sequential-RL
        # degeneration with no callback, memory, auxiliary forward, RNG
        # consumption or dynamic class replacement.
        return trainer
    original = trainer.__class__
    cls = _CLD_CLASS_CACHE.get(original)
    if cls is None:
        cls = type(f"CLD{original.__name__}", (CLDMixin, original), {})
        _CLD_CLASS_CACHE[original] = cls
    trainer.__class__ = cls
    trainer._init_cld()
    return trainer


def run_cld_kendall_only(trainer, grpo_config) -> dict[str, Any]:
    """Post-hoc trajectory-retention (S_K) score against an already-trained checkpoint.

    Bypasses training entirely: loads ``cld_memory_path``'s ``old_records``
    directly (every domain retained BEFORE this checkpoint's own domain was
    trained -- see ``_cld_memory_payload``, this is exactly H_i for
    i=1..T-1), re-decodes every one of them with the model already loaded
    onto ``trainer`` (the checkpoint under evaluation), and reports the full
    per-domain and overall average of ``normalized_kendall_similarity``
    between each record's stored historical order and the freshly re-decoded
    order. Unlike the periodic in-training diagnostic
    (``cld_kendall_eval_records_per_domain``, default 1 record),
    this always averages over every retained record for an exact figure.

    Call sites invoke this instead of ``trainer.train()`` when
    ``grpo_config.cld_kendall_only`` is set.
    """
    memory_path = str(getattr(grpo_config, "cld_memory_path", "") or "")
    if not memory_path:
        raise ValueError(
            "--cld_kendall_only requires --cld_memory_path pointing at the target "
            "checkpoint's own dcl_memory.json"
        )
    payload = _read_memory(memory_path)
    if not payload:
        raise ValueError(f"No valid CLD trajectory memory found at {memory_path!r}")
    old_records = payload.get("old_records", [])
    trainer._cld_alignment_memory = [dict(row) for row in old_records]
    if not trainer._cld_alignment_memory:
        raise ValueError(
            f"{memory_path!r} has no old_records (nothing was retained before this "
            "checkpoint's own domain -- S_K needs at least one prior domain)"
        )
    # Full average over every retained record per domain, not the cheap
    # 1-record/domain periodic training diagnostic.
    per_domain_counts: dict[str, int] = defaultdict(int)
    for row in trainer._cld_alignment_memory:
        per_domain_counts[str(row.get("domain", "unknown"))] += 1
    trainer.args.cld_kendall_eval_records_per_domain = max(per_domain_counts.values())

    raw_scores = trainer.cld_evaluate_kendall()
    result = {
        "kind": "cld_trajectory_retention",
        "version": 1,
        "memory_path": memory_path,
        "memory_stage_id": str(payload.get("stage_id", "")),
        "checkpoint": str(getattr(grpo_config, "model_path", "") or ""),
        "domains": sorted(per_domain_counts),
        "records_per_domain": dict(per_domain_counts),
        "sk_by_domain": {
            domain: raw_scores[f"cld/kendall_similarity/{domain.replace('/', '_')}"]
            for domain in per_domain_counts
            if f"cld/kendall_similarity/{domain.replace('/', '_')}" in raw_scores
        },
        "sk": raw_scores.get("cld/kendall_similarity"),
    }
    if trainer.is_world_process_zero():
        output_path = str(getattr(grpo_config, "cld_kendall_output", "") or "")
        if output_path:
            target = Path(output_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(temporary, target)
    return result
