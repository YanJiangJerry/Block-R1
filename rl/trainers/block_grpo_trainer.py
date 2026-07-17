"""
Block-GRPO: the dLLM itself predicts block size via a 1-token prefix, then generates the body.

No external memory bank. Training uses GRPO group stratification over block sizes plus an
optional efficiency reward. Inference: phase-1 block_length=1 predicts the size token.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import torch

from rl.trainers.block_grpo_generate import generate_two_phase
from rl.trainers.block_grpo_utils import (
    assign_stratified_block_sizes,
    filter_block_candidates,
    filter_well_encoded_candidates,
    parse_candidate_str,
)


class BlockGRPOPredictMixin:
    """Mixin: two-phase generation + efficiency reward shaping (single dLLM, no memory bank)."""

    _bgp_rollout_block_sizes: Optional[List[int]] = None
    _bgp_forced_block_sizes: Optional[List[int]] = None
    _bgp_forced_block_sizes_full: Optional[List[int]] = None
    _bgp_generate_offset: int = 0
    _bgp_chunk_sizes_acc: Optional[List[int]] = None

    def _bgp_enabled(self) -> bool:
        return bool(getattr(self.args, "use_block_grpo", False))

    def _bgp_max_prefix_len(self) -> int:
        from rl.trainers.block_grpo_utils import (
            build_candidate_token_seqs,
            estimate_max_prefix_tokens,
            max_prefix_tokens_from_seqs,
        )

        raw = getattr(self.args, "block_grpo_block_size_candidates", "1,4,8,16,32,64")
        cands = parse_candidate_str(raw)
        tok = getattr(self, "processing_class", None)
        if tok is not None:
            seqs = build_candidate_token_seqs(tok, cands)
            if seqs:
                return max_prefix_tokens_from_seqs(seqs)
        return estimate_max_prefix_tokens(cands)

    def _bgp_body_gen_length(self) -> int:
        return max(
            1,
            int(getattr(self.args, "max_completion_length", 256)) - self._bgp_max_prefix_len(),
        )

    def _bgp_candidates(self) -> List[int]:
        raw = getattr(self.args, "block_grpo_block_size_candidates", "1,4,8,16,32,64")
        body_ok = filter_block_candidates(
            parse_candidate_str(raw), self._bgp_body_gen_length()
        )
        tok = getattr(self, "processing_class", None)
        if tok is not None:
            enc = filter_well_encoded_candidates(tok, body_ok)
            if enc:
                return enc
        return body_ok or [8]

    def _bgp_teacher_force(self) -> bool:
        return bool(getattr(self.args, "block_grpo_teacher_force_size_token", True))

    def _bgp_infer_fallback(self) -> int:
        return int(getattr(self.args, "block_grpo_infer_fallback_block_size", 8) or 8)

    def _bgp_phase1_mode(self) -> str:
        return str(getattr(self.args, "block_grpo_phase1_mode", "auto") or "auto")

    def _bgp_prepare_forced_sizes(self, batch_size: int) -> None:
        if not self._bgp_enabled():
            self._bgp_forced_block_sizes = None
            return
        if self.control.should_evaluate:
            self._bgp_forced_block_sizes = None
            return
        strat = bool(getattr(self.args, "block_grpo_group_stratify", True))
        ng = int(getattr(self, "num_generations", 1) or 1)
        self._bgp_forced_block_sizes = assign_stratified_block_sizes(
            batch_size,
            ng,
            self._bgp_candidates(),
            stratify=strat,
            device=self.accelerator.device,
        )

    def _bgp_two_phase(
        self,
        generate_fn,
        model,
        prompt: torch.Tensor,
        *,
        steps: int,
        **gen_kwargs,
    ) -> torch.Tensor:
        total_gen = int(getattr(self.args, "max_completion_length", 256))
        forced = self._bgp_forced_block_sizes
        # Caller (d1/gdsd/...) may pass temperature/cfg_scale/mask_id/gen_length;
        # generate_two_phase / _run_gen set those themselves — pop to avoid duplicates.
        prompt_mask = gen_kwargs.pop("prompt_mask", None)
        temperature = float(
            gen_kwargs.pop(
                "temperature",
                getattr(self.args, "temperature", 0.0) or 0.0,
            )
        )
        cfg_scale = float(
            gen_kwargs.pop("cfg_scale", getattr(self.args, "cfg_scale", 0.0) or 0.0)
        )
        mask_id = gen_kwargs.pop("mask_id", getattr(self.args, "mask_id", None))
        gen_kwargs.pop("gen_length", None)
        gen_kwargs.pop("block_length", None)
        gen_kwargs.pop("steps", None)
        full, block_sizes, _ = generate_two_phase(
            generate_fn=generate_fn,
            model=model,
            prompt=prompt,
            total_gen_length=total_gen,
            steps=int(steps),
            tokenizer=self.processing_class,
            candidates=self._bgp_candidates(),
            forced_block_sizes=forced,
            teacher_force_size_token=self._bgp_teacher_force() and forced is not None,
            fallback_block_size=int(getattr(self.args, "block_length", 32) or 32),
            infer_fallback_block_size=self._bgp_infer_fallback(),
            phase1_mode=self._bgp_phase1_mode(),
            mask_id=mask_id,
            temperature=temperature,
            cfg_scale=cfg_scale,
            prompt_mask=prompt_mask,
            **gen_kwargs,
        )
        self._bgp_rollout_block_sizes = block_sizes
        return full

    def generate(self, model, prompt, block_length=32, **kwargs):
        if not self._bgp_enabled():
            return super().generate(model, prompt, block_length=block_length, **kwargs)

        bs = int(prompt.shape[0])
        offset = int(getattr(self, "_bgp_generate_offset", 0) or 0)
        full = getattr(self, "_bgp_forced_block_sizes_full", None)

        if self.control.should_evaluate:
            self._bgp_forced_block_sizes = None
        elif full is not None and len(full) >= offset + bs:
            self._bgp_forced_block_sizes = full[offset : offset + bs]
        else:
            self._bgp_prepare_forced_sizes(bs)

        steps = kwargs.pop("steps", getattr(self.args, "diffusion_steps", 128))
        out = self._bgp_two_phase(super().generate, model, prompt, steps=steps, **kwargs)

        acc = getattr(self, "_bgp_chunk_sizes_acc", None)
        if acc is not None and self._bgp_rollout_block_sizes:
            acc.extend(int(x) for x in self._bgp_rollout_block_sizes)
        self._bgp_generate_offset = offset + bs
        return out

    def _custom_rollout_generate(
        self,
        unwrapped_model,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        device: torch.device,
        *,
        steps: int,
        temperature: float,
        cfg_scale: float,
        use_fp16: bool,
    ) -> torch.Tensor:
        """Hook used by StableDRLTrainer for two-phase SPG rollouts."""
        from rl.trainers.stable_drl_svpo import generate_spg

        batch_size = int(prompt_ids.shape[0])
        full_forced = getattr(self, "_bgp_forced_block_sizes_full", None)
        if full_forced is None or len(full_forced) != batch_size:
            self._bgp_prepare_forced_sizes(batch_size)
            full_forced = self._bgp_forced_block_sizes
        chunk_size = int(getattr(self.args, "generation_batch_size", 0) or 0)

        def _spg_gen(model, prompt, gen_length, block_length, steps, **kw):
            sub_pm = kw.get("prompt_mask")
            return generate_spg(
                model=model,
                prompt=prompt,
                steps=steps,
                gen_length=gen_length,
                block_length=block_length,
                temperature=temperature,
                cfg_scale=cfg_scale,
                remasking=self.args.remasking,
                mask_id=self.args.mask_id,
                prompt_mask=sub_pm,
                use_fp16=use_fp16,
                tokenizer=self.processing_class,
            )

        def _run_chunk(start: int, end: int) -> torch.Tensor:
            if full_forced is not None:
                self._bgp_forced_block_sizes = full_forced[start:end]
            else:
                self._bgp_forced_block_sizes = None
            return self._bgp_two_phase(
                _spg_gen,
                unwrapped_model,
                prompt_ids[start:end],
                steps=steps,
                prompt_mask=prompt_mask[start:end] if prompt_mask is not None else None,
            )

        if chunk_size <= 0 or chunk_size >= batch_size:
            out = _run_chunk(0, batch_size)
            self._bgp_forced_block_sizes = full_forced
            return out

        chunks: List[torch.Tensor] = []
        all_sizes: List[int] = []
        for start in range(0, batch_size, chunk_size):
            end = min(start + chunk_size, batch_size)
            chunks.append(_run_chunk(start, end))
            if self._bgp_rollout_block_sizes:
                all_sizes.extend(int(x) for x in self._bgp_rollout_block_sizes)
        self._bgp_rollout_block_sizes = all_sizes
        self._bgp_forced_block_sizes = full_forced
        return torch.cat(chunks, dim=0)

    def _maybe_adjust_rollout_rewards(
        self, rewards: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        if not self._bgp_enabled():
            return rewards
        sizes = self._bgp_rollout_block_sizes
        if not sizes:
            return rewards
        try:
            from accelerate.utils import gather_object

            gathered = gather_object(list(sizes))
            sizes = [int(x) for part in gathered for x in part]
        except Exception:
            sizes = [int(x) for x in sizes]
        if len(sizes) != int(rewards.shape[0]):
            return rewards
        eff_w = float(getattr(self.args, "block_grpo_efficiency_weight", 0.0) or 0.0)
        if eff_w <= 0:
            return rewards
        cands = self._bgp_candidates()
        max_bs = float(max(cands)) if cands else 1.0
        bs_t = torch.tensor(sizes, device=device, dtype=rewards.dtype)
        return rewards + eff_w * (bs_t / max_bs)

    def _generate_and_score_completions(
        self, inputs: dict[str, Union[torch.Tensor, Any]]
    ):
        self._bgp_rollout_block_sizes = None
        self._bgp_forced_block_sizes = None
        self._bgp_forced_block_sizes_full = None
        self._bgp_generate_offset = 0
        self._bgp_chunk_sizes_acc = []

        if (
            self._bgp_enabled()
            and not self.control.should_evaluate
            and inputs
        ):
            batch_size = len(inputs)
            strat = bool(getattr(self.args, "block_grpo_group_stratify", True))
            ng = int(getattr(self, "num_generations", 1) or 1)
            self._bgp_forced_block_sizes_full = assign_stratified_block_sizes(
                batch_size,
                ng,
                self._bgp_candidates(),
                stratify=strat,
                device=self.accelerator.device,
            )

        out = super()._generate_and_score_completions(inputs)

        if self._bgp_chunk_sizes_acc:
            self._bgp_rollout_block_sizes = self._bgp_chunk_sizes_acc

        return out


def get_block_grpo_trainer(base_algo: str):
    base_algo = str(base_algo).lower().strip()
    if base_algo in ("d1", "b1_d1"):
        from rl.trainers.diffu_grpo_trainer import DiffuGRPOTrainer as _Base
    elif base_algo in ("d2", "b1_d2"):
        from rl.trainers.d2_grpo_trainer import D2GRPOTrainer as _Base
    elif base_algo in ("wd1", "b1_wll"):
        from rl.trainers.wd1_grpo_trainer import RevDiffuGRPOTrainer as _Base
    elif base_algo in ("wd1_pos",):
        from rl.trainers.rev_grpo_trainer_psr import RevPSRDiffuGRPOTrainer as _Base
    elif base_algo in ("stable_drl", "b1_stable_drl"):
        from rl.trainers.stable_drl_trainer import StableDRLTrainer as _Base
    elif base_algo in ("opsd", "b1_opsd"):
        from rl.trainers.opsd_trainer import OPSDTrainer as _Base
    elif base_algo in ("gdsd", "b1_gdsd"):
        from rl.trainers.gdsd_trainer import GDSDTrainer as _Base
    elif base_algo in ("gdpo", "b1_gdpo"):
        from rl.trainers.gdpo_trainer import GDPOTrainer as _Base
    elif base_algo in ("mdpo", "b1_mdpo"):
        from rl.trainers.mdpo_trainer import MDPOTrainer as _Base
    elif base_algo in ("espo", "b1_espo"):
        from rl.trainers.espo_trainer import ESPOTrainer as _Base
    elif base_algo in ("just_grpo", "b1_just_grpo"):
        from rl.trainers.just_grpo_trainer import JustGRPOTrainer as _Base
    else:
        raise ValueError(f"[Block-GRPO] Unsupported base algorithm: {base_algo!r}")

    name = f"BlockGRPO_{_Base.__name__}"

    class _BlockGRPOTrainer(BlockGRPOPredictMixin, _Base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            from rl.trainers.train_utils import register_deepspeed_scheduler_fix

            register_deepspeed_scheduler_fix(self, label="Block-GRPO")

    _BlockGRPOTrainer.__name__ = name
    return _BlockGRPOTrainer
