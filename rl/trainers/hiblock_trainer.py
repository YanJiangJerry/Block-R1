"""
HiBlock: the dLLM predicts block size via a decimal token prefix, then generates the body.

No external memory bank. Training uses GRPO group stratification over block sizes plus an
optional efficiency reward. Inference: phase-1 constrained decoding predicts the size prefix.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import torch

from rl.trainers.hiblock_generate import generate_two_phase
from rl.trainers.hiblock_utils import (
    assign_stratified_block_sizes,
    build_candidate_token_seqs,
    filter_block_candidates,
    filter_well_encoded_candidates,
    max_prefix_tokens_from_seqs,
    parse_candidate_str,
)


def _flatten_gathered_ints(value: Any) -> List[int]:
    """Normalize Accelerate versions that return either flat or nested objects."""
    if isinstance(value, torch.Tensor):
        return [int(x) for x in value.detach().cpu().reshape(-1).tolist()]
    if isinstance(value, (list, tuple)):
        out: List[int] = []
        for item in value:
            out.extend(_flatten_gathered_ints(item))
        return out
    try:
        return [int(value)]
    except (TypeError, ValueError):
        return []


def quality_gated_parallelism_bonus(
    rewards: torch.Tensor,
    block_sizes: torch.Tensor,
    *,
    candidates: List[int],
    num_generations: int,
    weight: float,
) -> torch.Tensor:
    """
    Reward larger blocks only when their task reward is competitive in the group.

    The gate is zero for a constant-reward group, so sparse tasks do not receive an
    artificial learning signal that always pushes the policy towards the largest block.
    """
    bonus = torch.zeros_like(rewards)
    ng = max(1, int(num_generations))
    if rewards.numel() == 0 or rewards.numel() % ng != 0 or float(weight) <= 0:
        return bonus

    cands = [int(c) for c in candidates if int(c) > 0]
    if not cands:
        return bonus
    min_bs, max_bs = float(min(cands)), float(max(cands))
    if max_bs <= min_bs:
        return bonus
    bs = block_sizes.to(device=rewards.device, dtype=torch.float32).clamp_min(1.0)
    efficiency = (torch.log2(bs) - torch.log2(bs.new_tensor(min_bs))) / (
        torch.log2(bs.new_tensor(max_bs)) - torch.log2(bs.new_tensor(min_bs))
    )
    efficiency = efficiency.clamp(0.0, 1.0).to(dtype=rewards.dtype)

    grouped = rewards.float().view(-1, ng)
    group_min = grouped.min(dim=1, keepdim=True).values
    group_span = grouped.max(dim=1, keepdim=True).values - group_min
    quality = torch.where(
        group_span > 1e-6,
        (grouped - group_min) / group_span.clamp_min(1e-6),
        torch.zeros_like(grouped),
    ).reshape_as(rewards)
    return float(weight) * quality.to(rewards.dtype) * efficiency


class HiBlockPredictMixin:
    """Mixin: two-phase generation + efficiency reward shaping (single dLLM, no memory bank)."""

    _hiblock_rollout_block_sizes: Optional[List[int]] = None
    _hiblock_forced_block_sizes: Optional[List[int]] = None
    _hiblock_forced_block_sizes_full: Optional[List[int]] = None
    _hiblock_generate_offset: int = 0
    _hiblock_chunk_sizes_acc: Optional[List[int]] = None
    _hiblock_warned_size_mismatch: bool = False

    def _hiblock_enabled(self) -> bool:
        return bool(getattr(self.args, "use_hiblock", False))

    def _hiblock_max_prefix_len(self) -> int:
        from rl.trainers.hiblock_utils import (
            build_candidate_token_seqs,
            estimate_max_prefix_tokens,
            max_prefix_tokens_from_seqs,
        )

        raw = getattr(self.args, "hiblock_block_size_candidates", "1,4,8,16,32,64")
        cands = parse_candidate_str(raw)
        tok = getattr(self, "processing_class", None)
        if tok is not None:
            seqs = build_candidate_token_seqs(tok, cands)
            if seqs:
                return max_prefix_tokens_from_seqs(seqs)
        return estimate_max_prefix_tokens(cands)

    def _hiblock_body_gen_length(self) -> int:
        return max(
            1,
            int(getattr(self.args, "max_completion_length", 256)) - self._hiblock_max_prefix_len(),
        )

    def _hiblock_candidates(self) -> List[int]:
        raw = getattr(self.args, "hiblock_block_size_candidates", "1,4,8,16,32,64")
        body_ok = filter_block_candidates(
            parse_candidate_str(raw), self._hiblock_body_gen_length()
        )
        tok = getattr(self, "processing_class", None)
        if tok is not None:
            enc = filter_well_encoded_candidates(tok, body_ok)
            if enc:
                return enc
        return body_ok or [8]

    def _hiblock_teacher_force(self) -> bool:
        return bool(getattr(self.args, "hiblock_teacher_force_size_token", True))

    def _hiblock_infer_fallback(self) -> int:
        return int(getattr(self.args, "hiblock_infer_fallback_block_size", 8) or 8)

    def _hiblock_phase1_mode(self) -> str:
        return str(getattr(self.args, "hiblock_phase1_mode", "auto") or "auto")

    def _hiblock_prepare_forced_sizes(self, batch_size: int) -> None:
        if not self._hiblock_enabled():
            self._hiblock_forced_block_sizes = None
            return
        if self.control.should_evaluate or not self._hiblock_teacher_force():
            self._hiblock_forced_block_sizes = None
            return
        strat = bool(getattr(self.args, "hiblock_group_stratify", True))
        ng = int(getattr(self, "num_generations", 1) or 1)
        self._hiblock_forced_block_sizes = assign_stratified_block_sizes(
            batch_size,
            ng,
            self._hiblock_candidates(),
            stratify=strat,
            device=self.accelerator.device,
        )

    def _hiblock_two_phase(
        self,
        generate_fn,
        model,
        prompt: torch.Tensor,
        *,
        steps: int,
        **gen_kwargs,
    ) -> torch.Tensor:
        total_gen = int(getattr(self.args, "max_completion_length", 256))
        forced = self._hiblock_forced_block_sizes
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
        full, block_sizes, size_fallbacks = generate_two_phase(
            generate_fn=generate_fn,
            model=model,
            prompt=prompt,
            total_gen_length=total_gen,
            steps=int(steps),
            tokenizer=self.processing_class,
            candidates=self._hiblock_candidates(),
            forced_block_sizes=forced,
            teacher_force_size_token=self._hiblock_teacher_force() and forced is not None,
            fallback_block_size=int(getattr(self.args, "block_length", 32) or 32),
            infer_fallback_block_size=self._hiblock_infer_fallback(),
            phase1_mode=self._hiblock_phase1_mode(),
            mask_id=mask_id,
            temperature=temperature,
            cfg_scale=cfg_scale,
            prompt_mask=prompt_mask,
            **gen_kwargs,
        )
        if not self._hiblock_teacher_force() and not self.control.should_evaluate and any(size_fallbacks):
            raise RuntimeError("Model-sampled HiBlock rollout used a fallback size; refusing to train on externally substituted action tokens")
        self._hiblock_rollout_block_sizes = block_sizes
        return full

    def generate(self, model, prompt, block_length=32, **kwargs):
        if not self._hiblock_enabled():
            return super().generate(model, prompt, block_length=block_length, **kwargs)

        bs = int(prompt.shape[0])
        offset = int(getattr(self, "_hiblock_generate_offset", 0) or 0)
        full = getattr(self, "_hiblock_forced_block_sizes_full", None)

        if self.control.should_evaluate:
            self._hiblock_forced_block_sizes = None
        elif full is not None and len(full) >= offset + bs:
            self._hiblock_forced_block_sizes = full[offset : offset + bs]
        else:
            self._hiblock_prepare_forced_sizes(bs)

        steps = kwargs.pop("steps", getattr(self.args, "diffusion_steps", 128))
        out = self._hiblock_two_phase(super().generate, model, prompt, steps=steps, **kwargs)

        acc = getattr(self, "_hiblock_chunk_sizes_acc", None)
        if acc is not None and self._hiblock_rollout_block_sizes:
            acc.extend(int(x) for x in self._hiblock_rollout_block_sizes)
        self._hiblock_generate_offset = offset + bs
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
        full_forced = getattr(self, "_hiblock_forced_block_sizes_full", None)
        if full_forced is None or len(full_forced) != batch_size:
            self._hiblock_prepare_forced_sizes(batch_size)
            full_forced = self._hiblock_forced_block_sizes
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
                self._hiblock_forced_block_sizes = full_forced[start:end]
            else:
                self._hiblock_forced_block_sizes = None
            return self._hiblock_two_phase(
                _spg_gen,
                unwrapped_model,
                prompt_ids[start:end],
                steps=steps,
                prompt_mask=prompt_mask[start:end] if prompt_mask is not None else None,
            )

        if chunk_size <= 0 or chunk_size >= batch_size:
            out = _run_chunk(0, batch_size)
            self._hiblock_forced_block_sizes = full_forced
            return out

        chunks: List[torch.Tensor] = []
        all_sizes: List[int] = []
        for start in range(0, batch_size, chunk_size):
            end = min(start + chunk_size, batch_size)
            chunks.append(_run_chunk(start, end))
            if self._hiblock_rollout_block_sizes:
                all_sizes.extend(int(x) for x in self._hiblock_rollout_block_sizes)
        self._hiblock_rollout_block_sizes = all_sizes
        self._hiblock_forced_block_sizes = full_forced
        return torch.cat(chunks, dim=0)

    def _maybe_adjust_rollout_rewards(
        self, rewards: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        if not self._hiblock_enabled():
            return rewards
        sizes = self._hiblock_rollout_block_sizes
        if not sizes:
            return rewards
        try:
            from accelerate.utils import gather_object

            gathered = gather_object(list(sizes))
            sizes = _flatten_gathered_ints(gathered)
        except Exception:
            sizes = [int(x) for x in sizes]
        if len(sizes) != int(rewards.shape[0]):
            if not self._hiblock_warned_size_mismatch:
                print(
                    "[HiBlock] WARNING: block-size/reward gather mismatch "
                    f"({len(sizes)} sizes vs {int(rewards.shape[0])} rewards); "
                    "skipping the parallelism bonus for this rollout.",
                    flush=True,
                )
                self._hiblock_warned_size_mismatch = True
            return rewards
        # Persist actual group actions once per rollout, including balanced forcing.
        if getattr(self.accelerator, "is_main_process", True):
            import json, os, time
            from pathlib import Path
            ng = int(getattr(self, "num_generations", 1) or 1)
            record = {"time": time.time(), "step": int(self.state.global_step),
                      "mode": "eval" if self.control.should_evaluate else "train",
                      "teacher_forced": bool(getattr(self.args, "hiblock_teacher_force_size_token", True)),
                      "stratified": bool(getattr(self.args, "hiblock_group_stratify", True)),
                      "num_generations": ng, "sizes": sizes,
                      "groups": [sizes[i:i+ng] for i in range(0,len(sizes),ng)]}
            dest = Path(self.args.output_dir) / "block_size_rollouts.jsonl"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("a") as handle:
                handle.write(json.dumps(record)+"\n")
        eff_w = float(getattr(self.args, "hiblock_efficiency_weight", 0.3) or 0.0)
        cands = self._hiblock_candidates()
        bs_t = torch.tensor(sizes, device=device, dtype=rewards.dtype)
        mode = str(
            getattr(self.args, "hiblock_efficiency_mode", "quality_gated")
            or "quality_gated"
        ).lower()
        warmup = max(
            0, int(getattr(self.args, "hiblock_efficiency_warmup_steps", 0) or 0)
        )
        global_step = int(getattr(getattr(self, "state", None), "global_step", 0) or 0)

        bonus = torch.zeros_like(rewards)
        bonus_active = (
            eff_w > 0 and global_step >= warmup and mode not in ("off", "none")
        )
        if bonus_active:
            if mode in ("quality_gated", "gated"):
                bonus = quality_gated_parallelism_bonus(
                    rewards,
                    bs_t,
                    candidates=cands,
                    num_generations=int(getattr(self, "num_generations", 1) or 1),
                    weight=eff_w,
                )
            elif mode in ("legacy", "legacy_linear", "linear"):
                max_bs = float(max(cands)) if cands else 1.0
                bonus = eff_w * (bs_t / max_bs)
            else:
                raise ValueError(
                    "hiblock_efficiency_mode must be quality_gated, "
                    f"legacy_linear, or off; got {mode!r}"
                )

        metrics = getattr(self, "_metrics", None)
        if metrics is not None:
            metric_mode = "eval" if self.control.should_evaluate else "train"
            forced_stratified_train = (
                metric_mode == "train"
                and bool(getattr(self.args, "hiblock_group_stratify", True))
                and bool(
                    getattr(self.args, "hiblock_teacher_force_size_token", True)
                )
            )
            try:
                # With stratified teacher forcing these are fixed rollout-allocation
                # statistics, not learned policy statistics. Avoid sending constant
                # 0.25 fractions / mean block size to W&B on every training rollout.
                if not forced_stratified_train:
                    metrics[metric_mode]["hiblock/block_size_mean"].append(
                        float(bs_t.float().mean().item())
                    )
                    ng = int(getattr(self, "num_generations", 1) or 1)
                    if bs_t.numel() % ng == 0:
                        diversity = [float(torch.unique(group).numel()) for group in bs_t.reshape(-1,ng)]
                        metrics[metric_mode]["hiblock/group_unique_sizes"].append(sum(diversity)/len(diversity))
                    for candidate in cands:
                        metrics[metric_mode][
                            f"hiblock/size_{candidate}_fraction"
                        ].append(float((bs_t == int(candidate)).float().mean().item()))
                # Before warmup this value is forced to zero and carries no signal.
                if bonus_active:
                    metrics[metric_mode]["hiblock/parallelism_bonus"].append(
                        float(bonus.float().mean().item())
                    )
            except (AttributeError, KeyError, TypeError):
                pass
        return rewards + bonus

    def _maybe_adjust_hiblock_completion_mask(
        self, completion_mask: torch.Tensor
    ) -> torch.Tensor:
        """Mask right-alignment padding caused by variable-length decimal prefixes."""
        if not self._hiblock_enabled() or not isinstance(completion_mask, torch.Tensor):
            return completion_mask
        sizes = self._hiblock_rollout_block_sizes
        if not sizes or len(sizes) != int(completion_mask.shape[0]):
            return completion_mask
        seq_map = build_candidate_token_seqs(self.processing_class, self._hiblock_candidates())
        max_prefix = max_prefix_tokens_from_seqs(seq_map)
        adjusted = completion_mask.clone()
        for row, block_size in enumerate(sizes):
            prefix_len = len(seq_map.get(int(block_size), []))
            alignment_pad = max(0, max_prefix - prefix_len)
            if alignment_pad:
                adjusted[row, -alignment_pad:] = 0
        return adjusted

    def _hiblock_behavior_lambda(self) -> float:
        return float(getattr(self.args, "hiblock_behavior_weight_lambda", 0.0) or 0.0)

    def _hiblock_behavior_weights(self, out: dict) -> Optional[torch.Tensor]:
        """w_g = (1 - lambda) + lambda * pi_old(c_g | x) / q, from the frozen rollout policy."""
        import json
        from pathlib import Path

        from trl.models import unwrap_model_for_generation

        from rl.trainers.hiblock_phase1 import candidate_action_probs

        lam = self._hiblock_behavior_lambda()
        cands = [int(c) for c in self._hiblock_candidates()]
        ng = int(getattr(self, "num_generations", 1) or 1)
        sizes = [int(s) for s in (self._hiblock_rollout_block_sizes or [])]
        prompt_ids, prompt_mask = out["prompt_ids"], out["prompt_mask"]
        rows = int(prompt_ids.shape[0])
        balanced = (
            self._hiblock_teacher_force()
            and bool(getattr(self.args, "hiblock_group_stratify", True))
            and ng == len(cands)
            and len(sizes) == rows
            and rows % ng == 0
            and all(sorted(sizes[i : i + ng]) == sorted(cands) for i in range(0, rows, ng))
        )
        if not balanced:
            if lam > 0:
                raise RuntimeError(
                    "Behaviour weighting assumes q = 1/|C|: every group must hold each candidate exactly once "
                    f"(candidates={cands}, num_generations={ng}, sizes={sizes[:ng]})"
                )
            return None
        grouped_ids = prompt_ids.view(rows // ng, ng, -1)
        if not bool((grouped_ids == grouped_ids[:, :1]).all()):
            raise RuntimeError("Rollouts of one GRPO group do not share a prompt")
        with unwrap_model_for_generation(self.model_wrapped, self.accelerator) as policy:
            probs, order = candidate_action_probs(
                policy,
                prompt_ids[::ng],
                self.processing_class,
                cands,
                mask_id=int(self.args.mask_id),
                prompt_mask=prompt_mask[::ng],
                temperature=float(getattr(self.args, "hiblock_behavior_weight_temperature", 1.0) or 1.0),
                cfg_scale=float(getattr(self.args, "cfg_scale", 0.0) or 0.0),
            )
        if not bool(torch.isfinite(probs).all()) or bool((probs < 0).any()):
            raise FloatingPointError("Old block-size probabilities are not finite and non-negative")
        if not torch.allclose(probs.sum(-1), torch.ones_like(probs[:, 0]), atol=1e-6):
            raise FloatingPointError("Old block-size probabilities do not sum to one")
        column = torch.tensor([order.index(s) for s in sizes], device=probs.device).view(-1, ng)
        selected = probs.gather(1, column)
        importance = selected * float(len(cands))
        weight = ((1.0 - lam) + lam * importance).reshape(-1).float().detach()

        advantages = out["advantages"].detach().float().view(-1, ng).cpu()
        by_size = lambda t: {  # noqa: E731
            str(c): float(t.reshape(-1)[column.reshape(-1).cpu() == i].mean()) for i, c in enumerate(order)
        }
        entropy = float(-(probs * probs.clamp_min(1e-30).log()).sum(-1).mean())
        metrics = getattr(self, "_metrics", None)
        if metrics is not None:
            metrics["train"]["hiblock/old_policy_entropy"].append(entropy)
            metrics["train"]["hiblock/behavior_weight_max"].append(float(weight.max()))
            for i, c in enumerate(order):
                metrics["train"][f"hiblock/old_prob_{c}"].append(float(probs[:, i].mean()))
        if getattr(self.accelerator, "is_main_process", True):
            record = {
                "step": int(self.state.global_step),
                "lambda": lam,
                "candidates": order,
                "old_probs": [[round(float(v), 6) for v in row] for row in probs.cpu()],
                "sizes": [sizes[i : i + ng] for i in range(0, rows, ng)],
                "weights": [[round(float(v), 6) for v in row] for row in weight.view(-1, ng).cpu()],
                "importance_sum": [round(float(v), 6) for v in importance.sum(-1).cpu()],
                "advantages": [[round(float(v), 6) for v in row] for row in advantages],
                "mean_old_prob_by_size": {str(c): float(probs[:, i].mean()) for i, c in enumerate(order)},
                "mean_weight_by_size": by_size(weight.view(-1, ng).cpu()),
                "mean_advantage_by_size": by_size(advantages),
                "old_policy_entropy": entropy,
            }
            dest = Path(self.args.output_dir) / "behavior_weight_diagnostics.jsonl"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
        return weight

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        lam = self._hiblock_behavior_lambda()
        if lam > 0 and self._hiblock_enabled() and not self.control.should_evaluate:
            from rl.trainers.stable_drl_trainer import StableDRLTrainer

            # Scaling the advantage by w_g >= 0 scales that rollout's surrogate and nothing else: reward_mask,
            # the length normaliser and the SNIS current/old weights do not depend on the advantage.
            if not isinstance(self, StableDRLTrainer):
                raise NotImplementedError("hiblock_behavior_weight_lambda > 0 is implemented for hiblock_stable_drl")
            weight = inputs.get("hiblock_rollout_weight")
            if weight is None:
                raise RuntimeError("Behaviour weights are missing from the rollout batch")
            inputs = dict(inputs)
            inputs["advantages"] = inputs["advantages"] * weight.to(inputs["advantages"])
        return super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )

    def _generate_and_score_completions(
        self, inputs: dict[str, Union[torch.Tensor, Any]]
    ):
        self._hiblock_rollout_block_sizes = None
        self._hiblock_forced_block_sizes = None
        self._hiblock_forced_block_sizes_full = None
        self._hiblock_generate_offset = 0
        self._hiblock_chunk_sizes_acc = []

        if (
            self._hiblock_enabled()
            and not self.control.should_evaluate
            and self._hiblock_teacher_force()
            and inputs
        ):
            batch_size = len(inputs)
            strat = bool(getattr(self.args, "hiblock_group_stratify", True))
            ng = int(getattr(self, "num_generations", 1) or 1)
            self._hiblock_forced_block_sizes_full = assign_stratified_block_sizes(
                batch_size,
                ng,
                self._hiblock_candidates(),
                stratify=strat,
                device=self.accelerator.device,
            )

        out = super()._generate_and_score_completions(inputs)

        if self._hiblock_chunk_sizes_acc:
            self._hiblock_rollout_block_sizes = self._hiblock_chunk_sizes_acc

        if isinstance(out, dict) and isinstance(out.get("completion_mask"), torch.Tensor):
            out["completion_mask"] = self._maybe_adjust_hiblock_completion_mask(
                out["completion_mask"]
            )

        if (
            self._hiblock_enabled()
            and not self.control.should_evaluate
            and isinstance(out, dict)
            and (self._hiblock_behavior_lambda() > 0 or bool(getattr(self.args, "hiblock_behavior_diagnostics", False)))
        ):
            weight = self._hiblock_behavior_weights(out)
            if weight is not None:
                out["hiblock_rollout_weight"] = weight

        return out


def get_hiblock_trainer(base_algo: str):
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
        raise ValueError(f"[HiBlock] Unsupported base algorithm: {base_algo!r}")

    name = f"HiBlock_{_Base.__name__}"

    class _HiBlockTrainer(HiBlockPredictMixin, _Base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            from rl.trainers.train_utils import register_deepspeed_scheduler_fix

            register_deepspeed_scheduler_fix(self, label="HiBlock")

    _HiBlockTrainer.__name__ = name
    return _HiBlockTrainer
