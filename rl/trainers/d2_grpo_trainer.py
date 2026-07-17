"""
d2-StepMerge trainer for dLLM-RL (Wang et al., arXiv:2509.21474).

Extends :class:`DiffuGRPOTrainer` with N-segment trajectory likelihoods:
record intermediate denoising states, optimize one segment per micro-step
(loss scaled by N), and sum segment CEs for old/ref log-probs.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from accelerate.utils import gather, gather_object
from torch import nn
from transformers import Trainer
from trl.data_utils import is_conversational, maybe_apply_chat_template
from trl.extras.profiling import profiling_context, profiling_decorator
from trl.import_utils import is_rich_available
from trl.models import unwrap_model_for_generation
from trl.trainer.utils import print_prompt_completions_sample

from rl.llada2_compat import generate_llada2, is_llada2_moe
from rl.trainers.diffu_grpo_trainer import DiffuGRPOTrainer, RewardFunc
from rl.trainers.dynamic_generate import dynamic_generate
from rl.trainers.train_utils import (
    append_per_domain_reward_metrics,
    apply_dream_logits_shift,
    get_mask_id,
    grpo_group_normalized_advantages,
    register_deepspeed_scheduler_fix,
)


def resolve_d2_n(args) -> int:
    """Prefer ``d2_N``; accept legacy ``N`` from the d2 repo scripts."""
    for key in ("d2_N", "N"):
        v = getattr(args, key, None)
        if v is not None:
            try:
                n = int(v)
                if n >= 1:
                    return n
            except (TypeError, ValueError):
                pass
    return 1


class D2GRPOTrainer(DiffuGRPOTrainer):
    """d2-StepMerge GRPO trainer (standard LLaDA / Dream / LLaDA2 compatible)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._d2_N = resolve_d2_n(self.args)
        setattr(self.args, "d2_N", self._d2_N)
        # Keep a short alias so ported snippets that read self.args.N still work.
        setattr(self.args, "N", self._d2_N)

        # Paths without StepMerge trajectories must use DiffuGRPO buffering
        # (otherwise N-way reuse silently over-trains the same DiffuGRPO loss).
        self._d2_is_b1 = "b1_d2" in str(getattr(self.args, "trainer_type", "") or "")
        try:
            self._d2_moe_no_traj = bool(is_llada2_moe(self.model))
        except Exception:
            self._d2_moe_no_traj = False
        ga = int(getattr(self.args, "gradient_accumulation_steps", 1) or 1)
        if (
            (not self._d2_is_b1)
            and (not self._d2_moe_no_traj)
            and ga % self._d2_N != 0
        ):
            raise ValueError(
                f"[d2-StepMerge] gradient_accumulation_steps ({ga}) must be divisible "
                f"by d2_N ({self._d2_N}). Typical: N=8 with grad_accum=16."
            )

        self._d2_traj_slots: Optional[List[Optional[torch.Tensor]]] = None
        self._d2_tmask_slots: Optional[List[Optional[torch.Tensor]]] = None
        self._d2_collect_total: Optional[int] = None
        self._d2_collect_offset: int = 0
        self._d2_traj_seq_len: Optional[int] = None
        self._d2_warned_moe_fallback = False
        register_deepspeed_scheduler_fix(self, label="d2-StepMerge")

    def _d2_use_diffu_buffer(self) -> bool:
        return bool(self._d2_is_b1) or bool(getattr(self, "_d2_moe_no_traj", False))

    # ------------------------------------------------------------------
    # Trajectory collectors (plain / Block-GRPO / R1 multi-call generate)
    # ------------------------------------------------------------------
    def _d2_begin_collect(self, total_bs: int, seq_len: Optional[int] = None) -> None:
        n = self._d2_N
        self._d2_collect_total = int(total_bs)
        self._d2_collect_offset = 0
        self._d2_traj_seq_len = seq_len
        self._d2_traj_slots = [None] * n
        self._d2_tmask_slots = [None] * n

    def _d2_scatter_trajectory(
        self,
        trajectory: Sequence[torch.Tensor],
        trajectory_mask: Sequence[torch.Tensor],
        row_indices: Optional[Sequence[int]] = None,
    ) -> None:
        """Write a generate() chunk into full-batch trajectory buffers."""
        if self._d2_traj_slots is None or self._d2_collect_total is None:
            # Opportunistic single-shot store (last call wins) — used when wrapper
            # forgot to call _d2_begin_collect.
            self._d2_last_trajectory = list(trajectory)
            self._d2_last_trajectory_mask = list(trajectory_mask)
            return

        n = self._d2_N
        assert len(trajectory) == n and len(trajectory_mask) == n
        chunk_bs = int(trajectory[0].shape[0])
        seq_len = int(trajectory[0].shape[1])
        device = trajectory[0].device
        dtype = trajectory[0].dtype

        if row_indices is None:
            start = self._d2_collect_offset
            idxs = list(range(start, start + chunk_bs))
            self._d2_collect_offset = start + chunk_bs
        else:
            idxs = [int(i) for i in row_indices]

        if self._d2_traj_seq_len is None:
            self._d2_traj_seq_len = seq_len

        target_len = int(self._d2_traj_seq_len)
        total = int(self._d2_collect_total)

        for k in range(n):
            if self._d2_traj_slots[k] is None:
                self._d2_traj_slots[k] = torch.full(
                    (total, target_len),
                    int(
                        getattr(self.args, "mask_id", None)
                        or get_mask_id(
                            tokenizer=getattr(self, "processing_class", None),
                            default=126336,
                        )
                    ),
                    dtype=dtype,
                    device=device,
                )
                self._d2_tmask_slots[k] = torch.zeros(
                    (total, target_len), dtype=torch.long, device=device
                )

            for li, gi in enumerate(idxs):
                if gi < 0 or gi >= total:
                    continue
                src_t = trajectory[k][li]
                src_m = trajectory_mask[k][li]
                # Block-GRPO pads completions on the right, so left-align shorter
                # (prompt|size|body) trajectories into (prompt|size|body|pad).
                if src_t.numel() == target_len:
                    self._d2_traj_slots[k][gi] = src_t
                    self._d2_tmask_slots[k][gi] = src_m.to(torch.long)
                elif src_t.numel() < target_len:
                    self._d2_traj_slots[k][gi, : src_t.numel()] = src_t
                    self._d2_tmask_slots[k][gi, : src_m.numel()] = src_m.to(torch.long)
                else:
                    self._d2_traj_slots[k][gi] = src_t[:target_len]
                    self._d2_tmask_slots[k][gi] = src_m[:target_len].to(torch.long)

    def _d2_finalize_trajectory(self, prompt_length: int, logits_to_keep: int):
        """Return (trajectory_expanded, trajectory_mask_expanded) for GRPO buffer."""
        if self._d2_traj_slots is None or any(t is None for t in self._d2_traj_slots):
            return None, None

        n_iter = int(self.num_iterations)
        traj = []
        tmask = []
        for k in range(self._d2_N):
            t = self._d2_traj_slots[k]
            m = self._d2_tmask_slots[k]
            # Expand over GRPO inner iterations (shared segmentation pattern).
            traj.append(t.unsqueeze(0).expand(n_iter, -1, -1).contiguous())
            # Mask only on completion columns, shape (1, B, L_comp) like upstream d2.
            tmask.append(m[:, -logits_to_keep:].unsqueeze(0).contiguous())
        return traj, tmask

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------
    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")

        trajectory = inputs.get("trajectory")
        trajectory_mask = inputs.get("trajectory_mask")
        if trajectory is None or trajectory_mask is None:
            # Fallback: DiffuGRPO (N=1 full-mask estimate) when wrappers could not
            # assemble StepMerge trajectories (e.g. some MoE / dynamic paths).
            return DiffuGRPOTrainer.compute_loss(
                self, model, inputs, return_outputs=False, num_items_in_batch=num_items_in_batch
            )

        prompt_ids = inputs["prompt_ids"]
        completion_ids = inputs["completion_ids"]
        completion_mask = inputs["completion_mask"]
        mask_seeds = inputs["mask_seeds"]

        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        logits_to_keep = completion_ids.size(1)

        n = self._d2_N
        ga = int(self.args.gradient_accumulation_steps)
        this_itr_idx = math.floor((self._step - 1) / ga) % self.num_iterations
        this_traj_idx = (self._step - 1) % n

        this_itr_mask_seed = mask_seeds[this_itr_idx]
        this_itr_trajectory = trajectory[this_traj_idx][this_itr_idx].unsqueeze(0)
        this_itr_trajectory_mask = trajectory_mask[this_traj_idx]
        input_ids = input_ids.unsqueeze(0)

        per_token_logps = self._get_per_token_logps_traj(
            model, input_ids, logits_to_keep, [this_itr_mask_seed], this_itr_trajectory
        )
        # _get_per_token_logps_traj returns (num_iter, B, L); squeeze to (B, L)
        if per_token_logps.dim() == 3:
            per_token_logps = per_token_logps.squeeze(0)

        if self.beta != 0.0:
            ref_per_token_logps = inputs["ref_per_token_logps"][this_itr_idx]
            if ref_per_token_logps.dim() == 3:
                ref_per_token_logps = ref_per_token_logps.squeeze(0)
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps)
                - (ref_per_token_logps - per_token_logps)
                - 1
            )

        advantages = inputs["advantages"]
        old_per_token_logps = (
            inputs["old_per_token_logps"][this_itr_idx]
            if self.num_iterations > 1
            else per_token_logps.detach()
        )
        if old_per_token_logps.dim() == 3:
            old_per_token_logps = old_per_token_logps.squeeze(0)

        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon, 1 + self.epsilon)
        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        # Align mask broadcast: trajectory_mask is (1, B, L) or (B, L)
        tmask = this_itr_trajectory_mask
        if tmask.dim() == 3:
            tmask = tmask.squeeze(0)
        mask = (tmask.to(completion_mask.dtype) * completion_mask).to(completion_mask.dtype)
        denom = completion_mask.sum().clamp_min(1)
        loss = (per_token_loss * mask).sum() * float(n) / denom

        mode = "eval" if self.control.should_evaluate else "train"
        if self.beta != 0.0:
            mean_kl = (per_token_kl * completion_mask).sum() / denom
            self._metrics[mode]["kl"].append(
                self.accelerator.gather_for_metrics(mean_kl).mean().item()
            )
        is_clipped = (per_token_loss1 < per_token_loss2).float()
        clip_ratio = (is_clipped * mask).sum() / mask.sum().clamp_min(1)
        self._metrics[mode]["clip_ratio"].append(
            self.accelerator.gather_for_metrics(clip_ratio).mean().item()
        )
        self._metrics[mode]["d2_N"].append(float(n))
        self._metrics[mode]["d2_traj_idx"].append(float(this_traj_idx))
        return loss

    # ------------------------------------------------------------------
    # Generation with StepMerge segments
    # ------------------------------------------------------------------
    def generate(
        self,
        model,
        prompt,
        steps=128,
        gen_length=128,
        block_length=128,
        temperature=0.0,
        cfg_scale=0.0,
        remasking="low_confidence",
        mask_id=None,
        d2_scatter_indices: Optional[Sequence[int]] = None,
        d2_return_trajectory: bool = False,
        **kwargs,
    ):
        if mask_id is None:
            mask_id = get_mask_id(tokenizer=self.processing_class, model=model)

        # LLaDA2 MoE: no StepMerge trajectory hooks yet — fall back to DiffuGRPO
        # likelihood (explicitly logged once).
        if is_llada2_moe(model):
            if not self._d2_warned_moe_fallback:
                warnings.warn(
                    "[d2-StepMerge] LLaDA2-MoE generate path has no trajectory recording; "
                    "falling back to DiffuGRPO (N=1-style) log-probs for this run.",
                    stacklevel=2,
                )
                self._d2_warned_moe_fallback = True
            return generate_llada2(
                model,
                prompt,
                tokenizer=self.processing_class,
                steps=steps,
                gen_length=gen_length,
                block_length=block_length,
                temperature=temperature,
                cfg_scale=cfg_scale,
                remasking=remasking,
                mask_id=mask_id,
            )

        n = self._d2_N
        with torch.cuda.amp.autocast(enabled=True):
            bs = prompt.shape[0]
            dtype = model.dtype
            x = torch.full(
                (bs, prompt.shape[1] + gen_length), mask_id, dtype=torch.long
            ).to(model.device)
            x[:, : prompt.shape[1]] = prompt.clone()
            prompt_index = x != mask_id

            assert gen_length % block_length == 0, (
                f"gen_length ({gen_length}) must be divisible by block_length ({block_length})"
            )
            num_blocks = gen_length // block_length
            steps_per_block = max(1, steps // num_blocks)

            segments = [int(index * (steps / n)) for index in range(1, n)]
            trajectory = [x.clone()]
            total_steps = 0
            trajectory_mask = [
                torch.zeros(
                    (bs, prompt.shape[1] + gen_length),
                    dtype=torch.long,
                    device=model.device,
                )
                for _ in range(n)
            ]

            for num_block in range(num_blocks):
                start_idx = prompt.shape[1] + num_block * block_length
                end_idx = prompt.shape[1] + (num_block + 1) * block_length

                block_mask_index = x[:, start_idx:end_idx] == mask_id
                num_transfer_tokens = self.get_num_transfer_tokens(
                    block_mask_index, steps_per_block
                )

                for i in range(steps_per_block):
                    torch.cuda.empty_cache()
                    mask_index = x == mask_id

                    if hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "autocast"):
                        with torch.cuda.amp.autocast(enabled=self.args.fp16):
                            if cfg_scale > 0.0:
                                un_x = x.clone()
                                un_x[prompt_index] = mask_id
                                x_ = torch.cat([x, un_x], dim=0)
                                logits = model(x_).logits
                                logits = apply_dream_logits_shift(logits, model)
                                logits, un_logits = torch.chunk(logits, 2, dim=0)
                                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
                            else:
                                logits = model(x).logits
                                logits = apply_dream_logits_shift(logits, model)

                            logits_with_noise = self.add_gumbel_noise(
                                logits, temperature=temperature, dtype=dtype
                            )
                            x0 = torch.argmax(logits_with_noise, dim=-1)
                            del logits_with_noise

                            if remasking == "low_confidence":
                                p = F.softmax(logits.to(dtype), dim=-1)
                                x0_p = torch.squeeze(
                                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)),
                                    -1,
                                )
                            elif remasking == "random":
                                x0_p = torch.rand(
                                    (x0.shape[0], x0.shape[1]), device=x0.device
                                )
                            else:
                                raise NotImplementedError(remasking)

                            x0_p[:, end_idx:] = -np.inf
                            x0 = torch.where(mask_index, x0, x)
                            confidence = torch.where(mask_index, x0_p, -np.inf)

                            transfer_index = torch.zeros_like(
                                x0, dtype=torch.bool, device=x0.device
                            )
                            for j in range(confidence.shape[0]):
                                num_tokens = num_transfer_tokens[j, i].item()
                                if num_tokens > 0:
                                    _, select_index = torch.topk(
                                        confidence[j], k=num_tokens
                                    )
                                    transfer_index[j, select_index] = True

                            x[transfer_index] = x0[transfer_index]
                            trajectory_mask[len(trajectory) - 1][transfer_index] = 1
                            del x0, confidence, transfer_index

                            total_steps += 1
                            if (
                                len(trajectory) < n
                                and total_steps == segments[len(trajectory) - 1]
                            ):
                                trajectory.append(x.clone())

            # If decoding finished before filling N segments (short EOS), pad with
            # the final state so len(trajectory) == N.
            while len(trajectory) < n:
                trajectory.append(x.clone())

            self._d2_scatter_trajectory(
                trajectory, trajectory_mask, row_indices=d2_scatter_indices
            )

            if d2_return_trajectory:
                return x, trajectory, trajectory_mask
            return x

    # ------------------------------------------------------------------
    # Log-probs under a trajectory state
    # ------------------------------------------------------------------
    def _get_per_token_logps_traj(
        self, model, input_ids, logits_to_keep, mask_seeds, trajectory
    ):
        """
        CE log-probs with completion context = trajectory intermediate state
        (prompt still randomly masked via forward_process).
        ``trajectory`` shape: (num_iterations, B, seq) or (1, B, seq).
        """
        num_iterations, batch_size, seq_len = input_ids.size()
        device = input_ids.device
        prompt_length = seq_len - logits_to_keep
        prompt_index = torch.zeros(seq_len, dtype=torch.bool, device=device)
        prompt_index[:prompt_length] = True

        all_perturbed_seqs = []
        for iter_idx, mask_seed in enumerate(mask_seeds):
            expanded_input = input_ids[iter_idx]
            perturbed_seq, _ = self.forward_process(
                expanded_input, prompt_index, self.args.mask_id, seed=mask_seed
            )
            all_perturbed_seqs.append(perturbed_seq)
        perturbed_seq = torch.cat(all_perturbed_seqs, dim=0)

        if trajectory.dim() == 2:
            trajectory = trajectory.unsqueeze(0)
        traj = trajectory.reshape(num_iterations * batch_size, -1)
        # Align traj length to input seq (Block-GRPO may pad).
        if traj.size(1) != seq_len:
            if traj.size(1) > seq_len:
                traj = traj[:, -seq_len:]
            else:
                pad = seq_len - traj.size(1)
                traj = F.pad(traj, (0, pad), value=int(self.args.mask_id))

        model_input = torch.cat(
            [perturbed_seq[:, :prompt_length], traj[:, prompt_length:]], dim=1
        )
        logits = self.get_logits(
            model, model_input, prompt_index, self.args.cfg_scale, self.args.mask_id
        )
        completion_logits = logits[:, -logits_to_keep:, :]
        completion_targets = input_ids.reshape(num_iterations * batch_size, -1)[
            :, -logits_to_keep:
        ]
        flat_logits = completion_logits.reshape(-1, completion_logits.size(-1))
        flat_targets = completion_targets.reshape(-1)
        loss = F.cross_entropy(flat_logits, flat_targets, reduction="none")
        completion_log_probs = -loss.view(num_iterations * batch_size, logits_to_keep)
        per_token_logps = completion_log_probs.view(
            num_iterations, batch_size, logits_to_keep
        )
        return per_token_logps.to(torch.float32)

    def _get_per_token_logps_oldandref(
        self, model, input_ids, logits_to_keep, mask_seeds, trajectory, trajectory_mask
    ):
        """Sum of per-segment masked log-probs (full trajectory likelihood)."""
        num_iterations, batch_size, seq_len = input_ids.size()
        device = input_ids.device
        prompt_length = seq_len - logits_to_keep
        prompt_index = torch.zeros(seq_len, dtype=torch.bool, device=device)
        prompt_index[:prompt_length] = True

        all_perturbed_seqs = []
        for iter_idx, mask_seed in enumerate(mask_seeds):
            expanded_input = input_ids[iter_idx]
            perturbed_seq, _ = self.forward_process(
                expanded_input, prompt_index, self.args.mask_id, seed=mask_seed
            )
            all_perturbed_seqs.append(perturbed_seq)
        perturbed_seq = torch.cat(all_perturbed_seqs, dim=0)

        per_token_logps = []
        for iter_idx in range(len(trajectory)):
            traj_i = trajectory[iter_idx]
            if traj_i.dim() == 2:
                traj_i = traj_i.unsqueeze(0)
            traj_i = traj_i.reshape(num_iterations * batch_size, -1)
            if traj_i.size(1) != seq_len:
                if traj_i.size(1) > seq_len:
                    traj_i = traj_i[:, -seq_len:]
                else:
                    traj_i = F.pad(
                        traj_i, (0, seq_len - traj_i.size(1)), value=int(self.args.mask_id)
                    )
            model_input_i = torch.cat(
                [perturbed_seq[:, :prompt_length], traj_i[:, prompt_length:]], dim=1
            )
            traj_mask_i = trajectory_mask[iter_idx]
            if traj_mask_i.dim() == 3:
                # (1, B, L) or (num_iter, B, L) -> broadcast to (num_iter, B, L)
                if traj_mask_i.size(0) == 1:
                    traj_mask_i = traj_mask_i.expand(num_iterations, -1, -1)
            logits_i = self.get_logits(
                model,
                model_input_i,
                prompt_index,
                self.args.cfg_scale,
                self.args.mask_id,
            )
            completion_logits_i = logits_i[:, -logits_to_keep:, :]
            completion_targets = input_ids.reshape(num_iterations * batch_size, -1)[
                :, -logits_to_keep:
            ]
            flat_logits_i = completion_logits_i.reshape(
                -1, completion_logits_i.size(-1)
            )
            flat_targets = completion_targets.reshape(-1)
            loss_i = F.cross_entropy(flat_logits_i, flat_targets, reduction="none")
            completion_log_probs_i = -loss_i.view(
                num_iterations * batch_size, logits_to_keep
            )
            per_token_logps_i = completion_log_probs_i.view(
                num_iterations, batch_size, logits_to_keep
            )
            per_token_logps.append(per_token_logps_i * traj_mask_i.to(per_token_logps_i.dtype))

        per_token_logp = torch.stack(per_token_logps).sum(dim=0)
        del per_token_logps, all_perturbed_seqs
        torch.cuda.empty_cache()
        return per_token_logp.to(torch.float32)

    # ------------------------------------------------------------------
    # Buffering / generation
    # ------------------------------------------------------------------
    def _prepare_inputs(self, inputs):
        # No trajectory → DiffuGRPO buffering (b1_d2 / LLaDA2-MoE fallback).
        if self._d2_use_diffu_buffer():
            return DiffuGRPOTrainer._prepare_inputs(self, inputs)

        mode = "eval" if self.control.should_evaluate else "train"
        n = self._d2_N
        ga = int(self.args.gradient_accumulation_steps)
        buf_mod = max(1, ga // n)
        if mode == "train":
            if self.state.global_step % self.num_iterations == 0:
                if self._step % n == 0:
                    inputs = self._generate_and_score_completions(inputs)
                    self._buffered_inputs[int(self._step / n) % buf_mod] = inputs
                else:
                    inputs = self._buffered_inputs[
                        math.floor(self._step / n) % buf_mod
                    ]
            else:
                inputs = self._buffered_inputs[math.floor(self._step / n) % buf_mod]
            self._step += 1
        else:
            inputs = self._generate_and_score_completions(inputs)
        return inputs

    def _generate_and_score_completions(self, inputs):
        if self.control.should_evaluate:
            return {
                "prompt_ids": None,
                "prompt_mask": None,
                "completion_ids": None,
                "completion_mask": None,
                "ref_per_token_logps": None,
                "mask_ids": None,
                "trajectory": None,
                "trajectory_mask": None,
            }

        device = self.accelerator.device
        prompts = [x["prompt"] for x in inputs]
        prompts_text = [
            maybe_apply_chat_template(example, self.processing_class)["prompt"]
            for example in inputs
        ]
        prompt_inputs = self.processing_class(
            text=prompts_text,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        )
        prompt_inputs = Trainer._prepare_inputs(self, prompt_inputs)
        prompt_ids, prompt_mask = (
            prompt_inputs["input_ids"],
            prompt_inputs["attention_mask"],
        )
        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]

        gen_length = self.args.max_completion_length
        block_length = self.args.block_length
        steps = self.args.diffusion_steps
        temperature = self.args.temperature or 0.0
        cfg_scale = self.args.cfg_scale

        total_bs = int(prompt_ids.size(0))
        expected_seq = int(prompt_ids.size(1) + gen_length)
        self._d2_begin_collect(total_bs, seq_len=expected_seq)

        use_b1_dynamic = "b1_d2" in str(getattr(self.args, "trainer_type", "") or "")

        with unwrap_model_for_generation(
            self.model_wrapped, self.accelerator
        ) as unwrapped_model:
            generation_batch_size = self.args.generation_batch_size
            self._r1_generate_offset = 0
            prompt_completion_ids_all = []
            entropy_rewards_all = []
            for i in range(0, prompt_ids.size(0), generation_batch_size):
                end_idx = min(i + generation_batch_size, prompt_ids.size(0))
                batch_prompt_ids = prompt_ids[i:end_idx]
                batch_prompt_mask = prompt_mask[i:end_idx]
                scatter = list(range(i, end_idx))

                if use_b1_dynamic:
                    # b1 dynamic_generate truncates on \\block — no StepMerge trajectory.
                    batch_prompt_completion_ids, batch_entropy_rewards = dynamic_generate(
                        model=unwrapped_model,
                        prompt=batch_prompt_ids,
                        steps=steps,
                        gen_length=gen_length,
                        temperature=temperature,
                        cfg_scale=cfg_scale,
                        remasking=self.args.remasking,
                        mask_id=self.args.mask_id,
                        tokenizer=self.processing_class,
                    )
                    entropy_rewards_all.append(batch_entropy_rewards)
                else:
                    batch_prompt_completion_ids = self.generate(
                        model=unwrapped_model,
                        prompt=batch_prompt_ids,
                        steps=steps,
                        gen_length=gen_length,
                        block_length=block_length,
                        temperature=temperature,
                        cfg_scale=cfg_scale,
                        remasking=self.args.remasking,
                        mask_id=self.args.mask_id,
                        d2_scatter_indices=scatter,
                    )
                    # Block-GRPO / R1 mixins override generate and may ignore
                    # d2_scatter_indices; they pass through to super().generate
                    # for subgroups with their own indices when patched.
                    entropy_rewards_all.append(
                        torch.zeros(batch_prompt_ids.size(0), device=device)
                    )
                    self._r1_generate_offset += batch_prompt_ids.size(0)

                prompt_completion_ids_all.append(batch_prompt_completion_ids)
                del batch_prompt_ids, batch_prompt_mask, batch_prompt_completion_ids
                torch.cuda.empty_cache()

            prompt_completion_ids = torch.cat(prompt_completion_ids_all, dim=0)
            entropy_rewards_tensor = torch.cat(entropy_rewards_all, dim=0)

        prompt_length = prompt_ids.size(1)
        # Re-align collect buffers to the actual realized sequence length
        # (Block-GRPO reconstructs full rows).
        actual_seq = int(prompt_completion_ids.size(1))
        if self._d2_traj_seq_len != actual_seq and self._d2_traj_slots is not None:
            self._d2_traj_seq_len = actual_seq

        prompt_ids = prompt_completion_ids[:, :prompt_length]
        completion_ids = prompt_completion_ids[:, prompt_length:]

        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full(
            (is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device
        )
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(
            is_eos.size(0), -1
        )
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
        logits_to_keep = completion_ids.size(1)

        if self.args.random_masking:
            mask_seeds = torch.randint(0, 2**12, (self.num_iterations,), device=device)
        else:
            mask_seeds = [42] * self.num_iterations

        trajectory_expanded, trajectory_mask_expanded = self._d2_finalize_trajectory(
            prompt_length, logits_to_keep
        )
        use_stepmerge = (
            (not use_b1_dynamic)
            and trajectory_expanded is not None
            and trajectory_mask_expanded is not None
            and trajectory_expanded[0].size(1) == prompt_completion_ids.size(0)
        )

        all_old_per_token_logps = []
        all_ref_per_token_logps = []
        with torch.no_grad():
            prompt_completion_ids_expanded = prompt_completion_ids.unsqueeze(0).expand(
                self.num_iterations, -1, -1
            )
            if use_stepmerge:
                if self.num_iterations > 1:
                    all_old_per_token_logps = self._get_per_token_logps_oldandref(
                        self.model,
                        prompt_completion_ids_expanded,
                        logits_to_keep,
                        mask_seeds,
                        trajectory_expanded,
                        trajectory_mask_expanded,
                    )
                if self.beta != 0.0:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        all_ref_per_token_logps = self._get_per_token_logps_oldandref(
                            self.model,
                            prompt_completion_ids_expanded,
                            logits_to_keep,
                            mask_seeds,
                            trajectory_expanded,
                            trajectory_mask_expanded,
                        )
            else:
                # DiffuGRPO-style fallback
                if self.num_iterations > 1:
                    all_old_per_token_logps = self._get_per_token_logps(
                        self.model,
                        prompt_completion_ids_expanded,
                        logits_to_keep,
                        mask_seeds,
                    )
                if self.beta != 0.0:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        all_ref_per_token_logps = self._get_per_token_logps(
                            self.model,
                            prompt_completion_ids_expanded,
                            logits_to_keep,
                            mask_seeds,
                        )
                trajectory_expanded = None
                trajectory_mask_expanded = None

        completions_text = self.processing_class.batch_decode(
            completion_ids, skip_special_tokens=True
        )
        if is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = (
                    prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                )
                completions.append(
                    [{"role": "assistant", "content": bootstrap + completion}]
                )
        else:
            completions = completions_text

        rewards_per_func = torch.zeros(
            len(prompts), len(self.reward_funcs), device=device
        )
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            if isinstance(reward_func, nn.Module):
                reward_func_name = (
                    f"reward {reward_func.config._name_or_path.split('/')[-1]}"
                )
            else:
                reward_func_name = reward_func.__name__
            with profiling_context(self, reward_func_name):
                keys = [key for key in inputs[0] if key not in ["prompt", "completion"]]
                reward_kwargs = {
                    key: [example[key] for example in inputs] for key in keys
                }
                output_reward_func = reward_func(
                    prompts=prompts,
                    completions=completions,
                    step=self._step,
                    run_name=self.args.run_name,
                    **reward_kwargs,
                )
                output_reward_func = [
                    reward if reward is not None else torch.nan
                    for reward in output_reward_func
                ]
                rewards_per_func[:, i] = torch.tensor(
                    output_reward_func, dtype=torch.float32, device=device
                )

        if torch.isnan(rewards_per_func).all(dim=1).any():
            nan_row_idx = (
                torch.isnan(rewards_per_func).all(dim=1).nonzero(as_tuple=True)[0][0]
            )
            row_reward_kwargs = {
                key: value[nan_row_idx] for key, value in reward_kwargs.items()
            }
            row_reward_kwargs["prompt"] = prompts[nan_row_idx]
            row_reward_kwargs["completion"] = completions[nan_row_idx]
            warnings.warn(
                f"All reward functions returned None for the following kwargs: {row_reward_kwargs}. "
                "Please ensure that at least one reward function returns a valid reward."
            )

        rewards_per_func = gather(rewards_per_func)
        rewards = (
            rewards_per_func * self.reward_weights.to(device).unsqueeze(0)
        ).nansum(dim=1)

        entropy_rewards_tensor = gather(entropy_rewards_tensor)
        rewards += entropy_rewards_tensor.to(rewards.device)

        adjust = getattr(self, "_maybe_adjust_rollout_rewards", None)
        if adjust is not None:
            rewards = adjust(rewards, device)

        advantages, std_grouped_rewards, zero_std_ratio = (
            grpo_group_normalized_advantages(rewards, self.num_generations)
        )
        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        advantages = advantages[process_slice]

        mode = "eval" if self.control.should_evaluate else "train"
        completion_length = (
            self.accelerator.gather_for_metrics(completion_mask.sum(1))
            .float()
            .mean()
            .item()
        )
        self._metrics[mode]["completion_length"].append(completion_length)
        self._metrics[mode]["zero_std_ratio"].append(zero_std_ratio)
        self._metrics[mode]["d2_stepmerge"].append(1.0 if use_stepmerge else 0.0)

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, nn.Module):
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = reward_func.__name__
            mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
            if reward_func_name != "_route":
                self._metrics[mode][f"rewards/{reward_func_name}"].append(mean_rewards)

        if "b1" in str(self.args.trainer_type):
            self._metrics[mode]["rewards/block_entropy_reward_func"].append(
                entropy_rewards_tensor.mean().item()
            )
        self._metrics[mode]["reward"].append(rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_grouped_rewards.mean().item())

        if inputs and "domain" in inputs[0]:
            domain_per_sample_local = [example.get("domain") for example in inputs]
            append_per_domain_reward_metrics(
                self._metrics[mode],
                rewards,
                domain_per_sample_local,
                gather_object,
            )

        if (
            self.log_completions
            and self.state.global_step % self.args.logging_steps == 0
        ):
            prompts_to_log = gather_object(prompts_text)
            completions_to_log = gather_object(completions_text)
            rewards_to_log = rewards.tolist()
            if self.accelerator.is_main_process:
                if is_rich_available():
                    print_prompt_completions_sample(
                        prompts_to_log,
                        completions_to_log,
                        rewards_to_log,
                        self.state.global_step,
                    )
                if (
                    self.args.report_to
                    and "wandb" in self.args.report_to
                    and wandb.run is not None
                ):
                    import pandas as pd

                    from rl.trainers.wandb_utils import log_wandb

                    table = {
                        "step": [str(self.state.global_step)] * len(rewards),
                        "prompt": prompts_to_log,
                        "completion": completions_to_log,
                        "reward": rewards.tolist(),
                    }
                    df = pd.DataFrame(table)
                    log_wandb(
                        self.state.global_step,
                        {"completions": wandb.Table(dataframe=df)},
                    )

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "old_per_token_logps": all_old_per_token_logps,
            "ref_per_token_logps": all_ref_per_token_logps,
            "advantages": advantages,
            "mask_seeds": mask_seeds,
            "trajectory": trajectory_expanded,
            "trajectory_mask": trajectory_mask_expanded,
        }
