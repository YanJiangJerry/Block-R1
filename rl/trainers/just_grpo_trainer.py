"""
JustGRPO trainer for dLLM-R1 (algorithm from LeapLabTHU/JustGRPO).

Differs from D1/wd1 masked-diffusion GRPO:
  - Rollout uses AR order (block_length=1 by default)
  - Policy loss uses exact autoregressive log-probs (no random mask on completions)
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Union

import torch
import torch.nn.functional as F
from accelerate.utils import gather
from trl.models import unwrap_model_for_generation

from rl.trainers.diffu_grpo_trainer import DiffuGRPOTrainer
from rl.trainers.just_grpo_core import (
    ar_per_token_log_probs,
    just_grpo_policy_loss,
)
from rl.llada2_compat import is_llada2_moe, set_llada2_eval_block_length
from rl.trainers.train_utils import apply_dream_logits_shift


class JustGRPOTrainer(DiffuGRPOTrainer):
    """
    Standard GRPO on dLLMs in autoregressive (JustGRPO) mode.

    Inherits dataset handling, rewards, multi-GPU, and PEFT from ``DiffuGRPOTrainer``.
  """

    def _rollout_block_length(self) -> int:
        return int(getattr(self.args, "just_grpo_rollout_block_length", 1))

    def _rollout_diffusion_steps(self) -> int:
        # Keep JustGRPO rollout consistent with original implementation:
        # diffusion_steps equals generation length.
        return int(self.args.max_completion_length)

    def _just_grpo_gain(self) -> float:
        return float(getattr(self.args, "just_grpo_gain", 1.0))

    @contextmanager
    def _rollout_attn_block_ctx(self, model):
        """Use AR block size for training forwards; restore eval block size after."""
        eval_bl = int(getattr(self.args, "block_length", 32))
        train_bl = self._rollout_block_length()
        if is_llada2_moe(model):
            set_llada2_eval_block_length(model, train_bl)
        try:
            yield
        finally:
            if is_llada2_moe(model):
                set_llada2_eval_block_length(model, eval_bl)

    def _make_get_logits(self, model):
        def get_logits_fn(x, prompt_index):
            logits = self.get_logits(
                model,
                x,
                prompt_index,
                self.args.cfg_scale,
                self.args.mask_id,
            )
            return apply_dream_logits_shift(logits, model)

        return get_logits_fn

    @torch.no_grad()
    def _compute_ar_per_token_logps(
        self,
        model,
        prompt_ids: torch.Tensor,
        completion_ids: torch.Tensor,
        completion_mask: torch.Tensor,
    ) -> torch.Tensor:
        temperature = self.args.temperature if self.args.temperature else 1.0
        return ar_per_token_log_probs(
            self._make_get_logits(model),
            prompt_ids,
            completion_ids,
            completion_mask,
            mask_id=self.args.mask_id,
            temperature=temperature,
        )

    def _generate_and_score_completions(
        self, inputs: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        """Roll out with AR block_length; score rewards like D1; store AR old logps if needed."""
        orig_bl = self.args.block_length
        orig_steps = self.args.diffusion_steps
        self.args.block_length = self._rollout_block_length()
        self.args.diffusion_steps = self._rollout_diffusion_steps()
        try:
            unwrapped = self.accelerator.unwrap_model(self.model)
            with self._rollout_attn_block_ctx(unwrapped):
                out = super()._generate_and_score_completions(inputs)
        finally:
            self.args.block_length = orig_bl
            self.args.diffusion_steps = orig_steps

        if self.control.should_evaluate:
            return out

        if out.get("prompt_ids") is None:
            return out

        prompt_ids = out["prompt_ids"]
        completion_ids = out["completion_ids"]
        completion_mask = out["completion_mask"]

        # JustGRPO does not use masked-diffusion old/ref logps from the parent.
        out["ref_per_token_logps"] = None
        out["mask_seeds"] = None

        if self.num_iterations > 1:
            with torch.no_grad():
                with unwrap_model_for_generation(
                    self.model_wrapped, self.accelerator
                ) as unwrapped_model:
                    ar_old = self._compute_ar_per_token_logps(
                        unwrapped_model,
                        prompt_ids,
                        completion_ids,
                        completion_mask,
                    )
            out["old_per_token_logps"] = ar_old.unsqueeze(0).expand(
                self.num_iterations, -1, -1
            )
        else:
            out["old_per_token_logps"] = None

        return out

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        if return_outputs:
            raise ValueError("JustGRPOTrainer does not support returning outputs")

        if self.beta != 0.0:
            raise ValueError(
                "JustGRPOTrainer does not support KL to a reference model (beta must be 0). "
                "Set beta: 0 in train.yaml or pass --beta 0."
            )

        prompt_ids = inputs["prompt_ids"]
        completion_ids = inputs["completion_ids"]
        completion_mask = inputs["completion_mask"]
        advantages = inputs["advantages"]

        gen_length = completion_ids.size(1)
        batch_size = prompt_ids.size(0)
        device = prompt_ids.device
        mask_id = self.args.mask_id
        temperature = self.args.temperature if self.args.temperature else 1.0
        gain = self._just_grpo_gain()

        valid_local = (advantages != 0).sum()
        valid_samples = gather(valid_local).float().mean().item()
        scale = gain / max(gen_length, 1) / (valid_samples + 1e-5)

        this_itr_idx = self._step % self.num_iterations
        old_per_token_logps = None
        if self.num_iterations > 1 and inputs.get("old_per_token_logps") is not None:
            old_per_token_logps = inputs["old_per_token_logps"][this_itr_idx]

        get_logits_fn = self._make_get_logits(model)
        prompt_length = prompt_ids.size(1)

        # The original JustGRPO paper uses 16 H100 GPUs for full gradient accumulation, so we use 16 as the threshold.
        # Memory-safe mode: backprop per token position to avoid retaining the whole completion-length computation graph at once.
        stream_backward = bool(
            model.training and getattr(self.accelerator, "num_processes", 1) <= 16
        )
        if stream_backward:
            ga_steps = max(int(getattr(self.args, "gradient_accumulation_steps", 1)), 1)
            per_token_scale = scale / ga_steps
            reported_total = torch.zeros((), device=device, dtype=torch.float32)
            with self._rollout_attn_block_ctx(model):
                for t in range(gen_length):
                    if t > 0:
                        past = completion_ids[:, :t]
                    else:
                        past = completion_ids.new_empty((batch_size, 0))

                    future_len = gen_length - t
                    x = torch.cat(
                        [
                            prompt_ids,
                            past,
                            torch.full(
                                (batch_size, future_len),
                                mask_id,
                                device=device,
                                dtype=prompt_ids.dtype,
                            ),
                        ],
                        dim=1,
                    )

                    prompt_index = torch.zeros(x.size(1), dtype=torch.bool, device=device)
                    prompt_index[:prompt_length] = True
                    if t > 0:
                        prompt_index[prompt_length : prompt_length + t] = True

                    logits = get_logits_fn(x, prompt_index)
                    if temperature not in (0.0, 1.0):
                        logits = logits / temperature

                    log_prob = F.log_softmax(
                        logits[:, prompt_length + t, :].float(), dim=-1
                    )
                    token_log_prob = log_prob.gather(
                        -1, completion_ids[:, t : t + 1]
                    ).squeeze(-1)

                    old_t = (
                        old_per_token_logps[:, t]
                        if old_per_token_logps is not None
                        else None
                    )
                    token_loss = just_grpo_policy_loss(
                        token_log_prob,
                        advantages,
                        torch.ones_like(completion_mask[:, t]),
                        epsilon=self.epsilon,
                        old_token_log_prob=old_t,
                    )
                    reported_total = reported_total + token_loss.detach()
                    self.accelerator.backward(token_loss * per_token_scale)

            # Return detached metric value + a model-connected zero term.
            # This keeps external Trainer/DeepSpeed backward/allreduce happy
            # (non-empty grad graph) while preserving already-accumulated grads.
            first_param = next((p for p in model.parameters() if p.requires_grad), None)
            if first_param is None:
                dummy_model_term = torch.zeros((), device=device, dtype=torch.float32)
            else:
                dummy_model_term = first_param.sum() * 0.0
            return dummy_model_term + (reported_total * scale).detach()

        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        with self._rollout_attn_block_ctx(model):
            for t in range(gen_length):
                if t > 0:
                    past = completion_ids[:, :t]
                else:
                    past = completion_ids.new_empty((batch_size, 0))

                future_len = gen_length - t
                x = torch.cat(
                    [
                        prompt_ids,
                        past,
                        torch.full(
                            (batch_size, future_len),
                            mask_id,
                            device=device,
                            dtype=prompt_ids.dtype,
                        ),
                    ],
                    dim=1,
                )

                prompt_index = torch.zeros(x.size(1), dtype=torch.bool, device=device)
                prompt_index[:prompt_length] = True
                if t > 0:
                    prompt_index[prompt_length : prompt_length + t] = True

                logits = get_logits_fn(x, prompt_index)
                if temperature not in (0.0, 1.0):
                    logits = logits / temperature

                log_prob = F.log_softmax(
                    logits[:, prompt_length + t, :].float(), dim=-1
                )
                token_log_prob = log_prob.gather(
                    -1, completion_ids[:, t : t + 1]
                ).squeeze(-1)

                old_t = (
                    old_per_token_logps[:, t]
                    if old_per_token_logps is not None
                    else None
                )
                total_loss = total_loss + just_grpo_policy_loss(
                    token_log_prob,
                    advantages,
                    torch.ones_like(completion_mask[:, t]),
                    epsilon=self.epsilon,
                    old_token_log_prob=old_t,
                )

        return total_loss * scale
