"""
GDSD trainer for dLLM-RL.

Extends :class:`DiffuGRPOTrainer` with guided denoise-score MSE: remask
completions, estimate a sequence score (TLC by default), and regress the
clipped score gap toward ``ψ · advantage`` (leave-one-out advantages).
"""

from __future__ import annotations

import warnings
from typing import Optional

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

from rl.eval.eval_protocol import is_b1_trainer_type
from rl.trainers.diffu_grpo_trainer import DiffuGRPOTrainer
from rl.trainers.dynamic_generate import dynamic_generate
from rl.trainers.gdsd_core import (
    compute_approx_kl,
    gdsd_clip_bounds,
    gdsd_forward_process,
    leave_one_out_advantages,
)
from rl.trainers.train_utils import (
    append_per_domain_reward_metrics,
    apply_dream_logits_shift,
    get_mask_id,
    grpo_group_normalized_advantages,
    register_deepspeed_scheduler_fix,
)


class GDSDTrainer(DiffuGRPOTrainer):
    """Guided denoise-score MSE with leave-one-out advantages."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        a = self.args
        self._gdsd_psi = float(getattr(a, "gdsd_psi", 10.0) or 10.0)
        self._gdsd_num_mc = max(1, int(getattr(a, "gdsd_num_mc", 2) or 2))
        self._gdsd_use_tlc = bool(getattr(a, "gdsd_use_tlc", True))
        self._gdsd_reduce_var = bool(getattr(a, "gdsd_reduce_var", True))
        self._gdsd_leave_one_out = bool(getattr(a, "gdsd_leave_one_out", True))
        self._gdsd_scale_rewards = bool(getattr(a, "scale_rewards", False))
        if self.num_generations <= 1 and self._gdsd_leave_one_out:
            warnings.warn(
                "[GDSD] num_generations<=1 disables leave-one-out; "
                "using group-normalized advantages instead. Prefer num_generations>=2.",
                stacklevel=2,
            )
        if self._gdsd_scale_rewards and self.accelerator.is_main_process:
            warnings.warn(
                "[GDSD] scale_rewards=True; recommended false for LoO advantages.",
                stacklevel=2,
            )
        setattr(a, "gdsd_psi", self._gdsd_psi)
        setattr(a, "gdsd_num_mc", self._gdsd_num_mc)
        register_deepspeed_scheduler_fix(self, label="GDSD")

        eps = float(getattr(a, "epsilon", 0.0004) or 0.0004)
        if eps > 0.05:
            if self.accelerator.is_main_process:
                warnings.warn(
                    f"[GDSD] epsilon={eps} too large for score clip; using 0.0004.",
                    stacklevel=2,
                )
            eps = 0.0004
            setattr(a, "epsilon", eps)
        eps_high = getattr(a, "epsilon_high", None)
        if eps_high is None:
            eps_high = getattr(self, "epsilon_high", None)
        self._gdsd_log_lo, self._gdsd_log_hi = gdsd_clip_bounds(eps, eps_high)
        self.epsilon = eps

        try:
            name = str(getattr(getattr(self.model, "config", None), "name_or_path", "") or "")
            if "LLaDA" in name and getattr(self.processing_class, "mask_token_id", None) is None:
                self.processing_class.mask_token_id = int(getattr(a, "mask_id", 126336) or 126336)
        except Exception:
            pass

    def _gdsd_mask_id(self, model=None) -> int:
        mid = getattr(self.args, "mask_id", None)
        if mid is not None:
            return int(mid)
        tok = self.processing_class
        if tok is not None and getattr(tok, "mask_token_id", None) is not None:
            return int(tok.mask_token_id)
        return int(get_mask_id(tokenizer=tok, model=model, default=126336))

    def _gdsd_get_logits(self, model, batch: torch.Tensor) -> torch.Tensor:
        logits = model(batch).logits
        return apply_dream_logits_shift(logits, model)

    def _build_elbo_forward_batch(self, input_ids, logits_to_keep, mask_seeds, mask_id: int):
        num_iterations, batch_size, seq_len = input_ids.size()
        device = input_ids.device
        if mask_seeds.dim() == 1:
            mask_seeds = mask_seeds.unsqueeze(-1)
        assert mask_seeds.shape[0] == num_iterations
        num_mc = mask_seeds.shape[1]
        prompt_length = seq_len - logits_to_keep
        prompt_index = torch.zeros(seq_len, dtype=torch.bool, device=device)
        prompt_index[:prompt_length] = True

        all_perturbed, all_expanded, all_p = [], [], []
        for iter_idx in range(num_iterations):
            expanded = input_ids[iter_idx]
            for mc_idx in range(num_mc):
                perturbed, p_mask = gdsd_forward_process(
                    expanded, prompt_index, mask_id, seed=mask_seeds[iter_idx, mc_idx]
                )
                all_perturbed.append(perturbed)
                all_expanded.append(expanded)
                all_p.append(p_mask)
        return (
            torch.cat(all_perturbed, dim=0),
            torch.cat(all_expanded, dim=0),
            torch.cat(all_p, dim=0),
            num_iterations,
            num_mc,
            batch_size,
            prompt_length,
        )

    def _compute_denoise_probs_from_masked_batch(
        self,
        model,
        perturbed_seq,
        expanded_input,
        p_mask,
        logits_to_keep,
        num_iterations,
        num_mc,
        batch_size,
        mask_id: int,
        reduce_var: bool = True,
    ):
        device = perturbed_seq.device
        targets = expanded_input[:, -logits_to_keep:]
        p_mask_kept = p_mask[:, -logits_to_keep:]
        loss = torch.zeros(
            perturbed_seq.size(0), logits_to_keep, device=device, dtype=torch.float32
        )
        mask_index = (perturbed_seq == mask_id)[:, -logits_to_keep:]

        logits = self._gdsd_get_logits(model, perturbed_seq)
        logits_kept = logits[:, -logits_to_keep:]

        if self._gdsd_use_tlc:
            logits_kept = logits_kept - logits_kept.mean(dim=-1, keepdim=True).detach()
            loss[mask_index] = (
                F.cross_entropy(
                    logits_kept[mask_index], targets[mask_index], reduction="none"
                ).to(loss.dtype)
                / p_mask_kept[mask_index].clamp_min(1e-8)
            )
            del logits, logits_kept
            torch.cuda.empty_cache()

            coupled = expanded_input.clone()
            coupled[:, -logits_to_keep:] = torch.where(
                mask_index,
                coupled[:, -logits_to_keep:],
                mask_id,
            )
            coupled_logits = self._gdsd_get_logits(model, coupled)[:, -logits_to_keep:]
            coupled_logits = coupled_logits - coupled_logits.mean(
                dim=-1, keepdim=True
            ).detach()
            denom = (
                logits_to_keep / (logits_to_keep + 1) - p_mask_kept[~mask_index]
            ).clamp_min(1e-8)
            loss[~mask_index] = (
                F.cross_entropy(
                    coupled_logits[~mask_index],
                    targets[~mask_index],
                    reduction="none",
                ).to(loss.dtype)
                / denom
            )
            del coupled, coupled_logits
            torch.cuda.empty_cache()
            loss = -loss.view(num_iterations, num_mc, batch_size, logits_to_keep).permute(
                2, 1, 0, 3
            )
            loss = loss / 2.0
            return loss.sum(dim=-1)

        loss[mask_index] = F.cross_entropy(
            logits_kept[mask_index], targets[mask_index], reduction="none"
        ).to(loss.dtype)
        del logits, logits_kept
        if reduce_var:
            torch.cuda.empty_cache()
            coupled = expanded_input.clone()
            coupled[:, -logits_to_keep:] = torch.where(
                mask_index,
                coupled[:, -logits_to_keep:],
                mask_id,
            )
            coupled_logits = self._gdsd_get_logits(model, coupled)[:, -logits_to_keep:]
            coupled_loss = torch.zeros_like(loss)
            coupled_loss[~mask_index] = F.cross_entropy(
                coupled_logits[~mask_index],
                targets[~mask_index],
                reduction="none",
            ).to(loss.dtype)
            loss = (loss + coupled_loss) / 2.0
            del coupled, coupled_logits, coupled_loss
            torch.cuda.empty_cache()
        loss = -loss.view(num_iterations, num_mc, batch_size, logits_to_keep).permute(
            2, 1, 0, 3
        )
        return loss.sum(dim=-1)

    def _get_denoise_probs(
        self,
        model,
        input_ids: torch.Tensor,
        logits_to_keep: int,
        mask_seeds: torch.Tensor,
        num_mc: Optional[int] = None,
        reduce_var: Optional[bool] = None,
    ) -> torch.Tensor:
        num_mc = int(num_mc if num_mc is not None else self._gdsd_num_mc)
        reduce_var = (
            self._gdsd_reduce_var if reduce_var is None else bool(reduce_var)
        )
        if mask_seeds.dim() == 1:
            mask_seeds = mask_seeds.unsqueeze(-1)
        if mask_seeds.shape[-1] != num_mc:
            raise ValueError(
                f"GDSD expected mask_seeds[..., {num_mc}], got shape {tuple(mask_seeds.shape)}"
            )
        mask_id = self._gdsd_mask_id(model)
        # Process one MC sample at a time to avoid stacking ni*mc*B logits in one forward
        # (TLC needs a second coupled pass; peak can OOM on 48GB with block_grpo batches).
        if num_mc > 1 and int(input_ids.size(1)) >= 4:
            parts = []
            for mc_i in range(num_mc):
                seed_i = mask_seeds[:, mc_i : mc_i + 1]
                (
                    perturbed,
                    expanded,
                    p_mask,
                    n_iter,
                    _one,
                    bsz,
                    _prompt_length,
                ) = self._build_elbo_forward_batch(
                    input_ids, logits_to_keep, seed_i, mask_id
                )
                part = self._compute_denoise_probs_from_masked_batch(
                    model,
                    perturbed,
                    expanded,
                    p_mask,
                    logits_to_keep,
                    n_iter,
                    1,
                    bsz,
                    mask_id,
                    reduce_var=reduce_var if not self._gdsd_use_tlc else True,
                )
                # part: [B, 1, ni] or [B, 1, ni, L] depending on path — TLC sums L already
                parts.append(part)
                del perturbed, expanded, p_mask, part
                torch.cuda.empty_cache()
            # Concatenate along MC dim: each part has num_mc=1 → dim1 size 1
            return torch.cat(parts, dim=1)

        (
            perturbed,
            expanded,
            p_mask,
            num_iterations,
            num_mc,
            batch_size,
            _prompt_length,
        ) = self._build_elbo_forward_batch(
            input_ids, logits_to_keep, mask_seeds, mask_id
        )
        return self._compute_denoise_probs_from_masked_batch(
            model,
            perturbed,
            expanded,
            p_mask,
            logits_to_keep,
            num_iterations,
            num_mc,
            batch_size,
            mask_id,
            reduce_var=reduce_var if not self._gdsd_use_tlc else True,
        )

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")
        if self.control.should_evaluate and inputs.get("completion_ids") is None:
            return torch.tensor(0.0, device=self.accelerator.device, requires_grad=True)

        prompt_ids = inputs["prompt_ids"]
        completion_ids = inputs["completion_ids"]
        mask_seeds = inputs["mask_seeds"]
        if torch.is_tensor(mask_seeds) and mask_seeds.dim() == 3:
            mask_seeds = mask_seeds[0]
        elif isinstance(mask_seeds, (list, tuple)):
            mask_seeds = torch.as_tensor(mask_seeds, device=completion_ids.device)

        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        batch_size, logits_to_keep = completion_ids.size(0), completion_ids.size(1)

        ga = int(self.args.gradient_accumulation_steps)
        this_itr_idx = (
            (self._step - 1) % (self.num_iterations * ga)
        ) // ga
        this_itr_mask_seed = mask_seeds[this_itr_idx : this_itr_idx + 1]
        input_ids = input_ids.unsqueeze(0)

        per_token_logps = self._get_denoise_probs(
            model, input_ids, logits_to_keep, this_itr_mask_seed, num_mc=self._gdsd_num_mc
        )

        advantages = inputs["advantages"]
        old_stored = inputs.get("old_per_token_logps")
        if self.num_iterations > 1 and old_stored is not None:
            old = old_stored[:, :, this_itr_idx].unsqueeze(-1)
        else:
            old = per_token_logps.detach()

        logits_diff = (per_token_logps - old).clamp(self._gdsd_log_lo, self._gdsd_log_hi)
        loss = (
            (logits_diff / float(logits_to_keep) - self._gdsd_psi * advantages.view(-1, 1, 1))
            ** 2
        ).sum() / batch_size

        mode = "eval" if self.control.should_evaluate else "train"
        ref_stored = inputs.get("ref_per_token_logps")
        if self.beta != 0.0 and ref_stored is not None:
            ref = ref_stored[:, :, this_itr_idx].unsqueeze(-1)
            kl = compute_approx_kl(per_token_logps, ref, "k2")
            mean_kl = kl.sum() / (batch_size * self._gdsd_num_mc * logits_to_keep)
            loss = loss + self.beta * mean_kl
            self._metrics[mode]["kl"].append(
                self.accelerator.gather_for_metrics(mean_kl).mean().item()
            )

        self._metrics[mode]["gdsd_psi"].append(float(self._gdsd_psi))
        self._metrics[mode]["gdsd_num_mc"].append(float(self._gdsd_num_mc))
        self._metrics[mode]["gdsd_tlc"].append(1.0 if self._gdsd_use_tlc else 0.0)
        self._metrics[mode]["entropy"].append(
            self.accelerator.gather_for_metrics(
                -per_token_logps.sum()
                / (batch_size * self._gdsd_num_mc * logits_to_keep)
            )
            .mean()
            .item()
        )
        return loss

    def _prepare_inputs(self, inputs):
        return DiffuGRPOTrainer._prepare_inputs(self, inputs)

    def _generate_and_score_completions(self, inputs):
        if self.control.should_evaluate:
            return {
                "prompt_ids": None,
                "prompt_mask": None,
                "completion_ids": None,
                "completion_mask": None,
                "old_per_token_logps": None,
                "ref_per_token_logps": None,
                "advantages": None,
                "mask_seeds": None,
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
        temperature = float(getattr(self.args, "temperature", 0.0) or 0.0)
        if getattr(self.args, "generation_temperature", None) is not None:
            temperature = float(self.args.generation_temperature)
        cfg_scale = self.args.cfg_scale
        use_b1 = is_b1_trainer_type(str(getattr(self.args, "trainer_type", "") or ""))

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
                if use_b1:
                    batch_pc, batch_ent = dynamic_generate(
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
                    entropy_rewards_all.append(batch_ent)
                else:
                    batch_pc = self.generate(
                        model=unwrapped_model,
                        prompt=batch_prompt_ids,
                        steps=steps,
                        gen_length=gen_length,
                        block_length=block_length,
                        temperature=temperature,
                        cfg_scale=cfg_scale,
                        remasking=self.args.remasking,
                        mask_id=self.args.mask_id,
                    )
                    entropy_rewards_all.append(
                        torch.zeros(batch_prompt_ids.size(0), device=device)
                    )
                    self._r1_generate_offset += batch_prompt_ids.size(0)
                prompt_completion_ids_all.append(batch_pc)
                del batch_prompt_ids, batch_pc
                torch.cuda.empty_cache()

            prompt_completion_ids = torch.cat(prompt_completion_ids_all, dim=0)
            entropy_rewards_tensor = torch.cat(entropy_rewards_all, dim=0)

        prompt_length = prompt_ids.size(1)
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

        mask_seeds = torch.randint(
            0, 2**12, (self.num_iterations, self._gdsd_num_mc), device=device
        )

        prompt_completion_ids_expanded = prompt_completion_ids.unsqueeze(0).expand(
            self.num_iterations, -1, -1
        )
        all_old = None
        all_ref = None
        with torch.no_grad():
            if self.num_iterations > 1:
                all_old = self._get_denoise_probs(
                    self.model,
                    prompt_completion_ids_expanded,
                    logits_to_keep,
                    mask_seeds,
                    num_mc=self._gdsd_num_mc,
                )
            if self.beta != 0.0:
                with self.accelerator.unwrap_model(self.model).disable_adapter():
                    all_ref = self._get_denoise_probs(
                        self.model,
                        prompt_completion_ids_expanded,
                        logits_to_keep,
                        mask_seeds,
                        num_mc=self._gdsd_num_mc,
                    )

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
            warnings.warn(
                "All reward functions returned None for at least one sample.",
                stacklevel=2,
            )

        rewards_per_func = gather(rewards_per_func)
        rewards = (
            rewards_per_func * self.reward_weights.to(device).unsqueeze(0)
        ).nansum(dim=1)

        entropy_rewards_tensor = gather(entropy_rewards_tensor)
        rewards = rewards + entropy_rewards_tensor.to(rewards.device)

        adjust = getattr(self, "_maybe_adjust_rollout_rewards", None)
        if adjust is not None:
            rewards = adjust(rewards, device)

        if self._gdsd_leave_one_out and self.num_generations > 1:
            advantages, std_grouped_rewards, zero_std_ratio = leave_one_out_advantages(
                rewards, self.num_generations, scale_rewards=self._gdsd_scale_rewards
            )
        else:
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

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, nn.Module):
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = reward_func.__name__
            mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
            if reward_func_name != "_route":
                self._metrics[mode][f"rewards/{reward_func_name}"].append(mean_rewards)

        if is_b1_trainer_type(str(self.args.trainer_type)):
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

                    df = pd.DataFrame(
                        {
                            "step": [str(self.state.global_step)] * len(rewards),
                            "prompt": prompts_to_log,
                            "completion": completions_to_log,
                            "reward": rewards.tolist(),
                        }
                    )
                    log_wandb(
                        self.state.global_step,
                        {"completions": wandb.Table(dataframe=df)},
                    )

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "old_per_token_logps": all_old,
            "ref_per_token_logps": all_ref,
            "advantages": advantages,
            "mask_seeds": mask_seeds,
        }
