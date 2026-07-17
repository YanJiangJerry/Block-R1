"""
OPSD (On-policy Self-distillation) trainer for dLLM-RL.

Extends :class:`DiffuGRPOTrainer` with generalized JSD over denoising
trajectories. Split one rollout across ``opsd_batch_divide`` micro-steps
(keep ``num_iterations`` equal to that value in launch scripts).
"""

from __future__ import annotations

from typing import Any, Optional, Union

import torch
import transformers
from accelerate.utils import is_peft_model
from packaging import version
from transformers import PreTrainedModel, PreTrainedTokenizerBase, Trainer
from trl.data_utils import maybe_apply_chat_template
from trl.extras.profiling import profiling_decorator
from trl.models import unwrap_model_for_generation
from trl.trainer.utils import print_prompt_completions_sample

from rl.llada2_compat import (
    generate_llada2_with_trajectory,
    is_llada2_moe,
    is_sdar_model,
    set_llada2_eval_block_length,
    set_sdar_eval_block_length,
)
from rl.trainers.diffu_grpo_trainer import DiffuGRPOTrainer, RewardFunc
from rl.trainers.opsd_core import (
    generalized_jsd_loss,
    generate_with_trajectory,
    judge_opsd_sample,
)
from rl.trainers.train_utils import (
    apply_dream_logits_shift,
    ensure_grpo_allow_num_generations_one,
    get_mask_id,
    register_deepspeed_scheduler_fix,
    round_trainer_log_epoch,
)


class OPSDTrainer(DiffuGRPOTrainer):
    """On-policy self-distillation via generalized JSD on diffusion trajectories."""

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args=None,
        train_dataset=None,
        eval_dataset=None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes=None,
        callbacks=None,
        optimizers=(None, None),
        peft_config=None,
    ):
        ensure_grpo_allow_num_generations_one()
        super().__init__(
            model=model,
            reward_funcs=reward_funcs,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=reward_processing_classes,
            callbacks=callbacks,
            optimizers=optimizers,
            peft_config=peft_config,
        )
        a = self.args
        self._opsd_batch_divide = int(getattr(a, "opsd_batch_divide", 12) or 12)
        self._opsd_passk = int(getattr(a, "opsd_passk", 1) or 1)
        self._opsd_passk_temperature = float(getattr(a, "opsd_passk_temperature", 0.7) or 0.7)
        self._opsd_teacher_retain_ratio = float(getattr(a, "opsd_teacher_retain_ratio", 0.25) or 0.25)
        self._opsd_fixed_teacher = bool(getattr(a, "opsd_fixed_teacher", False))
        self._opsd_top_k_loss = getattr(a, "opsd_top_k_loss", None)
        if self._opsd_top_k_loss is not None:
            self._opsd_top_k_loss = int(self._opsd_top_k_loss)
        self._opsd_jsd_beta = float(getattr(a, "opsd_jsd_beta", 0.5) or 0.5)
        self._opsd_jsd_token_clip = getattr(a, "opsd_jsd_token_clip", None)
        if self._opsd_jsd_token_clip is not None:
            self._opsd_jsd_token_clip = float(self._opsd_jsd_token_clip)
        self._opsd_add_ref = bool(getattr(a, "opsd_add_ref", False))
        self._opsd_diff_student_mask = bool(getattr(a, "opsd_diff_student_mask", False))
        self._opsd_sudoku_threshold = float(getattr(a, "opsd_sudoku_threshold", 0.9) or 0.9)
        self._opsd_debug = bool(getattr(a, "opsd_debug", False))
        self._opsd_generation_batch_size = int(getattr(a, "opsd_generation_batch_size", 1) or 1)
        self._opsd_dataset = str(getattr(a, "dataset", "gsm8k") or "gsm8k")
        if self._opsd_add_ref:
            self._opsd_teacher_max_prompt_length = getattr(a, "opsd_teacher_max_prompt_length", None)
        register_deepspeed_scheduler_fix(self, label="OPSD")
        gas = int(getattr(a, "gradient_accumulation_steps", 1) or 1)
        if gas != 1:
            raise ValueError(
                "[OPSD] gradient_accumulation_steps must be 1 (d-OPSD default). "
                "OPSD caches one trajectory per rollout; grad_accum>1 misaligns batches."
            )
        ni = int(getattr(a, "num_iterations", 1) or 1)
        if self._opsd_batch_divide != ni:
            import warnings

            warnings.warn(
                f"[OPSD] opsd_batch_divide={self._opsd_batch_divide} != num_iterations={ni}; "
                "d-OPSD sets both equal. Align them in your launch script.",
                stacklevel=2,
            )

    def _opsd_eos_token_id(self) -> int:
        tok = self.processing_class
        if tok is not None and getattr(tok, "eos_token_id", None) is not None:
            return int(tok.eos_token_id)
        return 126081

    def _opsd_mask_id(self, model) -> int:
        mid = getattr(self.args, "mask_id", None)
        if mid is not None:
            return int(mid)
        return int(get_mask_id(tokenizer=self.processing_class, model=model))

    def _opsd_get_logits(self, model, batch, cfg_scale, mask_id):
        if cfg_scale > 0.0:
            raise NotImplementedError("CFG is not implemented for OPSDTrainer yet")
        logits = model(batch).logits
        return apply_dream_logits_shift(logits, model)

    def _opsd_rollout(
        self,
        unwrapped_model,
        prompt_ids: torch.Tensor,
        *,
        steps: int,
        gen_length: int,
        block_length: int,
        temperature: float,
        cfg_scale: float,
    ):
        mask_id = self._opsd_mask_id(unwrapped_model)
        eos_id = self._opsd_eos_token_id()

        if is_sdar_model(unwrapped_model):
            set_sdar_eval_block_length(unwrapped_model, int(block_length))

        if is_llada2_moe(unwrapped_model):
            set_llada2_eval_block_length(unwrapped_model, int(block_length))
            return generate_llada2_with_trajectory(
                unwrapped_model,
                prompt_ids,
                tokenizer=self.processing_class,
                steps=steps,
                gen_length=gen_length,
                block_length=block_length,
                temperature=temperature,
                cfg_scale=cfg_scale,
                remasking=self.args.remasking,
                mask_id=mask_id,
                eos_token_id=eos_id,
            )

        return generate_with_trajectory(
            unwrapped_model,
            prompt_ids,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=temperature,
            cfg_scale=cfg_scale,
            remasking=self.args.remasking,
            mask_id=mask_id,
            eos_token_id=eos_id,
            apply_logits_shift=apply_dream_logits_shift,
            add_gumbel_noise_fn=self.add_gumbel_noise,
            get_num_transfer_tokens_fn=self.get_num_transfer_tokens,
        )

    def _opsd_resolve_block_length(self, default: int) -> int:
        forced = getattr(self, "_bgp_forced_block_sizes", None)
        if forced and len(forced) >= 1:
            return int(forced[0])
        ds_blocks = getattr(self, "_r1_dataset_block_sizes", None)
        if ds_blocks and len(ds_blocks) >= 1:
            return int(ds_blocks[0])
        bs_list = getattr(self, "_r1_sample_block_sizes", None)
        if bs_list and len(bs_list) >= 1:
            return int(bs_list[0])
        ctrl = getattr(self, "block_size_controller", None)
        if ctrl is not None:
            assigned = ctrl.assign_group_block_sizes(1)
            if assigned:
                self._r1_sample_block_sizes = list(assigned)
                return int(assigned[0])
        return int(default)

    def _opsd_rollout_lengths(self) -> tuple[int, int]:
        """
        Resolve (gen_length, block_length) for trajectory rollout.

        Block-GRPO: ``max_completion_length`` includes size-prefix tokens; diffusion runs
        on the body only and block size must divide body length.
        """
        from rl.trainers.block_r1_trainer import snap_block_size_for_gen_length

        default_bl = int(self.args.block_length or 32)
        bgp_enabled = bool(getattr(self, "_bgp_enabled", lambda: False)())

        if bgp_enabled:
            gen_length = int(self._bgp_body_gen_length())
        else:
            gen_length = int(self.args.max_completion_length)

        block_length = self._opsd_resolve_block_length(default_bl)
        block_length = snap_block_size_for_gen_length(
            block_length, gen_length, fallback=default_bl
        )
        if gen_length % block_length != 0:
            raise ValueError(
                f"[OPSD] gen_length={gen_length} must be divisible by "
                f"block_length={block_length} (block_grpo={bgp_enabled})"
            )
        return gen_length, block_length

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("OPSDTrainer does not support return_outputs")

        if inputs.get("_opsd_eval_stub"):
            return torch.tensor(0.0, device=model.device, requires_grad=True)

        prompt_length = inputs["prompt_length"]
        teacher_prompt_length = inputs["teacher_prompt_length"]
        gen_length = inputs["gen_length"]
        block_length = inputs["block_length"]
        is_correct = inputs["is_correct"]
        sample_domain = str(inputs.get("domain") or self._opsd_dataset or "").lower()

        bsz_per_step = (inputs["trajectory"].shape[0] - 1) // self._opsd_batch_divide
        if bsz_per_step == 0:
            raise ValueError(
                f"opsd_batch_divide={self._opsd_batch_divide} too large for trajectory "
                f"length {inputs['trajectory'].shape[0] - 1}"
            )
        start_pos = ((self._step - 1) % self._opsd_batch_divide) * bsz_per_step
        end_pos = start_pos + bsz_per_step
        student_input = inputs["trajectory"][start_pos:end_pos].to(model.device)
        student_output = inputs["trajectory"][start_pos + 1 : end_pos + 1].to(model.device)
        teacher_input = inputs["teacher_trajectory"][start_pos:end_pos].to(model.device)

        mask_id = self._opsd_mask_id(model)
        if self._opsd_fixed_teacher and is_peft_model(model):
            with torch.no_grad(), self.accelerator.unwrap_model(model).disable_adapter():
                teacher_logits = self._opsd_get_logits(
                    model, teacher_input, self.args.cfg_scale or 0.0, mask_id
                )
        else:
            with torch.no_grad():
                teacher_logits = self._opsd_get_logits(
                    model, teacher_input, self.args.cfg_scale or 0.0, mask_id
                )
        teacher_logits = teacher_logits.detach()

        if (not self._opsd_add_ref) and self._opsd_diff_student_mask:
            diff_mask = student_input != student_output
        else:
            teacher_confidence = teacher_logits.max(dim=-1).values
            diff_mask = torch.zeros_like(teacher_input, dtype=torch.bool)
            for i in range(teacher_input.size(0)):
                masked_positions = torch.where(teacher_input[i] == mask_id)[0]
                if masked_positions.numel() == 0:
                    raise ValueError(f"No mask token in teacher_input row {i}")
                first_mask_pos = masked_positions[0]
                relative_pos = first_mask_pos - teacher_prompt_length
                if relative_pos < 0:
                    raise ValueError(
                        f"First mask before teacher prompt at row {i}: "
                        f"{first_mask_pos.item()} < {teacher_prompt_length}"
                    )
                block_idx = relative_pos // block_length
                block_start = teacher_prompt_length + block_idx * block_length
                block_end = min(block_start + block_length, teacher_input.size(1))
                block_positions = torch.arange(block_start, block_end, device=teacher_input.device)
                block_masked = block_positions[teacher_input[i, block_positions] == mask_id]
                if block_masked.numel() < 2:
                    raise ValueError(
                        f"Need >=2 masked positions in block [{block_start}, {block_end}) row {i}"
                    )
                block_confidence = teacher_confidence[i, block_masked]
                top2_relative = torch.topk(block_confidence, k=2, dim=0).indices
                top2_positions = block_masked[top2_relative]
                diff_mask[i, top2_positions] = True

        diff_counts = diff_mask.sum(dim=1)
        if not torch.all(diff_counts == 2):
            bad_rows = torch.nonzero(diff_counts != 2, as_tuple=True)[0]
            raise ValueError(
                f"Each trajectory step must differ at exactly 2 positions; "
                f"counts={diff_counts.tolist()}, bad_rows={bad_rows.tolist()}"
            )

        teacher_idx_selection = torch.stack(
            [torch.where(diff_mask[i])[0] for i in range(diff_mask.size(0))], dim=0
        )
        if self._opsd_add_ref:
            idx_selection = teacher_idx_selection - (teacher_prompt_length - prompt_length)
        else:
            idx_selection = teacher_idx_selection

        student_logits = self._opsd_get_logits(
            model, student_input, self.args.cfg_scale or 0.0, mask_id
        )
        idx_exp = idx_selection.unsqueeze(-1).expand(-1, -1, student_logits.size(-1))
        teacher_idx_exp = teacher_idx_selection.unsqueeze(-1).expand(-1, -1, teacher_logits.size(-1))
        student_logits = torch.gather(student_logits, dim=1, index=idx_exp)
        teacher_logits = torch.gather(teacher_logits, dim=1, index=teacher_idx_exp)

        loss, clip_ratio, top_k_overlap = generalized_jsd_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            beta=self._opsd_jsd_beta,
            top_k=self._opsd_top_k_loss,
            token_clip=self._opsd_jsd_token_clip,
        )

        mode = "eval" if self.control.should_evaluate else "train"
        self._metrics[mode]["loss"].append(self.accelerator.gather_for_metrics(loss).mean().item())
        if self._opsd_jsd_token_clip is not None:
            self._metrics[mode]["clip_ratio"].append(
                self.accelerator.gather_for_metrics(clip_ratio).mean().item()
            )
        if self._opsd_top_k_loss is not None and self._opsd_top_k_loss > 0:
            top_k_overlap_local = top_k_overlap.mean()
            self._metrics[mode]["top_k_overlap"].append(
                self.accelerator.gather_for_metrics(top_k_overlap_local).mean().item()
            )

        del student_logits, teacher_logits, diff_mask, student_input, student_output, teacher_input
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        is_sudoku_domain = sample_domain == "sudoku" or self._opsd_dataset.lower() == "sudoku"
        if is_sudoku_domain:
            if float(is_correct) >= self._opsd_sudoku_threshold:
                return loss
            return loss * 0.0
        if is_correct or self._opsd_add_ref:
            return loss
        return loss * 0.0

    def _prepare_inputs(self, inputs):
        mode = "eval" if self.control.should_evaluate else "train"
        if mode == "train":
            if self._step % self._opsd_batch_divide == 0:
                inputs = self._generate_and_score_completions(inputs)
                self._buffered_inputs[0] = inputs
            else:
                inputs = self._buffered_inputs[0]
            self._step += 1
        else:
            inputs = self._generate_and_score_completions(inputs)
        return inputs

    def _generate_and_score_completions(self, inputs):
        # In-training accuracy uses AccuracyEvalCallback / block_grpo per-domain callbacks.
        # Skip expensive trajectory rollouts during the HF Trainer eval loop (same as StableDRL).
        if self.control.should_evaluate:
            device = self.accelerator.device
            row = inputs[0] if isinstance(inputs, (list, tuple)) else inputs
            domain = ""
            if isinstance(row, dict):
                domain = str(row.get("domain") or self._opsd_dataset or "gsm8k")
            stub_traj = torch.zeros(2, 1, dtype=torch.long)
            return {
                "prompt_length": 1,
                "teacher_prompt_length": 1,
                "trajectory": stub_traj.cpu(),
                "teacher_trajectory": stub_traj.cpu(),
                "steps": 1,
                "gen_length": 1,
                "block_length": int(self.args.block_length or 32),
                "is_correct": False,
                "domain": domain,
                "_opsd_eval_stub": True,
            }

        device = self.accelerator.device
        row = inputs[0] if isinstance(inputs, (list, tuple)) else inputs
        domain = row.get("domain") if isinstance(row, dict) else None
        dataset_name = domain or self._opsd_dataset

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
        prompt_ids = prompt_inputs["input_ids"]
        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]

        gen_length, block_length = self._opsd_rollout_lengths()
        steps = int(self.args.diffusion_steps)
        temperature = float(self.args.temperature or 0.0)
        cfg_scale = float(self.args.cfg_scale or 0.0)
        gbs = max(1, self._opsd_generation_batch_size)
        eos_id = self._opsd_eos_token_id()

        is_sudoku = str(dataset_name).lower() in ("sudoku",)
        best_accuracy = 0.0
        best_parsed = None
        best_completion_text = None
        best_ids = None
        best_trajectory = None
        is_correct = False
        iter_num = 1

        with unwrap_model_for_generation(self.model_wrapped, self.accelerator) as unwrapped_model:
            with torch.no_grad():
                for i in range(0, prompt_ids.size(0), gbs):
                    batch_prompt_ids = prompt_ids[i : i + gbs]
                    batch_prompt_completion_ids, batch_trajectory = self._opsd_rollout(
                        unwrapped_model,
                        batch_prompt_ids,
                        steps=steps,
                        gen_length=gen_length,
                        block_length=block_length,
                        temperature=temperature,
                        cfg_scale=cfg_scale,
                    )
                    completions_text = self.processing_class.batch_decode(
                        batch_prompt_completion_ids[:, -gen_length:],
                        skip_special_tokens=False,
                    )
                    parsed, verdict = judge_opsd_sample(row, completions_text[0], dataset_name)

                    if is_sudoku:
                        accuracy = float(verdict)
                        best_accuracy = accuracy
                        best_parsed = parsed
                        best_completion_text = completions_text
                        best_ids = batch_prompt_completion_ids
                        best_trajectory = batch_trajectory
                    else:
                        is_correct = bool(verdict)
                        best_parsed = parsed
                        best_completion_text = completions_text
                        best_ids = batch_prompt_completion_ids
                        best_trajectory = batch_trajectory

                    while (not self._opsd_add_ref) and iter_num < self._opsd_passk and (
                        not is_correct or is_sudoku
                    ):
                        iter_num += 1
                        batch_prompt_completion_ids, batch_trajectory = self._opsd_rollout(
                            unwrapped_model,
                            batch_prompt_ids,
                            steps=steps,
                            gen_length=gen_length,
                            block_length=block_length,
                            temperature=self._opsd_passk_temperature,
                            cfg_scale=cfg_scale,
                        )
                        completions_text = self.processing_class.batch_decode(
                            batch_prompt_completion_ids[:, -gen_length:],
                            skip_special_tokens=False,
                        )
                        parsed, verdict = judge_opsd_sample(row, completions_text[0], dataset_name)
                        if is_sudoku:
                            accuracy = float(verdict)
                            if accuracy >= best_accuracy:
                                best_accuracy = accuracy
                                best_parsed = parsed
                                best_completion_text = completions_text
                                best_ids = batch_prompt_completion_ids
                                best_trajectory = batch_trajectory
                        else:
                            is_correct = bool(verdict)
                            if is_correct:
                                best_parsed = parsed
                                best_completion_text = completions_text
                                best_ids = batch_prompt_completion_ids
                                best_trajectory = batch_trajectory
                                break
                            best_parsed = parsed
                            best_completion_text = completions_text
                            best_ids = batch_prompt_completion_ids
                            best_trajectory = batch_trajectory

        local_is_correct = torch.tensor(float(iter_num), device=device)
        batch_prompt_completion_ids = best_ids
        batch_trajectory = best_trajectory
        completions_text = best_completion_text

        if is_sudoku:
            is_correct = best_accuracy
            accuracy_tensor = torch.tensor(best_accuracy, device=device, dtype=torch.float32)
        else:
            accuracy_tensor = None

        prompt_length = prompt_ids.size(1)
        completion_part_ids = batch_prompt_completion_ids[:, prompt_length:]
        eos_positions = torch.where(completion_part_ids[0] == eos_id)[0]
        pure_gen_length_val = (
            eos_positions[0].item() if eos_positions.numel() > 0 else completion_part_ids.size(1)
        )
        pure_gen_length = torch.tensor(pure_gen_length_val, device=device, dtype=torch.float32)
        trajectory = torch.cat(batch_trajectory, dim=0)

        steps_till_eos, full_seq_length = trajectory.shape
        if steps_till_eos <= self._opsd_batch_divide:
            raise ValueError(
                f"Trajectory length {steps_till_eos} must exceed opsd_batch_divide="
                f"{self._opsd_batch_divide}. Shorten divide or lengthen generation."
            )

        teacher_trajectory = trajectory.clone()
        teacher_prompts_text = None
        if self._opsd_add_ref:
            teacher_prompts_text = [
                maybe_apply_chat_template(example, self.processing_class).get("teacher_prompt")
                or maybe_apply_chat_template(example, self.processing_class)["prompt"]
                for example in inputs
            ]
            teacher_prompt_inputs = self.processing_class(
                text=teacher_prompts_text,
                return_tensors="pt",
                padding=True,
                padding_side="left",
                add_special_tokens=False,
            )
            teacher_prompt_inputs = Trainer._prepare_inputs(self, teacher_prompt_inputs)
            teacher_prompt_ids = teacher_prompt_inputs["input_ids"]
            if self._opsd_teacher_max_prompt_length is not None:
                teacher_prompt_ids = teacher_prompt_ids[:, -self._opsd_teacher_max_prompt_length :]
            teacher_prompt_length = teacher_prompt_ids.size(1)
            teacher_prompt_ids = teacher_prompt_ids[0:1].to(teacher_trajectory.device)
            teacher_completion_part = teacher_trajectory[:, prompt_length:]
            teacher_prompt_part = teacher_prompt_ids.expand(steps_till_eos, -1)
            teacher_trajectory = torch.cat([teacher_prompt_part, teacher_completion_part], dim=1)
        else:
            teacher_prompt_length = prompt_length
            final_sequence = batch_prompt_completion_ids[0]
            tokens_per_step = max(1, block_length // max(1, gen_length // steps))
            for step_idx in range(steps_till_eos - 1):
                n = step_idx // tokens_per_step
                start_pos = prompt_length + (n + 1) * block_length
                if start_pos > full_seq_length - block_length:
                    raise ValueError(
                        f"Teacher inject start_pos {start_pos} out of bounds "
                        f"(full_seq_length={full_seq_length})"
                    )
                if start_pos >= pure_gen_length_val + prompt_length:
                    continue
                candidate_positions = torch.arange(start_pos, full_seq_length, device=teacher_trajectory.device)
                num_candidates = candidate_positions.numel()
                num_replace = int(num_candidates * self._opsd_teacher_retain_ratio)
                if num_replace <= 0:
                    continue
                selected_relative = torch.randperm(num_candidates, device=teacher_trajectory.device)[
                    :num_replace
                ]
                selected_positions = candidate_positions[selected_relative]
                teacher_trajectory[step_idx, selected_positions] = final_sequence[selected_positions]

        mode = "eval" if self.control.should_evaluate else "train"
        self._metrics[mode]["completion_length"].append(
            self.accelerator.gather_for_metrics(pure_gen_length).float().mean().item()
        )
        self._metrics[mode]["iter_num"].append(
            self.accelerator.gather_for_metrics(local_is_correct).mean().item()
        )
        if is_sudoku:
            effective_num = 1 if best_accuracy >= self._opsd_sudoku_threshold else 0
            self._metrics[mode]["accuracy"].append(
                self.accelerator.gather_for_metrics(accuracy_tensor).mean().item()
            )
            self._metrics[mode]["effective_num"].append(
                self.accelerator.gather_for_metrics(
                    torch.tensor(float(effective_num), device=device)
                )
                .mean()
                .item()
            )

        log_every = max(1, int(getattr(self.args, "completion_logging_steps", 100) or 100))
        if (
            getattr(self.args, "log_completions", False)
            and self.state.global_step % log_every == 0
            and self.accelerator.is_main_process
        ):
            rewards_to_log = (
                [float(best_accuracy)] if is_sudoku else [1.0 if is_correct else 0.0]
            )
            comp_list = (
                completions_text
                if isinstance(completions_text, list)
                else [completions_text[0]]
            )
            print_prompt_completions_sample(
                prompts_text,
                comp_list,
                rewards_to_log,
                self.state.global_step,
            )
            if self._opsd_add_ref and teacher_prompts_text:
                print(
                    f"[OPSD teacher_prompt step={self.state.global_step}] "
                    f"{teacher_prompts_text[0][:500]}...",
                    flush=True,
                )

        return {
            "prompt_length": prompt_length,
            "teacher_prompt_length": teacher_prompt_length,
            "trajectory": trajectory.cpu(),
            "teacher_trajectory": teacher_trajectory.cpu(),
            "steps": steps,
            "gen_length": gen_length,
            "block_length": block_length,
            "is_correct": is_correct,
            "domain": str(dataset_name).lower(),
        }

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        """Drop OPSD-inactive metrics so console/WandB are not flooded with constant zeros."""
        if logs.get("grad_norm") == 0.0:
            logs.pop("grad_norm", None)

        mode = "eval" if self.control.should_evaluate else "train"
        if self._opsd_jsd_token_clip is None:
            self._metrics[mode].pop("clip_ratio", None)
        if not self._opsd_top_k_loss:
            self._metrics[mode].pop("top_k_overlap", None)

        metrics = {
            key: sum(val) / len(val) for key, val in self._metrics[mode].items()
        }
        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = round_trainer_log_epoch({**logs, **metrics})
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            Trainer.log(self, logs, start_time)
        else:
            Trainer.log(self, logs)
        self._metrics[mode].clear()
