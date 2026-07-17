"""
In-training evaluation callbacks for dLLM-RL.

Runs diffusion decode on held-out sets, scores with ``eval_protocol``, and
dispatches Accuracy / Block-GRPO / Block-Memory eval hooks from Trainer.evaluate.
"""

import hashlib
import pandas as pd
import torch
import wandb
from typing import Optional
from accelerate.utils import (
    gather_object,
)
from rl.eval.eval_protocol import (
    is_b1_trainer_type,
    resolve_eval_domain_from_class,
    score_generations,
)
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import TrainerCallback

from rl.trainers.dynamic_generate import dynamic_generate
from rl.trainers.train_utils import get_mask_id
from rl.trainers.cross_domain_generate import compute_prompt_embedding
from rl.trainers.block_memory_trainer import BlockMemoryBank
from rl.trainers.block_grpo_generate import generate_two_phase
from rl.trainers.block_grpo_utils import (
    filter_block_candidates,
    filter_well_encoded_candidates,
    parse_candidate_str,
)


def _generation_records_from_batch(
    batch: dict,
    questions: list,
    prompts: list,
    gt_answers: list,
    generated_texts: list,
) -> list[dict]:
    """Build per-sample eval records with optional fields for all dataset types."""
    n = len(gt_answers)
    test_lists = batch.get("test_list", [None] * n)
    choices_list = batch.get("choices", [None] * n)
    func_name_pars_list = batch.get("func_name_pars", [None] * n)
    records: list[dict] = []
    for j in range(n):
        rec: dict = {
            "question": questions[j],
            "prompt_input": prompts[j],
            "generations": generated_texts[j],
            "ground_truth": gt_answers[j],
        }
        if j < len(test_lists) and test_lists[j] is not None:
            rec["test_list"] = test_lists[j]
        if j < len(choices_list) and choices_list[j] is not None:
            rec["choices"] = choices_list[j]
        if j < len(func_name_pars_list) and func_name_pars_list[j] is not None:
            rec["func_name_pars"] = func_name_pars_list[j]
        records.append(rec)
    return records


def _score_eval_batch(
    args,
    dataset_class_name: str,
    all_generations: list[dict],
    eval_domain: str | None = None,
):
    """Shared scoring for all eval callbacks (``parse_and_get_acc`` protocol)."""
    domain = (
        str(eval_domain or "").strip().lower()
        or resolve_eval_domain_from_class(dataset_class_name)
        or str(getattr(args, "dataset", "") or "").strip().lower()
    )
    accuracy, num_correct, num_total = score_generations(
        domain,
        all_generations,
        dataset_class_name=dataset_class_name,
        trainer_type=str(getattr(args, "trainer_type", "") or ""),
    )
    if num_total is None:
        accuracy = 0.0
        num_correct, num_total = 0, len(all_generations)
    return accuracy, num_correct, num_total


def _dedupe_and_truncate_generations(all_generations: list[dict], target_n: int) -> list[dict]:
    """
    In distributed eval, Accelerate may "even out" batches by repeating samples (even_batches=True),
    so `gather_object(all_generations)` can be longer than the true eval set size.
    To keep accuracy denominator consistent with the real dataset size, dedupe by a stable key and
    then truncate to `target_n`.
    """
    if target_n <= 0 or not all_generations:
        return all_generations

    seen = set()
    uniq: list[dict] = []
    for item in all_generations:
        q = item.get("question", "")
        gt = item.get("ground_truth", "")
        # Use (question, ground_truth) as a stable identity across ranks.
        key = (q, str(gt))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(item)
        if len(uniq) >= target_n:
            break

    # If for some reason we couldn't reach target_n (shouldn't happen), fall back to the original prefix.
    if len(uniq) < min(target_n, len(all_generations)):
        return all_generations[:target_n]
    return uniq


def _log_eval_metrics(accelerator, state, metrics: dict) -> None:
    """Log eval metrics at ``state.global_step`` so wandb x-axis aligns with training."""
    from rl.trainers.wandb_utils import log_wandb

    step = int(getattr(state, "global_step", 0) or 0)
    if wandb.run is not None:
        log_wandb(step, metrics)
        return
    try:
        accelerator.log(metrics, step=step)
    except Exception:
        pass


def _log_eval_wandb_table(state, key: str, table) -> None:
    """Log a wandb table at ``state.global_step`` (tables are not routed via accelerator.log)."""
    from rl.trainers.wandb_utils import log_wandb

    log_wandb(int(getattr(state, "global_step", 0) or 0), {key: table})


def _resolve_eval_generation_model(kwargs: dict):
    """
    Return the model handle eval generation must use (DeepSpeed/DDP wrapper).

    Training rollouts use ``self.model_wrapped``; passing the inner ``self.model``
    to eval leaves LoRA weights stale and accuracy frozen across steps.
    """
    wrapped = kwargs.get("model_wrapped")
    if wrapped is not None:
        return wrapped
    model = kwargs.get("model")
    if model is None:
        raise ValueError("eval callback requires model or model_wrapped in kwargs")
    try:
        from deepspeed import DeepSpeedEngine

        if isinstance(model, DeepSpeedEngine):
            return model
    except ImportError:
        pass
    return model


def dispatch_trainer_eval_callbacks(trainer) -> dict:
    """Run in-training eval callbacks on ``model_wrapped`` (all GRPO-style trainers)."""
    trainer._memory_tracker.start()
    metrics: dict = {}
    gen_model = trainer.model_wrapped
    for callback in trainer.callback_handler.callbacks:
        callback.on_evaluate(
            trainer.args,
            trainer.state,
            trainer.control,
            accelerator=trainer.accelerator,
            model=gen_model,
            model_wrapped=gen_model,
        )
    trainer._memory_tracker.stop_and_update_metrics(metrics)
    return metrics


from rl.eval.generate import generate as bench_generate
from rl.eval.generate import generate  # re-export for run_multi_train


def _eval_generate(
    model,
    accelerator,
    input_ids,
    tokenizer,
    args,
    *,
    steps: int,
    gen_length: int,
    block_length: int,
    disable_bar: bool = True,
):
    """Benchmark eval decode (same as ``rl/eval/eval.py``), with unwrap + eval mode."""
    from trl.models import unwrap_model_for_generation

    tt = str(getattr(args, "trainer_type", "") or "")
    remasking = str(getattr(args, "remasking", "low_confidence") or "low_confidence")

    with unwrap_model_for_generation(model, accelerator) as unwrapped:
        unwrapped.eval()
        with torch.no_grad():
            if is_b1_trainer_type(tt):
                out, _ = dynamic_generate(
                    model=unwrapped,
                    prompt=input_ids,
                    steps=steps,
                    gen_length=gen_length,
                    temperature=0.0,
                    cfg_scale=0.0,
                    remasking=remasking,
                    tokenizer=tokenizer,
                )
                return out
            try:
                from rl.llada2_compat import (
                    is_llada2_moe,
                    is_sdar_model,
                    set_llada2_eval_block_length,
                    set_sdar_eval_block_length,
                )

                if is_llada2_moe(unwrapped):
                    set_llada2_eval_block_length(unwrapped, int(block_length))
                elif is_sdar_model(unwrapped):
                    set_sdar_eval_block_length(unwrapped, int(block_length))
            except Exception:
                pass
            return bench_generate(
                unwrapped,
                input_ids,
                tokenizer,
                steps=steps,
                gen_length=gen_length,
                block_length=block_length,
                temperature=0.0,
                cfg_scale=0.0,
                remasking=remasking,
                disable_bar=disable_bar,
            )


class AccuracyEvalCallback(TrainerCallback):
    def __init__(
        self,
        eval_dataset,
        tokenizer,
        gen_length=256,
        temperature=0.0,
        steps=128,
        block_length=32,
        batch_size=4,
    ):
        self.tokenizer = tokenizer
        self.gen_length = gen_length
        self.temperature = temperature
        self.steps = steps
        self.block_length = block_length

        self.eval_dataset = eval_dataset
        self.dataloader = DataLoader(
            self.eval_dataset,
            batch_size=batch_size,
            collate_fn=eval_dataset.collate_fn,
            # drop_last=True,
        )

    def on_evaluate(self, args, state, control, **kwargs):
        accelerator = kwargs["accelerator"]
        model = _resolve_eval_generation_model(kwargs)
        # Split dataset across GPUs
        eval_dataloader = accelerator.prepare(self.dataloader)

        # Generate single completion for each prompt
        all_generations = []
        if accelerator.is_main_process:
            eval_dataloader = tqdm(eval_dataloader, desc="Evaluating", leave=True)

        for batch in eval_dataloader:
            input_ids = batch["input_ids"]
            gt_answers = batch["answers"]
            questions = batch["questions"]
            prompts = batch["prompts"]

            out = _eval_generate(
                model,
                accelerator,
                input_ids,
                self.tokenizer,
                args,
                steps=self.steps,
                gen_length=self.gen_length,
                block_length=self.block_length,
                disable_bar=accelerator.is_main_process,
            )

            generated_texts = self.tokenizer.batch_decode(
                out[:, -self.gen_length :], skip_special_tokens=False
            )
            example_result = _generation_records_from_batch(
                batch, questions, prompts, gt_answers, generated_texts
            )
            all_generations.extend(example_result)

        # Compute accuracy using task-specific parsers when possible
        all_generations = gather_object(all_generations)
        if accelerator.is_main_process:
            # Detect dataset type from eval_dataset class name and dispatch
            dataset_name = getattr(self.eval_dataset.__class__, "__name__", "").lower()
            # Make denominator match true eval set size (avoid Accelerate even_batches repeats).
            true_n = len(self.eval_dataset) if self.eval_dataset is not None else 0
            all_generations = _dedupe_and_truncate_generations(all_generations, true_n)
            json_data = {"generations": all_generations}

            if all_generations:
                sample_hash = hashlib.md5(
                    all_generations[0]["generations"].encode("utf-8", errors="ignore")
                ).hexdigest()[:8]
                print(
                    f"[Eval] step={int(state.global_step)} "
                    f"n={len(all_generations)} first_sample_hash={sample_hash}"
                )

            try:
                accuracy, num_correct, num_total = _score_eval_batch(
                    args,
                    dataset_name,
                    all_generations,
                    eval_domain=resolve_eval_domain_from_class(dataset_name),
                )

                # Log to wandb if enabled
                if args.report_to and "wandb" in args.report_to:
                    _log_eval_metrics(accelerator, state, {"eval/accuracy": accuracy})
                    if num_correct is not None and num_total is not None:
                        print(f"Eval Accuracy: {accuracy:.4f} ({int(num_correct)}/{int(num_total)})")
                    else:
                        print(f"Eval Accuracy: {accuracy:.4f} ({len(all_generations)}/{len(all_generations)})")

                    # Construct the top 20 testing samples table
                    table_data = []
                    for item in all_generations[:20]:
                        table_data.append(
                            {
                                "prompt": item["prompt_input"],
                                "completion": item["generations"],
                                "ground_truth": str(item["ground_truth"]),
                            }
                        )

                    df_table = pd.DataFrame(table_data)
                    _log_eval_wandb_table(
                        state, "testing_samples", wandb.Table(dataframe=df_table)
                    )
                    print(
                        f"Uploaded evaluation table with {len(df_table)} samples to WandB."
                    )

            except Exception as e:
                # If parsing fails, print a helpful message but don't crash training
                print(f"Evaluation parsing error: {e}")
                if args.report_to and "wandb" in args.report_to:
                    _log_eval_metrics(accelerator, state, {"eval/accuracy": 0.0})
                accelerator.log({"accuracy": 0.0}, step=state.global_step)

        # Synchronize all processes
        accelerator.wait_for_everyone()


class BlockMemoryAccuracyEvalCallback(AccuracyEvalCallback):
    """
    Block-Memory eval: retrieve block_length per sample from a saved memory bank JSON.

    Default memory path: <output_dir>/block_memory_bank.json (updated during training).
    """

    def __init__(
        self,
        eval_dataset,
        tokenizer,
        gen_length=256,
        temperature=0.0,
        steps=128,
        fallback_block_length=32,
        batch_size=4,
        memory_path: str | None = None,
        domain_name: str | None = None,
    ):
        super().__init__(
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            gen_length=gen_length,
            temperature=temperature,
            steps=steps,
            block_length=int(fallback_block_length),
            batch_size=batch_size,
        )
        self.fallback_block_length = int(fallback_block_length)
        self.memory_path = memory_path
        self.domain_name = domain_name

    def _resolve_memory_path(self, args) -> Optional[str]:
        if self.memory_path:
            return self.memory_path
        p = getattr(args, "block_memory_memory_path", None) or getattr(
            args, "block_grpo_memory_path", None
        )
        if p:
            return str(p)
        od = getattr(args, "output_dir", None)
        if od:
            return f"{str(od).rstrip('/')}/block_memory_bank.json"
        return None

    def _load_bank(self, args) -> Optional[BlockMemoryBank]:
        path = self._resolve_memory_path(args)
        if not path:
            return None
        try:
            return BlockMemoryBank.load_json(path)
        except Exception:
            return None

    def on_evaluate(self, args, state, control, **kwargs):
        accelerator = kwargs["accelerator"]
        model = _resolve_eval_generation_model(kwargs)

        bank = self._load_bank(args)
        if bank is None:
            return super().on_evaluate(args, state, control, **kwargs)

        bank = bank.to(accelerator.device)
        eval_dataloader = accelerator.prepare(self.dataloader)
        all_generations = []
        eval_desc = (
            f"Evaluating (block_memory/{self.domain_name})"
            if self.domain_name
            else "Evaluating (block_memory)"
        )
        if accelerator.is_main_process:
            eval_dataloader = tqdm(eval_dataloader, desc=eval_desc, leave=True)

        for batch in eval_dataloader:
            input_ids = batch["input_ids"]
            gt_answers = batch["answers"]
            questions = batch["questions"]
            prompts = batch["prompts"]

            with torch.no_grad():
                pad_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)
                h = compute_prompt_embedding(model, input_ids.to(accelerator.device), pad_id)
                if h is None:
                    chosen_blocks = [self.fallback_block_length] * int(input_ids.shape[0])
                else:
                    h = h.detach().float()
                    scores = h @ bank.emb.t()
                    action = torch.argmax(scores, dim=-1)  # [B]
                    chosen_blocks = [bank.block_sizes[int(i)] for i in action.detach().cpu().tolist()]

                groups: dict[int, list[int]] = {}
                for j, b in enumerate(chosen_blocks):
                    groups.setdefault(int(b), []).append(j)

                slices = [None] * int(input_ids.shape[0])
                for b, idxs in groups.items():
                    idx_t = torch.tensor(idxs, dtype=torch.long, device=accelerator.device)
                    sub_prompt = input_ids.to(accelerator.device).index_select(0, idx_t)
                    sub_out = _eval_generate(
                        model,
                        accelerator,
                        sub_prompt,
                        self.tokenizer,
                        args,
                        steps=self.steps,
                        gen_length=self.gen_length,
                        block_length=int(b),
                        disable_bar=True,
                    )
                    for li, gi in enumerate(idxs):
                        slices[gi] = sub_out[li : li + 1]
                out = torch.cat(slices, dim=0)

            generated_texts = self.tokenizer.batch_decode(
                out[:, -self.gen_length :], skip_special_tokens=False
            )
            example_result = _generation_records_from_batch(
                batch, questions, prompts, gt_answers, generated_texts
            )
            all_generations.extend(example_result)

        # Reuse the same parsing / logging logic by delegating to base class machinery:
        # we intentionally duplicate minimal tail: gather + accuracy parse is already in AccuracyEvalCallback.
        all_generations = gather_object(all_generations)
        if accelerator.is_main_process:
            dataset_name = getattr(self.eval_dataset.__class__, "__name__", "").lower()
            true_n = len(self.eval_dataset) if self.eval_dataset is not None else 0
            all_generations = _dedupe_and_truncate_generations(all_generations, true_n)
            json_data = {"generations": all_generations}

            try:
                accuracy, num_correct, num_total = _score_eval_batch(
                    args,
                    dataset_name,
                    all_generations,
                    eval_domain=self.domain_name,
                )

                if args.report_to and "wandb" in args.report_to:
                    acc_key = (
                        f"eval/accuracy/{self.domain_name}"
                        if self.domain_name
                        else "eval/accuracy"
                    )
                    _log_eval_metrics(accelerator, state, {acc_key: accuracy})
                    tag = f"[Block-Memory/{self.domain_name}]" if self.domain_name else "[Block-Memory]"
                    if num_correct is not None and num_total is not None:
                        print(f"{tag} Accuracy: {accuracy:.4f} ({int(num_correct)}/{int(num_total)})")
                    else:
                        print(f"{tag} Accuracy: {accuracy:.4f}")
            except Exception as e:
                print(f"[Block-Memory eval] parsing error: {e}")

        accelerator.wait_for_everyone()


# Backward-compatible alias
BlockGRPOAccuracyEvalCallback = BlockMemoryAccuracyEvalCallback


class BlockGRPOPredictEvalCallback(AccuracyEvalCallback):
    """
    Block-GRPO (predict) eval: model generates a 1-token block-size prefix, then the body.
    """

    def __init__(
        self,
        eval_dataset,
        tokenizer,
        gen_length=256,
        temperature=0.0,
        steps=128,
        fallback_block_length=32,
        infer_fallback_block_size=8,
        batch_size=4,
        block_size_candidates: str = "1,4,8,16,32,64",
        domain_name: str | None = None,
    ):
        super().__init__(
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            gen_length=gen_length,
            temperature=temperature,
            steps=steps,
            block_length=int(fallback_block_length),
            batch_size=batch_size,
        )
        self.fallback_block_length = int(fallback_block_length)
        self.infer_fallback_block_size = int(infer_fallback_block_size)
        self.block_size_candidates = str(block_size_candidates)
        self.domain_name = domain_name
        self._infer_fallback_count = 0
        self._infer_total_count = 0

    def _candidates(self) -> list[int]:
        body = max(1, int(self.gen_length) - 1)
        raw = filter_block_candidates(
            parse_candidate_str(self.block_size_candidates), body
        )
        enc = filter_well_encoded_candidates(self.tokenizer, raw)
        return enc or raw or [8]

    def on_evaluate(self, args, state, control, **kwargs):
        accelerator = kwargs["accelerator"]
        model = _resolve_eval_generation_model(kwargs)

        eval_dataloader = accelerator.prepare(self.dataloader)
        all_generations = []
        eval_desc = (
            f"Evaluating (block_grpo/{self.domain_name})"
            if self.domain_name
            else "Evaluating (block_grpo)"
        )
        if accelerator.is_main_process:
            eval_dataloader = tqdm(eval_dataloader, desc=eval_desc, leave=True)

        for batch in eval_dataloader:
            input_ids = batch["input_ids"]
            gt_answers = batch["answers"]
            questions = batch["questions"]
            prompts = batch["prompts"]

            with torch.no_grad():

                def _eval_gen(m, prompt, gen_length, block_length, steps, **kw):
                    if is_b1_trainer_type(str(getattr(args, "trainer_type", "") or "")):
                        from rl.trainers.dynamic_generate import dynamic_generate

                        out, _ = dynamic_generate(
                            model=m,
                            prompt=prompt,
                            tokenizer=self.tokenizer,
                            steps=steps,
                            gen_length=gen_length,
                            temperature=0.0,
                            cfg_scale=0.0,
                            remasking="low_confidence",
                        )
                        return out
                    return generate(
                        m,
                        prompt,
                        self.tokenizer,
                        steps=steps,
                        gen_length=gen_length,
                        block_length=block_length,
                        temperature=0.0,
                        cfg_scale=0.0,
                        remasking="low_confidence",
                        disable_bar=True,
                    )

                out, _, infer_fb_flags = generate_two_phase(
                    generate_fn=_eval_gen,
                    model=model,
                    prompt=input_ids.to(accelerator.device),
                    total_gen_length=self.gen_length,
                    steps=self.steps,
                    tokenizer=self.tokenizer,
                    candidates=self._candidates(),
                    forced_block_sizes=None,
                    teacher_force_size_token=False,
                    fallback_block_size=self.fallback_block_length,
                    infer_fallback_block_size=self.infer_fallback_block_size,
                    phase1_mode="constrained_logits",
                    mask_id=get_mask_id(tokenizer=self.tokenizer, model=model),
                    temperature=0.0,
                    cfg_scale=0.0,
                )
                self._infer_total_count += len(infer_fb_flags)
                self._infer_fallback_count += sum(1 for f in infer_fb_flags if f)

            generated_texts = self.tokenizer.batch_decode(
                out[:, -self.gen_length :], skip_special_tokens=False
            )
            example_result = _generation_records_from_batch(
                batch, questions, prompts, gt_answers, generated_texts
            )
            all_generations.extend(example_result)

        all_generations = gather_object(all_generations)
        fb_tensor = torch.tensor(
            [self._infer_fallback_count, self._infer_total_count],
            device=accelerator.device,
            dtype=torch.long,
        )
        fb_tensor = accelerator.reduce(fb_tensor, reduction="sum")
        if accelerator.is_main_process:
            infer_fb = int(fb_tensor[0].item())
            infer_tot = int(fb_tensor[1].item())
            if infer_tot > 0:
                rate = infer_fb / infer_tot
                tag = f"[Block-GRPO/{self.domain_name}]" if self.domain_name else "[Block-GRPO]"
                print(
                    f"{tag} Size-token infer fallback ({self.infer_fallback_block_size}): "
                    f"{infer_fb}/{infer_tot} ({rate:.1%})"
                )
            dataset_name = getattr(self.eval_dataset.__class__, "__name__", "").lower()
            true_n = len(self.eval_dataset) if self.eval_dataset is not None else 0
            all_generations = _dedupe_and_truncate_generations(all_generations, true_n)
            json_data = {"generations": all_generations}

            try:
                accuracy, num_correct, num_total = _score_eval_batch(
                    args,
                    dataset_name,
                    all_generations,
                    eval_domain=self.domain_name,
                )

                if args.report_to and "wandb" in args.report_to:
                    acc_key = (
                        f"eval/accuracy/{self.domain_name}"
                        if self.domain_name
                        else "eval/accuracy"
                    )
                    _log_eval_metrics(accelerator, state, {acc_key: accuracy})
                    tag = f"[Block-GRPO/{self.domain_name}]" if self.domain_name else "[Block-GRPO]"
                    if num_correct is not None and num_total is not None:
                        print(f"{tag} Accuracy: {accuracy:.4f} ({int(num_correct)}/{int(num_total)})")
                    else:
                        print(f"{tag} Accuracy: {accuracy:.4f}")
            except Exception as e:
                print(f"[Block-GRPO eval] parsing error: {e}")

        accelerator.wait_for_everyone()


def block_memory_per_domain_eval_callback(domain_name: str, **kwargs):
    safe = "".join(c if c.isalnum() else "_" for c in str(domain_name)) or "default"
    cls = type(f"BlockMemoryEval_{safe}", (BlockMemoryAccuracyEvalCallback,), {})
    kwargs.pop("domain_name", None)
    return cls(domain_name=domain_name, **kwargs)


def block_grpo_per_domain_eval_callback(domain_name: str, **kwargs):
    """
    Unique callback subclass per domain (avoids HF duplicate-callback warnings).
    """
    safe = "".join(c if c.isalnum() else "_" for c in str(domain_name)) or "default"
    cls = type(f"BlockGRPOEval_{safe}", (BlockGRPOPredictEvalCallback,), {})
    kwargs.pop("domain_name", None)
    return cls(domain_name=domain_name, **kwargs)
