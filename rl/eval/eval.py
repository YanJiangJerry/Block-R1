# Final benchmark eval (``start_eval_all.sh`` / ``start_eval_b1.sh``).
# Pass ``--trainer_type b1_*`` to use ``dynamic_generate`` + ``\\block`` prompts (required for b1).
import warnings

warnings.simplefilter("ignore")
warnings.filterwarnings("ignore")

# Compat shim: older datasets lib lacks 'List' feature type that newer cached
# metadata (e.g. MMLU-Pro, MMLU) may reference. Register Sequence as alias.
try:
    from datasets.features.features import _FEATURE_TYPES
    if "List" not in _FEATURE_TYPES:
        from datasets.features import Sequence
        _FEATURE_TYPES["List"] = Sequence
except (ImportError, AttributeError):
    pass

import argparse
import json
import math
import os
import random
import time
import numpy as np
import torch
import torch.distributed as dist

from rl.trainers.dynamic_generate import dynamic_generate
from rl.eval.eval_protocol import (
    build_eval_dataset_kwargs,
    is_b1_trainer_type,
    resolve_diffusion_steps,
)
from rl.eval.generate import generate

# Import datasets
from countdown import CTDDataset
from gsm8k import GSM8KDataset
from math500 import MATH500Dataset
from sudoku import SudokuDataset
from mbpp import MBPPDataset
from humaneval import HumanEvalDataset
from kodcode import KodCodeDataset
from mmlu import MMLUDataset
from mmlu_pro import MMLUProDataset
from hellaswag import HellaSwagDataset
from arc_c import ARCCDataset
from arc_e import ARCEDataset
from gpqa import GPQADataset
from knights_and_knaves import KnightsAndKnavesDataset

DATASET_MAP = {
    "gsm8k": GSM8KDataset,
    "math": MATH500Dataset,
    "countdown": CTDDataset,
    "sudoku": SudokuDataset,
    "mbpp": MBPPDataset,
    "humaneval": HumanEvalDataset,
    "kodcode": KodCodeDataset,  # Use last 500 samples of KodCode for testing
    "mmlu": MMLUDataset,
    "mmlu_pro": MMLUProDataset,
    "hellaswag": HellaSwagDataset,
    "arc_c": ARCCDataset,
    "arc_e": ARCEDataset,
    "gpqa": GPQADataset,
    "knights_and_knaves": KnightsAndKnavesDataset,
}

# Import LoraConfig to manually instantiate config
from peft import PeftModel, PeftConfig, LoraConfig

from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from transformers import AutoTokenizer

from rl.llada2_compat import (
    ensure_transformers_kwargs,
    load_diffusion_model,
    patch_llada2_block_causal_attention,
    patch_prepare_inputs_for_generation,
    patch_sdar_for_eval,
)


def init_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def setup_ddp():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{local_rank}"))
    return local_rank


def cleanup_ddp():
    dist.destroy_process_group()


def _generate_batch(
    model,
    input_ids,
    tokenizer,
    *,
    steps: int,
    gen_length: int,
    block_length: int,
    temperature: float,
    cfg_scale: float,
    remasking: str,
    use_dynamic_generate: bool,
    use_hiblock_eval: bool = False,
    hiblock_candidates=None,
    hiblock_infer_fallback_block_size: int = 8,
):
    """Benchmark decode: hiblock predicts its block size, b1 uses dynamic_generate."""
    model.eval()
    with torch.no_grad():
        if use_hiblock_eval:
            from rl.trainers.hiblock_generate import generate_two_phase
            from rl.trainers.train_utils import get_mask_id

            candidates = [int(x) for x in (hiblock_candidates or [])]
            if not candidates:
                raise ValueError("HiBlock eval requires at least one block-size candidate")

            def _hiblock_generate_fn(
                current_model, prompt, gen_length, block_length, steps, **_kwargs
            ):
                return generate(
                    current_model,
                    prompt,
                    tokenizer,
                    steps=steps,
                    gen_length=gen_length,
                    block_length=block_length,
                    temperature=temperature,
                    cfg_scale=cfg_scale,
                    remasking=remasking,
                )

            out, _, _ = generate_two_phase(
                generate_fn=_hiblock_generate_fn,
                model=model,
                prompt=input_ids,
                total_gen_length=gen_length,
                steps=steps,
                tokenizer=tokenizer,
                candidates=candidates,
                forced_block_sizes=None,
                teacher_force_size_token=False,
                fallback_block_size=block_length,
                infer_fallback_block_size=hiblock_infer_fallback_block_size,
                phase1_mode="constrained_logits",
                mask_id=get_mask_id(tokenizer=tokenizer, model=model),
                temperature=temperature,
                cfg_scale=cfg_scale,
            )
            return out
        if use_dynamic_generate:
            out, _ = dynamic_generate(
                model=model,
                prompt=input_ids,
                steps=steps,
                gen_length=gen_length,
                temperature=temperature,
                cfg_scale=cfg_scale,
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

            if is_llada2_moe(model):
                set_llada2_eval_block_length(model, int(block_length))
            elif is_sdar_model(model):
                set_sdar_eval_block_length(model, int(block_length))
        except Exception:
            pass
        return generate(
            model,
            input_ids,
            tokenizer,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=temperature,
            cfg_scale=cfg_scale,
            remasking=remasking,
        )


def evaluate(
    model,
    tokenizer,
    dataloader,
    gen_length=256,
    temperature=0.0,
    cfg_scale=0.0,
    steps=128,
    block_length=32,
    remasking="low_confidence",
    use_dynamic_generate: bool = False,
    use_hiblock_eval: bool = False,
    hiblock_candidates=None,
    hiblock_infer_fallback_block_size: int = 8,
    real_time_callback=None,  # New callback for real-time actions
    dataset=None,  # Target dataset name for any dataset-specific handling (e.g. mbpp per-sample generation
):
    model.eval()
    total_processed = torch.tensor(0, device=model.device)
    wall_times = []
    all_generations = []
    device = model.device

    for batch in tqdm(dataloader, disable=(dist.get_rank() != 0)):
        start_time = time.time()
        input_ids = batch["input_ids"].to(device)
        gt_answers = batch["answers"]
        questions = batch["questions"]
        prompts = batch["prompts"]

        # For mbpp dataset, generate small batch sample to avoid OOM when batching large code outputs.
        if dataset == "mbpp" and "test_list" in batch:
            sb = 16  # micro-batch size
            generated_texts = []
            N = input_ids.size(0)
            for start in range(0, N, sb):
                end = min(start + sb, N)
                mini_inputs = input_ids[start:end]
                out_mini = _generate_batch(
                    model,
                    mini_inputs,
                    tokenizer,
                    steps=steps,
                    gen_length=gen_length,
                    block_length=block_length,
                    temperature=temperature,
                    cfg_scale=cfg_scale,
                    remasking=remasking,
                    use_dynamic_generate=use_dynamic_generate,
                    use_hiblock_eval=use_hiblock_eval,
                    hiblock_candidates=hiblock_candidates,
                    hiblock_infer_fallback_block_size=hiblock_infer_fallback_block_size,
                )
                texts = tokenizer.batch_decode(
                    out_mini[:, -gen_length:], skip_special_tokens=False
                )
                generated_texts.extend(texts)
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        else:
            out = _generate_batch(
                model,
                input_ids,
                tokenizer,
                steps=steps,
                gen_length=gen_length,
                block_length=block_length,
                temperature=temperature,
                cfg_scale=cfg_scale,
                remasking=remasking,
                use_dynamic_generate=use_dynamic_generate,
                use_hiblock_eval=use_hiblock_eval,
                hiblock_candidates=hiblock_candidates,
                hiblock_infer_fallback_block_size=hiblock_infer_fallback_block_size,
            )

            generated_texts = tokenizer.batch_decode(
                out[:, -gen_length:], skip_special_tokens=False
            )

        # Build example results
        example_result = []
        for j in range(len(gt_answers)):
            result = {
                "question": questions[j],
                "prompt_input": prompts[j],
                "generations": generated_texts[j],
                "ground_truth": gt_answers[j],
            }
            if "test_list" in batch:
                result["test_list"] = batch["test_list"][j]
            if "choices" in batch:
                result["choices"] = batch["choices"][j]
            if "func_name_pars" in batch:
                result["func_name_pars"] = batch["func_name_pars"][j]
            example_result.append(result)

        all_generations.extend(example_result)
        total_processed += len(generated_texts)
        wall_times.append(time.time() - start_time)

        # Print individual results
        if dist.get_rank() == 0:
            idx = random.randint(0, len(questions) - 1)
            print(f"Question: {questions[idx]}")
            print("-" * 50)
            print("Generation:")
            print(generated_texts[idx])
            print("-" * 50)
            print(f"Ground truth: {gt_answers[idx]}")

        # Real-time callback action
        if real_time_callback is not None:
            for sample in example_result:
                real_time_callback(sample)

    avg_wall_time = sum(wall_times) / len(wall_times)
    metrics = {
        "wall_time": avg_wall_time,
        "generations": all_generations,
        "total_processed": total_processed.item(),
    }
    return metrics


class CustomDistributedSampler(DistributedSampler):
    """
    From torch docs:
    drop_last (bool, optional): if ``True``, then the sampler will drop the
            tail of the data to make it evenly divisible across the number of
            replicas. If ``False``, the sampler will add extra indices to make
            the data evenly divisible across the replicas

    We want drop_last = False, but don't want to have extra padding indices. Hence using a custom sampler.
    """

    def __init__(
        self,
        dataset,
        num_replicas=None,
        rank=None,
        shuffle=True,
        seed=0,
        drop_last=False,
    ) -> None:
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= num_replicas or rank < 0:
            raise ValueError(
                f"Invalid rank {rank}, rank should be in the interval [0, {num_replicas - 1}]"
            )

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.drop_last = drop_last

        if self.drop_last and len(self.dataset) % self.num_replicas != 0:
            self.num_samples = math.ceil(
                (len(self.dataset) - self.num_replicas) / self.num_replicas
            )
            self.total_size = self.num_samples * self.num_replicas
        else:
            # If we don't drop the last batch, we need to calculate the number of samples per rank.
            self.total_size = len(self.dataset)
            self.num_samples = len(self.dataset) // self.num_replicas + int(
                rank < (self.total_size % self.num_replicas)
            )

        self.shuffle = shuffle
        self.seed = seed


if __name__ == "__main__":
    init_seed(42)

    local_rank = setup_ddp()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--revision", type=str, default="")
    parser.add_argument("--few_shot", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument(
        "--dataset",
        type=str,
        choices=[
            "gsm8k",
            "math",
            "countdown",
            "sudoku",
            "game24",
            "mbpp",
            "humaneval",
            "kodcode",
            "mmlu",
            "mmlu_pro",
            "hellaswag",
            "arc_c",
            "arc_e",
            "gpqa",
            "knights_and_knaves",
        ],
        default="gsm8k",
    )
    parser.add_argument("--suffix", type=str, default="")
    parser.add_argument("--checkpoint_path", type=str, default="")
    parser.add_argument("--gen_length", type=int, default=128)
    parser.add_argument("--block_length", type=int, default=32)
    parser.add_argument("--diffusion_steps", type=int, default=None)
    parser.add_argument("--add_reasoning", action="store_true")
    parser.add_argument("--dont_save", action="store_true")
    parser.add_argument("--output_dir", type=str, default="results/")
    parser.add_argument("--dont_use_box", action="store_true")
    parser.add_argument(
        "--trainer_type",
        type=str,
        default="",
        help="Training method (e.g. b1_wd1, wd1). b1_* enables dynamic_generate + \\block prompts.",
    )
    parser.add_argument(
        "--remasking",
        type=str,
        default="low_confidence",
        help="Remasking strategy (passed to generate / dynamic_generate).",
    )
    parser.add_argument(
        "--hiblock_eval",
        action="store_true",
        help="Use HiBlock two-phase inference: predict a size prefix, then generate the body.",
    )
    parser.add_argument(
        "--hiblock_block_size_candidates",
        type=str,
        default="4,8,16,32,64,128",
        help="Comma-separated HiBlock block sizes.",
    )
    parser.add_argument(
        "--hiblock_infer_fallback_block_size",
        type=int,
        default=8,
        help="Fallback size when the predicted size prefix cannot be decoded.",
    )
    args = parser.parse_args()

    trainer_type = str(args.trainer_type or "").strip()
    use_dynamic_generate = is_b1_trainer_type(trainer_type)
    if use_dynamic_generate and dist.get_rank() == 0:
        print(f"[eval.py] b1 trainer_type={trainer_type!r} → dynamic_generate + block prompts")

    # By default set diffusion steps to half of gen length (wd1/d1 convention).
    args.diffusion_steps = resolve_diffusion_steps(args.gen_length, args.diffusion_steps)

    ensure_transformers_kwargs()
    device = torch.device(f"cuda:{local_rank}")

    # Keep model code stable across time: if the caller doesn't pin a revision,
    # default to known-good commits (same policy as rl/run_train.py).
    _PINNED_REVISIONS = {
        "inclusionAI/LLaDA2.1-mini": "bbb5715c881500b34234071e68dbf38c3d657c4e",
        "inclusionAI/LLaDA2.0-mini": "d23215abc5f5675daf171f6739d0386eab53f712",
    }
    revision = str(args.revision).strip() or _PINNED_REVISIONS.get(str(args.model_path))

    model = load_diffusion_model(
        args.model_path,
        revision=revision,
        torch_dtype=torch.bfloat16,
        device=device,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, revision=revision
    )

    hiblock_candidates = None
    if args.hiblock_eval:
        from rl.trainers.hiblock_utils import (
            build_candidate_token_seqs,
            filter_block_candidates,
            filter_well_encoded_candidates,
            max_prefix_tokens_from_seqs,
            parse_candidate_str,
        )

        raw_candidates = parse_candidate_str(args.hiblock_block_size_candidates)
        encodable = filter_well_encoded_candidates(tokenizer, raw_candidates)
        if not encodable:
            raise ValueError(
                "No HiBlock candidates encode as exact decimal strings for this tokenizer"
            )
        max_prefix_tokens = max_prefix_tokens_from_seqs(
            build_candidate_token_seqs(tokenizer, encodable)
        )
        body_gen_length = args.gen_length - max_prefix_tokens
        if body_gen_length < 1:
            raise ValueError(
                f"gen_length={args.gen_length} is too short for a "
                f"{max_prefix_tokens}-token HiBlock prefix"
            )
        hiblock_candidates = filter_block_candidates(encodable, body_gen_length)
        if not hiblock_candidates:
            raise ValueError(
                f"No HiBlock candidate fits a {body_gen_length}-token body"
            )
        if dist.get_rank() == 0:
            print(f"[eval.py] HiBlock two-phase eval, candidates={hiblock_candidates}")

    if args.checkpoint_path:
        # Universal Auto-Sanitization
        try:
            import inspect
            from peft import LoraConfig

            # 1. Load the JSON manually
            config_path = os.path.join(args.checkpoint_path, "adapter_config.json")
            with open(config_path, "r") as f:
                config_dict = json.load(f)

            # 2. Introspect LoraConfig to find out what arguments it ACTUALLY accepts
            # Get the signature of the __init__ method
            signature = inspect.signature(LoraConfig.__init__)
            # Get the list of valid parameter names
            valid_params = set(signature.parameters.keys())

            # 3. Create a clean dictionary containing ONLY valid parameters
            # This automatically drops 'corda_config', 'eva_config', 'use_qalora', etc.
            sanitized_config_dict = {
                k: v for k, v in config_dict.items() if k in valid_params
            }

            # Optional: Print what was removed for debugging
            removed_keys = set(config_dict.keys()) - set(sanitized_config_dict.keys())
            if len(removed_keys) > 0 and local_rank == 0:
                print(
                    f"[Warning] Auto-removed incompatible config keys: {removed_keys}"
                )

            # 4. Instantiate Config and Model
            config = LoraConfig(**sanitized_config_dict)

            # DreamModel is a diffusion model and does not have prepare_inputs_for_generation.
            # PEFT's PeftModelForCausalLM.__init__ unconditionally accesses this attribute,
            # so we patch it onto the instance before loading to avoid AttributeError.
            # This does NOT affect Dream's own generation logic.
            patch_prepare_inputs_for_generation(model)

            model = PeftModel.from_pretrained(
                model, args.checkpoint_path, config=config, torch_dtype=torch.bfloat16
            ).to(local_rank)

        except Exception as e:
            # Fallback
            print(f"Rank {local_rank}: Auto-fix failed ({e}), trying standard load...")
            # Same patch for the fallback path
            patch_prepare_inputs_for_generation(model)
            model = PeftModel.from_pretrained(
                model, args.checkpoint_path, torch_dtype=torch.bfloat16
            ).to(local_rank)

        if dist.get_world_size() > 1:
            dist.barrier()  # Make sure all processes are ready
            for param in model.parameters():
                dist.broadcast(param.data, src=0)
            if local_rank == 0:
                print(f"Rank {local_rank}: Parameters synchronized")

    patch_sdar_for_eval(model, block_length=args.block_length)
    patch_llada2_block_causal_attention(model, args.block_length)
    model = model.to(torch.bfloat16)

    dataset = DATASET_MAP[args.dataset](
        tokenizer,
        **build_eval_dataset_kwargs(
            args.dataset,
            num_examples=args.few_shot,
            for_training=False,
            trainer_type=trainer_type or None,
        ),
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=CustomDistributedSampler(dataset, shuffle=False),
        collate_fn=dataset.collate_fn,
    )

    if len(args.checkpoint_path):
        model_name = args.checkpoint_path.split("/")
        if not model_name[-1]:
            model_name = model_name[:-1]
        model_name = model_name[-2] + "_" + model_name[-1]
    else:
        model_name = "instruct" if "Instruct" in args.model_path else "base"

    if args.few_shot > 0:
        model_name = model_name + f"_fs{args.few_shot}"

    if len(args.suffix) > 0:
        model_name = model_name + f"_{args.suffix}"

    os.makedirs(args.output_dir, exist_ok=True)
    filename = f"{args.output_dir}/{model_name}_{args.dataset}_{args.gen_length}_{args.diffusion_steps}_{dist.get_rank()}_generations.json"
    print(f"Saving generations to {filename}")

    # Default temperature 0.0 for eval
    with open(filename, "w") as f:
        f.write('{\n  "generations": [\n')
        first = [True]

        def real_time_callback(sample):
            if not first[0]:
                f.write(",\n")
            else:
                first[0] = False

            # ensure_ascii=True is required: ensure_ascii=False leaves U+2028/U+2029
            # (Unicode line separators) unescaped, and .splitlines() treats them as
            # line breaks, corrupting the JSON string values.
            lines = json.dumps(sample, indent=2, ensure_ascii=True).splitlines()
            for line in lines:
                f.write("    " + line + "\n")
            f.flush()
            torch.cuda.empty_cache()

        metrics = evaluate(
            model,
            tokenizer,
            dataloader,
            gen_length=args.gen_length,
            block_length=args.block_length,
            steps=args.diffusion_steps,
            remasking=str(args.remasking or "low_confidence"),
            use_dynamic_generate=use_dynamic_generate,
            use_hiblock_eval=bool(args.hiblock_eval),
            hiblock_candidates=hiblock_candidates,
            hiblock_infer_fallback_block_size=int(args.hiblock_infer_fallback_block_size),
            real_time_callback=real_time_callback,
            dataset=args.dataset,
        )

        f.write("\n  ],\n")
        f.write('  "metrics": {\n')
        f.write(f'    "wall_time": {metrics["wall_time"]},\n')
        f.write(f'    "total_processed": {metrics["total_processed"]}\n')
        f.write("  },\n")
        f.write(f'  "model_path": "{args.model_path}",\n')
        f.write(f'  "revision": "{revision}",\n')
        f.write(f'  "checkpoint_path": "{args.checkpoint_path}",\n')
        f.write(f'  "gen_length": {args.gen_length},\n')
        f.write(f'  "diffusion_steps": {args.diffusion_steps},\n')
        f.write(f'  "block_length": {args.block_length},\n')
        f.write(f'  "trainer_type": "{trainer_type}",\n')
        f.write(f'  "use_dynamic_generate": {str(use_dynamic_generate).lower()}\n')
        f.write("}\n")

    cleanup_ddp()
