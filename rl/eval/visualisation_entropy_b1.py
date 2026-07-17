# bash start_eval_visual.sh

import warnings

warnings.simplefilter("ignore")
warnings.filterwarnings("ignore")

import argparse
import json
import math
import os
import random
import time
import re
import inspect
import glob
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
import matplotlib.pyplot as plt

from tqdm import tqdm
from torch.utils.data import DataLoader, DistributedSampler
from peft import PeftModel, PeftConfig, LoraConfig
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
from accelerate.utils import broadcast

# Assume these dataset classes exist
from countdown import CTDDataset
from gsm8k import GSM8KDataset
from math500 import MATH500Dataset
from sudoku import SudokuDataset

DATASET_MAP = {
    "gsm8k": GSM8KDataset,
    "math": MATH500Dataset,
    "countdown": CTDDataset,
    "sudoku": SudokuDataset,
}

# ==========================================
# Part 1: Helpers (Shared)
# ==========================================


def init_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def setup_ddp():
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = "0"
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "12355"
        os.environ["WORLD_SIZE"] = "1"
        os.environ["RANK"] = "0"

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{local_rank}"))
    return local_rank


def cleanup_ddp():
    dist.destroy_process_group()


class CustomDistributedSampler(DistributedSampler):
    def __init__(
        self,
        dataset,
        num_replicas=None,
        rank=None,
        shuffle=True,
        seed=0,
        drop_last=False,
    ):
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )


def add_gumbel_noise(logits, temperature, dtype=torch.float32):
    if temperature == 0.0:
        return logits
    logits = logits.to(dtype)
    noise = torch.rand_like(logits, dtype=dtype)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index, steps):
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = base.expand(-1, steps).clone()
    if remainder.sum() > 0:
        indices = torch.arange(steps, device=mask_index.device)
        mask = indices.unsqueeze(0) < remainder
        num_transfer_tokens[mask] += 1
    return num_transfer_tokens.to(torch.int64)


def compute_entropy(logits):
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)
    return entropy


# ==========================================
# Part 2: Generation Functions
# ==========================================


@torch.no_grad()
def generate_with_entropy(
    model,
    input_ids,
    steps=64,
    gen_length=128,
    block_length=32,
    temperature=0.0,
    cfg_scale=0.0,
    mask_id=None,
):
    """
    Standard Fixed-Block Generation
    """
    x = torch.full(
        (input_ids.shape[0], input_ids.shape[1] + gen_length),
        mask_id,
        dtype=torch.long,
        device=input_ids.device,
    )
    x[:, : input_ids.shape[1]] = input_ids.clone()
    prompt_index = x != mask_id
    full_entropy = torch.zeros(
        (input_ids.shape[0], gen_length), device=input_ids.device
    )

    num_blocks = gen_length // block_length
    steps_per_block = max(1, steps // num_blocks)

    for num_block in range(num_blocks):
        start_idx = input_ids.shape[1] + num_block * block_length
        end_idx = input_ids.shape[1] + (num_block + 1) * block_length
        block_mask_index = x[:, start_idx:end_idx] == mask_id
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)
        final_block_logits = None

        for i in range(steps_per_block):
            mask_index = x == mask_id
            if cfg_scale > 0.0:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits

            if i == steps_per_block - 1:
                final_block_logits = logits[:, start_idx:end_idx, :].clone()

            logits_with_noise = add_gumbel_noise(logits, temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)
            p = F.softmax(logits, dim=-1)
            x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
            x0_p[:, end_idx:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(
                mask_index, x0_p, torch.tensor(-np.inf, device=x0.device)
            )

            for j in range(confidence.shape[0]):
                num_tokens = num_transfer_tokens[j, i].item()
                if num_tokens > 0:
                    _, select_indices = torch.topk(confidence[j], k=num_tokens)
                    x[j, select_indices] = x0[j, select_indices]

        if final_block_logits is not None:
            block_ent = compute_entropy(final_block_logits)
            full_entropy[
                :, num_block * block_length : (num_block + 1) * block_length
            ] = block_ent

    return x, full_entropy


@torch.no_grad()
def dynamic_generate(
    model,
    prompt,
    tokenizer,
    steps=128,
    gen_length=256,
    max_block_length=32,
    temperature=0.0,
    cfg_scale=0.0,
    remasking="low_confidence",
    mask_id=None,
    dynamic=1,
):
    """
    Dynamic Generation (Returns x and block_entropies list)
    """
    block_token_id = None
    target_str = "block"
    try:
        ids = tokenizer.encode(target_str, add_special_tokens=False)
        if len(ids) == 1:
            block_token_id = ids[0]
    except Exception as e:
        pass

    bs = prompt.shape[0]
    dtype = model.dtype
    device = prompt.device
    total_seq_len = prompt.shape[1] + gen_length

    # Initialize full sequence
    x = torch.full(
        (bs, total_seq_len),
        mask_id,
        dtype=torch.long,
        device=device,
    )
    x[:, : prompt.shape[1]] = prompt.clone()
    prompt_index = x != mask_id

    num_standard_blocks = max(1, gen_length // max_block_length)
    steps_per_block = max(1, steps // num_standard_blocks)

    sample_starts = [prompt.shape[1]] * bs
    current_round_block_sizes = [max_block_length] * bs

    # [Entropy Storage] List to store average entropy for each block per sample
    block_entropies = [[] for _ in range(bs)]
    last_step_entropy = torch.zeros(
        (bs, total_seq_len), dtype=torch.float32, device=device
    )

    loop_counter = 0
    MAX_LOOPS = gen_length

    while True:
        if loop_counter >= MAX_LOOPS:
            break
        loop_counter += 1

        active_mask = torch.zeros_like(x, dtype=torch.bool)
        active_indices = []
        samples_pending = False

        for b in range(bs):
            start = sample_starts[b]
            if start >= total_seq_len:
                continue
            samples_pending = True
            active_indices.append(b)
            end = min(start + max_block_length, total_seq_len)
            active_mask[b, start:end] = True
            current_round_block_sizes[b] = end - start

        if not samples_pending:
            break

        target_mask_index = (x == mask_id) & active_mask
        num_transfer_tokens = get_num_transfer_tokens(
            target_mask_index, steps_per_block
        )

        for i in range(steps_per_block):
            if num_transfer_tokens[active_indices, i].sum() == 0:
                break

            mask_index = x == mask_id

            if cfg_scale > 0.0:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits

            # --- Entropy Calculation ---
            probs = F.softmax(logits.float(), dim=-1)
            current_entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=-1)
            if len(active_indices) > 0:
                last_step_entropy[active_mask] = current_entropy[active_mask]
            # ---------------------------

            logits_with_noise = add_gumbel_noise(logits, temperature, dtype=dtype)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == "low_confidence":
                p = F.softmax(logits, dim=-1)
                x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
            else:
                x0_p = torch.rand(x0.shape, device=device)

            x0_p[~active_mask] = -np.inf
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(
                mask_index, x0_p, torch.tensor(-np.inf, device=device)
            )

            for j in range(confidence.shape[0]):
                num_tokens = num_transfer_tokens[j, i].item()
                if num_tokens > 0:
                    _, select_indices = torch.topk(confidence[j], k=num_tokens)
                    valid_mask = confidence[j, select_indices] > -float("inf")
                    final_indices = select_indices[valid_mask]
                    if final_indices.numel() > 0:
                        x[j, final_indices] = x0[j, final_indices]

            # Dynamic Truncation Logic
            if dynamic > 0 and (i + 1) % dynamic == 0:
                truncation_plan = {}
                if block_token_id is not None:
                    for b in active_indices:
                        start = sample_starts[b]
                        curr_len = current_round_block_sizes[b]
                        window_tokens = x[b, start : start + curr_len]
                        matches = (window_tokens == block_token_id).nonzero(
                            as_tuple=True
                        )[0]
                        valid_matches = matches[matches >= dynamic]
                        if len(valid_matches) > 0:
                            truncation_plan[b] = valid_matches[0].item() + 1

                for b, new_len in truncation_plan.items():
                    if new_len == 0:
                        new_len = 1
                    original_len = current_round_block_sizes[b]
                    start = sample_starts[b]
                    if new_len < original_len:
                        new_end = start + new_len
                        old_end = start + original_len
                        x[b, new_end:old_end] = mask_id
                        current_round_block_sizes[b] = new_len
                        active_mask[b, new_end:old_end] = False

                        remaining_steps = steps_per_block - (i + 1)
                        if remaining_steps > 0:
                            current_masked_count = (
                                (x[b, start:new_end] == mask_id).sum().item()
                            )
                            base = current_masked_count // remaining_steps
                            rem = current_masked_count % remaining_steps
                            num_transfer_tokens[b, i + 1 : i + 1 + rem] = base + 1
                            num_transfer_tokens[b, i + 1 + rem :] = base

        # End of Block: Finalize and Store Entropy
        for b in range(bs):
            start = sample_starts[b]
            if start < total_seq_len:
                actual_size = current_round_block_sizes[b]
                # Calculate avg entropy for this specific block
                block_end = start + actual_size
                avg_block_entropy = last_step_entropy[b, start:block_end].mean().item()

                block_entropies[b].append(avg_block_entropy)
                if (
                    tokenizer.eos_token_id is not None
                    and (
                        x[b, start : start + actual_size] == tokenizer.eos_token_id
                    ).any()
                ):
                    sample_starts[b] = total_seq_len
                else:
                    sample_starts[b] += actual_size

    return x, block_entropies


# ==========================================
# Part 3: Evaluation Loop
# ==========================================


def evaluate_and_collect_stats(
    model,
    tokenizer,
    dataloader,
    gen_length,
    block_length,
    steps,
    temperature=0.0,
    cfg_scale=0.0,
):
    model.eval()

    # "Fixed/Static" results will act as "Incorrect" (Red)
    fixed_results = []
    # "Dynamic" results will act as "Correct" (Green)
    dynamic_results = []

    for batch in tqdm(dataloader, disable=(dist.get_rank() != 0)):
        input_ids = batch["input_ids"].to(model.device)

        # --- 1. Run Fixed Method (Will be stored as 'Incorrect' for Red Color) ---
        _, entropy_matrix = generate_with_entropy(
            model,
            input_ids,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=temperature,
            cfg_scale=cfg_scale,
            mask_id=(
                tokenizer.mask_token_id
                if tokenizer.mask_token_id is not None
                else 126336
            ),
        )

        # Process Fixed Entropy
        sample_entropy = entropy_matrix.cpu().numpy()
        num_blocks = gen_length // block_length
        for i in range(input_ids.shape[0]):
            block_avgs = []
            for b in range(num_blocks):
                start = b * block_length
                if b == 0:
                    start += 5
                end = (b + 1) * block_length
                if start >= end:
                    start = end - 1
                avg_e = np.mean(sample_entropy[i, start:end])
                block_avgs.append(float(avg_e))

            # Calculate Deltas for Fixed
            block_deltas = [0.0]
            for b in range(1, len(block_avgs)):
                delta = abs(block_avgs[b] - block_avgs[b - 1])
                block_deltas.append(float(delta))

            fixed_results.append(
                {"block_avgs": block_avgs, "block_deltas": block_deltas}
            )

        # --- 2. Run Dynamic Method (Will be stored as 'Correct' for Green Color) ---
        _, dyn_block_entropies = dynamic_generate(
            model,
            input_ids,
            tokenizer,
            steps=steps,
            gen_length=gen_length,
            max_block_length=block_length,
            temperature=temperature,
            cfg_scale=cfg_scale,
            mask_id=(
                tokenizer.mask_token_id
                if tokenizer.mask_token_id is not None
                else 126336
            ),
            dynamic=1,  # Enable dynamic
        )

        # Process Dynamic Entropy
        for block_avgs in dyn_block_entropies:
            # Calculate Deltas for Dynamic
            block_deltas = [0.0]
            for b in range(1, len(block_avgs)):
                delta = abs(block_avgs[b] - block_avgs[b - 1])
                block_deltas.append(float(delta))

            dynamic_results.append(
                {"block_avgs": block_avgs, "block_deltas": block_deltas}
            )

    return {"fixed": fixed_results, "dynamic": dynamic_results}


if __name__ == "__main__":
    init_seed(42)
    local_rank = setup_ddp()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--few_shot", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["gsm8k", "math", "countdown", "sudoku"],
        default="gsm8k",
    )
    parser.add_argument("--checkpoint_path", type=str, default="")
    parser.add_argument("--gen_length", type=int, default=128)
    parser.add_argument("--block_length", type=int, default=32)
    parser.add_argument("--diffusion_steps", type=int, default=64)
    parser.add_argument("--output_dir", type=str, default="test/")
    args = parser.parse_args()

    model = AutoModel.from_pretrained(
        args.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to(local_rank)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    if args.checkpoint_path:
        try:
            config_path = os.path.join(args.checkpoint_path, "adapter_config.json")
            with open(config_path, "r") as f:
                config_dict = json.load(f)
            signature = inspect.signature(LoraConfig.__init__)
            valid_params = set(signature.parameters.keys())
            sanitized_config = {
                k: v for k, v in config_dict.items() if k in valid_params
            }
            config = LoraConfig(**sanitized_config)
            model = PeftModel.from_pretrained(
                model, args.checkpoint_path, config=config, torch_dtype=torch.bfloat16
            ).to(local_rank)
        except Exception:
            model = PeftModel.from_pretrained(
                model, args.checkpoint_path, torch_dtype=torch.bfloat16
            ).to(local_rank)

        if dist.get_world_size() > 1:
            dist.barrier()
            for param in model.parameters():
                dist.broadcast(param.data, src=0)

    num_evals = {"gsm8k": 500, "math": 500, "countdown": 256, "sudoku": 256}
    dataset = DATASET_MAP[args.dataset](
        tokenizer,
        subsample=num_evals[args.dataset],
        num_examples=args.few_shot,
        add_reasoning=True,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=CustomDistributedSampler(dataset, shuffle=False),
        collate_fn=dataset.collate_fn,
    )

    if dist.get_rank() == 0:
        print(f"Starting comparison evaluation on {args.dataset}...")

    local_data = evaluate_and_collect_stats(
        model,
        tokenizer,
        dataloader,
        gen_length=args.gen_length,
        block_length=args.block_length,
        steps=args.diffusion_steps,
    )

    gathered_data = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered_data, local_data)

    if dist.get_rank() == 0:
        all_fixed = []
        all_dynamic = []
        for rank_data in gathered_data:
            all_fixed.extend(rank_data["fixed"])
            all_dynamic.extend(rank_data["dynamic"])

        # 1. Map Dynamic to "Correct" buckets
        correct_avgs = [res["block_avgs"] for res in all_dynamic]
        correct_deltas = [res["block_deltas"] for res in all_dynamic]

        # 2. Map Fixed to "Incorrect" buckets
        incorrect_avgs = [res["block_avgs"] for res in all_fixed]
        incorrect_deltas = [res["block_deltas"] for res in all_fixed]

        print(
            f"Total Samples: {len(all_fixed)} Fixed (Red) | {len(all_dynamic)} Dynamic (Green)"
        )

        def get_means_stds_padded(data_list, max_len=None):
            if not data_list:
                return np.array([]), np.array([])
            if max_len is None:
                max_len = max(len(x) for x in data_list)
            arr = np.full((len(data_list), max_len), np.nan)
            for i, row in enumerate(data_list):
                length = min(len(row), max_len)
                arr[i, :length] = row[:length]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                mu = np.nanmean(arr, axis=0)
                sigma = np.nanstd(arr, axis=0)
            return mu, sigma

        num_blocks = args.gen_length // args.block_length

        # Calculate Mean and STD for Avgs (Using padded version to handle dynamic lengths)
        mean_cor_avg, std_cor_avg = get_means_stds_padded(correct_avgs, num_blocks)
        mean_inc_avg, std_inc_avg = get_means_stds_padded(incorrect_avgs, num_blocks)

        # Calculate Mean and STD for Deltas
        mean_cor_delta, std_cor_delta = get_means_stds_padded(
            correct_deltas, num_blocks
        )
        mean_inc_delta, std_inc_delta = get_means_stds_padded(
            incorrect_deltas, num_blocks
        )

        block_indices = np.arange(1, num_blocks + 1)
        # Pad dynamic to match x-axis if needed
        if len(mean_cor_avg) < len(block_indices):
            pad = len(block_indices) - len(mean_cor_avg)
            mean_cor_avg = np.pad(mean_cor_avg, (0, pad), constant_values=np.nan)
            std_cor_avg = np.pad(std_cor_avg, (0, pad), constant_values=np.nan)

        block_indices_delta = np.arange(1, len(mean_cor_delta) + 1)  # Simplified logic

        # Clean up deltas (skip first index which is 0)
        mean_cor_delta = (
            mean_cor_delta[1:] if len(mean_cor_delta) > 1 else mean_cor_delta
        )
        std_cor_delta = std_cor_delta[1:] if len(std_cor_delta) > 1 else std_cor_delta
        mean_inc_delta = (
            mean_inc_delta[1:] if len(mean_inc_delta) > 1 else mean_inc_delta
        )
        std_inc_delta = std_inc_delta[1:] if len(std_inc_delta) > 1 else std_inc_delta

        # Save JSON (Original Structure)
        os.makedirs(args.output_dir, exist_ok=True)
        data_save_path = os.path.join(
            args.output_dir, f"{args.dataset}_block_{args.block_length}_entropy.json"
        )
        save_data = {
            "metadata": {
                "dataset": args.dataset,
                "block_length": args.block_length,
                "gen_length": args.gen_length,
                "diffusion_steps": args.diffusion_steps,
                "total_samples": len(all_fixed),
                "correct_count": len(correct_avgs),  # Semantically 'Dynamic' count
                "incorrect_count": len(incorrect_avgs),  # Semantically 'Fixed' count
            },
            "plot_stats": {
                "block_indices": block_indices.tolist(),
                "block_indices_delta": block_indices_delta.tolist(),
                "avg_entropy": {
                    "correct_mean": mean_cor_avg.tolist(),
                    "correct_std": std_cor_avg.tolist(),
                    "incorrect_mean": mean_inc_avg.tolist(),
                    "incorrect_std": std_inc_avg.tolist(),
                },
                "entropy_delta": {
                    "correct_mean": mean_cor_delta.tolist(),
                    "correct_std": std_cor_delta.tolist(),
                    "incorrect_mean": mean_inc_delta.tolist(),
                    "incorrect_std": std_inc_delta.tolist(),
                },
            },
            "raw_data": {
                "correct_avgs": correct_avgs,
                "incorrect_avgs": incorrect_avgs,
                "correct_deltas": correct_deltas,
                "incorrect_deltas": incorrect_deltas,
            },
        }

        with open(data_save_path, "w") as f:
            json.dump(save_data, f, indent=4)

        print(f"Data saved to {data_save_path}")

        plt.rcParams.update(
            {
                "font.size": 36,
                "font.weight": "bold",
                "axes.titlesize": 36,
                "axes.labelsize": 36,
                "xtick.labelsize": 36,
                "ytick.labelsize": 36,
                "legend.fontsize": 36,
                "lines.linewidth": 2.5,
                "lines.markersize": 8,
            }
        )

        # 1. Generate separate X-indices for each line
        indices_dyn = np.arange(1, len(mean_cor_avg) + 1)
        indices_stat = np.arange(1, len(mean_inc_avg) + 1)

        # Determine figure width based on the longer sequence
        max_blocks = max(len(indices_dyn), len(indices_stat))
        fig_width = max(10, max_blocks * 0.6)

        plt.figure(figsize=(fig_width, 6))

        # 2. Plot Dynamic Line (Green) using its own indices
        plt.plot(
            indices_dyn,
            mean_cor_avg,
            label=f"Dynamic Block",
            color="green",
            marker="o",
        )
        plt.fill_between(
            indices_dyn,
            mean_cor_avg - std_cor_avg,
            mean_cor_avg + std_cor_avg,
            color="green",
            alpha=0.15,
        )

        # 3. Plot Static Line (Red) using its own indices
        plt.plot(
            indices_stat,
            mean_inc_avg,
            label=f"Static Block",
            color="red",
            marker="x",
        )
        plt.fill_between(
            indices_stat,
            mean_inc_avg - std_inc_avg,
            mean_inc_avg + std_inc_avg,
            color="red",
            alpha=0.15,
        )

        # 4. Set X-ticks based on the longer sequence
        if len(indices_dyn) > len(indices_stat):
            plt.xticks(indices_dyn, rotation=0)
        else:
            plt.xticks(indices_stat, rotation=0)

        plt.xlabel("Block ID")
        plt.ylabel("Block Entropy")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)

        plt.savefig(
            os.path.join(
                args.output_dir,
                f"{args.dataset}_block_{args.block_length}_avg_entropy.pdf",
            ),
            bbox_inches="tight",
        )
        plt.close()

        print(f"Plots saved to {args.output_dir}")

    cleanup_ddp()
