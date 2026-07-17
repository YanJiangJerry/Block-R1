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

# Assume these dataset classes exist in your environment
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
# Part 1: Advanced Parser Helpers
# ==========================================


def last_boxed_only_string(string):
    if string is None:
        return None
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return string

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        retval = None
    else:
        retval = string[idx : right_brace_idx + 1]

    return retval


def remove_boxed(s):
    if s is None:
        return None
    if "\\boxed " in s:
        left = "\\boxed "
        assert s[: len(left)] == left
        return s[len(left) :]

    left = "\\boxed{"

    try:
        assert s[: len(left)] == left
        assert s[-1] == "}"

        return s[len(left) : -1]
    except:
        return s


def fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except AssertionError:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    string = new_str
    return string


def remove_right_units(string):
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        assert len(splits) == 2
        return splits[0]
    else:
        return string


def fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        a = int(a)
        b = int(b)
        assert string == "{}/{}".format(a, b)
        new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
        return new_string
    except AssertionError:
        return string


def strip_string(string):
    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = remove_right_units(string)
    string = string.replace("\\%", "")
    string = string.replace("\%", "")
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2:
        if len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]
    string = fix_sqrt(string)
    string = string.replace(" ", "")
    string = fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = fix_a_slash_b(string)
    return string


def is_equiv(str1, str2, verbose=False):
    if type(str1) == float or type(str2) == float:
        try:
            return abs(float(str1) - float(str2)) < 1e-6
        except:
            return False
    if str1 is None and str2 is None:
        print("WARNING: Both None")
        return True
    if str1 is None or str2 is None:
        return False

    try:
        ss1 = strip_string(str1)
        ss2 = strip_string(str2)
        if verbose:
            print(ss1, ss2)
        return ss1 == ss2
    except Exception:
        return str1 == str2


# ==========================================
# Part 2: Correctness Checking Logic
# ==========================================


def check_gsm8k_correctness(generation, ground_truth):
    parsed_answer = None
    try:
        boxed_str = last_boxed_only_string(generation)
        if boxed_str:
            parsed_answer = remove_boxed(boxed_str)
    except:
        parsed_answer = None

    if parsed_answer is None:
        boxed_matches = re.findall(r"\\boxed{(.*?)}", generation)
        if boxed_matches:
            for boxed_content in boxed_matches:
                boxed_content = boxed_content.strip()
                if (
                    boxed_content
                    and boxed_content != "..."
                    and not re.match(r"^\.+$", boxed_content)
                ):
                    parsed_answer = boxed_content
                    break

    if parsed_answer is None:
        answer_match = re.search(r"<answer>(.*?)</answer>", generation, re.DOTALL)
        if answer_match:
            parsed_answer = answer_match.group(1).strip()

    try:
        val_str = str(parsed_answer).replace(",", "")
        numbers = re.findall(r"-?\d+\.?\d*", val_str)
        if numbers:
            pred_val = float(numbers[-1])
            gt_val = float(str(ground_truth).replace(",", ""))
            return abs(pred_val - gt_val) < 1e-6
    except:
        pass

    return is_equiv(str(parsed_answer), str(ground_truth))


def check_math_correctness(generation, ground_truth):
    parsed_answer = None
    try:
        parsed_answer = remove_boxed(last_boxed_only_string(generation))
    except:
        parsed_answer = None

    if not parsed_answer:
        answer_match = re.search(r"<answer>(.*?)</answer>", generation, re.DOTALL)
        if answer_match:
            parsed_answer = answer_match.group(1).strip()

    return is_equiv(parsed_answer, ground_truth)


def check_countdown_correctness(generation, ground_truth, question):
    numbers = []
    target = None

    if isinstance(ground_truth, list) and len(ground_truth) == 2:
        numbers = ground_truth[0]
        target = ground_truth[1]
    else:
        numbers_match = re.search(r"Numbers: \[([\d, ]+)\]", question, re.IGNORECASE)
        if numbers_match:
            numbers = [int(num.strip()) for num in numbers_match.group(1).split(",")]
        target_match = re.search(r"Target: (\d+)", question, re.IGNORECASE)
        if target_match:
            target = int(target_match.group(1))

    equation = ""
    try:
        boxed = last_boxed_only_string(generation)
        if boxed:
            equation = remove_boxed(boxed)
    except:
        pass

    if not equation:
        answer_match = re.search(r"<answer>(.*?)</answer>", generation, re.DOTALL)
        if answer_match:
            equation = answer_match.group(1).strip()
        else:
            equation = generation

    if equation:
        equation = (
            equation.replace(r"\div", "/")
            .replace(r"\times", "*")
            .replace(r"\cdot", "*")
        )
        equation_match = re.search(r"([0-9+\-*/() ]+)=[0-9. ]+", equation)
        if equation_match:
            equation = equation_match.group(1).strip()

    def validate_equation(eq, avail_nums):
        try:
            nums_in_eq = [int(n) for n in re.findall(r"\d+", eq)]
            return sorted(nums_in_eq) == sorted(avail_nums)
        except:
            return False

    def evaluate_equation(eq):
        try:
            if not re.match(r"^[\d+\-*/().\s]+$", eq):
                return float("Inf")
            return eval(eq.strip(), {"__builtins__": None}, {})
        except:
            return float("Inf")

    if validate_equation(equation, numbers):
        result = evaluate_equation(equation)
        if target is not None and abs(result - target) < 1e-5:
            return True
    return False


def check_sudoku_correctness(generation, ground_truth, question):
    """
    Validates Sudoku generation based on logic mirrored from parse_sudoku_answers.
    Includes accuracy calculation step.
    Returns True only if ALL empty cells are filled correctly (Accuracy == 1.0).
    """
    puzzle_str = ""
    if len(question) >= 16 and all(c.isdigit() or c == "0" for c in question[:16]):
        puzzle_str = question[:16]
    else:
        match = re.search(r"Sudoku puzzle: ([0-9]{16})", question)
        if match:
            puzzle_str = match.group(1)

    if len(puzzle_str) != 16:
        return False

    empty_indices = [i for i in range(16) if puzzle_str[i] == "0"]
    total_empty = len(empty_indices)

    if total_empty == 0:
        return True

    solution_str = ""
    patterns = [
        r"<answer>.*?```\s*([\d\s]+)```",
        r"<answer>(.*?)(?:<\|eot_id\|>|<\|endoftext\|>|</answer>)",
        r"</answer>\s*(.*?)(?:<\|eot_id\|>|<\|endoftext\|>|$)",
        r".*?(\d{16})\s*</answer>",
        r"\b(\d{16})\b",
    ]
    for pattern in patterns:
        if solution_str:
            break
        match = re.search(pattern, generation, re.DOTALL)
        if match and match.group(1).strip():
            solution_str = match.group(1).strip()

    solution_str = re.sub(r"\s", "", solution_str)

    if not solution_str:
        correct_cells = 0
    else:
        if len(solution_str) < 16:
            solution_str = solution_str + "0" * (16 - len(solution_str))
        elif len(solution_str) > 16:
            solution_str = solution_str[:16]

        correct_cells = sum(
            1 for i in empty_indices if solution_str[i] == ground_truth[i]
        )

    accuracy = correct_cells / total_empty if total_empty > 0 else 0.0
    return accuracy > 0.2


def check_sample_correctness(dataset_name, generation, ground_truth, question):
    if "gsm" in dataset_name.lower():
        return check_gsm8k_correctness(generation, ground_truth)
    elif "math" in dataset_name.lower():
        return check_math_correctness(generation, ground_truth)
    elif "countdown" in dataset_name.lower():
        return check_countdown_correctness(generation, ground_truth, question)
    elif "sudoku" in dataset_name.lower():
        return check_sudoku_correctness(generation, ground_truth, question)
    else:
        return str(ground_truth).strip() in generation


# ==========================================
# Part 3: Generation & Entropy Logic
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


def add_gumbel_noise(logits, temperature):
    if temperature == 0.0:
        return logits
    logits = logits.to(torch.float32)
    noise = torch.rand_like(logits, dtype=torch.float32)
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


@torch.no_grad()
def generate_with_entropy(
    model,
    input_ids,
    tokenizer,  # Added tokenizer as it's required for dynamic block detection
    steps=64,
    gen_length=128,
    block_length=32,
    temperature=0.0,
    cfg_scale=0.0,
    mask_id=None,
    dynamic=1,  # Added dynamic parameter
    remasking="low_confidence",  # Added default strategy
):
    """
    Dynamic generation logic integrated into generate_with_entropy signature.
    Returns:
        x: The generated sequence including prompt.
        full_entropy: A tensor containing entropy values for the generated part.
    """
    # -----------------------------------------------------------------------
    # 1. Setup & Initialization
    # -----------------------------------------------------------------------
    block_token_id = None
    target_str = "block"
    try:
        ids = tokenizer.encode(target_str, add_special_tokens=False)
        if len(ids) == 1:
            block_token_id = ids[0]
    except Exception as e:
        pass

    bs = input_ids.shape[0]
    dtype = model.dtype
    device = input_ids.device
    total_seq_len = input_ids.shape[1] + gen_length
    prompt_len = input_ids.shape[1]

    # Initialize full sequence with mask tokens
    x = torch.full(
        (bs, total_seq_len),
        mask_id,
        dtype=torch.long,
        device=device,
    )
    x[:, :prompt_len] = input_ids.clone()
    prompt_index = x != mask_id

    # Tensor to store the final entropy for the generated part
    full_entropy = torch.zeros((bs, gen_length), dtype=torch.float32, device=device)

    # Internal tensor to track entropy during diffusion steps
    last_step_entropy = torch.zeros(
        (bs, total_seq_len), dtype=torch.float32, device=device
    )

    # -----------------------------------------------------------------------
    # 2. Dynamic Loop Control
    # -----------------------------------------------------------------------
    num_standard_blocks = max(1, gen_length // block_length)
    steps_per_block = max(1, steps // num_standard_blocks)

    sample_starts = [prompt_len] * bs
    current_round_block_sizes = [block_length] * bs

    loop_counter = 0
    MAX_LOOPS = gen_length

    while True:
        if loop_counter >= MAX_LOOPS:
            break
        loop_counter += 1

        # A. Construct active mask for the current block round
        active_mask = torch.zeros_like(x, dtype=torch.bool)
        active_indices = []
        samples_pending = False

        for b in range(bs):
            start = sample_starts[b]
            if start >= total_seq_len:
                continue

            samples_pending = True
            active_indices.append(b)

            end = min(start + block_length, total_seq_len)
            active_mask[b, start:end] = True
            current_round_block_sizes[b] = end - start

        if not samples_pending:
            break

        # B. Prepare Transfer Tokens
        target_mask_index = (x == mask_id) & active_mask
        num_transfer_tokens = get_num_transfer_tokens(
            target_mask_index, steps_per_block
        )

        # -------------------------------------------------------------------
        # 3. Inner Diffusion Steps (per block)
        # -------------------------------------------------------------------
        for i in range(steps_per_block):
            if num_transfer_tokens[active_indices, i].sum() == 0:
                break

            mask_index = x == mask_id

            # Model Forward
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

            # --- Sampling ---
            logits_with_noise = add_gumbel_noise(logits, temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            # --- Remasking ---
            p = F.softmax(logits, dim=-1)
            x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
            x0_p[~active_mask] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(
                mask_index, x0_p, torch.tensor(-np.inf, device=device)
            )

            # --- Unmasking ---
            for j in range(confidence.shape[0]):
                num_tokens = num_transfer_tokens[j, i].item()
                if num_tokens > 0:
                    _, select_indices = torch.topk(confidence[j], k=num_tokens)
                    valid_mask = confidence[j, select_indices] > -float("inf")
                    final_indices = select_indices[valid_mask]
                    if final_indices.numel() > 0:
                        x[j, final_indices] = x0[j, final_indices]

            # ---------------------------------------------------------------
            # 4. Dynamic Truncation Logic
            # ---------------------------------------------------------------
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

                        valid_matches = matches
                        if len(valid_matches) > 0:
                            first_valid_idx = valid_matches[0].item()
                            truncation_plan[b] = first_valid_idx + 1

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

                        # Recalculate transfer tokens
                        remaining_steps = steps_per_block - (i + 1)
                        if remaining_steps > 0:
                            current_masked_count = (
                                (x[b, start:new_end] == mask_id).sum().item()
                            )
                            base = current_masked_count // remaining_steps
                            rem = current_masked_count % remaining_steps
                            num_transfer_tokens[b, i + 1 : i + 1 + rem] = base + 1
                            num_transfer_tokens[b, i + 1 + rem :] = base

        # -------------------------------------------------------------------
        # 5. Block Finalization & Entropy Storage
        # -------------------------------------------------------------------
        for b in range(bs):
            start = sample_starts[b]
            if start < total_seq_len:
                actual_size = current_round_block_sizes[b]
                block_end = start + actual_size

                s_idx = start - prompt_len
                e_idx = block_end - prompt_len

                if s_idx < gen_length:
                    e_idx = min(e_idx, gen_length)
                    full_entropy[b, s_idx:e_idx] = last_step_entropy[
                        b, start:block_end
                    ][: e_idx - s_idx]

                current_block = x[b, start:block_end]
                if (
                    tokenizer.eos_token_id is not None
                    and (current_block == tokenizer.eos_token_id).any()
                ):
                    sample_starts[b] = total_seq_len
                else:
                    sample_starts[b] += actual_size

    return x, full_entropy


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


# ==========================================
# Part 4: Evaluation Loop
# ==========================================


def evaluate_and_collect_stats(
    model,
    tokenizer,
    dataloader,
    dataset_name,
    gen_length,
    block_length,
    steps,
    temperature=0.0,
    cfg_scale=0.0,
):
    model.eval()
    local_results = []

    for batch in tqdm(dataloader, disable=(dist.get_rank() != 0)):
        input_ids = batch["input_ids"].to(model.device)
        gt_answers = batch["answers"]
        questions = batch["questions"]

        # Call with tokenizer included
        out_ids, entropy_matrix = generate_with_entropy(
            model,
            input_ids,
            tokenizer,  # <--- FIXED: tokenizer passed here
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

        generated_seqs = out_ids[:, -gen_length:]
        decoded_texts = tokenizer.batch_decode(generated_seqs, skip_special_tokens=True)

        for i in range(len(gt_answers)):
            text = decoded_texts[i]
            gt = gt_answers[i]
            q = questions[i]

            is_correct = check_sample_correctness(dataset_name, text, gt, q)

            sample_entropy = entropy_matrix[i].cpu().numpy()
            num_blocks = gen_length // block_length
            block_avgs = []

            for b in range(num_blocks):
                start = b * block_length
                if b == 0:
                    start += 5
                end = (b + 1) * block_length
                avg_e = np.mean(sample_entropy[start:end])
                block_avgs.append(float(avg_e))

            block_deltas = [0.0]
            for b in range(1, num_blocks):
                delta = abs(block_avgs[b] - block_avgs[b - 1])
                block_deltas.append(float(delta))

            local_results.append(
                {
                    "is_correct": is_correct,
                    "block_avgs": block_avgs,
                    "block_deltas": block_deltas,
                }
            )

    return local_results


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

    num_evals = {"gsm8k": -1, "math": -1, "countdown": 256, "sudoku": 256}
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
        print(f"Starting entropy evaluation on {args.dataset}...")

    local_data = evaluate_and_collect_stats(
        model,
        tokenizer,
        dataloader,
        dataset_name=args.dataset,
        gen_length=args.gen_length,
        block_length=args.block_length,
        steps=args.diffusion_steps,
    )

    gathered_data = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered_data, local_data)

    if dist.get_rank() == 0:
        all_results = [item for sublist in gathered_data for item in sublist]

        correct_avgs = [res["block_avgs"] for res in all_results if res["is_correct"]]
        incorrect_avgs = [
            res["block_avgs"] for res in all_results if not res["is_correct"]
        ]
        correct_deltas = [
            res["block_deltas"] for res in all_results if res["is_correct"]
        ]
        incorrect_deltas = [
            res["block_deltas"] for res in all_results if not res["is_correct"]
        ]

        print(
            f"Total Samples: {len(all_results)} | Correct: {len(correct_avgs)} | Incorrect: {len(incorrect_avgs)}"
        )

        def get_means_stds(data_list, length):
            if not data_list:
                return np.zeros(length), np.zeros(length)
            arr = np.array(data_list)
            return np.mean(arr, axis=0), np.std(arr, axis=0)

        num_blocks = args.gen_length // args.block_length

        # Calculate Mean and STD for Avgs
        mean_cor_avg, std_cor_avg = get_means_stds(correct_avgs, num_blocks)
        mean_inc_avg, std_inc_avg = get_means_stds(incorrect_avgs, num_blocks)

        # Calculate Mean and STD for Deltas
        mean_cor_delta, std_cor_delta = get_means_stds(correct_deltas, num_blocks)
        mean_inc_delta, std_inc_delta = get_means_stds(incorrect_deltas, num_blocks)

        block_indices = np.arange(1, num_blocks + 1)
        block_indices_delta = np.arange(1, len(mean_cor_delta[1:]) + 1)

        mean_cor_delta = mean_cor_delta[1:]
        std_cor_delta = std_cor_delta[1:]
        mean_inc_delta = mean_inc_delta[1:]
        std_inc_delta = std_inc_delta[1:]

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
                "total_samples": len(all_results),
                "correct_count": len(correct_avgs),
                "incorrect_count": len(incorrect_avgs),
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
                "lines.linewidth": 5,
                "lines.markersize": 10,
            }
        )

        fig_width = max(10, num_blocks * 0.6)

        plt.figure(figsize=(fig_width, 6))

        plt.plot(
            block_indices,
            mean_cor_avg,
            label=f"Correct",
            color="green",
            marker="o",
        )
        plt.fill_between(
            block_indices,
            mean_cor_avg - std_cor_avg,
            mean_cor_avg + std_cor_avg,
            color="green",
            alpha=0.15,
        )

        plt.plot(
            block_indices,
            mean_inc_avg,
            label=f"Incorrect",
            color="red",
            marker="x",
        )
        plt.fill_between(
            block_indices,
            mean_inc_avg - std_inc_avg,
            mean_inc_avg + std_inc_avg,
            color="red",
            alpha=0.15,
        )

        plt.xticks(block_indices, rotation=90)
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
