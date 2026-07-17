# python rl/eval/visualisation.py

import warnings

# Ignore warnings for cleaner output
warnings.simplefilter("ignore")
warnings.filterwarnings("ignore")

import argparse
import json
import math
import os
import random
import time
import inspect

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel, PeftConfig, LoraConfig

# ==========================================
# Section 1: Helper Functions & DDP Setup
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


def compute_entropy(logits):
    # PyTorch log_softmax uses natural logarithm (ln), so units are nats.
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)
    return entropy


# ==========================================
# Section 2: Generation Function with Tracking
# ==========================================


@torch.no_grad()
def generate_and_track_entropy(
    model,
    prompt,
    tokenizer,
    steps=64,
    gen_length=128,
    block_length=32,
    temperature=0.0,
    cfg_scale=0.0,
    remasking="low_confidence",
    mask_id=None,
):
    # Auto-detect mask_id from tokenizer or model config if not provided
    if mask_id is None:
        if hasattr(tokenizer, "mask_token_id") and tokenizer.mask_token_id is not None:
            mask_id = tokenizer.mask_token_id
        elif hasattr(model, "config") and hasattr(model.config, "mask_token_id"):
            mask_id = model.config.mask_token_id
        else:
            mask_id = 126336

    entropy_trace = []

    with torch.autocast(device_type="cuda"):
        x = torch.full(
            (prompt.shape[0], prompt.shape[1] + gen_length),
            mask_id,
            dtype=torch.long,
            device=prompt.device,
        )
        x[:, : prompt.shape[1]] = prompt.clone()
        prompt_index = x != mask_id

        assert gen_length % block_length == 0
        num_blocks = gen_length // block_length
        steps_per_block = max(1, steps // num_blocks)

        for num_block in tqdm(
            range(num_blocks), disable=(dist.get_rank() != 0), desc="Generating Blocks"
        ):
            start_idx = prompt.shape[1] + num_block * block_length
            end_idx = prompt.shape[1] + (num_block + 1) * block_length

            block_mask_index = x[:, start_idx:end_idx] == mask_id
            num_transfer_tokens = get_num_transfer_tokens(
                block_mask_index, steps_per_block
            )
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

                if remasking == "low_confidence":
                    p = F.softmax(logits, dim=-1)
                    x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
                elif remasking == "random":
                    x0_p = torch.rand(x0.shape, device=x0.device)
                else:
                    raise NotImplementedError(remasking)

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
                block_entropy = compute_entropy(final_block_logits)
                entropy_trace.append(block_entropy)

    full_entropy = torch.cat(entropy_trace, dim=1)
    return x, full_entropy


# ==========================================
# Section 3: Visualization Function on Axes
# ==========================================


# def visualize_entropy_on_ax(ax, tokens, entropy, title_prefix=""):
#     """
#     Visualize entropy on a specific matplotlib axes object.

#     Key Features:
#     1. Y-axis is strictly limited to [0, 1] to focus on low-entropy details.
#     2. If a token's entropy > 1.0, the X-axis label (the token itself)
#        turns BOLD and RED.
#     3. Uses large fonts and wide spacing for readability.
#     """
#     # Clean up tokens for display
#     display_tokens = [t.replace("Ġ", "").replace("\n", "\\n") for t in tokens]
#     n_tokens = len(display_tokens)
#     x_indices = range(n_tokens)

#     # --- 1. Base Plot ---
#     # Plotting the blue line.
#     # High entropy points (>1.0) will go off the top of the chart (clipped).
#     ax.plot(
#         x_indices,
#         entropy,
#         marker="o",
#         markersize=6,
#         linewidth=2.5,
#         color="royalblue",
#         label="Entropy",
#     )

#     # --- 2. Y-Axis Configuration (Zoomed 0-1) ---
#     ax.set_ylim(0, 1)
#     ax.set_ylabel("Entropy (0-1 Zoom)", fontsize=16, fontweight="bold")
#     ax.tick_params(axis="y", labelsize=14)

#     # --- 3. X-Axis Configuration (Wide & Large) ---
#     ax.set_xlabel("Generated Tokens", fontsize=16, fontweight="bold")
#     ax.set_xlim(-0.5, n_tokens - 0.5)

#     # Set tick positions for every token
#     ax.set_xticks(x_indices)

#     # Set initial style for ALL labels (Black, 45-degree rotation, large font)
#     ax.set_xticklabels(
#         display_tokens,
#         rotation=45,
#         ha="right",
#         fontsize=12,
#         color="black",
#         rotation_mode="anchor",
#     )

#     # --- 4. CONDITIONAL HIGHLIGHTING ---
#     # Iterate through the generated label objects and modify specific ones
#     xtick_labels = ax.get_xticklabels()

#     for i, label_obj in enumerate(xtick_labels):
#         if i < len(entropy):
#             val = entropy[i]
#             # If entropy exceeds 1.0, make the label BOLD and RED
#             if val > 1.0:
#                 label_obj.set_color("red")
#                 label_obj.set_fontweight("bold")
#                 # Optional: Increase font size slightly for red tokens
#                 # label_obj.set_fontsize(14)

#     # --- 5. Final Decorations ---
#     # Add grid
#     ax.grid(True, which="both", linestyle="--", linewidth=1.0, alpha=0.5)

#     # Add Title
#     ax.set_title(f"{title_prefix}", fontsize=20, fontweight="bold")


def visualize_entropy_on_ax(ax, tokens, entropy, title_prefix="", block_length=32):
    """
    Visualize entropy with Block boundaries marked.
    """
    # Clean up tokens for display
    display_tokens = [t.replace("Ġ", "").replace("\n", "\\n") for t in tokens]
    n_tokens = len(display_tokens)
    x_indices = range(n_tokens)

    # --- 1. Base Plot ---
    ax.plot(
        x_indices,
        entropy,
        marker="o",
        markersize=6,
        linewidth=2.5,
        color="royalblue",
        label="Entropy",
    )

    # --- 2. Y-Axis Configuration (Zoomed 0-1) ---
    ax.set_ylim(0, 1)
    ax.set_ylabel("Entropy (0-1 Zoom)", fontsize=16, fontweight="bold")
    ax.tick_params(axis="y", labelsize=14)

    # --- 3. X-Axis Configuration ---
    ax.set_xlabel(
        "Generated Tokens (Vertical Lines = Block Boundaries)",
        fontsize=16,
        fontweight="bold",
    )
    ax.set_xlim(-0.5, n_tokens - 0.5)
    ax.set_xticks(x_indices)

    # Set initial style for ALL labels
    ax.set_xticklabels(
        display_tokens,
        rotation=45,
        ha="right",
        fontsize=12,
        color="black",
        rotation_mode="anchor",
    )

    # --- 4. CONDITIONAL HIGHLIGHTING (Red/Bold for High Entropy) ---
    xtick_labels = ax.get_xticklabels()
    for i, label_obj in enumerate(xtick_labels):
        if i < len(entropy):
            val = entropy[i]
            if val > 1.0:
                label_obj.set_color("red")
                label_obj.set_fontweight("bold")

    # =================================================================
    # NEW FEATURE: MARK BLOCK BOUNDARIES
    # =================================================================
    # Calculate how many blocks we have
    num_blocks = (n_tokens + block_length - 1) // block_length

    for b in range(num_blocks):
        # Calculate start and end index for this block
        start_idx = b * block_length
        end_idx = min((b + 1) * block_length, n_tokens)

        # 1. Draw Vertical Line at the end of the block (Separater)
        # We draw it at end_idx - 0.5 (between the last token of current block and first of next)
        if end_idx < n_tokens:
            ax.axvline(
                x=end_idx - 0.5, color="grey", linestyle="--", linewidth=2.0, alpha=0.7
            )

        # 2. Add Block Label text (e.g., "Block 1", "Block 2")
        # Place it in the middle of the block, slightly above the top of the plot
        # Since Y-axis is limited to 1.0, we place text inside at y=0.95 or use transform for absolute positioning
        mid_point = (start_idx + end_idx - 1) / 2.0
        ax.text(
            mid_point,
            0.95,
            f"Block {b+1}",
            ha="center",
            va="top",
            fontsize=14,
            fontweight="bold",
            color="gray",
            alpha=0.6,
            bbox=dict(
                facecolor="white", alpha=0.5, edgecolor="none", pad=2
            ),  # Background for readability
        )

        # 3. (Optional) Alternate background color for blocks to distinguish them visually
        if b % 2 == 1:
            ax.axvspan(start_idx - 0.5, end_idx - 0.5, color="gray", alpha=0.05)

    # --- 5. Final Decorations ---
    ax.grid(
        True, which="both", linestyle="--", linewidth=1.0, alpha=0.3
    )  # Lighter grid
    # ax.set_title(f"{title_prefix}", fontsize=20, fontweight="bold")


# ==========================================
# Section 4: Main Execution Block
# ==========================================

# Define the list of prompts
TEST_PROMPTS = [
    """<|startoftext|><|start_header_id|>user<|end_header_id|>
Karen is paddling her canoe up a river against the current. On a still pond, Karen can paddle 10 miles per hour. The river flows in the opposite direction at 4 miles per hour. If the river is 12 miles long, how many hours will it take Karen to paddle up it?
Let's think step by step and output the final answer within \boxed{}.
<|eot_id|><|start_header_id|>assistant<|end_header_id|>""",
    """<|startoftext|><|start_header_id|>user<|end_header_id|>
Jaydee can type 38 words in a minute. How many hours will he take to finish typing a research paper with 4560 words?
Let's think step by step and output the final answer within \boxed{}.<|eot_id|><|start_header_id|>assistant<|end_header_id|>""",
    """<|startoftext|><|start_header_id|>user<|end_header_id|>
The median of the set $\{n, n + 5, n + 6, n + 9, n + 15\}$ is 9. What is the mean?
Let's think step by step and output the final answer within \boxed{}.<|eot_id|><|start_header_id|>assistant<|end_header_id|>""",
    """<|startoftext|><|start_header_id|>user<|end_header_id|>
If $a>0$ and $b>0,$ a new operation $\nabla$ is defined as follows: $$a \nabla b = \dfrac{a + b}{1 + ab}.$$For example, $$3 \nabla 6 = \frac{3 + 6}{1 + 3 \times 6} = \frac{9}{19}.$$Calculate $2 \nabla 5.$
Let's think step by step and output the final answer within \boxed{}.<|eot_id|><|start_header_id|>assistant<|end_header_id|>""",
]

# Incorrect_PROMPTS = [
#     """<|startoftext|><|start_header_id|>user<|end_header_id|>
# William is taking the 25-question, multiple choice American Mathematics Competition. Each question has five answer choices. William guesses random answers for the last four questions. What is the probability that he will get at least one of these final four questions right?
# Let's think step by step and output the final answer within \boxed{}.<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""
# ]
# We find the probability that William misses the last four questions, and subtract from 1. The probability of William missing a question is $\frac{4}{5}$, so the probability that he misses all four is $\left(\frac{4}{5}\right)^4 = \frac{256}{625}$. The probability that he gets at least one right is $1-\frac{256}{625} =\boxed{\frac{369}{625}}$.

if __name__ == "__main__":
    init_seed(42)
    local_rank = setup_ddp()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="checkpoints/wll_NP_gsm8k/checkpoint-5000",
    )
    parser.add_argument("--gen_length", type=int, default=256)
    parser.add_argument("--block_length", type=int, default=128)
    parser.add_argument("--diffusion_steps", type=int, default=128)

    args = parser.parse_args()

    # --- Model Loading ---
    print(f"Loading model from {args.model_path}...")
    model = AutoModel.from_pretrained(
        args.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to(local_rank)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    if args.checkpoint_path:
        try:
            print(f"Attempting to load LoRA from {args.checkpoint_path}...")
            config_path = os.path.join(args.checkpoint_path, "adapter_config.json")
            with open(config_path, "r") as f:
                config_dict = json.load(f)

            signature = inspect.signature(LoraConfig.__init__)
            valid_params = set(signature.parameters.keys())
            sanitized_config_dict = {
                k: v for k, v in config_dict.items() if k in valid_params
            }
            config = LoraConfig(**sanitized_config_dict)
            model = PeftModel.from_pretrained(
                model, args.checkpoint_path, config=config, torch_dtype=torch.bfloat16
            ).to(local_rank)
        except Exception as e:
            print(f"Rank {local_rank}: Auto-fix failed ({e}), trying standard load...")
            model = PeftModel.from_pretrained(
                model, args.checkpoint_path, torch_dtype=torch.bfloat16
            ).to(local_rank)

        if dist.get_world_size() > 1:
            dist.barrier()
            for param in model.parameters():
                dist.broadcast(param.data, src=0)

    # --- Main Loop for 4 Prompts ---
    if dist.get_rank() == 0:
        model.eval()

        # =================================================================
        # FIGURE SIZE CALCULATION (Super Wide Mode)
        # =================================================================
        # 0.6 inches per token to ensure massive spacing.
        # Max(30, ...) ensures that even short sequences get a wide enough plot.
        tokens_per_row = args.gen_length
        estimated_width = max(30, tokens_per_row * 0.6)

        print(f"Set figure width to {estimated_width:.1f} inches for spacing.")

        # Height = 20 to accommodate large labels and 2 rows of plots
        fig, axes = plt.subplots(2, 2, figsize=(estimated_width, 20))
        axes = axes.flatten()

        for i, prompt in enumerate(TEST_PROMPTS):
            print(f"\n[Experiment {i+1}/4] Running generation...")
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

            out_ids, entropy_tensor = generate_and_track_entropy(
                model,
                inputs.input_ids,
                tokenizer,
                steps=args.diffusion_steps,
                gen_length=args.gen_length,
                block_length=args.block_length,
            )

            gen_ids = out_ids[0, inputs.input_ids.shape[1] :]
            gen_entropy = entropy_tensor[0].cpu().float().numpy()

            tokens = []
            for idx in gen_ids:
                t = tokenizer.decode([idx], skip_special_tokens=False)
                tokens.append(t)

            # Visualize on the corresponding subplot axis
            visualize_entropy_on_ax(
                axes[i],
                tokens,
                gen_entropy,
                title_prefix=f"Q{i+1}",
                block_length=args.block_length,
            )

            print(f"[Generated Text Q{i+1}]:")
            print("".join(tokens))
            print("-" * 50)

        # Final plot adjustments
        plt.tight_layout()
        save_path = "data/visualisation/entropy_block128.pdf"

        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # Use bbox_inches='tight' to prevent cutting off large labels
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"\n[Success] 4-Panel Wide-Proof plot saved to {save_path}")

    cleanup_ddp()
