"""Block-aligned prompt packing for LLaDA2 rollouts."""
from __future__ import annotations

import torch


def pack_block_aligned_prompts(prompts, block_length, mask_id):
    """Batch different lengths using whole-block, attention-masked left pads."""
    device = prompts[0].device
    lengths = torch.tensor([p.numel() for p in prompts], device=device)
    blocks = lengths // int(block_length)
    padding = (blocks.max() - blocks) * int(block_length)
    ends = lengths + padding
    packed = torch.full(
        (len(prompts), int(ends.max())),
        int(mask_id),
        dtype=prompts[0].dtype,
        device=device,
    )
    for row, (prompt, pad) in enumerate(zip(prompts, padding.tolist())):
        packed[row, :pad] = 0
        packed[row, pad : pad + prompt.numel()] = prompt
    return packed, ends, padding
