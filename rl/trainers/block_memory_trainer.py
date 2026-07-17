"""
Block-Memory: adaptive block size via an external learnable memory bank (prototype retrieval).

Formerly named Block-GRPO. Use trainer_type ``block_memory_<base_algo>``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from rl.trainers.cross_domain_generate import compute_prompt_embedding
from rl.trainers.train_utils import register_deepspeed_scheduler_fix


@dataclass(frozen=True)
class BlockMemorySelection:
    block_sizes: List[int]
    action_ids: torch.Tensor
    old_logp_z: torch.Tensor


class BlockMemoryBank(nn.Module):
    def __init__(self, block_sizes: List[int], dim: int):
        super().__init__()
        if not block_sizes:
            raise ValueError("BlockMemoryBank requires non-empty block_sizes.")
        self.block_sizes = [int(b) for b in block_sizes]
        self.dim = int(dim)
        self.emb = nn.Parameter(torch.empty(len(self.block_sizes), self.dim))
        nn.init.normal_(self.emb, mean=0.0, std=0.02)

    @property
    def num_actions(self) -> int:
        return int(self.emb.shape[0])

    def scores(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.emb.t()

    def state_dict_json(self) -> Dict:
        return {
            "kind": "block_memory_bank",
            "block_sizes": list(self.block_sizes),
            "dim": int(self.dim),
            "emb": self.emb.detach().float().cpu().tolist(),
        }

    @staticmethod
    def from_json(d: Dict) -> "BlockMemoryBank":
        kind = d.get("kind", "block_grpo_memory_bank")
        block_sizes = [int(x) for x in d["block_sizes"]]
        dim = int(d["dim"])
        bank = BlockMemoryBank(block_sizes=block_sizes, dim=dim)
        with torch.no_grad():
            bank.emb.copy_(torch.tensor(d["emb"], dtype=torch.float32))
        return bank

    def save_json(self, path: str):
        with open(path, "w") as f:
            json.dump(self.state_dict_json(), f, indent=2)

    @staticmethod
    def load_json(path: str) -> "BlockMemoryBank":
        with open(path, "r") as f:
            d = json.load(f)
        return BlockMemoryBank.from_json(d)


def _gumbel_topk_without_replacement(logits: torch.Tensor, k: int) -> torch.Tensor:
    m = logits.shape[0]
    if k >= m:
        k = m
    u = torch.rand_like(logits)
    g = -torch.log(-torch.log(u.clamp_min(1e-9)).clamp_min(1e-9))
    return torch.topk(logits + g, k=k, dim=0).indices


def _use_block_memory(args) -> bool:
    return bool(getattr(args, "use_block_memory", False))


class BlockMemoryMixin:
    block_memory_bank: Optional[BlockMemoryBank]
    block_memory_optimizer: Optional[torch.optim.Optimizer]

    def _init_block_memory(self):
        self.block_memory_bank = None
        self.block_memory_optimizer = None
        self._bm_last_selection: Optional[BlockMemorySelection] = None
        self._bm_chunk_selection_acc: Optional[List[BlockMemorySelection]] = None
        register_deepspeed_scheduler_fix(self, label="Block-Memory")
        try:
            self._bm_build_bank_if_needed()
        except Exception:
            pass
        if getattr(self, "optimizer", None) is not None:
            self._create_block_memory_optimizer()

    def _bm_cfg(self, name: str, default=None):
        bm = getattr(self.args, f"block_memory_{name}", None)
        if bm is not None:
            return bm
        return getattr(self.args, f"block_grpo_{name}", default)

    def _create_block_memory_optimizer(self):
        if not _use_block_memory(self.args):
            self.block_memory_optimizer = None
            return
        if self.block_memory_bank is None:
            self.block_memory_optimizer = None
            return
        if getattr(self, "block_memory_optimizer", None) is not None:
            return

        mem_lr = self._bm_cfg("memory_lr", None)
        if mem_lr is None:
            mem_lr = getattr(self.args, "learning_rate", 3e-6)
        mem_wd = float(self._bm_cfg("memory_weight_decay", 0.0) or 0.0)
        betas = (
            float(getattr(self.args, "adam_beta1", 0.9)),
            float(getattr(self.args, "adam_beta2", 0.99)),
        )
        eps = float(getattr(self.args, "adam_epsilon", 1e-8))

        self.block_memory_optimizer = torch.optim.AdamW(
            self.block_memory_bank.parameters(),
            lr=float(mem_lr),
            betas=betas,
            eps=eps,
            weight_decay=mem_wd,
        )

    def create_optimizer(self):
        opt = super().create_optimizer()
        if not _use_block_memory(self.args):
            return opt
        if self.block_memory_bank is None:
            try:
                self._bm_build_bank_if_needed()
            except Exception:
                return opt
        self._create_block_memory_optimizer()
        return opt

    def optimizer_step(self, *args, **kwargs):
        if _use_block_memory(self.args) and self.block_memory_bank is not None:
            if self.block_memory_optimizer is None:
                self._create_block_memory_optimizer()
            if dist.is_available() and dist.is_initialized():
                ws = dist.get_world_size()
                if ws > 1:
                    for p in self.block_memory_bank.parameters():
                        if p.grad is None:
                            continue
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                        p.grad.div_(ws)

        result = super().optimizer_step(*args, **kwargs)

        mem_opt = getattr(self, "block_memory_optimizer", None)
        if mem_opt is not None and self.block_memory_bank is not None:
            mem_opt.step()
            mem_opt.zero_grad(set_to_none=True)

        return result

    def block_memory_state_dict(self) -> Optional[Dict]:
        if self.block_memory_bank is None:
            return None
        return self.block_memory_bank.state_dict_json()

    def _bm_candidates(self) -> List[int]:
        cand = self._bm_cfg("block_size_candidates", "1,4,8,16,32,64")
        block_sizes = [int(x.strip()) for x in str(cand).split(",") if str(x).strip()]
        gl = int(getattr(self.args, "max_completion_length", 256))
        ok = [b for b in block_sizes if b > 0 and gl % b == 0]
        if not ok:
            fb = int(getattr(self.args, "block_length", 32) or 32)
            ok = [fb]
        return sorted(list(dict.fromkeys(ok)))

    def _bm_build_bank_if_needed(self, prompt_ids: Optional[torch.Tensor] = None):
        if self.block_memory_bank is not None:
            return
        embed_layer = None
        if hasattr(self.model, "get_input_embeddings"):
            embed_layer = self.model.get_input_embeddings()
        if embed_layer is None:
            inner = getattr(self.model, "base_model", self.model)
            inner = getattr(inner, "model", inner)
            embed_layer = getattr(inner, "get_input_embeddings", lambda: None)()
        if embed_layer is None:
            d = int(getattr(getattr(self.model, "config", None), "hidden_size", 0) or 0)
            if d <= 0:
                raise ValueError("[Block-Memory] Cannot infer embedding dim for memory bank.")
        else:
            d = int(getattr(embed_layer.weight, "shape", [0, 0])[1])

        bank = BlockMemoryBank(block_sizes=self._bm_candidates(), dim=d)
        p = self._bm_cfg("memory_path", None)
        if p:
            try:
                loaded = BlockMemoryBank.load_json(p)
                if loaded.block_sizes == bank.block_sizes and loaded.dim == bank.dim:
                    bank = loaded
            except Exception:
                pass

        bank.to(self.accelerator.device)
        self.block_memory_bank = bank
        if dist.is_available() and dist.is_initialized():
            try:
                dist.broadcast(self.block_memory_bank.emb.data, src=0)
            except Exception:
                pass

    @torch.no_grad()
    def _bm_prompt_repr(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        pad_id = int(getattr(self.processing_class, "pad_token_id", 0) or 0)
        emb = compute_prompt_embedding(self.model, prompt_ids, pad_id)
        if emb is None:
            raise ValueError("[Block-Memory] compute_prompt_embedding returned None.")
        return emb.detach().float()

    @torch.no_grad()
    def _bm_select_actions(self, prompt_ids: torch.Tensor) -> BlockMemorySelection:
        self._bm_build_bank_if_needed(prompt_ids)
        assert self.block_memory_bank is not None
        bank = self.block_memory_bank

        B = int(prompt_ids.shape[0])
        ng = int(getattr(self, "num_generations", 1) or 1)
        if ng <= 0:
            ng = 1

        temperature = float(self._bm_cfg("temperature", 1.0) or 1.0)
        eps = float(self._bm_cfg("exploration_rate", 0.1) or 0.0)
        strat = bool(self._bm_cfg("group_stratify", True))

        h = self._bm_prompt_repr(prompt_ids)
        logits = bank.scores(h) / max(temperature, 1e-6)
        probs = F.softmax(logits, dim=-1)

        action_ids = torch.empty((B,), dtype=torch.long, device=probs.device)
        old_logp = torch.empty((B,), dtype=torch.float32, device=probs.device)

        M = bank.num_actions
        for start in range(0, B, ng):
            end = min(B, start + ng)
            p = probs[start]
            if eps > 0 and torch.rand(()) < eps:
                chosen = torch.randint(low=0, high=M, size=(end - start,), device=probs.device)
            elif strat and (end - start) > 1:
                k = end - start
                idx = _gumbel_topk_without_replacement(torch.log(p.clamp_min(1e-9)), k=k)
                if k > idx.numel():
                    extra = torch.multinomial(p, num_samples=(k - idx.numel()), replacement=True)
                    chosen = torch.cat([idx, extra], dim=0)
                else:
                    chosen = idx
            else:
                chosen = torch.multinomial(p, num_samples=(end - start,), replacement=True)

            action_ids[start:end] = chosen[: (end - start)]
            old_logp[start:end] = torch.log(p.clamp_min(1e-9)).index_select(0, action_ids[start:end])

        block_sizes = [bank.block_sizes[int(i)] for i in action_ids.detach().cpu().tolist()]
        return BlockMemorySelection(block_sizes=block_sizes, action_ids=action_ids, old_logp_z=old_logp)

    def generate(self, model, prompt, block_length=32, **kwargs):
        if not _use_block_memory(self.args):
            return super().generate(model, prompt, block_length=block_length, **kwargs)

        sel = self._bm_select_actions(prompt)
        self._bm_last_selection = sel
        acc = getattr(self, "_bm_chunk_selection_acc", None)
        if acc is not None:
            acc.append(sel)

        groups: Dict[int, List[int]] = {}
        for j, b in enumerate(sel.block_sizes):
            groups.setdefault(int(b), []).append(j)

        slices = [None] * prompt.shape[0]
        base_scatter = kwargs.pop("d2_scatter_indices", None)
        # Only inject d2_scatter when the underlying generate() accepts it (d2-StepMerge).
        pass_d2 = False
        try:
            from inspect import signature, Parameter

            gen_fn = getattr(super(), "generate", None)
            if gen_fn is not None:
                sig = signature(gen_fn)
                pass_d2 = (
                    "d2_scatter_indices" in sig.parameters
                    or any(p.kind == Parameter.VAR_KEYWORD for p in sig.parameters.values())
                )
        except (TypeError, ValueError):
            pass_d2 = False
        for b, idxs in groups.items():
            idx_t = torch.tensor(idxs, dtype=torch.long, device=prompt.device)
            sub_prompt = prompt.index_select(0, idx_t)
            sub_kw = dict(kwargs)
            if pass_d2:
                if base_scatter is not None:
                    sub_kw["d2_scatter_indices"] = [int(base_scatter[j]) for j in idxs]
                else:
                    sub_kw["d2_scatter_indices"] = [int(j) for j in idxs]
            sub_out = super().generate(
                model, sub_prompt, block_length=int(b), **sub_kw
            )
            for li, gi in enumerate(idxs):
                slices[gi] = sub_out[li : li + 1]
        return torch.cat(slices, dim=0)

    def _bm_merge_chunk_selections(self) -> Optional[BlockMemorySelection]:
        acc = getattr(self, "_bm_chunk_selection_acc", None)
        if not acc:
            return self._bm_last_selection
        if len(acc) == 1:
            return acc[0]
        block_sizes: List[int] = []
        action_parts: List[torch.Tensor] = []
        logp_parts: List[torch.Tensor] = []
        for sel in acc:
            block_sizes.extend(sel.block_sizes)
            action_parts.append(sel.action_ids)
            logp_parts.append(sel.old_logp_z)
        return BlockMemorySelection(
            block_sizes=block_sizes,
            action_ids=torch.cat(action_parts, dim=0),
            old_logp_z=torch.cat(logp_parts, dim=0),
        )

    def _generate_and_score_completions(self, inputs):
        self._bm_last_selection = None
        self._bm_chunk_selection_acc = [] if _use_block_memory(self.args) else None
        result = super()._generate_and_score_completions(inputs)
        if not _use_block_memory(self.args):
            return result
        sel = self._bm_merge_chunk_selections()
        self._bm_chunk_selection_acc = None
        if sel is None:
            return result
        result["bg_action_ids"] = sel.action_ids.detach()
        result["bg_old_logp_z"] = sel.old_logp_z.detach()
        result["bg_block_sizes"] = torch.tensor(
            sel.block_sizes, device=sel.action_ids.device, dtype=torch.long
        )
        return result

    def _bm_high_level_loss(self, inputs: Dict) -> torch.Tensor:
        if not _use_block_memory(self.args):
            return torch.tensor(0.0, device=self.accelerator.device)
        if self.block_memory_bank is None:
            return torch.tensor(0.0, device=self.accelerator.device)
        if "bg_action_ids" not in inputs or "bg_old_logp_z" not in inputs:
            return torch.tensor(0.0, device=self.accelerator.device)

        prompt_ids = inputs.get("prompt_ids")
        if prompt_ids is None:
            return torch.tensor(0.0, device=self.accelerator.device)

        temperature = float(self._bm_cfg("temperature", 1.0) or 1.0)
        clip_eps = float(self._bm_cfg("clip_eps", 0.2) or 0.2)
        lam = float(self._bm_cfg("lambda_z", 1.0) or 1.0)

        action_ids = inputs["bg_action_ids"].to(self.accelerator.device)
        old_logp = inputs["bg_old_logp_z"].to(self.accelerator.device)
        advantages = inputs.get("advantages")
        if advantages is None:
            return torch.tensor(0.0, device=self.accelerator.device)
        advantages = advantages.to(self.accelerator.device).detach()

        h = self._bm_prompt_repr(prompt_ids.to(self.accelerator.device))
        logits = self.block_memory_bank.scores(h) / max(temperature, 1e-6)
        logp_all = F.log_softmax(logits, dim=-1)
        logp = logp_all.gather(dim=-1, index=action_ids.view(-1, 1)).squeeze(-1)

        ratio = torch.exp(logp - old_logp)
        ratio_clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        loss_unclipped = ratio * advantages
        loss_clipped = ratio_clipped * advantages
        loss = -torch.min(loss_unclipped, loss_clipped).mean()
        return lam * loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )
        if return_outputs:
            raise ValueError("BlockMemoryMixin does not support return_outputs.")
        return loss + self._bm_high_level_loss(inputs)


def get_block_memory_trainer(base_algo: str):
    base_algo = str(base_algo).lower().strip()
    if base_algo in ("d1", "b1_d1"):
        from rl.trainers.diffu_grpo_trainer import DiffuGRPOTrainer as _Base
    elif base_algo in ("d2", "b1_d2"):
        from rl.trainers.d2_grpo_trainer import D2GRPOTrainer as _Base
    elif base_algo in ("wd1", "b1_wll"):
        from rl.trainers.wd1_grpo_trainer import RevDiffuGRPOTrainer as _Base
    elif base_algo in ("wd1_pos",):
        from rl.trainers.rev_grpo_trainer_psr import RevPSRDiffuGRPOTrainer as _Base
    elif base_algo in ("stable_drl", "b1_stable_drl"):
        from rl.trainers.stable_drl_trainer import StableDRLTrainer as _Base
    elif base_algo in ("opsd", "b1_opsd"):
        from rl.trainers.opsd_trainer import OPSDTrainer as _Base
    elif base_algo in ("gdsd", "b1_gdsd"):
        from rl.trainers.gdsd_trainer import GDSDTrainer as _Base
    elif base_algo in ("gdpo", "b1_gdpo"):
        from rl.trainers.gdpo_trainer import GDPOTrainer as _Base
    elif base_algo in ("mdpo", "b1_mdpo"):
        from rl.trainers.mdpo_trainer import MDPOTrainer as _Base
    elif base_algo in ("espo", "b1_espo"):
        from rl.trainers.espo_trainer import ESPOTrainer as _Base
    elif base_algo in ("just_grpo", "b1_just_grpo"):
        from rl.trainers.just_grpo_trainer import JustGRPOTrainer as _Base
    else:
        raise ValueError(f"[Block-Memory] Unsupported base algorithm: {base_algo!r}")

    name = f"BlockMemory_{_Base.__name__}"

    class _BlockMemoryTrainer(BlockMemoryMixin, _Base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._init_block_memory()

    _BlockMemoryTrainer.__name__ = name
    return _BlockMemoryTrainer
