"""
R1 adaptive prototypes: Dynamic Statistical Confidence Bounding (DSCB).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _q_values_from_json(state_table: Dict) -> Dict[str, Dict[int, float]]:
    out: Dict[str, Dict[int, float]] = {}
    for dom, inner in state_table.items():
        if not isinstance(inner, dict):
            out[dom] = inner  # type: ignore[assignment]
            continue
        out[dom] = {}
        for bk, bv in inner.items():
            ik = int(bk) if not isinstance(bk, int) else bk
            out[dom][ik] = float(bv)
    return out


def _counts_from_json(state_table: Dict) -> Dict[str, Dict[int, int]]:
    out: Dict[str, Dict[int, int]] = {}
    for dom, inner in state_table.items():
        if not isinstance(inner, dict):
            out[dom] = inner  # type: ignore[assignment]
            continue
        out[dom] = {}
        for bk, bv in inner.items():
            ik = int(bk) if not isinstance(bk, int) else bk
            out[dom][ik] = int(bv)
    return out


class AdaptiveProtoBlockController:
    """
    DSCB-based adaptive centroids + per-prototype Q (block sizes).
    Compatible API surface with BlockSizeController for R1 mixin (assign, update, sync, select).
    """

    CONTROLLER_KIND = "adaptive_dscb"

    def __init__(
        self,
        max_prototypes: int = 64,
        block_size_candidates: Optional[List[int]] = None,
        gen_length: int = 256,
        lr: float = 0.1,
        default_block_size: int = 32,
        gamma_confidence: float = 2.5,
        beta_sim: float = 0.1,
        min_samples_stat: int = 3,
        var_floor: float = 1e-6,
        exploration_rate: float = 0.3,
        temperature: float = 1.0,
    ):
        self.max_prototypes = int(max_prototypes)
        self.lr = lr
        self.default_block_size = int(default_block_size)
        self.gamma_confidence = float(gamma_confidence)
        self.beta_sim = float(beta_sim)
        self.min_samples_stat = int(min_samples_stat)
        self.var_floor = float(var_floor)
        self.exploration_rate = exploration_rate
        self.temperature = temperature
        self.gen_length = int(gen_length)

        if block_size_candidates is None:
            block_size_candidates = [16, 32, 64, 128]
        self.candidates = sorted(
            b for b in block_size_candidates if gen_length % b == 0
        )
        if not self.candidates:
            self.candidates = [self.default_block_size]

        # domains-like list for logging / JSON keys "0" .. "K-1"
        self.domains = [str(i) for i in range(self.max_prototypes)]

        self.q_values: Dict[str, Dict[int, float]] = {
            str(k): {b: 0.0 for b in self.candidates} for k in range(self.max_prototypes)
        }
        self.counts: Dict[str, Dict[int, int]] = {
            str(k): {b: 0 for b in self.candidates} for k in range(self.max_prototypes)
        }

        self._assign_offset = 0

        # Lazy (K, D) after first embedding dim known
        self._D: Optional[int] = None
        self._sum: Optional[torch.Tensor] = None  # (K, D) float32 CPU
        self._n_embed: Optional[torch.Tensor] = None  # (K,) int64 CPU counts
        self._mu: Optional[torch.Tensor] = None  # (K,) similarity EMA mean
        self._var: Optional[torch.Tensor] = None  # (K,) similarity EMA variance

    def _ensure_layout(self, d: int) -> None:
        if self._D is not None and self._D == d:
            return
        if self._D is not None and self._D != d:
            raise ValueError(
                f"AdaptiveProtoBlockController: embedding dim changed {self._D} -> {d}"
            )
        k = self.max_prototypes
        self._D = d
        self._sum = torch.zeros(k, d, dtype=torch.float32)
        self._n_embed = torch.zeros(k, dtype=torch.int64)
        # Per-rank embedding stats since last sync (all_reduce deltas, merge into _sum/_n_embed).
        self._sum_local = torch.zeros(k, d, dtype=torch.float32)
        self._n_local = torch.zeros(k, dtype=torch.int64)
        self._mu = torch.zeros(k, dtype=torch.float32)
        self._var = torch.full((k,), 0.25, dtype=torch.float32)

    def reset_assignment(self) -> None:
        self._assign_offset = 0

    def assign_group_block_sizes(self, group_size: int) -> List[int]:
        result = []
        for _ in range(group_size):
            result.append(self.candidates[self._assign_offset % len(self.candidates)])
            self._assign_offset += 1
        return result

    def _slot_active(self, k: int) -> bool:
        if self._n_embed is None:
            return False
        n = int(self._n_embed[k].item())
        if self._n_local is not None:
            n += int(self._n_local[k].item())
        return n > 0

    def _centroid(self, k: int) -> torch.Tensor:
        assert self._sum is not None and self._n_embed is not None
        n = int(self._n_embed[k].item())
        s = self._sum[k]
        if self._n_local is not None and self._sum_local is not None:
            n += int(self._n_local[k].item())
            s = s + self._sum_local[k]
        return s / float(max(n, 1))

    def _cos_sim(self, e: torch.Tensor, c: torch.Tensor) -> float:
        v = F.cosine_similarity(e.unsqueeze(0), c.unsqueeze(0)).item()
        if math.isnan(v):
            return -1.0
        return float(v)

    def _first_free_slot(self) -> Optional[int]:
        for k in range(self.max_prototypes):
            if not self._slot_active(k):
                return k
        return None

    def observe_prompt_embeddings(self, embeddings: torch.Tensor) -> List[str]:
        """
        embeddings: (B, D) float32, same device as model ok; moved to CPU for state.
        For each row: DSCB assign / maybe new slot, update centroid + μ,σ.
        Returns list of proto keys "0".."K-1" per row.
        """
        emb = embeddings.detach().float().cpu()
        b, d = emb.shape
        self._ensure_layout(d)
        assert self._sum is not None and self._n_embed is not None
        assert self._sum_local is not None and self._n_local is not None
        assert self._mu is not None and self._var is not None

        keys: List[str] = []
        beta = self.beta_sim
        gamma = self.gamma_confidence
        for i in range(b):
            e = emb[i].clone()
            keys.append(self._observe_one(e, beta, gamma))
        return keys

    def _observe_one(self, e: torch.Tensor, beta: float, gamma: float) -> str:
        assert self._sum is not None and self._n_embed is not None
        assert self._sum_local is not None and self._n_local is not None
        assert self._mu is not None and self._var is not None

        active = [k for k in range(self.max_prototypes) if self._slot_active(k)]
        if not active:
            k0 = 0
            self._sum_local[k0] = e
            self._n_local[k0] = 1
            self._mu[k0] = 1.0
            self._var[k0] = 0.25
            return str(k0)

        best_k = -1
        best_s = -2.0
        for k in active:
            c = self._centroid(k)
            s = self._cos_sim(e, c)
            if s > best_s:
                best_s = s
                best_k = k

        k_star = best_k
        s_max = best_s
        n_star = int(self._n_embed[k_star].item()) + int(self._n_local[k_star].item())

        use_dscb = n_star >= self.min_samples_stat
        std = math.sqrt(max(float(self._var[k_star].item()), self.var_floor))
        threshold = float(self._mu[k_star].item()) - gamma * std
        is_outlier = use_dscb and (s_max < threshold)

        if is_outlier:
            free = self._first_free_slot()
            if free is not None:
                self._sum_local[free] = e
                self._n_local[free] = 1
                self._mu[free] = 1.0
                self._var[free] = 0.25
                return str(free)

        # absorb into k_star
        mu_old = float(self._mu[k_star].item())
        self._sum_local[k_star] = self._sum_local[k_star] + e
        self._n_local[k_star] = self._n_local[k_star] + 1
        mu_new = (1.0 - beta) * mu_old + beta * s_max
        var_old = float(self._var[k_star].item())
        var_new = (1.0 - beta) * var_old + beta * (s_max - mu_old) * (s_max - mu_new)
        self._mu[k_star] = mu_new
        self._var[k_star] = max(var_new, self.var_floor)
        return str(k_star)

    def get_best_block_size(self, domain: str) -> int:
        """Legacy domain API: not meaningful for DSCB; use select_block_size_by_embedding."""
        if domain in self.q_values and self._slot_active(int(domain)):
            q = self.q_values[domain]
            valid = [b for b in self.candidates if b in q]
            if valid:
                return int(max(valid, key=lambda b: q[b]))
        return int(self.default_block_size)

    def update(self, proto_key: str, block_size: int, signal: float) -> None:
        if proto_key not in self.q_values:
            return
        if block_size not in self.q_values[proto_key]:
            return
        old_q = self.q_values[proto_key][block_size]
        self.q_values[proto_key][block_size] = (1 - self.lr) * old_q + self.lr * signal
        self.counts[proto_key][block_size] += 1

    def select_block_size_by_embedding(self, prompt_embedding: torch.Tensor) -> int:
        """Nearest active prototype by cosine similarity → argmax_b Q_k(b)."""
        emb = prompt_embedding.detach().float().cpu().view(-1)
        if self._D is None or self._sum is None or self._n_embed is None:
            return int(self.default_block_size)
        if emb.numel() != self._D:
            return int(self.default_block_size)

        best_k = None
        best_sim = -float("inf")
        for k in range(self.max_prototypes):
            if not self._slot_active(k):
                continue
            c = self._centroid(k)
            s = self._cos_sim(emb, c)
            if s > best_sim:
                best_sim = s
                best_k = k
        if best_k is None:
            return int(self.default_block_size)
        pk = str(best_k)
        q = self.q_values[pk]
        valid = [b for b in self.candidates if b in q]
        if not valid:
            return int(self.default_block_size)
        return int(max(valid, key=lambda b: q[b]))

    def active_prototype_count(self) -> int:
        return sum(1 for k in range(self.max_prototypes) if self._slot_active(k))

    def get_stats(self) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        stats["r1/proto/active_count"] = float(self.active_prototype_count())
        for k in range(self.max_prototypes):
            if not self._slot_active(k):
                continue
            pk = str(k)
            qpk = self.q_values[pk]
            vb = [b for b in self.candidates if b in qpk]
            best_b = int(max(vb, key=lambda b: qpk[b])) if vb else int(self.default_block_size)
            stats[f"r1/proto/best_block/p{pk}"] = float(best_b)
            stats[f"r1/proto/mu_sim/p{pk}"] = float(self._mu[k].item())
            stats[f"r1/proto/std_sim/p{pk}"] = float(
                math.sqrt(max(float(self._var[k].item()), self.var_floor))
            )
        return stats

    def sync_across_processes(self, device: torch.device) -> None:
        if not dist.is_available() or not dist.is_initialized():
            return
        ws = dist.get_world_size()
        if ws <= 1:
            return

        # Agree on embedding dim across ranks (0 if no rank has seen embeddings yet).
        # Never return before collectives: a rank with _D is None must still enter the
        # same all_reduce sequence as others to avoid distributed deadlock.
        d_local = int(self._D) if self._D is not None else 0
        dim_t = torch.tensor([d_local], device=device, dtype=torch.long)
        dist.all_reduce(dim_t, op=dist.ReduceOp.MAX)
        D = int(dim_t.item())

        k = self.max_prototypes
        n_c = len(self.candidates)

        if D > 0:
            # Every rank must run the same embedding collectives once any rank has seen data.
            if self._D is None:
                self._ensure_layout(D)
            elif self._D != D:
                raise ValueError(
                    f"AdaptiveProtoBlockController: embedding dim mismatch local={self._D} global={D}"
                )
            assert self._sum is not None and self._sum_local is not None
            assert self._mu is not None and self._var is not None
            S_loc = self._sum_local.to(device=device, dtype=torch.float32)
            N_loc = self._n_local.to(device=device, dtype=torch.int64)
            Mu = self._mu.to(device=device, dtype=torch.float32)
            Var = self._var.to(device=device, dtype=torch.float32)

            dist.all_reduce(S_loc, op=dist.ReduceOp.SUM)
            dist.all_reduce(N_loc, op=dist.ReduceOp.SUM)
            dist.all_reduce(Mu, op=dist.ReduceOp.SUM)
            dist.all_reduce(Var, op=dist.ReduceOp.SUM)
            Mu = Mu / float(ws)
            Var = Var / float(ws)

            delta_s = S_loc.detach().cpu()
            delta_n = N_loc.detach().cpu()
            self._sum = self._sum + delta_s
            self._n_embed = self._n_embed + delta_n
            self._sum_local.zero_()
            self._n_local.zero_()
            self._mu = Mu.detach().cpu()
            self._var = Var.detach().cpu().clamp(min=self.var_floor)

        Q = torch.zeros(k, n_c, device=device, dtype=torch.float32)
        C = torch.zeros(k, n_c, device=device, dtype=torch.int64)
        for i in range(k):
            pk = str(i)
            for j, b in enumerate(self.candidates):
                Q[i, j] = float(self.q_values[pk][b])
                C[i, j] = int(self.counts[pk][b])
        dist.all_reduce(Q, op=dist.ReduceOp.SUM)
        dist.all_reduce(C, op=dist.ReduceOp.SUM)
        Q /= float(ws)
        for i in range(k):
            pk = str(i)
            for j, b in enumerate(self.candidates):
                self.q_values[pk][b] = float(Q[i, j].item())
                self.counts[pk][b] = int(C[i, j].item())

    def state_dict(self) -> Dict:
        out = {
            "controller_kind": self.CONTROLLER_KIND,
            "max_prototypes": self.max_prototypes,
            "gamma_confidence": self.gamma_confidence,
            "beta_sim": self.beta_sim,
            "min_samples_stat": self.min_samples_stat,
            "var_floor": self.var_floor,
            "q_values": self.q_values,
            "counts": self.counts,
            "candidates": self.candidates,
            "default_block_size": self.default_block_size,
            "lr": self.lr,
        }
        if self._D is not None and self._sum is not None:
            out["embed_dim"] = int(self._D)
            merged_sum = self._sum
            merged_n = self._n_embed
            if self._sum_local is not None and self._n_local is not None:
                merged_sum = merged_sum + self._sum_local
                merged_n = merged_n + self._n_local
            out["prototype_sum"] = merged_sum.tolist()
            out["prototype_n"] = merged_n.tolist()
            out["prototype_mu"] = self._mu.tolist()
            out["prototype_var"] = self._var.tolist()
        return out

    def load_state_dict(self, state: Dict) -> None:
        self.q_values = _q_values_from_json(state["q_values"])
        self.counts = _counts_from_json(state["counts"])
        if "candidates" in state:
            raw_c = sorted(int(x) for x in state["candidates"])
            # Match __init__: only arms that divide gen_length (eval may use different gen_length).
            self.candidates = sorted(b for b in raw_c if self.gen_length % b == 0)
            if not self.candidates:
                self.candidates = [int(self.default_block_size)]
        if "default_block_size" in state:
            self.default_block_size = int(state["default_block_size"])
        if "lr" in state:
            self.lr = float(state["lr"])
        for ki in range(self.max_prototypes):
            pk = str(ki)
            if pk not in self.q_values:
                self.q_values[pk] = {b: 0.0 for b in self.candidates}
            if pk not in self.counts:
                self.counts[pk] = {b: 0 for b in self.candidates}
            for b in self.candidates:
                if b not in self.q_values[pk]:
                    self.q_values[pk][b] = 0.0
                if b not in self.counts[pk]:
                    self.counts[pk][b] = 0

        if "embed_dim" in state and "prototype_sum" in state:
            d = int(state["embed_dim"])
            self._ensure_layout(d)
            self._sum = torch.tensor(state["prototype_sum"], dtype=torch.float32)
            self._n_embed = torch.tensor(state["prototype_n"], dtype=torch.int64)
            self._mu = torch.tensor(state["prototype_mu"], dtype=torch.float32)
            self._var = torch.tensor(state["prototype_var"], dtype=torch.float32)
            assert self._sum_local is not None and self._n_local is not None
            self._sum_local.zero_()
            self._n_local.zero_()


def load_adaptive_proto_controller(
    state: Dict,
    gen_length: int = 256,
    default_block_size: int = 32,
) -> AdaptiveProtoBlockController:
    ctrl = AdaptiveProtoBlockController(
        max_prototypes=int(state.get("max_prototypes", 64)),
        block_size_candidates=[int(x) for x in state.get("candidates", [16, 32, 64, 128])],
        gen_length=gen_length,
        lr=float(state.get("lr", 0.1)),
        default_block_size=int(state.get("default_block_size", default_block_size)),
        gamma_confidence=float(state.get("gamma_confidence", 2.5)),
        beta_sim=float(state.get("beta_sim", 0.1)),
        min_samples_stat=int(state.get("min_samples_stat", 3)),
        var_floor=float(state.get("var_floor", 1e-6)),
    )
    ctrl.load_state_dict(state)
    return ctrl
