"""Molecular optimisation as reinforcement learning over diffusion canvases.

A diffusion LLM generates block by block: inside one native block it denoises every position at once
under bidirectional context, and the blocks are visited in sequence. MoD reinterprets that native
block as a *molecular canvas* -- a bounded region of the molecule that can be activated, diffused
inside, and later reopened -- rather than treating the model as an arbitrary span infiller.

A canvas is the diffusion state, not a renaming of "masked span":

    C = (tokens, block, editable, site, stage)

    tokens    the answer region as it currently stands, including the chemistry rule's own hole
    block     the native diffusion block this canvas activates
    editable  the positions the sampler may write; the rest of the block is a frozen source anchor,
              visible to the denoiser but never overwritten
    site      the chemical fragment the canvas was opened for, as a stable character span
    stage     ``edit`` on the first activation, ``canvas`` on a sequential one, ``revision`` on reopen

Why the block matters rather than the span alone: measured on 200 DelComponent molecules, a chemical
fragment occupies a median of 4 tokens while the native block is 32, and 196 of 200 holes fall
entirely inside a single block. Opening only the fragment therefore uses an eighth of the unit the
model actually denoises, and the sampler skips the rest of the block outright (a block holding no
mask writes nothing). Releasing a configurable share of the surrounding block is what turns the
action from "where to edit" into "where to edit and how much context to release".

Two invariants hold whatever the release width:

* A canvas never masks outside the molecule. The answer tags and the padding are not the model's to
  rewrite, and a seeded row's logits are restricted to molecular characters, so masking ``</answer>``
  does not widen the search -- it makes the answer unparseable.
* A canvas always contains the chemistry rule's own hole, with the variable budget and any seeded
  group spelling that rule produced. ``release="site"`` is therefore exactly the pre-canvas
  behaviour, and the wider releases are a strict superset of it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

# How much of the native block the canvas releases, beyond the rule's own hole. ``site`` keeps the
# bare hole; the wider settings hand the sampler progressively more of the surrounding block,
# trading a precise local edit for a larger structural rearrangement.
RELEASES = ("site", "8", "16", "block")
BLOCK_SIZES = (8, 16, 32, 64, 128)
MAX_STEPS = 3


def enabled() -> bool:
    """MOLECULE_BLOCK_CANVAS=1 makes the action a diffusion canvas, not a bare span."""
    return os.environ.get("MOLECULE_BLOCK_CANVAS", "0").lower() in ("1", "true", "yes", "on")


def settings() -> dict:
    releases = tuple(r.strip() for r in os.environ.get("MOLECULE_BLOCK_RELEASE", "site,16").split(",")
                     if r.strip())
    steps = int(os.environ.get("MOLECULE_BLOCK_STEPS", "1"))
    block = int(os.environ.get("MOLECULE_BLOCK_SIZE", "32"))
    keep = os.environ.get("MOLECULE_BLOCK_KEEP_BEST", "1").lower() in ("1", "true", "yes", "on")
    if not releases or any(name not in RELEASES for name in releases):
        raise ValueError(f"MOLECULE_BLOCK_RELEASE entries must come from {RELEASES}")
    if not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"MOLECULE_BLOCK_STEPS must lie in 1..{MAX_STEPS}")
    if block not in BLOCK_SIZES:
        raise ValueError(f"MOLECULE_BLOCK_SIZE must be one of {BLOCK_SIZES}")
    return {"releases": releases, "steps": steps, "block": block, "keep_best": keep}


def tag() -> str:
    if not enabled():
        return ""
    cfg = settings()
    return (f"_bc{cfg['block']}r{'-'.join(cfg['releases'])}t{cfg['steps']}"
            + ("" if cfg['keep_best'] else "nokb"))


def keep_best() -> bool:
    """Commit a sequential canvas only when it did not make the molecule worse.

    An untrained canvas policy has to learn STOP from experience, and until it does, a mandatory
    second edit damages molecules the first canvas already got right -- measured on a two-step
    rollout, reward 0.81 before the second canvas and 0.12 after. The rejected attempt still carries
    its own negative credit into training, so declining it teaches STOP rather than hiding the
    mistake. Set MOLECULE_BLOCK_KEEP_BEST=0 for the uncommitted-chain ablation.
    """
    return bool(settings()["keep_best"]) if enabled() else False


def sequential_limit() -> int:
    """How many canvases one optimisation may activate before it has to stop."""
    return settings()["steps"] if enabled() else 1


@dataclass(frozen=True)
class BlockCanvas:
    """One activated diffusion block over the molecule as it currently stands."""

    tokens: tuple        # the laid-out answer region; frozen except where ``editable`` says
    block: tuple         # (start, end) of the native block span this canvas activates
    editable: tuple      # positions the sampler may write, inside ``block`` and the molecule
    site: tuple          # (writing, char_begin, char_end): stable identity of the fragment
    stage: str           # "edit", "canvas" or "revision"
    release: str         # which RELEASES setting produced ``editable``

    @property
    def uid(self):
        """Identity that survives re-proposing the candidates, so a recorded action still resolves."""
        return (self.site, self.release, self.stage)

    @property
    def share(self) -> float:
        """Fraction of the native block this canvas opened: the method's headline rollout number."""
        width = self.block[1] - self.block[0]
        return len(self.editable) / width if width > 0 else 0.0

    def seed(self, mask_id: int):
        import torch
        ids = torch.tensor(self.tokens, dtype=torch.long)
        ids[list(self.editable)] = int(mask_id)
        return ids


def _runs(positions):
    """Contiguous runs of positions. A multi-hole plan opens several, and each sits in its own block."""
    runs, current = [], []
    for position in sorted(set(int(p) for p in positions)):
        if current and position != current[-1] + 1:
            runs.append(current)
            current = []
        current.append(position)
    if current:
        runs.append(current)
    return runs


def _native_block(run, size: int, writable):
    """The native diffusion blocks a run touches, intersected with the writable answer region."""
    low = (run[0] // size) * size
    high = ((run[-1] // size) + 1) * size
    return max(low, writable[0]), min(high, writable[1])


def released(positions, *, writable, block_size: int, release: str):
    """Positions a canvas opens: the rule's hole, a window around it, or its whole native block.

    The rule's hole is always included, and nothing outside ``writable`` ever is. Widening also
    leaves one molecule token frozen at each end of ``writable``: a canvas that consumed the whole
    molecule would be plain regeneration under another name, and MoD's claim is a source-anchored
    edit. The rule's own hole may still sit on that boundary -- the rule, not the release width,
    decides where the edit goes.
    """
    if release not in RELEASES:
        raise ValueError(f"release must be one of {RELEASES}, got {release!r}")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    anchored = (writable[0] + 1, writable[1] - 1)
    out = set()
    for run in _runs(positions):
        out.update(run)
        if release == "site":
            continue
        low, high = _native_block(run, block_size, anchored)
        if low >= high:
            continue
        if release == "block":
            out.update(range(low, high))
            continue
        width = min(int(release), high - low)
        centre = (run[0] + run[-1] + 1) // 2
        start = max(low, min(centre - width // 2, high - width))
        out.update(range(start, start + width))
    return tuple(sorted(out))


def propose(tokens, holes, *, site, writable, stage="edit", block_size=32, releases=("site", "16")):
    """One candidate canvas per release width over an already laid-out answer region.

    ``tokens`` is that region as it stands -- the frozen scaffold plus whatever hole the chemistry
    rule opened, including its variable token budget and any seeded group spelling. ``holes`` are
    the positions of that hole, and ``writable`` the span outside which nothing may be masked.
    Releases that open the same positions are deduplicated, so a wide window that collapses onto the
    hole does not become a second, identical action.
    """
    out, seen = [], set()
    for release in releases:
        editable = released(holes, writable=writable, block_size=block_size, release=release)
        if not editable or editable in seen:
            continue
        seen.add(editable)
        spans = [_native_block(run, block_size, writable) for run in _runs(editable)]
        block = (min(low for low, _ in spans), max(high for _, high in spans))
        out.append(BlockCanvas(tuple(tokens), block, editable, tuple(site), stage, release))
    return out
