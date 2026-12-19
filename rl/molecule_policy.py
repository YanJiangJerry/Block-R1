"""Two learned molecular decisions built from a masked diffusion LLM.

Module A decides **where to edit**, Module B **which region to reopen** on an unsolved answer and how to refill. The chemistry rules
propose the candidate spans and the model chooses among them. By default (``MOLECULE_EDIT_INDEX=1``,
rl/molecule_site_index.py) the candidates are listed in the prompt and the choice is one generated
index token, read in a single batched forward. This file holds the other scoring, kept for the
published comparison and still used by Module B: each candidate is ranked by the model's own masked
conditional likelihood, which costs one forward per candidate but puts nothing in the prompt.

For a candidate span ``s`` the score is the length-normalised reconstruction NLL of the original
fragment with that fragment masked and both scaffolds visible:

    E(s) = -(1/|s|) * sum_t log pi(x_t | C(x, s), c)

A high E means the model is least willing to keep the fragment where it is. Sampling from
softmax(E/tau) turns that into a policy whose log-probability is a single differentiable scalar per
rollout, so the loss needs one extra scalar term, not a per-position advantage channel.

Candidates and scoring canvases are saved at rollout time and never re-proposed during the loss.
"""
from __future__ import annotations

import os
import math

STOP = "stop"


def stop_score() -> float:
    """MOLECULE_REMASK_STOP_SCORE: the energy STOP is given, on the candidates' own scale.

    A candidate's energy is a length-normalised NLL, so it is never negative. At the default 0
    STOP is never more likely than any candidate. Revision selection is categorical sampling,
    including evaluation: increasing this score increases STOP probability, not a hard threshold.
    The score is saved with each action so loss recomputation uses the sampled distribution.
    """
    value = float(os.environ.get("MOLECULE_REMASK_STOP_SCORE", "0"))
    if not math.isfinite(value) or value < 0:
        raise ValueError("MOLECULE_REMASK_STOP_SCORE must be finite and nonnegative")
    return value


def learned_site() -> bool:
    """MOLECULE_EDIT_SITE=policy makes the site a sampled action; model/rule keep the old scorers."""
    return os.environ.get("MOLECULE_EDIT_SITE", "model").lower() == "policy"


def learned_fix() -> bool:
    """MOLECULE_REMASK_CHOICE=policy lets the model pick the span to reopen, or STOP."""
    return os.environ.get("MOLECULE_REMASK_CHOICE", "rule").lower() == "policy"


def _check(name: str, value: str, allowed) -> str:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {value!r}")
    return value


def site_mode() -> str:
    return _check("MOLECULE_EDIT_SITE", os.environ.get("MOLECULE_EDIT_SITE", "model").lower(),
                  {"model", "rule", "policy"})


def fix_mode() -> str:
    return _check("MOLECULE_REMASK_CHOICE", os.environ.get("MOLECULE_REMASK_CHOICE", "rule").lower(),
                  {"rule", "policy"})


def span_uid(canvas):
    """Stable identity of a candidate: its character span in the writing it was proposed from.

    List position is not an identity -- the candidate generator may return them in another order on
    a later call, and a rollout's recorded action has to survive that.
    """
    from rl.molecule_mumo import MultiCanvas
    if isinstance(canvas, MultiCanvas):
        return (canvas.source, tuple((a, b) for a, b, _ in canvas.holes))
    begin = len(canvas.left) - (1 if canvas.rule == "anchor:add" else 0)
    from rl.molecule_edit import shrinks
    # A shrinking site shares its span with the usual one on property tasks, but is another action.
    return (canvas.source, begin, begin + len(canvas.excised)) + (("shrink",) if shrinks(canvas) else ())


def sample_from_scores(scores, temperature, generator=None):
    """Sample a candidate from softmax(E/tau) and return (index, log p, log p over all).

    E is the length-normalised NLL of keeping the original fragment, so a *high* E marks the span the
    model is least committed to. span_scores returns mean log p, hence the negation.
    """
    import torch

    energies = torch.tensor([0.0 if value is None else -float(value) for value in scores])
    logits = energies / max(float(temperature), 1e-6)
    logp = logits.log_softmax(-1)
    if temperature <= 0:
        index = int(logits.argmax())
    else:
        index = int(torch.multinomial(logp.exp(), 1, generator=generator))
    return index, float(logp[index]), logp


def fix_advantage(returns, group: int):
    """Scale reward deltas without centring; constant groups keep their raw deltas."""
    import torch
    values = torch.as_tensor(returns, dtype=torch.float32)
    if group <= 1 or values.numel() % group:
        spread = values.std(unbiased=False)
        return values / spread if float(spread) > 1e-6 else values
    view = values.view(-1, group)
    spread = view.std(dim=1, keepdim=True, unbiased=False)
    return (view / torch.where(spread > 1e-6, spread, torch.ones_like(spread))).reshape(-1)


def staged_policy():
    from rl.molecule_canvas import edit_enabled
    from rl.molecule_remask import remask_enabled
    return (edit_enabled() and learned_site()) or (remask_enabled() and learned_fix())


def make_record(canvases, slots, targets, uids, temperature=1.0, stop=False):
    if temperature <= 0:
        raise ValueError("Learned MoD policies require a positive sampling temperature")
    return dict(canvases=canvases, slots=slots, targets=targets, uids=uids,
                temperature=float(temperature), stop=stop,
                stop_score=stop_score() if stop else 0.0)


def record_logps(entry, prompt, score, row, grad=False):
    """Score immutable action canvases, with checkpointed candidate forwards in the loss.

    A site-menu record is one index slot rather than one canvas per candidate, so it reads its
    log-probabilities from that slot instead of reconstructing each candidate.

    STOP gets the fixed energy stop_score (default 0) and has no parameters of its own.
    Candidate forwards retain only scalar scores, not K full model activation graphs.
    """
    import torch
    from torch.utils.checkpoint import checkpoint
    from rl.molecule_canvas import SCORE_ROW
    if entry.get("kind") == "index":
        from rl.molecule_site_index import index_logps
        return index_logps(entry, prompt, score, row, grad=grad)
    energies = []
    for canvas, slots, targets in zip(entry["canvases"], entry["slots"], entry["targets"]):
        ids = torch.as_tensor(canvas, device=prompt.device, dtype=torch.long).unsqueeze(0)
        def forward(ids, slots=tuple(slots), targets=tuple(targets), row=row):
            token = SCORE_ROW.set(row)
            try:
                logits = score(ids, 1)[0, prompt.shape[1]:]
                selected = logits[list(slots)].float().log_softmax(-1)
                target = torch.tensor(targets, device=logits.device)
                return -selected.gather(1, target[:, None]).mean()
            finally:
                SCORE_ROW.reset(token)
        if grad:
            value = checkpoint(forward, ids, use_reentrant=False)
        else:
            with torch.no_grad():
                value = forward(ids)
        energies.append(value)
    if entry.get("stop"):
        energies.append(torch.full((), entry.get('stop_score', 0.0), device=prompt.device))
    if not energies:
        raise ValueError("MoD decision has no candidates")
    scores = torch.stack(energies)
    logits = scores / entry["temperature"]
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("Non-finite MoD candidate scores")
    return logits.log_softmax(-1)


def choose_record(entry, prompt, score, row, generator=None):
    import torch
    logps = record_logps(entry, prompt, score, row)
    taken = int(torch.multinomial(logps.exp(), 1, generator=generator))
    entry["taken_uid"] = STOP if taken == len(entry["uids"]) else entry["uids"][taken]
    entry["logp"] = float(logps[taken])
    return taken


def _candidate_canvases(row, tokenizer, gen_length, mask_id, k, stage):
    """Feasible actions for one molecule: (executed canvas, scoring canvas, slots, targets, uid).

    Two layouts per action, deliberately. The *executed* canvas is the chemistry rule's own
    variable-length hole -- with its token budget and any seeded group spelling -- optionally
    widened to release more of the native diffusion block. The *scoring* canvas is the unmodified
    molecule with those same positions masked, which is the only layout where the original tokens
    still exist to be reconstructed, so ``E(C)`` is a reconstruction NLL rather than a guess.
    """
    from rl.molecule_canvas import _canvas_body, canvas_layout
    from rl.molecule_edit import propose_candidates
    from rl.molecule_mumo import is_mumo, settings as mumo_settings, propose_plans, MultiCanvas
    from rl.molecule_tasks import row_task
    from rl.molecule_block import enabled as block_canvas, propose as propose_canvases, released, \
        settings as block_settings

    source = str(row.get("source_smiles") or "")
    task = str(row.get("molecule_task") or row.get("task") or "")
    holes = mumo_settings(row_task(row))['holes']
    if is_mumo(row) and holes > 1:
        pool = propose_plans(source, tokenizer, holes, k=k)
    else:
        pool = propose_candidates(source, task, instruction=row.get("instruction"),
                    added_group=row.get("added_group"), removed_group=row.get("removed_group"),
                    seed=0, tokenizer=tokenizer, k=k) if source and task else []
    cfg = block_settings() if block_canvas() else {"block": 32, "releases": ("site",)}
    out, seen = [], set()
    for candidate in pool:
        uid = span_uid(candidate)
        layout = _canvas_body(tokenizer, uid[0], gen_length, mask_id)
        executed = canvas_layout(tokenizer, candidate, gen_length, mask_id)
        if layout is None or executed is None:
            continue
        body, offset, count, offsets = layout
        spans = uid[1] if isinstance(candidate, MultiCanvas) else [(uid[1], max(uid[2], uid[1] + 1))]
        positions = [offset + i for i, (a, b) in enumerate(offsets)
                     if i < count and any(a < end and b > begin for begin, end in spans)]
        if not positions:
            continue
        ids, rule_holes, writable = executed
        for release in cfg['releases']:
            # The same release widens both layouts, so the action the policy scores is the action it
            # executes. Neither may leave its molecule: the scoring canvas stops at the source
            # tokens, the executed one at the answer tags.
            scored = released(positions, writable=(offset, offset + count),
                              block_size=cfg['block'], release=release)
            if not block_canvas():
                window = None
            else:
                proposed = propose_canvases(ids, rule_holes, site=uid, writable=writable,
                                            stage=stage, block_size=cfg['block'], releases=(release,))
                if not proposed:
                    continue
                window = proposed[0]
            # Deduplicate on the positions actually opened, so a wide release that collapses onto
            # the rule's own hole does not become a second, identical action.
            key = (uid, tuple(scored), None if window is None else window.editable)
            if key in seen:
                continue
            seen.add(key)
            holed = list(body)
            for position in scored:
                holed[position] = mask_id
            out.append((candidate if window is None else window, holed, list(scored),
                        [body[position] for position in scored],
                        uid if window is None else window.uid))
    return out


def policy_chooser(rows, tokenizer, gen_length, mask_id, prompt, score, step,
                   k=6, temperature=1.0, stats=None, stop=False, stage="edit", prefix="site"):
    """Each rollout independently samples a canvas; rules only propose feasible ones.

    ``stop`` adds the option of changing nothing, which a sequential round needs and the first
    activation does not: an unedited molecule is a copy of the source and earns no reward anyway.
    """
    chosen, record = {}, [None] * len(rows)
    for row_index, row in enumerate(rows):
        actions = _candidate_canvases(row, tokenizer, gen_length, mask_id, k, stage)
        chosen[row_index] = actions[0][0] if actions else None
        if len(actions) > 1 or (stop and actions):
            canvases = [item[1] for item in actions]
            slots = [item[2] for item in actions]
            targets = [item[3] for item in actions]
            uids = [item[4] for item in actions]
            entry = make_record(canvases, slots, targets, uids, temperature, stop=stop)
            taken = choose_record(entry, prompt, score, row_index)
            picked = None if taken >= len(actions) else actions[taken][0]
            chosen[row_index] = picked
            # What the sampled canvas opened, and what share of its native block that was.
            entry["opened"] = 0 if picked is None else len(slots[taken])
            entry["share"] = getattr(picked, "share", None)
            record[row_index] = entry
    if stats is not None:
        decided = [entry for entry in record if entry is not None]
        stats[f"{prefix}_sampled_rows"] = len(decided)
        stats[f"{prefix}_logp_mean"] = sum(e["logp"] for e in decided) / len(decided) if decided else 0.0
        widths = [e["opened"] for e in record if e is not None and e["opened"]]
        if widths:
            stats[f"{prefix}_canvas_tokens_mean"] = sum(widths) / len(widths)
        shares = [e["share"] for e in decided if e.get("share") is not None]
        if shares:
            stats[f"{prefix}_block_share_mean"] = sum(shares) / len(shares)
        if stop:
            stats[f"{prefix}_stopped"] = sum(e["taken_uid"] == STOP for e in decided)

    def choose(index, source, task, row, occurrence):
        # A canvas already knows which positions it opens, so it is handed back whole; re-deriving
        # them from the chemical fragment would silently drop the released block width.
        return chosen[index], ""
    return choose, record


def index_weight() -> float:
    """MOLECULE_EDIT_INDEX_WEIGHT scales the edit index loss. One token against the whole fill, it
    learns little per molecule, and a deletion run sees each training molecule about once."""
    value = float(os.environ.get("MOLECULE_EDIT_INDEX_WEIGHT", "1"))
    if not value > 0:
        raise ValueError("MOLECULE_EDIT_INDEX_WEIGHT must be positive")
    return value


def index_entropy(task: str = "") -> float:
    """MOLECULE_EDIT_INDEX_ENTROPY=beta subtracts beta times the entropy of every edit index decision
    from the loss, so the menu policy keeps sampling sites before the reward has told them apart."""
    from rl.molecule_tasks import switch
    value = float(switch("MOLECULE_EDIT_INDEX_ENTROPY", "0", task))
    if value < 0:
        raise ValueError("MOLECULE_EDIT_INDEX_ENTROPY must not be negative")
    return value


def index_clip() -> float:
    """MOLECULE_EDIT_INDEX_CLIP=eps trains the edit index at every inner update through a ratio clipped
    to [1-eps, 1+eps], as often as the tokens. 0 trains it once per rollout refresh, like every other
    MoD decision, which left it close to uniform."""
    value = float(os.environ.get("MOLECULE_EDIT_INDEX_CLIP", "0.2"))
    if not 0 <= value < 1:
        raise ValueError("MOLECULE_EDIT_INDEX_CLIP must be in [0, 1)")
    return value


def decision_loss(record, advantage, tokenizer, gen_length, mask_id, prompt, score,
                  temperature=1.0, clip=0.0, entropy=None):
    """Batch-mean -A log p(action), including zero-credit and no-decision rows in the mean.

    With ``clip`` it is -min(r A, clip(r, 1-clip, 1+clip) A) instead, r the probability of the taken
    action now over its probability when it was taken, so it can be repeated at every inner update.
    ``entropy`` gives each completion its own index entropy coefficient (MFM), else the env value.
    """
    import torch
    terms = []
    # The rollouts of one prompt share its menu and decision canvas, so their index distributions are
    # the same forward; reusing it is exact and saves a forward per repeat.
    shared = {}
    shared_bonus = index_entropy()
    for row, entry in enumerate(record or []):
        if entry is None:
            continue
        bonus = shared_bonus if entropy is None else float(entropy[row])
        count = len(entry["uids"]) + int(entry.get("stop", False))
        if count <= 1:
            continue
        weight = advantage[row].detach()
        index = entry.get("kind") == "index"
        # A group whose rollouts all took one site earns no credit, and that is where collapse starts,
        # so the entropy bonus still applies to it.
        if float(weight) == 0.0 and not (index and bonus):
            continue
        choices = entry["uids"] + ([STOP] if entry.get("stop") else [])
        taken = choices.index(entry["taken_uid"])
        if entry.get("kind") == "index":
            key = (tuple(prompt[row].tolist()), tuple(entry["canvas"]), entry["slot"],
                   tuple(entry["choices"]), entry["temperature"], entry.get('exploration', 0.0))
            if key not in shared:
                shared[key] = record_logps(entry, prompt, score, row, grad=True)
            logps = shared[key]
        else:
            logps = record_logps(entry, prompt, score, row, grad=True)
        weight = weight.to(logps.device)
        if clip:
            ratio = torch.exp(logps[taken] - float(entry["logp"]))
            term = -torch.minimum(ratio * weight, ratio.clamp(1 - clip, 1 + clip) * weight)
        else:
            term = -weight * logps[taken]
        if index and bonus:
            term = term + bonus * (logps.exp() * logps).sum()
        terms.append(term)
    return torch.stack(terms).sum() / len(record) if terms else None


def revision_weight() -> float:
    """MOLECULE_REVISION_LOSS_WEIGHT scales every revision training objective: the denoising loss of
    each repair stage and the fix decision terms. One in every published run."""
    value = float(os.environ.get("MOLECULE_REVISION_LOSS_WEIGHT", "1"))
    if not value >= 0 or value == float("inf"):
        raise ValueError("MOLECULE_REVISION_LOSS_WEIGHT must be finite and non-negative")
    return value
