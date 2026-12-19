"""Source-only multi-property editing; no reference molecule or target-property labels."""
from __future__ import annotations

import os
from dataclasses import dataclass
from itertools import combinations
from contextvars import ContextVar

PARALLEL_EDIT = ContextVar('mumo_parallel_edit', default=False)
PROPERTIES = {'bbbp', 'drd2', 'plogp', 'qed'}


def is_mumo(row):
    task = str(row.get('molecule_task') or row.get('task') or '').lower().split('+')
    return len(task) >= 2 and set(task) <= PROPERTIES


_TRUE = ('1', 'true', 'yes', 'on')
_WARNED: set = set()


def settings(task: str = ""):
    decode = os.environ.get('MOLECULE_MUMO_DECODE', 'joint').lower()
    if decode not in ('block', 'joint'):
        raise ValueError('MOLECULE_MUMO_DECODE must be block or joint')
    from rl.molecule_tasks import switch
    holes = int(switch('MOLECULE_MUMO_HOLES', '1', task))
    budget = int(os.environ.get('MOLECULE_MUMO_TOKEN_BUDGET', '32'))
    fraction = float(os.environ.get('MOLECULE_MUMO_EDIT_FRACTION', '0.35'))
    # Slots a hole gets beyond the source tokens it covers. Lowering it holds the edit near the
    # size of what was removed, which is what QED rewards and what a long chain gives up.
    slack = int(os.environ.get('MOLECULE_MUMO_SLACK', '2'))
    # Same spelling as every other MoD switch, so MOLECULE_MUMO_FEEDBACK=on is not read as off.
    feedback = os.environ.get('MOLECULE_MUMO_FEEDBACK', '0').lower() in _TRUE
    bonus = float(switch('MOLECULE_MUMO_JOINT_BONUS', '0', task))
    keep_best = os.environ.get('MOLECULE_MUMO_KEEP_BEST', '0').lower() in _TRUE
    if (holes not in (1, 2, 3) or not 1 <= budget <= 64 or not 0 < fraction <= .5
            or not 0 <= bonus <= 1 or not 0 <= slack <= 8):
        raise ValueError('MuMO requires holes=1..3, token budget=1..64, edit fraction=(0,.5], '
                         'joint bonus=[0,1], slack=0..8')
    if holes == 1 and (budget != 32 or slack != 2) and not _WARNED:
        _WARNED.add(1)
        # stderr, not stdout: the launcher reads a tag off this interpreter's stdout, and anything
        # printed there is spliced into the run directory's name.
        import sys
        print("[mumo] MOLECULE_MUMO_TOKEN_BUDGET and MOLECULE_MUMO_SLACK are read only when "
              "MOLECULE_MUMO_HOLES is above 1; with a single hole the width comes from "
              "MOLECULE_EDIT_SLACK_BASE and MOLECULE_EDIT_SLACK_FRAC, and these are ignored",
              file=sys.stderr)
    return dict(decode=decode, holes=holes, budget=budget, fraction=fraction, feedback=feedback,
                joint_bonus=bonus, keep_best=keep_best, slack=slack)


def source_only_row(row):
    """Allowlist: target fields and cached property labels never reach the MoD reward/rollout."""
    keys = ('prompt', 'instruction', 'source_smiles', 'molecule_task', 'task', 'added_group',
            'removed_group', 'min_similarity', 'molecule_dataset', 'extract_mode', 'domain')
    safe = {key: row[key] for key in keys if key in row}
    if "expanded_spec" in row:
        safe["expanded_spec"] = row["expanded_spec"]
    # Goal constraints describe the request; reference answers and labels stay excluded.
    if row.get("goal_spec"):
        from rl.molecule_harness import dumps, loads
        goal = loads(row["goal_spec"])
        if goal is None:
            raise ValueError("Malformed goal_spec on source-only row")
        safe["goal_spec"] = dumps(goal)
    return {**safe, "_source_only": True}


@dataclass(frozen=True)
class MultiCanvas:
    source: str
    holes: tuple  # (begin, end, token_budget), all in this same SMILES writing


def propose_plans(source, tokenizer, max_holes, k=6):
    """Bounded, disjoint chemical fragments; jointly score sets, not independent property guesses."""
    from rl.molecule_edit import (_rd, _view, _property_candidates, _candidate)
    from rl.molecule_canvas import _char_offsets
    cfg = settings()
    Chem = _rd()
    mol = Chem.MolFromSmiles(source)
    view = None if mol is None else _view(Chem, mol, None)
    if view is None:
        return []
    source, layout, atom_spans = view
    offsets = _char_offsets(tokenizer, source)
    limit = max(1, int(len(offsets) * cfg['fraction']))
    candidates = {}
    for begin, end, _ in _property_candidates(mol, source, layout, atom_spans):
        candidate = _candidate(layout, (begin, end), offsets, source, limit, collapse=False)
        if candidate:
            span, width = candidate
            candidates[span] = width
    sites = sorted(candidates)
    # Bound combinatorics, retaining sites throughout the writing rather than just its prefix.
    if len(sites) > 16:
        sites = [sites[i * (len(sites) - 1) // 15] for i in range(16)]
    for count in range(max_holes, 0, -1):
        plans = []
        for spans in combinations(sites, count):
            if any(a[1] >= b[0] for a, b in zip(spans, spans[1:])):
                continue
            width = sum(candidates[s] for s in spans)
            budgets = [candidates[s] + cfg['slack'] for s in spans]
            if width > limit or sum(budgets) > cfg['budget']:
                continue
            # Shared BPE tokens cannot belong to two disjoint holes.
            slots = [{i for i, (a, b) in enumerate(offsets) if a < end and b > begin}
                     for begin, end in spans]
            if any(a & b for a, b in combinations(slots, 2)):
                continue
            plans.append(MultiCanvas(source, tuple((a, b, n) for (a, b), n in zip(spans, budgets))))
        if plans:
            # Uniformly cover feasible plans, deterministically, with at most k categorical actions.
            if len(plans) > k:
                plans = [plans[i * (len(plans) - 1) // (k - 1)] for i in range(k)] if k > 1 else plans[:1]
            return plans
    return []


def plan_layout(tokenizer, plan, gen_length, mask_id):
    """(ids, hole positions, writable span) for a multi-hole plan, or None when it does not fit.

    The pieces are concatenated here, so the answer tags occupy exactly their own tokens and the
    writable span -- what a widened canvas may open -- is the molecule between them.
    """
    from rl.molecule_canvas import ANSWER_OPEN, ANSWER_CLOSE
    encode = lambda text: list(tokenizer(text, add_special_tokens=False)['input_ids'])
    opening, closing = encode(ANSWER_OPEN), encode(ANSWER_CLOSE)
    ids, holes, at = list(opening), [], 0
    for begin, end, budget in plan.holes:
        ids.extend(encode(plan.source[at:begin]))
        holes.extend(range(len(ids), len(ids) + budget))
        ids.extend([int(mask_id)] * budget)
        at = end
    ids.extend(encode(plan.source[at:]))
    writable = (len(opening), len(ids))
    ids.extend(closing)
    if len(ids) > gen_length:
        return None
    pad = tokenizer.eos_token_id
    pad = int(mask_id if pad is None else pad)
    return ids + [pad] * (gen_length - len(ids)), tuple(holes), writable


def plan_ids(tokenizer, plan, gen_length, mask_id):
    layout = plan_layout(tokenizer, plan, gen_length, mask_id)
    return None if layout is None else layout[0]


def revision_feedback(completion, tokenizer, rows):
    """Put self-evaluated unmet objectives in frozen right context, after the molecular answer.

    Never rewrite the molecule or retokenize its scaffold. A feedback message is omitted if the
    completion budget cannot hold it. Each round replaces the previous message in the padding area.
    """
    import torch
    from rl.molecule import score_molecule
    from rl.molecule_remask import answer_region
    if not settings()['feedback']:
        return completion
    result = completion.clone()
    for index, (ids, row) in enumerate(zip(completion, rows)):
        # Any row whose scorer returns per-constraint verdicts can be told what is still unmet:
        # MuMO property combinations, and the expanded generation and understanding tasks.
        if not is_mumo(row) and not row.get("expanded_spec"):
            continue
        text = tokenizer.decode(ids.tolist(), skip_special_tokens=False)
        region = answer_region(text)
        if region is None:
            continue
        end = text.lower().find('</answer>', region[2])
        if end < 0:
            continue
        end += len('</answer>')
        scored = score_molecule(text, source_only_row(row))
        if not scored['valid']:
            message = '\nRevision: repair SMILES syntax and preserve the scaffold.'
        else:
            improved = scored.get('property_improvements', {})
            unmet = [name.upper() for name, good in improved.items() if not good]
            keep = [name.upper() for name, good in improved.items() if good]
            message = '\nRevision: improve ' + ', '.join(unmet or ['similarity'])
            if keep:
                message += '; retain improvements in ' + ', '.join(keep)
            message += '; keep source similarity >= 0.5.'
        boundaries = [len(tokenizer.decode(ids[:i].tolist(), skip_special_tokens=False))
                      for i in range(len(ids) + 1)]
        starts = [i for i, n in enumerate(boundaries) if n == end]
        tokens = tokenizer(message, add_special_tokens=False)['input_ids']
        if not starts or starts[0] + len(tokens) >= len(ids) or tokenizer.eos_token_id is None:
            continue
        start = starts[0]
        result[index, start:] = tokenizer.eos_token_id
        result[index, start:start + len(tokens)] = torch.tensor(tokens, device=ids.device)
    return result
