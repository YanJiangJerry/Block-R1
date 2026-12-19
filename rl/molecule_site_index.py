"""Site selection as a generated index token, so training and inference choose a canvas the same way.

The chemistry rules still propose where an edit is legal. Instead of scoring every candidate with
its own forward pass, the candidates are listed in the prompt and the model writes the index of the
one it wants into a single mask slot. Choosing is then one batched forward for the whole rollout
instead of ``k`` single-row forwards per molecule, and inference runs exactly the decision training
optimised rather than a likelihood proxy for it.

The menu is built from the source molecule alone: each line shows the fragment a candidate would
replace, in braces, inside the rest of the molecule. No target molecule, property value or answer
is in it, and the slot the model writes is one index, never chemistry.
"""

from __future__ import annotations

import os
from contextvars import ContextVar

MENU_OPEN = "<site>"
MENU_CLOSE = "</site>"
# Indices whose menu a row carries, in menu order: list of EditCanvas field dicts.
ROW_FIELD = "mod_edit_index"
# The prompt block itself, so training and evaluation show byte-identical text.
TEXT_FIELD = "mod_edit_index_text"
# Set while a rollout is an evaluation, where the index is taken greedily so a reported score does
# not move between repeats of the same checkpoint.
EVAL_MODE = ContextVar("mod_site_eval", default=False)
_TOKEN_IDS = {}
_CACHE = None


_RETIRED = {"MOLECULE_SITE_MENU": "MOLECULE_EDIT_INDEX", "MOLECULE_SITE_MENU_K": "MOLECULE_EDIT_INDEX_K",
            "MOLECULE_SITE_MENU_TEMP": "MOLECULE_EDIT_INDEX_TEMP",
            "MOLECULE_SITE_MENU_CACHE": "MOLECULE_EDIT_INDEX_CACHE"}


def enabled() -> bool:
    """MOLECULE_EDIT_INDEX=1: the dLLM writes the index of the hole it will edit, read in one forward,
    instead of every candidate being scored with its own forward pass."""
    # A retired name would otherwise be ignored, and MOLECULE_SITE_MENU=0 would silently run the new
    # method under a command that meant the published one.
    for old, new in _RETIRED.items():
        if old in os.environ:
            raise ValueError(f"{old} was renamed to {new}")
    return os.environ.get("MOLECULE_EDIT_INDEX", "1").lower() in ("1", "true", "yes", "on")


def max_sites(task: str = "") -> int:
    from rl.molecule_tasks import switch
    count = int(switch("MOLECULE_EDIT_INDEX_K", "6", task))
    if not 2 <= count <= 9:
        raise ValueError("MOLECULE_EDIT_INDEX_K must be 2..9: one digit per index, and a menu of one is no choice")
    return count


def menu_width() -> int:
    """Indices the chooser needs tokens for: the widest menu any task in this run can produce.

    Each row still slices this list to its own menu, so a run whose tasks disagree on K (DelComponent
    lists nine, the rest six) must build the longer list or the wider menus lose their last indices.
    """
    from rl.molecule_tasks import enabled, overrides
    base = max_sites()
    if not enabled():
        return base
    widths = [int(row["MOLECULE_EDIT_INDEX_K"]) for row in overrides().values()
              if "MOLECULE_EDIT_INDEX_K" in row]
    return max([base] + widths)


def eval_pick() -> str:
    """MOLECULE_EDIT_INDEX_EVAL_PICK, test time only: model (its argmax), rule (menu[0], the window the
    published rule picks) or random (a fixed pseudo-random window). Training always samples."""
    value = os.environ.get("MOLECULE_EDIT_INDEX_EVAL_PICK", "model")
    if value not in ("model", "rule", "random"):
        raise ValueError("MOLECULE_EDIT_INDEX_EVAL_PICK must be model, rule or random")
    return value


def temperature() -> float:
    value = float(os.environ.get("MOLECULE_EDIT_INDEX_TEMP", "1.0"))
    if value <= 0:
        raise ValueError("MOLECULE_EDIT_INDEX_TEMP must be positive")
    return value


def _fields(canvas) -> dict:
    # ``answer`` is always written, even when empty, so that a run mixing tasks can concatenate rows
    # whose menus come from different rules: an outright deletion carries a molecule here and a
    # filling canvas does not, and Arrow refuses to align the two struct schemas otherwise.
    fields = {k: getattr(canvas, k) for k in ("left", "right", "budget", "excised", "rule", "source")}
    fields["answer"] = str(getattr(canvas, "answer", "") or "")
    return fields


def menu_identity(menu):
    """A menu as it identifies a row. An absent and an empty answer field are the same candidate, so
    a record written before that field was always stored still pairs with one written after."""
    blank = "answer"
    if not isinstance(menu, list):
        return menu
    return [{k: v for k, v in entry.items() if not (k == blank and not v)}
            if isinstance(entry, dict) else entry for entry in menu]


def candidates(row) -> list:
    """The menu this row carries, as EditCanvas objects in menu order."""
    from rl.molecule_edit import EditCanvas
    return [EditCanvas(**entry) for entry in (row.get(ROW_FIELD) or [])]


def menu_text(canvases, task: str = "") -> str:
    """The prompt block that lists the candidate sites, numbered from zero."""
    from rl.molecule_edit import deletes, grows, shrink_hint, shrinks
    if canvases and all(deletes(c) for c in canvases):
        lines = [f"{i}: {c.left}{{{c.excised}}}{c.right}" for i, c in enumerate(canvases)]
        return ("Candidate deletions, each showing in braces the fragment that would be removed:\n"
                + "\n".join(lines)
                + f"\n\nWrite the index of the deletion you choose between {MENU_OPEN} and {MENU_CLOSE}.")
    def tail(c):
        if deletes(c):
            # The header says a fragment is replaced, so a removal has to say that it is not.
            return ", removed outright and not replaced, so the molecule gets smaller"
        if grows(c):
            # A removal says what it does, so a window budgeted above what it excises says it too.
            from rl.molecule_canvas import heavy_atoms
            return (f", refilled with up to {c.budget} atoms in place of {heavy_atoms(c.excised)}"
                    ", so the molecule can get larger")
        if not shrinks(c):
            return ""
        if not shrink_hint(task):
            return f", refilled with at most {c.budget} atoms"
        # The cap is what makes the molecule smaller, so the menu says so instead of leaving the
        # model to count atoms. Which direction the task needs, and which site, are still its call.
        from rl.molecule_canvas import heavy_atoms
        return (f", refilled with at most {c.budget} atoms in place of {heavy_atoms(c.excised)}"
                ", so the molecule gets smaller")
    lines = [f"{i}: {c.left}{{{c.excised}}}{c.right}" + tail(c) for i, c in enumerate(canvases)]
    return ("Candidate edit sites, each showing in braces the fragment that would be replaced:\n"
            + "\n".join(lines)
            + f"\n\nWrite the index of the site you choose between {MENU_OPEN} and {MENU_CLOSE}, "
              "then fill the masked fragment of the answer canvas.")


def _cache_path():
    """Where menus are remembered between runs; proposing candidates costs ~200 ms per molecule."""
    import pathlib
    root = pathlib.Path(os.environ.get("MOLECULE_EDIT_INDEX_CACHE",
                                       pathlib.Path(__file__).resolve().parent.parent / "data" / "cache"))
    root.mkdir(parents=True, exist_ok=True)
    return root / "edit_index.jsonl"


def _cache():
    global _CACHE
    if _CACHE is None:
        _CACHE = {}
        path = _cache_path()
        if path.exists():
            import json
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    try:
                        key, value = json.loads(line)
                    except Exception:
                        continue
                    _CACHE[key] = value
    return _CACHE


def _key(source, task, instruction, added, removed):
    import hashlib
    from rl.molecule_edit import _STRUCTURE_TASKS, hole_fit, slack_settings
    # Property menus gained shrink sites under the same switch, so their cached menus are stale.
    from rl.molecule_tasks import row_task
    key_task = row_task({"molecule_task": task})
    fit = hole_fit(key_task) and ("shrink" if str(task) not in _STRUCTURE_TASKS else True)
    from rl.molecule_edit import blind_sub, del_pure
    if str(task) == "SubComponent" and blind_sub(key_task):
        fit = (fit, "blind")
    if str(task) == "DelComponent" and del_pure(key_task):
        fit = (fit, "delete", "capped")
    from rl.molecule_edit import property_delete
    if str(task) not in _STRUCTURE_TASKS and property_delete(key_task):
        fit = (fit, "property-delete")
    raw = repr((source, task, instruction, added, removed, max_sites(key_task), slack_settings(),
                fit, os.environ.get("MOLECULE_EDIT_TOKENIZER", "")))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def attach(row) -> str:
    """Store this row's menu on it and return the prompt block, or "" when there is nothing to choose."""
    import json
    from rl.molecule_edit import propose_candidates
    source = str(row.get("source_smiles") or "")
    task = str(row.get("molecule_task") or row.get("task") or "")
    if not source or not task:
        return ""
    from rl.molecule_tasks import row_task
    key_task = row_task(row)
    key = _key(source, task, row.get("instruction"), row.get("added_group"), row.get("removed_group"))
    cached = _cache().get(key)
    if cached is not None:
        from rl.molecule_edit import EditCanvas
        # Rebuilt through _fields so a menu cached before "answer" was always written still has the
        # same shape as a fresh one, which is what lets rows from different tasks concatenate.
        canvases = [EditCanvas(**entry) for entry in cached]
        row[ROW_FIELD] = [_fields(c) for c in canvases]
        if len(cached) < 2:
            return ""
        return menu_text(canvases, key_task)
    found = propose_candidates(source, task, instruction=row.get("instruction"),
                               added_group=row.get("added_group"),
                               removed_group=row.get("removed_group"), seed=0, k=max_sites(key_task))
    fields = [_fields(c) for c in found]
    _cache()[key] = fields
    try:
        with open(_cache_path(), "a", encoding="utf-8") as handle:
            handle.write(json.dumps([key, fields], ensure_ascii=False) + "\n")
    except OSError:
        pass
    if len(found) < 2:
        # One feasible site is not a decision; the rule's own canvas is used and nothing is listed.
        row[ROW_FIELD] = [_fields(c) for c in found]
        return ""
    row[ROW_FIELD] = [_fields(c) for c in found]
    return menu_text(found, key_task)


def index_token_ids(tokenizer, count):
    """Single-token ids for the indices 0..count-1, or None when any index is not one token."""
    key = (id(tokenizer), int(count))
    if key not in _TOKEN_IDS:
        ids = []
        for i in range(int(count)):
            pieces = tokenizer(str(i), add_special_tokens=False)["input_ids"]
            if len(pieces) != 1:
                ids = None
                break
            ids.append(int(pieces[0]))
        _TOKEN_IDS[key] = ids if ids and len(set(ids)) == len(ids) else None
    return _TOKEN_IDS[key]


def _decision_canvas(tokenizer, gen_length, mask_id):
    """(ids, slot) for the one-slot canvas the index is written into, or None when it does not fit."""
    encode = lambda text: list(tokenizer(text, add_special_tokens=False)["input_ids"])
    head, tail = encode(MENU_OPEN), encode(MENU_CLOSE)
    body = head + [int(mask_id)] + tail
    if len(body) > gen_length:
        return None
    pad = tokenizer.eos_token_id
    pad = int(mask_id if pad is None else pad)
    return body + [pad] * (gen_length - len(body)), len(head)


def index_logps(entry, prompt, score, row, grad=False):
    """Log-probabilities over this row's menu, read from the index slot of its decision canvas."""
    import torch
    from torch.utils.checkpoint import checkpoint
    from rl.molecule_canvas import SCORE_ROW
    ids = torch.as_tensor(entry["canvas"], device=prompt.device, dtype=torch.long).unsqueeze(0)

    def forward(ids, slot=int(entry["slot"]), choices=tuple(entry["choices"]), row=row):
        token = SCORE_ROW.set(row)
        try:
            logits = score(ids, 1)[0, prompt.shape[1]:]
            return logits[slot].float()[list(choices)]
        finally:
            SCORE_ROW.reset(token)

    if grad:
        values = checkpoint(forward, ids, use_reentrant=False)
    else:
        with torch.no_grad():
            values = forward(ids)
    if not bool(torch.isfinite(values).all()):
        raise FloatingPointError("Non-finite MoD site index scores")
    from rl.molecule_credit import mixed_logps
    return mixed_logps(values, entry["temperature"], entry.get('exploration', 0.0))


def chooser(rows, tokenizer, gen_length, mask_id, prompt, score, stats=None):
    """Pick each row's canvas from an index the model writes; returns (choose, records).

    One forward for the whole batch, against ``k`` single-row forwards per molecule when the site is
    scored by reconstruction likelihood. ``records`` feed the same decision loss as the other policy.
    """
    import torch
    from rl.molecule_canvas import SCORE_ROW

    # A row that reached the rollout without a stored menu still gets one, so the decision never
    # silently degrades to the rule's first candidate.
    menus = []
    for row in rows:
        menu = candidates(row)
        if not menu and not row.get(ROW_FIELD):
            attach(row)
            menu = candidates(row)
        menus.append(menu)
    layout = _decision_canvas(tokenizer, gen_length, mask_id)
    tokens = index_token_ids(tokenizer, menu_width())
    chosen = {i: (menu[0] if menu else None) for i, menu in enumerate(menus)}
    records = [None] * len(rows)
    live = [i for i, menu in enumerate(menus) if len(menu) > 1]
    if live and (layout is None or tokens is None):
        # Falling back to the rule's first candidate here would run the published site rule
        # under a run named for the index policy.
        raise ValueError("MoD edit index needs single-token indices and a decision canvas that fits")
    if live:
        ids, slot = layout
        canvas = torch.as_tensor([ids] * len(rows), device=prompt.device, dtype=torch.long)
        reset = SCORE_ROW.set(None)
        try:
            with torch.no_grad():
                logits = score(canvas, len(rows))[:, prompt.shape[1]:]
        finally:
            SCORE_ROW.reset(reset)
        greedy = EVAL_MODE.get()
        tau = temperature()
        from rl.molecule_credit import GENERATIONS, fills_per_site, validate_group, exploration, mixed_logps
        fills = 1 if greedy else fills_per_site()
        group = GENERATIONS.get()
        if fills > 1:
            validate_group(group, fills)
            if not group or len(rows) % group:
                raise ValueError('Nested MoD rollout requires complete local prompt groups')
            for start in range(0, len(rows), group):
                for j in range(start + 1, start + group):
                    if menus[j] != menus[start] or not torch.equal(prompt[j], prompt[start]):
                        raise ValueError('Nested MoD prompt/menu ordering does not match contiguous GRPO groups')
        eps = exploration()
        for i in live:
            anchor = i - (i % group) % fills if fills > 1 else i
            if anchor != i:
                chosen[i] = chosen[anchor]
                records[i] = dict(records[anchor], fill_replica=i-anchor)
                continue
            width = len(menus[i])
            choices = tokens[:width]
            values = logits[i, slot].float()[list(choices)]
            if not bool(torch.isfinite(values).all()):
                raise FloatingPointError("Non-finite MoD edit-index logits")
            logps = mixed_logps(values, tau, eps)
            taken = int(logps.argmax()) if greedy else int(torch.multinomial(logps.exp(), 1))
            pick = eval_pick() if greedy else "model"
            if pick == "rule":
                taken = 0
            elif pick == "random":
                import zlib
                taken = zlib.crc32(repr(menus[i]).encode()) % width
            from rl.molecule_replay import site_for
            recorded = site_for(rows[i])
            if recorded is not None:
                if not 0 <= recorded < width:
                    raise ValueError("Replay site is outside the current menu")
                taken = recorded   # replay holds the canvas fixed so only the revision policy differs
            chosen[i] = menus[i][taken]
            learned = (values / tau).log_softmax(-1)
            records[i] = dict(kind="index", canvas=ids, slot=slot, choices=choices,
                              uids=list(range(width)), temperature=tau,
                              taken_uid=taken, logp=float(logps[taken]), exploration=eps,
                              fills_per_site=fills, fill_replica=0,
                              site_group=(i % group) // fills if fills > 1 else i,
                              entropy=float(-(logps.exp() * logps).sum()),
                              top1=float(logps.exp().max()),
                              learned_entropy=float(-(learned.exp() * learned).sum()),
                              learned_top1=float(learned.exp().max()))
            if str(rows[i].get('molecule_task')) in ('MR', 'LogP', 'QED'):
                from rl.molecule import _direction
                from rl.molecule_edit import shrinks
                records[i]['direction'] = _direction(rows[i].get('instruction'))
                records[i]['shrink_taken'] = int(shrinks(menus[i][taken]))
                records[i]['shrink_prob'] = sum(float(logps[j].exp()) for j,c in enumerate(menus[i]) if shrinks(c))
    if stats is not None:
        decided = [e for e in records if e is not None]
        stats["edit_index_rows"] = len(decided)
        stats["edit_index_sizes"] = sum(len(m) for m in menus) / max(len(menus), 1)
        if decided:
            stats["site_logp_mean"] = sum(e["logp"] for e in decided) / len(decided)
            stats["edit_index_greedy"] = int(EVAL_MODE.get())
            stats['index_entropy'] = sum(e['entropy'] for e in decided) / len(decided)
            stats['index_top1'] = sum(e['top1'] for e in decided) / len(decided)
            stats['learned_index_entropy'] = sum(e['learned_entropy'] for e in decided) / len(decided)
            stats['learned_index_top1'] = sum(e['learned_top1'] for e in decided) / len(decided)
            stats['index_draws'] = sum(e.get('fill_replica', 0) == 0 for e in decided)
            stats['fills_per_site'] = sum(e.get('fills_per_site', 1) for e in decided) / len(decided)
            for direction in ('increase', 'decrease'):
                subset = [e for e in decided if e.get('direction') == direction]
                stats[f'index_{direction}_rows'] = len(subset)
                stats[f'index_{direction}_shrink_taken'] = sum(e['shrink_taken'] for e in subset)
                stats[f'index_{direction}_shrink_prob_sum'] = sum(e['shrink_prob'] for e in subset)

    def choose(index, source, task, row, occurrence):
        return chosen.get(index), ""

    return choose, records
