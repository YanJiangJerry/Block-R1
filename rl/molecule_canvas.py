"""Token canvas for source-anchored excision infilling.

Builds the seeded completion the diffusion sampler denoises: the source molecule is written into
the answer region and only one excised fragment is left masked, so the scaffold cannot be rewritten.
"""

from __future__ import annotations

import os
from contextvars import ContextVar
from typing import Any, Mapping, Sequence

ANSWER_OPEN = "<answer>\n"
ANSWER_CLOSE = "\n</answer>"
_VOCAB_MASKS = {}
# Remask rounds: token ids rejected at each reopened slot ([B, gen_length] or a stack of them, -1 = none), and the
# row offset of the chunk the sampler is drawing. Greedy decoding with unchanged context would
# otherwise write the same rejected token straight back.
SCORE_ROW = ContextVar("mod_score_row", default=None)
FORBID = ContextVar("mod_forbid", default=None)
FORBID_OFFSET = ContextVar("mod_forbid_offset", default=0)
# Observational provenance for newly recorded rollouts; not a resume identity key.
BAN_SUPPORT_VERSION = "stack_exhaustion_v2"
# (slot, token) pairs the grammar constraint ruled out since the counter was last reset.
GRAMMAR_RULED = ContextVar("mod_grammar_ruled", default=0)
# Slots whose every admissible token had already been tried, so the ban stack restored them all.
# Historical runs could not report this, which is why the frequency of the fallback was unknown.
FALLBACK_SLOTS = ContextVar("mod_fallback_slots", default=0)
# Deletion rows ([B] bool, indexed like FORBID): their hole slots take at most one heavy atom each,
# so a hole budgeted under the atoms it cut out cannot grow the molecule through tokens like CCCC.
ATOM_CAP = ContextVar("mod_atom_cap", default=None)
SHRINK_FIELD = "_mod_shrink"
_MULTI_ATOM = {}


def heavy_atoms(text: str) -> int:
    """Heavy atoms a piece of SMILES writes; Cl and Br are the only two letter atoms outside brackets."""
    import re
    return len(re.findall(r"Cl|Br|[BCNOPSFI]|[bcnops]", text))


def multi_atom_tokens(tokenizer, size, device):
    """Tokens that write two or more heavy atoms, such as ``CCCC`` or ``c1cc``."""
    import torch
    key = (id(tokenizer), size, str(device))
    if key not in _MULTI_ATOM:
        from rl.molecule_grammar import token_texts
        many = torch.zeros(size, dtype=torch.bool)
        for index, text in enumerate(token_texts(tokenizer)[:size]):
            many[index] = bool(text) and heavy_atoms(text) >= 2
        _MULTI_ATOM[key] = many.to(device)
    return _MULTI_ATOM[key]


def apply_atom_cap_loss(logits, targets, actions, cap, tokenizer, iterations=1):
    """Mirror shrink's one-heavy-atom token support in its diffusion loss.

    A sampled multi-atom target means the sampler's no-legal-alternative fallback was used at
    that slot; preserve its support, just as for the rejected-token fallback.
    """
    import torch
    many = multi_atom_tokens(tokenizer, logits.shape[-1], logits.device)
    active = cap.to(logits.device).repeat(iterations)[:, None] & actions.bool().repeat(iterations, 1)
    active = active & ~many[targets]
    ban = active[:, None, :, None] & many[None, None, None, :]
    return logits.masked_fill(ban, torch.finfo(logits.dtype).min)


def shrink_rows(rows, seeded, device):
    """[B] mask of the seeded rows ATOM_CAP holds to one atom a slot: deletions, and property rows
    whose chosen site shrinks (build_batch marks them), or None."""
    import torch
    from rl.molecule_edit import hole_fit
    if not hole_fit():
        return None
    count = len(rows)
    flags = [bool(seeded[index]) and (str(_row(row.get("molecule_task") or row.get("task"), index, count))
             == "DelComponent" or bool(row.get(SHRINK_FIELD))) for index, row in enumerate(rows)]
    return torch.tensor(flags, dtype=torch.bool, device=device) if any(flags) else None


def molecular_vocab(tokenizer, size, device):
    import re
    import torch
    key = (id(tokenizer), size, str(device))
    if key not in _VOCAB_MASKS:
        texts = tokenizer.batch_decode([[i] for i in range(len(tokenizer))], skip_special_tokens=False)
        allowed = torch.zeros(size, dtype=torch.bool, device=device)
        for i, text in enumerate(texts[:size]):
            if text and re.fullmatch(r"[A-Za-z0-9@+\-\[\]()=#$\/\\%.:*\s]+", text):
                allowed[i] = True
        allowed[[i for i in tokenizer.all_special_ids if 0 <= i < size]] = False
        _VOCAB_MASKS[key] = allowed
    return _VOCAB_MASKS[key]


def constrain_seed_logits(logits, seed, tokenizer, current=None):
    """Seeded holes accept molecular text and whitespace, never EOS or answer tags.

    ``current`` is the completion as it stands this step. Given it, the restriction also drops
    tokens whose SMILES bookkeeping could no longer be closed in the slots still masked -- see
    ``rl.molecule_grammar``. Without it only the static vocabulary restriction applies.
    """
    import torch
    if seed is None or tokenizer is None:
        return
    from rl.trainers.train_utils import get_mask_id, sanitize_logits_for_sampling
    # Check raw model health before applying a deliberate vocabulary restriction.
    clean = sanitize_logits_for_sampling(logits, context="MoD seeded generation")
    if clean is not logits:
        logits.copy_(clean)
    allowed = molecular_vocab(tokenizer, logits.shape[-1], logits.device)
    mask_id = get_mask_id(tokenizer=tokenizer)
    seeded = (seed != mask_id).any(dim=1)
    low = torch.finfo(logits.dtype).min
    logits.masked_fill_(seeded[:, None, None] & ~allowed[None, None, :], low)
    from rl.molecule_grammar import apply as apply_grammar, enabled as grammar_enabled
    if current is not None and grammar_enabled():
        GRAMMAR_RULED.set(GRAMMAR_RULED.get() + apply_grammar(
            logits, seed, current.to(logits.device), tokenizer, allowed, mask_id))
    cap = ATOM_CAP.get()
    if cap is not None:
        start = FORBID_OFFSET.get()
        rows = cap[start:start + seed.shape[0]].to(logits.device)
        slots = rows[:, None] & (seed.to(logits.device) == mask_id)
        if bool(slots.any()):
            many = multi_atom_tokens(tokenizer, logits.shape[-1], logits.device)
            index = slots.nonzero(as_tuple=True)
            picked = logits[index]
            # A slot whose every admissible token writes several atoms keeps them rather than none.
            keep = ((picked > low) & ~many[None, :]).any(dim=-1)
            picked.masked_fill_(many[None, :] & keep[:, None], low)
            logits[index] = picked
    forbid = FORBID.get()
    if forbid is not None:
        start = FORBID_OFFSET.get()
        # One layer per attempt already made at this slot. Revision rolls back to the best answer
        # between rounds, so without the earlier layers the second round would meet the identical
        # context and ban set as the first and, decoding greedily, write the identical failure.
        stack = forbid if forbid.dim() == 3 else forbid.unsqueeze(0)
        writable = seed.to(logits.device) == mask_id
        touched, restore = None, []
        for layer in stack:
            rows = layer[start:start + seed.shape[0]].to(logits.device)
            ban = (rows >= 0) & writable
            index = ban.nonzero(as_tuple=True)
            if not index[0].numel():
                continue
            restore.append((index, rows[index], logits[index[0], index[1], rows[index]].clone()))
            logits[index[0], index[1], rows[index]] = low
            touched = ban if touched is None else (touched | ban)
        # A slot whose every admissible token has been tried keeps them rather than decoding to
        # token 0, which is "!" in every supported tokenizer. Checked once, after the whole stack.
        if touched is not None and bool(touched.any()):
            where = touched.nonzero(as_tuple=True)
            stuck = (logits[where[0], where[1]] <= low).all(-1)
            if bool(stuck.any()):
                dead = {(int(a), int(b)) for a, b in zip(where[0][stuck], where[1][stuck])}
                FALLBACK_SLOTS.set(FALLBACK_SLOTS.get() + len(dead))
                # Undo in reverse order: a repeated ban saved an already-masked
                # value. The earliest snapshot must win for that token.
                for index, tokens, kept in reversed(restore):
                    keep = torch.tensor([(int(a), int(b)) in dead
                                         for a, b in zip(index[0], index[1])], device=logits.device)
                    if bool(keep.any()):
                        logits[index[0][keep], index[1][keep], tokens[keep]] = kept[keep]


def edit_enabled() -> bool:
    """MOLECULE_EDIT=1 switches rollouts from full regeneration to excision infilling."""
    return os.environ.get("MOLECULE_EDIT", "0").lower() in ("1", "true", "yes", "on")


def _row(value: Any, index: int, count: int) -> Any:
    if isinstance(value, (list, tuple)) and len(value) == count:
        return value[index]
    return value


def canvas_layout(tokenizer, canvas, gen_length: int, mask_id: int, prefix: str = ""):
    """(ids, hole positions, writable span) for one candidate, or None when it does not fit.

    ``writable`` is the slice of the completion a widened canvas may open: the molecule and the
    rule's hole, never the answer tags or the padding. Masking a tag cannot improve the molecule --
    a seeded row's logits are restricted to molecular characters, so the tag would be overwritten
    with chemistry and the answer would stop parsing. The bounds are read back from the tokenised
    pieces rather than assumed, and a piece that does not tokenise as its own prefix/suffix simply
    yields no room to widen on that side.
    """
    from rl.molecule_mumo import MultiCanvas, plan_layout
    encode = lambda text: list(tokenizer(text, add_special_tokens=False)["input_ids"])
    if isinstance(canvas, MultiCanvas):
        return plan_layout(tokenizer, canvas, gen_length, mask_id)
    from rl.molecule_edit import deletes
    if deletes(canvas) and canvas.answer:
        head, tail = encode(prefix + ANSWER_OPEN + canvas.answer), encode(ANSWER_CLOSE)
    else:
        head, tail = encode(prefix + ANSWER_OPEN + canvas.left), encode(canvas.right + ANSWER_CLOSE)
    # An outright deletion leaves no slot: its canvas already is the answer.
    budget = 0 if deletes(canvas) else max(int(canvas.budget), 1)
    body = head + [int(mask_id)] * budget + tail
    if len(body) > gen_length:
        return None
    pad = tokenizer.eos_token_id
    pad = int(mask_id if pad is None else pad)
    opening, closing = encode(prefix + ANSWER_OPEN), encode(ANSWER_CLOSE)
    start = len(opening) if head[:len(opening)] == opening else len(head)
    stop = (len(body) - len(closing) if closing and tail[len(tail) - len(closing):] == closing
            else len(head) + budget)
    return (body + [pad] * (gen_length - len(body)),
            tuple(range(len(head), len(head) + budget)), (start, max(stop, len(head) + budget)))


def canvas_ids(tokenizer, canvas, gen_length: int, mask_id: int, prefix: str = "") -> list[int] | None:
    """Lay one EditCanvas out as gen_length ids, or None when it does not fit.

    ``prefix`` is a legacy formatting hook. Learned policies keep categorical decisions separate
    from the completion and pass an empty prefix.
    """
    layout = canvas_layout(tokenizer, canvas, gen_length, mask_id, prefix)
    return None if layout is None else layout[0]


def build_batch(
    rows: Sequence[Mapping[str, Any]],
    tokenizer,
    gen_length: int,
    mask_id: int,
    device=None,
    step: int = 0,
    chooser=None,
):
    """Seeded canvases for a rollout batch.

    Rows that cannot be excised stay fully masked, which is the ordinary full-generation path.
    Returns (seed, seeded_flags, prefix_actions) or None when no row could be seeded.
    """
    import torch

    from rl.molecule_edit import propose_edit, shrinks

    count = len(rows)
    seed = torch.full((count, gen_length), int(mask_id), dtype=torch.long)
    seeded = [False] * count
    decided = torch.zeros((count, gen_length), dtype=torch.bool)
    # GRPO repeats each prompt num_generations times. Each repeat gets its own excision site, so the
    # group compares *where* to edit as well as what to write; a shared site leaves only the fill.
    repeats = {}
    for index, row in enumerate(rows):
        source = _row(row.get("source_smiles"), index, count)
        task = _row(row.get("molecule_task") or row.get("task"), index, count)
        if not source or not task:
            continue
        occurrence = repeats.get((source, task), 0)
        repeats[(source, task)] = occurrence + 1
        if chooser is not None:
            picked = chooser(index, str(source), str(task), row, occurrence)
            # Tuple returns preserve the legacy prefix hook; learned policies return an empty prefix.
            canvas, prefix = picked if isinstance(picked, tuple) else (picked, "")
            from rl.molecule_block import BlockCanvas
            if isinstance(canvas, BlockCanvas):
                # Already laid out over the answer region: its frozen tokens are the molecule as it
                # stands and its editable positions are the activated block.
                if len(canvas.tokens) != gen_length:
                    raise ValueError("A block canvas must be laid out over the whole answer region")
                ids = canvas.seed(mask_id).tolist()
            else:
                ids = None if canvas is None else canvas_ids(tokenizer, canvas, gen_length, mask_id, prefix)
            if ids is not None:
                seed[index] = torch.tensor(ids, dtype=torch.long)
                seeded[index] = True
                if shrinks(canvas) and isinstance(row, dict):
                    row[SHRINK_FIELD] = True
                if prefix:
                    # Legacy callers can mark generated prefix tokens as actions. Learned site
                    # decisions never use this hook.
                    span = len(tokenizer(prefix, add_special_tokens=False)["input_ids"])
                    decided[index, :span] = True
            continue
        try:
            canvas = propose_edit(
                str(source),
                str(task),
                instruction=_row(row.get("instruction"), index, count),
                added_group=_row(row.get("added_group"), index, count),
                removed_group=_row(row.get("removed_group"), index, count),
                seed=int(step) + 7919 * occurrence,
                tokenizer=tokenizer,
            )
        except Exception:
            canvas = None
        if canvas is None:
            continue
        ids = canvas_ids(tokenizer, canvas, gen_length, mask_id)
        if ids is None:
            continue
        seed[index] = torch.tensor(ids, dtype=torch.long)
        seeded[index] = True
        # A shrinking hole the rule proposed needs the same one atom a slot cap the chooser's does,
        # or a rule-site arm refills wider than the method it is the control for.
        if shrinks(canvas) and isinstance(row, dict):
            row[SHRINK_FIELD] = True
    if not any(seeded):
        return None
    if device is not None:
        seed, decided = seed.to(device), decided.to(device)
    return seed, seeded, decided


def _char_offsets(tokenizer, text):
    """(start, end) character span of each token of ``text``; prefix decoding when not fast."""
    if getattr(tokenizer, "is_fast", False):
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return [(int(a), int(b)) for a, b in encoded["offset_mapping"]]
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    bounds = [len(tokenizer.decode(ids[:i], skip_special_tokens=False)) for i in range(len(ids) + 1)]
    return list(zip(bounds[:-1], bounds[1:]))


def source_logits(model, prompt, canvas, tokenizer, prompt_mask=None, grad=False):
    """Logits for prompt+canvas through the training forward, so benchmark and policy agree.

    ``canvas`` may hold fewer or more rows than ``prompt``: site scoring batches one canvas per
    candidate, so the prompt is tiled to match.
    """
    import torch
    from rl.trainers.stable_drl_svpo import get_logits_spg
    from rl.trainers.train_utils import get_mask_id
    if prompt_mask is None:
        pad = getattr(tokenizer, "pad_token_id", None)
        prompt_mask = torch.ones_like(prompt, dtype=torch.bool) if pad is None else prompt.ne(pad)
    row = SCORE_ROW.get()
    if row is not None:
        prompt, prompt_mask = prompt[row:row + 1], prompt_mask[row:row + 1]
    rows = canvas.shape[0]
    if prompt.shape[0] != rows:
        repeat = -(-rows // prompt.shape[0])
        prompt = prompt.repeat(repeat, 1)[:rows]
        prompt_mask = prompt_mask.repeat(repeat, 1)[:rows]
    # no_grad, not inference_mode: inference tensors poison the module caches this model builds
    # lazily, and the next training forward then fails to save them for backward.
    context = torch.enable_grad() if grad else torch.no_grad()
    # Preserve mode across native/outer activation checkpoint recomputation. Switching eval/train
    # here makes LoRA dropout save a different tensor sequence on backward. Trainer disables
    # dropout for policy optimisation; inference callers already establish their own mode.
    with context:
        return get_logits_spg(model, torch.cat([prompt, canvas.to(prompt.device)], dim=1),
                              None, 0.0, get_mask_id(tokenizer=tokenizer, model=model),
                              prompt_mask=prompt_mask)


def _canvas_body(tokenizer, source, gen_length, mask_id):
    """(ids, molecule token offset, molecule token count, char spans) for one answer canvas."""
    head = tokenizer(ANSWER_OPEN, add_special_tokens=False)["input_ids"]
    tail = tokenizer(ANSWER_CLOSE, add_special_tokens=False)["input_ids"]
    pad = tokenizer.eos_token_id
    pad = int(mask_id if pad is None else pad)
    ids = tokenizer(source, add_special_tokens=False)["input_ids"]
    body = list(head) + list(ids) + list(tail)
    if len(body) > gen_length:
        return None
    return (body + [pad] * (gen_length - len(body)), len(head), len(ids),
            _char_offsets(tokenizer, source))


def span_scores(requests, tokenizer, gen_length, mask_id, prompt, score, chunk=8, grad=False):
    """Mean log p of each requested fragment when that fragment alone is masked out.

    One canvas per request: the source molecule with the candidate span replaced by mask slots. The
    score is how readily the model writes the original fragment back with both scaffolds visible, so
    a low score marks the fragment it would most willingly replace. Reading an *unmasked* position
    instead would only measure how well the model copies a token it can already see.
    On block causal backbones (LLaDA2, SDAR, TraDo) a hole attends only to its own and earlier
    attention blocks, so scaffold in later blocks does not inform the score.
    """
    import torch

    built, out = [], [None] * len(requests)
    for index, (source, begin, finish) in enumerate(requests):
        layout = _canvas_body(tokenizer, source, gen_length, mask_id)
        if layout is None:
            continue
        body, offset, count, offsets = layout
        slots = [i for i, (a, b) in enumerate(offsets)
                 if i < count and a < max(finish, begin + 1) and b > begin]
        if not slots:
            continue
        holed = list(body)
        for i in slots:
            holed[offset + i] = int(mask_id)
        built.append((index, holed, [offset + i for i in slots], [body[offset + i] for i in slots]))
    for at in range(0, len(built), chunk):
        batch = built[at:at + chunk]
        canvas = torch.tensor([row[1] for row in batch], dtype=torch.long, device=prompt.device)
        context = torch.enable_grad() if grad else torch.no_grad()
        with context:
            logits = score(canvas, len(batch))[:, prompt.shape[1]:, :]
            for row, (index, _, slots, targets) in enumerate(batch):
                # Gather first, soft-max after: a full [B, L, V] log_softmax is ~0.4 GB per row.
                picked = logits[row, slots].float().log_softmax(dim=-1)
                target = torch.tensor(targets, device=picked.device)
                value = picked.gather(1, target[:, None]).mean()
                out[index] = value if grad else float(value)
    return out


def model_chooser(rows, tokenizer, gen_length, mask_id, prompt, score, step, k=6, stats=None):
    """Pick each row's excision site by the model's own reading of the source molecule.

    The chemistry rules decide which spans may be cut; the model decides which one, scoring each
    candidate by how readily it would write that fragment back when the fragment is masked out.
    Rows with a single legal span need no ranking and are not scored.
    """
    from rl.molecule_edit import propose_candidates

    pools, requests = {}, []
    for index, row in enumerate(rows):
        source = str(row.get("source_smiles") or "")
        task = str(row.get("molecule_task") or row.get("task") or "")
        if (source, task) in pools or not source or not task:
            continue
        pool = propose_candidates(
            source, task, instruction=row.get("instruction"), added_group=row.get("added_group"),
            removed_group=row.get("removed_group"), seed=int(step), tokenizer=tokenizer, k=k)
        pools[(source, task)] = pool
        if len(pool) > 1:
            for canvas in pool:
                begin = len(canvas.left) - (1 if canvas.rule == "anchor:add" else 0)
                requests.append((canvas.source, begin, begin + len(canvas.excised)))
    ranked = {}
    if requests:
        scores = span_scores(requests, tokenizer, gen_length, mask_id, prompt, score)
        at = 0
        for key, pool in pools.items():
            if len(pool) <= 1:
                continue
            window = scores[at:at + len(pool)]
            at += len(pool)
            ranked[key] = sorted(range(len(pool)),
                                 key=lambda i: (float("inf") if window[i] is None else window[i], i))
    if stats is not None:
        stats["site_ranked_rows"] = len(ranked)
        stats["site_pool_rows"] = len(pools)

    def choose(index, source, task, row, occurrence):
        pool = pools.get((source, task)) or []
        if not pool:
            return None
        order = ranked.get((source, task))
        # GRPO's repeats walk down the ranking, so a group compares the model's preferred sites.
        return pool[(order or list(range(len(pool))))[occurrence % len(pool)]]

    return choose
