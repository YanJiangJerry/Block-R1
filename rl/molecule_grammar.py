"""Grammar constrained block diffusion: SMILES feasibility coupled to remaining mask capacity.

A masked diffusion canvas carries something an autoregressive decoder does not have: at every step
the number of slots still to be written is known. That turns SMILES bookkeeping into a *capacity*
question. A canvas state is

    C_t = (x_t, B, M_t, q_t)

with ``x_t`` the partially written completion, ``B`` the block, ``M_t`` the slots still masked, and
``q_t`` the syntactic state read off ``x_t`` -- open parenthesis depth, unclosed square brackets and
which ring labels have been used an odd number of times. A token is admissible only if ``q_t`` can
still be closed inside the ``|M_t|`` slots that remain, so the admissible set ``V(C_t, q_t)``
narrows as the canvas fills up. With one slot left and two parentheses open an atom is no longer a
legal choice; with no slot left, only a token that balances the molecule exactly is.

Two rules, both read off the measured failure modes of MoD rollouts. Among invalid answers, 15-32%
close a parenthesis that was never opened -- fatal the instant it is written, no capacity reasoning
needed -- and 16-26% leave one open at the end, having spent their last slots on atoms. On
DelComponent a further 38% leave a ring label unpaired. Together these are half of all invalid
answers on AddComponent and SubComponent and some 57% on DelComponent.

Both rules are *necessary* conditions for a valid completion to still exist, computed with upper
bounds on what the remaining slots could contribute, so a token is ruled out only when no
assignment of those slots could rescue it. Chemistry a counter cannot see -- valence,
kekulisation -- is deliberately out of scope and stays with Module B's post-hoc repair.
"""
from __future__ import annotations

import os

_TABLES = {}
_TEXTS = {}
_DIGITS = 10
_CHUNK = 64


def enabled() -> bool:
    """MOLECULE_GRAMMAR=1 narrows the sampler's vocabulary as the canvas fills up."""
    return os.environ.get("MOLECULE_GRAMMAR", "0").lower() in ("1", "true", "yes", "on")


def token_texts(tokenizer):
    """Surface string of every token id, cached: the vocabulary is scanned once per run."""
    key = id(tokenizer)
    if key not in _TEXTS:
        _TEXTS[key] = tokenizer.batch_decode([[i] for i in range(len(tokenizer))],
                                             skip_special_tokens=False)
    return _TEXTS[key]


def _pair_stats(text, opener, closer):
    """(net delta, lowest running prefix) of one bracket kind inside a single token."""
    depth, floor = 0, 0
    for char in text:
        depth += (char == opener) - (char == closer)
        floor = min(floor, depth)
    return depth, floor


def _ring_digits(text):
    """Ring-label digit counts in a token, skipping digits that are not ring labels.

    Digits inside ``[...]`` are charges, isotopes and hydrogen counts, and ``%nn`` is a two-digit
    label whose halves must not be counted as two separate labels. This only sees one token, so it
    can only strip a bracket atom the tokeniser kept whole; ``_state`` handles the rest.
    """
    import re
    stripped = re.sub(r"%\d{0,2}", "", re.sub(r"\[[^\]]*\]?", "", text))
    out = [0] * _DIGITS
    for char in stripped:
        # ASCII only: str.isdigit() also accepts the likes of U+2460, which SMILES never uses.
        if "0" <= char <= "9":
            out[ord(char) - ord("0")] += 1
    return out


def tables(tokenizer, allowed, device):
    """Per-token syntax contributions, plus the most one admissible token could contribute.

    The maxima are taken over ``allowed`` alone, because those are the only tokens the sampler can
    draw, and they are what makes the capacity bound sound rather than merely plausible.
    """
    import torch
    size = int(allowed.shape[0])
    key = (id(tokenizer), size, str(device))
    if key not in _TABLES:
        texts = token_texts(tokenizer)[:size]
        paren = torch.zeros(size, dtype=torch.int32)
        paren_floor = torch.zeros(size, dtype=torch.int32)
        square = torch.zeros(size, dtype=torch.int32)
        square_floor = torch.zeros(size, dtype=torch.int32)
        parity = torch.zeros((size, _DIGITS), dtype=torch.int32)
        # A token's digits are ring labels only if nothing outside the token could reinterpret
        # them. ``[NH2+]`` is routinely split into ``[NH``, ``2``, ``+]``, and that ``2`` is a
        # hydrogen count, not a ring bond -- measured on 7-9% of the benchmark's molecules. Such a
        # token is marked unsafe and the state machine ignores its digits while a bracket is open.
        safe = torch.zeros(size, dtype=torch.bool)
        for index, text in enumerate(texts):
            if not text:
                continue
            if "(" in text or ")" in text:
                paren[index], paren_floor[index] = _pair_stats(text, "(", ")")
            if "[" in text or "]" in text:
                square[index], square_floor[index] = _pair_stats(text, "[", "]")
            if any("0" <= char <= "9" for char in text):
                counts = _ring_digits(text)
                parity[index] = torch.tensor([value & 1 for value in counts], dtype=torch.int32)
            safe[index] = "%" not in text
        pick = allowed.cpu()
        reach = lambda values: max(int(values[pick].max()), 0) if bool(pick.any()) else 0
        _TABLES[key] = dict(
            paren=paren.to(device), paren_floor=paren_floor.to(device),
            square=square.to(device), square_floor=square_floor.to(device),
            parity=parity.to(device), safe=safe.to(device),
            open_paren=reach(paren), close_paren=reach(-paren),
            open_square=reach(square), close_square=reach(-square),
            pair_ring=reach(parity.sum(dim=1)),
        )
    return _TABLES[key]


def _state(ids, blank, table):
    """``q_t`` per row, plus the parenthesis and bracket depth left of every position.

    Masked slots contribute nothing yet, so the counters describe exactly the characters already
    committed -- the frozen scaffold included, since a canvas only ever masks part of a molecule.
    """
    import torch
    zero = torch.zeros_like(ids, dtype=torch.int32)
    paren = torch.where(blank, zero, table["paren"][ids])
    square = torch.where(blank, zero, table["square"][ids])
    before = lambda values: torch.cat(
        [torch.zeros_like(values[:, :1]), values.cumsum(dim=1)[:, :-1]], dim=1)
    brackets = before(square)
    # Digits only count as ring labels where no bracket atom is open around them and the token
    # itself is not half of a ``%nn`` label. Everywhere else they are charges, isotopes or
    # hydrogen counts that the tokeniser happened to split into their own token.
    ring = blank | (brackets > 0) | ~table["safe"][ids]
    parity = torch.where(ring[:, :, None], torch.zeros_like(ids[:, :, None], dtype=torch.int32),
                         table["parity"][ids]).sum(dim=1) & 1
    return dict(depth=before(paren), brackets=brackets, parity=parity,
                net_paren=paren.sum(dim=1), net_square=square.sum(dim=1))


def apply(logits, seed, current, tokenizer, allowed, mask_id):
    """Rule out tokens whose syntax could no longer be closed in the slots that remain.

    ``logits`` is edited in place over the canvas slots that are still masked; the sampler discards
    every other position anyway. A slot whose every admissible token would be ruled out is left
    alone: an all -inf row samples from noise and would poison the whole rollout.

    Returns how many (slot, token) pairs were ruled out, for the run's statistics. Only slots whose
    own top choice is infeasible are touched at all, so a canvas with nothing wrong is left exactly
    as the model wrote it.
    """
    import torch
    seeded = (seed != mask_id).any(dim=1)
    blank = current == mask_id
    open_slots = (seed == mask_id) & blank & seeded[:, None]
    if not bool(open_slots.any()):
        return 0
    table = tables(tokenizer, allowed, logits.device)
    state = _state(current, blank, table)
    rows, cols = open_slots.nonzero(as_tuple=True)
    # Slots still masked to the left of each slot could yet supply an opening bracket, so a closing
    # token is fatal only when they cannot rescue it.
    still_masked_left = (open_slots.cumsum(dim=1) - 1)[rows, cols]
    spare = open_slots.sum(dim=1)[rows] - 1
    low = torch.finfo(logits.dtype).min
    ruled = 0

    for at in range(0, rows.shape[0], _CHUNK):
        row = rows[at:at + _CHUNK]
        col = cols[at:at + _CHUNK]
        room = spare[at:at + _CHUNK][:, None]
        help_left = still_masked_left[at:at + _CHUNK]

        def floor_rule(depth, floors, reach):
            # Writing v here must not drive the depth below zero past any rescue on the left.
            headroom = depth[row, col] + help_left * reach
            return floors[None, :] + headroom[:, None] < 0

        def balance_rule(net, delta, reach_open, reach_close):
            # Whatever stays open after writing v must be closeable in the slots that remain.
            total = net[row][:, None] + delta[None, :]
            return (total > room * reach_close) | (-total > room * reach_open)

        ban = floor_rule(state["depth"], table["paren_floor"], table["open_paren"])
        ban |= balance_rule(state["net_paren"], table["paren"],
                            table["open_paren"], table["close_paren"])
        if table["open_square"] or table["close_square"]:
            ban |= floor_rule(state["brackets"], table["square_floor"], table["open_square"])
            ban |= balance_rule(state["net_square"], table["square"],
                                table["open_square"], table["close_square"])
        if table["pair_ring"]:
            # Labels left unpaired after writing v, as sum_d (p_d XOR g_vd) without an [n, V, 10]
            # intermediate: sum_d p_d + sum_d g_vd - 2 * <p, g_v>.
            here = state["parity"][row].to(torch.float32)
            other = table["parity"].to(torch.float32)
            odd = (here.sum(dim=1)[:, None] + other.sum(dim=1)[None, :]
                   - 2.0 * (here @ other.t()))
            # A slot inside an open bracket atom is writing a charge or a hydrogen count, so its
            # digits pair with nothing and the rule has no business there.
            inside = state["brackets"][row, col] > 0
            ban |= ~inside[:, None] & (odd > (room * table["pair_ring"]).to(torch.float32))

        live = allowed[None, :] & ~ban
        stuck = ~live.any(dim=1)
        if bool(stuck.any()):
            ban[stuck] = False
        if not bool(ban.any()):
            continue
        picked = logits[row, col]
        # Intervene only where the model was about to write something infeasible. Removing tokens
        # it was not going to choose anyway still renormalises the distribution, and the sampler
        # orders its commits by that probability -- so an idle ban silently reshuffles which slot
        # is written this step. Measured on LogP, where there is almost no counting error to
        # prevent, that reshuffling alone drove the invalid rate from 0.8% to 8.3%.
        doomed = ban.gather(1, picked.argmax(dim=1, keepdim=True)).squeeze(1)
        ban &= doomed[:, None]
        if not bool(ban.any()):
            continue
        ruled += int(ban.sum())
        picked = picked.masked_fill(ban, low)
        logits[row, col] = picked
    return ruled
