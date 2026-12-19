"""How close a malformed answer is to a parseable molecule.

A reward that scores every invalid SMILES as zero gives the policy no way to tell "one bracket
short" from "unrelated text", and it makes the revision module's return identically zero on the
failures it exists to fix: invalid -> still-invalid and invalid -> valid-but-unsuccessful both come
out 0 - 0. Grading the near-misses restores a gradient on unparseable answers. Only used with MOLECULE_REWARD=graded.
"""
from __future__ import annotations

import os
import re

_ALPHABET = re.compile(r"[A-Za-z0-9@+\-\[\]()=#$/\\%.*]")
_EDITS = "()123456"
_MAX_PROBE = 64


def enabled() -> bool:
    from rl.molecule import _reward_mode
    return _reward_mode() == "graded"


def weight() -> float:
    """Ceiling on what an unparseable answer can earn; well below any valid molecule's reward."""
    value = float(os.environ.get("MOLECULE_REPAIR_WEIGHT", "0.1"))
    if not 0.0 <= value <= 0.5:
        raise ValueError("MOLECULE_REPAIR_WEIGHT must lie in [0, 0.5]")
    return value


def _parses(text: str) -> bool:
    from rdkit import Chem, rdBase
    with rdBase.BlockLogs():
        return bool(text) and Chem.MolFromSmiles(text) is not None


def _single_edits(text: str, spots):
    for position in spots:
        yield text[:position] + text[position + 1:]
        for char in _EDITS:
            yield text[:position] + char + text[position:]
            yield text[:position] + char + text[position + 1:]
    opens, closes = text.count("("), text.count(")")
    yield text + ")" * max(0, opens - closes)
    yield "(" * max(0, closes - opens) + text


def distance(text) -> int | None:
    """Character edits needed to reach a parseable SMILES: 0, 1, 2, or None when further away.

    Only the locations the syntax scan already flags are probed, so the cost is bounded.
    """
    text = re.sub(r"\s+", "", str(text or ""))
    if not text:
        return None
    if _parses(text):
        return 0
    from rl.molecule_remask import suspect_characters
    try:
        spots = sorted(suspect_characters(text))
    except Exception:
        spots = []
    if not spots:
        spots = [i for i, char in enumerate(text) if not _ALPHABET.fullmatch(char)]
    spots = spots[:_MAX_PROBE]
    once = [candidate for candidate in _single_edits(text, spots) if candidate]
    if any(_parses(candidate) for candidate in once):
        return 1
    for candidate in once[: _MAX_PROBE]:
        if any(_parses(second) for second in _single_edits(candidate, spots[:8])):
            return 2
    return None


def partial_credit(text) -> float:
    """In [0, weight()]: how much an unparseable answer earns. A parseable one never comes here."""
    steps = distance(text)
    if steps is None:
        return 0.0
    return weight() / (1.0 + float(steps))
