"""Source-anchored excision infilling for the ``molecule`` domain.

Writes the source SMILES into the answer canvas, excises one chemically coherent
fragment and leaves a bounded run of mask slots in its place, so the sampler
refills a hole instead of regenerating the molecule.
"""

from __future__ import annotations

import os
import re
import zlib
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Sequence

from rl.molecule import (
    _GROUP_SMARTS,
    _canonical_smiles,
    _groups_from_instruction,
    _normalize_group,
)

_TOKENIZER_ID = "GSAI-ML/LLaDA-8B-Instruct"
_TOKENIZER_OVERRIDE = ContextVar("molecule_edit_tokenizer", default=None)
_TOKENIZER = None  # None = not tried, False = unavailable

_BOND_CHARS = "=#$-/\\:"
_ORGANIC_TWO = ("Cl", "Br")
_ORGANIC_ONE = set("BCNOSPFI") | set("bcnops") | {"*"}
_MAX_REPAIR_STEPS = 24

# Typical token width of each group's span, used to size a hole without FIT or when no fragment is listed.
_GROUP_TOKENS = {
    "aldehyde": 3,
    "amide": 6,
    "amine": 1,
    "anhydride": 16,
    "benzene_ring": 9,
    "borane": 2,
    "carboxyl": 6,
    "disulfide": 3,
    "ester": 5,
    "halo": 2,
    "hydroxyl": 2,
    "ketone": 5,
    "nitrile": 4,
    "nitro": 10,
    "sulfide": 1,
    "sulfone": 8,
    "sulfoxide": 7,
    "thioether": 1,
    "thiol": 1,
}
_DEFAULT_GROUP_TOKENS = 4

# SMILES spelling of each group, for the fixed name reference in MoD's prompt.
_GROUP_FRAGMENT = {
    "aldehyde": "C=O",
    "amide": "C(N)=O",
    "amine": "N",
    "anhydride": "C(=O)OC=O",
    "benzene_ring": "c1ccccc1",
    "borane": "B",
    "carboxyl": "C(=O)O",
    "disulfide": "SSC",
    "ester": "C(=O)OC",
    "halo": "F",
    "hydroxyl": "O",
    "ketone": "C(C)=O",
    "nitrile": "C#N",
    "nitro": "[N+](=O)[O-]",
    "sulfide": "SC",
    "sulfone": "S(C)(=O)=O",
    "sulfoxide": "S(C)=O",
    "thioether": "SC=C",
    "thiol": "S",
}

# Match positions that are the group itself; the rest are SMARTS context atoms
# (the ring or chain carbon it hangs off) and stay in the frozen scaffold.
_GROUP_CORE = {
    "aldehyde": (0, 1),
    "ketone": (1, 2),
    "ester": (1, 2, 3),
    "amide": (0, 1, 2),
    "nitro": (0,),
    "thioether": (0,),
}

_SLACK_BASE = 4
_SLACK_FRAC = 0.5
_BUDGET_CAP = 32
_MAX_HOLE_FRACTION = 0.5
_STRUCTURE_HOLE_FRACTION = 0.8
_MAX_ROOT_RETRIES = 12
_STRUCTURE_TASKS = ("AddComponent", "DelComponent", "SubComponent")


@dataclass
class EditCanvas:
    """One frozen scaffold with a single bounded hole."""

    left: str
    right: str
    budget: int
    excised: str
    rule: str
    source: str
    # An outright deletion's molecule, hydrogens restored; empty for a canvas the model fills.
    answer: str = ""


def _rd():
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    return Chem


def _tokenizer():
    """Cached backbone tokenizer (MOLECULE_EDIT_TOKENIZER, LLaDA by default), None when it cannot be loaded offline."""
    global _TOKENIZER
    if _TOKENIZER_OVERRIDE.get() is not None:
        return _TOKENIZER_OVERRIDE.get()
    if _TOKENIZER is None:
        name = os.environ.get("MOLECULE_EDIT_TOKENIZER", _TOKENIZER_ID)
        try:
            from transformers import AutoTokenizer
            from rl.hub_revisions import get_hub_revision, local_remote_code_snapshot, normalize_model_path

            # The pinned commit, as the policy loads it: LLaDA2.1's main snapshot has no tokenizer.
            # LLaDA2.2's dotted repo name breaks remote code imports, so it loads from the snapshot path.
            revision = get_hub_revision(name)
            path = local_remote_code_snapshot(name, revision)
            _TOKENIZER = AutoTokenizer.from_pretrained(
                path,
                revision=revision if path == normalize_model_path(name) else None,
                local_files_only=True,
                trust_remote_code=True,
            )
        except Exception as error:
            if os.environ.get("MOLECULE_EDIT_TOKENIZER"):
                # Hole widths would silently fall back to character estimates for this model.
                raise RuntimeError(f"MOLECULE_EDIT_TOKENIZER={name} cannot be loaded offline: {error}") from error
            _TOKENIZER = False
    return _TOKENIZER or None


def _offsets(text: str) -> list[tuple[int, int]]:
    """Character spans of the LLaDA tokens of ``text``; [] when unavailable."""
    tokenizer = _tokenizer()
    if tokenizer is None or not getattr(tokenizer, "is_fast", False):
        return []
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return [(int(a), int(b)) for a, b in encoded["offset_mapping"] if b > a]


def _token_width(text: str) -> int:
    tokenizer = _tokenizer()
    if tokenizer is None:
        return max(1, round(len(text) / 1.6)) if text else 0
    return len(tokenizer.encode(text, add_special_tokens=False))


class _Layout:
    """Character-level view of one SMILES: atom units, ring pairs, parentheses."""

    def __init__(self, smiles: str, strict: bool = True):
        self.smiles = smiles
        self.strict = strict
        self.units: list[tuple[int, int]] = []
        self.ring_partner: dict[int, int] = {}
        self.paren: dict[int, int] = {}
        self.unpaired = 0
        self._scan()

    def _scan(self) -> None:
        smiles, index, length = self.smiles, 0, len(self.smiles)
        stack: list[int] = []
        open_rings: dict[int, int] = {}
        while index < length:
            char = smiles[index]
            if char == "(":
                stack.append(index)
                index += 1
                continue
            if char == ")":
                if not stack:
                    if self.strict:
                        raise ValueError("unbalanced parenthesis")
                    self.unpaired += 1
                    index += 1
                    continue
                opened = stack.pop()
                self.paren[opened] = index
                self.paren[index] = opened
                index += 1
                continue
            if char in _BOND_CHARS or char == ".":
                index += 1
                continue
            start = index
            if char == "[":
                closing = smiles.find("]", index)
                if closing < 0:
                    if self.strict:
                        raise ValueError("unterminated bracket atom")
                    self.unpaired += 1
                    return
                index = closing + 1
            elif smiles[index : index + 2] in _ORGANIC_TWO:
                index += 2
            elif char in _ORGANIC_ONE:
                index += 1
            elif self.strict:
                raise ValueError(f"unexpected SMILES character {char!r}")
            else:
                self.unpaired += 1
                index += 1
                continue
            index = self._consume_rings(index, open_rings)
            self.units.append((start, index))
        if stack or open_rings:
            if self.strict:
                raise ValueError("unclosed branch or ring in source SMILES")
            self.unpaired += len(stack) + len(open_rings)

    def _consume_rings(self, index: int, open_rings: dict[int, int]) -> int:
        smiles, length = self.smiles, len(self.smiles)
        while index < length:
            cursor = index + 1 if smiles[index] in _BOND_CHARS else index
            if cursor < length and smiles[cursor] == "%" and smiles[cursor + 1 : cursor + 3].isdigit():
                number, position, index = int(smiles[cursor + 1 : cursor + 3]), cursor, cursor + 3
            elif cursor < length and smiles[cursor].isdigit():
                number, position, index = int(smiles[cursor]), cursor, cursor + 1
            else:
                break
            partner = open_rings.pop(number, None)
            if partner is None:
                open_rings[number] = position
            else:
                self.ring_partner[partner] = position
                self.ring_partner[position] = partner
        return index

    def unit_of(self, position: int) -> tuple[int, int] | None:
        for start, end in self.units:
            if start <= position < end:
                return start, end
        return None


def _snap_units(layout: _Layout, span: tuple[int, int]) -> tuple[int, int]:
    start, end = span
    left = layout.unit_of(start)
    if left is not None:
        start = left[0]
    right = layout.unit_of(end - 1)
    if right is not None:
        end = max(end, right[1])
    return start, end


def _repair(layout: _Layout, span: tuple[int, int], collapse: bool = True) -> tuple[int, int]:
    """Grow the span to a fixpoint: whole atom units, both halves of every ring
    closure, matched parentheses, no leading bond, collapsed whole branches.

    ``collapse`` swallows the branch parentheses, which deletion wants so an empty refill leaves
    no ``()``. Substitution must keep them in the scaffold or the refill lands on the backbone.
    """
    smiles = layout.smiles
    start, end = span
    for _ in range(_MAX_REPAIR_STEPS):
        previous = (start, end)
        start, end = _snap_units(layout, (start, end))
        for position, partner in layout.ring_partner.items():
            if start <= position < end and not start <= partner < end:
                unit = layout.unit_of(partner)
                low, high = unit if unit else (partner, partner + 1)
                start, end = min(start, low), max(end, high)
        for position in range(start, end):
            if smiles[position] == "(":
                end = max(end, layout.paren[position] + 1)
            elif smiles[position] == ")":
                start = min(start, layout.paren[position])
        while start > 0 and smiles[start - 1] in _BOND_CHARS:
            start -= 1
        if collapse and start > 0 and smiles[start - 1] == "(" and layout.paren.get(start - 1) == end:
            start, end = start - 1, end + 1
        if (start, end) == previous:
            return start, end
    return start, end


def _span_tokens(offsets: Sequence[tuple[int, int]], span: tuple[int, int], text: str) -> int:
    """Whole LLaDA tokens of the source the span covers; the hole must fit them all."""
    start, end = span
    if end <= start:
        return 0
    if not offsets:
        return _token_width(text[start:end])
    return sum(1 for low, high in offsets if low < end and high > start)


def _atom_spans(molecule, smiles: str, layout: _Layout) -> list[tuple[int, int]] | None:
    """Map each RDKit atom index to its character unit via _smilesAtomOutputOrder."""
    try:
        order = [int(part) for part in molecule.GetProp("_smilesAtomOutputOrder").strip("[],").split(",") if part]
    except Exception:
        return None
    if len(order) != len(layout.units) or len(order) != molecule.GetNumAtoms():
        return None
    spans: list[tuple[int, int]] = [(0, 0)] * molecule.GetNumAtoms()
    for position, atom_index in enumerate(order):
        spans[atom_index] = layout.units[position]
    return spans


def _group_matches(molecule, name: str) -> list[tuple[int, ...]]:
    Chem = _rd()
    pattern = _GROUP_SMARTS.get(name)
    if not pattern:
        return []
    matches = list(molecule.GetSubstructMatches(Chem.MolFromSmarts(pattern)))
    if name == "sulfide":
        # Mirror _group_count: a disulfide sulfur is not a deletable sulfide.
        paired = {atom for match in molecule.GetSubstructMatches(Chem.MolFromSmarts(_GROUP_SMARTS["disulfide"])) for atom in match}
        matches = [match for match in matches if not set(match) & paired]
    return matches


def _core_atoms(molecule, name: str, match: Sequence[int]) -> list[int]:
    """Group atoms minus the SMARTS context atoms, plus the pendant atoms a
    recursive SMARTS (nitro, sulfone) matches but never reports."""
    core = [match[i] for i in _GROUP_CORE.get(name, range(len(match))) if i < len(match)]
    inside = set(match)
    pendant = [
        neighbour.GetIdx()
        for index in core
        for neighbour in molecule.GetAtomWithIdx(index).GetNeighbors()
        if neighbour.GetDegree() == 1 and neighbour.GetIdx() not in inside
    ]
    return core + pendant


def _match_span(match: Sequence[int], spans: Sequence[tuple[int, int]]) -> tuple[int, int]:
    return min(spans[i][0] for i in match), max(spans[i][1] for i in match)


def _group_width(name: Any, task: str = "") -> int:
    group = _group_name(name)
    if hole_fit(task):
        fragment = _GROUP_FRAGMENT.get(group)
        if fragment:
            return max(1, _token_width(fragment))
    return _GROUP_TOKENS.get(group, _DEFAULT_GROUP_TOKENS)


def _group_name(value: Any) -> str:
    """Normalised group name; csv/pandas blanks ("", nan) become empty."""
    name = _normalize_group(value)
    return "" if name in ("", "nan", "none") else name


def slack_settings() -> list:
    """MOLECULE_EDIT_SLACK_BASE/FRAC: room a hole gets beyond what it has to hold.

    The model fills whatever it is given -- measured on AddComponent, the heavy atoms it adds track
    the slot count almost exactly -- so the room left over is what a short group drowns in.
    """
    base = int(os.environ.get("MOLECULE_EDIT_SLACK_BASE", _SLACK_BASE))
    frac = float(os.environ.get("MOLECULE_EDIT_SLACK_FRAC", _SLACK_FRAC))
    if base < 0 or frac < 0:
        raise ValueError("MoD hole slack must not be negative")
    # A list, not a tuple: this goes into the checkpoint identity, and a tuple read back out of
    # JSON is a list, which would never compare equal and would refuse every resume.
    return [base, frac]


# Rule suffix of a site whose hole refills under what it excises, on a task that may also grow.
SHRINK_RULE = ":shrink"
GROW_RULE = ":grow"
# Slots a growing window gets above the atoms it excises.
_GROW_SLOTS = 3


def grows(canvas) -> bool:
    return str(getattr(canvas, "rule", "")).endswith(GROW_RULE)


def shrinks(canvas) -> bool:
    return str(getattr(canvas, "rule", "")).endswith(SHRINK_RULE)


# Rule suffix of a site whose fragment is deleted outright, leaving no slot to fill.
DELETE_RULE = ":delete"


def deletes(canvas) -> bool:
    return str(getattr(canvas, "rule", "")).endswith(DELETE_RULE)


def _switch(name: str, default: str, task: str = "") -> str:
    """A task's own value for a switch under MFM, else the environment. See rl/molecule_tasks.py."""
    from rl.molecule_tasks import switch
    return switch(name, default, task)


def property_grow(task: str = "") -> bool:
    """MOLECULE_EDIT_PROPERTY_GROW=1: a property menu also offers windows budgeted above the atoms
    they excise, so raising a property has an action that expresses it.

    The menu already carries two ways to make a molecule smaller, shrinking windows and outright
    removal, and none to make it larger: every other window is budgeted at the span plus slack.
    That asymmetry is what the decrease direction was given in 2026-10-21 and the increase one was
    not, and MR asks for both.
    """
    return _switch("MOLECULE_EDIT_PROPERTY_GROW", "0", task) == "1"


def property_delete(task: str = "") -> bool:
    """MOLECULE_EDIT_PROPERTY_DELETE=1: a property menu also offers removing a fragment outright.
    Leaving a hole empty is what lowers MR or MW, and a refilling hole cannot express it."""
    return _switch("MOLECULE_EDIT_PROPERTY_DELETE", "0", task) == "1"


def shrink_hint(task: str = "") -> bool:
    """MOLECULE_EDIT_SHRINK_HINT=1: a shrinking site says in the menu that it makes the molecule
    smaller. The deletion menu already names its effect; this gives the property menu the same."""
    return _switch("MOLECULE_EDIT_SHRINK_HINT", "0", task) == "1"


def del_pure(task: str = "") -> bool:
    """MOLECULE_EDIT_DEL_PURE=1: a deletion site removes its fragment outright, with nothing to fill,
    so DelComponent is decided by which site the model picks (module A) alone."""
    return _switch("MOLECULE_EDIT_DEL_PURE", "0", task) == "1"


def blind_sub(task: str = "") -> bool:
    """MOLECULE_EDIT_BLIND_SUB=1: substitution sites are the instruction independent ones deletion
    uses. A hole aimed at the named group, filled from the group table, is the answer by rule alone."""
    return _switch("MOLECULE_EDIT_BLIND_SUB", "1", task) == "1"


def hole_fit(task: str = "") -> bool:
    """MOLECULE_EDIT_FIT: size every hole to the edit the task asks for.

    A deletion hole refills under the atoms it excises at one heavy atom a slot, a property task is
    offered such shrinking sites next to its usual ones, and a named group's hole holds what that
    group tokenises to. Without it no hole is ever smaller than what it cut out, so no fill makes
    the molecule shrink (lower MR, higher QED, a deletion), and a group hole runs wide enough that
    filling it overshoots the group.
    """
    return _switch("MOLECULE_EDIT_FIT", "1", task) == "1"


def _slack(width: int) -> int:
    base, frac = slack_settings()
    return base + round(frac * width)


def _clamp(budget: float, scale: float) -> int:
    return max(1, min(_BUDGET_CAP, int(round(float(budget) * float(scale)))))


def _pick(candidates: list, source: str, seed: int):
    """Deterministic choice spread over molecules, stable across processes."""
    offset = zlib.crc32(source.encode("utf-8")) + int(seed) * 2654435761
    return candidates[offset % len(candidates)]


def _candidate(layout: _Layout, span, offsets, source: str, limit: int, collapse: bool = True):
    """Repair a raw span and return (span, token width), or None when unusable."""
    start, end = _repair(layout, span, collapse=collapse)
    if end <= start or (start <= 0 and end >= len(source)):
        return None
    width = _span_tokens(offsets, (start, end), source)
    return None if width > limit else ((start, end), width)


def _span_atoms(spans, span) -> int:
    """Heavy atoms whose characters lie inside a span."""
    start, end = span
    return sum(1 for a_start, a_end in spans if a_start >= start and a_end <= end)


def _property_candidates(molecule, smiles: str, layout: _Layout, spans) -> list[tuple[int, int, str]]:
    """Functional groups, terminal substituents and parenthesised branches."""
    found: dict[tuple[int, int], str] = {}
    for name in sorted(_GROUP_SMARTS):
        for match in _group_matches(molecule, name):
            found.setdefault(_match_span(_core_atoms(molecule, name, match), spans), f"group:{name}")
    for atom in molecule.GetAtoms():
        if atom.GetDegree() == 1:
            found.setdefault(spans[atom.GetIdx()], "terminal")
    for position, partner in layout.paren.items():
        if smiles[position] == "(" and partner > position + 1:
            found.setdefault((position + 1, partner), "branch")
    return [(start, end, rule) for (start, end), rule in found.items()]


def propose_edit(smiles, task, instruction=None, added_group=None,
                 removed_group=None, seed=0, budget_scale=1.0, tokenizer=None):
    """Returns EditCanvas or None."""
    token = _TOKENIZER_OVERRIDE.set(tokenizer)
    try:
        return _propose(smiles, task, instruction, added_group, removed_group, seed, budget_scale)
    except Exception:
        return None
    finally:
        _TOKENIZER_OVERRIDE.reset(token)


def _propose(smiles, task, instruction, added_group, removed_group, seed, scale):
    Chem = _rd()
    canonical = _canonical_smiles(smiles)
    if not canonical:
        return None
    molecule = Chem.MolFromSmiles(canonical)
    if molecule is None:
        return None
    task = str(task or "")
    added = removed = ""
    if task in _STRUCTURE_TASKS:
        parsed_added, parsed_removed = _groups_from_instruction(task, str(instruction or ""))
        added = _group_name(added_group) or parsed_added or ""
        removed = _group_name(removed_group) or parsed_removed or ""
        if task != "AddComponent" and not removed:
            return None
    # A group's atoms can be split across the default writing (the carbonyl O of an
    # amide is written first); rerooting the string brings them back together and
    # also turns an end-of-string hole into a two sided one.
    fallback = None
    for root in [None] + _roots(molecule):
        view = _view(Chem, molecule, root)
        if view is None:
            continue
        source, layout, spans = view
        offsets = _offsets(source)
        # Deletion opens the generic hole, not one aimed at the named group: a hole cut around the
        # group and closed up is already the answer, so the model would have nothing left to do.
        if task == "DelComponent" and del_pure(task):
            canvas = _deletion_canvas(molecule, source, layout, spans, offsets, canonical, seed)
            if canvas is not None:
                return canvas
            continue
        if task in ("DelComponent", "LogP", "MR", "QED") or task not in _STRUCTURE_TASKS:
            canvas = _property_canvas(molecule, source, layout, spans, offsets, seed, scale,
                                      shrink=task == "DelComponent" and hole_fit(task),
                                      offer_shrink=task != "DelComponent" and hole_fit(task),
                                      offer_delete=task != "DelComponent" and property_delete(task),
                                      offer_grow=task != "DelComponent" and property_grow(task))
        elif task == "AddComponent":
            canvas = _add_canvas(molecule, source, spans, added, seed, scale)
        elif task == "SubComponent" and blind_sub(task):
            canvas = _blind_sub_canvas(molecule, source, layout, spans, offsets, added, removed, seed, scale)
        elif task in _STRUCTURE_TASKS:
            canvas = _group_canvas(molecule, source, layout, spans, offsets, task, added, removed, seed, scale)
        else:
            canvas = _property_canvas(molecule, source, layout, spans, offsets, seed, scale)
        if canvas is not None and two_sided(canvas):
            return canvas
        fallback = fallback or canvas
    return fallback


def _view(Chem, molecule, root):
    """One writing of the molecule plus its character layout and atom spans."""
    text = (
        Chem.MolToSmiles(molecule, canonical=True)
        if root is None
        else Chem.MolToSmiles(molecule, rootedAtAtom=int(root), canonical=True)
    )
    try:
        layout = _Layout(text)
    except ValueError:
        return None
    spans = _atom_spans(molecule, text, layout)
    return (text, layout, spans) if spans is not None else None


def _roots(molecule) -> list[int]:
    count = molecule.GetNumAtoms()
    step = max(1, count // _MAX_ROOT_RETRIES)
    return list(range(0, count, step))[:_MAX_ROOT_RETRIES]


def _choose(ranked, source: str, seed: int):
    """Prefer a genuinely two sided hole; fall back to an edge one."""
    interior = [item for item in ranked if item[0][0] > 0 and item[0][1] < len(source)]
    return _pick(interior or ranked, source, seed)


def _deletion_entries(molecule, source, layout, spans, offsets):
    """(span, 0, rule+DELETE_RULE) for every span whose removal leaves one valid, different molecule."""
    limit = max(4, int(_STRUCTURE_HOLE_FRACTION * _span_tokens(offsets, (0, len(source)), source)))
    canonical, seen, out = _canonical_smiles(source), set(), []
    for start, end, rule in sorted(_property_candidates(molecule, source, layout, spans)):
        for collapse in (True, False):
            chosen = _candidate(layout, (start, end), offsets, source, limit, collapse=collapse)
            if chosen is None:
                continue
            (left, right), _ = chosen
            result = _capped(_rd(), source[:left] + source[right:], molecule)
            if result and result not in seen and _canonical_smiles(result) != canonical:
                seen.add(result)
                out.append(((left, right), 0, rule + DELETE_RULE))
    return out


def _property_canvas(molecule, source, layout, spans, offsets, seed, scale, shrink=False,
                     offer_shrink=False, offer_delete=False, offer_grow=False):
    """Open a hole over a functional group, terminal substituent or branch.

    ``shrink`` budgets the hole under the heavy atoms it excises, so the molecule comes out smaller
    whatever the model writes. ``offer_shrink`` lists such sites (rule suffix SHRINK_RULE) beside
    the usual ones, so the model also decides whether to shrink. Which candidate goes is its call.
    """
    entries = _property_entries(molecule, source, layout, spans, offsets, shrink)
    if offer_shrink:
        entries += [(span, budget, rule + SHRINK_RULE) for span, budget, rule
                    in _property_entries(molecule, source, layout, spans, offsets, True)]
    if offer_grow:
        entries += [(span, budget, rule + GROW_RULE) for span, budget, rule
                    in _property_entries(molecule, source, layout, spans, offsets, False, grow=True)]
    if offer_delete:
        entries += _deletion_entries(molecule, source, layout, spans, offsets)
    if not entries:
        return None
    (start, end), budget, rule = _choose(entries, source, seed)
    if rule.endswith(DELETE_RULE):
        # An outright removal is the finished molecule, so it carries its answer and keeps no slot.
        answer = _capped(_rd(), source[:start] + source[end:], molecule)
        if answer is None:
            return None
        return EditCanvas(source[:start], source[end:], 0, source[start:end], rule, source, answer)
    return EditCanvas(source[:start], source[end:], _clamp(budget, scale),
                      source[start:end], rule, source)


def _property_entries(molecule, source, layout, spans, offsets, shrink, grow=False):
    """(span, budget, rule) for every usable site, budgets before scaling."""
    # A shrinking span is refilled far smaller than it is, so it may cover more of the molecule.
    fraction = _STRUCTURE_HOLE_FRACTION if shrink else _MAX_HOLE_FRACTION
    limit = max(4, int(fraction * _span_tokens(offsets, (0, len(source)), source)))
    ranked = []
    for start, end, rule in sorted(_property_candidates(molecule, source, layout, spans)):
        # Keep the branch wrapper in the scaffold so a refill substitutes rather than bridges.
        picks = [_candidate(layout, (start, end), offsets, source, limit, collapse=False)]
        if shrink:
            # Taking the wrapper too lets a blank refill delete outright, where keeping it only
            # ever substitutes. Offering both leaves the menu as long as it is without shrinking.
            picks.append(_candidate(layout, (start, end), offsets, source, limit, collapse=True))
        for chosen in picks:
            if chosen is not None:
                ranked.append((chosen[0], chosen[1], rule))
    unique = sorted({span: (span, width, rule) for span, width, rule in reversed(ranked)}.values())
    if shrink:
        # One slot under the heavy atoms excised, each slot holding one atom (ATOM_CAP), so any
        # refill comes out smaller. A single atom span shrinks only when left blank: last resort.
        sized = [(span, max(1, _span_atoms(spans, span) - 1), rule) for span, _, rule in unique]
        return [entry for entry in sized if _span_atoms(spans, entry[0]) >= 2] or sized
    if grow:
        # The mirror of shrinking: slots above the atoms excised, so any refill that uses them comes
        # out larger. ATOM_CAP is not applied to these, since one atom a slot is what bounds growth.
        return [(span, _span_atoms(spans, span) + _GROW_SLOTS, rule) for span, _, rule in unique]
    return [(span, width + _slack(width), rule) for span, width, rule in unique]


def _capped(Chem, text, molecule):
    """``text`` with hydrogens restored where the deletion left an atom a bond short, as removing a
    group means. A bracket atom such as [C@@H] keeps its written H count, so it would else be a
    radical. None unless the result is one valid molecule."""
    out = Chem.MolFromSmiles(text)
    if out is None:
        return None
    radicals = lambda mol: sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
    if radicals(out) > radicals(molecule):
        out = Chem.RWMol(out)
        for atom in out.GetAtoms():
            if atom.GetNumRadicalElectrons():
                atom.SetNumRadicalElectrons(0)
                atom.SetNoImplicit(False)
                atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        try:
            Chem.SanitizeMol(out)
        except Exception:
            return None
    smiles = Chem.MolToSmiles(out)
    return smiles if "." not in smiles and Chem.MolFromSmiles(smiles) is not None else None


def _deletion_canvas(molecule, source, layout, spans, offsets, canonical, seed):
    """One instruction independent site removed outright: no slot is left, so nothing is filled.

    Every functional group, terminal atom and branch is tried with and without its branch wrapper and
    kept when what remains is one valid molecule. Sites that leave the same molecule are one action.
    """
    limit = max(4, int(_STRUCTURE_HOLE_FRACTION * _span_tokens(offsets, (0, len(source)), source)))
    found = {}
    for start, end, rule in sorted(_property_candidates(molecule, source, layout, spans)):
        for collapse in (True, False):
            chosen = _candidate(layout, (start, end), offsets, source, limit, collapse=collapse)
            if chosen is None:
                continue
            (left, right), _ = chosen
            result = _capped(_rd(), source[:left] + source[right:], molecule)
            if result and _canonical_smiles(result) != canonical:
                found.setdefault(result, ((left, right), rule))
    if not found:
        return None
    result, ((start, end), rule) = _pick(sorted(found.items(), key=lambda item: item[1]), source, seed)
    return EditCanvas(source[:start], source[end:], 0, source[start:end], rule + DELETE_RULE, source, result)


def _blind_sub_canvas(molecule, source, layout, spans, offsets, added, removed, seed, scale):
    """SubComponent over the sites deletion and the property tasks use: the model finds the group.

    The named groups only size the hole, by how much wider the new group is than the old one.
    """
    entries = _property_entries(molecule, source, layout, spans, offsets, False)
    if not entries:
        return None
    (start, end), budget, rule = _choose(entries, source, seed)
    grow = max(0, _group_width(added, "SubComponent") - _group_width(removed, "SubComponent"))
    return EditCanvas(source[:start], source[end:], _clamp(budget + grow, scale),
                      source[start:end], rule, source)


def _group_canvas(molecule, source, layout, spans, offsets, task, added, removed, seed, scale):
    """SubComponent: open a hole over one match of the group being replaced."""
    limit = max(4, int(_STRUCTURE_HOLE_FRACTION * _span_tokens(offsets, (0, len(source)), source)))
    ranked = set()
    for match in _group_matches(molecule, removed):
        # collapse=False keeps the branch wrapper, so a refill substitutes rather than bridges.
        chosen = _candidate(layout, _match_span(_core_atoms(molecule, removed, match), spans), offsets, source, limit, False)
        if chosen is not None:
            ranked.add(chosen)
    if not ranked:
        return None
    (start, end), width = _choose(sorted(ranked), source, seed)
    base = max(1, width - _group_width(removed, task) + _group_width(added, task))
    return EditCanvas(source[:start], source[end:], _clamp(base + _slack(base), scale),
                      source[start:end], f"group:{removed}", source)


def _add_canvas(molecule, source, spans, added, seed, scale):
    """Open an empty branch at an atom with free valence; prefer a non-final anchor."""
    interior, tail = [], []
    for atom in molecule.GetAtoms():
        start, end = spans[atom.GetIdx()]
        if source[start] == "[" or atom.GetTotalNumHs() <= 0:
            continue
        (interior if end < len(source) else tail).append(end)
    anchors = interior or tail
    if not anchors:
        return None
    position = _pick(sorted(anchors), source, seed)
    width = _group_width(added, "AddComponent")
    return EditCanvas(source[:position] + "(", ")" + source[position:],
                      _clamp(width + _slack(width), scale), "", "anchor:add", source)


def two_sided(canvas: EditCanvas) -> bool:
    """True when frozen scaffold text sits on both sides of the hole."""
    if canvas is None:
        return False
    if canvas.rule == "anchor:add":
        return len(canvas.left) > 1 and len(canvas.right) > 1
    return bool(canvas.left) and bool(canvas.right)


def canvas_reconstructs(canvas: EditCanvas) -> bool:
    """left + excised + right rebuilds the source; anchor:add also drops its empty branch."""
    if canvas is None:
        return False
    left = canvas.left
    if canvas.rule == "anchor:add":
        return (
            left.endswith("(")
            and canvas.right.startswith(")")
            and left[:-1] + canvas.right[1:] == canvas.source
        )
    return left + canvas.excised + canvas.right == canvas.source


def propose_candidates(smiles, task, instruction=None, added_group=None, removed_group=None,
                       seed=0, budget_scale=1.0, tokenizer=None, k=6):
    """Up to ``k`` distinct excision sites for one molecule, in a stable order.

    The chemistry rules decide which spans are *legal* to excise; which one to use is left to the
    caller, so a model can make that call instead of a hash.
    """
    seen, out = set(), []
    for offset in range(max(1, int(k))):
        canvas = propose_edit(smiles, task, instruction=instruction, added_group=added_group,
                              removed_group=removed_group, seed=int(seed) + 7919 * offset,
                              budget_scale=budget_scale, tokenizer=tokenizer)
        if canvas is None:
            continue
        key = (("delete", canvas.answer or _canonical_smiles(canvas.left + canvas.right)) if deletes(canvas)
               else (canvas.left, canvas.right, canvas.budget, shrinks(canvas)))
        if key not in seen:
            seen.add(key)
            out.append(canvas)
    return out
