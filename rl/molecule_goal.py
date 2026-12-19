"""Goal sets: the objective of a molecular edit written as data instead of a task name.

MoD and vanilla MFM both branch on ``molecule_task``. A task name is a lossy hash: it turns a set
of objectives that each have their own meaning into one opaque symbol, and the part it throws away
is the only part that could support generalisation. MuMO's three tasks are three of the four
triples over {bbbp, drd2, plogp, qed}, every row already carries per-property source values and
targets, and the instruction text already spells the objectives out.

A ``GoalSet`` is that structure recovered: a set of constraints, a similarity floor and a joint
weight. Nothing here reads ``molecule_task`` except :func:`from_row`, which is the one place the
benchmark's task label is translated into constraints. Everything downstream sees constraints only,
so a goal set the benchmark never contained is an ordinary input rather than a new code path.

Property values come from ``rl.molecule._property_value``, never recomputed here, so a goal-driven
score and the published scorer can never drift apart.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

# The six properties the benchmark oracles cover. logp, mr, qed and plogp are RDKit descriptors and
# cost nothing; bbbp and drd2 go through a predictor, so a caller that measures every property pays
# for those two. ``cheap`` lets callers restrict themselves to the free four.
PROPERTY_NAMES = ("logp", "mr", "qed", "plogp", "bbbp", "drd2")
CHEAP_PROPERTIES = ("logp", "mr", "qed", "plogp")

# Prompt guidance per property, lifted from rl.molecule._PROPERTY_GUIDANCE so the two cannot drift.
GUIDANCE = {
    "qed": "QED rewards drug likeness and falls when a molecule grows: keep the edit to one to "
           "three heavy atoms, and avoid lengthening alkyl chains or adding molecular weight.",
    "plogp": "Penalised logP rises with lipophilicity but subtracts synthetic accessibility and "
             "large rings, so prefer small non polar substituents over long chains.",
    "logp": "LogP rises with non polar carbon and falls with polar atoms such as O and N.",
    "mr": "Molar refractivity rises with polarisable bulk: larger atoms, halogens and aromatic rings.",
    "bbbp": "Blood brain barrier permeability improves with lower polar surface area and moderate "
            "lipophilicity, so replace or mask polar groups rather than adding them.",
    "drd2": "DRD2 activity favours a basic amine joined to an aromatic ring.",
}

# How a property reads in an instruction.
DISPLAY = {
    "qed": "QED", "plogp": "penalised logP", "logp": "LogP", "mr": "molar refractivity",
    "bbbp": "blood brain barrier permeability", "drd2": "DRD2 activity",
}

_STRUCTURE_TASKS = ("AddComponent", "DelComponent", "SubComponent")
# Published floors: 0.2 for a single property task, 0.5 for a MuMO combination, 0 for structure.
SIM_FLOOR_SINGLE = 0.2
SIM_FLOOR_JOINT = 0.5


@dataclass(frozen=True)
class Constraint:
    """One objective. ``kind`` is 'property' or 'structure'.

    For a property, ``direction`` is +1 to increase and -1 to decrease. For a structure constraint,
    ``name`` is a functional group and ``direction`` is the required change in its count.
    """

    kind: str
    name: str
    direction: int

    def __post_init__(self):
        if self.kind not in ("property", "structure"):
            raise ValueError(f"Constraint.kind must be property or structure, got {self.kind!r}")
        if self.kind == "property" and self.name not in PROPERTY_NAMES:
            raise ValueError(f"unknown property {self.name!r}; known: {', '.join(PROPERTY_NAMES)}")
        if self.direction not in (1, -1):
            raise ValueError(f"Constraint.direction must be +1 or -1, got {self.direction!r}")

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.name}:{'+' if self.direction > 0 else '-'}"


@dataclass(frozen=True)
class GoalSet:
    """A set of constraints plus the two scalars the reward needs.

    ``joint_weight`` is the extra credit for satisfying every constraint at once, which the
    published BBBP+pLogP+QED run sets to 0.5 and every other task leaves at 0.
    """

    constraints: tuple = ()
    sim_floor: float = 0.0
    joint_weight: float = 0.0
    # Carried through for structure tasks so the scorer can still name the group the task asks for.
    added_group: str = ""
    removed_group: str = ""

    def __len__(self) -> int:
        return len(self.constraints)

    @property
    def properties(self) -> tuple:
        return tuple(c.name for c in self.constraints if c.kind == "property")

    @property
    def key(self) -> str:
        """Order-independent identity, so {a,b} and {b,a} are the same goal set."""
        return "|".join(sorted(c.key for c in self.constraints))


def _directions_from_instruction(text: str, names: Sequence[str]) -> dict:
    """Per-property direction read off the instruction, defaulting to increase.

    MuMO phrases every objective as increase or decrease in one 'Adjust:' clause, and the TOMG
    property tasks say increase or decrease once for their single property.
    """
    lowered = str(text or "").lower()
    out = {}
    for name in names:
        out[name] = 1
        for phrase in (DISPLAY.get(name, name), name):
            idx = lowered.find(str(phrase).lower())
            if idx < 0:
                continue
            # Look back a short way for the verb that governs this property.
            window = lowered[max(0, idx - 40):idx]
            if "decrease" in window or "lower" in window or "reduce" in window:
                out[name] = -1
            break
    return out


def from_row(row: Mapping[str, Any]) -> GoalSet:
    """The canonical goal set for one benchmark row.

    This is the only function that reads ``molecule_task``. It exists so the benchmark's task label
    can be translated once, at the edge, and never consulted again. The result is the reward's sole
    authority: a goal set a model predicted for itself must never reach this path, or the model
    could score itself against an objective it invented.
    """
    task = str(row.get("molecule_task") or row.get("task") or "")
    instruction = str(row.get("instruction") or "")
    if task in _STRUCTURE_TASKS:
        added = str(row.get("added_group") or "")
        removed = str(row.get("removed_group") or "")
        constraints = []
        if task in ("AddComponent", "SubComponent") and added:
            constraints.append(Constraint("structure", added, 1))
        if task in ("DelComponent", "SubComponent") and removed:
            constraints.append(Constraint("structure", removed, -1))
        return GoalSet(tuple(constraints), 0.0, 0.0, added, removed)

    names = [n for n in str(task).lower().split("+") if n in PROPERTY_NAMES]
    if not names:
        return GoalSet()
    directions = _directions_from_instruction(instruction, names)
    constraints = tuple(Constraint("property", n, directions[n]) for n in names)
    floor = SIM_FLOOR_JOINT if len(names) > 1 else SIM_FLOOR_SINGLE
    # Only BBBP+pLogP+QED carries a joint bonus in the published runs, and MOLECULE_MUMO_JOINT_BONUS
    # is how that is configured, so read it rather than hardcoding the task here.
    joint = 0.0
    if len(names) > 1:
        try:
            from rl.molecule_mumo import settings as mumo_settings
            joint = float(mumo_settings(task).get("joint_bonus") or 0.0)
        except Exception:
            joint = 0.0
    return GoalSet(constraints, floor, joint)


def of(names: Sequence[str], directions: Sequence[int] | None = None,
       sim_floor: float | None = None, joint_weight: float = 0.0) -> GoalSet:
    """Build a property goal set directly, for goal sets the benchmark does not contain."""
    names = [str(n).lower() for n in names]
    directions = list(directions) if directions is not None else [1] * len(names)
    if len(directions) != len(names):
        raise ValueError("directions must match names")
    constraints = tuple(Constraint("property", n, int(d)) for n, d in zip(names, directions))
    floor = sim_floor if sim_floor is not None else (
        SIM_FLOOR_JOINT if len(names) > 1 else SIM_FLOOR_SINGLE)
    return GoalSet(constraints, float(floor), float(joint_weight))


def property_value(smiles: str, name: str) -> float:
    """One property, through the published scorer's own function so the two cannot disagree."""
    from rl.molecule import _property_value
    return float(_property_value(str(smiles), str(name)))


def delta_vector(source: str, answer: str, names: Sequence[str] = PROPERTY_NAMES) -> dict:
    """Measured change per property for one edit: {name: generated - source}.

    This is the object the method is built around. The edit has one effect vector whatever the
    instruction asked for, so a rollout measured once can be judged against any goal set over these
    properties. A property that fails to evaluate is omitted rather than defaulted, because a zero
    delta would read as 'no change' and quietly count as a failure to improve.
    """
    out = {}
    for name in names:
        try:
            out[name] = property_value(answer, name) - property_value(source, name)
        except Exception:
            continue
    return out


def group_count(smiles: str, group: str) -> int:
    from rl.molecule import _group_count, _rdkit
    Chem, *_ = _rdkit()
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError("invalid SMILES")
    return int(_group_count(molecule, group))


def satisfy(goal: GoalSet, source: str, answer: str,
            deltas: Mapping[str, float] | None = None) -> list:
    """Per-constraint satisfaction in [0, 1], in the goal's own constraint order.

    Returning a vector rather than a scalar is the point: a scalar hides which objective an edit
    paid for, and that is exactly the signal a goal set other than this one would want.
    ``deltas`` lets a caller reuse an already measured effect vector instead of re-evaluating.
    """
    scores = []
    for c in goal.constraints:
        if c.kind == "property":
            if deltas is not None and c.name in deltas:
                change = deltas[c.name]
            else:
                try:
                    change = property_value(answer, c.name) - property_value(source, c.name)
                except Exception:
                    scores.append(0.0)
                    continue
            scores.append(1.0 if change * c.direction > 0 else 0.0)
        else:
            try:
                moved = group_count(answer, c.name) - group_count(source, c.name)
            except Exception:
                scores.append(0.0)
                continue
            scores.append(1.0 if moved == c.direction else 0.0)
    return scores


# Measured on the goal_v2 LLaDA held-out rows: how often each (property, direction) ends
# satisfied. See results/harness/data/harness_constraint_base_rates.csv. The spread is the point:
# mr:- lands 13.6% of the time and mr:+ 89.5%, so a uniform mean over constraints cannot prefer
# the half of a request that is actually binding. Weighting by 1/base_rate makes the rare direction
# worth more, which is the only place a multi-objective setting differs from a single-task one.
_BASE_RATE = {
    "mr:-": 0.136, "drd2:-": 0.218, "qed:+": 0.330, "logp:-": 0.410,
    "plogp:-": 0.622, "plogp:+": 0.636, "qed:-": 0.789, "drd2:+": 0.830,
    "logp:+": 0.854, "mr:+": 0.895, "bbbp:+": 1.000, "bbbp:-": 1.000,
}


def constraint_weights(goal: GoalSet) -> list:
    """Per-constraint credit weights. Uniform unless asked for difficulty weighting."""
    import os
    mode = os.environ.get("MOLECULE_HARNESS_CONSTRAINT_WEIGHT", "uniform").strip().lower()
    if mode not in ("uniform", "difficulty"):
        raise ValueError("MOLECULE_HARNESS_CONSTRAINT_WEIGHT must be uniform or difficulty, "
                         f"got {mode}")
    if mode == "uniform":
        return [1.0] * len(goal.constraints)
    out = []
    for c in goal.constraints:
        key = f"{c.name}:{'+' if c.direction > 0 else '-'}"
        out.append(1.0 / max(_BASE_RATE.get(key, 0.5), 0.05))
    return out


def score(goal: GoalSet, source: str, answer: str,
          deltas: Mapping[str, float] | None = None) -> float:
    """Task score in [0, 1]: mean satisfaction plus the joint bonus, normalised.

    Matches the published aggregation. A structure task is all-or-nothing, a property combination is
    the share satisfied, and a joint weight adds credit for satisfying everything at once.
    """
    if not goal.constraints:
        return 0.0
    sat = satisfy(goal, source, answer, deltas)
    w = constraint_weights(goal)
    base = sum(wi * si for wi, si in zip(w, sat)) / sum(w)
    if goal.joint_weight:
        base = (base + goal.joint_weight * float(all(s > 0 for s in sat))) / (1.0 + goal.joint_weight)
    return float(base)


def render(goal: GoalSet, seed: int = 0, shuffle: bool | None = None) -> str:
    """The instruction clause for a goal set, with the constraint order randomised.

    Shuffling is not cosmetic. With a fixed order the model can learn 'position one is bbbp', which
    turns the position into an implicit task name and defeats the point of expressing the objective
    as a set.
    """
    if not goal.constraints:
        return ""
    parts = []
    for c in goal.constraints:
        if c.kind == "property":
            verb = "increase" if c.direction > 0 else "decrease"
            parts.append(f"{verb} {DISPLAY.get(c.name, c.name)}")
        else:
            verb = "add" if c.direction > 0 else "remove"
            parts.append(f"{verb} a {str(c.name).replace('_', ' ')} group")
    if shuffle is None:
        shuffle = os.environ.get("MOLECULE_GOAL_SHUFFLE", "1").lower() in ("1", "true", "yes", "on")
    if shuffle and len(parts) > 1:
        random.Random(int(seed)).shuffle(parts)
    return "Adjust: " + ", ".join(parts) + "."


def guidance(goal: GoalSet) -> str:
    """Chemistry guidance lines for whatever this goal set optimises, in a stable order."""
    names = [c.name for c in goal.constraints if c.kind == "property"]
    lines = [GUIDANCE[n] for n in PROPERTY_NAMES if n in names]
    if not lines:
        return ""
    tail = ("Keep the edit close to the source molecule; an answer below "
            f"{goal.sim_floor:g} similarity scores nothing.")
    return "\n".join(lines + [tail])
