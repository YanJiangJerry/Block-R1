"""A goal-conditioned molecular training harness: one editor trained over goal sets.

A harness is the frame around a model: it organises the inputs, bounds the action space, runs the
rollout and supplies the feedback, while every decision that has to be learned stays in the model.
That split is what this module implements, and naming it is what makes the contribution legible.

    harness                                         the dLLM learns
    ------------------------------------------      -------------------------------
    goal sets and the property registry             which region to open
    which objective combinations get asked          what fragment to write
    the candidate action menu, grammar bounds       whether to revise
    per-constraint feedback from the oracles
    rollout budget and termination

Motivation. A molecular edit has one effect vector. Replacing a fragment in a given scaffold moves
logP, MR, QED, penalised logP, blood brain barrier permeability and DRD2 activity at once, and that
does not depend on which of them the instruction happened to ask for. An edit that raises QED while
lowering a demanded objective fails that instruction, yet "this substitution in this context raises
QED" is still true and still worth learning. A task name throws it away: vanilla MFM shares
parameters across nine tasks but never says which objective an edit paid for.

What the measurements say the harness must and must not do. Use the current manuscript main table in MoD.md for single-task comparisons. Three windows scored
10.72 against 10.79 for one, so multi-region buys nothing yet, and widening a single window halved
the score (10.79 to 5.61), so more writable capacity actively hurts. Random commit order beat
confidence order by 0.97 and 2.77 points, so the decoding schedule is not where the headroom is.
What remains untested, and what nine task names make impossible even to ask, is whether the model
can serve an objective combination it never trained on.

So the harness changes two things and nothing else:

1. The objective becomes data. A row carries a :class:`~rl.molecule_goal.GoalSet` instead of being
   identified by a task name, so an objective combination absent from the benchmark is an ordinary
   input rather than a missing code path.
2. The sampler asks each source molecule under many goal sets. That is the only way one edit's
   knowledge can be shared across objectives the benchmark never pairs. Combinations named in the
   holdout are withheld, so the generalisation claim is testable rather than assumed.

A standing risk, worth stating plainly: a harness must not solve the task for the model. The
candidate menu here comes from chemistry rules, and on DelComponent an untrained model already
scores 42.09 on the historical clean metric; the manuscript reports a different metric. Where the rules do the
work, the model is not the thing being measured.

Everything lives at the dataset and reward layer. Nothing here touches ``rl/molecule_remask.py``'s
decode path, which assumes one completion per row throughout and attaches training credit to the
sampled action, so a re-ranking stage inserted there would mis-assign credit. Staying at this layer
is also why this works with every dLLM backbone and every RL trainer without per-trainer code.

With the harness switch unset every function here is inert and the pipeline is byte-identical to MoD.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
from typing import Any, Mapping, Sequence

from rl.molecule_goal import (
    CHEAP_PROPERTIES,
    PROPERTY_NAMES,
    Constraint,
    GoalSet,
    from_row,
    guidance,
    render,
)

_TRUE = ("1", "true", "yes", "on")

# Field names carried on a row. goal_spec is the serialised GoalSet, and its presence is what makes
# the scorer take the goal-driven path, so a row without it behaves exactly as it always did.
GOAL_FIELD = "goal_spec"
SOURCE_FIELD = "harness_source"  # "benchmark" for an original row, "augmented" for a synthesised goal

# Properties a synthesised goal may name. bbbp and drd2 need the ADMET predictor, so rows that
# cannot reach it are restricted to the four RDKit descriptors.
ORACLE_PROPERTIES = ("bbbp", "drd2")

DEFAULTS = {
    "MOLECULE_HARNESS": "0",
    "MOLECULE_HARNESS_PER_SOURCE": "2",     # synthesised goal sets added per benchmark row
    "MOLECULE_HARNESS_MAX_CARD": "3",       # largest synthesised combination
    "MOLECULE_HARNESS_MIN_CARD": "1",       # smallest synthesised combination
    "MOLECULE_HARNESS_HOLDOUT": "",         # goal keys never trained on, comma separated
    "MOLECULE_HARNESS_PROPS": "",           # restrict the property pool, comma separated
    "MOLECULE_HARNESS_KEEP_STRUCTURE": "1", # keep Add/Del/Sub rows, which have no property goal
    "MOLECULE_HARNESS_SEED": "0",
    "MOLECULE_HARNESS_AUG_MIX": "",       # synthesised share of the training set, e.g. "0.5"
    "MOLECULE_HARNESS_GOAL_SAMPLING": "random",  # random | paired | shuffled
    "MOLECULE_HARNESS_JOINT_BONUS": "0",         # extra credit for satisfying every constraint
    "MOLECULE_HARNESS_CONSTRAINT_WEIGHT": "uniform",  # uniform | difficulty

}


def _reject_legacy() -> None:
    """Fail loudly on the retired MOLECULE_DFM* spellings instead of ignoring them.

    The launcher unsets every MOLECULE_* switch outside its keep list, so a stale MOLECULE_DFM_X
    would be dropped without a word and the run would quietly use a default. A wrong number that
    looks healthy is worse than a crash, so this refuses instead.
    """
    stale = sorted(k for k in os.environ if k == "MOLECULE_DFM" or k.startswith("MOLECULE_DFM_"))
    if stale:
        raise ValueError(
            "MOLECULE_DFM* was renamed to MOLECULE_HARNESS*. Set "
            + ", ".join(k.replace("MOLECULE_DFM", "MOLECULE_HARNESS", 1) for k in stale)
            + " instead; the old names are no longer read."
        )


def enabled() -> bool:
    """True when MOLECULE_HARNESS is set to a true value."""
    _reject_legacy()
    raw = os.environ.get("MOLECULE_HARNESS")
    return raw is not None and raw.strip().lower() in _TRUE


def _env(name: str, default: str = "") -> str:
    """Read one MOLECULE_HARNESS_<X> switch."""
    raw = os.environ.get(name)
    return default if raw is None else raw


def _int(name: str) -> int:
    raw = _env(name, DEFAULTS[name]).strip()
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from error


def _holdout_keys() -> frozenset:
    """Goal sets withheld from training, written as unordered property names.

    ``bbbp+qed`` and ``qed+bbbp`` name the same goal set, so entries are normalised. Directions are
    not part of a holdout entry: withholding a combination withholds it in every direction, which
    is what makes the held-out evaluation a clean test rather than a partial one.
    """
    raw = _env("MOLECULE_HARNESS_HOLDOUT", DEFAULTS["MOLECULE_HARNESS_HOLDOUT"]).strip()
    out = set()
    for entry in raw.replace(",", " ").split():
        names = sorted(n.strip().lower() for n in entry.split("+") if n.strip())
        unknown = [n for n in names if n not in PROPERTY_NAMES]
        if unknown:
            raise ValueError(f"MOLECULE_HARNESS_HOLDOUT names unknown properties {unknown}; "
                             f"known: {', '.join(PROPERTY_NAMES)}")
        if names:
            out.add("+".join(names))
    return frozenset(out)


def combo_key(names: Sequence[str]) -> str:
    """Unordered identity of a property combination, the form the holdout is written in."""
    return "+".join(sorted(str(n).lower() for n in names))


def is_held_out(names: Sequence[str], holdout: frozenset | None = None) -> bool:
    """True when this combination contains a withheld one.

    Superset exclusion, not exact match. Withholding bbbp+qed while still training bbbp+logp+qed
    would let the model see the two properties together, so the held-out evaluation would not be
    testing a first co-occurrence at all. Excluding every superset is what makes "these objectives
    never appear together in training" actually true.
    """
    holdout = _holdout_keys() if holdout is None else holdout
    have = {str(n).lower() for n in names}
    return any(set(key.split("+")) <= have for key in holdout)


def _property_pool(row: Mapping[str, Any] | None = None) -> tuple:
    """Properties a synthesised goal may use for this row.

    bbbp and drd2 go through the ADMET predictor. A TOMG row is evaluated in runs that never start
    that server, so including them there would turn every reward call into a failed lookup.
    """
    raw = _env("MOLECULE_HARNESS_PROPS", DEFAULTS["MOLECULE_HARNESS_PROPS"]).strip()
    if raw:
        pool = [n.strip().lower() for n in raw.replace(",", " ").split() if n.strip()]
        unknown = [n for n in pool if n not in PROPERTY_NAMES]
        if unknown:
            raise ValueError(f"MOLECULE_HARNESS_PROPS names unknown properties {unknown}")
    else:
        pool = list(PROPERTY_NAMES)
    if row is not None and str(row.get("molecule_dataset") or "") != "mumo":
        pool = [n for n in pool if n not in ORACLE_PROPERTIES]
    return tuple(pool)


# The property sets the benchmark's own tasks carry. A holdout contained in one of these cannot
# be withheld at all, because those benchmark rows keep training it however the augmentation is
# filtered. logp and mr only ever appear alone, which is why every achievable pair involves one.
BENCHMARK_SETS = (
    frozenset({"logp"}), frozenset({"mr"}), frozenset({"qed"}),
    frozenset({"bbbp", "drd2", "plogp"}), frozenset({"bbbp", "drd2", "qed"}),
    frozenset({"bbbp", "plogp", "qed"}),
)


def unreachable_holdouts(keys) -> list:
    """Holdout entries that a benchmark task would keep training anyway.

    Found the hard way: withholding bbbp+qed left 3000 BDQ and BPQ rows in training, both of which
    name those two properties together, so the held-out evaluation would not have been a first
    co-occurrence at all. Checking at configuration time turns that into a crash instead of a
    quietly meaningless result.
    """
    bad = []
    for key in keys:
        names = frozenset(key.split("+"))
        hit = [sorted(b) for b in BENCHMARK_SETS if names <= b]
        if hit:
            bad.append((key, hit))
    return bad


def settings() -> dict:
    """Validated configuration. Raises rather than silently training a setup nobody chose."""
    per_source = _int("MOLECULE_HARNESS_PER_SOURCE")
    lo, hi = _int("MOLECULE_HARNESS_MIN_CARD"), _int("MOLECULE_HARNESS_MAX_CARD")
    if per_source < 0:
        raise ValueError(f"MOLECULE_HARNESS_PER_SOURCE must be >= 0, got {per_source}")
    if not 1 <= lo <= hi <= len(PROPERTY_NAMES):
        raise ValueError(f"DFM cardinality must satisfy 1 <= min <= max <= {len(PROPERTY_NAMES)}, "
                         f"got min={lo} max={hi}")
    holdout = _holdout_keys()
    unreachable = unreachable_holdouts(holdout)
    if unreachable:
        detail = "; ".join(f"{k} is contained in benchmark task {h}" for k, h in unreachable)
        raise ValueError(
            f"MOLECULE_HARNESS_HOLDOUT names combinations the benchmark trains anyway: {detail}. "
            "Those rows would keep the objectives co-occurring, so the held-out evaluation would "
            "not test a first co-occurrence. Pick combinations no benchmark task contains."
        )
    raw_mix = _env("MOLECULE_HARNESS_AUG_MIX", DEFAULTS["MOLECULE_HARNESS_AUG_MIX"]).strip()
    mix = None
    if raw_mix:
        mix = float(raw_mix)
        if not 0.0 <= mix < 1.0:
            raise ValueError(f"MOLECULE_HARNESS_AUG_MIX must be in [0, 1), got {mix}")
    joint = float(_env("MOLECULE_HARNESS_JOINT_BONUS",
                       DEFAULTS["MOLECULE_HARNESS_JOINT_BONUS"]).strip() or 0.0)
    if not 0.0 <= joint <= 4.0:
        raise ValueError(f"MOLECULE_HARNESS_JOINT_BONUS must be in [0, 4], got {joint}")
    weighting = _env("MOLECULE_HARNESS_CONSTRAINT_WEIGHT",
                     DEFAULTS["MOLECULE_HARNESS_CONSTRAINT_WEIGHT"]).strip().lower()
    if weighting not in ("uniform", "difficulty"):
        raise ValueError("MOLECULE_HARNESS_CONSTRAINT_WEIGHT must be uniform or difficulty, "
                         f"got {weighting}")
    sampling = _env("MOLECULE_HARNESS_GOAL_SAMPLING",
                    DEFAULTS["MOLECULE_HARNESS_GOAL_SAMPLING"]).strip().lower()
    if sampling not in ("random", "paired", "shuffled"):
        raise ValueError("MOLECULE_HARNESS_GOAL_SAMPLING must be random, paired or shuffled, "
                         f"got {sampling}")
    return {
        "per_source": per_source,
        "aug_mix": mix,
        "goal_sampling": sampling,
        "joint_bonus": joint,
        "weighting": weighting,
        "min_card": lo,
        "max_card": hi,
        "holdout": tuple(sorted(holdout)),
        "props": _property_pool(),
        "keep_structure": _env(
            "MOLECULE_HARNESS_KEEP_STRUCTURE", DEFAULTS["MOLECULE_HARNESS_KEEP_STRUCTURE"]
        ).strip().lower() in _TRUE,
        "seed": _int("MOLECULE_HARNESS_SEED"),
    }


# ----------------------------------------------------------------------------- serialisation


def dumps(goal: GoalSet) -> str:
    """A GoalSet as a JSON string, which is what a datasets column can hold."""
    return json.dumps({
        "c": [[c.kind, c.name, c.direction] for c in goal.constraints],
        "f": goal.sim_floor,
        "j": goal.joint_weight,
        "a": goal.added_group,
        "r": goal.removed_group,
    }, sort_keys=True)


def loads(raw: Any) -> GoalSet | None:
    """Parse a serialised GoalSet, returning None for anything unusable.

    Returning None rather than raising matters: a row without a goal must fall through to the
    published scorer untouched, not crash a run that never asked for DFM.
    """
    if isinstance(raw, GoalSet):
        return raw
    if not raw or not isinstance(raw, str):
        return None
    try:
        blob = json.loads(raw)
        constraints = tuple(Constraint(k, n, int(d)) for k, n, d in blob.get("c", []))
    except (ValueError, TypeError):
        return None
    if not constraints:
        return None
    return GoalSet(constraints, float(blob.get("f") or 0.0), float(blob.get("j") or 0.0),
                   str(blob.get("a") or ""), str(blob.get("r") or ""))


def goal_of(row: Mapping[str, Any]) -> GoalSet | None:
    """This row's goal set: the stored one when present, otherwise derived from the task label."""
    stored = loads(row.get(GOAL_FIELD))
    if stored is not None:
        return stored
    if not enabled():
        return None
    try:
        goal = from_row(row)
    except Exception:
        return None
    return goal if goal.constraints else None


# ----------------------------------------------------------------------------- augmentation


def _row_seed(row: Mapping[str, Any], salt: int) -> int:
    """Deterministic per-row seed, so an augmented dataset is reproducible across restarts."""
    key = f"{row.get('source_smiles','')}|{row.get('molecule_task','')}|{salt}"
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16)


def _joint_bonus() -> float:
    """Extra credit for satisfying every constraint at once, 0 unless asked for."""
    return float(_env("MOLECULE_HARNESS_JOINT_BONUS",
                      DEFAULTS["MOLECULE_HARNESS_JOINT_BONUS"]).strip() or 0.0)


def paired_goals(row: Mapping[str, Any], count: int, cfg: Mapping[str, Any]) -> list:
    """Goal sets for one source molecule, emitted as pairs that differ by one added constraint.

    Random augmentation asks unrelated questions about the same molecule, so nothing in the data
    says what an extra requirement is supposed to change. A pair asks the same question twice, the
    second time with one more objective and the shared objectives pointing the same way, which is
    the only arrangement where "this constraint was added" is the single difference between two
    prompts the model sees on the same scaffold.
    """
    pool = _property_pool(row)
    if not pool or count <= 0:
        return []
    holdout = _holdout_keys()
    rng = random.Random(_row_seed(row, int(cfg["seed"])) ^ 0x5041495244)
    lo = max(1, min(int(cfg["min_card"]), len(pool) - 1))
    hi = min(int(cfg["max_card"]), len(pool)) - 1
    pairs = []
    for k in range(lo, hi + 1):
        for base_names in itertools.combinations(sorted(pool), k):
            if is_held_out(base_names, holdout):
                continue
            for added in sorted(pool):
                if added in base_names:
                    continue
                ext = tuple(sorted(base_names + (added,)))
                if is_held_out(ext, holdout):
                    continue
                pairs.append((base_names, ext))
    if not pairs:
        return []
    rng.shuffle(pairs)
    out = []
    for base_names, ext in pairs:
        if len(out) >= count:
            break
        # One direction per property, shared by both members, so the pair differs only by `added`.
        direction = {n: rng.choice((1, -1)) for n in ext}
        for names in (base_names, ext):
            out.append(GoalSet(
                tuple(Constraint("property", n, direction[n]) for n in names),
                0.5 if len(names) > 1 else 0.2,
                _joint_bonus(),
            ))
    return out[:count - (count % 2)] if count % 2 == 0 else out[:count]


def sample_goals(row: Mapping[str, Any], count: int, cfg: Mapping[str, Any]) -> list:
    """Synthesised goal sets for one source molecule, excluding held-out combinations.

    Directions are sampled too. A combination withheld from training is withheld in every
    direction, so the held-out evaluation is not quietly leaked through the opposite sign.
    """
    pool = _property_pool(row)
    if not pool or count <= 0:
        return []
    holdout = _holdout_keys()
    rng = random.Random(_row_seed(row, int(cfg["seed"])))
    lo = min(int(cfg["min_card"]), len(pool))
    hi = min(int(cfg["max_card"]), len(pool))
    combos = [c for k in range(lo, hi + 1) for c in itertools.combinations(sorted(pool), k)]
    combos = [c for c in combos if not is_held_out(c, holdout)]
    if not combos:
        return []
    rng.shuffle(combos)
    out, seen = [], set()
    # Also skip the row's own benchmark combination, which is already present unaugmented.
    try:
        own = from_row(row)
        seen.add(own.key)
    except Exception:
        pass
    for names in combos:
        if len(out) >= count:
            break
        directions = [rng.choice((1, -1)) for _ in names]
        goal = GoalSet(
            tuple(Constraint("property", n, d) for n, d in zip(names, directions)),
            0.5 if len(names) > 1 else 0.2,
            _joint_bonus(),
        )
        if goal.key in seen:
            continue
        seen.add(goal.key)
        out.append(goal)
    return out


def instruction_for(row: Mapping[str, Any], goal: GoalSet) -> str:
    """The instruction text for a synthesised goal, built from the source molecule alone."""
    source = str(row.get("source_smiles") or "")
    head = ("Adjust the structure of the given molecule to target the specified adjustments in "
            "molecular properties. Retain the core structure as much as possible. Respond with "
            "only the SMILES of the modified molecule enclosed in <SMILES> </SMILES> tags.")
    seed = _row_seed(row, 1)
    return f"{head}\nInput : <SMILES> {source} </SMILES>\n{render(goal, seed)}"


def fixed_goal() -> "GoalSet | None":
    """MOLECULE_HARNESS_FIXED_GOAL pins every row to one objective, e.g. "qed:+" or "qed:+,logp:-".

    This exists for the goal-sensitivity probe. Asking the same molecules under two opposite
    objectives and comparing the answers row by row is the cheapest way to tell whether the goal is
    actually steering the model or is just decoration in the prompt, and that is a precondition for
    any held-out result to mean what it claims.
    """
    raw = _env("MOLECULE_HARNESS_FIXED_GOAL", "").strip()
    if not raw:
        return None
    constraints = []
    for part in raw.replace(",", " ").split():
        name, _, sign = part.partition(":")
        name = name.strip().lower()
        if name not in PROPERTY_NAMES:
            raise ValueError(f"MOLECULE_HARNESS_FIXED_GOAL names unknown property {name!r}")
        if sign.strip() not in ("+", "-"):
            raise ValueError(f"MOLECULE_HARNESS_FIXED_GOAL needs a direction, got {part!r}")
        constraints.append(Constraint("property", name, 1 if sign.strip() == "+" else -1))
    if not constraints:
        return None
    return GoalSet(tuple(constraints), 0.5 if len(constraints) > 1 else 0.2, _joint_bonus())


def eval_mode() -> str:
    """How the test split is built: '' keeps the benchmark objectives, 'holdout' replaces each
    row's objective with one of the combinations training withheld, 'all' augments as training does.

    Separating this from the training path matters. Augmenting the test split by default would mix
    synthesised objectives into the nine-task table and make it incomparable with MoD and MFM.
    """
    mode = _env("MOLECULE_HARNESS_EVAL", "").strip().lower()
    if mode not in ("", "holdout", "all"):
        raise ValueError("MOLECULE_HARNESS_EVAL must be empty, holdout or all, got " + repr(mode))
    return mode


def _holdout_goals(row: Mapping[str, Any], count: int, cfg: Mapping[str, Any]) -> list:
    """Goal sets drawn only from the withheld combinations, for the generalisation test."""
    holdout = _holdout_keys()
    if not holdout:
        return []
    pool = set(_property_pool(row))
    rng = random.Random(_row_seed(row, int(cfg["seed"]) + 977))
    combos = [tuple(k.split("+")) for k in sorted(holdout)]
    combos = [c for c in combos if set(c) <= pool]
    if not combos:
        return []
    rng.shuffle(combos)
    out = []
    for names in combos[:max(1, count)]:
        directions = [rng.choice((1, -1)) for _ in names]
        out.append(GoalSet(
            tuple(Constraint("property", n, d) for n, d in zip(names, directions)),
            0.5 if len(names) > 1 else 0.2, _joint_bonus()))
    return out


def augment(dataset, split: str = "train"):
    """Add synthesised goal rows to a training dataset, and stamp every row with its goal set.

    Benchmark rows keep their own instruction and gain only the serialised goal, so their reward is
    unchanged. Synthesised rows restate the same source molecule under a different objective
    combination, which is where the cross-objective training signal comes from.

    On a split other than train this only stamps, unless MOLECULE_HARNESS_EVAL asks otherwise, so the
    nine-task evaluation stays exactly the benchmark's own objectives.
    """
    if not enabled() or dataset is None or len(dataset) == 0:
        return dataset
    from datasets import Dataset, concatenate_datasets

    cfg = settings()
    columns = list(dataset.column_names)
    mode = eval_mode() if split != "train" else "all"

    pinned = fixed_goal()
    if pinned is not None:
        # Every row is re-asked under the same objective, so two runs differ only in the goal.
        rows = []
        for row in dataset:
            if not row.get("source_smiles"):
                continue
            new_row = {key: row.get(key) for key in columns}
            new_row["instruction"] = instruction_for(row, pinned)
            new_row[GOAL_FIELD] = dumps(pinned)
            new_row[SOURCE_FIELD] = "fixed"
            if "answer" in new_row:
                new_row["answer"] = ""
            if "properties" in new_row:
                new_row["properties"] = {} if not isinstance(row.get("properties"), str) else "{}"
            rows.append(new_row)
        if not rows:
            raise ValueError("MOLECULE_HARNESS_FIXED_GOAL left no rows with a source molecule")
        return Dataset.from_list(rows, features=dataset.map(
            lambda r: {**r, GOAL_FIELD: "", SOURCE_FIELD: "benchmark"}).features)

    def _stamp(row):
        goal = None
        try:
            goal = from_row(row)
        except Exception:
            goal = None
        if goal and len(goal.properties) > 1 and cfg["joint_bonus"]:
            from dataclasses import replace
            goal = replace(goal, joint_weight=cfg["joint_bonus"])
        row[GOAL_FIELD] = dumps(goal) if goal is not None and goal.constraints else ""
        row[SOURCE_FIELD] = "benchmark"
        return row

    base = dataset.map(_stamp)
    if mode == "":
        return base

    if mode == "holdout":
        # Replace, not append: the generalisation table must contain only withheld objectives.
        rows = []
        for row in dataset:
            if not row.get("source_smiles"):
                continue
            for goal in _holdout_goals(row, 1, cfg):
                new = {key: row.get(key) for key in columns}
                new["instruction"] = instruction_for(row, goal)
                new[GOAL_FIELD] = dumps(goal)
                new[SOURCE_FIELD] = "holdout"
                if "answer" in new:
                    new["answer"] = ""
                if "properties" in new:
                    new["properties"] = {} if not isinstance(row.get("properties"), str) else "{}"
                rows.append(new)
        if not rows:
            raise ValueError("MOLECULE_HARNESS_EVAL=holdout needs MOLECULE_HARNESS_HOLDOUT to name "
                             "combinations reachable from these rows")
        return Dataset.from_list(rows, features=base.features)

    if cfg["per_source"] <= 0:
        return base

    extra = []
    for row in dataset:
        if not row.get("source_smiles"):
            continue
        # A structure task has no property goal to recombine, so it is carried through unchanged
        # rather than being re-asked under a property objective it was never about.
        if str(row.get("molecule_task") or "") in ("AddComponent", "DelComponent", "SubComponent"):
            continue
        sampler = sample_goals
        if cfg["goal_sampling"] in ("paired", "shuffled"):
            sampler = paired_goals
        for goal in sampler(row, cfg["per_source"], cfg):
            new = {key: row.get(key) for key in columns}
            new["instruction"] = instruction_for(row, goal)
            new[GOAL_FIELD] = dumps(goal)
            new[SOURCE_FIELD] = "augmented"
            # A synthesised goal has no reference answer and no stored property labels. Clearing
            # them is what keeps the label-free guarantee: the reward can only use live oracles.
            if "answer" in new:
                new["answer"] = ""
            if "properties" in new:
                new["properties"] = {} if not isinstance(row.get("properties"), str) else "{}"
            extra.append(new)
    if not extra:
        return base
    if cfg["goal_sampling"] == "shuffled":
        # Same goals as the paired arm, re-dealt so a source molecule's two questions are no longer
        # a nested pair. Dealing only within rows that share a property pool keeps every goal
        # answerable for the molecule it lands on, and the arms then differ only in the pairing.
        rng = random.Random(int(cfg["seed"]) ^ 0x53484646)
        buckets = {}
        for i, new_row in enumerate(extra):
            key = "|".join(sorted(_property_pool(new_row)))
            buckets.setdefault(key, []).append(i)
        for idx in buckets.values():
            specs = [extra[i][GOAL_FIELD] for i in idx]
            rng.shuffle(specs)
            for i, spec in zip(idx, specs):
                goal = loads(spec)
                extra[i][GOAL_FIELD] = spec
                extra[i]["instruction"] = instruction_for(extra[i], goal)
    if cfg["aug_mix"] is not None:
        # Hold the benchmark rows' share of a fixed step budget constant. Without this, raising
        # per_source also cuts how often the benchmark distribution is trained on, and the two
        # effects cannot be told apart in the result.
        mix = cfg["aug_mix"]
        target = 0 if mix <= 0 else int(round(len(base) * mix / (1.0 - mix)))
        step = 2 if cfg["goal_sampling"] == "paired" else 1  # keep pairs intact
        target -= target % step
        if len(extra) > target:
            rng = random.Random(int(cfg["seed"]))
            groups = [extra[i:i + step] for i in range(0, len(extra) - len(extra) % step, step)]
            rng.shuffle(groups)
            extra = [row for g in groups[: target // step] for row in g]
        if not extra:
            return base
    added = Dataset.from_list(extra, features=base.features)
    return concatenate_datasets([base, added])


# ----------------------------------------------------------------------------- run identity


def variant_tag() -> str:
    """Run-name fragment, empty unless the harness is on, so MoD and MFM directories are untouched.

    The fragment reads "harness" and enters both the checkpoint identity and the eval directory
    name, so a harness run can never be confused with a MoD or MFM one.
    """
    if not enabled():
        return ""
    cfg = settings()
    parts = ["harness"]
    parts.append("goalv2")
    if cfg["per_source"] != int(DEFAULTS["MOLECULE_HARNESS_PER_SOURCE"]):
        parts.append(f"n{cfg['per_source']}")
    if (cfg["min_card"], cfg["max_card"]) != (int(DEFAULTS["MOLECULE_HARNESS_MIN_CARD"]),
                                              int(DEFAULTS["MOLECULE_HARNESS_MAX_CARD"])):
        parts.append(f"c{cfg['min_card']}{cfg['max_card']}")
    if cfg["aug_mix"] is not None:
        parts.append("mix" + f"{cfg['aug_mix']:.2f}".replace("0.", "").rstrip("0").ljust(2, "0"))
    if cfg["goal_sampling"] != DEFAULTS["MOLECULE_HARNESS_GOAL_SAMPLING"]:
        parts.append(cfg["goal_sampling"])
    if cfg["joint_bonus"]:
        parts.append("jb" + f"{cfg['joint_bonus']:g}".replace(".", "p"))
    if cfg["weighting"] != DEFAULTS["MOLECULE_HARNESS_CONSTRAINT_WEIGHT"]:
        parts.append("wdiff")
    if cfg["holdout"]:
        digest = hashlib.sha1("|".join(cfg["holdout"]).encode("utf-8")).hexdigest()[:6]
        parts.append(f"ho{digest}")
    pinned = fixed_goal()
    if pinned is not None:
        parts.append("fg" + hashlib.sha1(pinned.key.encode("utf-8")).hexdigest()[:4])
    if _env("MOLECULE_HARNESS_PROPS", "").strip():
        parts.append("p" + hashlib.sha1(
            _env("MOLECULE_HARNESS_PROPS", "").encode("utf-8")).hexdigest()[:4])
    return "_".join(parts)


def identity() -> dict:
    """Resume fingerprint. Absent when DFM is off, so existing checkpoints resume unchanged."""
    if not enabled():
        return {}
    cfg = settings()
    return {
        "goal_protocol": "goal_v2",
        **({"joint_bonus": cfg["joint_bonus"]} if cfg["joint_bonus"] else {}),
        **({"aug_mix": cfg["aug_mix"]} if cfg["aug_mix"] is not None else {}),
        **({"goal_sampling": cfg["goal_sampling"]} if cfg["goal_sampling"] != "random" else {}),
        "per_source": cfg["per_source"],
        "min_card": cfg["min_card"],
        "max_card": cfg["max_card"],
        "holdout": list(cfg["holdout"]),
        "props": list(cfg["props"]),
        "seed": cfg["seed"],
    }


def prompt_guidance(row: Mapping[str, Any]) -> str:
    """Chemistry guidance for this row's goal set, replacing the task-name lookup."""
    goal = goal_of(row)
    return guidance(goal) if goal is not None else ""
