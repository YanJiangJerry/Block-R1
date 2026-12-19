"""One checkpoint over several molecular tasks: per-task switches and the MFM mode flag.

MoD trains one checkpoint per task, so every switch is a single environment value and the prompt is
built from ``MOLECULE_TASKS``. MFM trains one checkpoint over all nine, where the row decides: the
prompt needs that row's own chemistry guidance, and a few switches genuinely differ by task, since
DelComponent removes outright, MR offers removal candidates and BBBP+DRD2+QED opens three canvases.

``MOLECULE_TASK_SWITCHES`` carries those differences as JSON, ``{task: {SWITCH: value}}``. A switch
the table does not name falls through to the environment, so leaving both variables unset keeps a
single-task run byte identical to MoD.

``MOLECULE_MFM_SAMPLING`` picks how often each task's batches come up and ``MOLECULE_MFM_VAL_PER_TASK``
sizes its validation holdout. Both are read only in MFM mode.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Mapping

_TRUE = ("1", "true", "yes", "on")

# Switches a task may override. Anything outside this set is a typo rather than a new knob: a run
# that silently ignored one would train a configuration nobody chose.
PER_TASK = (
    "MOLECULE_EDIT_DEL_PURE",
    "MOLECULE_EDIT_BLIND_SUB",
    "MOLECULE_EDIT_FIT",
    "MOLECULE_EDIT_PROPERTY_DELETE",
    "MOLECULE_EDIT_PROPERTY_GROW",
    "MOLECULE_EDIT_SHRINK_HINT",
    "MOLECULE_EDIT_INDEX_K",
    "MOLECULE_REWARD_SIM",
    "MOLECULE_MUMO_HOLES",
    "MOLECULE_MUMO_JOINT_BONUS",
    "MOLECULE_REMASK",
    "MOLECULE_RSI",
    "MOLECULE_RSI_ROUNDS",
    "MOLECULE_RSI_RETRY_UNSOLVED",
    "MOLECULE_EDIT_INDEX_ENTROPY",
)


# MFM task sampling modes, the first being the default, and the default holdout rows per task.
SAMPLING = ("balanced", "proportional")
VAL_PER_TASK = 30


def enabled() -> bool:
    """MOLECULE_MFM=1: resolve the prompt and the per-task switches from each row's own task."""
    return os.environ.get("MOLECULE_MFM", "0").strip().lower() in _TRUE


def sampling() -> str:
    """balanced draws every batch's task uniformly, proportional draws it in proportion to the task's training rows."""
    mode = (os.environ.get("MOLECULE_MFM_SAMPLING") or SAMPLING[0]).strip().lower()
    if mode not in SAMPLING:
        raise ValueError(f"MOLECULE_MFM_SAMPLING must be one of {', '.join(SAMPLING)}, got {mode!r}")
    return mode


def val_per_task() -> int:
    """Validation rows held out from each task, in place of VAL_RATIO (which only switches it on)."""
    raw = (os.environ.get("MOLECULE_MFM_VAL_PER_TASK") or str(VAL_PER_TASK)).strip()
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"MOLECULE_MFM_VAL_PER_TASK must be a positive integer, got {raw!r}")
    return value


@lru_cache(maxsize=4)
def _parse(raw: str) -> Mapping[str, Mapping[str, str]]:
    if not raw.strip():
        return {}
    try:
        table = json.loads(raw)
    except ValueError as error:
        raise ValueError("MOLECULE_TASK_SWITCHES must be JSON {task: {SWITCH: value}}") from error
    if not isinstance(table, dict):
        raise ValueError("MOLECULE_TASK_SWITCHES must be a JSON object keyed by task")
    from rl.molecule import MOLECULE_MUMO_TASKS, MOLECULE_TOMG_TASKS

    known = {name.lower(): name for name in MOLECULE_TOMG_TASKS + MOLECULE_MUMO_TASKS}
    parsed: dict[str, dict[str, str]] = {}
    for task, switches in table.items():
        if str(task).lower() not in known:
            raise ValueError(f"MOLECULE_TASK_SWITCHES names unknown task {task!r}; "
                             f"expected one of {', '.join(known.values())}")
        if not isinstance(switches, dict):
            raise ValueError(f"MOLECULE_TASK_SWITCHES[{task!r}] must be an object of switches")
        for name in switches:
            if str(name) not in PER_TASK:
                raise ValueError(f"MOLECULE_TASK_SWITCHES[{task!r}] sets {name!r}, which is not "
                                 f"per-task; expected one of {', '.join(PER_TASK)}")
        parsed[known[str(task).lower()]] = {str(k): str(v) for k, v in switches.items()}
    return parsed


def overrides() -> Mapping[str, Mapping[str, str]]:
    """The parsed per-task table, empty when MOLECULE_TASK_SWITCHES is unset."""
    return _parse(os.environ.get("MOLECULE_TASK_SWITCHES", ""))


def switch(name: str, default: str, task: str = "") -> str:
    """This task's value for ``name``: its own override when one is declared, else the environment.

    The table is ignored unless MFM mode is on, because a few call sites know their task statically
    and would otherwise apply an override that the run name and the menu cache key never recorded.
    """
    if task and enabled():
        row = overrides().get(str(task))
        if row and name in row:
            return row[name]
    return os.environ.get(name, default)


def row_task(row) -> str:
    """The task to resolve switches and the prompt against, empty unless MFM mode is on.

    Empty is what keeps MoD unchanged: every reader falls back to the environment, which is the
    single task that run trains.
    """
    if not enabled():
        return ""
    try:
        value = row.get("molecule_task") or row.get("task") or ""
    except AttributeError:
        return ""
    return str(value)


def tag() -> str:
    """Run-name fragment recording that this is an MFM run, which switches differ by task, and a
    sampling or holdout size other than the default, so two such arms never share a directory."""
    if not enabled():
        return ""
    table = overrides()
    name = "mfm"
    if table:
        import hashlib

        name += hashlib.sha1(json.dumps(table, sort_keys=True).encode("utf-8")).hexdigest()[:6]
    if sampling() != SAMPLING[0]:
        name += f"_{sampling()}"
    if val_per_task() != VAL_PER_TASK:
        name += f"_val{val_per_task()}"
    return name
