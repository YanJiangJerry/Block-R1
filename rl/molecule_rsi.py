"""Bounded revision of unsolved answers, keeping the best answer and crediting every attempt.

The default (rsiu, rsi5u) retries after rollback until solved or out of rounds. The rsi arm stops at the first non-improving round.
Each attempt receives R_after - R_before, including negative credit from attempts the scorer rejects.
"""

from __future__ import annotations

import os


def _switch(name: str, default: str, task: str = "") -> str:
    from rl.molecule_tasks import switch
    return switch(name, default, task)


def enabled(task: str = "") -> bool:
    """MOLECULE_RSI=1 enables bounded revision of unsuccessful answers."""
    return _switch("MOLECULE_RSI", "1", task).lower() in ("1", "true", "yes", "on")


def retry_unsolved(task: str = "") -> bool:
    """MOLECULE_RSI_RETRY_UNSOLVED=1: a row stops when the scorer is satisfied, not when an attempt
    failed to improve.

    STOP and missing candidates still terminate a row. Accumulated bans discourage
    repeating prior tokens, but exhausted-slot fallback can permit repeats.
    """
    return _switch("MOLECULE_RSI_RETRY_UNSOLVED", "1", task) == "1"


def rounds(task: str = "") -> int:
    """Rounds to run now. MOLECULE_RSI_TRAIN_ROUNDS optionally caps training rollouts while evaluation
    takes all rounds. No reported run sets it, since the capped MR run scored below the entropy default.
    """
    from rl.molecule_site_index import EVAL_MODE
    count = int(_switch("MOLECULE_RSI_ROUNDS", "5", task))
    if not 1 <= count <= 8:
        raise ValueError("MOLECULE_RSI_ROUNDS must be 1..8")
    cap = os.environ.get("MOLECULE_RSI_TRAIN_ROUNDS", "").strip()
    if cap and not EVAL_MODE.get():
        capped = int(cap)
        if not 1 <= capped <= 8:
            raise ValueError("MOLECULE_RSI_TRAIN_ROUNDS must be 1..8")
        return min(count, capped)
    return count


def settings() -> dict:
    return dict(rounds=rounds(), retry_unsolved=retry_unsolved(),
                train_rounds=os.environ.get("MOLECULE_RSI_TRAIN_ROUNDS", "") or None)


def quality(text, row):
    """What counts as better: task reward first, then a parseable answer, then similarity. Whether
    the row is solved by the requested edit rides along last, so it only decides ties."""
    from rl.molecule import score_molecule
    value = score_molecule(text, row)
    solved = bool(value["success"]) and not value.get("guard")
    return (float(value["reward"]), bool(value["valid"]), float(value["similarity"]), solved)


def unfinished(scores):
    """Rows not yet solved by the requested edit, which are the ones worth revising."""
    return [i for i, s in enumerate(scores) if not s[3]]
