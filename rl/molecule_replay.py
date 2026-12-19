"""Replay a recorded first pass so two revision policies can be compared on identical inputs.

The kept rate cannot settle whether module B learned anything, because an untrained policy revises
its own much worse first pass: it is handed easier repairs (a far larger share of its answers do not
parse at all) and the two rates therefore measure different problems. This module freezes one run's
first pass, together with the site that produced it, and lets any policy revise exactly those rows
under the same budget. Only the revision policy then differs.

What is replayed is a model's own earlier answer and its own earlier site index. No target molecule
and no property label is read: the recorded rows are already the ``source_only_row`` allowlist, and
nothing here consults the ``truth`` beyond the source and the instruction used to key a row.

Off unless MOD_FIRST_PASS_LOAD names a first_pass.jsonl, so no training run is affected.
"""

from __future__ import annotations

import os

# Row key -> (answer text, site index, first-pass token ids, edit mask). Loaded once per process.
_FROZEN = None



def enabled() -> bool:
    return bool(os.environ.get("MOD_FIRST_PASS_LOAD", "").strip())


def _key(row) -> str:
    import json
    from rl.molecule_site_index import menu_identity
    return json.dumps([row.get('source_smiles'), row.get('instruction'), row.get('molecule_task'),
                       menu_identity(row.get('mod_edit_index'))], sort_keys=True)


def frozen():
    """{row key: (answer, site index, token ids, edit mask)} from the recorded run, or {} when replay is off."""
    global _FROZEN
    if _FROZEN is None:
        loaded = {}
        path = os.environ.get("MOD_FIRST_PASS_LOAD", "").strip()
        if path:
            import json
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    try:
                        record = json.loads(line)
                    except ValueError as error:
                        raise ValueError("Malformed replay record") from error
                    truth = record.get("truth")
                    if isinstance(truth, str):
                        truth = json.loads(truth)
                    if not isinstance(truth, dict):
                        raise ValueError("Replay record lacks source metadata")
                    menu = truth.get("mod_edit_index")
                    site = record.get("site_id")
                    ids, mask = record.get("first_pass_ids"), record.get("edit_mask")
                    if site is None and isinstance(menu, list) and not menu:
                        # The rules found no window, so there was no index to write. A record with
                        # its tokens replays as it is, since evaluation still meets the row. One
                        # without tokens is skipped. A missing menu is a damaged record and raises.
                        if not ids:
                            continue
                    elif not isinstance(site, int) or isinstance(site, bool) or site < 0:
                        raise ValueError("Replay requires recorded site_id; regenerate this first pass")
                    elif isinstance(menu, list) and menu and site >= len(menu):
                        raise ValueError("Replay site_id outside recorded menu")
                    if not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids):
                        raise ValueError("Exact replay requires recorded first_pass_ids; regenerate this first pass")
                    if not isinstance(mask, list) or len(mask) != len(ids) or any(type(x) is not bool for x in mask):
                        raise ValueError("Exact replay requires recorded edit_mask; regenerate this first pass")
                    # Evaluation resume appends a regenerated row. Match the first-pass report:
                    # the last complete record for the same input AND menu is authoritative.
                    loaded[_key(truth)] = (str(record.get("first_pass") or ""),
                                            site, record.get("first_pass_ids"), record.get("edit_mask"))
            if not loaded:
                raise ValueError(f"MOD_FIRST_PASS_LOAD holds no usable rows: {path}")
        _FROZEN = loaded
    return _FROZEN


def site_for(row):
    """The recorded site index for this row, or None when it was not recorded."""
    if not enabled():
        return None
    if _key(row) not in frozen():
        raise ValueError("Replay input/menu missing from frozen run")
    return frozen()[_key(row)][1]


def answer_for(row):
    """The recorded first-pass text for this row, or None."""
    return (frozen().get(_key(row)) or (None, None))[0] if enabled() else None


def replace(out, prompt, tokenizer, rows, gen_length, allowed=None):
    """Overwrite each row's sampled answer with the recorded one. Returns how many were replaced."""
    import torch
    if not enabled():
        return 0
    replaced = 0
    for index, row in enumerate(rows):
        text = answer_for(row)
        if text is None:
            raise ValueError("Replay input/menu missing from frozen run")
        entry = frozen()[_key(row)]
        ids, saved_mask = entry[2], entry[3]
        if (not isinstance(ids, list) or len(ids) != gen_length
                or any(type(x) is not int or x < 0 for x in ids)):
            raise ValueError("Exact replay requires original first_pass_ids with matching generation budget")
        if (not isinstance(saved_mask, list) or len(saved_mask) != gen_length
                or any(type(x) is not bool for x in saved_mask)):
            raise ValueError("Exact replay requires recorded edit_mask")
        if allowed is None or saved_mask != allowed[index].tolist():
            raise ValueError("Replay writable mask differs from recorded canvas")
        out[index, prompt.shape[1]:] = torch.tensor(ids, device=out.device, dtype=out.dtype)
        replaced += 1
    return replaced
