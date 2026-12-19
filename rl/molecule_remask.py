"""Bounded local correction of committed molecular tokens."""
from __future__ import annotations

import math
import os
import re

MAX_SPANS = 4

import torch

from rl.molecule_block import keep_best, sequential_limit
from rl.molecule_canvas import FALLBACK_SLOTS, FORBID, GRAMMAR_RULED, build_batch, edit_enabled, model_chooser
from rl.molecule_grammar import enabled as grammar_enabled
from rl.molecule_policy import fix_mode, site_mode, staged_policy


def remask_enabled(task=""):
    from rl.molecule_tasks import switch
    return switch("MOLECULE_REMASK", "0", task).lower() in ("1", "true", "yes", "on")


def enabled():
    return edit_enabled() or remask_enabled()


def settings():
    rounds = int(os.environ.get("MOLECULE_REMASK_ROUNDS", "1"))
    # With a canvas the eligible slots are just the hole, and its defects are structural (a stray
    # branch, a duplicated ring) rather than one character, so refill the whole hole. Without a
    # canvas the slots span the whole answer, where reopening everything is plain regeneration.
    fraction = float(os.environ.get("MOLECULE_REMASK_FRACTION", "1.0" if edit_enabled() else "0.25"))
    trigger = os.environ.get("MOLECULE_REMASK_TRIGGER", "invalid")
    if not 1 <= rounds <= 8 or not 0 < fraction <= 1 or trigger not in ("invalid", "unsuccessful"):
        raise ValueError("MoD remask: rounds=1..8, fraction=(0,1], trigger=invalid|unsuccessful")
    return rounds, fraction, trigger


def agent_enabled() -> bool:
    """MOLECULE_AGENT=1 runs the revision loop on rows that have no canvas."""
    return os.environ.get("MOLECULE_AGENT", "0").strip().lower() in ("1", "true", "yes", "on")


def validate(model_path, dataset, trainer_type="stable_drl", block_length=None):
    from rl.molecule_mumo import settings as mumo_settings
    cfg = mumo_settings()
    if not enabled():
        # The bonus reshapes the MuMO training reward, but only MoD's tag records it, so a baseline
        # arm carrying it would land in the unmodified reward's directory.
        if cfg['joint_bonus']:
            raise ValueError('MOLECULE_MUMO_JOINT_BONUS reshapes the reward and is only recorded in '
                             "MoD's run identity; unset it for non-MoD arms")
        return
    supported = ("GSAI-ML/LLaDA-8B-Base", "GSAI-ML/LLaDA-8B-Instruct", "GSAI-ML/LLaDA-1.5",
                 "Dream-org/Dream-v0-Base-7B", "Dream-org/Dream-v0-Instruct-7B",
                 "inclusionAI/LLaDA2.0-mini", "inclusionAI/LLaDA2.1-mini", "inclusionAI/LLaDA2.2-flash",
                 "JetLM/SDAR-8B-Chat-b32", "Gen-Verse/TraDo-8B-Instruct", "Gen-Verse/TraDo-8B-Thinking")
    if str(model_path) not in supported or dataset != "molecule" or trainer_type != "stable_drl":
        raise ValueError("MoD edit/remask requires standalone stable_drl + molecule on LLaDA-8B/1.5, Dream, LLaDA2-mini/flash, SDAR or TraDo")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("MoD edit/remask currently supports one GPU")
    if os.environ.get("MOLECULE_EVAL_PROMPT", ""):
        raise ValueError("MoD edit/remask uses the shared molecular prompt, not MOLECULE_EVAL_PROMPT")
    settings()
    from rl.molecule_tasks import enabled as mfm_enabled, sampling, val_per_task
    if mfm_enabled():
        # Refuse a mistyped sampling or holdout size before the model loads.
        sampling(), val_per_task()
        # Per-task revision runs only inside the RSI loop, so a revising task needs it on globally.
        from rl.molecule import MOLECULE_MUMO_TASKS, MOLECULE_TOMG_TASKS
        from rl.molecule_rsi import enabled as rsi_enabled, rounds as rsi_rounds
        from rl.molecule_policy import index_entropy
        for task in MOLECULE_TOMG_TASKS + MOLECULE_MUMO_TASKS:
            if remask_enabled(task) and not (remask_enabled() and rsi_enabled() and rsi_enabled(task)):
                raise ValueError(f"MFM task {task} revises, which needs MOLECULE_REMASK=1 and "
                                 "MOLECULE_RSI=1 globally and MOLECULE_RSI on for that task")
            rsi_rounds(task)
            index_entropy(task)
            mumo_settings(task)
    from rl.molecule_credit import fills_per_site, exploration
    if (fills_per_site() > 1 or exploration()) and (not edit_enabled() or site_mode() != 'policy'
            or not __import__('rl.molecule_site_index', fromlist=['x']).enabled()):
        raise ValueError('Nested/exploratory MoD requires the learned edit-index policy')
    if fills_per_site() > 1 and __import__('rl.molecule_edit', fromlist=['x']).del_pure():
        raise ValueError('Nested MoD learns fillings and cannot use pure deletion')
    if cfg['keep_best'] and not staged_policy():
        raise ValueError('MuMO keep-best needs a staged learned policy to train rejected attempts correctly')
    if cfg['holes'] > 1 and (not edit_enabled() or site_mode() != 'policy'):
        raise ValueError('MuMO multi-hole editing requires MOLECULE_EDIT=1 and MOLECULE_EDIT_SITE=policy')
    from rl.molecule_block import enabled as block_canvas, settings as block_settings
    if block_canvas():
        block = block_settings()
        if not edit_enabled() or site_mode() != 'policy':
            raise ValueError('Block canvases are the editing action, so they need '
                             'MOLECULE_EDIT=1 and MOLECULE_EDIT_SITE=policy')
        # The canvas claims to be a native diffusion block. If it is not the block the sampler
        # actually denoises, the claim is false and the released width means nothing.
        if block_length is not None and int(block_length) != block['block']:
            raise ValueError(f"MOLECULE_BLOCK_SIZE={block['block']} must equal the sampler's "
                             f"block_length={int(block_length)}")
    # The constraint reads the frozen scaffold to know what is already open, so it is only
    # meaningful on a seeded canvas. On a fully masked row it would be constraining the tags.
    if grammar_enabled() and not edit_enabled():
        raise ValueError('MOLECULE_GRAMMAR constrains a seeded canvas and needs MOLECULE_EDIT=1')


def identity():
    rounds, fraction, trigger = settings() if remask_enabled() else (0, 0, "invalid")
    config = dict(edit=edit_enabled(), remask=remask_enabled(), rounds=rounds,
                fraction=fraction, trigger=trigger,
                reward=os.environ.get("MOLECULE_REWARD", "mix"),
                property_reward=os.environ.get("MOLECULE_PROPERTY_REWARD", "repo"),
                copy_penalty=os.environ.get("MOLECULE_COPY_PENALTY", "0"),
                site=site_mode(), fix=fix_mode(),
                slack=__import__("rl.molecule_edit", fromlist=["x"]).slack_settings(),
                chem_prompt=__import__("rl.molecule", fromlist=["x"]).chem_prompt())
    if __import__("rl.molecule_site_index", fromlist=["x"]).enabled():
        config['edit_index'] = __import__("rl.molecule_site_index", fromlist=["x"]).max_sites()
    if __import__("rl.molecule_rsi", fromlist=["x"]).enabled():
        config['rsi'] = __import__("rl.molecule_rsi", fromlist=["x"]).settings()
    from rl.molecule_credit import fills_per_site, exploration
    if config.get('edit_index') and fills_per_site() > 1:
        config['fills_per_site'] = fills_per_site()
    if config.get('edit_index') and exploration():
        config['index_exploration'] = exploration()
    if config.get('edit_index') and __import__("rl.molecule_policy", fromlist=["x"]).index_clip():
        config['edit_index_clip'] = __import__("rl.molecule_policy", fromlist=["x"]).index_clip()
    if config.get('edit_index') and __import__("rl.molecule_policy", fromlist=["x"]).index_weight() != 1:
        config['edit_index_weight'] = __import__("rl.molecule_policy", fromlist=["x"]).index_weight()
    if config.get('edit_index') and __import__("rl.molecule_policy", fromlist=["x"]).index_entropy():
        config['edit_index_entropy'] = __import__("rl.molecule_policy", fromlist=["x"]).index_entropy()
    if config.get('edit_index') and __import__("rl.molecule_site_index", fromlist=["x"]).temperature() != 1:
        config['edit_index_temp'] = __import__("rl.molecule_site_index", fromlist=["x"]).temperature()
    if __import__("rl.molecule_edit", fromlist=["x"]).shrink_hint():
        config['shrink_hint'] = True
    if __import__("rl.molecule_edit", fromlist=["x"]).property_delete():
        config['property_delete'] = True
    if __import__("rl.molecule_policy", fromlist=["x"]).stop_score():
        config['stop_score'] = __import__("rl.molecule_policy", fromlist=["x"]).stop_score()
    if __import__("rl.molecule", fromlist=["x"]).reward_similarity() != "0":
        mode = __import__("rl.molecule", fromlist=["x"]).reward_similarity()
        config['reward_sim'] = True if mode == '1' else mode
    if __import__("rl.molecule", fromlist=["x"]).reward_guard():
        config['reward_guard'] = __import__("rl.molecule", fromlist=["x"]).reward_guard()
    if __import__("rl.molecule_edit", fromlist=["x"]).hole_fit():
        config['hole_fit'] = True
    from rl.molecule_tasks import enabled as mfm_enabled, overrides as task_overrides, sampling, val_per_task
    if mfm_enabled():
        # Sampling and holdout size change what the run trains and selects on, so a resume must not cross them.
        config['mfm'] = dict(switches=dict(task_overrides()), sampling=sampling(), val_per_task=val_per_task())
    tasks = os.environ.get("MOLECULE_TASKS", "")
    # Under MFM "all" names the same switches as an empty selection. Single task runs keep MoD's name.
    if mfm_enabled() and tasks.strip().lower() == "all":
        tasks = ""
    # Only a run that has SubComponent in it is changed by the switch, so only its name records it.
    if __import__("rl.molecule_edit", fromlist=["x"]).blind_sub() and (
            not tasks or "SubComponent" in tasks or "tomg" in tasks.lower()):
        config['blind_sub'] = True
    if __import__("rl.molecule_edit", fromlist=["x"]).del_pure() and (
            not tasks or "DelComponent" in tasks or "tomg" in tasks.lower()):
        config['del_pure'] = "capped"
    if not __import__("rl.molecule", fromlist=["x"]).group_table():
        config['group_table'] = False
    if enabled():
        from rl.molecule_mumo import settings as mumo_settings
        from rl.molecule_block import enabled as block_canvas, settings as block_settings
        config['mumo'] = mumo_settings()
        # The canvas settings change the action space and the rollout, so a resume must not accept a
        # checkpoint trained under different ones.
        config['block_canvas'] = block_settings() if block_canvas() else False
        # Both change what the policy may write or prefer, so a resume must not cross them.
        config['grammar'] = grammar_enabled()
        config['source_only_reward'] = True
        config["training_objective"] = ("staged_policy_v3" if staged_policy()
                                          else "last_conditional_forbidden_v2")
        if config["reward"] == "graded":
            from rl.molecule_repair import weight
            config["repair_weight"] = weight()
    # harness trains on goal sets instead of task names. The key is absent when harness is off, so every
    # existing checkpoint keeps a byte-identical identity and resumes unchanged.
    from rl.molecule_harness import identity as harness_identity
    harness = harness_identity()
    if harness:
        config["harness"] = harness
    return config


def variant_tag():
    """Run/checkpoint/eval name suffix: every setting that departs from the MoD defaults below.

    A setting that changes the reward or the rollout must appear here, otherwise two arms would
    share a directory and a resume could silently mix them. Settings left at their default are
    omitted so the common case stays short.
    """
    if not enabled():
        return ""
    config = identity()
    cfg = config['mumo']
    from rl.molecule_block import tag as block_tag
    from rl.molecule_tasks import tag as mfm_tag
    parts = []
    # A run training several tasks at once keeps its per-task table in the name, so two MFM arms
    # that differ only in that table cannot share a checkpoint directory.
    if mfm_tag():
        parts.append(mfm_tag())
    if not config['edit']:
        parts.append("noedit")
    if not config['remask']:
        parts.append("noremask")
    if not staged_policy():
        parts.append("pg2")
    if not config.get('grammar'):
        parts.append("nogc")
    if config.get('edit_index'):
        parts.append(("idx" if config['edit_index'] == 6 else f"idx{config['edit_index']}")
                     + (f"c{config['edit_index_clip']:g}".replace(".", "p") if config.get('edit_index_clip') else "")
                     + (f"w{config['edit_index_weight']:g}".replace(".", "p") if config.get('edit_index_weight') else "")
                     + (f"e{config['edit_index_entropy']:g}".replace(".", "p") if config.get('edit_index_entropy') else "")
                     + (f"t{config['edit_index_temp']:g}".replace(".", "p") if config.get('edit_index_temp') else ""))
    if config.get('fills_per_site'):
        parts.append(f"nested{config['fills_per_site']}")
    if config.get('index_exploration'):
        parts.append(f"explore{config['index_exploration']:g}".replace('.', 'p'))
    if config.get('stop_score'):
        parts.append(f"st{config['stop_score']:g}".replace(".", "p"))
    if config.get('property_delete'):
        parts.append("pd")
    if config.get('shrink_hint'):
        parts.append("sh")
    if config.get('rsi'):
        # The published arm is two rounds that stop on a failed attempt, so it keeps the bare tag
        # and every departure from it is named, new default included.
        parts.append(f"rsi{'' if config['rsi']['rounds'] == 2 else config['rsi']['rounds']}"
                     + ("u" if config['rsi'].get('retry_unsolved') else ""))
    if config.get('reward_sim'):
        parts.append("rs" if config['reward_sim'] in (True, "1") else "rss")
    if config.get('reward_guard'):
        parts.append("rg" if config['reward_guard'] == 1 else f"rg{config['reward_guard']:g}".replace(".", "p"))
    if config.get('hole_fit'):
        parts.append("fit")
    if config.get('blind_sub'):
        parts.append("bs")
    if config.get('del_pure'):
        parts.append("dpc")
    if config.get('group_table') is False:
        parts.append("nt")
    base, frac = config.get('slack', (4, 0.5))
    if (base, frac) != (4, 0.5):
        parts.append(f"sk{base:g}p{frac:g}")
    block = block_tag()
    if block:
        parts.append(block.lstrip('_'))
    mumo = []
    if cfg['holes'] != 1:
        mumo.append(f"mh{cfg['holes']}")
    # The per-hole budget and slack are read only inside propose_plans, which runs when more than
    # one hole is opened. With a single hole they change nothing, so naming them would record a
    # setting the run did not actually use.
    if cfg['holes'] > 1:
        if cfg['budget'] != 32:
            mumo.append(f"b{cfg['budget']}")
        if cfg.get('slack', 2) != 2:
            mumo.append(f"sl{cfg['slack']}")
    if cfg['fraction'] != 0.35:
        mumo.append(f"e{cfg['fraction']:g}")
    if cfg['feedback']:
        mumo.append("fb")
    if cfg['joint_bonus']:
        mumo.append(f"jb{cfg['joint_bonus']:g}")
    if cfg['keep_best']:
        mumo.append("kb")
    if cfg['decode'] != 'joint':
        mumo.append(cfg['decode'])
    parts += mumo
    if config.get("repair_weight") is not None:
        parts.append(f"repairw{config['repair_weight']:g}")
    if config['edit'] and config['site'] != 'policy':
        parts.append(f"site{config['site']}")
    if config.get('chem_prompt'):
        parts.append("chem")
    if config['remask']:
        if config.get('fix', 'rule') != 'policy':
            parts.append(f"fix{config['fix']}")
        if config['rounds'] != 1:
            parts.append(f"n{config['rounds']}")
        if config['fraction'] != 1:
            parts.append(f"f{config['fraction']:g}")
        if config['trigger'] != 'invalid':
            parts.append(config['trigger'][:6])
    if config['reward'] != "edit":
        parts.append(f"rw{config['reward']}")
    if config['property_reward'] != "binary":
        parts.append(f"pr{config['property_reward']}")
    if str(config['copy_penalty']) not in ("1", "True"):
        parts.append("nocp")
    # harness last, so a harness run is obvious at the end of the directory name and can never land on a
    # MoD or MFM directory. Empty when harness is off, which is what keeps those names unchanged.
    from rl.molecule_harness import variant_tag as harness_tag
    harness = harness_tag()
    if harness:
        parts.append(harness)
    return ("_" + "_".join(parts)).replace('.', 'p') if parts else ""


def answer_region(text):
    """Span of the answer the scorer will read, so a repair lands where the reward looks."""
    from rl.molecule import _EOS_TOKENS
    for eos in _EOS_TOKENS:
        text = text.split(eos, 1)[0]
    answers = list(re.finditer(r"<answer\s*>(.*?)</answer\s*>", text, re.S | re.I))
    offset = answers[-1].start(1) if answers else 0
    body = answers[-1].group(1) if answers else text
    nested = list(re.finditer(r"<SMILES?\s*>(.*?)</SMILES?\s*>", body, re.S | re.I))
    if nested:
        match = nested[-1]
        return match.group(1), offset + match.start(1), offset + match.end(1)
    if answers:
        return body, offset, offset + len(body)
    return None


def valid_answer(ids, tokenizer):
    from rl.molecule import extract_molecule_answer
    return bool(extract_molecule_answer(tokenizer.decode(ids.tolist(), skip_special_tokens=False), strict=False))


def suspect_characters(smiles):
    """Syntax locations first, then RDKit atom-level valence/aromaticity errors."""
    from rdkit import Chem, rdBase
    from rl.molecule_edit import _Layout

    bad, stack, rings = set(), [], {}
    atom_tokens = list(re.finditer(r"\[[^\]]*\]|Br|Cl|[BCNOSPFIbcnops*]|%\d{2}|\d|[()]", smiles))
    for token in atom_tokens:
        value, position = token.group(), token.start()
        if value == "(":
            stack.append(position)
        elif value == ")":
            if stack:
                stack.pop()
            else:
                bad.add(position)
        elif value.isdigit() or value.startswith("%"):
            if value in rings:
                rings.pop(value)
            else:
                rings[value] = position
    bad.update(stack)
    bad.update(rings.values())
    # Characters outside the SMILES alphabet (e.g. a stray "x") are defects the grammar scan skips.
    bad.update(i for i, c in enumerate(smiles) if not re.fullmatch(r"[A-Za-z0-9@+\-\[\]()=#$/\\%.*]", c))
    if smiles.count("[") != smiles.count("]"):
        bad.update(i for i, c in enumerate(smiles) if c in "[]")
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is not None:
            units = _Layout(smiles, strict=False).units
            for problem in Chem.DetectChemistryProblems(mol):
                indices = ([problem.GetAtomIdx()] if hasattr(problem, "GetAtomIdx")
                           else list(problem.GetAtomIndices()) if hasattr(problem, "GetAtomIndices") else [])
                for index in indices:
                    if index < len(units):
                        bad.update(range(*units[index]))
    return bad


def correction_mask(ids, tokenizer, row, allowed, fraction, trigger, choices=None):
    """Locate a small span without reading a reference answer or target labels.

    ``choices`` collects every candidate span instead of committing to one, so the model picks the region.
    """
    from rl.molecule import extract_molecule_answer, score_molecule
    from rl.molecule_mumo import is_mumo, settings as mumo_settings

    text = tokenizer.decode(ids.tolist(), skip_special_tokens=False)
    region = answer_region(text)
    selected = torch.zeros_like(allowed, dtype=torch.bool)
    if region is None:
        return selected
    body, start, end = region
    nonspace = [i for i, c in enumerate(body) if not c.isspace()]
    # Localisation needs literal region text so character positions stay meaningful, but the
    # validity test uses the scorer's own extraction so a stray wrapper is not called a defect.
    smiles = "".join(body[i] for i in nonspace)
    extracted = extract_molecule_answer(text, strict=False)
    valid = bool(extracted)
    if valid:
        if trigger == "invalid":
            return selected
        from rl.molecule_mumo import source_only_row
        truth = source_only_row(row)
        try:
            scored = score_molecule(f"<answer>{extracted}</answer>", truth)
            if scored["success"] and not scored.get("guard") and (not is_mumo(row) or scored['similarity'] >= .5):
                return selected
        except Exception:
            if staged_policy():
                raise  # Do not silently turn an unavailable property oracle into STOP.
            return selected
    boundaries = [0] + [len(tokenizer.decode(ids[:i].tolist(), skip_special_tokens=False))
                        for i in range(1, len(ids) + 1)]
    eligible = [i for i in range(len(ids)) if bool(allowed[i])
                and boundaries[i] >= start and boundaries[i + 1] <= end
                and boundaries[i + 1] > boundaries[i]]
    if not eligible:
        return selected
    bad = suspect_characters(smiles) if not valid else set()
    locations = {start + nonspace[i] for i in bad if i < len(nonspace)}
    hits = [i for i in eligible if any(boundaries[i] <= p < boundaries[i + 1] for p in locations)]
    cap = max(1, math.ceil(len(eligible) * fraction))
    if choices is not None and is_mumo(row) and mumo_settings()['feedback']:
        # Keep candidate repairs local to each hole; a valid but unsuccessful answer gets
        # several regions to compare under the self-evaluated property feedback.
        groups = []
        for position in eligible:
            if not groups or position != groups[-1][-1] + 1:
                groups.append([])
            groups[-1].append(position)
        for group in groups:
            local_hits = [i for i in hits if i in group]
            centres = local_hits or [group[len(group) // 2]]
            if len(groups) == 1 and not local_hits:
                centres = [group[int((len(group) - 1) * f)] for f in (0, .5, 1)]
            for centre in centres:
                span = sorted(sorted(group, key=lambda i: (abs(i - centre), i))[:min(cap, len(group))])
                if span and span not in choices:
                    choices.append(span)
                if len(choices) >= MAX_SPANS:
                    return selected
        return selected
    for span in _candidate_spans(eligible, hits, cap, choices):
        selected[span] = True
        if choices is not None:
            choices.append(sorted(span))
            selected[:] = False
    return selected


def _candidate_spans(eligible, hits, cap, choices):
    """The spans worth reopening, most suspicious first.

    With ``choices`` the caller wants the whole menu so the model can pick one; otherwise only the
    single best span is produced and the rule decides, as before.
    """
    centres = hits or [eligible[len(eligible) // 2]]
    seen = []
    for centre in centres[: (MAX_SPANS if choices is not None else 1)]:
        span = sorted(eligible, key=lambda i: (abs(i - centre), i))[:cap]
        key = tuple(sorted(span))
        if span and key not in seen:
            seen.append(key)
            yield span


def _effective_forbidden(rejected, attempted):
    """Replay the sampler's ban support, including exhausted-slot fallback.

    A sampled token present in any ban layer identifies a slot where the
    sampler restored its entire pre-ban support. Clear ALL layers at that
    slot, not just the sampled token: otherwise loss has a different
    normalizing denominator. Other slots retain every recorded ban.
    """
    stack = rejected if rejected.dim() == 3 else rejected.unsqueeze(0)
    restored = ((stack >= 0) & (stack == attempted.unsqueeze(0))).any(dim=0)
    effective = stack.masked_fill(restored.unsqueeze(0), -1)
    return effective if rejected.dim() == 3 else effective[0]


def _dump_first_pass(completion, tokenizer, rows, site_record=None, allowed=None):
    """MOD_FIRST_PASS_DUMP=path appends each row's pre-remask answer: with greedy decoding it is
    exactly the remask-off output, so one run yields a paired on/off comparison."""
    path = os.environ.get("MOD_FIRST_PASS_DUMP")
    if not path:
        return
    import json
    from rl.molecule import trim_padding
    from rl.molecule_canvas import BAN_SUPPORT_VERSION
    from rl.molecule_rsi import enabled as rsi_enabled, settings as rsi_settings
    from rl.molecule_policy import stop_score
    # A tag alone cannot distinguish historical single bans from accumulated
    # bans. Record the executing protocol without changing checkpoint identity.
    protocol = dict(ban_support=BAN_SUPPORT_VERSION,
                    rsi_active=bool(edit_enabled() and remask_enabled() and rsi_enabled()),
                    rsi=rsi_settings(), stop_score=stop_score())
    with open(path, "a", encoding="utf-8") as handle:
        for index, (ids, row) in enumerate(zip(completion, rows)):
            entry = site_record[index] if site_record else None
            selected = entry['taken_uid'] if entry and entry.get('kind') == 'index' else None
            if selected is None and len(row.get("mod_edit_index") or []) == 1:
                selected = 0
            handle.write(json.dumps({"truth": row, "site_id": selected,
                "revision_protocol": protocol,
                "first_pass_ids": ids.tolist(),
                "edit_mask": allowed[index].tolist() if allowed is not None else None,
                "first_pass": trim_padding(tokenizer.decode(
                ids.tolist(), skip_special_tokens=False), tokenizer)}, ensure_ascii=False) + "\n")


def generate(*args, **kwargs):
    """Seeded MoD rollout: canvas, first pass and revisions. See ``_generate``."""
    from rl.molecule_canvas import ATOM_CAP
    token = ATOM_CAP.set(None)
    try:
        return _generate(*args, **kwargs)
    finally:
        ATOM_CAP.reset(token)


def _generate(prompt, tokenizer, rows, draw, gen_length, mask_id, step=0, score=None, return_forbidden=False,
              revision_observer=None, token_bans=True):
    """draw(seed) samples only mask slots; returns final output, action mask, counters.

    ``score(canvas_ids)`` returns logits for prompt+canvas. When given, the model picks the canvas
    by writing an index into the rule menu instead of taking the rule ranking.
    """
    from rl.molecule_mumo import source_only_row, is_mumo, settings as mumo_settings, PARALLEL_EDIT, revision_feedback
    from rl.molecule_tasks import row_task, enabled as mfm_enabled
    rows = [source_only_row(row) for row in rows]
    raw_draw = draw
    joint = []
    def draw(seed):
        cfg = mumo_settings()
        if mfm_enabled():
            # Batch wide flag: MFM batches hold one task, and validation splits its decode by task.
            parallel = cfg['decode'] == 'joint' and bool(rows) and all(
                is_mumo(row) and mumo_settings(row_task(row))['holes'] > 1 for row in rows)
        else:
            parallel = cfg['holes'] > 1 and cfg['decode'] == 'joint' and any(is_mumo(row) for row in rows)
        joint.append(parallel)
        context = PARALLEL_EDIT.set(parallel)
        try:
            return raw_draw(seed)
        finally:
            PARALLEL_EDIT.reset(context)
    if staged_policy() and score is None:
        raise ValueError("MoD learned policies require a model scoring callback")
    ruled_before, fallback_before = GRAMMAR_RULED.get(), FALLBACK_SLOTS.get()
    chooser, site_stats, site_record = None, {}, None
    if edit_enabled() and score is not None and site_mode() in ("model", "policy"):
        try:
            if site_mode() == "policy":
                from rl.molecule_site_index import enabled as edit_index, chooser as menu_chooser
                if edit_index():
                    # One batched forward reads the index the model wrote, rather than one forward
                    # per candidate: the decision inference makes is the one training optimised.
                    chooser, site_record = menu_chooser(
                        rows, tokenizer, gen_length, mask_id, prompt, score, stats=site_stats)
                else:
                    from rl.molecule_policy import policy_chooser
                    chooser, site_record = policy_chooser(
                        rows, tokenizer, gen_length, mask_id, prompt, score, step, stats=site_stats)
            else:
                chooser = model_chooser(rows, tokenizer, gen_length, mask_id, prompt, score, step,
                                        stats=site_stats)
        except Exception as error:
            if site_mode() == "policy":
                raise
            print(f"[MoD] site selection unavailable ({error}); using the rule ranking", flush=True)
    built = (build_batch(rows, tokenizer, gen_length, mask_id, prompt.device, step, chooser)
             if edit_enabled() else None)
    seed = None if built is None else built[0]
    decided = None if built is None else built[2]
    if built is not None:
        from rl.molecule_canvas import ATOM_CAP, shrink_rows
        ATOM_CAP.set(shrink_rows(rows, built[1], prompt.device))
    allowed = (seed == mask_id) if seed is not None else torch.ones(
        (len(rows), gen_length), dtype=torch.bool, device=prompt.device)
    # A batch of outright deletions holds no slot to denoise: its canvas already is the answer.
    out = (torch.cat([prompt, seed.to(prompt.device)], dim=1)
           if seed is not None and not bool((seed == mask_id).any()) else draw(seed))
    # Replay, when armed, swaps the sampled answer for a recorded one so a second policy revises the
    # identical rows. It is off in every training run and reads only this model's own earlier output.
    from rl.molecule_replay import replace as replay_first_pass
    replayed = replay_first_pass(out, prompt, tokenizer, rows, gen_length, allowed)
    if replayed and seed is not None:
        replay_ids = out[:, prompt.shape[1]:]
        if not torch.equal(replay_ids[~allowed], seed.to(out.device)[~allowed]):
            raise ValueError("Replay tokenization does not preserve the frozen canvas; record token IDs for exact replay")
    first_pass = out[:, prompt.shape[1]:].clone()
    _dump_first_pass(first_pass, tokenizer, rows, site_record, allowed)
    actions = allowed.clone()
    if decided is not None:
        actions |= decided
    forbidden = torch.full_like(out[:, prompt.shape[1]:], -1)
    # `seeded` is the headline health number of the edit arm: a row that could not be excised
    # silently falls back to full regeneration, so a low count means the arm is not what it claims.
    stats = {"seeded": sum(built[1]) if built else 0, "rows": len(rows), "remasked": 0,
             "remask_tokens": 0, "model_sites": int(chooser is not None), **site_stats}
    if replayed:
        stats['replayed'] = replayed
    # Rising edges of the mask, over seeded rows only: a row that could not be excised is fully
    # masked, which would otherwise be counted as a single, very wide hole.
    live = torch.tensor(built[1] if built else [False] * len(rows), device=allowed.device)
    runs = (allowed & ~torch.cat([torch.zeros_like(allowed[:, :1]), allowed[:, :-1]], dim=1)).sum(1)
    stats['holes_mean'] = float(runs[live].float().mean()) if bool(live.any()) else 0.0
    fix_logps = None
    from rl.molecule_canvas import ATOM_CAP
    cap = ATOM_CAP.get()
    extra = {"site_record": site_record, "edit_token_mask": actions.clone(), "repair_stages": [],
             "atom_cap": None if cap is None else cap.clone()}
    if edit_enabled() and site_mode() == "policy" and sequential_limit() > 1:
        out, allowed = _sequential_canvases(out, prompt, rows, tokenizer, gen_length, mask_id,
                                            score, step, draw, allowed, extra, stats)
    from rl.molecule_rsi import enabled as rsi_enabled
    # The revision loop needs a writable region and a verifier, not a source-anchored canvas.
    # Editing and optimisation rows get the canvas window; generation and understanding rows have
    # no source molecule, so the whole answer region is writable and the loop still applies: the
    # decision "what is still unmet, which part do I rewrite, do I stop" is the same one.
    rsi_on = remask_enabled() and rsi_enabled() and score is not None
    if rsi_on and not edit_enabled() and not agent_enabled():
        rsi_on = False
    if remask_enabled() and not rsi_on:
        stats["valid_before"] = sum(valid_answer(ids, tokenizer) for ids in out[:, prompt.shape[1]:])
        rounds, fraction, trigger = settings()
        revision_allowed = allowed.clone()
        for _ in range(rounds):
            completion = revision_feedback(out[:, prompt.shape[1]:], tokenizer, rows)
            if fix_mode() == "policy" and score is not None:
                holes, fix_record = _policy_holes(completion, tokenizer, rows, revision_allowed, fraction,
                                             trigger, prompt, score, gen_length, mask_id)
                fix_logps = [None if e is None else e["logp"] for e in fix_record]
                from rl.molecule_policy import STOP
                for row_index, entry in enumerate(fix_record):
                    if entry is not None and entry["taken_uid"] == STOP:
                        revision_allowed[row_index] = False
            else:
                fix_record = None
                holes = torch.stack([correction_mask(ids, tokenizer, row, available, fraction, trigger)
                                     for ids, row, available in zip(completion, rows, allowed)])
            active = holes.any(dim=1)
            if not bool(active.any()):
                extra["repair_stages"].append(dict(before=completion.clone(), after=completion.clone(),
                    token_mask=holes.clone(), forbidden=torch.full_like(completion, -1), record=fix_record))
                break
            rejected = torch.where(holes, completion, torch.full_like(completion, -1))
            forbidden = torch.where(active[:, None], rejected, forbidden)
            token = FORBID.set(rejected)
            try:
                out = draw(completion.masked_fill(holes, mask_id))
            finally:
                FORBID.reset(token)
            attempted = out[:, prompt.shape[1]:].clone()
            rejected = _effective_forbidden(rejected, attempted)
            forbidden = torch.where(active[:, None], rejected, forbidden)
            accepted = active.clone()
            if mumo_settings()['keep_best']:
                accepted = _keep_better(out, completion, attempted, active, rows, tokenizer,
                                        prompt.shape[1], only_mumo=True)
            extra["repair_stages"].append(dict(before=completion.clone(),
                after=attempted, token_mask=holes.clone(), accepted=accepted,
                forbidden=rejected.clone(), record=fix_record))
            stats['repair_accepted'] = stats.get('repair_accepted', 0) + int(accepted.sum())
            stats['repair_rejected'] = stats.get('repair_rejected', 0) + int((active & ~accepted).sum())
            # Legacy non-policy arms retain their last-action objective.
            actions = torch.where(active[:, None], holes, actions)
            stats["remasked"] += int(active.sum())
            stats["remask_tokens"] += int(holes.sum())
        stats["valid_after"] = sum(valid_answer(ids, tokenizer) for ids in out[:, prompt.shape[1]:])
    if rsi_on:
        stats["valid_before"] = sum(valid_answer(ids, tokenizer) for ids in out[:, prompt.shape[1]:])
        out, allowed = _revise_while_improving(out, prompt, rows, tokenizer, gen_length, mask_id,
                                               score, draw, allowed, extra, stats, revision_observer, token_bans)
        stats["valid_after"] = sum(valid_answer(ids, tokenizer) for ids in out[:, prompt.shape[1]:])
    if grammar_enabled():
        # Choices the grammar constraint removed across every denoising step of this rollout.
        stats["grammar_ruled"] = GRAMMAR_RULED.get() - ruled_before
    # Slot-level fallback events across denoising calls, not unique positions or
    # attempts. This measures ban exhaustion, not overall sampler/loss parity.
    stats["fallback_slots"] = FALLBACK_SLOTS.get() - fallback_before
    extra["fix_logps"] = fix_logps
    # The revision module's own return needs the pre-revision answer, so carry it out of the rollout.
    extra["first_pass"] = first_pass
    extra['final_pass'] = out[:, prompt.shape[1]:].clone()
    # Whether any denoising call of this rollout ran MuMO joint decoding, for the MFM refresh log.
    extra["joint"] = any(joint)
    if return_forbidden:
        return out, actions, stats, forbidden, extra
    return out, actions, stats


def _revise_while_improving(out, prompt, rows, tokenizer, gen_length, mask_id, score, draw,
                            allowed, extra, stats, observer=None, token_bans=True):
    """Revise unsolved answers, keeping the best and pricing every attempt with R_after - R_before.

    rsiu/rsi5u roll back and retry until solved or out of rounds. rsi retires a row after a non-improving attempt.
    """
    from rl.molecule_rsi import rounds as rsi_rounds, quality, retry_unsolved, unfinished, \
        enabled as rsi_enabled
    from rl.molecule_tasks import enabled as mfm_enabled, row_task
    offset = prompt.shape[1]
    read = lambda ids: tokenizer.decode(ids.tolist(), skip_special_tokens=False)
    best = out[:, offset:].clone()
    scores = [quality(read(ids), row) for ids, row in zip(best, rows)]
    if observer is not None:
        observer(best, best, None)
    active = torch.zeros(len(rows), dtype=torch.bool, device=out.device)
    active[unfinished(scores)] = True
    # MFM: each row revises under its own task's switches. A task with revision off is never reopened.
    tasks = [row_task(row) for row in rows]
    if mfm_enabled():
        on = [remask_enabled(t) and rsi_enabled(t) for t in tasks]
        active &= torch.tensor(on, dtype=torch.bool, device=out.device)
        caps = [rsi_rounds(t) if o else 0 for t, o in zip(tasks, on)]
        retry = [retry_unsolved(t) for t in tasks]
    else:
        caps, retry = [rsi_rounds()] * len(rows), [retry_unsolved()] * len(rows)
    _, fraction, _ = settings()
    revisable = allowed.clone()
    # started: rows the scorer had not satisfied. attempted: of those, the ones the region policy
    # actually reopened, summed over rounds. A kept rate is accepted over attempted; over started it
    # would charge the policy for the rows it chose not to touch.
    stats['rsi_started'] = int(active.sum())
    # One ban layer per attempt, so a later round cannot rewrite an answer an earlier one already
    # produced. The last layer is replaced by what was actually drawn once the round has drawn it.
    tried = []
    stats['rsi_attempted'] = 0
    stats['rsi_accepted'] = 0
    stats['rsi_stopped'] = 0
    stats['rsi_no_candidate'] = 0
    for round_index in range(max(caps, default=0)):
        # A row retires at its own cap while the loop runs to the largest one.
        active &= torch.tensor([cap > round_index for cap in caps], dtype=torch.bool, device=out.device)
        if not bool(active.any()):
            break
        completion = out[:, offset:].clone()
        # 'unsuccessful' reopens a region of an answer that parses but misses the target, which is
        # exactly the population this loop exists for.
        holes, fix_record = _policy_holes(completion, tokenizer, rows, revisable, fraction,
                                          "unsuccessful", prompt, score, gen_length, mask_id)
        holes &= active[:, None]
        reopened = int(holes.any(dim=1).sum())
        stats['rsi_attempted'] += reopened
        if round_index == 0:
            from rl.molecule_policy import STOP
            stats['rsi_stopped'] = sum(bool(active[i]) and entry is not None
                and entry.get('taken_uid') == STOP for i,entry in enumerate(fix_record))
            stats['rsi_no_candidate'] = sum(bool(active[i]) and entry is None
                for i,entry in enumerate(fix_record))
            stats['rsi_not_reopened'] = int(active.sum()) - reopened
        if not bool(holes.any()):
            break
        # Every answer already tried at these slots stays banned, not just the one sitting in the
        # canvas. A failed round rolls back, so banning only the canvas would hand the next round the
        # identical context and ban set, and greedy decoding would rewrite the identical failure.
        rejected = torch.where(holes, completion, torch.full_like(completion, -1))
        tried.append(rejected)
        stack = torch.stack(tried)
        token = FORBID.set(stack) if token_bans else FORBID.set(None)
        try:
            out = draw(completion.masked_fill(holes, mask_id))
        finally:
            FORBID.reset(token)
        attempted = out[:, offset:].clone()
        tried[-1] = torch.where(holes, attempted, torch.full_like(attempted, -1))
        rejected = (_effective_forbidden(stack, attempted) if token_bans
                    else torch.full_like(attempted, -1))
        improved = torch.zeros_like(active)
        for index in active.nonzero().flatten().tolist():
            if not bool(holes[index].any()):
                continue
            fresh = quality(read(attempted[index]), rows[index])
            if fresh > scores[index]:
                scores[index] = fresh
                best[index] = attempted[index]
                improved[index] = True
        # Restore the best answer; the chosen continuation rule is applied below.
        out[:, offset:] = best
        if observer is not None:
            observer(best, attempted, holes)
        extra["repair_stages"].append(dict(before=completion.clone(), after=attempted,
            token_mask=holes.clone(), accepted=improved.clone(),
            forbidden=rejected.clone(), record=fix_record))
        # Retry rows leave once the scorer marks the best answer solved (scores[i][3]), on STOP or
        # without a candidate region. The other rows leave after a non-improving attempt.
        from rl.molecule_policy import STOP
        keep = [not bool(value[3]) and entry is not None and entry.get('taken_uid') != STOP
                if retry[i] else bool(improved[i]) for i, (value, entry) in enumerate(zip(scores, fix_record))]
        active &= torch.tensor(keep, dtype=active.dtype, device=active.device)
        revisable |= holes
        stats[f'rsi_round{round_index + 1}'] = int(improved.sum())
        stats['rsi_accepted'] += int(improved.sum())
    # Rows the task scorer is satisfied with once the loop is done, including those it never touched.
    stats['rsi_solved'] = sum(bool(s[3]) for s in scores)
    return out, revisable


def _keep_better(out, before, after, active, rows, tokenizer, offset, only_mumo):
    """Commit a reopened canvas only when it did not make the molecule worse.

    The declined attempt keeps its own negative credit, so this is a rollout decision the policy is
    still trained on -- not a reward edit that hides the mistake.
    """
    from rl.molecule import score_molecule
    from rl.molecule_mumo import is_mumo
    quality = lambda value: (value['reward'], value['valid'], value['similarity'])
    read = lambda ids: tokenizer.decode(ids.tolist(), skip_special_tokens=False)
    accepted = active.clone()
    for index, row in enumerate(rows):
        if not bool(active[index]) or (only_mumo and not is_mumo(row)):
            continue
        if quality(score_molecule(read(after[index]), row)) < quality(score_molecule(read(before[index]), row)):
            accepted[index] = False
            out[index, offset:] = before[index]
    return accepted


def _sequential_canvases(out, prompt, rows, tokenizer, gen_length, mask_id, score, step, draw,
                         allowed, extra, stats):
    """Activate further canvases over the molecule the previous canvas produced, or stop.

    Block-by-block diffusion commits one block and moves on with the result in hand; MoD does the
    same at the molecular level. Canvas t+1 is proposed and scored on the *intermediate* molecule,
    which is what one bounded edit cannot do: a single local change moves a single objective, and
    choosing the next edit without seeing the first one's effect cannot fix that. This is the
    difference between enlarging one hole and taking a second, independently placed step.

    Each round is priced as its own stage, so reopening earns R_after - R_before. Returns the new
    completion and every region MoD has written, which a later revision round may reopen.
    """
    from rl.molecule import extract_molecule_answer
    from rl.molecule_policy import policy_chooser
    for round_index in range(1, sequential_limit()):
        completion = out[:, prompt.shape[1]:].clone()
        molecules = [extract_molecule_answer(text, strict=False) or "" for text in
                     tokenizer.batch_decode(completion, skip_special_tokens=False)]
        if not any(molecules):
            break
        staged = [{**row, "source_smiles": molecule} for row, molecule in zip(rows, molecules)]
        chooser, record = policy_chooser(staged, tokenizer, gen_length, mask_id, prompt, score,
                                         step, stats=stats, stop=True, stage="canvas",
                                         prefix=f"canvas{round_index + 1}")
        built = build_batch(staged, tokenizer, gen_length, mask_id, prompt.device, step, chooser)
        if built is None:
            break
        seed, seeded, _ = built
        live = torch.tensor(seeded, device=completion.device)
        holes = (seed == mask_id) & live[:, None]
        if not bool(holes.any()):
            break
        # A row that stopped, or had no feasible canvas, keeps its molecule untouched: handing the
        # sampler an all-mask seed there would throw away a finished answer and regenerate it.
        out = draw(torch.where(live[:, None], seed, completion))
        attempted = out[:, prompt.shape[1]:].clone()
        accepted = (_keep_better(out, completion, attempted, live, rows, tokenizer,
                                 prompt.shape[1], only_mumo=False) if keep_best() else live.clone())
        extra["repair_stages"].append(dict(
            after=attempted, token_mask=holes.clone(), accepted=accepted,
            forbidden=torch.full_like(completion, -1), record=record))
        allowed = allowed | holes
        stats[f"canvas{round_index + 1}_rows"] = int(live.sum())
        stats[f"canvas{round_index + 1}_kept"] = int(accepted.sum())
    return out, allowed


def _policy_holes(completion, tokenizer, rows, allowed, fraction, trigger,
                  prompt, score, gen_length, mask_id):
    """Score exactly the proposed token regions in the executed completion, plus STOP."""
    from rl.molecule_policy import make_record, choose_record
    masks, records = [], []
    for row_index, (ids, row, available) in enumerate(zip(completion, rows, allowed)):
        choices = []
        correction_mask(ids, tokenizer, row, available, fraction, trigger, choices)
        holes = torch.zeros_like(available, dtype=torch.bool)
        entry = None
        if choices:
            original = ids.tolist()
            canvases, targets = [], []
            for slots in choices:
                holed = list(original)
                for i in slots:
                    holed[i] = mask_id
                canvases.append(holed)
                targets.append([original[i] for i in slots])
            # Snapshot + positions is an exact, stable identity even with whitespace or BPE.
            uids = [(tuple(original), tuple(slots)) for slots in choices]
            entry = make_record(canvases, choices, targets, uids, stop=True)
            taken = choose_record(entry, prompt, score, row_index)
            if taken < len(choices):
                holes[choices[taken]] = True
        masks.append(holes)
        records.append(entry)
    return torch.stack(masks), records
