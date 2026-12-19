"""Molecular reasoning datasets and verifiable rewards for the ``molecule`` domain
(TOMG-Bench structure/property edits, MuMOInstruct multi-property), from RePO (ICLR 2026)."""

from __future__ import annotations

import gzip
import json
import math
import os
import pickle
import re
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from datasets import Dataset


MOLECULE_SYSTEM_PROMPT = """You are a molecular design reasoning assistant. Modify the supplied molecule while preserving as much of its structure as possible. Explain the chemically relevant edits step by step, then output exactly one valid SMILES string inside <answer> tags.

Respond in this format:
<reasoning>
Your step-by-step molecular reasoning
</reasoning>
<answer>
SMILES
</answer>"""

ANSWER_PREFILL = "<answer>\n"

MOLECULE_EDIT_SYSTEM_PROMPT = """Fill the masked fragment in the molecular answer canvas to satisfy the request. Keep all unmasked text unchanged. Whitespace may fill unused slots. If no canvas is supplied, output the complete edited SMILES inside <answer> tags."""

# Textbook structure/property relations for the properties the tasks optimise. These say which
# direction an edit moves a property, never what the answer is, so the model is told the chemistry
# a specialist would already know rather than being left to rediscover it from the reward.
_PROPERTY_GUIDANCE = {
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
_GUIDANCE_TAIL = ("Keep the edit close to the source molecule; an answer below {floor} similarity "
                  "scores nothing.")


_STRUCTURE_TASKS = ("AddComponent", "DelComponent", "SubComponent")


def _group_reference() -> str:
    """A fixed name-to-SMILES table for the groups the structure tasks name.

    Identical for every example, so it carries no information about any one of them: it is the
    chemistry a specialist already knows, not the answer. Without it the model has to guess how a
    named group is spelled, and groups with unusual notation fail outright -- nitro needs formal
    charges and nitrile a triple bond, and both score zero.
    """
    from rl.molecule_edit import _GROUP_FRAGMENT
    pairs = ", ".join(f"{name.replace('_', ' ')} {smiles}"
                      for name, smiles in sorted(_GROUP_FRAGMENT.items()))
    return f"Groups are written as: {pairs}."


def group_table() -> bool:
    """Toggle group-table text in model prompts only; the independent rule-fill diagnostic
    in site_choice_report still uses the fragment table regardless of this setting."""
    return os.environ.get("MOLECULE_EDIT_GROUP_TABLE", "1") == "1"


def chem_prompt() -> bool:
    """MOLECULE_EDIT_CHEM_PROMPT=1 appends the structure/property relations to MoD's prompt."""
    return os.environ.get("MOLECULE_EDIT_CHEM_PROMPT", "0").lower() in ("1", "true", "yes", "on")


def _chemistry_guidance(tasks: str = "", goal_spec: str = "") -> str:
    """The reference lines for whatever the active task optimises, in a stable order.

    A harness row states its objective as a goal set, so the lines come from that instead of from the
    task name. Without one the lookup is exactly as before.
    """
    if goal_spec:
        from rl.molecule_harness import loads as _goal_loads
        from rl.molecule_goal import guidance as _goal_guidance
        goal = _goal_loads(goal_spec)
        if goal is not None:
            return _goal_guidance(goal)
    raw = tasks or os.environ.get("MOLECULE_TASKS", "")
    if raw in _STRUCTURE_TASKS:
        return _group_reference() if group_table() or raw == "DelComponent" else ""
    names = {part.strip() for part in raw.lower().split("+")}
    lines = [line for name, line in _PROPERTY_GUIDANCE.items() if name in names]
    if not lines:
        return ""
    # The reward drops an answer below the floor, which differs between the benchmarks.
    floor = "0.5" if len(names) > 1 else "0.2"
    return "\n".join(lines + [_GUIDANCE_TAIL.format(floor=floor)])

MOLECULE_B1_SYSTEM_PROMPT = """You are a molecular design reasoning assistant. Modify the supplied molecule while preserving as much of its structure as possible. Explain the chemically relevant edits step by step. Append the tag \\block directly to the end of the last sentence of every reasoning step without starting a new line. Then output exactly one valid SMILES string inside <answer> tags. Do not append \\block to the SMILES answer.

Respond in this format:
<reasoning>
Step 1, identify the relevant molecular property or functional group. \\block
Step 2, choose the smallest chemically valid structural edit. \\block
Step 3, verify validity, the requested objective, and structural preservation. \\block
</reasoning>
<answer>
SMILES
</answer>"""

MOLECULE_DOMAINS = ("molecule", "molecule_tomg", "molecule_mumo")
MOLECULE_MIN_PROMPT_TOKENS = 768
# The edit-index menu repeats the molecule once per site: MuMO test prompts reach ~1350 tokens.
MOLECULE_INDEX_PROMPT_TOKENS = 2048
_ROOT = Path(__file__).resolve().parents[1]


def molecule_prompt_tokens() -> int:
    """Prompt tokens a molecular row may take, so neither training nor evaluation truncates it."""
    from rl.molecule_canvas import edit_enabled
    from rl.molecule_site_index import enabled as edit_index
    return MOLECULE_INDEX_PROMPT_TOKENS if edit_enabled() and edit_index() else MOLECULE_MIN_PROMPT_TOKENS
_DATA = _ROOT / "dataset" / "molecule"
_SMILES_TOKEN = r"[A-Za-z0-9@+\-\[\]()=#$\\/.:%]+"
_MOLECULE_TRAINER_TYPE = ""
# Real SMILES top out at 255 chars; RDKit's canonical writer segfaults on
# pathological unbranched strings around 12k-15k chars, so this cap stays well clear.
_MAX_SMILES_CHARS = 1024


def _rdkit():
    try:
        from rdkit import Chem, DataStructs, rdBase
        from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator, rdMolDescriptors
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "Molecule domains require RDKit; install the repository requirements "
            "or `pip install rdkit`."
        ) from exc
    rdBase.DisableLog("rdApp.error")
    rdBase.DisableLog("rdApp.warning")  # silences noisy "please use MorganGenerator" spam
    return Chem, DataStructs, Descriptors, QED, rdFingerprintGenerator, rdMolDescriptors


def _canonical_smiles(value: Any) -> str | None:
    Chem, *_ = _rdkit()
    text = str(value or "").strip()
    # RDKit stops at the first whitespace and treats the rest as a name, so
    # "I think ..." would otherwise parse as iodine.
    if not text or len(text) > _MAX_SMILES_CHARS or re.search(r"\s", text):
        return None
    try:
        molecule = Chem.MolFromSmiles(text)
        return Chem.MolToSmiles(molecule, canonical=True) if molecule is not None else None
    except Exception:
        return None


_EOS_TOKENS = ("<|endoftext|>", "<|eot_id|>", "<|im_end|>", "<|role_end|>")
# Tag fragments diffusion decoders leave around answers: <answer>>, </>, </answer (no ">"), <SMILES ...
_TAG_FRAGMENT = re.compile(r"</?\s*(?:answer|smiles?|reasoning|molecule)?\s*/?\s*>|</?\s*(?:answer|smiles?|reasoning)\b", re.I)
_ANSWER_LABEL = re.compile(
    r"^\s*(?:the\s+)?(?:final\s+)?(?:answer|modified\s+molecule|molecule|smiles(?:\s+string)?|output)\s*(?:is|:|=)\s*",
    re.I,
)
_SMILES_SPECIFIC = re.compile(r"[()\[\]=#@0-9\\/+]")
# Credit for a SubComponent answer that made one of the two required group moves.
_PARTIAL_GROUP = 0.4
# Partial credit presupposes the rest of the molecule survived the edit.
_PARTIAL_SIMILARITY = 0.5
# MOLECULE_REWARD=edit: what a parseable but unsuccessful answer earns, and the similarity guard.
_VALID_BONUS = 0.2
_EDIT_SIMILARITY_FLOOR = 0.2


def reward_similarity(task: str = "") -> str:
    """MOLECULE_REWARD_SIM: 0 off, 1 always, "success" only on a successful edit.

    Multiplying every reward by similarity ranks *failures* by how little they changed, which on a
    task whose correct move shrinks the molecule is backwards: a failed shrink scores below a failed
    no-op. Gating the multiplier on success leaves failures at a constant, so a group with no success
    carries no gradient instead of a wrong one, while successes are still ranked by locality.
    """
    from rl.molecule_tasks import switch
    value = switch("MOLECULE_REWARD_SIM", "0", task).strip().lower()
    if value not in ("0", "1", "success"):
        raise ValueError('MOLECULE_REWARD_SIM must be 0, 1 or "success"')
    return value


def _reward_mode() -> str:
    """A typo in MOLECULE_REWARD used to fall through to `mix` and file the run under the wrong arm."""
    mode = os.environ.get("MOLECULE_REWARD", "mix").lower()
    if mode not in ("mix", "edit", "graded"):
        raise ValueError(f"MOLECULE_REWARD must be mix, edit or graded; got {mode!r}")
    return mode


def graded_reward() -> bool:
    from rl.molecule_repair import enabled
    return enabled()


def extract_answer_region(text: Any) -> str:
    """Raw text inside the last answer tag, whitespace stripped; "" when there is no region."""
    from rl.molecule_remask import answer_region
    region = answer_region(str(text or ""))
    return re.sub(r"\s+", "", region[0]) if region else ""


def extract_molecule_answer(text: Any, *, strict: bool | None = None) -> str | None:
    """Extract one SMILES: last ``<answer>`` region, then ``<SMILES>``, a ``SMILES:`` label, a final line.
    With an answer tag present, reasoning text (e.g. the quoted source) is never used."""

    raw = str(text or "")
    # Scoring is always lenient so every arm and every baseline is judged the same way; strict is opt-in.
    strict_mode = bool(strict)
    if strict_mode:
        from rl.molecule_remask import answer_region
        region = answer_region(raw)
        if region is None:
            return None
        whole = re.sub(r"\s+", "", region[0])
        return whole if _canonical_smiles(whole) is not None else None
    for eos in _EOS_TOKENS:
        raw = raw.split(eos, 1)[0]
    raw = re.sub(r"<\|[^|<>]{1,40}\|>", " ", raw)  # e.g. leftover <|mdm_mask|>
    raw = re.sub(r"\\block\b", " ", raw, flags=re.I)

    def _clean(candidate: Any) -> str:
        value = re.sub(r"```(?:smiles?)?", " ", str(candidate or ""), flags=re.I)
        value = _ANSWER_LABEL.sub("", value.strip())
        # A SMILES never starts/ends with "." (the fragment separator), so edge dots are noise.
        return value.strip().strip("`'\";,: .")

    def _valid(candidate: str) -> bool:
        return bool(candidate) and _canonical_smiles(candidate) is not None

    def _from_region(region: str) -> str | None:
        nested = re.findall(r"<smiles?>\s*(.*?)\s*(?:</smiles?>|$)", region, flags=re.I | re.S)
        if any(n.strip() for n in nested):
            region = next(n for n in reversed(nested) if n.strip())
        region = _TAG_FRAGMENT.sub(" ", region).replace("<", " ").replace(">", " ")
        lines = [_clean(line) for line in region.splitlines() if _clean(line)]
        candidates = [_clean(" ".join(lines))] + lines
        for line in lines:
            pieces = line.split()
            # A SMILES broken by stray spaces, e.g. "COC(O)c 1cc(...)cs1".
            if len(pieces) > 1 and all(re.fullmatch(_SMILES_TOKEN, p) for p in pieces) and _SMILES_SPECIFIC.search(line):
                candidates.append("".join(pieces))
        # Last resort: the whole region with every space dropped. A MoD canvas pads unused hole
        # slots with whitespace, so its answer legitimately arrives split across spaces or lines.
        # Deliberately not gated on the MoD switches: every arm must be scored by the same rule,
        # or a validity gain could be the extractor rather than the method.
        candidates.append(re.sub(r"\s+", "", region))
        for candidate in candidates:
            if _valid(candidate):
                return candidate
        # Prose around the molecule inside the answer region: take the longest SMILES token.
        tokens = {_clean(t) for line in lines for t in line.split()}
        # Short plain-letter tokens ("CON", "SCN") are more likely prose than molecules.
        # Tie-break on the token itself: sorting a set by length alone leaves equal-length
        # candidates to the randomised string hash, so the score changed between processes.
        tokens = sorted(
            (t for t in tokens if (len(t) >= 5 or _SMILES_SPECIFIC.search(t)) and _valid(t)),
            key=lambda t: (len(t), t),
            reverse=True,
        )
        return tokens[0] if tokens else None

    def _regions(open_pattern: str, close_pattern: str) -> list[str]:
        opens = list(re.finditer(open_pattern, raw, flags=re.I))
        regions = []
        for index, match in enumerate(opens):
            stop = opens[index + 1].start() if index + 1 < len(opens) else len(raw)
            regions.append(re.split(close_pattern, raw[match.end() : stop], maxsplit=1, flags=re.I)[0])
        return regions

    answer_regions = _regions(r"<answer\s*>", r"</answer")
    if answer_regions:
        for region in reversed(answer_regions):
            found = _from_region(region)
            if found:
                return found
        return None

    smiles_regions = _regions(r"<smiles?\s*>", r"</smiles?")
    if smiles_regions:
        for region in reversed(smiles_regions):
            found = _from_region(region)
            if found:
                return found
        return None

    # Untagged output: only look past the reasoning, never inside it.
    tail = re.split(r"</reasoning\s*>", raw, flags=re.I)[-1] if re.search(r"</reasoning", raw, re.I) else raw
    labelled = list(re.finditer(rf"(?:Molecule|SMILES?)\s*:\s*({_SMILES_TOKEN})", tail, flags=re.I))
    if labelled:
        candidate = _clean(labelled[-1].group(1))
        if _valid(candidate):
            return candidate
    lines = [_clean(line) for line in tail.splitlines() if _clean(line)]
    if lines and _valid(lines[-1]):
        return lines[-1]
    return None


# tmlr-group/RePO generate_predictions.py templates; its eval script omits --lang (default cn), we default to en.
_REPO_TEMPLATES = {
    "cn": {
        "AddComponent": "请修改以下分子，添加一个{group}官能团：\n{molecule}\n\n请以SMILES格式给出修改后的分子结构。",
        "DelComponent": "请修改以下分子，移除一个{group}官能团：\n{molecule}\n\n请以SMILES格式给出修改后的分子结构。",
        "SubComponent": "请修改以下分子，将一个{removed_group}官能团替换为一个{added_group}官能团：\n{molecule}\n\n请以SMILES格式给出修改后的分子结构。",
        "MolOpt": "{instruction}\n分子SMILES: {molecule}\n\n请以SMILES格式给出优化后的分子结构。",
    },
    "en": {
        "AddComponent": "Please modify the following molecule by adding a {group} functional group:\n{molecule}\n\nPlease provide the modified molecule in SMILES format.",
        "DelComponent": "Please modify the following molecule by removing a {group} functional group:\n{molecule}\n\nPlease provide the modified molecule in SMILES format.",
        "SubComponent": "Please modify the following molecule by replacing a {removed_group} functional group with a {added_group} functional group:\n{molecule}\n\nPlease provide the modified molecule in SMILES format.",
        "MolOpt": "{instruction}\nMolecule SMILES: {molecule}\n\nPlease provide the optimized molecule in SMILES format.",
    },
}


def repo_eval_prompt(row: Mapping[str, Any], lang: str = "en") -> str:
    """RePO's released eval input, used as plain text with no chat template or system prompt:
    generate_predictions.py templates for TOMG, inf.py's raw instruction for MuMO."""
    task = str(row.get("molecule_task") or "")
    if "+" in task:
        return str(row["instruction"])
    templates = _REPO_TEMPLATES[lang]
    molecule = row["source_smiles"]
    if task == "AddComponent":
        return templates[task].format(group=row["raw_added_group"], molecule=molecule)
    if task == "DelComponent":
        return templates[task].format(group=row["raw_removed_group"], molecule=molecule)
    if task == "SubComponent":
        return templates[task].format(
            removed_group=row["raw_removed_group"], added_group=row["raw_added_group"], molecule=molecule
        )
    return templates["MolOpt"].format(instruction=row["instruction"], molecule=molecule)


def repo_extract_answer(text: Any, task: str) -> str:
    """RePO's own extraction: generate_predictions.extract_smiles for TOMG, mumo_evaluate.extract_smile
    (then stripping ".") for MuMO. vLLM stops at EOS, so text after the first EOS token is dropped."""
    raw = str(text or "")
    for eos in _EOS_TOKENS:
        raw = raw.split(eos, 1)[0]
    if "+" not in str(task):
        match = re.search(r"<answer>(.*?)</answer>", raw, re.DOTALL)
        if match:
            return match.group(1).strip()
        tokens = re.findall(r"([A-Za-z0-9@\+\-\[\]\(\)\\\/%=#$\.]+)", raw)
        return max(tokens, key=len) if tokens else ""
    Chem, *_ = _rdkit()

    def _parses(value):
        try:
            return Chem.MolFromSmiles(value) is not None
        except Exception:
            return False

    found = ""
    for pattern in (r"<smile>(.*?)</smile>", r"SMILES?:\s*([A-Za-z0-9@\[\]\(\)\\.=#\-\+]+)"):
        match = re.search(pattern, raw, re.DOTALL)
        if match and _parses(match.group(1).strip()):
            found = match.group(1).strip()
            break
    if not found:
        common = {"think", "answer", "molecule", "modify", "optimize", "increase", "decrease", "value",
                  "please", "smiles", "structure", "similar", "drug-like", "maintaining"}
        for token in re.findall(r"([A-Za-z0-9@\[\]\(\)\\.=#\-\+]{5,})", raw):
            if token.lower() in common or not re.search(r"[CNOPS]|Cl|Br|Fe|Si|Al|Ca|Mg|Na|Li|He|Ne|Ar|Kr|Xe|Rn", token):
                continue
            if _parses(token):
                found = token
                break
    return found.replace(".", "")


def _fingerprint(molecule):
    *_, rdFingerprintGenerator, _ = _rdkit()
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(
        molecule
    )


def molecular_similarity(left: Any, right: Any) -> float:
    Chem, DataStructs, *_ = _rdkit()
    left_mol = Chem.MolFromSmiles(str(left or ""))
    right_mol = Chem.MolFromSmiles(str(right or ""))
    if left_mol is None or right_mol is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(_fingerprint(left_mol), _fingerprint(right_mol)))


_GROUP_SMARTS = {
    "benzene_ring": "[cR1]1[cR1][cR1][cR1][cR1][cR1]1",
    "hydroxyl": "[OX2H]",
    "anhydride": "[CX3](=[OX1])[OX2][CX3](=[OX1])",
    "aldehyde": "[CX3H1](=O)[#6]",
    "ketone": "[#6][CX3](=O)[#6]",
    "carboxyl": "[CX3](=O)[OX2H1]",
    "ester": "[#6][CX3](=O)[OX2H0][#6]",
    "amide": "[NX3][CX3](=[OX1])[#6]",
    "amine": "[NX3;H2,H1;!$(NC=O)]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])][!#8]",
    "halo": "[F,Cl,Br,I]",
    "thioether": "[SX2][CX4]",
    "nitrile": "[NX1]#[CX2]",
    "thiol": "[#16X2H]",
    "sulfide": "[#16X2H0]",
    "disulfide": "[#16X2H0][#16X2H0]",
    "sulfoxide": "[$([#16X3]=[OX1]),$([#16X3+][OX1-])]",
    "sulfone": "[$([#16X4](=[OX1])=[OX1]),$([#16X4+2]([OX1-])[OX1-])]",
    "borane": "[BX3]",
}


def _normalize_group(value: Any) -> str:
    return str(value or "").strip().lower().replace(" ", "_")


def _group_count(molecule, group: Any) -> int:
    Chem, *_ = _rdkit()
    name = _normalize_group(group)
    pattern = _GROUP_SMARTS.get(name)
    if not pattern:
        raise ValueError(f"Unsupported TOMG functional group: {group!r}")
    count = len(molecule.GetSubstructMatches(Chem.MolFromSmarts(pattern)))
    if name == "sulfide":
        disulfide = Chem.MolFromSmarts(_GROUP_SMARTS["disulfide"])
        count -= len(molecule.GetSubstructMatches(disulfide))
    return count


_FRAGMENT_SCORES = None


def _synthetic_accessibility(molecule) -> float:
    """RePO/MuMO synthetic-accessibility score used by penalized logP."""
    global _FRAGMENT_SCORES
    Chem, *_, rdMolDescriptors = _rdkit()
    if _FRAGMENT_SCORES is None:
        with gzip.open(_DATA / "assets" / "fpscores.pkl.gz", "rb") as handle:
            records = pickle.load(handle)
        _FRAGMENT_SCORES = {
            int(bit): float(record[0]) for record in records for bit in record[1:]
        }
    fingerprint = rdMolDescriptors.GetMorganFingerprint(molecule, 2)
    elements = fingerprint.GetNonzeroElements()
    total = sum(elements.values())
    fragment = sum(_FRAGMENT_SCORES.get(bit, -4.0) * count for bit, count in elements.items()) / max(total, 1)
    atoms = molecule.GetNumAtoms()
    chiral = len(Chem.FindMolChiralCenters(molecule, includeUnassigned=True))
    rings = molecule.GetRingInfo()
    spiro = rdMolDescriptors.CalcNumSpiroAtoms(molecule)
    bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(molecule)
    macro = int(any(len(ring) > 8 for ring in rings.AtomRings()))
    feature = -(
        atoms**1.005 - atoms
        + math.log10(chiral + 1)
        + math.log10(spiro + 1)
        + math.log10(bridge + 1)
        + (math.log10(2) if macro else 0.0)
    )
    density = math.log(float(atoms) / len(elements)) * 0.5 if atoms > len(elements) else 0.0
    score = 11.0 - (fragment + feature + density + 4.0 + 1.0) / 6.5 * 9.0
    if score > 8.0:
        score = 8.0 + math.log(score - 8.0)
    return min(10.0, max(1.0, score))


def _penalized_logp(molecule) -> float:
    Chem, _, Descriptors, *_ = _rdkit()
    import networkx as nx

    logp = Descriptors.MolLogP(molecule)
    sa = -_synthetic_accessibility(molecule)
    cycles = nx.cycle_basis(nx.Graph(Chem.rdmolops.GetAdjacencyMatrix(molecule)))
    largest = max((len(cycle) for cycle in cycles), default=0)
    cycle = -max(largest - 6, 0)
    return float(
        (logp - 2.4570953396190123) / 1.434324401111988
        + (sa + 3.0525811293166134) / 0.8335207024513095
        + (cycle + 0.0485696876403053) / 0.2860212110245455
    )


_DRD2_MODEL = None


def _drd2(molecule) -> float:
    global _DRD2_MODEL
    Chem, *_ = _rdkit()
    from rdkit.Chem import AllChem
    if _DRD2_MODEL is None:
        import sklearn.svm._classes as svm_classes

        sys.modules.setdefault("sklearn.svm.classes", svm_classes)
        with open(_DATA / "assets" / "clf_py36.pkl", "rb") as handle:
            _DRD2_MODEL = pickle.load(handle)
        state = getattr(_DRD2_MODEL, "__dict__", {})
        for old, new in (("n_support_", "_n_support"), ("probA_", "_probA"), ("probB_", "_probB")):
            if new not in state and old in state:
                state[new] = state.pop(old)
        if "n_features_in_" not in state and "support_vectors_" in state:
            state["n_features_in_"] = int(state["support_vectors_"].shape[1])
    fingerprint = AllChem.GetMorganFingerprint(
        molecule, 3, useCounts=True, useFeatures=True
    )
    vector = np.zeros((1, 2048), dtype=np.int32)
    for index, count in fingerprint.GetNonzeroElements().items():
        vector[0, index % 2048] += int(count)
    return float(_DRD2_MODEL.predict_proba(vector)[0, 1])


class MoleculePropertyInputError(RuntimeError):
    """The property model explicitly rejected a particular input molecule."""

    def __init__(self, smiles: str, detail: str):
        super().__init__(detail)
        self.smiles = smiles


# A reachable server that answers 5xx has usually choked on one input, not died. Aborting the run
# there let a single unkekulizable candidate kill a 9000 row evaluation at row 2690. But a 5xx
# carries no typed reason, so it is retried first, and both a consecutive and a cumulative counter
# escalate it back to the unavailable error. The cumulative one matters because a half-wedged
# server interleaves faults with successes and would never trip a consecutive-only limit.
_BBBP_SERVER_FAULT_LIMIT = 20
_BBBP_SERVER_FAULT_TOTAL_LIMIT = 50
_BBBP_SERVER_RETRIES = 3
_BBBP_SERVER_RETRY_SLEEP = 1.0
_bbbp_consecutive_faults = 0
_bbbp_total_faults = 0

# A server that stops answering at the socket is a dead process, not a rejected molecule, so the
# run has to stop unless something can bring it back. The harness that spawned the server installs
# a revival hook here. One death cost 8529 rows of a 9000 row evaluation, and every evaluation
# spawns its own server, so a bounded revival is worth more than a clean abort.
_BBBP_SERVER_REVIVALS = 3
_bbbp_server_revive = None
_bbbp_revivals_used = 0


def _bbbp(smiles: str) -> float:
    """Query the isolated ADMET-AI process used by the published RePO setup."""
    url = os.environ.get(
        "MOLECULE_ADMET_API_URL", "http://127.0.0.1:10086/predict/"
    )
    global _bbbp_revivals_used
    try:
        return _bbbp_request(smiles, url)
    except MoleculePropertyInputError:
        raise
    except Exception:
        if _bbbp_server_revive is None or _bbbp_revivals_used >= _BBBP_SERVER_REVIVALS:
            raise _bbbp_unavailable(url)
        _bbbp_revivals_used += 1
        if not _bbbp_server_revive():
            raise _bbbp_unavailable(url)
        # The request after a revival is classified exactly like any other. Re-raising everything
        # here would let the first unscorable molecule after a restart kill the whole run, which is
        # the bug the typed rejection path exists to prevent.
        try:
            return _bbbp_request(smiles, url)
        except MoleculePropertyInputError:
            raise
        except Exception:
            raise _bbbp_unavailable(url)


def _bbbp_request(smiles, url):
    """One scoring attempt: typed rejection, bounded 5xx retry, and the two fault counters."""
    import requests

    global _bbbp_consecutive_faults, _bbbp_total_faults
    for attempt in range(_BBBP_SERVER_RETRIES):
        response = requests.post(url, json={"smiles": smiles}, timeout=30)
        if response.status_code == 422:
            payload = response.json()
            if payload.get("code") == "unscorable_molecule":
                _bbbp_consecutive_faults = 0
                raise MoleculePropertyInputError(smiles, payload.get("error", "Unscorable molecule"))
        if 500 <= response.status_code < 600 and attempt + 1 < _BBBP_SERVER_RETRIES:
            time.sleep(_BBBP_SERVER_RETRY_SLEEP * (attempt + 1))
            continue
        break
    if 500 <= response.status_code < 600:
        _bbbp_consecutive_faults += 1
        _bbbp_total_faults += 1
        if (
            _bbbp_consecutive_faults < _BBBP_SERVER_FAULT_LIMIT
            and _bbbp_total_faults < _BBBP_SERVER_FAULT_TOTAL_LIMIT
        ):
            raise MoleculePropertyInputError(
                smiles, f"BBBP server returned {response.status_code} for this molecule")
    response.raise_for_status()
    payload = response.json()
    value = payload["bbbp"] if "bbbp" in payload else payload["BBB_Martins"]
    _bbbp_consecutive_faults = 0
    return float(value)


def _bbbp_unavailable(url):
    return RuntimeError(
        "MuMO BBBP reward server is unavailable. Start "
        "`python scripts/mod/molecule_admet_server.py` in an isolated ADMET-AI "
        f"environment, or set MOLECULE_ADMET_API_URL (current: {url})."
    )


@lru_cache(maxsize=32768)
def _property_value(smiles: str, name: str) -> float:
    Chem, _, Descriptors, QED, *_ = _rdkit()
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("invalid SMILES")
    name = str(name).lower()
    if name == "logp":
        return float(Descriptors.MolLogP(molecule))
    if name == "mr":
        return float(Descriptors.MolMR(molecule))
    if name == "qed":
        return float(QED.qed(molecule))
    if name == "plogp":
        return _penalized_logp(molecule)
    if name == "drd2":
        return _drd2(molecule)
    if name == "bbbp":
        return _bbbp(smiles)
    raise ValueError(f"Unsupported molecule property: {name!r}")


def _mumo_property_pair(source: str, smiles: str, truth: Mapping[str, Any], name: str) -> tuple[float, float]:
    """Return (source, generated) property values from one oracle: stored labels only when the
    output is the labelled source/target itself, otherwise both scored live (labels are rounded)."""
    if truth.get('_source_only'):
        return _property_value(str(source), name), _property_value(str(smiles), name)
    properties = truth.get("properties") or {}
    entry = properties.get(name, {}) if isinstance(properties, Mapping) else {}
    entry = entry if isinstance(entry, Mapping) else {}
    canonical = _canonical_smiles(smiles)
    if canonical and entry.get("source") is not None:
        for role, smiles_key in (("source", "source_smiles"), ("target", "answer")):
            if entry.get(role) is not None and canonical == _canonical_smiles(truth.get(smiles_key)):
                return float(entry["source"]), float(entry[role])
    return _property_value(str(source), name), _property_value(str(smiles), name)


def trim_padding(text: str, tokenizer) -> str:
    """``text`` without the run of end-of-text or pad tokens a fixed-length canvas leaves after the
    answer. Those slots are seeded, never sampled; trimming only shortens what is saved and printed."""
    marks = sorted({m for m in (getattr(tokenizer, "eos_token", None), getattr(tokenizer, "pad_token", None)) if m},
                   key=len, reverse=True)
    if not marks or not isinstance(text, str):
        return text
    return re.sub("(?:" + "|".join(map(re.escape, marks)) + r"|\s)+\Z", "", text)


def _bond_count(mol, symbol: str) -> int:
    return sum(b.GetBeginAtom().GetSymbol() == symbol and b.GetEndAtom().GetSymbol() == symbol
               for b in mol.GetBonds())


def _carbon_chain(mol) -> int:
    """Atoms on the longest path through acyclic carbons, so a branched chain counts like a straight one."""
    carbons = {a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C" and not a.IsInRing()}
    def far(start):
        seen, frontier, last = {start: 1}, [start], start
        while frontier:
            nxt = []
            for i in frontier:
                for n in mol.GetAtomWithIdx(i).GetNeighbors():
                    j = n.GetIdx()
                    if j in carbons and j not in seen:
                        seen[j] = seen[i] + 1
                        nxt.append(j)
                        last = j
            frontier = nxt
        return last, max(seen.values())
    best, done = 0, set()
    for start in carbons:
        if start in done:
            continue
        end, _ = far(start)
        _, length = far(end)  # the acyclic carbons form trees, so two sweeps give the diameter
        done.update(_component(mol, start, carbons))
        best = max(best, length)
    return best


def _component(mol, start, allowed):
    seen, stack = {start}, [start]
    while stack:
        for n in mol.GetAtomWithIdx(stack.pop()).GetNeighbors():
            if n.GetIdx() in allowed and n.GetIdx() not in seen:
                seen.add(n.GetIdx())
                stack.append(n.GetIdx())
    return seen


def _group_atoms(group: Any) -> int | None:
    from rl.molecule_edit import _GROUP_FRAGMENT
    Chem, *_ = _rdkit()
    fragment = _GROUP_FRAGMENT.get(str(group or "").strip().replace(" ", "_"))
    return None if not fragment else Chem.MolFromSmiles(fragment).GetNumHeavyAtoms()


def reward_guard() -> float:
    """MOLECULE_REWARD_GUARD: share of training reward an answer gives up when it does not make the
    requested edit. 0 is off, 0.5 keeps half, so the requested edit is preferred but not required."""
    value = float(os.environ.get("MOLECULE_REWARD_GUARD", "0"))
    if not 0 <= value <= 1:
        raise ValueError("MOLECULE_REWARD_GUARD must be in [0, 1]")
    return value


def edit_guard(smiles: Any, truth: Mapping[str, Any]) -> str:
    """Why an answer does not make the requested edit, or "" when it does.

    A deletion shrinks the molecule, an addition or substitution grows it by about the named groups
    (two atoms of slack), and no new O-O, N-N or S-S bond or long acyclic carbon chain appears.
    Kept consistent with the RePO baseline; the benchmark scorer itself is unchanged.
    """
    Chem, *_ = _rdkit()
    source = str(truth.get("source_smiles") or "")
    out = Chem.MolFromSmiles(str(smiles)) if smiles else None
    src = Chem.MolFromSmiles(source) if source else None
    if out is None or src is None:
        return ""
    task = str(truth.get("molecule_task") or truth.get("task") or "")
    added, removed = truth.get("added_group"), truth.get("removed_group")
    # A loose fragment answers "add a carboxyl" with "source.CC(=O)O" without touching the source.
    if len(Chem.GetMolFrags(out)) > len(Chem.GetMolFrags(src)):
        return "new disconnected fragment"
    for symbol in ("O", "N", "S"):
        if symbol == "S" and "disulfide" in str(added or ""):
            continue
        if _bond_count(out, symbol) > _bond_count(src, symbol):
            return f"new {symbol}-{symbol} bond"
    chain = _carbon_chain(out)
    if chain >= 7 and chain >= _carbon_chain(src) + 3:
        return "new carbon chain"
    grow = out.GetNumHeavyAtoms() - src.GetNumHeavyAtoms()
    if task == "DelComponent" and grow >= 0:
        return "deletion does not shrink"
    if task in ("AddComponent", "SubComponent"):
        gain, loss = _group_atoms(added), _group_atoms(removed) if task == "SubComponent" else 0
        if gain is not None and loss is not None and grow > gain - loss + 2:
            return "edit grows past the named groups"
    return ""


def _direction(instruction: Any) -> str:
    text = str(instruction or "").lower()
    return "decrease" if any(word in text for word in ("lower", "decrease", "minimize")) else "increase"


def score_molecule(candidate: Any, ground_truth: Mapping[str, Any] | str, *,
                   reject_unscorable_candidate: bool = False) -> dict[str, Any]:
    """Return benchmark components shared by training rewards and final eval."""
    if isinstance(ground_truth, str):
        ground_truth = json.loads(ground_truth)
    truth = dict(ground_truth)
    if truth.get('_source_only'):
        from rl.molecule_mumo import source_only_row
        truth = source_only_row(truth)
    if truth.get("expanded_spec"):
        from rl.molecule_extended import score as score_expanded
        return score_expanded(candidate, truth)
    if truth.get("molecule_task") in {"Counting", "Indexing", "Equivalence", "AtomNum", "BondNum", "FunctionalGroup"}:
        raise ValueError("Missing expanded_spec on expanded molecule row")
    # Block-R1 rows serialize nested columns to JSON; without this, MuMO's
    # cached property labels are dropped and every lookup falls back to a live ADMET call.
    if isinstance(truth.get("properties"), str):
        try:
            truth["properties"] = json.loads(truth["properties"])
        except ValueError:
            pass
    source = truth.get("source_smiles")
    task = str(truth.get("molecule_task") or truth.get("task") or "")
    # extract_mode=repo (set by MOLECULE_EVAL_PROMPT eval rows) uses RePO's extraction and success rule.
    repo_mode = truth.get("extract_mode") == "repo"
    # A prefilled eval prompt already holds the opening tag, so restore it before extraction.
    if truth.get("answer_prefill"):
        candidate = str(truth["answer_prefill"]) + str(candidate or "")
    # Extraction is lenient for every arm. Only rows stamped extract_mode=repo use RePO's extractor.
    smiles = repo_extract_answer(candidate, task) if repo_mode else extract_molecule_answer(
        candidate, strict=False)
    result = {
        "smiles": smiles,
        "molecule_dataset": truth.get("molecule_dataset"),
        "molecule_task": task,
        "valid": False,
        "success": False,
        "similarity": 0.0,
        "reward": 0.0,
        "metric": 0.0,
    }
    if not smiles or not source:
        from rl.molecule_repair import enabled as graded, partial_credit
        if graded():
            # Nothing parsed, but the raw answer region may still be one edit from a molecule.
            result["reward"] = partial_credit(extract_answer_region(candidate))
        return result
    Chem, *_ = _rdkit()
    molecule = Chem.MolFromSmiles(str(smiles or ""))
    source_molecule = Chem.MolFromSmiles(str(source or ""))
    if molecule is None or source_molecule is None:
        from rl.molecule_repair import enabled as graded, partial_credit
        if graded():
            result["reward"] = partial_credit(smiles)
        return result
    result["valid"] = True
    similarity = molecular_similarity(smiles, source)
    result["similarity"] = similarity
    # Below this similarity, RePO's own reward code zeros the reward for property
    # and MuMO tasks (structure tasks have no such floor). success/metric never gate on it.
    reward_floor = 0.0
    # harness rows carry their objective as data. The trigger is the stored goal set, not an
    # environment switch, so a row without one scores exactly as it always did. Structure goals
    # stay on the published branch below, which has partial credit this generic path lacks.
    _goal = None
    if truth.get("goal_spec"):
        from rl.molecule_harness import loads as _goal_loads
        _goal = _goal_loads(truth.get("goal_spec"))
        if _goal is not None and any(c.kind != "property" for c in _goal.constraints):
            _goal = None
    if _goal is not None:
        from rl.molecule_goal import satisfy as _goal_satisfy, score as _goal_score
        _sat = _goal_satisfy(_goal, str(source), str(smiles))
        property_score = _goal_score(_goal, str(source), str(smiles))
        success = bool(_sat) and all(s > 0 for s in _sat)
        reward_floor = float(_goal.sim_floor)
        result["goal_key"] = _goal.key
        result["goal_satisfaction"] = _sat
    elif task in {"AddComponent", "DelComponent", "SubComponent"}:
        added = truth.get("added_group")
        removed = truth.get("removed_group")
        moves = []
        if task in {"AddComponent", "SubComponent"}:
            moves.append(_group_count(molecule, added) == _group_count(source_molecule, added) + 1)
        if task in {"DelComponent", "SubComponent"}:
            moves.append(_group_count(molecule, removed) == _group_count(source_molecule, removed) - 1)
        success = all(moves)
        property_score = float(success)
        if not success and graded_reward() and similarity >= _PARTIAL_SIMILARITY:
            # SubComponent needs two group moves and 46% of valid answers land exactly one -- the
            # model removed the old group but never attached the new one. Scoring that the same as
            # an untouched molecule hides the only partial progress the task offers.
            # Gated on similarity: without it, any unrelated molecule that happens to lack the
            # removed group would collect half the credit for "removing" it.
            property_score = _PARTIAL_GROUP * (sum(moves) / len(moves)) if moves else 0.0
    elif task in {"LogP", "MR", "QED"}:
        original = _property_value(str(source), task)
        generated = _property_value(str(smiles), task)
        decrease = _direction(truth.get("instruction")) == "decrease"
        success = generated < original if decrease else generated > original
        # RePO's shipped reward code uses this signed magnitude. MOLECULE_PROPERTY_REWARD=binary, which
        # MoD sets, uses the paper's binary float(success) instead.
        property_score = (original - generated) if decrease else (generated - original)
        if os.environ.get("MOLECULE_PROPERTY_REWARD", "continuous") == "binary":
            property_score = float(success)  # bounded; the unbounded delta pays chain-appending
        reward_floor = 0.2
        result.update({"source_property": original, "generated_property": generated})
    else:
        required = [name for name in task.lower().split("+") if name]
        improvements = {}
        for name in required:
            label = ((truth.get("properties") or {}).get(name) or {}).get("source") if repo_mode else None
            try:
                if label is not None:  # mumo_evaluate compares the live value with the rounded source label
                    original, generated = float(label), _property_value(str(smiles), name)
                else:
                    original, generated = _mumo_property_pair(str(source), str(smiles), truth, name)
            except MoleculePropertyInputError as exc:
                if not reject_unscorable_candidate or exc.smiles == str(source):
                    raise
                return dict(result, property_unscorable=name)
            improvements[name] = generated > original
        property_score = sum(improvements.values()) / max(len(improvements), 1)
        from rl.molecule_mumo import settings as mumo_settings
        joint_bonus = mumo_settings(task)['joint_bonus']
        if joint_bonus:
            property_score = (property_score + joint_bonus * float(bool(improvements) and all(improvements.values()))) / (1 + joint_bonus)
        # RePO's mumo_evaluate gates success on property direction only, not similarity.
        success = bool(improvements) and all(improvements.values())
        reward_floor = 0.5
        result["property_improvements"] = improvements

    if _reward_mode() == "edit":
        # MoD's reward: (task + 0.2) / 1.2 for a parseable answer, so a valid failure beats a broken
        # string. Similarity enters through MOLECULE_REWARD_SIM below (1 in MoD runs, success for MR).
        reward = (min(max(float(property_score), 0.0), 1.0) + _VALID_BONUS) / (1.0 + _VALID_BONUS)
        if similarity < max(_EDIT_SIMILARITY_FLOOR, reward_floor):
            reward = 0.0  # guard rail, not a target: the published floor for property tasks
        elif _canonical_smiles(smiles) == _canonical_smiles(source):
            # An unedited copy is the AR trap itself. It is parseable, so the validity term would
            # otherwise pay it; refusing that is the whole point of this reward.
            reward = 0.0
        else:
            # Weighted by similarity as the SR x Sim metric and the RePO baseline are. Copies are already
            # refused above, so this does not bring back the copy trap.
            mode = reward_similarity(task)
            if mode == "1" or (mode == "success" and success):
                reward *= similarity
    else:
        reward = 0.5 * similarity + 0.5 * property_score
        if similarity < reward_floor:
            reward = 0.0
        # MOLECULE_COPY_PENALTY=1: an unedited copy earns no mix reward. The edit reward refuses copies itself.
        if os.environ.get("MOLECULE_COPY_PENALTY", "0") == "1" and _canonical_smiles(smiles) == _canonical_smiles(source):
            reward = 0.0
    # MOLECULE_REWARD_GUARD: an answer that does not make the requested edit keeps only part of its
    # training reward, consistent with the RePO baseline. Success and the metric stay the benchmark's.
    strength = reward_guard()
    if reward and strength:
        why = edit_guard(smiles, truth)
        if why:
            reward *= 1.0 - strength
            result["guard"] = why
    result.update(
        {
            "success": bool(success),
            "property_score": float(property_score),
            "reward": float(reward),
            "metric": float(similarity if success else 0.0),
        }
    )
    return result


def _batch_value(value: Any, index: int, count: int) -> Any:
    if isinstance(value, (list, tuple)) and len(value) == count:
        return value[index]
    return value


# C-MORAL (arXiv:2604.23061, Rwigie/C-MORAL props/props_info.py Table 1): Theta_p, Delta_p; all maximised.
_C_MORAL_PROPS = {"bbbp": (0.8, 0.1), "drd2": (0.4, 0.1), "plogp": (1.5, 1.0), "qed": (0.9, 0.1)}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def c_moral_reward(candidate: Any, truth: Mapping[str, Any]) -> float:
    """C-MORAL's GRPO reward (rl/reward_sigmoid.py): 2 x geometric mean of sigmoid(4/Delta (v - T)) per property
    and sigmoid(60 (sim - 0.6)); T is the reference molecule's value (live oracle), invalid answers score 0."""
    task = str(truth.get("molecule_task") or "")
    names = [name for name in task.lower().split("+") if name]
    if len(names) < 2 or any(name not in _C_MORAL_PROPS for name in names):
        raise ValueError(f"C-MORAL rewards multi-property MuMO tasks only, got {task!r}")
    smiles, source = extract_molecule_answer(candidate), str(truth.get("source_smiles") or "")
    if not smiles or _canonical_smiles(smiles) is None or _canonical_smiles(source) is None:
        return 0.0
    reference = _canonical_smiles(truth.get("answer"))
    labels = truth.get("properties") or {}
    labels = json.loads(labels) if isinstance(labels, str) else labels
    scores = [_sigmoid(60.0 * (molecular_similarity(smiles, source) - 0.6))]
    for name in names:
        theta, delta = _C_MORAL_PROPS[name]
        if reference:  # same oracle as v; the stored plogp labels differ for some multi-ring molecules
            target = round(_property_value(reference, name), 2)
        elif ((labels.get(name) or {}).get("target")) is not None:
            target = float(labels[name]["target"])
        else:  # C-MORAL's no-target rule: keep a near-optimal source, otherwise improve it by Delta
            original = _property_value(source, name)
            target = original if original >= theta else original + delta
        scores.append(_sigmoid(4.0 / delta * (_property_value(smiles, name) - target)))
    return 2.0 * math.prod(score + 1e-6 for score in scores) ** (1.0 / len(scores))


def _assert_label_free(truth: Mapping[str, Any]) -> None:
    """A MuMO training reward must never see the reference molecule or a target property delta.

    The allowlist in ``molecule_mumo.source_only_row`` is opt-in, so a path that forgets to call it
    would leak silently. Failing loudly here turns that into a crash instead of a quiet result.
    """
    from rl.molecule_mumo import is_mumo
    from rl.molecule_remask import enabled as mod_enabled
    # Scoped to MoD's own training reward. The MuMO benchmark evaluator and the C-MORAL baseline
    # legitimately read the reference molecule; only MoD claims to train without one.
    if truth.get("_source_only") or not is_mumo(truth) or not mod_enabled():
        return
    labels = truth.get("properties") or {}
    labels = json.loads(labels) if isinstance(labels, str) else labels
    leaked = [name for name, entry in (labels or {}).items()
              if isinstance(entry, Mapping) and (entry.get("change") is not None
                                                 or entry.get("target") is not None)]
    if truth.get("answer") or leaked:
        raise ValueError(
            "MuMO training reward received reference labels "
            f"(answer={bool(truth.get('answer'))}, target properties={leaked}). "
            "Route the row through rl.molecule_mumo.source_only_row first; MoD trains without labels."
        )


def _molecule_reward(completions, score=lambda content, truth: score_molecule(content, truth)["reward"], **kwargs) -> list[float]:
    contents = [
        completion[0]["content"]
        if isinstance(completion, list) and completion and isinstance(completion[0], Mapping)
        else completion.get("content", "") if isinstance(completion, Mapping) else str(completion)
        for completion in completions
    ]
    rewards = []
    for index, content in enumerate(contents):
        truth = {
            key: _batch_value(kwargs.get(key), index, len(contents))
            for key in (
                "instruction",
                "source_smiles",
                "answer",
                "molecule_task",
                "added_group",
                "removed_group",
                "properties",
                "min_similarity",
                "extract_mode",
                "_source_only",
                # harness carries the objective on the row. Absent on every non-harness row, where
                # _batch_value yields None and the scorer keeps its published branch.
                "goal_spec",
                "expanded_spec",
            )
        }
        _assert_label_free(truth)
        rewards.append(score(content, truth))
    return rewards


def molecule_tomg_reward_func(completions, **kwargs) -> list[float]:
    return _molecule_reward(completions, **kwargs)


def molecule_mumo_reward_func(completions, **kwargs) -> list[float]:
    return _molecule_reward(completions, **kwargs)


def molecule_reward_func(completions, **kwargs) -> list[float]:
    """Unified reward entrypoint for the top-level molecule domain."""
    return _molecule_reward(completions, **kwargs)


def c_moral_reward_func(completions, **kwargs) -> list[float]:
    """trainer_type=c_moral: C-MORAL's reward in place of the shared one; eval keeps the shared SR x Sim."""
    return _molecule_reward(completions, score=c_moral_reward, **kwargs)


def _extract_source(instruction: str) -> str:
    patterns = (
        r"Input\s*:\s*<SMILES>\s*(.*?)\s*</SMILES>",
        rf"molecule\s+({_SMILES_TOKEN})",
    )
    for pattern in patterns:
        match = re.search(pattern, str(instruction), flags=re.I)
        candidate = match.group(1).strip().rstrip(".") if match else ""
        if candidate and _canonical_smiles(candidate) is not None:
            return candidate
    # OpenMolIns uses inverted templates too, so pick the longest valid token
    # instead of assuming the molecule sits at a fixed position in the sentence.
    valid = []
    for token in re.findall(_SMILES_TOKEN, str(instruction)):
        candidate = token.strip().strip(".,;:'\"")
        if _canonical_smiles(candidate) is not None:
            valid.append(candidate)
    if valid:
        return max(valid, key=len)
    raise ValueError(f"Could not extract source SMILES from instruction: {instruction!r}")


def _groups_from_instruction(task: str, instruction: str) -> tuple[str | None, str | None]:
    aliases = sorted(
        ((name.replace("_", " "), name) for name in _GROUP_SMARTS),
        key=lambda pair: len(pair[0]),
        reverse=True,
    )
    mentions = []
    occupied: list[tuple[int, int]] = []
    for phrase, canonical in aliases:
        for match in re.finditer(rf"\b{re.escape(phrase)}\b", instruction, re.I):
            if any(match.start() < end and match.end() > start for start, end in occupied):
                continue
            occupied.append((match.start(), match.end()))
            mentions.append((match.start(), canonical))
    groups = [name for _, name in sorted(mentions)]
    if task == "AddComponent":
        return (groups[-1] if groups else None, None)
    if task == "DelComponent":
        return (None, groups[0] if groups else None)
    if task == "SubComponent" and len(groups) >= 2:
        return (groups[-1], groups[-2])
    return (None, None)


def _active_molecule_trainer_type() -> str:
    return _MOLECULE_TRAINER_TYPE


def set_molecule_trainer_type(trainer_type: str | None) -> None:
    """Select a prompt profile without sharing mutable math-domain globals."""
    global _MOLECULE_TRAINER_TYPE
    _MOLECULE_TRAINER_TYPE = str(trainer_type or "").strip().lower()


def molecule_system_prompt(trainer_type: str | None = None, task: str = "",
                           goal_spec: str = "") -> str:
    trainer = str(trainer_type or _active_molecule_trainer_type()).lower()
    # Excision infilling hands the model a canvas that already holds the molecule, so the
    # prompt must ask for the missing fragment rather than for a freshly written SMILES.
    from rl.molecule_canvas import edit_enabled

    if edit_enabled():
        guidance = _chemistry_guidance(task, goal_spec) if chem_prompt() else ""
        return f"{MOLECULE_EDIT_SYSTEM_PROMPT}\n\n{guidance}" if guidance else MOLECULE_EDIT_SYSTEM_PROMPT
    # Block-GRPO predicts an integer prefix and controls denoising blocks itself;
    # it must keep the task prompt free of b1's \block termination markers.
    if "b1" in trainer and "block_grpo" not in trainer:
        return MOLECULE_B1_SYSTEM_PROMPT
    return MOLECULE_SYSTEM_PROMPT


def ensure_molecule_prompt_capacity(config, domains: Sequence[str], logger=None) -> bool:
    """Prevent molecular instructions/SMILES from being truncated in training."""
    if not any(str(domain) in MOLECULE_DOMAINS for domain in domains):
        return False
    current = getattr(config, "max_prompt_length", None)
    need = molecule_prompt_tokens()
    if current is not None and int(current) >= need:
        return False
    setattr(config, "max_prompt_length", need)
    if logger is not None:
        logger(
            "[molecule] Increased max_prompt_length "
            f"{current} -> {need} to preserve long SMILES "
            "and the reasoning/block output protocol."
        )
    return True


def _prompt(instruction: str, trainer_type: str | None = None, extra: str = "", task: str = "",
            goal_spec: str = ""):
    system_prompt = molecule_system_prompt(trainer_type, task, goal_spec)
    body = f"{instruction}\n\n{extra}" if extra else instruction
    return [{"role": "user", "content": f"{system_prompt}\n\n{body}"}]


def edit_index_text(row) -> str:
    """Store this row's candidate sites on it and return the prompt block listing them.

    Built from the source molecule alone, so training and evaluation can ask the model for an index
    instead of scoring every candidate, and both see the same list.
    """
    from rl.molecule_canvas import edit_enabled
    from rl.molecule_site_index import enabled as edit_index, attach, TEXT_FIELD
    if not (edit_enabled() and edit_index()):
        return ""
    text = attach(row)
    if text:
        row[TEXT_FIELD] = text
    return text


def _with_prompt(row, instruction, trainer_type=None, train=True):
    if not train:
        return row
    from rl.molecule_tasks import row_task
    row["prompt"] = _prompt(instruction, trainer_type, edit_index_text(row), row_task(row),
                            str(row.get("goal_spec") or ""))
    return row


def get_molecule_tomg_questions(split: str = "train") -> Dataset:
    import pandas as pd

    tasks = ("AddComponent", "DelComponent", "SubComponent", "LogP", "MR", "QED")
    rows = []
    if split == "train":
        with open(
            _DATA / "tomg" / "train" / "structural_opt_light.json",
            encoding="utf-8",
        ) as handle:
            structural_records = json.load(handle)
        for record in structural_records:
            instruction = str(record["instruction"])
            lower_instruction = instruction.lower()
            if "substitut" in lower_instruction:
                task = "SubComponent"
            elif "remov" in lower_instruction or "delet" in lower_instruction:
                task = "DelComponent"
            else:
                task = "AddComponent"
            added, removed = _groups_from_instruction(task, instruction)
            rows.append(_with_prompt(
                {
                    "instruction": instruction,
                    "answer": str(record["output"]),
                    "source_smiles": str(record["molecule"]),
                    "molecule_task": task,
                    "added_group": added,
                    "removed_group": removed,
                    "properties": {},
                    "min_similarity": 0.0,
                }, instruction))
        frame = pd.read_csv(_DATA / "tomg" / "train" / "train.csv")
        frame = frame[frame["SubTask"].isin(("LogP", "MR", "QED"))]
        for record in frame.to_dict("records"):
            instruction = str(record["Instruction"])
            task = str(record["SubTask"])
            rows.append(_with_prompt(
                {
                    "instruction": instruction,
                    "answer": str(record["molecule"]),
                    "source_smiles": _extract_source(instruction),
                    "molecule_task": task,
                    "added_group": None,
                    "removed_group": None,
                    "properties": {},
                    "min_similarity": 0.0,
                }, instruction))
    else:
        for category, task in (("MolEdit", tasks[0]), ("MolEdit", tasks[1]), ("MolEdit", tasks[2]), ("MolOpt", tasks[3]), ("MolOpt", tasks[4]), ("MolOpt", tasks[5])):
            frame = pd.read_csv(_DATA / "tomg" / "test" / category / task / "test.csv")
            for record in frame.to_dict("records"):
                instruction = str(record["Instruction"])
                rows.append(_with_prompt(
                    {
                        "instruction": instruction,
                        "answer": "",
                        "source_smiles": str(record["molecule"]),
                        "molecule_task": task,
                        "added_group": _normalize_group(record.get("added_group")) or None,
                        "removed_group": _normalize_group(record.get("removed_group")) or None,
                        # Verbatim CSV text, which RePO's eval templates insert as is.
                        "raw_added_group": _raw_cell(record.get("added_group")),
                        "raw_removed_group": _raw_cell(record.get("removed_group")),
                        "properties": {},
                        "min_similarity": 0.0,
                    }, instruction, train=False))
    return Dataset.from_list(rows)


def _raw_cell(value: Any) -> str | None:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)


def get_molecule_mumo_questions(split: str = "train") -> Dataset:
    directory = _DATA / "mumo" / ("train" if split == "train" else "test")
    rows = []
    for path in sorted(directory.glob("*.json")):
        with open(path, encoding="utf-8") as handle:
            records = json.load(handle)
        for record in records:
            metadata = record.get("meta-data", {})
            instruction = str(record["instruction"])
            rows.append(_with_prompt(
                {
                    "instruction": instruction,
                    "answer": str(record.get("output", "")),
                    "source_smiles": str(metadata.get("source_smiles") or _extract_source(instruction)),
                    "molecule_task": str(metadata.get("task", "")),
                    "added_group": None,
                    "removed_group": None,
                    "properties": metadata.get("properties", {}),
                    "min_similarity": 0.5,
                    "instruction_setting": str(metadata.get("instr_setting", "")),
                }, instruction, train=(split == "train")))
    return Dataset.from_list(rows)


MOLECULE_TOMG_TASKS = ("AddComponent", "DelComponent", "SubComponent", "LogP", "MR", "QED")
MOLECULE_MUMO_TASKS = ("bbbp+drd2+plogp", "bbbp+drd2+qed", "bbbp+plogp+qed")


def selected_molecule_tasks() -> tuple[str, ...] | None:
    """Parse ``MOLECULE_TASKS`` (task names or ``tomg``/``mumo``); None keeps all nine."""
    raw = os.environ.get("MOLECULE_TASKS", "").strip()
    if not raw or raw.lower() == "all":
        return None
    groups = {"tomg": MOLECULE_TOMG_TASKS, "mumo": MOLECULE_MUMO_TASKS}
    known = {task.lower(): task for task in MOLECULE_TOMG_TASKS + MOLECULE_MUMO_TASKS}
    if os.environ.get("MOLECULE_EXPANDED") == "1":
        from rl.molecule_extended import TASKS
        groups.update(expanded=TASKS, all15=MOLECULE_TOMG_TASKS + MOLECULE_MUMO_TASKS + TASKS)
        known.update({task.lower(): task for task in TASKS})
    selected: list[str] = []
    for name in (part.strip().lower() for part in raw.split(",") if part.strip()):
        if name not in groups and name not in known:
            raise ValueError(
                f"Unknown MOLECULE_TASKS entry {name!r}; expected tomg, mumo or one of "
                f"{', '.join(MOLECULE_TOMG_TASKS + MOLECULE_MUMO_TASKS)}"
            )
        selected.extend(groups.get(name, (known.get(name),)))
    return tuple(dict.fromkeys(selected))


def get_molecule_questions(split: str = "train") -> Dataset:
    """Combine TOMG and MuMO while retaining source/task labels per row."""
    from datasets import concatenate_datasets

    tasks = selected_molecule_tasks()
    parts = []
    if tasks is None or set(tasks) & set(MOLECULE_TOMG_TASKS):
        tomg_source = get_molecule_tomg_questions(split)
        parts.append(tomg_source.add_column("molecule_dataset", ["tomg"] * len(tomg_source)))
    # Skipping MuMO when unselected also avoids needing the BBBP server.
    if tasks is None or set(tasks) & set(MOLECULE_MUMO_TASKS):
        mumo_source = get_molecule_mumo_questions(split)
        parts.append(mumo_source.add_column("molecule_dataset", ["mumo"] * len(mumo_source)))
    if os.environ.get("MOLECULE_EXPANDED") == "1" and tasks:
        from rl.molecule_extended import TASKS, load_rows
        selected = tuple(t for t in tasks if t in TASKS)
        if selected:
            from rl.molecule_remask import enabled as mod_enabled, agent_enabled, edit_enabled
            from rl.molecule_harness import enabled as harness_enabled
            # The canvas freezes a scaffold around a writable window, which an expanded row has no
            # source molecule to supply, and goal augmentation recombines properties these rows do
            # not carry. The revision loop needs neither: it needs a writable region and a verifier,
            # so MOLECULE_AGENT=1 keeps it while the canvas stays off.
            if harness_enabled() or edit_enabled() or (mod_enabled() and not agent_enabled()):
                raise ValueError("Expanded tasks need standard generation; disable the MoD canvas "
                                 "and Harness augmentation. Set MOLECULE_AGENT=1 to keep the "
                                 "verifier-driven revision loop without a canvas.")
            if os.environ.get("MOLECULE_EVAL_PROMPT"):
                raise ValueError("Expanded tasks require their registered answer format")
            from datasets import Dataset
            parts.append(Dataset.from_list(load_rows(split, selected)))
    dataset = concatenate_datasets(parts)
    if tasks is not None:
        dataset = dataset.filter(lambda row: row["molecule_task"] in tasks)
    # Tag MoD rows. The scorer treats every mode except repo the same, so this is a label only.
    from rl.molecule_remask import enabled as mod_enabled
    if mod_enabled():
        dataset = dataset.add_column("extract_mode", ["mod"] * len(dataset))
    # harness re-asks each source molecule under additional objective combinations. Inert when off.
    from rl.molecule_harness import augment as harness_augment
    dataset = harness_augment(dataset, split)
    return dataset


class _MoleculeEvalDataset(torch.utils.data.Dataset):
    domain = ""

    def __init__(
        self,
        tokenizer,
        num_examples=0,
        add_reasoning=True,
        system_prompt=None,
        subsample=-1,
        block_grpo_protocol_line=None,
        eval_seed=None,
        **_kwargs,
    ):
        if num_examples:
            raise ValueError("Molecule evaluation currently supports zero-shot prompts only")
        self.tokenizer = tokenizer
        from rl.molecule_canvas import edit_enabled
        self.add_reasoning = add_reasoning and not edit_enabled()
        self._given_prompt = system_prompt
        self.system_prompt = str(system_prompt or molecule_system_prompt())
        self.protocol = block_grpo_protocol_line
        if self.domain == "molecule_tomg":
            loader = get_molecule_tomg_questions
        elif self.domain == "molecule_mumo":
            loader = get_molecule_mumo_questions
        else:
            loader = get_molecule_questions
        self.dataset = loader("test")
        from rl.eval.eval_protocol import make_eval_subsample_indices

        if ("expanded_spec" in self.dataset.column_names and subsample is not None
                and subsample > len(self.dataset)):
            # The shared callback requests 500 rows, while a symbolic pilot task has 310.
            subsample = len(self.dataset)
        self.indices = make_eval_subsample_indices(len(self.dataset), subsample, eval_seed)
        per_task = os.environ.get("MFM_EVAL_ROWS_PER_TASK")
        if per_task and "expanded_spec" in self.dataset.column_names:
            count = int(per_task)
            if count <= 0:
                raise ValueError("MFM_EVAL_ROWS_PER_TASK must be positive")
            groups = {}
            for index, task in enumerate(self.dataset["molecule_task"]):
                groups.setdefault(task, []).append(index)
            self.indices = np.array(sorted(
                group[i] for group in groups.values()
                for i in make_eval_subsample_indices(len(group), min(count, len(group)), eval_seed)
            ))


    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.dataset[int(self.indices[index])]
        if row.get("expanded_spec"):
            from rl.molecule_extended import prompt as expanded_prompt
            prompt = self.tokenizer.apply_chat_template(
                expanded_prompt(row), add_generation_prompt=True, tokenize=False)
            truth = {key: value for key, value in row.items() if key != "prompt"}
            return prompt, row["instruction"], json.dumps(truth, ensure_ascii=False)
        mode = os.environ.get("MOLECULE_EVAL_PROMPT", "").strip().lower()
        if mode in {"repo", "repo_cn", "repo_en"}:
            truth = {key: row.get(key) for key in row if key != "prompt"}
            truth["extract_mode"] = "repo"
            prompt = repo_eval_prompt(row, "cn" if mode == "repo_cn" else "en")
            return prompt, row["instruction"], json.dumps(truth, ensure_ascii=False)
        if mode == "direct":
            # Chat template, thinking off, assistant turn prefilled with <answer>: instruct models answer
            # at once instead of continuing a plain-text prompt with reasoning that never ends in a tag.
            content = (f"{row['instruction']}\n\nReply with only the edited molecule as one SMILES "
                       "string inside <answer></answer> tags.")
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}], add_generation_prompt=True,
                tokenize=False, enable_thinking=False,
            ) + ANSWER_PREFILL
            truth = {key: row.get(key) for key in row if key != "prompt"}
            truth["answer_prefill"] = ANSWER_PREFILL
            return prompt, row["instruction"], json.dumps(truth, ensure_ascii=False)
        if mode:
            raise ValueError(f"MOLECULE_EVAL_PROMPT={mode!r}; expected repo (English), repo_en, repo_cn or direct")
        from rl.trainers.block_grpo_utils import append_protocol_to_content

        from rl.molecule_site_index import TEXT_FIELD
        row = dict(row)
        menu = str(row.get(TEXT_FIELD) or edit_index_text(row) or "")
        question = f"{row['instruction']}\n\n{menu}" if menu else row["instruction"]
        from rl.molecule_tasks import row_task
        # A caller-supplied prompt wins; otherwise a run mixing tasks builds this row's own, since
        # the one made in __init__ answers to MOLECULE_TASKS, which is "all" there and matches none.
        task = "" if getattr(self, "_given_prompt", None) else row_task(row)
        # A harness row states its objective as a goal set, so the guidance must come from that and not
        # from the task name. Without it an evaluation under a held-out objective would be prompted
        # for the objective the benchmark row originally carried.
        spec = "" if getattr(self, "_given_prompt", None) else str(row.get("goal_spec") or "")
        system_prompt = (molecule_system_prompt(task=task, goal_spec=spec)
                         if (task or spec) else self.system_prompt)
        content = append_protocol_to_content(
            f"{system_prompt}\n\n{question}", self.protocol
        )
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
        )
        if self.add_reasoning:
            prompt += "<reasoning>"
        truth = {key: row.get(key) for key in row if key != "prompt"}
        from rl.molecule_remask import enabled as mod_enabled
        if mod_enabled():
            truth["extract_mode"] = "mod"
            truth['_source_only'] = True
        return prompt, row["instruction"], json.dumps(truth, ensure_ascii=False)

    def collate_fn(self, batch):
        from rl.eval.eval_protocol import tokenize_eval_prompts
        prompts = [item[0] for item in batch]
        # Left truncation, as in training and validation: a cut prompt keeps its generation suffix.
        limit = int(os.environ.get("EVAL_MAX_PROMPT_TOKENS", molecule_prompt_tokens()))
        return {
            "input_ids": tokenize_eval_prompts(self.tokenizer, prompts, max_prompt_tokens=limit),
            "questions": [item[1] for item in batch],
            "answers": [item[2] for item in batch],
            "prompts": prompts,
        }


class TOMGMoleculeDataset(_MoleculeEvalDataset):
    domain = "molecule_tomg"


class MuMOMoleculeDataset(_MoleculeEvalDataset):
    domain = "molecule_mumo"


class MoleculeDataset(_MoleculeEvalDataset):
    domain = "molecule"
