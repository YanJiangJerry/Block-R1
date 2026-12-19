"""Opt-in molecular tasks whose outputs do not use a source-anchored canvas."""
import json
import re
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

UNDERSTANDING = ("Counting", "Indexing", "Equivalence")
GENERATION = ("AtomNum", "BondNum", "FunctionalGroup")
TASKS = UNDERSTANDING + GENERATION
ANSWER = re.compile(r"<answer>\s*([^<>]*?)\s*</answer>", re.I)
ANSWER_TAG = re.compile(r"</?answer>", re.I)
# Models hand back a JSON list inside a markdown code fence often enough that rejecting the
# fence scored correct answers such as ```[1, 0]``` as unparseable, which held Indexing at a
# flat zero on every arm. Counting and Equivalence answer with a bare word and never hit it.
FENCE = re.compile(r"^```[A-Za-z0-9_+-]*\s*\n?(.*?)\n?\s*```$", re.S)
DATA = Path(__file__).resolve().parents[1] / "dataset/molecule/expanded"
ATOMS = dict(zip(
    "carbon oxygen nitrogen sulfur fluorine chlorine bromine iodine phosphorus boron silicon selenium tellurium arsenic antimony bismuth polonium".split(),
    (6, 8, 7, 16, 9, 17, 35, 53, 15, 5, 14, 34, 52, 33, 51, 83, 84),
))
BONDS = ("single", "double", "triple", "rotatable", "aromatic")
# SMARTS from the Apache-2.0 S2-TOMG-Bench evaluator; see dataset/molecule/expanded/README.md.
GROUPS = {
    "benzene_ring": "[cR1]1[cR1][cR1][cR1][cR1][cR1]1", "hydroxyl": "[OX2H]",
    "anhydride": "[CX3](=[OX1])[OX2][CX3](=[OX1])", "aldehyde": "[CX3H1](=O)[#6]",
    "ketone": "[#6][CX3](=O)[#6]", "carboxyl": "[CX3](=O)[OX2H1]",
    "ester": "[#6][CX3](=O)[OX2H0][#6]", "amide": "[NX3][CX3](=[OX1])[#6]",
    "amine": "[NX3;H2,H1;!$(NC=O)]", "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])][!#8]",
    "halo": "[F,Cl,Br,I]", "nitrile": "[NX1]#[CX2]", "thiol": "[#16X2H]",
    "sulfide": "[#16X2H0]", "disulfide": "[#16X2H0][#16X2H0]",
    "sulfoxide": "[$([#16X3]=[OX1]),$([#16X3+][OX1-])]",
    "sulfone": "[$([#16X4](=[OX1])=[OX1]),$([#16X4+2]([OX1-])[OX1-])]", "borane": "[BX3]",
}
QUERIES = {key: Chem.MolFromSmarts(value) for key, value in GROUPS.items()}


def counts(mol, task):
    if task == "AtomNum":
        return {k: sum(a.GetAtomicNum() == v for a in mol.GetAtoms()) for k, v in ATOMS.items()}
    if task == "BondNum":
        return {k: (Descriptors.NumRotatableBonds(mol) if k == "rotatable" else
                    sum(str(b.GetBondType()).lower() == k for b in mol.GetBonds())) for k in BONDS}
    result = {k: len(mol.GetSubstructMatches(q)) for k, q in QUERIES.items()}
    result["sulfide"] -= result["disulfide"]
    return result


def prompt(row):
    return [{"role": "user", "content": (
        row["instruction"] + "\nReturn the " + row["answer_type"] +
        " inside exactly one <answer>...</answer> block.")}]


def load_rows(split, tasks):
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unsupported expanded split {split!r}")
    result = []
    for line in (DATA / f"{split}.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["molecule_task"] in tasks:
            row.update(answer="", added_group=None, removed_group=None, min_similarity=0.0, properties={})
            row["prompt"] = prompt(row)
            result.append(row)
    if set(tasks) - {r["molecule_task"] for r in result}:
        raise ValueError("Missing expanded task rows")
    return result


def score(candidate, truth):
    task = truth["molecule_task"]
    text = str(candidate)
    match = ANSWER.search(text)
    value = match[1].strip() if match and len(ANSWER_TAG.findall(text)) == 2 else ""
    spec = json.loads(truth["expanded_spec"])
    if task in GENERATION and not spec:
        raise ValueError(f"Empty constraints for {task}")
    valid = success = False
    credit = 0.0
    met = {}
    if value and task in GENERATION:
        params = Chem.SmilesParserParams()
        params.parseName = False
        params.allowCXSMILES = False
        mol = Chem.MolFromSmiles(value, params)
        valid = mol is not None and mol.GetNumAtoms() > 0
        if valid:
            actual = counts(mol, task)
            met = {key: actual[key] == goal for key, goal in spec.items()}
            flags = list(met.values())
            success = all(flags)
            credit = sum(flags) / len(flags)
    elif value:
        mol = Chem.MolFromSmiles(spec["input"])
        mode = spec["mode"]
        if task == "Equivalence":
            valid = value.lower() in ("true", "false")
            same = Chem.MolToSmiles(mol) == Chem.MolToSmiles(Chem.MolFromSmiles(spec["other"]))
            success = valid and (value.lower() == "true") == same
        elif task == "Indexing":
            fenced = FENCE.match(value)
            try:
                answer = json.loads(fenced[1].strip() if fenced else value)
            except ValueError:
                answer = None
            valid = isinstance(answer, list) and all(type(i) is int and 0 <= i < mol.GetNumAtoms() for i in answer)
            desired = {a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == spec["element"]}
            success = valid and len(answer) == len(set(answer)) and set(answer) == desired
        elif mode == "formula":
            valid = bool(re.fullmatch(r"[A-Z][A-Za-z0-9+\-]*", value))
            success = valid and value == rdMolDescriptors.CalcMolFormula(mol)
        else:
            valid = bool(re.fullmatch(r"[0-9]{1,6}", value))
            expected = (mol.GetNumAtoms() if mode == "atoms" else mol.GetNumBonds() if mode == "bonds"
                        else rdMolDescriptors.CalcNumRings(mol) if mode == "rings"
                        else counts(mol, "FunctionalGroup")[spec["group"]])
            success = valid and int(value) == expected
        credit = float(success)
    if task not in GENERATION:
        met = {task.lower(): bool(success)}
    return dict(molecule_task=task, molecule_dataset=truth.get("molecule_dataset"),
                valid=valid, success=success, reward=credit, metric=float(success),
                property_score=credit, metric_name="joint_success" if task in GENERATION else "accuracy",
                # Per-constraint verdicts, so a revision round can be told what is still unmet.
                property_improvements=met,
                # These rows have no source molecule, so there is nothing to stay close to and the
                # similarity factor the shared reward multiplies by is neutral.
                similarity=1.0,
                smiles=value if task in GENERATION and valid else None)
