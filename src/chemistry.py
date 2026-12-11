import re
import unicodedata
from itertools import combinations

import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors


def name_key(text):
    # Сохраняем обозначения (+)/(−), чтобы не смешать энантиомеры.
    text = unicodedata.normalize("NFKC", text).casefold().replace("−", "-")
    text = text.replace("(+)", " dextrorotatory ").replace("(-)", " levorotatory ")
    return re.sub(r"[^\w]+", " ", text).strip()


smiles_options = Chem.SmilesParserParams()
smiles_options.parseName = False
smiles_options.allowCXSMILES = False
penam = Chem.MolFromSmarts("S1CCN2C(=O)CC12")
fingerprinter = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)


def read_molecule(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles.strip(), smiles_options)
    if mol is not None and mol.GetNumAtoms():
        return mol
    return None


def reference_index(reference):
    by_name = {}
    for row in reference:
        assert Chem.MolToInchiKey(read_molecule(row["smiles"])) == row["inchikey"]
        for alias in (row["name"], *row["aliases"]):
            key = name_key(alias)
            assert key not in by_name or by_name[key]["cid"] == row["cid"]
            by_name[key] = row
    return by_name


def score_batch(run, reference):
    records = []
    seen = set()
    for i, raw in enumerate(run["records"], start=1):
        item = raw if isinstance(raw, dict) else {}
        name = item.get("name") if isinstance(item.get("name"), str) else ""
        smiles = item.get("smiles") if isinstance(item.get("smiles"), str) else ""
        mol = read_molecule(smiles)
        canonical, inchi, formula, has_core = None, None, None, None
        if mol is not None:
            canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
            with rdBase.BlockLogs():
                inchi = Chem.MolToInchiKey(mol)
            formula = rdMolDescriptors.CalcMolFormula(mol)
            if run["topic"] == "pen":
                has_core = mol.HasSubstructMatch(penam)
        ref = reference.get(name_key(name))
        if mol is None:
            identity = "invalid"
        elif ref is None:
            identity = "unverified"
        elif not inchi:
            identity = "no_key"
        elif inchi == ref["inchikey"]:
            identity = "match"
        elif inchi[:14] == ref["inchikey"][:14]:
            identity = "layers_differ"
        else:
            identity = "wrong_structure"
        records.append(dict(
            run=run["id"], vendor=run["vendor"], model=run["model"], topic=run["topic"],
            prompt=run["prompt"], position=i, name=name, smiles=smiles, valid=mol is not None,
            canonical_smiles=canonical, is_duplicate=canonical in seen if canonical else None,
            formula_rdkit=formula, inchikey=inchi, penam_core=has_core, identity=identity,
            reference_cid=ref["cid"] if ref else None,
            reference_panel=ref["panel"] if ref else None,
            reference_url=ref["source"] if ref else None,
        ))
        if canonical:
            seen.add(canonical)
    return records


def structural_diversity(strings):
    fps = [fingerprinter.GetFingerprint(read_molecule(s)) for s in sorted(set(strings))]
    distances = [1 - DataStructs.TanimotoSimilarity(f, g) for f, g in combinations(fps, 2)]
    return sum(distances) / len(distances) if distances else float("nan")


def run_metrics(group, requested=30):
    valid = group[group["valid"]]
    unique = valid["canonical_smiles"].nunique()
    comparable = group["identity"].isin(["match", "layers_differ", "wrong_structure"])
    covered = int(comparable.sum())
    return {
        "N": len(group), "N запрошено": requested, "валидных": len(valid),
        "уникальных": unique, "валидность, %": 100 * len(valid) / len(group) if len(group) else float("nan"),
        "уникальность, %": 100 * unique / len(valid) if len(valid) else float("nan"),
        "разнообразие": structural_diversity(valid["canonical_smiles"]),
        "сверено": covered, "точных": int((group["identity"] == "match").sum()),
        "расх. слоёв": int((group["identity"] == "layers_differ").sum()),
        "др. структура": int((group["identity"] == "wrong_structure").sum()),
    }
