"""Rebuild results/molecules_90.csv from the archived replies and cited selection manifest."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

from rdkit import Chem, rdBase

from src.chemistry import penam, read_molecule


ROOT = Path(__file__).resolve().parent


def accepted_replies(responses):
    """Keep complete final answers consisting of the requested number of name/SMILES pairs."""
    accepted = {}
    for reply in responses:
        content = reply.get("content")
        if not isinstance(content, str) or reply["status"] != "reply" or reply["finish_reason"] != "stop":
            continue
        content = content.strip()
        fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, re.IGNORECASE | re.DOTALL)
        try:
            rows = json.loads(fence.group(1) if fence else content)
        except ValueError:
            continue
        if not isinstance(rows, list) or len(rows) != reply["requested"]:
            continue
        if not all(isinstance(row, dict) and all(isinstance(row.get(k), str) and row[k].strip()
                   for k in ("name", "smiles")) for row in rows):
            continue
        run = (reply["vendor"], reply["topic"])
        if run in accepted:
            raise ValueError(f"Duplicate archived reply for {run}")
        accepted[run] = (reply["model"], rows)
    return accepted


def describe_structure(smiles):
    mol = read_molecule(smiles)
    if mol is None:
        return "", ""
    with rdBase.BlockLogs():
        return Chem.MolToInchiKey(mol), Chem.MolToSmiles(mol, isomericSmiles=True)


def build_rows(selections, replies):
    rows = []
    seen_keys, seen_positions = set(), set()
    for selection in selections:
        topic, vendor, pos = (selection[k] for k in ("topic", "vendor", "position"))
        model, batch = replies[vendor, topic]
        if not 1 <= pos <= len(batch) or (topic, vendor, pos) in seen_positions:
            raise ValueError(f"Invalid or repeated row position: {(topic, vendor, pos)}")
        seen_positions.add((topic, vendor, pos))
        raw = batch[pos - 1]
        if raw["name"] != selection["raw_name"] or model != selection["model"]:
            raise ValueError(f"Source row changed: {(topic, vendor, pos)}")
        ref = selection["reference"]
        ref_key, ref_canonical = describe_structure(ref["smiles"])
        if not ref_key or ref_key != ref["inchikey"] or ref_key in seen_keys:
            raise ValueError(f"Invalid or duplicate reference structure: {ref['name']}")
        if topic == "pen" and not read_molecule(ref["smiles"]).HasSubstructMatch(penam):
            raise ValueError(f"Reference does not contain a penam nucleus: {ref['name']}")
        seen_keys.add(ref_key)
        raw_key, raw_canonical = describe_structure(raw["smiles"])
        if not raw_canonical:
            comparison = "invalid_smiles"
        elif not raw_key:
            comparison = "no_inchikey"
        elif raw_key == ref_key:
            comparison = "exact_match"
        elif raw_key[:14] == ref_key[:14]:
            comparison = "same_connectivity_other_layers_differ"
        else:
            comparison = "different_connectivity"
        as_returned = comparison == "exact_match"
        evidence = selection.get("topic_evidence", {})
        rows.append({
            "topic": topic, "vendor": vendor, "model": model, "position": pos,
            "raw_name": raw["name"], "raw_smiles": raw["smiles"],
            "raw_inchikey": raw_key, "comparison": comparison,
            "structure_status": "as_returned" if as_returned else "replaced_by_reference",
            "reference_name": ref["name"], "reference_cid": ref["cid"],
            "reference_smiles": ref["smiles"], "reference_canonical_smiles": ref_canonical,
            "reference_inchikey": ref_key, "reference_url": ref["source"],
            "curated_smiles": raw_canonical if as_returned else ref_canonical,
            "evidence_tier": evidence.get("tier", ""), "topic_note": evidence.get("note", ""),
            "topic_source": evidence.get("source", ""),
        })
    if Counter(row["topic"] for row in rows) != {"pen": 30, "spice": 30, "foam": 30}:
        raise ValueError("The study set requires exactly 30 different identities in each topic.")
    return rows


def main():
    responses = json.loads((ROOT / "data/responses.json").read_text(encoding="utf-8"))
    selections = json.loads((ROOT / "data/curation_sources.json").read_text(encoding="utf-8"))
    rows = build_rows(selections, accepted_replies(responses))
    output = ROOT / "results/molecules_90.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for topic in ("pen", "spice", "foam"):
        counts = Counter(r["structure_status"] for r in rows if r["topic"] == topic)
        print(topic, dict(counts))


if __name__ == "__main__":
    main()
