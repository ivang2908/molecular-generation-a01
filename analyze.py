"""Reproduce the response audit offline. Run `python analyze.py --help` for paths."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.chemistry import name_key, reference_index, score_batch, structural_diversity
from src.recovery import recover_message


ROOT = Path(__file__).resolve().parent
RUN_COLUMNS = ["run_id", "vendor", "model", "topic", "tier"]
SCORE_COLUMNS = RUN_COLUMNS + [
    "position", "extraction_method", "source_start", "source_end", "source_sha256",
    "name", "smiles", "valid", "canonical_smiles", "is_duplicate", "formula_rdkit",
    "inchikey", "penam_core", "identity", "reference_cid", "reference_panel",
    "reference_url", "reference_name", "reference_inchikey", "reference_group",
    "topic_confirmed",
]
COUNT_COLUMNS = [
    "requested", "n", "valid", "invalid", "unique_valid", "duplicates", "comparable",
    "matched", "layer_mismatch", "wrong_connectivity", "unverified", "no_key",
]
METRIC_COLUMNS = RUN_COLUMNS + COUNT_COLUMNS + [
    "validity_fraction", "uniqueness_fraction", "match_fraction_comparable",
    "mean_tanimoto_distance", "penam_core_count",
]
LEDGER_COLUMNS = RUN_COLUMNS + [
    "status", "requested", "finish_reason", "content_chars", "content_sha256",
    "strict_json", "strict_count", "row_slots", "scored", "partial_count",
    "skipped_count", "duplicate_name_smiles_pairs", "array_closed", "termination",
    "partial_rows_json", "skipped_rows_json", "text_extras_json",
]
TOPIC_GROUP = {"pen": "penicillin", "spice": "spice", "foam": "foam"}
GAS_GENERATOR_CIDS = {5462814, 516892}


def fraction(numerator, denominator):
    return numerator / denominator if denominator else float("nan")


def _records_and_spans(content, recovered):
    pairs = list(zip(recovered["records"], recovered["provenance"]))
    if recovered["strict_ok"]:
        # Preserve every array position in a strict JSON response, even a non-object
        # or a record with missing fields. Recovery-only runs require both strings.
        for span in recovered["skipped_rows"]:
            raw = json.loads(content[span["start"]:span["end"]])
            pairs.append((raw, dict(span, method="strict_schema_error")))
        if len(pairs) != recovered["strict_count"]:
            raise ValueError("The strict response exceeded the row or parser-depth limit.")
        pairs.sort(key=lambda pair: pair[1]["position"])
    return pairs


def _run_metrics(meta, requested, group):
    valid_rows = group.loc[group["valid"].eq(True)]
    n, valid = len(group), len(valid_rows)
    unique = valid_rows["canonical_smiles"].nunique()
    counts = group["identity"].value_counts().to_dict()
    matched = counts.get("match", 0)
    layers = counts.get("layers_differ", 0)
    wrong = counts.get("wrong_structure", 0)
    comparable = matched + layers + wrong
    return dict(
        **meta, requested=requested, n=n, valid=valid, invalid=n-valid,
        unique_valid=unique, duplicates=valid-unique, comparable=comparable,
        matched=matched, layer_mismatch=layers, wrong_connectivity=wrong,
        unverified=counts.get("unverified", 0), no_key=counts.get("no_key", 0),
        validity_fraction=fraction(valid, n), uniqueness_fraction=fraction(unique, valid),
        match_fraction_comparable=fraction(matched, comparable),
        mean_tanimoto_distance=structural_diversity(valid_rows["canonical_smiles"]),
        penam_core_count=int(valid_rows["penam_core"].eq(True).sum()) if meta["topic"] == "pen" else None,
    )


def _tier_totals(metrics, scored):
    tiers = list(dict.fromkeys(metrics["tier"]))
    summaries = []
    for tier in [*tiers, "all_tiers"]:
        subset = metrics if tier == "all_tiers" else metrics.loc[metrics["tier"].eq(tier)]
        rows = scored if tier == "all_tiers" else scored.loc[scored["tier"].eq(tier)]
        sums = {field: int(subset[field].sum()) for field in COUNT_COLUMNS}
        sums["sum_unique_within_runs"] = sums.pop("unique_valid")
        sums["sum_duplicates_within_runs"] = sums.pop("duplicates")
        pooled = rows.loc[rows["valid"].eq(True), "canonical_smiles"].nunique()
        summaries.append(dict(
            tier=tier, runs=len(subset), **sums, unique_canonical_across_runs=pooled,
            validity_fraction=fraction(sums["valid"], sums["n"]),
            match_fraction_comparable=fraction(sums["matched"], sums["comparable"]),
        ))
    return pd.DataFrame(summaries)


def analyze(responses, reference, output_dir):
    """Score final message content against the supplied reference, then write four CSV files.

    n counts scored source positions. Validity is valid/n. Uniqueness is distinct
    canonical isomeric SMILES/valid, within a run. Identity accuracy is exact
    full-InChIKey matches/comparable. Diversity is the mean pairwise Tanimoto
    distance among distinct valid canonical structures (chiral Morgan, r=2, 2048 bits).
    """
    index = reference_index(reference)
    rows, metrics, ledger = [], [], []
    run_ids = set()
    for response in responses:
        vendor, topic = response["vendor"], response["topic"]
        run_id = response.get("run_id") or f"{vendor}/{topic}"
        if run_id in run_ids:
            raise ValueError(f"Duplicate run_id: {run_id}")
        run_ids.add(run_id)
        content = response.get("content")
        reason = response.get("finish_reason")
        recovered = recover_message(content, reason)
        tier = "strict" if recovered["strict_ok"] else "recovered" if recovered["records"] else "unavailable"
        meta = dict(run_id=run_id, vendor=vendor, model=response["model"], topic=topic, tier=tier)
        requested = response["requested"]
        pairs = _records_and_spans(content, recovered)
        run = dict(**meta, id=run_id, prompt="", records=[record for record, _ in pairs])
        run_rows = []
        for scored, (_, span) in zip(score_batch(run, index), pairs):
            ref = index.get(name_key(scored["name"]), {})
            group = "gas_generator" if ref.get("cid") in GAS_GENERATOR_CIDS else ref.get("group")
            run_rows.append(dict(
                **scored, **{k: meta[k] for k in ("tier", "run_id")},
                extraction_method=span["method"], source_start=span["start"],
                source_end=span["end"], source_sha256=span["sha256"],
                reference_name=ref.get("name"), reference_inchikey=ref.get("inchikey"),
                reference_group=group,
                topic_confirmed=(group == TOPIC_GROUP.get(topic) if scored["identity"] == "match" else None),
            ))
            run_rows[-1]["position"] = span["position"]
        rows.extend(run_rows)
        metrics.append(_run_metrics(meta, requested, pd.DataFrame(run_rows, columns=SCORE_COLUMNS)))
        ledger.append(dict(
            **meta, status=response.get("status"), requested=requested, finish_reason=reason,
            content_chars=recovered.get("raw_chars"), content_sha256=recovered.get("raw_sha256"),
            strict_json=recovered["strict_ok"], strict_count=recovered["strict_count"],
            row_slots=recovered["row_slots"], scored=len(run_rows), partial_count=len(recovered["partial_rows"]),
            skipped_count=len(recovered["skipped_rows"]), duplicate_name_smiles_pairs=recovered["duplicate_pairs"],
            array_closed=recovered["array_closed"], termination=recovered["termination"],
            partial_rows_json=json.dumps(recovered["partial_rows"], ensure_ascii=False),
            skipped_rows_json=json.dumps(recovered["skipped_rows"], ensure_ascii=False),
            text_extras_json=json.dumps(recovered["text_extras"], ensure_ascii=False),
        ))
    result = {
        "rows": pd.DataFrame(rows, columns=SCORE_COLUMNS),
        "metrics": pd.DataFrame(metrics, columns=METRIC_COLUMNS),
        "ledger": pd.DataFrame(ledger, columns=LEDGER_COLUMNS),
    }
    result["rows"]["reference_cid"] = result["rows"]["reference_cid"].astype("Int64")
    result["metrics"]["penam_core_count"] = result["metrics"]["penam_core_count"].astype("Int64")
    for field in ["strict_count", "content_chars"]:
        result["ledger"][field] = result["ledger"][field].astype("Int64")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for name, file_name in [("rows", "scored.csv"), ("metrics", "metrics.csv"), ("ledger", "ledger.csv")]:
        result[name].to_csv(directory / file_name, index=False, encoding="utf-8")
    _tier_totals(result["metrics"], result["rows"]).to_csv(directory / "tier_totals.csv", index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, default=ROOT / "data" / "responses.json")
    parser.add_argument("--reference", type=Path, default=ROOT / "data" / "reference_primary.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    responses = json.loads(args.responses.read_text(encoding="utf-8-sig"))
    reference = json.loads(args.reference.read_text(encoding="utf-8-sig"))
    result = analyze(responses, reference, args.output_dir)
    print(f"Scored {len(result['rows'])} rows across {len(result['ledger'])} planned runs.")
    print(f"CSV output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
