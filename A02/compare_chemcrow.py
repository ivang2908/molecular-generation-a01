"""Reproduce the ChemCrow post-check on A02. No LLM keys or network required."""
import argparse
from collections import Counter
import math
from pathlib import Path

from harness import SIMILARITY, ComparisonAgent, connection, make_prompt
from experiment import evaluate, read_cases, run_series, save_tables

ROOT = Path(__file__).resolve().parent


def experiment():
    cases, _ = read_cases(ROOT)
    with connection(ROOT, backend="fastmcp") as baseline:
        control, control_log = run_series(baseline, ROOT, cases, cached=False)
    with connection(ROOT, backend="chemcrow") as client:
        rows, trace = run_series(client, ROOT, cases, cached=False)
        # Exclude probes from series totals. Check both ordering and salts with dots.
        probes = ComparisonAgent(client, ROOT, cache_skill=True)
        for a, b in [("OCC", "CCO"), ("[Na+].[Cl-]", "[Cl-].[Na+]")]:
            result = probes.run(make_prompt(a, b))
            if result["label"] != "same" or result["tanimoto"] != 1.0:
                raise RuntimeError("SMILES round-trip failed")
        for a, b in [("CCO name", "C"), ("C", "C(C)(C)(C)(C)C")]:
            result = probes.run(make_prompt(a, b))
            if result["label"] != "invalid" or result["tanimoto"] is not None:
                raise RuntimeError("A rejected pair reached the similarity tool")
    def actions(log):
        return [(e["id"], e["tool"], e["field"], e["status"])
                for e in log if e["tool"] != SIMILARITY]
    if actions(trace) != actions(control_log):
        raise RuntimeError("The original comparison sequence changed")
    observations = []
    for case, ref, row in zip(cases, control, rows, strict=True):
        if any(ref[k] != row[k] for k in ("id", "invalid_field", "label", "key_a", "key_b")):
            raise RuntimeError(f"Different baseline for {case['id']}")
        val = row["tanimoto"]
        if row["label"] == "invalid":
            if val is not None:
                raise RuntimeError("Similarity on invalid input")
            heuristic = "invalid"
        else:
            if val is None or not math.isfinite(val) or not 0 <= val <= 1:
                raise RuntimeError("Bad ChemCrow similarity")
            heuristic = "same" if val == 1 else "different"
        observations.append({"id": row["id"], "expected": case["expected"],
                             "fastmcp": ref["label"], "extended": row["label"],
                             "tanimoto": val, "score_rule": heuristic,
                             "calls": row["calls"], "mcp_calls": row["chem_calls"],
                             "invalid_field": row["invalid_field"],
                             "key_a": row["key_a"], "key_b": row["key_b"]})
    metrics = [{"method": method, **evaluate(
        [r["expected"] for r in observations], [r[method] for r in observations])}
        for method in ("fastmcp", "extended", "score_rule")]
    counts = Counter(e["tool"] for e in trace)
    if counts[SIMILARITY] != 20 or len(trace) != 180:
        raise RuntimeError("Unexpected call counts")
    clean = [{k: v for k, v in e.items() if k != "ms"} for e in trace]
    return {"pairs": observations, "metrics": metrics, "trace": clean}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "chemcrow_results")
    args = parser.parse_args()
    tables = experiment()
    save_tables(tables, args.out)
    for r in tables["metrics"]:
        print(r["method"], r["correct"], "/", r["n"], "macro-F1", round(r["macro_f1"], 4))
    print("Disagreements with the T=1 rule:",
          [r["id"] for r in tables["pairs"] if r["extended"] != r["score_rule"]])
