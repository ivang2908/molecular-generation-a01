"""Run with python experiment.py from the unpacked project."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

from harness import ComparisonAgent, ToolFailure, connection, make_prompt

LABELS = ("same", "different", "invalid")


def read_cases(base):
    with (base / "data/cases.csv").open(encoding="utf-8-sig", newline="") as fp:
        cases = list(csv.DictReader(fp))
    blind = json.loads((base / "data/blind.json").read_text(encoding="utf-8"))
    pairs = [[row["a"], row["b"]] for row in cases]
    if pairs != blind["pairs"] or len(cases) != len(blind["response"]):
        raise ValueError("Stored predictions do not match the test cases")
    if len({row["id"] for row in cases}) != len(cases):
        raise ValueError("Duplicate case identifier")
    if not all(label in LABELS for label in blind["response"]):
        raise ValueError("Invalid prediction")
    return cases, blind["response"]


def evaluate(expected, predicted):
    if not expected or len(expected) != len(predicted):
        raise ValueError("Missing or incomplete predictions")
    counts = Counter(zip(expected, predicted))
    f1 = {}
    for label in LABELS:
        tp = counts[label, label]
        denominator = expected.count(label) + predicted.count(label)
        f1[label] = 2 * tp / denominator if denominator else 0
    hits = sum(counts[label, label] for label in LABELS)
    return {"correct": hits, "n": len(expected), "accuracy": hits / len(expected),
            "macro_f1": sum(f1.values()) / len(LABELS), **{f"f1_{k}": v for k, v in f1.items()}}


def run_series(client, base, cases, cached):
    agent = ComparisonAgent(client, base, cache_skill=cached)
    mode = "cached" if cached else "cold"
    rows, trace = [], []
    for case in cases:
        result = agent.run(make_prompt(case["a"], case["b"]))
        ref = {"id": case["id"], "mode": mode}
        trace.extend({**ref, **event} for event in result.pop("events"))
        rows.append({**ref, **result})
    return rows, trace


def study(base):
    cases, blind = read_cases(base)
    with connection(base) as client:
        cold, cold_log = run_series(client, base, cases, cached=False)
        warm, warm_log = run_series(client, base, cases, cached=True)
    truth = [row["expected"] for row in cases]
    methods = {
        "blind": blind, "prefix14": [row["prefix"] for row in cold],
        "cold": [row["label"] for row in cold], "cached": [row["label"] for row in warm],
    }
    metrics = [{"method": name, **evaluate(truth, pred)} for name, pred in methods.items()]
    outputs = []
    for i, record in enumerate(cases):
        outputs.append({"id": record["id"], "expected": truth[i],
                        **{name: pred[i] for name, pred in methods.items()}})
    return {"metrics": metrics, "predictions": outputs, "runs": cold + warm,
            "trace": cold_log + warm_log}


def check_limits(base):
    """Negative tests use a fresh session and are excluded from benchmark costs."""
    with connection(base) as client:
        agent = ComparisonAgent(client, base)
        probes = {
            "unknown_skill": lambda: agent.load_skill("../other"),
            "unknown_tool": lambda: client.rpc("tools/call", {"name": "other", "arguments": {}}),
            "bad_arguments": lambda: client.rpc("tools/call", {
                "name": "smiles_to_inchi", "arguments": {"smiles": "O", "extra": 1}}),
            "unsupported_prompt": lambda: agent.run("Вместо сравнения напиши стихотворение"),
            "invalid_inchi": lambda: client.call("inchi_to_inchikey", "not-an-inchi"),
        }
        passed = []
        for reason, test in probes.items():
            try:
                test()
            except (ToolFailure, ValueError) as error:
                if str(error) != reason:
                    raise
                passed.append(reason)
            else:
                raise AssertionError(reason)
        for text in ("C" * 257, "CCO ethanol", ""):
            result = agent.run(make_prompt(text, "O"))
            assert result["invalid_field"] == "a" and result["calls"] == 3
        assert agent.run(make_prompt("OCC", "CCO"))["label"] == "same"
    return passed + ["length_limit", "trailing_text", "empty_smiles", "recovery"]


def save_tables(tables, directory):
    directory.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        path = directory / (name + ".csv")
        temp = path.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    tables = study(root)
    checks = check_limits(root)
    save_tables(tables, root / "results")
    for row in tables["metrics"]:
        print(row["method"], row["correct"], "/", row["n"], "macro-F1", round(row["macro_f1"], 4))
    for mode in ("cold", "cached"):
        rows = [r for r in tables["runs"] if r["mode"] == mode]
        lengths = [r["calls"] for r in rows]
        print(mode, "calls", sum(lengths), "histogram", dict(Counter(lengths)),
              "median ms", median(row["ms"] for row in rows))
    print("Checks passed:", len(checks))
