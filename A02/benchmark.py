"""Compare two local A02 stdio servers. No network or model credentials required."""
import argparse
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

from experiment import evaluate, read_cases, run_series, save_tables
from harness import ComparisonAgent, ToolFailure, connection, make_prompt

ROOT = Path(__file__).resolve().parent
BACKENDS = ("manual", "fastmcp")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def verify_inputs(client):
    """Both transports must reject invalid calls. Their error envelopes can differ."""
    wrong = [
        ("other", {}),
        ("smiles_to_inchi", {}),
        ("smiles_to_inchi", {"smiles": 42}),
        ("smiles_to_inchi", {"smiles": "O", "extra": 1}),
        ("inchi_to_inchikey", {"inchi": "not-an-inchi"}),
    ]
    for name, args in wrong:
        try:
            result = client.rpc("tools/call", {"name": name, "arguments": args})
        except ToolFailure as exc:
            if str(exc) not in ("unknown_tool", "bad_arguments"):
                raise
        else:
            require(result.get("isError") is True, f"Accepted malformed call: {name}")
    agent = ComparisonAgent(client, ROOT)
    for value in ("C" * 257, "CCO ethanol", ""):
        row = agent.run(make_prompt(value, "O"))
        require((row["label"], row["invalid_field"], row["calls"]) == ("invalid", "a", 3),
                "A malformed input must trigger early termination")
    require(agent.run(make_prompt("OCC", "CCO"))["label"] == "same", "Recovery failed")


def signature(rows, log):
    """Ignore only timing. Compare labels, keys, invalid field and every action."""
    return tuple({k: v for k, v in row.items() if k != "ms"} for row in rows + log)


def benchmark(rounds=6, batches=3):
    if rounds < 2 or rounds % 2 or batches < 1:
        raise ValueError("Use a positive even number of rounds and at least one batch")
    cases, _ = read_cases(ROOT)
    truth = [c["expected"] for c in cases]
    require(Counter(truth) == {"same": 10, "different": 10, "invalid": 10}, "Dataset changed")
    starts, runs, predictions, summary = [], [], [], []
    reference = None
    for level in range(rounds):
        order = BACKENDS if level % 2 == 0 else BACKENDS[::-1]
        for position, backend in enumerate(order, 1):
            ident = dict(round=level + 1, position=position, backend=backend)
            t = perf_counter()
            with connection(ROOT, backend=backend) as client:
                startup = (perf_counter() - t) * 1000
                expected_name = {"manual": "a02-inchi", "fastmcp": "a02-fastmcp"}[backend]
                require(client.info["name"] == expected_name, "Unexpected server")
                starts.append({**ident, "startup_ms": round(startup, 4)})
                # Each fresh process gets one unmeasured pass through the full set.
                warm_rows, warm_log = run_series(client, ROOT, cases, cached=False)
                if reference is None:
                    reference = signature(warm_rows, warm_log)
                require(signature(warm_rows, warm_log) == reference, "Warm-up mismatch")
                for batch in range(1, batches + 1):
                    t = perf_counter()
                    rows, log = run_series(client, ROOT, cases, cached=False)
                    elapsed = (perf_counter() - t) * 1000
                    require(signature(rows, log) == reference, "Servers disagree")
                    metrics = evaluate(truth, [r["label"] for r in rows])
                    calls = sum(r["chem_calls"] for r in rows)
                    require((metrics["correct"], calls, len(log)) == (30, 100, 160),
                            "Unexpected predictions or call counts")
                    runs.append({**ident, "batch": batch, "series_ms": round(elapsed, 4),
                                 "correct": metrics["correct"], "macro_f1": metrics["macro_f1"],
                                 "mcp_calls": calls, "actions": len(log)})
                    if level == 0 and batch == 1:
                        for c, row in zip(cases, rows):
                            predictions.append({"backend": backend, "id": c["id"],
                                                "expected": c["expected"], **{k: row[k] for k in
                                                ("label", "invalid_field", "key_a", "key_b",
                                                 "calls", "chem_calls")}})
                if level == 0:
                    verify_inputs(client)
            print(f"Round {level+1}/{rounds}  {backend:7s}  startup {startup:8.1f} ms  "
                  f"last series {elapsed:7.1f} ms", flush=True)
    for backend in BACKENDS:
        init = [r["startup_ms"] for r in starts if r["backend"] == backend]
        times = [r["series_ms"] for r in runs if r["backend"] == backend]
        summary.append({"backend": backend, "starts": len(init), "series": len(times),
                        "median_startup_ms": round(median(init), 4),
                        "median_series_ms": round(median(times), 4),
                        "min_series_ms": min(times), "max_series_ms": max(times),
                        "median_series_ms_per_pair": round(median(times)/len(cases), 4),
                        "correct_per_series": 30, "mcp_calls_per_series": 100})
    return {"startup": starts, "series": runs, "predictions": predictions, "summary": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "benchmark_results")
    args = parser.parse_args()
    env = {"python": platform.python_version(), "system": platform.system(),
           **{k: version(k) for k in ("fastmcp", "mcp", "rdkit")}}
    tables = benchmark(args.rounds, args.batches)
    save_tables(tables, args.out)
    (args.out / "environment.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(tables["summary"], indent=2))
