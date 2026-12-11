"""Run the same twelve comparisons against ProxyAPI with a supplied key."""
import json
import os
from getpass import getpass
from pathlib import Path

from src.api import collect_api


ROOT = Path(__file__).resolve().parent


def main():
    protocol = json.loads((ROOT / "data/protocol.json").read_text(encoding="utf-8"))
    plan = {vendor: [model] for vendor, model in protocol["models"].items()}
    folder = ROOT / "local_runs"
    cache = folder / "responses"

    def get_key():
        return os.getenv("PROXYAPI_API_KEY") or getpass("Ключ ProxyAPI: ")

    runs, issues = collect_api(plan, protocol["prompts"], cache, get_key)
    results = {(r["vendor"], r["topic"]): r for r in runs}
    problems = {(r["vendor"], r["topic"]): r for r in issues}
    snapshot = []
    for vendor, models in plan.items():
        for topic in protocol["prompts"]:
            run = results.get((vendor, topic))
            issue = problems.get((vendor, topic), {})
            item = run or issue
            snapshot.append({
                "vendor": vendor, "topic": topic, "model": models[0],
                "content": item.get("raw_text"), "finish_reason": item.get("finish_reason"),
                "status": "reply" if item.get("raw_text") is not None else issue.get("status", "no_reply"),
                "requested": protocol["number_requested"],
            })
            print(f"{vendor:6}  {topic:5}  {len(run['records']) if run else issue.get('status')}")
    path = folder / "snapshot.json"
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Получено полных списков: {len(runs)} из {len(snapshot)}. Снимок запуска: {path.name}")


if __name__ == "__main__":
    main()
