"""LangChain LCEL over the A02 harness. One MCP client processes one pair at a time."""
import json
from pathlib import Path
from threading import Lock

from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langsmith import tracing_context
from pydantic import ConfigDict, create_model

from harness import ComparisonAgent, PIPES, SIMILARITY, ToolFailure, connection, make_prompt


def mcp_to_langchain(spec, client):
    """Convert one local MCP tools/list item to a callable, typed StructuredTool.

    A02 supports only its fixed, flat schemas of required strings. Fail closed
    on incompatible server changes rather than silently dropping constraints.
    """
    name = spec["name"]
    if name == SIMILARITY and client.backend == "chemcrow":
        fields = ("a", "b")
    elif name in PIPES:
        fields = (PIPES[name],)
    else:
        raise ToolFailure("unknown_tool")
    expected = {"type": "object", "required": list(fields),
                "properties": {k: {"type": "string"} for k in fields}}
    schema = spec.get("inputSchema")
    if schema not in (expected, {**expected, "additionalProperties": False}):
        raise ToolFailure("unexpected_tool_schema")
    args = create_model(name + "_arguments", __config__=ConfigDict(extra="forbid", strict=True),
                        **{k: (str, ...) for k in schema["required"]})

    def dispatch(**kwargs):
        if name == SIMILARITY:
            return client.similarity(kwargs["a"], kwargs["b"])
        return client.call(name, kwargs[PIPES[name]])

    return StructuredTool.from_function(func=dispatch, name=name,
                                        description=spec["description"], args_schema=args)


class LangChainTools:
    """One conversion per MCP session. The JSON export contains no user data."""

    def __init__(self, client):
        self.backend = client.backend

        self.tools = {s["name"]: mcp_to_langchain(s, client) for s in client.tool_specs}
        # Chat Completions tools format. Export only, no request to a provider.
        self.schemas = [convert_to_openai_tool(t, strict=True) for t in self.tools.values()]

    def call(self, name, value):
        if name not in PIPES:
            raise ToolFailure("unknown_tool")
        return self.tools[name].invoke({PIPES[name]: value})

    def similarity(self, a, b):
        if SIMILARITY not in self.tools:
            raise ToolFailure("similarity_not_enabled")
        return self.tools[SIMILARITY].invoke({"a": a, "b": b})


def validate_pair(pair: dict) -> str:
    """Do not pass expected labels, IDs or arbitrary tool names to the agent."""
    if not isinstance(pair, dict) or set(pair) != {"a", "b"}:
        raise ValueError("expected_two_fields")
    if any(not isinstance(s, str) for s in pair.values()):
        raise ValueError("expected_strings")
    return make_prompt(pair["a"], pair["b"])


def validate_answer(row: dict) -> dict:
    """Require the label and trace to agree with the chemical evidence."""
    if row["invalid_field"]:
        if (row["label"] != "invalid" or row.get("tanimoto") is not None
                or row["events"][-1]["status"] != "invalid_smiles"
                or row["events"][-1]["field"] != row["invalid_field"]):
            raise ToolFailure("inconsistent_rejection")
    else:
        if not (row["key_a"] and row["key_b"]):
            raise ToolFailure("missing_key")
        label = "same" if row["key_a"] == row["key_b"] else "different"
        if row["label"] != label:
            raise ToolFailure("label_mismatch")
        if "tanimoto" in row and (row["events"][-1]["tool"] != SIMILARITY
                                  or not 0 <= row["tanimoto"] <= 1):
            raise ToolFailure("inconsistent_similarity")
    return row


def build_chain(client, base: Path):
    """Build the LCEL sequence. Keep it inside the lifetime of connection()."""
    adapter = LangChainTools(client)
    agent = ComparisonAgent(adapter, base)
    lock = Lock()

    def compare(prompt: str) -> dict:
        # Serialize requests if a caller uses chain.batch() on a single stdio client.
        with lock:
            return {**agent.run(prompt), "tool_schemas": adapter.schemas}

    return (RunnableLambda(validate_pair) | RunnableLambda(compare)
            | RunnableLambda(validate_answer))


def run_benchmark(base, out):
    """Compare LangChain to the direct harness on the same live server."""
    from experiment import read_cases, evaluate, save_tables

    cases, _ = read_cases(base)
    rows, trace = [], []
    schemas = None
    with tracing_context(enabled=False), connection(base, backend="chemcrow") as client:
        direct = ComparisonAgent(client, base)
        chain = build_chain(client, base)
        for case in cases:
            inputs = {k: case[k] for k in ("a", "b")}
            ref = direct.run(make_prompt(**inputs))
            result = chain.invoke(inputs)
            schemas = result["tool_schemas"]
            fields = ("label", "invalid_field", "key_a", "key_b", "tanimoto", "calls")
            if any(ref[k] != result[k] for k in fields):
                raise RuntimeError(f"Different answer on {case['id']}")
            def actions(record):
                return [{k: v for k, v in e.items() if k != "ms"} for e in record["events"]]
            if actions(ref) != actions(result):
                raise RuntimeError(f"Different tools on {case['id']}")
            rows.append({"id": case["id"], "expected": case["expected"],
                         "direct": ref["label"], **{k: result[k] for k in fields}})
            trace.extend({"id": case["id"], **e} for e in actions(result))
    metrics = evaluate([r["expected"] for r in rows], [r["label"] for r in rows])
    if len(trace) != 180 or metrics["correct"] != 30:
        raise RuntimeError("Unexpected A02 totals")
    save_tables({"pairs": rows, "trace": trace, "metrics": [{"method": "langchain", **metrics}]}, out)
    (out / "tools.json").write_text(json.dumps(schemas, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    print("LangChain vs direct: 30 identical answers and 180 identical actions.")
    print("Correct:", metrics["correct"], "Macro-F1:", metrics["macro_f1"])


if __name__ == "__main__":
    import argparse
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=project / "langchain_results")
    run_benchmark(project, parser.parse_args().out)
