"""Run ChemCrow with one local, fixed-pair comparison tool (Python 3.11).

Use --check to exercise the agent with a scripted chat response. Only --live
permits a model request. The server runs in its own FastMCP environment.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from harness import ComparisonAgent, connection, make_prompt


def _agent_class():
    # ChemCrow 0.3.24 imports its unused literature search unconditionally.
    # https://github.com/ur-whitelab/chemcrow-public/issues/41
    # Skip that entire module, including PaperQA's disk cache initialization.
    # Restore the import table immediately. Only ComparePair is registered.
    name = "chemcrow.tools.search"
    missing = name not in sys.modules
    if missing:
        sys.modules[name] = ModuleType(name)
    try:
        from chemcrow.agents import ChemCrow
    finally:
        if missing:
            del sys.modules[name]
    return ChemCrow


def compare_pair(a: str, b: str, server_python: Path, *, live: bool = False) -> dict:
    ChemCrow = _agent_class()
    from langchain.tools import Tool

    base = Path(__file__).resolve().parent
    result = None

    def compare(token: str) -> str:
        nonlocal result
        if token.strip() != "pair" or result is not None:
            raise ValueError("ComparePair accepts only 'pair' once.")
        with connection(base, backend="chemcrow", python_executable=str(server_python)) as client:
            record = ComparisonAgent(client, base).run(make_prompt(a, b))
        result = {k: record[k] for k in ("label", "invalid_field", "key_a", "key_b", "tanimoto")}
        return json.dumps(result, ensure_ascii=False)

    tool = Tool(
        name="ComparePair",
        func=compare,
        description="Compare the preselected pair of chemical structures. Input must be the word pair.",
        return_direct=True,
    )

    def run(api_key: str | None = None) -> str:
        # Ignore any implicit .env configuration in the caller's directory.
        with patch("chemcrow.agents.chemcrow.load_dotenv", return_value=False):
            agent = ChemCrow(
                tools=[tool], model="gpt-4.1-mini", openai_api_key=api_key,
                temp=0, streaming=False, max_iterations=1, verbose=False,
            )
        agent.agent_executor.verbose = False
        if live:
            chat = agent.agent_executor.agent.llm_chain.llm
            chat.max_retries = 1
            chat.request_timeout = 60
            chat.max_tokens = 128
        return agent.run(
            "Use ComparePair exactly once to check the two structures already "
            "selected locally. Pass only the word pair as the action input."
        )

    if live:
        key = os.getenv("OPENAI_API_KEY") or getpass.getpass("OpenAI API key: ")
        if not key:
            raise ValueError("An API key is required for --live.")
        answer = run(key)
    else:
        from langchain.chat_models.fake import FakeListChatModel

        fake = FakeListChatModel(responses=["Action: ComparePair\nAction Input: pair"])
        with patch("chemcrow.agents.chemcrow._make_llm", return_value=fake):
            answer = run()

    if result is None or answer != json.dumps(result, ensure_ascii=False):
        raise RuntimeError("The agent did not return the local ComparePair result.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="scripted model, no API key")
    mode.add_argument("--live", action="store_true", help="use the paid OpenAI API")
    parser.add_argument("--server-python", type=Path, required=True,
                        help="Python executable in the separate FastMCP environment")
    parser.add_argument("smiles_a")
    parser.add_argument("smiles_b")
    args = parser.parse_args()
    python = args.server_python.expanduser().absolute()
    if not python.is_file():
        parser.error("--server-python must point to a Python executable")
    os.environ.update(LANGCHAIN_TRACING="false", LANGCHAIN_TRACING_V2="false",
                      LANGCHAIN_HANDLER="false", LANGCHAIN_WANDB_TRACING="false")
    data = compare_pair(args.smiles_a, args.smiles_b, python, live=args.live)
    print(json.dumps({"mode": "live" if args.live else "check", **data},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
