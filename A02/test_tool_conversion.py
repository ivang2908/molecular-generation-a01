"""Exercise the actual A02 MCP catalogs, local LangChain calls and JSON exports."""
import unittest
from pathlib import Path

from langsmith import tracing_context
from pydantic import ValidationError

from harness import ToolFailure, connection
from langchain_pipeline import LangChainTools, build_chain, mcp_to_langchain

BASE = Path(__file__).resolve().parent


class ConversionTests(unittest.TestCase):
    def test_servers(self):
        for backend in ("manual", "fastmcp", "chemcrow"):
            with self.subTest(backend=backend), tracing_context(enabled=False), \
                    connection(BASE, backend=backend) as client:
                tools = LangChainTools(client)
                expected_count = 3 if backend == "chemcrow" else 2
                self.assertEqual(len(tools.schemas), expected_count)
                for source, output in zip(client.tool_specs, tools.schemas, strict=True):
                    self.assertEqual(output["type"], "function")
                    func = output["function"]
                    self.assertIs(func["strict"], True)
                    self.assertEqual(func["name"], source["name"])
                    self.assertEqual(func["description"], source["description"])
                    self.assertEqual(func["parameters"],
                                     {**source["inputSchema"], "additionalProperties": False})
                # A wrong argument must fail locally before tools/call.
                seq = client.sequence
                for bad in ({}, {"smiles": 123}, {"smiles": "CCO", "extra": "x"}):
                    with self.assertRaises(ValidationError):
                        tools.tools["smiles_to_inchi"].invoke(bad)
                spec = client.tool_specs[0]
                for change in ({"inputSchema": {}}, {"name": "unknown"}):
                    with self.assertRaises(ToolFailure):
                        mcp_to_langchain({**spec, **change}, client)
                chain = build_chain(client, BASE)
                with self.assertRaises(ValueError):
                    chain.invoke({"a": "CCO", "b": "OCC", "expected": "same"})
                self.assertEqual(client.sequence, seq)
                self.assertEqual(chain.invoke({"a": "CCO", "b": "OCC"})["label"], "same")
                self.assertEqual(chain.invoke({"a": "CCO", "b": "C1CC"})["label"], "invalid")


if __name__ == "__main__":
    unittest.main()
