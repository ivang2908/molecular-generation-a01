"""A02. Two RDKit tools adapted from the supplied mcp_inchi_server.py.

A small synchronous MCP stdio server. Only initialize, ping, tools/list,
tools/call and notifications used by this experiment are implemented.
"""
import json
import re
import sys

from rdkit import Chem, rdBase

PROTOCOL = "2025-06-18"
MAX_SMILES = 256
KEY = re.compile(r"[A-Z]{14}-[A-Z]{8}SA-[A-Z]")


def smiles_to_inchi(smiles: str) -> str:
    """SMILES → Standard InChI. Only a single, unnamed SMILES is allowed."""
    if not 0 < len(smiles) <= MAX_SMILES or not smiles.isascii() or any(
        c.isspace() for c in smiles
    ):
        raise ValueError("invalid_smiles")
    options = Chem.SmilesParserParams()
    options.allowCXSMILES = False
    options.parseName = False
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles, options)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError("invalid_smiles")
        inchi = Chem.MolToInchi(mol)
    if not inchi.startswith("InChI=1S/"):
        raise RuntimeError("inchi_unavailable")
    return inchi


def inchi_to_inchikey(inchi: str) -> str:
    """Standard InChI → full Standard InChIKey."""
    if not inchi.startswith("InChI=1S/") or len(inchi) > 8192:
        raise ValueError("invalid_inchi")
    key = Chem.InchiToInchiKey(inchi)
    if not key or not KEY.fullmatch(key):
        raise RuntimeError("key_unavailable")
    return key


TOOLS = {
    "smiles_to_inchi": ("smiles", smiles_to_inchi),
    "inchi_to_inchikey": ("inchi", inchi_to_inchikey),
}


def catalog():
    tools = []
    for name, (field, function) in TOOLS.items():
        tools.append({
            "name": name, "description": function.__doc__,
            "inputSchema": {
                "type": "object", "required": [field],
                "properties": {field: {"type": "string"}},
                "additionalProperties": False,
            },
        })
    return {"tools": tools}


def run_tool(params):
    name = params.get("name")
    args = params.get("arguments")
    if not isinstance(name, str) or name not in TOOLS:
        raise ValueError("unknown_tool")
    field, function = TOOLS[name]
    if not isinstance(args, dict) or set(args) != {field} or not isinstance(args[field], str):
        raise ValueError("bad_arguments")
    try:
        value = function(args[field])
        failed = False
    except ValueError as exc:
        value = str(exc) if str(exc) in {"invalid_smiles", "invalid_inchi"} else "tool_error"
        failed = True
    except Exception:
        value, failed = "tool_error", True
    return {"content": [{"type": "text", "text": value}], "isError": failed}


def serve():
    ready = False
    initialized = False
    for line in sys.stdin.buffer:
        reply = {"jsonrpc": "2.0", "id": None}
        try:
            request = json.loads(line)
            if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
                raise ValueError("invalid_request")
            method = request.get("method")
            if "id" not in request:
                if method == "notifications/initialized" and initialized:
                    ready = True
                continue
            reply["id"] = request["id"]
            if method == "initialize":
                initialized = True
                reply["result"] = {
                    "protocolVersion": PROTOCOL,
                    "serverInfo": {"name": "a02-inchi", "version": "1.0"},
                    "capabilities": {"tools": {"listChanged": False}},
                }
            elif method == "ping":
                reply["result"] = {}
            elif not ready:
                reply["error"] = {"code": -32002, "message": "not_initialized"}
            elif method == "tools/list":
                reply["result"] = catalog()
            elif method == "tools/call":
                params = request.get("params")
                if not isinstance(params, dict):
                    raise ValueError("bad_parameters")
                reply["result"] = run_tool(params)
            else:
                reply["error"] = {"code": -32601, "message": "unknown_method"}
        except (json.JSONDecodeError, UnicodeDecodeError):
            reply["error"] = {"code": -32700, "message": "parse_error"}
        except ValueError as exc:
            code = -32600 if str(exc) == "invalid_request" else -32602
            reply["error"] = {"code": code, "message": str(exc)}
        print(json.dumps(reply, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    serve()
