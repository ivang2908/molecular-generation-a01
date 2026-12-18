"""Third A02 backend. The two InChI tools are registered by the shared FastMCP app."""
import math

from fastmcp.exceptions import ToolError
from rdkit import rdBase

from chemcrow_tanimoto import tanimoto
from fastmcp_inchi_server import mcp
from mcp_inchi_server import MAX_SMILES


@mcp.tool(output_schema=None)
def chemcrow_similarity(a: str, b: str) -> str:
    """Morgan/Tanimoto similarity from ChemCrow for two valid, separate SMILES."""
    for s in (a, b):
        if not (0 < len(s) <= MAX_SMILES and s.isascii()) or any(c.isspace() for c in s):
            raise ToolError("invalid_smiles")
    # Avoid logging invalid user strings or RDKit's legacy fingerprint API warnings.
    with rdBase.BlockLogs():
        score = tanimoto(a, b)
    if isinstance(score, str):
        raise ToolError("invalid_smiles")
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ToolError("invalid_score")
    return str(score)


if __name__ == "__main__":
    mcp.run(transport="stdio", show_banner=False, log_level="CRITICAL")
