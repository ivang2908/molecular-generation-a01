"""A02: expose the same RDKit operations via FastMCP 2 over stdio."""
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

import mcp_inchi_server as chemistry

mcp = FastMCP("a02-fastmcp", strict_input_validation=True, mask_error_details=True)


@mcp.tool(output_schema=None)
def smiles_to_inchi(smiles: str) -> str:
    """Convert one unnamed SMILES string to Standard InChI."""
    try:
        return chemistry.smiles_to_inchi(smiles)
    except ValueError as exc:
        if str(exc) != "invalid_smiles":
            raise
        raise ToolError("invalid_smiles") from None


@mcp.tool(output_schema=None)
def inchi_to_inchikey(inchi: str) -> str:
    """Convert Standard InChI to the full Standard InChIKey."""
    try:
        return chemistry.inchi_to_inchikey(inchi)
    except ValueError as exc:
        if str(exc) != "invalid_inchi":
            raise
        raise ToolError("invalid_inchi") from None


if __name__ == "__main__":
    mcp.run(transport="stdio", show_banner=False, log_level="CRITICAL")
