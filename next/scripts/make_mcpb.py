"""Makes the file that installs the contract server in Claude Desktop with a double click.

Usage: uv run python scripts/make_mcpb.py [OUTPUT]

The file is an MCP bundle (https://github.com/modelcontextprotocol/mcpb): this package, the list of
exact versions it needs, and a manifest. Claude Desktop runs it with uv, which fetches Python and
those versions on first use. Nothing is published.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from lexnext.mcp import Folders, Toolbox
from lexnext.mcp.server import NAME, build_server

ROOT = Path(__file__).resolve().parents[1]
FILES = ("LICENSE", "README.md", "pyproject.toml", "uv.lock")
ENTRY = "lexnext/mcp/__main__.py"
UNUSED = ROOT / "lexnext" / "search" / "model"  # 27 MB, and the server searches without it
FIXED_TIME = (2026, 1, 1, 0, 0, 0)  # so that the same code gives the same file


def _tools() -> list[dict[str, str]]:
    with tempfile.TemporaryDirectory() as folder:
        listed = asyncio.run(build_server(Toolbox(Folders([folder]))).list_tools())
    return [{"name": t.name, "description": (t.description or "").split("\n")[0]} for t in listed]


def manifest() -> dict[str, Any]:
    """Return what Claude Desktop needs to know."""
    return {
        "manifest_version": "0.4",
        "name": NAME,
        "display_name": "Contracts on this computer",
        "version": "3.0.0-dev.0",
        "description": "Lets Claude read the contracts in folders you choose, with exact quotes.",
        "long_description": (
            "Finds parties, dates, money, duties, deadlines and defined terms in Word, PDF, HTML "
            "and text contracts, compares versions, and points out risks and gaps. It only reads, "
            "only in the folders you choose, and connects to nothing itself. What Claude asks "
            "for from a contract does become part of your conversation with Claude."
        ),
        "author": {"name": "The authors of the package"},
        "license": "MIT",
        "server": {
            "type": "uv",
            "entry_point": ENTRY,
            "mcp_config": {
                "command": "uv",
                "args": [
                    "run",
                    "--directory",
                    "${__dirname}",
                    "--frozen",
                    "--no-dev",
                    "--extra=mcp",
                    "--extra=pdf",
                    "python",
                    "-m",
                    "lexnext.mcp",
                    "--locale=${user_config.locale}",
                    "${user_config.folders}",
                ],
            },
        },
        "tools": _tools(),
        "user_config": {
            "folders": {
                "type": "directory",
                "title": "Contract folders",
                "description": "Claude can read the contracts in these folders, and nothing else.",
                "multiple": True,
                "required": True,
            },
            "locale": {
                "type": "string",
                "title": "Language and country",
                "description": "Such as en-GB or en-US, which settles whether 3/4/2026 is in "
                "April or March. auto works out the language from each contract.",
                "default": "auto",
                "required": False,
            },
        },
        "compatibility": {
            "platforms": ["darwin", "win32", "linux"],
            "runtimes": {"python": ">=3.13"},
        },
    }


def make(output: Path) -> None:
    """Write the bundle."""
    package = (p for p in (ROOT / "lexnext").rglob("*") if p.is_file())
    files = sorted(p for p in package if "__pycache__" not in p.parts and UNUSED not in p.parents)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:

        def add(name: str, data: bytes) -> None:
            bundle.writestr(zipfile.ZipInfo(name, FIXED_TIME), data, zipfile.ZIP_DEFLATED)

        add("manifest.json", json.dumps(manifest(), indent=2, ensure_ascii=False).encode())
        for path in (*(ROOT / name for name in FILES), *files):
            add(path.relative_to(ROOT).as_posix(), path.read_bytes())


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else f"{NAME}.mcpb")
    make(target)
    print(f"{target}: {target.stat().st_size / 1e6:.1f} MB")
