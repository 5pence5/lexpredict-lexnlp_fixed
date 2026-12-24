"""Command line: ``python -m lexnext.mcp FOLDER [FOLDER ...]``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from lexnext.core.api import default_engine

from .folders import Folders, RefusedError
from .tools import Toolbox


def main(arguments: Sequence[str] | None = None) -> int:
    """Serve contracts to an assistant on standard input and output until it hangs up."""
    parser = argparse.ArgumentParser(
        prog="python -m lexnext.mcp",
        description="Let Claude or another assistant read the contracts in some folders, over MCP. "
        "The assistant's program starts this, so you rarely run it yourself.",
    )
    parser.add_argument("folders", nargs="+", metavar="FOLDER", help="a folder it may read")
    parser.add_argument(
        "--locale",
        help="language and country of the contracts, such as en-GB or en-US. The country settles "
        "whether 3/4/2026 is in March or April. Left out or auto, the language is worked out",
    )
    options = parser.parse_args(arguments)
    try:
        folders = Folders(options.folders)
    except RefusedError as error:
        sys.stderr.write(f"lexnext.mcp: {error}\n")
        return 2
    try:
        from .server import build_server  # noqa: PLC0415 - the only part that needs mcp
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] not in ("mcp", "mcp_types", "pydantic"):
            raise
        sys.stderr.write("lexnext.mcp: install the extra 'mcp' first: lexnext[mcp]\n")
        return 2
    default_engine()  # so that the first question does not wait for it
    locale = None if options.locale in (None, "", "auto") else options.locale
    build_server(Toolbox(folders, locale=locale)).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
