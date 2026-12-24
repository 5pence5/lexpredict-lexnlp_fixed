"""Command line: ``python -m lexnext.review contract.txt``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .api import CHECKS, review
from .report import to_markdown


def main(arguments: list[str] | None = None) -> int:
    """Review one text file. Return 0 when it was read, whatever was found, and 2 if not."""
    parser = argparse.ArgumentParser(
        prog="python -m lexnext.review",
        description="Point out what in a contract is worth a reader's attention.",
        epilog="Checks: " + "; ".join(f"{name}: {what}" for name, what in CHECKS.items()),
    )
    parser.add_argument("contract", type=Path, help="a text file in UTF-8")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument(
        "--skip", action="append", default=[], metavar="CHECK", choices=sorted(CHECKS)
    )
    options = parser.parse_args(arguments)
    try:
        text = options.contract.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        sys.stderr.write(f"Cannot read {options.contract}: {error}\n")
        return 2
    found = review(text, skip=options.skip)
    if options.format == "json":
        output = json.dumps(found.to_dict(), ensure_ascii=False, indent=2) + "\n"
    else:
        output = to_markdown(found, options.contract.name)
    sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
