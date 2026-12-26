"""Command line: ``python -m lexnext.compare old.docx new.docx --format html``."""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

from lexnext import open_document
from lexnext._output import check_output, write_whole
from lexnext.ai.errors import AIError
from lexnext.ai.ollama import Ollama
from lexnext.compare.api import compare
from lexnext.compare.report import to_html, to_markdown
from lexnext.compare.second_look import SecondLook


def main(arguments: list[str] | None = None) -> int:
    """Compare two files. Return 1 when a change of substance was found, else 0."""
    parser = argparse.ArgumentParser(
        prog="python -m lexnext.compare", description="Compare two contract versions by meaning."
    )
    parser.add_argument("old", type=Path, help="a Word, PDF or text file")
    parser.add_argument("new", type=Path, help="the later version")
    parser.add_argument("--format", choices=("markdown", "json", "html"), default="markdown")
    parser.add_argument(
        "--template", action="store_true", default=None, help="the first file has blanks to fill in"
    )
    parser.add_argument("--party", help="put what is worse for this party first, such as Supplier")
    parser.add_argument(
        "--second-look",
        metavar="MODEL",
        help="have this Ollama model on this machine read each change again and explain it",
    )
    parser.add_argument(
        "-o", "--output", type=Path, metavar="FILE", help="write here instead of the screen"
    )
    options = parser.parse_args(arguments)
    if options.output:
        try:
            check_output(options.output, (options.old, options.new))
        except (ValueError, OSError) as error:
            sys.stderr.write(f"Cannot write {options.output}: {error}\n")
            return 2
    texts = []
    for path in (options.old, options.new):
        try:
            texts.append(open_document(path))
        except (OSError, ValueError, ImportError) as error:
            sys.stderr.write(f"Cannot read {path}: {error}\n")
            return 2
    look = SecondLook(Ollama(options.second_look)) if options.second_look else None
    try:
        result = compare(*texts, template=options.template, second_look=look)
    except AIError as error:
        sys.stderr.write(f"The second look failed: {error}\n")
        return 2
    if options.format == "json":
        output = json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n"
    elif options.format == "html":
        output = to_html(result, f"{options.old.name} and {options.new.name}", options.party)
    else:
        output = to_markdown(result, options.party)
    if options.output:
        try:
            write_whole(options.output, output.encode("utf-8"))
        except OSError as error:
            sys.stderr.write(f"Cannot write {options.output}: {error}\n")
            return 2
    else:
        if isinstance(sys.stdout, io.TextIOWrapper):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stdout.write(output)
    return 1 if result.substantive else 0


if __name__ == "__main__":
    raise SystemExit(main())
