# SPDX-License-Identifier: MIT
"""Command line: ``python -m lexnext.inforce contract.docx amendment-1.docx --on 2026-01-01``."""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import io
import json
import sys
from pathlib import Path

from lexnext._output import check_output, write_whole
from lexnext.core.errors import CoreError

from .history import History, Version, read_history
from .render import clause_to_markdown, to_html, to_markdown
from .word import to_docx

_FORMATS = ("markdown", "html", "json", "text", "docx")


def _date(value: str) -> datetime.date:
    try:
        return datetime.date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a date like 2026-01-31") from None


def _named_date(value: str) -> tuple[str, datetime.date]:
    name, _, date = value.rpartition("=")
    if not name:
        raise argparse.ArgumentTypeError(f"{value!r} is not like amendment-1.docx=2026-01-31")
    return Path(name).name, _date(date)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lexnext.inforce",
        description="Show the wording of a contract that is in force after its amendments.",
        epilog="Exit status: 0, 1 when a person has to settle something, 2 when it failed.",
    )
    parser.add_argument("contract", type=Path, help="the contract as signed")
    parser.add_argument("amendments", type=Path, nargs="+", help="its amendments, oldest first")
    parser.add_argument(
        "--on", type=_date, metavar="DATE", help="as of this day, including for a clause history"
    )
    parser.add_argument("--clause", metavar="NUMBER", help="only this clause, over time")
    parser.add_argument(
        "--date",
        type=_named_date,
        action="append",
        default=[],
        metavar="FILE=DATE",
        help="the date an amendment takes effect, if the file does not say it",
    )
    parser.add_argument("--format", choices=_FORMATS, help="markdown unless -o says otherwise")
    parser.add_argument("-o", "--output", type=Path, help="write to this file")
    return parser


def _format(options: argparse.Namespace) -> str:
    if options.format:
        return str(options.format)
    ending = options.output.suffix.lower() if options.output else ""
    return {".html": "html", ".htm": "html", ".json": "json", ".txt": "text", ".docx": "docx"}.get(
        ending, "markdown"
    )


def _shown(version: Version, history: History, how: str) -> str | bytes:
    if how == "docx":
        return to_docx(version)
    if how == "html":
        return to_html(version, history)
    if how == "json":
        return json.dumps(version.to_dict(), ensure_ascii=False, indent=2) + "\n"
    return version.text if how == "text" else to_markdown(version)


def main(arguments: list[str] | None = None) -> int:
    """Run the command and return its exit status."""
    parser = _parser()
    options = parser.parse_args(arguments)
    if len(dict(options.date)) != len(set(options.date)):
        parser.error("two different --date values for the same amendment")
    how = _format(options)
    if how == "docx" and options.output is None:
        parser.error("a Word file needs -o FILE")
    if options.clause and how not in {"markdown", "json"}:
        parser.error("--clause gives markdown or json")
    try:
        if options.output:
            check_output(options.output, (options.contract, *options.amendments))
        history = read_history(options.contract, options.amendments, dates=dict(options.date))
        if options.clause:
            versions = history.clause(options.clause, through=options.on)
            sys.stderr.writelines(f"{w}\n" for w in history.warnings)
            shown: str | bytes = (
                json.dumps([dataclasses.asdict(v) for v in versions], ensure_ascii=False, indent=2)
                if how == "json"
                else clause_to_markdown(options.clause, versions)
            )
            unsettled = any(v.doubts for v in versions)
        else:
            version = history.on(options.on)
            shown = _shown(version, history, how)
            unsettled = bool(version.unclear)
            if how == "text":
                sys.stderr.writelines(f"{w}\n" for w in version.warnings)
                sys.stderr.writelines(
                    f"Not carried out: {p.amendment}: {p.reason}\n" for p in version.unclear
                )
        if isinstance(shown, bytes):
            write_whole(options.output, shown)
        elif options.output:
            write_whole(options.output, shown.encode("utf-8"))
        else:
            if isinstance(sys.stdout, io.TextIOWrapper):  # line endings stay those of the contract
                sys.stdout.reconfigure(encoding="utf-8", errors="replace", newline="")
            sys.stdout.write(shown)
    except (OSError, CoreError, ValueError) as error:
        sys.stderr.write(f"{error}\n")
        return 2
    return 1 if unsettled else 0


if __name__ == "__main__":
    raise SystemExit(main())
