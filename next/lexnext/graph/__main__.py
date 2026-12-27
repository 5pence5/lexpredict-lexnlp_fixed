# SPDX-License-Identifier: MIT
"""Ask questions about the duties in one English contract, locally."""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections.abc import Iterator, Sequence
from dataclasses import fields, is_dataclass
from datetime import date
from pathlib import Path

from lexnext import CoreError, Document, extract, open_document
from lexnext.markdown import plain

from . import Consequence, ask, build_graph, facts_from_result, graph_kinds, to_markdown

_EXAMPLE = (
    'This Agreement is between Orla Limited (the "Buyer") and Pike Limited (the "Seller").\n\n'
    "1. The Buyer shall pay the Seller a fee of $500 within 14 days.\n"
    "2. The Seller must refund the Buyer $25 within 7 days.\n"
    "3. The Buyer shall notify the Seller of a late payment.\n"
    "4. The Buyer must pay all taxes."
)
_QUESTIONS = (
    "How much is the Seller owed by the Buyer?",
    "How much must the Seller pay the Buyer within 7 days?",
    "What must Orla pay the Seller within 10 days?",
)
_CAUTION = "Check each quote in context. An empty result can mean the reader missed a duty."


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lexnext.graph", description=__doc__, epilog=_CAUTION, allow_abbrev=False
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("file", nargs="?", type=Path, help="Text, DOCX, HTML or PDF (pdf extra)")
    source.add_argument("--demo", action="store_true", help="Use a short invented agreement")
    parser.add_argument(
        "-q", "--question", action="append", help="Repeat or give one per input line"
    )
    parser.add_argument(
        "--encoding", default="utf-8", help="Encoding of a text file (default utf-8)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--parties", action="store_true", help="List the party IDs and exit")
    mode.add_argument("--as-party", metavar="ID", help="Which party 'we' or 'I' refers to")
    parser.add_argument(
        "--show-remedies",
        action="store_true",
        help="Include remedies for each matched obligation or prohibition",
    )
    parser.add_argument("--json", action="store_true", help="Write one JSON object per line")
    return parser


def _questions() -> Iterator[str]:
    """Take a batch or a conversation, without saving a history."""
    interactive = sys.stdin.isatty()
    if interactive:
        sys.stderr.write("Enter one question per line. A blank line ends the session.\n")
    for line in sys.stdin:
        if question := line.strip():
            yield question
        elif interactive:
            break


def _encode(value: object) -> object:
    """Include the distinction between stated consequences and passages to check."""
    if is_dataclass(value) and not isinstance(value, type):
        result = {f.name: getattr(value, f.name) for f in fields(value)}
        if isinstance(value, Consequence):
            result["stated"] = value.stated
        return result
    if isinstance(value, frozenset):
        return sorted(value)
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"Unexpected answer type {type(value).__name__}")


def _safe(text: str) -> str:
    """Keep untrusted text from controlling the terminal."""
    return "".join(c if c.isprintable() or c == "\n" else " " for c in text)


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    document = Document(_EXAMPLE) if args.demo else open_document(args.file, encoding=args.encoding)
    if not document.text.strip():
        parser.error("No readable text. For a scanned document, provide OCR text.")
    result = extract(document, locale="en", kinds=graph_kinds(locale="en"))
    issues = tuple(dict.fromkeys((*document.issues, *result.issues)))
    for issue in issues:
        sys.stderr.write(_safe(f"{issue.code} | {issue.message}\n"))

    def emit(text: str, **data: object) -> None:
        if args.json:
            data.update(text_sha256=document.sha256, issues=issues, caution=_CAUTION)
            text = json.dumps(data, default=_encode, allow_nan=False)
        else:
            text = _safe(text)
        sys.stdout.write(text + "\n")
        sys.stdout.flush()

    facts = facts_from_result(result)
    parties = {party.id: party.name for party in facts.parties}
    if args.parties:
        names = "\n".join(f"{key}  {name}" for key, name in parties.items())
        emit(names or "No parties found.", parties=parties)
        return
    if args.as_party is not None and args.as_party not in parties:
        parser.error("Unrecognised party ID. Use --parties on this file to find the ID.")

    graph = build_graph(facts)
    if not args.json:
        sys.stderr.write(_CAUTION + "\n")
    asked = False
    for question in args.question or (_QUESTIONS if args.demo else _questions()):
        asked = True
        answer = ask(graph, question, asked_by=args.as_party, show_remedies=args.show_remedies)
        rendered = "" if args.json else f"\n{plain(question)}\n{to_markdown(answer)}"
        emit(rendered, question=question, answer=answer)
    if not asked and not sys.stdin.isatty():
        parser.error("Supply a question with -q or one line per question on standard input.")


def main(arguments: Sequence[str] | None = None) -> int:
    """Run a local session. A search with no match still produces a valid answer."""
    parser = _parser()
    args = parser.parse_args(arguments)
    if (args.question or args.show_remedies) and args.parties:
        parser.error("Use --parties by itself to look up party IDs.")
    if args.question and any(not q.strip() for q in args.question):
        parser.error("Questions must contain text.")
    try:
        _run(args, parser)
    except (CoreError, OSError, ValueError, ImportError) as error:
        sys.stderr.write(_safe(f"Could not process the request. {error}\n"))
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
