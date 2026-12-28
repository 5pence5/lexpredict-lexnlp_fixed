"""The command line tool."""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import shutil
import sys
import textwrap
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Final, TextIO

import lexnext
from lexnext._output import check_output, replacing
from lexnext.core.document import Document, line_and_column, line_starts
from lexnext.core.errors import CoreError
from lexnext.core.model import Extraction, Issue
from lexnext.core.result import ExtractionResult
from lexnext.files import UnreadableFileError, _read_text, open_document, readable_suffixes

NAME: Final = "lexnext"
_MANY: Final = 12  # sub-kinds, before ``--list`` puts them together
_COLUMNS: Final = (
    "file",
    "line",
    "column",
    "start",
    "end",
    "kind",
    "text",
    "value",
    "confidence",
    "extractor",
)
_EPILOG: Final = f"""examples:
  {NAME} contract.docx --format summary     a short overview, best to start with
  {NAME} contract.docx                      everything found, as a table
  {NAME} contract.txt --kinds money,date    only some kinds
  {NAME} contracts/ --format csv -o out.csv every readable file in a folder
  cat contract.txt | {NAME} -               read from standard input
  {NAME} --list                             what can be found, and in which languages

exit status: 0 done, 1 some file could not be read or fully processed, 2 wrong arguments
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=NAME,
        description="Find typed facts in contracts, each with its exact position.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("paths", nargs="*", metavar="PATH", help="files, folders, or - for input")
    parser.add_argument(
        "-k", "--kinds", metavar="KINDS", help="comma-separated, such as money,date"
    )
    parser.add_argument(
        "-l", "--locale", help="language, such as en or en-GB (default: worked out from the text)"
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=("table", "summary", "json", "jsonl", "csv"),
        help="output (default: table, or what the ending of --output says)",
    )
    parser.add_argument(
        "--encoding",
        default="utf-8",
        help="how text files were saved, such as cp1252 for old Windows files (default: utf-8)",
    )
    parser.add_argument("-o", "--output", metavar="FILE", help="write here instead of the screen")
    parser.add_argument(
        "-c",
        "--min-confidence",
        type=float,
        metavar="P",
        help="leave out results with a lower measured confidence, and those without one",
    )
    parser.add_argument(
        "-w", "--workers", type=int, metavar="N", help="processes (default: one per processor)"
    )
    parser.add_argument(
        "--timeout", type=float, metavar="S", help="give up on a document after S seconds"
    )
    parser.add_argument(
        "--models", metavar="FOLDER", help="also use the small models in this folder"
    )
    parser.add_argument("--list", action="store_true", help="list what can be found, then stop")
    parser.add_argument("--version", action="version", version=f"{NAME} {lexnext.__version__}")
    return parser


def _files(paths: Sequence[str], reporter: _Reporter) -> Iterator[Path]:
    """Expand folders into the readable files inside them, in a fixed order."""
    known = readable_suffixes()
    for name in paths:
        path = Path(name)
        if path.is_dir():
            empty = True
            inside = sorted(p for p in path.rglob("*") if p.suffix.lower() in known and p.is_file())
            # Word leaves lock files such as ~$contract.docx next to open documents.
            for file in inside:
                if not file.name.startswith(("~$", ".")):
                    empty = False
                    yield file
            if empty:
                reporter.problem(name, f"no files to read here ({', '.join(known)})")
        else:
            yield path


class _Reporter:
    """Writes problems to standard error and remembers that there were any."""

    def __init__(self) -> None:
        self.failed = False

    def problem(self, where: str, message: str) -> None:
        self.failed = True
        print(f"{NAME}: {_printable(where)}: {_printable(message)}", file=sys.stderr)

    def issues(self, where: str, issues: Iterable[Issue]) -> None:
        for issue in issues:
            who = f" [{issue.extractor_id}]" if issue.extractor_id else ""
            self.problem(where, f"{issue.message}{who}")


def _documents(
    paths: Sequence[str], encoding: str, reporter: _Reporter, output: Path | None
) -> Iterator[Document]:
    if list(paths) == ["-"]:
        try:
            yield Document(_read_text(sys.stdin.buffer.read, "standard input", encoding), "-")
        except UnreadableFileError as error:
            reporter.problem("-", str(error))
        return
    for path in _files(paths, reporter):
        if output is not None:
            check_output(output, (path,))
        try:
            yield open_document(path, encoding=encoding)
        except OSError as error:
            reporter.problem(str(path), error.strerror or type(error).__name__)
        except (ValueError, ImportError) as error:  # the second: a package for PDF files
            reporter.problem(str(path), str(error))


def _show_value(result: ExtractionResult, e: Extraction[object]) -> str:
    """Return a value in one short line."""
    data = result.codec.encode(e.value)
    if not isinstance(data, dict):
        return ""
    return _flat({k: v for k, v in data.items() if k != "type"})


def _flat(data: Any) -> str:
    if isinstance(data, dict):
        shown = {
            k: v
            for k, v in data.items()
            if k != "type" and v is not False and v not in (None, [], "")
        }
        if len(shown) == 1:
            return _flat(next(iter(shown.values())))
        return " ".join(f"{k}={_flat(v)}" for k, v in shown.items())
    if isinstance(data, list):
        return "[" + ", ".join(_flat(item) for item in data) + "]"
    return str(data)


def _rows(result: ExtractionResult) -> Iterator[dict[str, str | int | float | None]]:
    starts = line_starts(result.document.text)
    for e in result:
        line, column = line_and_column(starts, e.start)
        yield {
            "file": result.document.source_id or "",
            "line": line,
            "column": column,
            "start": e.start,
            "end": e.end,
            "kind": e.kind,
            "text": " ".join(e.text.split()),
            "value": _show_value(result, e),
            "confidence": e.confidence,
            "extractor": e.provenance.extractor_id,
        }


def _printable(text: str) -> str:
    """Replace control characters, so that a document cannot steer the terminal."""
    return "".join(c if c.isprintable() else "\ufffd" for c in text)


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[: max(0, width - 1)] + "…"


def _write_table(result: ExtractionResult, out: TextIO, *, heading: bool) -> None:
    rows = list(_rows(result))
    if heading:
        out.write(f"{_printable(result.document.source_id or '')}\n")
    if not rows:
        out.write("  nothing found\n")
        return
    places = [f"{row['line']}:{row['column']}" for row in rows]
    place = max(map(len, places))
    kind = max(len(str(row["kind"])) for row in rows)
    left = max(40, shutil.get_terminal_size((120, 24)).columns - place - kind - 8)
    for where, row in zip(places, rows, strict=True):
        text = _clip(_printable(str(row["text"])), left // 2)
        value = _clip(_printable(str(row["value"])), left - left // 2)
        out.write(
            f"  {where:>{place}}  {row['kind']!s:<{kind}}  {text:<{left // 2}}  {value}".rstrip()
        )
        out.write("\n")


_FORMULA: Final = re.compile(
    # Many European computers split a CSV at ";", also inside our quotes, so a formula can start
    # in the middle of a cell too.
    r"((?:^|[;|\t\r\n\v\f\x85\u2028\u2029])[\s\"\u200b\ufeff]*)(?=[=+\-@\uff1d\uff0b\uff0d\uff20])"
)


def _safe_cell(value: object) -> object:
    """Stop spreadsheets from running text that looks like a formula."""
    if not isinstance(value, str):
        return value
    value = _FORMULA.sub(r"\1'", value)
    return f"'{value}" if value.startswith(("\t", "\r")) else value


class _Writer:
    """Writes results one by one, so that large batches need little memory."""

    def __init__(self, style: str, out: TextIO, *, several: bool) -> None:
        self.style = style
        self.out = out
        self.several = several
        self.count = 0
        self.width = max(60, shutil.get_terminal_size((120, 24)).columns)
        self.table = csv.DictWriter(out, _COLUMNS, lineterminator="\n")

    def add(self, result: ExtractionResult) -> None:
        if self.style == "jsonl":
            self.out.write(result.to_json() + "\n")
        elif self.style == "json":
            self.out.write("[\n" if self.several and not self.count else "")
            self.out.write(",\n" if self.count else "")
            self.out.write(result.to_json(indent=2))
        elif self.style == "csv":
            if not self.count:
                self.table.writeheader()
            for row in _rows(result):
                self.table.writerow({k: _safe_cell(v) for k, v in row.items()})
        elif self.style == "summary":
            self.out.write("\n\n" if self.count else "")
            if self.several:
                name = _printable(result.document.source_id or "")
                self.out.write(f"{name}\n{'=' * len(name)}\n\n")
            self.out.write(lexnext.summarize(result).to_text(width=self.width) + "\n")
        else:
            self.out.write("\n" if self.count else "")
            _write_table(result, self.out, heading=self.several)
        self.count += 1

    def finish(self) -> None:
        if self.style == "json":
            closing = "\n" if self.count else ""
            if self.several:
                closing = "\n]\n" if self.count else "[]\n"
            self.out.write(closing)
        elif self.style == "csv" and not self.count:
            self.table.writeheader()


def _list(out: TextIO) -> None:
    items = lexnext.supported()
    many = {
        group
        for group, count in Counter(i.kind.split(".")[0] for i in items if "." in i.kind).items()
        if count > _MANY
    }
    for item in items:
        if item.kind.split(".")[0] not in many or "." not in item.kind:
            what = f"{item.kind} (link)" if item.is_relation else item.kind
            out.write(f"{what:<32} {', '.join(item.locales)}\n")
            continue
        group = item.kind.split(".")[0]
        # Each type of clause is a kind of its own. A line each would bury the rest.
        many_kinds = [i for i in items if i.kind.startswith(group + ".")]
        if item is many_kinds[0]:
            names = ", ".join(i.kind.split(".", 1)[1] for i in many_kinds if not i.is_relation)
            locales = sorted({locale for i in many_kinds for locale in i.locales})
            out.write(f"{group + '.<type>':<32} {', '.join(locales)}\n")
            out.write(textwrap.fill(names, 96, initial_indent="    ", subsequent_indent="    "))
            out.write("\n")


class _NothingReadError(Exception):
    """No file could be opened. Keep the previous report and the per-file exit status."""


def _run(args: argparse.Namespace, out: TextIO) -> int:
    reporter = _Reporter()
    several = len(args.paths) > 1 or any(Path(p).is_dir() for p in args.paths)
    options: dict[str, Any] = {"locale": args.locale, "on_error": "collect"}
    if args.kinds:
        options["kinds"] = [kind.strip() for kind in args.kinds.split(",") if kind.strip()]
    if args.min_confidence is not None:
        options |= {"min_confidence": args.min_confidence, "on_uncalibrated": "drop"}
    writer = _Writer(args.format, out, several=several)
    output = Path(args.output) if args.output else None
    documents = _documents(args.paths, args.encoding, reporter, output)
    if args.workers is not None and args.workers < 1:
        raise ValueError("workers must be at least 1")
    workers = args.workers if several else 1
    if args.models is not None:
        from lexnext.with_models import engine_with_models, models_in  # noqa: PLC0415

        # Fails here, before any work, when the folder holds no model.
        names = ", ".join(models_in(args.models))
        engine_with_models(args.models)
        print(f"{NAME}: with the models {names}", file=sys.stderr)
        options["engine_factory"] = partial(engine_with_models, args.models)
    for result in lexnext.extract_many(documents, workers=workers, timeout=args.timeout, **options):
        where = result.document.source_id or "-"
        reporter.issues(where, result.document.issues)
        reporter.issues(where, result.issues)
        writer.add(result)
    if output is not None and not writer.count and reporter.failed:
        raise _NothingReadError
    writer.finish()
    return 1 if reporter.failed else 0


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command and return its exit status."""
    parser = _parser()
    args = parser.parse_args(arguments)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        if args.list:
            _list(sys.stdout)
            return 0
        if not args.paths:
            parser.error("give at least one file or folder, or - for standard input")
        if args.format == "summary" and args.kinds:
            parser.error("a summary needs every kind; leave --kinds out")
        if args.format is None:
            ending = Path(args.output or "").suffix.lower().removeprefix(".")
            args.format = ending if ending in {"csv", "json", "jsonl"} else "table"
        if args.output is None:
            return _run(args, sys.stdout)
        # Excel shows "£" in a CSV file as "Â£" unless the file starts with this mark.
        encoding = "utf-8-sig" if args.format == "csv" else "utf-8"
        with (
            replacing(Path(args.output)) as stream,
            io.TextIOWrapper(stream, encoding=encoding, newline="") as out,
        ):
            return _run(args, out)
    except _NothingReadError:
        return 1
    except BrokenPipeError:
        # The reader, such as ``head``, has seen enough.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except KeyboardInterrupt:
        return 130
    except (CoreError, ValueError, OSError) as error:
        print(f"{NAME}: {_printable(str(error))}", file=sys.stderr)
        return 2


__all__ = ["main"]
