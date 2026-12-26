# SPDX-License-Identifier: MIT
"""Command line: ``python -m lexnext.portfolio contracts/ -o contracts.xlsx``."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Final

from lexnext.core.errors import CoreError

from .cells import Row
from .journal import write_whole
from .report import free_name, to_csv, to_workbook
from .running import Portfolio, Progress, read_contracts
from .schedule import calendar_file, events

_EPILOG: Final = """examples:
  python -m lexnext.portfolio contracts/                     writes contracts.xlsx and contracts.ics
  python -m lexnext.portfolio contracts/ -o deals.xlsx       another name
  python -m lexnext.portfolio contracts/ -l en-GB            03/04/2026 is 3 April

Run the same command again to go on after a stop, or to add new contracts. Finished ones are
remembered in a file ending in .progress.jsonl next to the workbook. That file and the workbook
hold passages of the contracts, so keep them where the contracts may be kept.

exit status: 0 done, 1 some file was not read, 2 wrong arguments, 130 stopped with Ctrl-C
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lexnext.portfolio",
        description="Read folders of contracts into one spreadsheet and one calendar file.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("paths", nargs="+", metavar="PATH", help="folders or files")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("contracts.xlsx"),
        metavar="FILE",
        help="the spreadsheet: .xlsx or .csv (default: contracts.xlsx)",
    )
    parser.add_argument("-l", "--locale", default="en", help="en, or with a country, as in en-GB")
    parser.add_argument("-w", "--workers", type=int, metavar="N", help="processes to use")
    parser.add_argument(
        "--timeout", type=float, default=900, metavar="S", help="most seconds for one file"
    )
    parser.add_argument(
        "--remind",
        type=_days,
        default=(30, 7),
        metavar="DAYS",
        help="days before a date to be reminded, such as 30,7",
    )
    parser.add_argument(
        "--today",
        type=date.fromisoformat,
        default=None,
        metavar="DATE",
        help="count from this day, such as 2026-12-24",
    )
    parser.add_argument("--no-review", action="store_true", help="do not look for risks and gaps")
    parser.add_argument("--no-calendar", action="store_true", help="write no calendar file")
    parser.add_argument(
        "--no-progress-file",
        action="store_true",
        help="remember nothing, so a stopped run starts over",
    )
    return parser


def _days(text: str) -> tuple[int, ...]:
    days = tuple(int(part) for part in text.split(",") if part.strip())
    if any(day < 0 for day in days):
        raise ValueError(text)
    return days


class _Show:
    """Says on standard error how far the run is, and names files that were not read."""

    def __init__(self) -> None:
        self._last = 0.0
        self._live = sys.stderr.isatty()

    def __call__(self, progress: Progress) -> None:
        if progress.row.status == "failed":
            self._say(f"not read: {_line(progress.row)}")
        now = time.monotonic()
        if self._live and (now - self._last > 0.2 or progress.done == progress.total):
            self._last = now
            sys.stderr.write(f"\r{progress.done} of {progress.total} files")
            sys.stderr.flush()

    def _say(self, text: str) -> None:
        sys.stderr.write(f"\r{text}\n" if self._live else f"{text}\n")

    def end(self) -> None:
        if self._live:
            sys.stderr.write("\n")


def _line(row: Row) -> str:
    """Return a name and a problem without characters that could steer the terminal."""
    text = f"{row.file}: {'; '.join(row.problems[:1])}"
    return "".join(char if char.isprintable() else "?" for char in text)


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command and return its exit status."""
    parser = _parser()
    options = parser.parse_args(arguments)
    output: Path = options.output
    if output.suffix.lower() not in (".xlsx", ".csv"):
        parser.error("the output must end in .xlsx or .csv")
    if not output.parent.is_dir():
        parser.error(f"there is no folder {output.parent}")
    today = options.today or date.today()
    journal = None if options.no_progress_file else output.with_suffix(".progress.jsonl")
    show = _Show()
    try:
        found = read_contracts(
            options.paths,
            locale=options.locale,
            workers=options.workers,
            timeout=options.timeout,
            journal=journal,
            review=not options.no_review,
            on_progress=show,
        )
        show.end()
        written = _write(found, options.paths, output, today)
        if not options.no_calendar:
            calendar = free_name(output.with_suffix(".ics"))
            write_whole(
                calendar, calendar_file(events(found.rows, today), today, remind=options.remind)
            )
            written.append(calendar)
    except KeyboardInterrupt:
        again = "" if journal is None else " Run the same command again to go on."
        sys.stderr.write(f"\nStopped.{again}\n")
        return 130
    except (CoreError, ValueError, OSError) as error:
        sys.stderr.write(f"\n{error}\n")
        return 2
    sys.stdout.write(_summary(found, written))
    failed = any(row.status == "failed" for row in found.rows)
    return 1 if failed or found.listing.closed else 0


def _write(found: Portfolio, paths: Sequence[str], output: Path, today: date) -> list[Path]:
    target = free_name(output)
    if output.suffix.lower() == ".csv":
        data = to_csv(found)
    else:
        folder = Path(paths[0]) if len(paths) == 1 and Path(paths[0]).is_dir() else None
        data = to_workbook(found, today, folder=folder, beside=output.parent)
    try:
        write_whole(target, data)
    except PermissionError as error:
        raise ValueError(
            f"{target} cannot be written. Close it if it is open, and run the same command again"
        ) from error
    return [target]


def _summary(found: Portfolio, written: Sequence[Path]) -> str:
    rows = found.rows
    failed = sum(row.status == "failed" for row in rows)
    partly = sum(row.status == "partly" for row in rows)
    checks = sum(row.to_check for row in rows)
    copies = sum(row.same_as is not None for row in rows)
    before = len(rows) - failed - copies - found.read_now
    told = f"{len(rows) - failed} of {len(rows)} files read"
    lines = [f"{told}, {before} of them in an earlier run" if before > 0 else told]
    if copies:
        lines.append(f"{copies} exactly the same as another file")
    if partly:
        lines.append(f"{partly} read only in part: see the page Problems")
    if failed:
        lines.append(f"{failed} not read: see the page Problems")
    lines.append(f"{checks} values to check")
    if any(row.findings is not None for row in rows):
        single = [row for row in rows if row.same_as is None]
        points = sum(finding.sure for row in single for finding in row.findings or ())
        lines.append(f"{points} risks and gaps worth a look")
    lines += [f"wrote {path}" for path in written]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
