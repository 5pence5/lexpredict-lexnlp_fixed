# SPDX-License-Identifier: MIT
"""Turns the rows of a portfolio into a workbook or a CSV file."""

from __future__ import annotations

import csv
import io
import os
import re
import zipfile
from collections.abc import Iterator, Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Final

from .cells import COLUMNS, STATES, Cell, Column, Row, Source, State
from .running import Portfolio
from .schedule import Event, events
from .workbook import (
    Item,
    Link,
    Look,
    Sheet,
    clean,
    file_address,
    starts_like_formula,
    write_workbook,
)

_READ: Final = {"read": "yes", "partly": "partly", "failed": "no"}
_LOOKS: Final = {
    "found": Look.PLAIN,
    "check": Look.CHECK,
    "blank": Look.BLANK,
    "none": Look.MISSING,
}


def to_workbook(
    portfolio: Portfolio, today: date, *, folder: Path | None = None, beside: Path | None = None
) -> bytes:
    """Return an .xlsx file with the pages Contracts, Worth a look, Dates, Sources, Problems
    and About.

    Args:
        portfolio: What :func:`read_contracts` returned.
        today: Decides which dates are past.
        folder: The one folder that was read. With ``beside``, file names become links.
        beside: The folder in which the workbook will stand.
    """
    sources, places = _sources(portfolio.rows)
    links = _file_links(portfolio.rows, folder, beside)
    look, first = _worth_a_look(portfolio.rows)
    return write_workbook(
        [
            _contracts(portfolio.rows, places, links, first),
            look,
            _dates(events(portfolio.rows, today), today),
            sources,
            _problems(portfolio),
            _about(portfolio, today),
        ]
    )


def _file_links(rows: Sequence[Row], folder: Path | None, beside: Path | None) -> dict[str, Link]:
    if folder is None or beside is None:
        return {}
    try:
        way = Path(os.path.relpath(folder.resolve(), beside.resolve())).as_posix()
    except ValueError:  # another drive on Windows
        return {}
    return {
        row.file: Link(file_address(f"{way}/{row.file}"), outside=True, tip="Open the contract")
        for row in rows
    }


def _head(*titles: str) -> list[Item]:
    return [Item(title, Look.HEAD) for title in titles]


def _contracts(
    rows: Sequence[Row],
    places: dict[tuple[str, str], int],
    links: dict[str, Link],
    first: dict[str, int],
) -> Sheet:
    sheet = Sheet(
        "Contracts",
        [34, 9, 30, 12, *(column.width for column in COLUMNS)],
        [_head("File", "Read", "To check", _LOOK, *(column.title for column in COLUMNS))],
        frozen=(1, 1),
    )
    for row in rows:
        status = Look.PLAIN if row.status == "read" else Look.CHECK
        opening = [
            Item(row.file, link=links.get(row.file)),
            Item(_READ[row.status], Look.FAILED if row.status == "failed" else status),
            Item(_to_check(row)),
            _count(row, first),
        ]
        if row.status == "failed":
            sheet.rows.append([*opening, *(Item(None, Look.FAILED) for _ in COLUMNS)])
            continue
        cells = (_shown(row, column, places) for column in COLUMNS)
        sheet.rows.append([*opening, *cells])
    return sheet


_LOOK: Final = "Worth a look"
_LOOK_NOTE: Final = (
    "These are words worth reading, not legal advice. The program misses a lot: a contract with "
    "few points here, or none, can still have problems."
)


def _count(row: Row, first: dict[str, int]) -> Item:
    """Return the number of sure points, with a link to them."""
    if row.status == "failed":
        return Item(None, Look.FAILED)
    if row.findings is None:
        return Item("not looked at", Look.MISSING)
    place = first.get(row.same_as or row.file)
    link = Link(f"'{_LOOK}'!A{place}", tip="Risks and gaps in this contract") if place else None
    return Item(sum(finding.sure for finding in row.findings), link=link)


def _worth_a_look(rows: Sequence[Row]) -> tuple[Sheet, dict[str, int]]:
    """Return the page of risks and gaps, and the line on which each contract starts."""
    sheet = Sheet(
        _LOOK,
        [34, 20, 44, 54, 16, 10, 7, 90],
        [
            [Item(_LOOK_NOTE)],
            _head("File", "Group", "What", "Why it may matter", "State", *_PLACE_TITLES),
        ],
        frozen=(2, 0),
        notes=1,
    )
    first: dict[str, int] = {}
    for row in rows:
        if row.same_as is not None:
            continue
        for finding in row.findings or ():
            first.setdefault(row.file, len(sheet.rows) + 1)
            for number, source in enumerate(finding.sources or (None,)):
                state = "sure" if finding.sure else "may be nothing"
                sheet.rows.append(
                    [
                        Item(row.file),
                        Item(finding.group),
                        Item(finding.what if not number else "(the same)"),
                        Item(finding.why if not number else None),
                        Item(state, Look.PLAIN if finding.sure else Look.MISSING),
                        *_place(source)[:3],
                    ]
                )
    return sheet, first


_PLACE_TITLES: Final = ("Clause", "Page", "Words of the contract")


def _to_check(row: Row) -> str:
    """Name what a person should look at, so that the colours are not needed for it."""
    if row.status == "failed":
        return row.problems[0] if row.problems else "not read"
    named = [column.title for column in COLUMNS if row.cell(column.key).state in ("check", "blank")]
    if row.status == "partly":
        named.insert(0, "part of the file was not read")
    return "; ".join(named)


def _shown(row: Row, column: Column, places: dict[tuple[str, str], int]) -> Item:
    cell = row.cell(column.key)
    if cell.state == "none":
        return Item(STATES["none"], Look.MISSING)
    value: str | date | Decimal = cell.shown
    if cell.day:
        value = date.fromisoformat(cell.day)
    elif cell.number:
        value = Decimal(cell.number)
    link = None
    if place := places.get((row.file, column.key)):
        tip = f"Check: {'; '.join(cell.why)}. " if cell.why else ""
        if cell.sources:
            tip += f"\u201c{cell.sources[0].quote}\u201d"
        link = Link(f"Sources!A{place}", tip=tip)
    return Item(value, _LOOKS[cell.state], link)


def _sources(rows: Sequence[Row]) -> tuple[Sheet, dict[tuple[str, str], int]]:
    """Return the page of quotes, and the line on which each value starts there."""
    sheet = Sheet(
        "Sources",
        [34, 24, 34, 12, 36, 10, 7, 90, 10, 10],
        [
            _head(
                *("File", "Question", "Value", "State", "Why to check"),
                *("Clause", "Page", "Words of the contract", "From", "To"),
            )
        ],
    )
    places = {}
    for row in rows:
        for column in COLUMNS:
            cell = row.cell(column.key)
            if cell.state == "none":
                continue
            places[row.file, column.key] = len(sheet.rows) + 1
            for number, source in enumerate(cell.sources or (None,)):
                sheet.rows.append(
                    [
                        Item(row.file),
                        Item(column.title),
                        Item(cell.shown if not number else "(the same)"),
                        Item(STATES[cell.state], _LOOKS[cell.state]),
                        Item("; ".join(cell.why)),
                        *_place(source),
                    ]
                )
    return sheet, places


def _place(source: Source | None) -> list[Item]:
    if source is None:
        return [Item(None)] * 5
    return [
        Item(source.clause),
        Item(source.page),
        Item(source.quote),
        Item(source.start),
        Item(source.end),
    ]


def _dates(found: Sequence[Event], today: date) -> Sheet:
    sheet = Sheet(
        "Dates",
        [14, 12, 34, 44, 12, 44, 10, 7, 80],
        [
            _head(
                *("Day", "Days left", "File", "What", "State", "Why to check"),
                *("Clause", "Page", "Words of the contract"),
            )
        ],
    )
    # What is still to come first, then the past, latest first.
    ahead = [e for e in found if e.day >= today]
    past = [e for e in reversed(found) if e.day < today]
    for event in (*ahead, *past):
        line = len(sheet.rows) + 1
        left = Item((event.day - today).days, formula=f"A{line}-TODAY()")
        if event.day.year < 1901:
            left = Item(None)
        state: State = "found" if event.certain else "check"
        sheet.rows.append(
            [
                Item(event.day),
                left,
                Item(event.file),
                Item(event.what),
                Item(STATES[state], _LOOKS[state]),
                Item("; ".join(event.why)),
                *_place(event.source)[:3],
            ]
        )
    return sheet


def _problems(portfolio: Portfolio) -> Sheet:
    sheet = Sheet("Problems", [44, 12, 100], [_head("File", "Read", "What happened")])
    for closed in portfolio.listing.closed:
        sheet.rows.append([Item(closed), Item("no", Look.FAILED), Item("the folder did not open")])
    order = {"failed": 0, "partly": 1, "read": 2}
    for row in sorted(portfolio.rows, key=lambda r: order[r.status]):
        look = Look.FAILED if row.status == "failed" else Look.PLAIN
        said = list(row.problems)
        if row.same_as is not None:
            said.insert(
                0, f"exactly the same file as {row.same_as}; its dates and risks are listed once"
            )
        sheet.rows += [[Item(row.file), Item(_READ[row.status], look), Item(p)] for p in said]
    for suffix, count in sorted(portfolio.listing.passed_over.items()):
        said_so = f"{count} {'file' if count == 1 else 'files'} with this ending passed over"
        sheet.rows.append([Item(suffix), Item("no"), Item(said_so)])
    return sheet


_ABOUT: Final = (
    "This table was filled in by a program that reads the wording of each contract. It makes "
    "mistakes. It is not legal advice.",
    "Click a value to see the words it comes from. Point at it to see them at once.",
)
_COUNTED: Final = "The number of risks and gaps that the program is fairly sure of."
_MEANINGS: Final = (
    (Look.PLAIN, "Found, and nothing speaks against it. It can still be wrong."),
    (Look.CHECK, "Found, but check it. The page Sources says why."),
    (Look.BLANK, "The contract leaves this blank."),
    (Look.MISSING, "Not found. The contract may still say it: this is no proof that it is silent."),
    (Look.FAILED, "The file was not read. The page Problems says why."),
)


def _about(portfolio: Portfolio, today: date) -> Sheet:
    sheet = Sheet("About", [34, 110], frozen=(0, 0), filtered=False)
    rows = portfolio.rows
    count = {status: sum(row.status == status for row in rows) for status in _READ}
    sheet.rows += [
        [Item("About this workbook", Look.TITLE)],
        *([Item(None), Item(line)] for line in _ABOUT),
        [Item("Made on"), Item(today)],
        [Item("Files"), Item(len(rows))],
        [Item("Read in part"), Item(count["partly"])],
        [Item("Not read"), Item(count["failed"])],
        [Item("What the colours mean", Look.TITLE)],
        *([Item("Example", look), Item(meaning)] for look, meaning in _MEANINGS),
        [Item("What the columns hold", Look.TITLE)],
        *([Item(_LOOK), Item(line)] for line in (_COUNTED, _LOOK_NOTE)),
        *([Item(column.title), Item(column.about)] for column in COLUMNS),
    ]
    return sheet


# -- CSV -----------------------------------------------------------------------------


def to_csv(portfolio: Portfolio) -> bytes:
    """Return one line for each contract, with the quotes in columns of their own.

    Text that a spreadsheet could take for a formula gets an apostrophe in front, also inside
    a cell, where a program that splits at semicolons or tabs would begin a new one.
    """
    out = io.StringIO()
    table = csv.writer(out, lineterminator="\r\n")
    titles = (t for c in COLUMNS for t in (c.title, f"{c.title}: state", f"{c.title}: words"))
    table.writerow(["File", "Read", "To check", _LOOK, *titles, "Problems"])
    for row in portfolio.rows:
        cells = [text for column in COLUMNS for text in _plain(row.cell(column.key))]
        line = [
            row.file,
            _READ[row.status],
            _to_check(row),
            _sure(row),
            *cells,
            "; ".join(row.problems),
        ]
        table.writerow([_harmless(text) for text in line])
    return b"\xef\xbb\xbf" + out.getvalue().encode("utf-8", "replace")


def _sure(row: Row) -> str:
    return " | ".join(f"{f.what} {f.why}" for f in row.findings or () if f.sure)


def _plain(cell: Cell) -> Iterator[str]:
    yield cell.day or cell.number or cell.shown
    yield STATES[cell.state]
    yield " | ".join(source.quote for source in cell.sources)


# Where people write 1,5 for one and a half, spreadsheets split at semicolons, and then a
# cell can begin in the middle of ours.
_LATER_FORMULA: Final = re.compile(
    r"((?:^|[;|\t\r\n\v\f\x85\u2028\u2029])[\s\"\u200b\ufeff]*)(?=[=+\-@%\uff1d\uff0b\uff0d\uff20])"
)


def _harmless(text: str) -> str:
    text = _LATER_FORMULA.sub(r"\1'", clean(text))
    return f"'{text}" if starts_like_formula(text) else text


# -- on disk -------------------------------------------------------------------------


def free_name(path: Path) -> Path:
    """Return ``path``, or a numbered name when it holds something that would be lost.

    A workbook that this package wrote and nobody has saved since may be replaced.
    """
    if not path.exists() or _is_untouched(path):
        return path
    number = 2
    while (other := path.with_name(f"{path.stem} ({number}){path.suffix}")).exists():
        if _is_untouched(other):
            break
        number += 1
    return other


def _is_untouched(path: Path) -> bool:
    """Return whether a workbook is as we wrote it. Excel adds other parts when it saves."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    except (OSError, zipfile.BadZipFile):
        return False
    ours = ["[Content_Types].xml", "_rels/.rels", "xl/workbook.xml", "xl/_rels/workbook.xml.rels"]
    return names[:4] == ours and not any("sharedStrings" in n or "docProps" in n for n in names)


__all__ = ["free_name", "to_csv", "to_workbook"]
