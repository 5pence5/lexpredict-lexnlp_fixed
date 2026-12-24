# SPDX-License-Identifier: MIT
"""Many contracts in, one spreadsheet and one calendar out.

Example:
    >>> from datetime import date
    >>> from lexnext.portfolio import calendar_file, events, read_contracts, to_workbook
    >>> if __name__ == "__main__":  # doctest: +SKIP
    ...     found = read_contracts(["contracts/"], journal="contracts.progress.jsonl")
    ...     Path("contracts.xlsx").write_bytes(to_workbook(found, date.today()))
"""

from .cells import COLUMNS, Cell, Column, Finding, KeyDate, Row, Source, row_from_json, row_to_json
from .files import Listed, Listing, list_contracts
from .journal import Journal, NotAJournalError
from .reading import KINDS, read_row
from .report import to_csv, to_workbook
from .running import Portfolio, Progress, read_contracts, read_file
from .schedule import Event, calendar_file, events

__all__ = [
    "COLUMNS",
    "KINDS",
    "Cell",
    "Column",
    "Event",
    "Finding",
    "Journal",
    "KeyDate",
    "Listed",
    "Listing",
    "NotAJournalError",
    "Portfolio",
    "Progress",
    "Row",
    "Source",
    "calendar_file",
    "events",
    "list_contracts",
    "read_contracts",
    "read_file",
    "read_row",
    "row_from_json",
    "row_to_json",
    "to_csv",
    "to_workbook",
]
