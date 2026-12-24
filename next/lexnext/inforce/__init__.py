# SPDX-License-Identifier: MIT
r"""The wording of a contract that is in force on a date, after its amendments.

Example:
    >>> from lexnext.inforce import read_history
    >>> history = read_history(
    ...     "SUPPLY AGREEMENT\n\n1. Price. The price is $5 per crate.\n\n2. Term. Two years.",
    ...     [
    ...         "AMENDMENT NO. 1 TO SUPPLY AGREEMENT\n\nThis Amendment No. 1 is effective as of "
    ...         "May 1, 2024.\n\n1. Section 1 of the Agreement is hereby amended by replacing "
    ...         '"$5" with "$6".\n'
    ...     ],
    ... )
    >>> history.on("2024-04-30").clause("1")
    '1. Price. The price is $5 per crate.'
    >>> history.on("2024-05-01").clause("1")
    '1. Price. The price is $6 per crate.'
"""

from .history import (
    AppliedChange,
    ClauseVersion,
    History,
    OpenPoint,
    Quote,
    Version,
    read_history,
)
from .marked import Marked, Run, mark
from .render import clause_to_markdown, to_html, to_markdown
from .word import to_docx

__all__ = [
    "AppliedChange",
    "ClauseVersion",
    "History",
    "Marked",
    "OpenPoint",
    "Quote",
    "Run",
    "Version",
    "clause_to_markdown",
    "mark",
    "read_history",
    "to_docx",
    "to_html",
    "to_markdown",
]
