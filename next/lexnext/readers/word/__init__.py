"""Reads Word contracts, with the clause numbers that Word computes and does not store."""

from __future__ import annotations

from lexnext.readers.word.errors import WordReadError
from lexnext.readers.word.reader import read_docx

__all__ = ["WordReadError", "read_docx"]
