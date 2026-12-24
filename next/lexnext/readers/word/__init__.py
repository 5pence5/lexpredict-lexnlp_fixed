"""Reads Word contracts, with the clause numbers that Word computes and does not store."""

from __future__ import annotations

from lexnext.readers.word.errors import WordReadError
from lexnext.readers.word.reader import Limits, read_docx
from lexnext.readers.word.versions import Same, Versions, read_versions

__all__ = ["Limits", "Same", "Versions", "WordReadError", "read_docx", "read_versions"]
