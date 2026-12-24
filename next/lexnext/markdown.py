"""Puts words of a contract into Markdown as plain words.

A contract may hold anything, also ``[Sign here](http://...)`` or HTML. Whatever writes Markdown
passes contract words, clause names and file names through one of these functions, and its own
words not. A bare web address stays as it is, so some programs still make a link of it. Such a
link leads where it says.
"""

from __future__ import annotations

import re
from typing import Final

__all__ = ["plain", "plain_lines"]

_SPECIAL: Final = re.compile(r"([\\`*_{}\[\]>|~]|&(?=#?\w+;))")
_LINE_START: Final = re.compile(r"(?m)^([^\S\n]*)([#+=-])")
_NUMBER: Final = re.compile(r"(?m)^([^\S\n]*\d+)([.)])(?=\s)")
_INDENT: Final = re.compile(r"(?m)^[^\S\n]{4,}")


def _escape(text: str) -> str:
    # Not every program knows "\<", but all know "&lt;".
    return _SPECIAL.sub(r"\\\1", text).replace("<", "&lt;")


def plain(text: str) -> str:
    """Return the text on one line, to stand inside a line of Markdown."""
    return _escape(" ".join(text.split())).replace("#", "\\#")


def plain_lines(text: str) -> str:
    """Return the text with its own lines, none of which is a heading, a list or code."""
    text = _LINE_START.sub(r"\1\\\2", _escape(text.replace("\r\n", "\n").replace("\r", "\n")))
    text = _NUMBER.sub(r"\1\\\2", text)
    return _INDENT.sub("   ", text)  # four spaces would make it code
