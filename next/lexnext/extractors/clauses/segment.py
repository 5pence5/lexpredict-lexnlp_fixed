"""Splits plain text into clauses when no reader has found the structure already.

A clause is a numbered provision such as ``12.3 Assignment. ...`` with its
lettered sub-paragraphs, or, where nothing is numbered, a paragraph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

# A number starts a clause at the start of a line, after the end of a sentence,
# or after a wide gap. "Section 4.2" in running text follows an ordinary word.
_NUMBER: Final = re.compile(
    r"""
    (?: ^ | (?<=\n) | (?<=[.;:!?)"\u201d][ ]) | (?<=[ ]{2}) | (?<=\t) )
    (?P<label>
        (?:ARTICLE|Article|SECTION|Section|CLAUSE|Clause|\u00a7)[ ]{0,2}
            (?: [0-9]{1,3}(?:\.[0-9]{1,3}){0,3} | [IVXL]{1,7} )
      | [0-9]{1,3}(?:\.[0-9]{1,3}){1,3}
      | [0-9]{1,2}(?=[.)])
    )
    [.):]{0,2}[ \t]{0,40}\n?[ \t]{0,40}
    (?=["\u201c'(\[]?[A-Z])
    """,
    re.VERBOSE,
)
_BLANK: Final = re.compile(r"\n[ \t]{0,200}\n\s{0,200}")
_NAME: Final = r"[\w'\u2019&/()-]+"
# "Governing Law." may run over a line end. "Governing Law" on its own line may not.
_CLOSED: Final = re.compile(
    r"(?P<caption>[A-Z][\w'\u2019&/-]*"
    rf"(?:(?:[,;]?[ ]{{1,3}}|[,;]?[ ]{{0,3}}\n[ ]{{0,3}}){_NAME}){{0,11}})"
    r"[ ]?(?:[.:](?=\s|$)|[\u2013\u2014-]{1,2}[ ])[ \t]*"
)
_LINE: Final = re.compile(
    rf"(?P<caption>[A-Z][\w'\u2019&/-]*(?:[,;]?[ ]{{1,3}}{_NAME}){{0,11}})"
    r"[ \t]*\n(?P<gap>\s*)(?P<next>\S*)"
)
_SMALL: Final = frozenset(
    [
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "no",
        "not",
        "of",
        "on",
        "or",
        "other",
        "per",
        "the",
        "to",
        "under",
        "upon",
        "with",
        "without",
    ]
)
_NOT_ALONE: Final = _SMALL | frozenset(
    [
        "all",
        "any",
        "both",
        "each",
        "either",
        "if",
        "it",
        "neither",
        "nor",
        "such",
        "that",
        "there",
        "these",
        "they",
        "this",
        "those",
        "we",
        "when",
        "where",
        "which",
        "you",
    ]
)
_ENDS: Final = frozenset('.;:!?)"\u201d')


@dataclass(frozen=True, slots=True)
class Clause:
    """One clause: where it is, and where its own words start."""

    start: int
    end: int
    body: int
    """Where the text after the number and caption starts."""
    label: str | None = None
    caption: str | None = None


def _reads_as_caption(caption: str) -> bool:
    words = re.findall(r"[^\W\d_][\w'\u2019-]*", caption)
    return (
        len(caption) > 1
        and bool(words)
        and words[-1].lower() not in _NOT_ALONE
        and all(w[0].isupper() or w.lower() in _SMALL for w in words)
    )


def find_caption(text: str, start: int, end: int) -> tuple[str | None, int]:
    """Return the caption at a position, if any, and where the text after it starts."""
    stop = min(end, start + 160)
    match = _CLOSED.match(text, start, stop)
    if match is not None and _reads_as_caption(match["caption"]):
        return " ".join(match["caption"].split()), match.end()
    match = _LINE.match(text, start, stop)
    if match is None:
        return None, start
    caption, following = match["caption"], match["next"]
    # A sentence that merely wraps goes on in lower case, or in capitals after capitals.
    wraps = following[:1].islower() or (
        "\n" not in match["gap"]
        and caption.isupper()
        and len(following) > 1
        and following.isupper()
    )
    short = 1 < len(caption.split()) <= 6
    if wraps or not (_reads_as_caption(caption) or (short and following[:1].isupper())):
        return None, start
    if caption.split()[-1].lower() in _NOT_ALONE:
        return None, start
    return " ".join(caption.split()), match.start("next")


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _paragraphs(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split at blank lines, but only after the end of a sentence."""
    pieces: list[tuple[int, int]] = []
    low = start
    for gap in _BLANK.finditer(text, start, end):
        first, last = _trim(text, low, gap.start())
        if first == last:
            low = gap.end()
        elif text[last - 1] in _ENDS or (last - first < 100 and text[first:last].istitle()):
            pieces.append((first, last))
            low = gap.end()
    first, last = _trim(text, low, end)
    if first < last:
        pieces.append((first, last))
    return pieces


def _clause(text: str, start: int, end: int, label: str | None, words: int) -> Clause:
    caption, body = find_caption(text, words, end)
    while body < end and text[body].isspace():
        body += 1
    return Clause(start, end, min(body, end), label, caption)


def split_clauses(text: str) -> list[Clause]:
    """Return the clauses of a text in order. They do not overlap."""
    marks = list(_NUMBER.finditer(text))
    clauses: list[Clause] = []
    numbered = len(marks) >= 3
    first = marks[0].start("label") if numbered else len(text)
    for low, high in _paragraphs(text, 0, first):
        clauses.append(_clause(text, low, high, None, low))
    if not numbered:
        return clauses
    for index, mark in enumerate(marks):
        stop = marks[index + 1].start("label") if index + 1 < len(marks) else len(text)
        start, end = _trim(text, mark.start("label"), stop)
        clauses.append(_clause(text, start, end, mark["label"], min(mark.end(), end)))
    return clauses
