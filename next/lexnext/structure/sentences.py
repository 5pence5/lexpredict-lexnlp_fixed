# ruff: noqa: RUF001
"""Sentences and segments of a contract.

A *segment* is the smallest piece worth reading alone: a sentence, a heading, or
one item of a list. A *sentence* is a whole sentence, so a list stays together
with the words that introduce it: "The Supplier shall: (a) deliver; and (b) invoice."
Neither includes the clause number it starts with.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

from lexnext.core.document import Block, Document
from lexnext.core.model import Span
from lexnext.structure.labels import repeats_a_word
from lexnext.structure.outline import is_one_of, outline

_END: Final = re.compile(
    r"(?<![.?!])(?P<mark>[.?!]++)[\"”’')\]]*(?P<gap>\s+)(?=[\"“‘'(\[]*(?P<next>[^\W_]))", re.UNICODE
)
_CLOSED: Final = re.compile(r"[.?!][\"”’')\]]*$")
_LAST_WORD: Final = re.compile(r"[^\s(\[\"“‘]+$")
_BLANK_LINE: Final = re.compile(r"\n[^\S\n]*(?:\n\s*)+")
# Page numbers and filing notes that land in the middle of a sentence.
_PAGE_FURNITURE: Final = re.compile(
    r"^[ \t\xa0]*(?:(?:Page[ \t]+)?[-–—]?[ \t]?\d{1,3}[ \t]?[-–—]?(?:[ \t]+of[ \t]+\d{1,3})?"
    r"|Source:[ \t][^\n]{3,120}?\d{1,2}/\d{1,2}/\d{4})[ \t\r\xa0]*$",
    re.MULTILINE,
)
_BULLET: Final = re.compile(r"[•●▪◦‣■□*–—-][ \t\xa0]+")
_RUNS_ON: Final = re.compile(
    r"(?:[,(&/]|\b(?:a|an|and|any|as|at|by|for|from|in|into|its|of|on|or|such|than|that|the|their"
    r"|this|to|under|upon|which|with))$",
    re.IGNORECASE,
)

# A full stop after these never ends a sentence.
_NEVER: Final = frozenset(
    [
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "hon",
        "messrs",
        "no",
        "nos",
        "art",
        "arts",
        "sec",
        "secs",
        "para",
        "paras",
        "cl",
        "ch",
        "vol",
        "pp",
        "p",
        "v",
        "vs",
        "e.g",
        "i.e",
        "cf",
        "viz",
        "approx",
        "fig",
        "reg",
        "regs",
        "st",
    ]
)
# A full stop after these ends one only if a word that opens sentences follows.
_SOMETIMES: Final = frozenset(
    [
        "inc",
        "ltd",
        "co",
        "corp",
        "llc",
        "l.l.c",
        "plc",
        "bros",
        "jr",
        "sr",
        "etc",
        "al",
        "a.m",
        "p.m",
        "ph.d",
        "esq",
        "dept",
        "govt",
        "assn",
        "intl",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    ]
)
_OPENERS: Final = frozenset(
    [
        "a",
        "all",
        "an",
        "and",
        "any",
        "as",
        "at",
        "both",
        "but",
        "by",
        "each",
        "either",
        "every",
        "except",
        "for",
        "from",
        "he",
        "however",
        "if",
        "in",
        "it",
        "neither",
        "no",
        "nothing",
        "notwithstanding",
        "on",
        "otherwise",
        "our",
        "she",
        "should",
        "such",
        "subject",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "under",
        "unless",
        "until",
        "upon",
        "we",
        "when",
        "where",
        "whether",
        "you",
        "your",
    ]
)
_OPEN_ENDS: Final = (":", ",", ";", "-", "–", "—")
_WORD: Final = re.compile(r"[^\W\d_]+")


@dataclass(slots=True)
class _Piece:
    start: int
    end: int
    clause: Block | None
    heading: bool = False
    bullet: bool = False


def segments(document: Document) -> tuple[Span, ...]:
    """Return the smallest readable pieces, in order."""
    return tuple(Span(p.start, p.end) for p in _pieces(document))


def sentences(document: Document) -> tuple[Span, ...]:
    """Return the sentences, in order. Lists stay with their introduction."""
    return document.derived("lexnext.sentences", _sentences)


def _pieces(document: Document) -> tuple[_Piece, ...]:
    return document.derived("lexnext.pieces", _cut)


def _cut(document: Document) -> tuple[_Piece, ...]:
    """Cut at every structural edge first, then at line ends and full stops."""
    text = _PAGE_FURNITURE.sub(lambda m: " " * len(m[0]), document.text)
    structured = outline(document)
    edges = {0, len(text)}
    labels: dict[int, int] = {}
    headings: dict[int, int] = {}
    owners: list[Block] = []
    for block in structured.blocks:
        if is_one_of(block.kind, ("clause", "attachment")):
            owners.append(block)
            if block.label and document.text.startswith(block.label.text, block.start):
                labels[block.start] = block.start + len(block.label.text)
        elif block.kind == "heading":
            headings[block.start] = block.end
        edges |= {block.start, block.end}
    owners.sort(key=lambda b: (b.start, -b.end))
    ordered = sorted(edges)
    wrap = _wrap_width(text)
    pieces: list[_Piece] = []
    open_blocks: list[Block] = []
    following = 0
    for start, end in pairwise(ordered):
        while following < len(owners) and owners[following].start <= start:
            open_blocks.append(owners[following])
            following += 1
        while open_blocks and open_blocks[-1].end <= start:
            open_blocks.pop()
        clause = open_blocks[-1] if open_blocks else None
        first = start
        if start in labels:
            first = labels[start]
            while first < end and text[first] in ".):\t \xa0-–—":
                first += 1
        if start in headings and headings[start] == end:
            _add(pieces, text, _Piece(start, end, clause, heading=True))
            continue
        for a, b in _lines(text, first, end, wrap):
            for c, d in _stops(text, a, b):
                _add(pieces, text, _Piece(c, d, clause))
    return tuple(pieces)


def _add(pieces: list[_Piece], text: str, piece: _Piece) -> None:
    start, end = piece.start, piece.end
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if bullet := _BULLET.match(text, start, end):
        start = bullet.end()
        piece.bullet = True
        while start < end and text[start].isspace():
            start += 1
    if any(c.isalnum() for c in text[start:end]):
        piece.start, piece.end = start, end
        pieces.append(piece)


def _wrap_width(text: str) -> int:
    """Return how long the lines are if the text is wrapped, or 0 if each line is a paragraph."""
    lengths = sorted(len(line) for line in text.split("\n") if len(line.strip()) > 20)
    if not lengths:
        return 0
    width = lengths[len(lengths) * 9 // 10]
    return width if width <= 160 else 0


def _lines(text: str, start: int, end: int, wrap: int) -> list[tuple[int, int]]:
    """Cut at line ends that end a paragraph, and not at those that only wrap it."""
    cuts = [start]
    position = text.find("\n", start, end)
    while position != -1:
        blank = _BLANK_LINE.match(text, position, end)
        after = blank.end() if blank else position + 1
        while after < end and text[after] in " \t\r\xa0":
            after += 1
        if after >= end:
            break
        if _ends_paragraph(text, cuts[-1], position, after, blank=bool(blank), wrap=wrap):
            cuts.append(after)
        position = text.find("\n", after, end)
    return [*pairwise([*cuts, end])]


def _ends_paragraph(
    text: str, start: int, position: int, after: int, *, blank: bool, wrap: int
) -> bool:
    if _BULLET.match(text, after):
        return True
    before = text[max(start, position - 40) : position].rstrip()
    if not before:
        return False
    if text[after].islower() or _RUNS_ON.search(before) or repeats_a_word(text, after):
        return False
    if blank or not wrap:
        return True
    line = position - (text.rfind("\n", start, position) + 1 or start)
    # A line that had room for the next word was ended on purpose.
    word = re.match(r"\S+", text[after : after + 40])
    return line + len(word[0] if word else "") + 12 < wrap


def _stops(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Cut after full stops, question marks and exclamation marks that end a sentence."""
    cuts = [start]
    for match in _END.finditer(text, start, end):
        if match["next"].islower():
            continue
        if match["mark"] == "." and not _full_stop(text, cuts[-1], match):
            continue
        cuts.append(match.end())
    return [*pairwise([*cuts, end])]


def _full_stop(text: str, start: int, match: re.Match[str]) -> bool:
    found = _LAST_WORD.search(text, max(start, match.start() - 40), match.start())
    if found is None:
        return True
    last = found[0]
    if last.isdigit() and not text[start : found.start()].strip():
        return False  # "10. Notices"
    low = last.lower()
    if low in _NEVER:
        return False
    if low in _SOMETIMES or re.fullmatch(r"[A-Za-z](?:\.[A-Za-z])*", last):
        word = _WORD.match(text, match.start("next"))
        return word is not None and word[0].lower() in _OPENERS and word[0][0].isupper()
    return True


def _sentences(document: Document) -> tuple[Span, ...]:
    text = document.text
    blocks = {b.id: b for b in outline(document).blocks}
    found: list[Span] = []
    # The list that is being read, if any: where it began and where it must stop.
    until = -1
    bullets = False
    previous: _Piece | None = None
    for piece in _pieces(document):
        joined = False
        if previous is not None and not previous.heading and not piece.heading:
            closed = _CLOSED.search(text, max(previous.start, previous.end - 8), previous.end)
            lower = text[piece.start].islower()
            if _introduces(text, previous, piece, blocks, lower=lower):
                until = max(until, _list_end(piece, blocks))
                bullets = piece.bullet
                joined = True
            elif (piece.start < until and piece.clause is not previous.clause) or (
                bullets and piece.bullet
            ):
                joined = lower or not closed
        if joined:
            found[-1] = Span(found[-1].start, piece.end)
        else:
            until, bullets = -1, False
            found.append(Span(piece.start, piece.end))
        previous = piece
    return tuple(found)


def _list_end(piece: _Piece, blocks: dict[str, Block]) -> int:
    """Return where the list that starts with this item must stop."""
    if piece.clause is None:
        return -1
    parent = piece.clause.parent
    return blocks[parent].end if parent else piece.clause.end


def _introduces(
    text: str, previous: _Piece, piece: _Piece, blocks: dict[str, Block], *, lower: bool
) -> bool:
    """Return whether ``previous`` breaks off and ``piece`` is an item that carries it on."""
    end = text[max(previous.start, previous.end - 40) : previous.end]
    if _CLOSED.search(end):
        return False
    ready = lower or end.endswith(_OPEN_ENDS) or bool(_RUNS_ON.search(end))
    if piece.bullet and not previous.bullet:
        return end.endswith(_OPEN_ENDS)
    clause = piece.clause
    if clause is None or clause is previous.clause or clause.start < previous.end:
        return False
    if clause.label is not None and clause.label.text.startswith("("):
        return ready or "\n" not in text[previous.end : clause.start]
    above = clause.parent
    while above is not None and (previous.clause is None or above != previous.clause.id):
        above = blocks[above].parent
    return ready and above is not None
