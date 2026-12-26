"""Check literal quotes, show omissions, and keep positions in the original document."""

from __future__ import annotations

import re
from array import array
from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Final

from lexnext import Span
from lexnext.ai.quotes import condition_words, cuts_a_word, omits_a_condition, sentence_around
from lexnext.extractors.money.analysis import amounts

from .folders import RefusedError
from .show import Item, cut, lean, one_line, visible

if TYPE_CHECKING:
    from .contracts import Contract

_QUOTE_MARKS: Final = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}
)
_MOST_PIECES: Final = 10
_LONGEST_PASSAGE: Final = 3_000
_LONGEST_UNNUMBERED: Final = 500
_FIGURE_WINDOW: Final = 256
_CELL_LEFT: Final = re.compile(r"(^|[\t|\r\n])[^\S\t\r\n]*(\()[^\S\t\r\n]*\Z")
_CELL_RIGHT: Final = re.compile(r"[^\S\t\r\n]{0,64}(\))[^\S\t\r\n]{0,64}([\t|\r\n]|\Z)")
_SIGN_WORD: Final = re.compile(r"\b(?:negative|minus)[^\S\r\n]*\Z", re.IGNORECASE)
_GAP: Final = re.compile(r"\[?(?:\.\.\.|\u2026)\]?")
_SPACE: Final = re.compile(r"\s+")
_APART: Final = (
    "These pieces are not one passage. Joined, they may say what the contract does not. "
    "Quote them apart, each with its own clause."
)


class QuoteText:
    """Normalize spacing once and record only the places where positions change."""

    def __init__(self, contract: Contract) -> None:
        self._source = contract.text
        self._starts = array("I")
        self._skipped = array("I", [0])
        self._gaps = sorted(
            mark.start for mark in contract.document.annotations if mark.kind == "reading.gap"
        )
        text = visible(contract.text).translate(_QUOTE_MARKS)
        self.text = _SPACE.sub(" ", text)
        if len(text) != len(self.text):
            skipped = 0
            for match in re.finditer(r"\s{2,}", text):
                self._starts.append(match.start() + 1 - skipped)
                skipped += len(match[0]) - 1
                self._skipped.append(skipped)

    def _original(self, offset: int) -> int:
        return offset + self._skipped[bisect_right(self._starts, offset)]

    def span(self, start: int, length: int) -> Span:
        """Return the extent of a piece without leading or trailing spaces."""
        return Span(self._original(start), self._original(start + length - 1) + 1)

    def crosses_gap(self, start: int, end: int) -> bool:
        """Return whether a quote would cross a missing page."""
        i = bisect_right(self._gaps, start)
        return i < len(self._gaps) and self._gaps[i] < end

    def _whole(self, start: int, end: int) -> bool:
        """Check word and figure boundaries only on consecutive pages."""
        if not self._gaps:
            return not cuts_a_word(self._source, start, end)
        i = bisect_right(self._gaps, start)
        left = self._gaps[i - 1] if i else 0
        right = self._gaps[i] if i < len(self._gaps) else len(self._source)
        if end > right:
            return False
        left = max(left, start - _FIGURE_WINDOW)
        right = min(right, end + _FIGURE_WINDOW)
        return not cuts_a_word(self._source[left:right], start - left, end - left)

    def occurrences(self, piece: str) -> array[int]:
        """Return the starts of whole matches, including overlapping phrases."""
        found = array("I")
        start = self.text.find(piece)
        while start >= 0:
            end = start + len(piece)
            if not (
                (start and piece[0].isalnum() and self.text[start - 1].isalnum())
                or (end < len(self.text) and piece[-1].isalnum() and self.text[end].isalnum())
            ):
                left, right = self._original(start), self._original(end - 1) + 1
                if self._whole(left, right):
                    found.append(start)
            start = self.text.find(piece, start + 1)
        return found


def check_quotes(contract: Contract, quotes: Sequence[str]) -> list[Item]:
    """Return one result per quote. Only the current batch shares match lists."""
    index = contract.quote_text
    cache: dict[str, array[int]] = {}
    answers = []
    for quote in quotes:
        words = one_line(quote)
        shown = cut(words, 200)[0]
        pieces = [p.strip() for p in _GAP.split(words.translate(_QUOTE_MARKS)) if p.strip()]
        if not pieces:
            answers.append({"asked": shown, "found": False})
            continue
        if len(pieces) > _MOST_PIECES:
            raise RefusedError(f'a quote may have at most {_MOST_PIECES} pieces around "..."')
        for part in pieces:
            if part not in cache:
                cache[part] = index.occurrences(part)
        hits = [cache[part] for part in pieces]
        if len(pieces) == 1 and hits[0]:
            span = index.span(hits[0][0], len(pieces[0]))
            where = contract.quote(span.start, span.end)
            answers.append(
                {"asked": shown, "found": True}
                | lean(
                    at=where["at"],
                    clause=where.get("clause"),
                    page=where.get("page"),
                    times=len(hits[0]) if len(hits[0]) > 1 else None,
                )
                | _omissions(contract, [span])
            )
            continue
        if len(pieces) > 1 and all(hits):
            match = _closest(contract, hits, [len(p) for p in pieces])
            if match:
                answers.append({"asked": shown} | _joined(contract, *match))
                continue
        near = contract.search.search(contract.document, quote[:2_000], limit=1)
        answers.append(
            {"asked": shown, "found": False}
            | lean(closest=contract.quote(near[0].span.start, near[0].span.end) if near else None)
        )
    return answers


def _ways(hits: Sequence[Sequence[int]], lengths: Sequence[int]) -> Iterator[list[int]]:
    """Yield the closest ordered continuation for each occurrence of the first piece."""
    for first in hits[0]:
        way = [first]
        for choices, length in zip(hits[1:], lengths[:-1], strict=True):
            index = bisect_left(choices, way[-1] + length)
            if index == len(choices):
                return  # later first pieces leave even less room
            way.append(choices[index])
        yield way


def _closest(
    contract: Contract, hits: Sequence[Sequence[int]], lengths: Sequence[int]
) -> tuple[list[Span], bool] | None:
    """Prefer a single passage, even if many shorter matches cross clause boundaries."""
    best: list[Span] = []
    together = False
    limit = len(contract.text) + 1
    for way in _ways(hits, lengths):
        distance = way[-1] + lengths[-1] - way[0]
        if together and distance >= limit:
            continue
        spans = [contract.quote_text.span(at, size) for at, size in zip(way, lengths, strict=True)]
        close = _one_passage(contract, spans)
        if (close and not together) or (close == together and distance < limit):
            best, together, limit = spans, close, distance
    return (best, together) if best else None


def _one_passage(contract: Contract, spans: Sequence[Span]) -> bool:
    """Whether the pieces stand close together in the same clause and its sub-clauses."""
    start, end = spans[0].start, spans[-1].end
    if end - start > _LONGEST_PASSAGE or contract.quote_text.crosses_gap(start, end):
        return False
    whole = contract.place_of(start, end)
    places = {contract.place_of(s.start, s.end) for s in spans}
    if whole is None:
        return places == {None} and end - start <= _LONGEST_UNNUMBERED
    return whole in places


def _cell_parentheses(text: str, figure: Span) -> Span | None:
    """Recognize a parenthesized cell even without a column heading."""
    left = _CELL_LEFT.search(text, max(0, figure.start - _FIGURE_WINDOW), figure.start)
    right = _CELL_RIGHT.match(text, figure.end)
    if left and right and (left[1] in {"\t", "|"} or right[2] in {"\t", "|"}):
        return Span(left.start(2), right.end(1))
    return None


def _figure_omissions(contract: Contract, spans: Sequence[Span]) -> list[str]:
    """Check the edges of each piece, including the words before an ellipsis."""
    text = contract.text
    rate = sign = parentheses = False
    for span in spans:
        edges = (span.end,) if len(span) <= _FIGURE_WINDOW // 2 else (span.start, span.end)
        for edge in edges:
            base = max(0, edge - _FIGURE_WINDOW)
            for amount in amounts(text[base : edge + _FIGURE_WINDOW]):
                figure = Span(base + amount.start, base + amount.end)
                if not span.overlaps(figure):
                    continue
                if (
                    amount.per
                    and span.end < base + amount.rate_end
                    and not contract.quote_text.crosses_gap(figure.start, base + amount.rate_end)
                ):
                    rate = True
                # A sign can precede words ("negative five hundred dollars") too.
                if figure.start <= span.start and _SIGN_WORD.search(
                    text, max(0, span.start - 64), span.start
                ):
                    sign = True
                cell = (
                    figure
                    if "accounting_parentheses" in amount.issues
                    else _cell_parentheses(text, figure)
                )
                if (
                    cell
                    and not span.contains(cell)
                    and span.overlaps(Span(cell.start + 1, cell.end - 1))
                    and not contract.quote_text.crosses_gap(cell.start, cell.end)
                ):
                    parentheses = True
    warnings = []
    if rate:
        warnings.append("The quote leaves out part of a rate. Check the unit and period.")
    if sign:
        warnings.append("Check the sign of the figure. The quote leaves out 'negative' or 'minus'.")
    if parentheses:
        warnings.append("The quote omits parentheses that may mark a negative figure in a table.")
    return warnings


def _omissions(contract: Contract, spans: Sequence[Span]) -> Item:
    """Warn when a literal quote leaves out a qualification or a negative."""
    outer = Span(spans[0].start, spans[-1].end)
    sentence = sentence_around(contract.text, outer)
    omitted = {
        word for a, b in pairwise(spans) for word in condition_words(contract.text[a.end : b.start])
    }
    warnings = _figure_omissions(contract, spans)
    struck = contract.struck(sentence.start, sentence.end)
    if struck:
        warnings.append("Some words here are struck out. Check which revision applies.")
    if omitted:
        words = ", ".join(sorted(omitted)[:5])
        warnings.append(
            f"The omitted words include {words!r}. Read the full passage before quoting."
        )
    elif omits_a_condition(contract.text, outer, sentence):
        warnings.append(
            "The surrounding sentence may qualify or reverse the quote. Read it in full."
        )
    if not warnings:
        return {}
    return {"warning": " ".join(warnings), "context_at": [sentence.start, sentence.end], **struck}


def _joined(contract: Contract, spans: list[Span], together: bool) -> Item:
    parts = [contract.quote(s.start, s.end) for s in spans]
    between = (contract.text[a.end : b.start] for a, b in pairwise(spans))
    return (
        {"found": True if together else "in pieces"}
        | lean(
            at=[p["at"] for p in parts],
            clause=", ".join(dict.fromkeys(p["clause"] for p in parts if "clause" in p)),
            page=parts[0].get("page"),
            left_out=[cut(one_line(words), 300)[0] for words in between],
        )
        | (_omissions(contract, spans) if together else {"warning": _APART})
    )
