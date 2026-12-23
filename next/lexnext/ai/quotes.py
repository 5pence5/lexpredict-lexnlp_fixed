"""Find a quote in the source, word for word, and see what it leaves out.

A language model's quote is only a claim. It counts when every word is in the
source in the same order. Two differences are allowed because they change no
word: spacing, and the shape of quotation marks, dashes and ligatures. Case,
spelling, punctuation and numbers must match. There is no fuzzy matching.

A quote must also not cut a word or figure: ``5,000`` is not a quote from
``$15,000`` and ``exclusive`` is not a quote from ``non-exclusive``.

Even an exact quote can mislead by what it omits. When the rest of the sentence
holds a word such as "not", "except" or "unless", the quote is widened to the
whole sentence.
"""

from __future__ import annotations

import re
import unicodedata
from array import array
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import Final

from lexnext.core.model import Span

MIN_LETTERS: Final = 2
"""A quote with fewer letters and digits than this proves nothing."""

_INVISIBLE: Final = frozenset("\u00ad\u200b\u200c\u200d\u200e\u200f\u2060\ufeff")
_SAME: Final = {
    **dict.fromkeys("\u2018\u2019\u201a\u201b\u2032\u02bc`\u00b4", "'"),
    **dict.fromkeys("\u201c\u201d\u201e\u201f\u2033\u00ab\u00bb", '"'),
    **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"),
    "\u2026": "...",
}
_HYPHENS: Final = frozenset("-\u2010\u2011\u2212")
_FULLWIDTH_AND_LIGATURES: Final = (("\ufb00", "\ufb06"), ("\uff01", "\uff5e"))


@lru_cache(maxsize=4096)
def _canonical(char: str) -> str:
    """Return what a character is compared as. Whitespace is handled by the caller."""
    if char in _INVISIBLE:
        return ""
    same = _SAME.get(char)
    if same is not None:
        return same
    if any(low <= char <= high for low, high in _FULLWIDTH_AND_LIGATURES):
        return unicodedata.normalize("NFKC", char)
    return unicodedata.normalize("NFD", char)


class Comparable:
    """A text as it is compared, with the source position of every character."""

    __slots__ = ("positions", "text")

    def __init__(self, source: str) -> None:
        pieces: list[str] = []
        positions = array("q")
        after_space = False
        for index, char in enumerate(source):
            if char.isspace():
                if not after_space:
                    pieces.append(" ")
                    positions.append(index)
                after_space = True
                continue
            new = _canonical(char)
            if not new:
                continue
            after_space = False
            if new == "'" and pieces and pieces[-1] == "'" and positions[-1] == index - 1:
                # Two single marks, as in ``this'', stand for one double mark.
                pieces[-1] = '"'
                continue
            for part in new:
                pieces.append(part)
                positions.append(index)
        self.text: Final = "".join(pieces)
        self.positions: Final = positions


def _is_word(char: str) -> bool:
    return char.isalnum() or char == "_" or unicodedata.category(char).startswith("M")


def _skip(text: str, index: int, step: int) -> int:
    """Move over invisible characters."""
    while 0 <= index < len(text) and text[index] in _INVISIBLE:
        index += step
    return index


def _at(text: str, index: int) -> str:
    return text[index] if 0 <= index < len(text) else " "


def cuts_a_word(text: str, start: int, end: int) -> bool:
    """Return whether a span begins or ends inside a word or a figure."""
    first, last = text[start], text[end - 1]
    before = _skip(text, start - 1, -1)
    after = _skip(text, end, 1)
    left, right = _at(text, before), _at(text, after)
    far_left, far_right = _at(text, before - 1), _at(text, after + 1)
    if _is_word(first):
        if _is_word(left):
            return True
        if left in _HYPHENS and (_is_word(far_left) or (first.isdigit() and far_left in " \n\t(")):
            return True
        if left in "'\u2019" and _is_word(far_left):
            return True
    if first.isdigit() and left in ".," and far_left.isdigit():
        return True
    if _is_word(last):
        if _is_word(right):
            return True
        if right in _HYPHENS and _is_word(far_right):
            return True
        if right in "'\u2019" and _is_word(far_right):
            # The possessive of a name still names it. "can" out of "can't" does not count.
            return not (far_right in "sS" and not _is_word(_at(text, after + 2)))
    return last.isdigit() and right in ".," and far_right.isdigit()


@dataclass(frozen=True, slots=True)
class Match:
    """Where a quote was found."""

    span: Span
    exact: bool
    """Whether it matched character for character, or only word for word."""


@dataclass(frozen=True, slots=True)
class Failure:
    """Why a quote was not accepted: ``too_short``, ``not_in_text`` or ``cuts_a_word``."""

    code: str


def _occurrences(needle: str, haystack: str) -> Iterable[int]:
    position = haystack.find(needle)
    while position != -1:
        yield position
        position = haystack.find(needle, position + 1)


class QuoteFinder:
    """Looks up quotes in one text. Build it once and reuse it."""

    __slots__ = ("_comparable", "text")

    def __init__(self, text: str) -> None:
        self.text: Final = text
        self._comparable: Comparable | None = None

    def find(
        self, quote: str, *, within: Iterable[Span] | None = None
    ) -> tuple[Match, ...] | Failure:
        """Return every place where the quote stands, or why there is none.

        ``within`` limits the search to the parts the model was shown. A quote
        must lie inside one of them.
        """
        quote = quote.strip()
        if sum(char.isalnum() for char in quote) < MIN_LETTERS:
            return Failure("too_short")
        allowed = merge_spans(within) if within is not None else (Span(0, len(self.text)),)
        cut = False
        found: dict[Span, bool] = {}
        for candidate in _spellings(quote):
            for start in _occurrences(candidate, self.text):
                span = Span(start, start + len(candidate))
                if not _inside(span, allowed):
                    continue
                if cuts_a_word(self.text, span.start, span.end):
                    cut = True
                else:
                    found.setdefault(span, True)
            for span in self._loose(candidate):
                if span in found or not _inside(span, allowed):
                    continue
                if cuts_a_word(self.text, span.start, span.end):
                    cut = True
                else:
                    found[span] = False
            if found:
                return tuple(Match(span, exact) for span, exact in sorted(found.items()))
        return Failure("cuts_a_word" if cut else "not_in_text")

    def _loose(self, quote: str) -> Iterable[Span]:
        if self._comparable is None:
            self._comparable = Comparable(self.text)
        source = self._comparable
        needle = Comparable(quote).text.strip()
        if not needle:
            return
        for start in _occurrences(needle, source.text):
            end = start + len(needle)
            low, high = source.positions[start], source.positions[end - 1]
            # One source character may give several compared ones. Never stop inside it.
            if start and source.positions[start - 1] == low:
                continue
            if end < len(source.positions) and source.positions[end] == high:
                continue
            high += 1
            if needle[-1] == '"' and self.text[high - 1 : high + 1] in ("''", "``", "\u2019\u2019"):
                high += 1
            while high < len(self.text) and unicodedata.combining(self.text[high]):
                high += 1
            yield Span(low, high)


def _spellings(quote: str) -> Iterable[str]:
    """Yield the quote, then the quote without the marks a model put around it."""
    yield quote
    if len(quote) > 2 and (quote[0], quote[-1]) in {('"', '"'), ("'", "'"), ("\u201c", "\u201d")}:
        inner = quote[1:-1].strip()
        if inner:
            yield inner


def merge_spans(spans: Iterable[Span]) -> tuple[Span, ...]:
    """Sort spans and join those that touch or overlap."""
    merged: list[Span] = []
    for span in sorted(spans):
        if merged and span.start <= merged[-1].end:
            merged[-1] = Span(merged[-1].start, max(merged[-1].end, span.end))
        else:
            merged.append(span)
    return tuple(merged)


def _inside(span: Span, allowed: tuple[Span, ...]) -> bool:
    index = bisect_left(allowed, Span(span.start + 1, span.start + 1)) - 1
    return index >= 0 and allowed[index].contains(span)


# Sentences, only as far as needed to see what a quote leaves out

MAX_SENTENCE: Final = 2000
_BREAK: Final = re.compile(
    r"\n[^\S\n]*\n|(?<=[.?!])[\"'\u201d\u2019)\]]*\s+(?=[\"'\u201c\u2018(\[]*[^\W_])"
)
_ABBREVIATION: Final = re.compile(
    r"(?:^|[\s(\[\"'\u201c])(?:(?:[A-Za-z]\.)+|(?:no|nos|art|arts|sec|secs|sect|cl|para|paras|inc|ltd|"
    r"co|corp|llc|plc|bros|dept|div|v|vs|mr|mrs|ms|dr|prof|st|jr|sr|approx|est|incl|"
    r"e\.g|i\.e|etc|cf|viz|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|u\.s|u\.k)\.)$",
    re.IGNORECASE,
)
_CUES: Final = re.compile(
    r"\b(?:not|no|never|nor|neither|none|without|except|excepting|excluding|exclude[sd]?|unless|"
    r"until|provided|however|notwithstanding|subject\s+to|other\s+than|save\s+(?:for|that|as)|"
    r"if|only|cannot|but)\b|n['\u2019]t\b",
    re.IGNORECASE,
)
_FOLLOW_ON: Final = re.compile(
    r"[\s\"'\u201c(]*(?:notwithstanding|however|provided|except|unless|but|the\s+foregoing|"
    r"this\s+(?:section|clause|paragraph|provision|limitation)\s+(?:shall|does|will)\s+not)\b",
    re.IGNORECASE,
)


def _breaks(text: str, low: int, high: int) -> Iterable[tuple[int, int]]:
    for match in _BREAK.finditer(text, low, high):
        if ("\n\n" not in match.group() and "\n" not in match.group().strip(" \t")) or not re.search(r"\n[^\S\n]*\n", match.group()):
            head = text[max(low, match.start() - 12) : match.start()]
            if _ABBREVIATION.search(head):
                continue
        yield match.start(), match.end()


def sentence_around(text: str, span: Span) -> Span:
    """Return the sentences a span touches, at most ``MAX_SENTENCE`` either side.

    A following sentence that takes something back ("However, ...") is included.
    """
    low = max(0, span.start - MAX_SENTENCE)
    start = low
    for _, after in _breaks(text, low, min(len(text), span.start + 1)):
        if after <= span.start:
            start = after
    high = min(len(text), span.end + MAX_SENTENCE)
    end = high
    # A break right after the last character of the span also counts.
    for before, after in _breaks(text, max(span.start, span.end - 1), high):
        if before < span.end - 1:
            continue
        end = before
        if not _FOLLOW_ON.match(text, after):
            break
        end = high
    while start < span.start and text[start].isspace():
        start += 1
    end = max(end, span.end)
    while end > span.end and text[end - 1].isspace():
        end -= 1
    return Span(start, end)


def omits_a_condition(text: str, quote: Span, sentence: Span) -> bool:
    """Return whether the rest of the sentence could change what the quote says."""
    return bool(
        _CUES.search(text, sentence.start, quote.start)
        or _CUES.search(text, quote.end, sentence.end)
    )


def near(text: str, span: Span, distance: int = 60) -> Span:
    """Return the span with a little text on both sides, inside its paragraph, cut at spaces."""
    start = max(0, span.start - distance)
    end = min(len(text), span.end + distance)
    if start:
        while start < span.start and not text[start].isspace():
            start += 1
    if end < len(text):
        while end > span.end and not text[end - 1].isspace():
            end -= 1
    gap = re.compile(r"\n[^\S\n]*\n")
    for match in gap.finditer(text, start, span.start):
        start = match.end()
    following = gap.search(text, span.end, end)
    if following:
        end = following.start()
    return Span(start, end)
