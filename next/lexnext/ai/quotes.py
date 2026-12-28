"""Find a quote in the source, word for word, and see what it leaves out.

A language model's quote is only a claim. It counts when every word is in the
source in the same order. Two differences are allowed because they change no
word: spacing, and the shape of quotation marks, dashes and ligatures. Case,
spelling, punctuation and numbers must match. There is no fuzzy matching.

A quote must also not cut a word or figure: ``5,000`` is not a quote from
``$15,000``, ``$5`` is not one from ``$5 million`` and ``exclusive`` is not one
from ``non-exclusive``.

Even an exact quote can mislead by what it omits. When the rest of the sentence
holds a word such as "not", "except" or "unless", the quote is widened to the
whole sentence.

A page break can put a page number, a running header or a ruled line in the
middle of a sentence. A quote may pass over those. It still covers them in the
source, and the match says so.
"""

from __future__ import annotations

import re
import unicodedata
from array import array
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Final

from lexnext.core.model import Span

from . import currency

MIN_LETTERS: Final = 2
"""A quote with fewer letters and digits than this proves nothing."""

_INVISIBLE: Final = frozenset(
    "\u00ad\u034f\u061c\u180e\ufeff"
    + "".join(
        chr(code)
        for low, high in (
            (0x200B, 0x200F),
            (0x202A, 0x202E),
            (0x2060, 0x206F),
            (0xFE00, 0xFE0F),
            (0xE0000, 0xE01EF),
        )
        for code in range(low, high + 1)
    )
)
_DROP_INVISIBLE: Final = dict.fromkeys(map(ord, _INVISIBLE))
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
    """A text as it is compared, with the source position of every character.

    Apart from single spaces for white space, a run of dashes counts as one dash,
    and there is no space after a hyphen that ends a word (a line may break
    there), after a currency sign, or before "%" and ")" (as in tables).
    """

    __slots__ = ("positions", "text")

    def __init__(self, source: str, leave_out: Sequence[Span] = ()) -> None:
        pieces: list[str] = []
        positions = array("q")
        last_dash = -2
        gaps = iter(leave_out)
        gap = next(gaps, None)
        for index, char in enumerate(source):
            if gap is not None and index >= gap.start:
                if index < gap.end:
                    char = " "  # noqa: PLW2901
                else:
                    gap = next(gaps, None)
            if char.isspace():
                if pieces and (pieces[-1] == " " or _binds_right(pieces)):
                    continue
                pieces.append(" ")
                positions.append(index)
                continue
            new = _canonical(char)
            if not new:
                continue
            if new == "'" and pieces and pieces[-1] == "'" and positions[-1] == index - 1:
                # Two single marks, as in ``this'', stand for one double mark.
                pieces[-1] = '"'
                continue
            if new == "-":
                again = last_dash == index - 1
                last_dash = index
                if again:
                    continue
            if new in ("%", ")") and pieces and pieces[-1] == " ":
                pieces.pop()
                positions.pop()
            for part in new:
                pieces.append(part)
                positions.append(index)
        self.text: Final = "".join(pieces)
        self.positions: Final = positions


def _binds_right(pieces: list[str]) -> bool:
    last = pieces[-1]
    if last == "-":
        return len(pieces) > 1 and pieces[-2].isalnum()
    return _is_currency(last)


def _is_currency(char: str) -> bool:
    return char == "$" or (char > "\x7f" and unicodedata.category(char) == "Sc")


def _is_mark(char: str) -> bool:
    """Return whether a character changes the one before it, such as an accent."""
    return char > "\x7f" and unicodedata.category(char).startswith("M")


def _is_word(char: str) -> bool:
    if char.isalnum() or char == "_" or _is_mark(char):
        return True
    # Something that could not be read. It may be a letter.
    return char in "\x00\ufffd" or "\ud800" <= char <= "\udfff"


def _skip(text: str, index: int, step: int) -> int:
    """Move over invisible characters."""
    while 0 <= index < len(text) and text[index] in _INVISIBLE:
        index += step
    return index


def _visible(text: str) -> str:
    return text if text.isascii() else text.translate(_DROP_INVISIBLE)


def _at(text: str, index: int) -> str:
    return text[index] if 0 <= index < len(text) else " "


def _next_two(text: str, index: int, step: int) -> tuple[str, str]:
    """Return the nearest two visible characters in one direction."""
    near_one = _skip(text, index, step)
    return _at(text, near_one), _at(text, _skip(text, near_one + step, step))


def _joined(left: str, mark: str, right: str) -> bool:
    """Return whether a mark holds two characters together in one word or figure."""
    if left.isdigit() and right.isdigit():
        return _canonical(mark) in (".", ",", "/", ":", "-", "'")
    if _is_word(left) and _is_word(right):
        return mark in _HYPHENS or mark == "&" or _canonical(mark) == "'"
    return False


_SCALE: Final = r"(?:hundred|thousand|million|billion|trillion)"
_NUMBER_WORD: Final = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    rf"{_SCALE})"
)
_FRACTION: Final = r"(?:[\u00bc-\u00be\u2150-\u215e]|\d{1,3}/\d{1,3}(?![\d/]))"
_MULTIPLIER: Final = (
    rf"(?:(?:{_SCALE}|mm|mn|bn|percent|per\s?cent|basis\s+points?|bps)\b|[%\u2030]|{_FRACTION})"
)
_SPACE_IN_FIGURE: Final = "[ \u00a0\u2009\u202f]"
_NEARBY: Final = 48
"""How far the checks for a cut figure look."""
_ENDS_IN_NUMBER: Final = re.compile(rf"(?:\d|\b{_NUMBER_WORD})\s*\)?$", re.IGNORECASE)
_NUMBER_GOES_ON: Final = re.compile(
    rf"[\s-]*(?:\(\s*\d[\d.,]*\s*\)\s*)?{_MULTIPLIER}"
    # "$5 to $7 million" says nothing about five dollars.
    rf"|\s*(?:to|or|and|[-\u2010-\u2015])\s*[^\w\s]?\s*\d[\d.,]*\s*{_MULTIPLIER}",
    re.IGNORECASE,
)
_ENDS_IN_NUMBER_WORD: Final = re.compile(rf"\b{_NUMBER_WORD}$", re.IGNORECASE)
_NUMBER_WORD_NEXT: Final = re.compile(rf"[\s-]+{_NUMBER_WORD}\b", re.IGNORECASE)
_AND_NUMBER_NEXT: Final = re.compile(rf"\s+and\s+(?:{_NUMBER_WORD}\b|{_FRACTION})", re.IGNORECASE)
_ENDS_IN_SCALE: Final = re.compile(rf"\b{_SCALE}$", re.IGNORECASE)
_STARTS_WITH_MULTIPLIER: Final = re.compile(_MULTIPLIER, re.IGNORECASE)
_NUMBER_BEFORE: Final = re.compile(rf"(?:\d|\b{_NUMBER_WORD})\s*\)?[\s-]*$", re.IGNORECASE)
_STARTS_WITH_NUMBER_WORD: Final = re.compile(rf"{_NUMBER_WORD}\b", re.IGNORECASE)
_RANGE_BEFORE: Final = re.compile(rf"(?:\d|\b{_NUMBER_WORD})\s+to\s+$", re.IGNORECASE)
_RANGE_NEXT: Final = re.compile(rf"\s+to\s+(?:\d|{_NUMBER_WORD}\b)", re.IGNORECASE)
_ANOTHER_RATE: Final = re.compile(
    r"\s+(?:and|or)\s+\d[\d.,]*\s*(?:[%\u2030]|(?:percent|per\s+cent|basis\s+points?|bps)\b)",
    re.IGNORECASE,
)
_NUMBER_WORD_BEFORE: Final = re.compile(
    rf"\b(?:{_NUMBER_WORD}[\s-]+|{_SCALE}\s+and\s+)$", re.IGNORECASE
)
_ENDS_IN_GROUP: Final = re.compile(
    rf"(?<![\d.,])\d{{1,3}}(?:{_SPACE_IN_FIGURE}\d{{3}})*$",
)
_GROUP_NEXT: Final = re.compile(rf"{_SPACE_IN_FIGURE}\d{{3}}(?!\d)")
_STARTS_WITH_GROUP: Final = re.compile(r"\d{3}(?!\d)")
_GROUP_BEFORE: Final = re.compile(rf"(?<!\d)\d{{1,3}}{_SPACE_IN_FIGURE}$")
_CURRENCY_CODE: Final = r"(?:USD|EUR|GBP|AUD|CAD|NZD|CHF|JPY|HKD|SGD|INR|CNY)"
_CODE: Final = re.compile(rf"{_CURRENCY_CODE}\b", re.IGNORECASE)
_CELL_OPEN: Final = re.compile(r"[\t|] *\( *$")
_UNIT: Final = (
    r"(?:(?:ordinary|preferred|common|business|working|calendar|contract|fiscal)\s+)?"
    r"(?:share|unit|user|employee|item|seat|licence|license|transaction|delivery|"
    r"hour|hr|day|week|month|quarter|year|yr|annum)"
)
_RATE_NEXT: Final = re.compile(
    rf"\s*(?:(?:/|(?:per|each|every|an?|for\s+each)\s+)\s*{_UNIT}\b"
    r"|(?:hourly|daily|weekly|monthly|quarterly|annually|yearly|pcm)\b)",
    re.IGNORECASE,
)
_RATE_END: Final = re.compile(
    rf"(?:\d|[%\u2030]|\b(?:{_SCALE}|dollars?|euros?|pounds?|per\s?cent|percent|"
    rf"{_CURRENCY_CODE}|per\s+{_UNIT}))$",
    re.IGNORECASE,
)
_BROKEN_WORD_BEFORE: Final = re.compile(
    r"[^\W_][-\u2010\u2011][^\S\n]*\n\s*$|\bnon(?:\s|[-\u2010-\u2015])+$", re.IGNORECASE
)
_BROKEN_WORD_NEXT: Final = re.compile(r"[-\u2010\u2011][^\S\n]*\n\s*([^\W\d_])")


def cuts_a_word(text: str, start: int, end: int) -> bool:
    """Return whether a span begins or ends inside a word or a figure.

    A figure includes what gives it its size: "million", "%" and the currency.
    """
    start, end = _skip(text, start, 1), _skip(text, end - 1, -1) + 1
    if start >= end:
        return True
    return _cuts_at_start(text, start, end) or _cuts_at_end(text, start, end)


def _cuts_at_start(text: str, start: int, end: int) -> bool:
    first, second = _next_two(text, start, 1)
    left, far_left = _next_two(text, start - 1, -1)
    if _is_mark(first) or _joined(far_left, left, first) or _joined(left, first, second):
        return True
    if left == "_":
        # Blanks filled in on a form, "__John Smith__", are not part of the name.
        if far_left.isalnum() and _is_word(first):
            return True
    elif _is_word(left) and (_is_word(first) or _is_currency(first)):
        return True  # also "C$5"
    if left in _HYPHENS and (first.isdigit() or (_is_currency(first) and not _is_word(far_left))):
        return True  # a minus sign
    if first.isdigit() and left == "." and (far_left in "(-" or far_left.isspace()):
        return True  # ".5"
    before = _visible(text[max(0, start - _NEARBY) : start])
    head = _visible(text[start : min(end, start + _NEARBY)])
    if currency.cut_before(before, head, number=bool(_ENDS_IN_NUMBER.search(before))):
        return True
    if _CELL_OPEN.search(before) and (first.isdigit() or _is_currency(first) or _CODE.match(head)):
        return True
    if not (first.isalnum() or first in "%\u2030"):
        return False
    broken = _BROKEN_WORD_BEFORE.search(before)
    if broken and (first.islower() or first.isdigit() or broken.group()[:3].lower() == "non"):
        return True
    return bool(
        (_STARTS_WITH_MULTIPLIER.match(head) and _NUMBER_BEFORE.search(before))
        or (_STARTS_WITH_NUMBER_WORD.match(head) and _NUMBER_WORD_BEFORE.search(before))
        or (
            (first.isdigit() or _STARTS_WITH_NUMBER_WORD.match(head))
            and _RANGE_BEFORE.search(before)
        )
        or (_STARTS_WITH_GROUP.match(head) and _GROUP_BEFORE.search(before))
    )


def _cuts_at_end(text: str, start: int, end: int) -> bool:
    last, second_last = _next_two(text, end - 1, -1)
    right, far_right = _next_two(text, end, 1)
    if _is_mark(right) or _joined(second_last, last, right):
        return True
    if _joined(last, right, far_right):
        # The possessive of a name still names it. "can" out of "can't" does not count.
        possessive = _canonical(right) == "'" and far_right in "sS"
        return not (possessive and not _is_word(_at(text, _skip(text, end, 1) + 2)))
    if right == "_":
        if far_right.isalnum() and _is_word(last):
            return True
    elif _is_word(right) and (_is_word(last) or _is_currency(last)):
        return True
    if last.isdigit() and _is_currency(right):
        return True
    after = _visible(text[end : end + _NEARBY])
    broken = _BROKEN_WORD_NEXT.match(after)
    if broken and _is_word(last) and broken.group(1).islower():
        return True
    tail = _visible(text[max(start, end - _NEARBY) : end])
    number = bool(_ENDS_IN_NUMBER.search(tail))
    if currency.cut_after(tail, after, number=number):
        return True
    if _RATE_NEXT.match(after) and _RATE_END.search(tail):
        return True
    if not (last.isalnum() or last == ")"):
        return False
    if number and (_NUMBER_GOES_ON.match(after) or _RANGE_NEXT.match(after)):
        # In "the greater of £250,000 and 150%" the rate cannot scale the cash amount.
        return not (_ANOTHER_RATE.match(after) and currency.cash_at_end(tail))
    if _ENDS_IN_NUMBER_WORD.search(tail) and _NUMBER_WORD_NEXT.match(after):
        return True
    if _ENDS_IN_SCALE.search(tail) and _AND_NUMBER_NEXT.match(after):
        return True
    return bool(_ENDS_IN_GROUP.search(tail) and _GROUP_NEXT.match(after))


@dataclass(frozen=True, slots=True)
class Match:
    """Where a quote was found."""

    span: Span
    exact: bool
    """Whether it matched character for character, or only word for word."""
    over_page_break: bool = False
    """Whether it passes over a page number, a running header or a ruled line."""


@dataclass(frozen=True, slots=True)
class Failure:
    """Why a quote was not accepted: ``too_short``, ``not_in_text`` or ``cuts_a_word``."""

    code: str


_OVERLAP_WORK: Final = 2_000_000
"""How many characters may be compared for places that overlap each other."""


def _occurrences(needle: str, haystack: str) -> Iterable[int]:
    budget = _OVERLAP_WORK
    position = haystack.find(needle)
    while position != -1:
        yield position
        # Only text such as "a a a a" uses this up. Then overlapping places are passed over.
        budget -= len(needle)
        following = haystack.find(needle, position + (1 if budget > 0 else len(needle)))
        if following - position >= len(needle):
            budget += len(needle)
        position = following


# A ruled line, as under a heading. Underscores are left alone: they are blanks to fill in.
_RULE: Final = re.compile(r"(?<=\s)(?<![$\u00a3\u20ac]\s)[-=*\u2013\u2014]{4,200}(?=\s)")
_LINE_ALONE: Final = re.compile(r"(?<=\n)[^\S\n]*(\S[^\n]{0,200})(?=\n|\Z)")
_NUMBERED_PAGE: Final = re.compile(
    r"(?:[-\u2013\u2014][^\S\n]?|page[^\S\n]+)?(?:[a-z]-)?(\d{1,3})"
    r"(?:[^\S\n]+of[^\S\n]+\d{1,3})?(?:[^\S\n]?[-\u2013\u2014])?",
    re.IGNORECASE,
)
_PAGE_MARK: Final = re.compile(r"<PAGE>", re.IGNORECASE)
_BELONGS: Final = re.compile(
    r"^(?:exhibit|schedule|annex|appendix|attachment|article|section|clause|part|item)\b|[:;,]$",
    re.IGNORECASE,
)
"""Lines that may return often and still say something, such as a heading."""
_REPEATS: Final = 3
"""How often a line must return, apart from its figures, to count as a running header."""
_HEADER_LABEL: Final = re.compile(
    r"^(?:source\s*:|draft\b|confidential\b|page\s+\d+\b)|"
    r"\b(?:agreement|contract|header|footer|confidential|execution copy)(?:\s+\d+)?$",
    re.IGNORECASE,
)
_SUBSTANCE: Final = re.compile(
    r"[%\u2030]|\b(?:shall|must|will|may|pay|paid|due|within|before|after|per|percent|"
    r"basis\s+points?|bps|days?|weeks?|months?|years?|dollars?|euros?|pounds?|"
    r"USD|GBP|EUR|CAD|AUD|JPY|CHF)\b",
    re.IGNORECASE,
)
_UNIT_AFTER: Final = re.compile(
    r"\s*(?:business\s+|calendar\s+)?(?:days?|weeks?|months?|years?|hours?|"
    r"dollars?|euros?|pounds?|shares?|USD|GBP|EUR|CAD|AUD|JPY|CHF)\b",
    re.IGNORECASE,
)


def _running_header(line: str) -> bool:
    """Require a header label. The same price or instruction can recur on many pages."""
    visible = unicodedata.normalize("NFKC", _visible(line))
    return bool(
        _HEADER_LABEL.search(visible)
        and not _CUES.search(visible)
        and not _BELONGS.search(visible)
        and not _SUBSTANCE.search(visible)
        and not any(_is_currency(char) for char in visible)
    )


def _part_of_figure(text: str, span: Span) -> bool:
    before = _visible(text[max(0, span.start - _NEARBY) : span.start]).rstrip()
    after = _visible(text[span.end : span.end + _NEARBY])
    # A page number may fall between “thirty” and “days”. Keep the number in
    # “within 6 days” or “6 thousand dollars”, even beside numbered pages.
    return bool(
        _is_currency(before[-1:])
        or _NUMBER_GOES_ON.match(after)
        or (_UNIT_AFTER.match(after) and not _ENDS_IN_NUMBER.search(before))
    )


def page_furniture(text: str) -> tuple[Span, ...]:
    """Return what belongs to the page and not to the text: numbers, headers, ruled lines.

    A bare number counts only when the page before or after it is numbered too,
    and when it does not complete a figure. Repetition alone cannot make a line
    a header. A line with a word such as "not" or "except" never counts.
    """
    found = [Span(*match.span()) for match in _RULE.finditer(text)]
    lines = []
    for match in _LINE_ALONE.finditer(text):
        before = text[max(0, match.start() - 80) : match.start()]
        after = text[match.end() : match.end() + 80]
        apart = _BLANK_LINE.search(before + "\n") or _BLANK_LINE.match(after) or "\f" in before
        if apart:
            lines.append((Span(*match.span(1)), match.group(1).strip()))
    numbers = [
        (span, int(page.group(1)))
        for span, line in lines
        if (page := _NUMBERED_PAGE.fullmatch(line)) is not None
        and not (line.isdecimal() and _part_of_figure(text, span))
    ]
    for index, (span, number) in enumerate(numbers):
        others = {n for _, n in numbers[max(0, index - 2) : index]}
        later = {n for _, n in numbers[index + 1 : index + 3]}
        if number - 1 in others or number + 1 in later:
            found.append(span)
    looks = Counter(_without_figures(line) for _, line in lines)
    for span, line in lines:
        look = _without_figures(line)
        letters = sum(char.isalpha() for char in look)
        repeated = letters >= MIN_HEADER_LETTERS and looks[look] >= _REPEATS
        if (repeated and _running_header(line)) or _PAGE_MARK.fullmatch(line):
            found.append(span)
    return merge_spans(found)


MIN_HEADER_LETTERS: Final = 6


def _without_figures(line: str) -> str:
    return " ".join(re.sub(r"\d+", "0", line).split())


class _Boundaries:
    """Reuse identical short contexts for one lookup, without retaining the source."""

    __slots__ = ("_check", "_text")

    def __init__(self, text: str) -> None:
        self._text = text
        self._check = lru_cache(maxsize=16)(cuts_a_word)

    def cut(self, span: Span) -> bool:
        # The word and number tests inspect at most _NEARBY characters
        # on each side, except that they can skip arbitrarily many invisible
        # characters. ASCII has none of those. Keep the full source for
        # other cases and avoid copying long quotes just to compare them.
        start, end = span.start, span.end
        if end - start <= _NEARBY:
            left = max(0, start - _NEARBY)
            context = self._text[left : end + _NEARBY]
            if context.isascii():
                return self._check(context, start - left, end - left)
        return cuts_a_word(self._text, start, end)


class QuoteFinder:
    """Looks up quotes in one text. Build it once and reuse it."""

    __slots__ = ("_bare", "_comparable", "_furniture", "text")

    def __init__(self, text: str) -> None:
        self.text: Final = text
        self._comparable: Comparable | None = None
        self._bare: Comparable | None = None
        self._furniture: tuple[Span, ...] | None = None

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
        boundaries = _Boundaries(self.text)
        cut = False
        found: dict[Span, bool] = {}
        for candidate in _spellings(quote):
            # _Boundaries caches short quotes. For a long exact spelling
            # in ASCII, reuse the last decision without copying the quote.
            long_ascii = len(candidate) > _NEARBY and self.text.isascii()
            previous: tuple[str, str] | None = None
            cuts = False
            for start in _occurrences(candidate, self.text):
                span = Span(start, start + len(candidate))
                if not _inside(span, allowed):
                    continue
                if long_ascii:
                    neighbours = (
                        self.text[max(0, start - _NEARBY) : start],
                        self.text[span.end : span.end + _NEARBY],
                    )
                    if neighbours != previous:
                        cuts = cuts_a_word(self.text, start, span.end)
                        previous = neighbours
                else:
                    cuts = boundaries.cut(span)
                if cuts:
                    cut = True
                else:
                    found.setdefault(span, True)
            for span in self._loose(candidate):
                if span in found or not _inside(span, allowed):
                    continue
                if boundaries.cut(span):
                    cut = True
                else:
                    found[span] = False
            if found:
                return tuple(Match(span, exact) for span, exact in sorted(found.items()))
            over = [s for s in self._over_page_breaks(candidate) if _inside(s, allowed)]
            whole = [s for s in over if not boundaries.cut(s)]
            if whole:
                return tuple(Match(span, exact=False, over_page_break=True) for span in whole)
            cut = cut or bool(over)
        return Failure("cuts_a_word" if cut else "not_in_text")

    def _loose(self, quote: str) -> Iterable[Span]:
        if self._comparable is None:
            self._comparable = Comparable(self.text)
        yield from self._look(quote, self._comparable)

    def _over_page_breaks(self, quote: str) -> Iterable[Span]:
        if self._furniture is None:
            self._furniture = page_furniture(self.text)
        if not self._furniture:
            return
        if self._bare is None:
            self._bare = Comparable(self.text, self._furniture)
        # Both sequences are ordered. An earlier break can never belong to
        # a later match, even if the matches overlap.
        index = 0
        for span in self._look(quote, self._bare):
            while index < len(self._furniture) and self._furniture[index].start < span.start:
                index += 1
            if index == len(self._furniture):
                break
            if self._furniture[index].end <= span.end:
                yield span

    def _look(self, quote: str, source: Comparable) -> Iterable[Span]:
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
            if needle[-1] == '"' and _canonical(self.text[high - 1]) == "'":
                high += 1  # the second mark of a pair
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
    if len(allowed) == 1:
        return allowed[0].contains(span)
    index = bisect_left(allowed, Span(span.start + 1, span.start + 1)) - 1
    return index >= 0 and allowed[index].contains(span)


# Sentences, only as far as needed to see what a quote leaves out

MAX_SENTENCE: Final = 5000
_BLANK_LINE: Final = re.compile(r"\n[^\S\n]*\n")
# A page number or page mark on a line of its own.
_PAGE_BREAK: Final = (
    r"(?:<PAGE>|(?:[-\u2013\u2014][^\S\n]?)?(?:page[^\S\n]+)?(?:[a-z]-)?(?:\d{1,4}|[ivxl]{1,6})"
    r"(?:[^\S\n]+of[^\S\n]+\d{1,4})?(?:[^\S\n]?[-\u2013\u2014])?)[^\S\n]*\n\s*"
)
_BREAK: Final = re.compile(
    rf"\n[^\S\n]*\n\s*(?:{_PAGE_BREAK}){{0,3}}"
    r"|(?<=[.?!])[\"'\u201d\u2019)\]]*\s+(?=[\"'\u201c\u2018(\[]*[^\W_])",
    re.IGNORECASE,
)
_ABBREVIATION: Final = re.compile(
    r"(?:^|[\s(\[\"'\u201c])(?:(?:[A-Za-z]\.)+|(?:no|nos|art|arts|sec|secs|sect|cl|para|paras|inc|ltd|"
    r"co|corp|llc|plc|bros|dept|div|v|vs|mr|mrs|ms|messrs|dr|prof|hon|gov|gen|rev|st|jr|sr|approx|"
    r"est|incl|ex|exh|app|amend|supp|ch|fig|vol|pp|reg|regs|stat|fed|cal|del|ct|cir|dist|bldg|ave|"
    r"ste|intl|natl|assn|mfg|pty|pte|"
    r"e\.g|i\.e|etc|cf|viz|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|u\.s|u\.k|ph\.d)\.)$",
    re.IGNORECASE,
)
_ITEM: Final = r"(?:\(?(?:[A-Za-z]{1,2}|[ivxl]{1,6}|\d{1,3})\)|(?:[A-Za-z]|[ivxl]{1,6}|\d{1,3})\.)"
"""The start of a list item, such as "(b) " or "2. "."""
_ITEM_NEXT: Final = re.compile(rf"{_ITEM}\s")
_ITEM_NUMBER: Final = re.compile(rf"(?:[:;,.?!\n]|\b(?:and|or))\s*{_ITEM}$")
_OPENERS: Final = "\"'\u201c\u2018([ "
_UNFINISHED: Final = re.compile(
    r"(?:[:;,]|\b(?:and|or|nor|not|the|an?|of|to|shall|will|may|by|with|for|in|on|if|unless|except))$"
)
_NEGATIVE_LIST: Final = re.compile(
    r"\b(?:not|no|nor|neither|never|none|without|except|unless|exclud\w+|exclusions?|prohibit\w+|"
    rf"cannot)\b[^:]{{0,300}}:\s*({_ITEM})\s",
    re.IGNORECASE,
)
_CUES: Final = re.compile(
    r"\b(?:not|no(?!\.\s*\d)|never|nor|neither|none|nothing|nobody|nowhere|without|except|excepting|"
    r"exceptions?|excluding|exclusions?|exclude[sd]?|exempt(?:ed)?|unless|until|provided|however|"
    r"although|though|notwithstanding|nevertheless|nonetheless|"
    r"subject\s+to|other\s+than|rather\s+than|instead\s+of|save\s+(?:for|that|as)|"
    r"apart\s+from|to\s+the\s+extent|(?:so|as)\s+long\s+as|in\s+the\s+event|in\s+case|"
    r"condition(?:al|ed)|contingent|prohibit(?:s|ed)?|forbid(?:s|den)?|refrains?|fail(?:s|ed)?|"
    r"if|only|cannot|but)\b|n['\u2019\u2018\u201b\u2032\u02bc`\u00b4]t\b",
    re.IGNORECASE,
)
_FOLLOW_ON: Final = re.compile(
    r"[\s\"'\u201c(]*(?:notwithstanding|however|provided|except|unless|but|nevertheless|nonetheless|"
    r"in\s+no\s+event|nothing\s+in\s+th(?:is|e)|the\s+foregoing|"
    r"the\s+(?:preceding|previous|above|immediately\s+preceding)\s+(?:sentence|limitation|provision)|"
    r"this\s+(?:section|clause|paragraph|provision|limitation|sentence)\s+(?:shall|does|will)\s+not)\b",
    re.IGNORECASE,
)
_WORD_OVER_LINES: Final = re.compile(r"(?<=[^\W\d_])[-\u2010\u2011][^\S\n]*\n\s*(?=[^\W\d_])")


def _breaks(text: str, low: int, high: int) -> Iterable[tuple[int, int]]:
    for match in _BREAK.finditer(text, low, high):
        if not _runs_on(text, low, match):
            yield match.start(), match.end()


def _runs_on(text: str, low: int, match: re.Match[str]) -> bool:
    """Return whether the sentence goes on after what looks like its end."""
    after = match.end()
    following = text[after : after + 12].lstrip(_OPENERS)
    is_item = _ITEM_NEXT.match(text, after) is not None
    if following[:1].islower() and not is_item:
        return True
    head = text[max(low, match.start() - 24) : match.start()].rstrip()
    if _BLANK_LINE.search(match.group()):
        # A list goes on after its first line, and a sentence goes on over a page break.
        return bool(_UNFINISHED.search(head)) and not following.startswith("WHEREAS")
    return bool(_ABBREVIATION.search(head) or _ITEM_NUMBER.search(head))


def _start_of_sentence(text: str, position: int) -> int:
    low = start = max(0, position - MAX_SENTENCE)
    # The first line of a list that says "not", and the look of the items under it.
    stem: tuple[int, str] | None = None
    for before, after in _breaks(text, low, min(len(text), position + 8)):
        if after > position:
            break
        item = _ITEM_NEXT.match(text, after)
        if item:
            if stem is None:
                first = _NEGATIVE_LIST.search(text, start, after)
                stem = (start, _look(first.group(1))) if first else None
            if stem and stem[1] != _look(item.group().strip()):
                stem = None
        elif _BLANK_LINE.search(text, before, after):
            stem = None
        start = stem[0] if stem and item else after
    if start == low > 0 and not text[low - 1].isspace():
        while start < position and not text[start].isspace():
            start += 1
    while start < position and text[start].isspace():
        start += 1
    return start


def _look(item: str) -> str:
    return "".join("0" if c.isdigit() else c for c in item if not c.isalpha())


def _end_of_sentence(text: str, span: Span) -> int:
    end = high = min(len(text), span.end + MAX_SENTENCE)
    # A break right after the last character of the span also counts.
    for before, after in _breaks(text, max(span.start, span.end - 1), high):
        if before < span.end - 1:
            continue
        end = before
        if not _FOLLOW_ON.match(text, after):
            break
        end = high
    if end == high < len(text) and not text[high].isspace():
        while end > span.end and not text[end - 1].isspace():
            end -= 1
    while end > span.end and text[end - 1].isspace():
        end -= 1
    return max(end, span.end)


def sentence_around(text: str, span: Span) -> Span:
    """Return the sentences a span touches, at most ``MAX_SENTENCE`` either side.

    A following sentence that takes something back ("However, ...") is included.
    So is the first line of a list, when the span is in an item and that line has
    a word such as "not" ("The Seller shall not: (a) ...").
    """
    return Span(_start_of_sentence(text, span.start), _end_of_sentence(text, span))


_LONG_PIECE: Final = 350
_ITEM_ENDS: Final = re.compile(rf"(?<=[;:])\s+|,\s+(?=\([A-Za-z\d]{{1,4}}\)\s)|\n\s*(?={_ITEM}\s)")


def sentences(text: str, span: Span) -> tuple[Span, ...]:
    """Cut a passage into sentences, and long sentences into the items of their list."""
    found: list[Span] = []
    start = span.start
    for stop, after in (*_breaks(text, span.start, span.end), (span.end, span.end)):
        before = stop
        while before < after and not text[before].isspace():
            before += 1  # a closing quotation mark or bracket
        if before > start:
            found += _items_of(text, Span(start, before))
        start = after
    return tuple(found)


def _items_of(text: str, sentence: Span) -> Iterable[Span]:
    ends = [(sentence.end, sentence.end)]
    if len(sentence) > _LONG_PIECE:
        cuts = _ITEM_ENDS.finditer(text, sentence.start, sentence.end)
        ends = [(m.start() + (m.group()[0] == ","), m.end()) for m in cuts] + ends
    start = sentence.start
    for before, after in ends:
        piece = text[start:before]
        if len(piece.strip()) < 4 and before < sentence.end:
            continue  # the number of an item belongs to what follows
        if piece.strip():
            yield Span(start + len(piece) - len(piece.lstrip()), start + len(piece.rstrip()))
        start = after


_HEADING: Final = re.compile(
    r"^[^\S\n]*((?:\d{1,3}(?:\.\d{1,3}){0,3}"
    r"|(?:ARTICLE|SECTION|CLAUSE|SCHEDULE|EXHIBIT|ANNEX|APPENDIX|PART)[^\S\n]+"
    r"(?:\d{1,3}(?:\.\d{1,3}){0,3}|(?-i:[A-Z\d]{1,5})))(?!\w)[.):]?)(?:[^\S\n]*[-:\u2013\u2014])?"
    r"\s{0,40}([A-Z\"\u201c][^\n.;:]{2,60})",
    re.IGNORECASE | re.MULTILINE,
)
_LONGEST_WAY: Final = 6000


def heading_before(text: str, position: int, *, since: int = 0) -> str | None:
    """Return the last line before a position that looks like a numbered heading."""
    found = None
    for match in _HEADING.finditer(text, max(since, position - _LONGEST_WAY), position):
        number, title = match.groups()
        if title[0].isupper() or not title[0].isalpha():
            found = " ".join(f"{number} {title}".split())
    return found


_OWN_NUMBER: Final = re.compile(
    r"\s*((?:(?:Article|Section|Clause|Paragraph)\s+)?\d{1,3}(?:\.\d{1,3}){0,3})(?![\w%])[.):]?"
    r"(?=\s{1,40}[A-Z\"\u201c(])",
    re.IGNORECASE,
)


def clause_number(text: str, span: Span, *, since: int = 0) -> str | None:
    """Return the number of the clause a quote stands in, such as "12.3" or "Section 4".

    It is read from the layout, so it can be missing, or be that of a clause above or beside
    it when the numbers are not at the start of a line.
    """
    own = _OWN_NUMBER.match(text, span.start, span.end)
    if own:
        return " ".join(own[1].split())
    # The number may stand just before the quote, on the same line.
    line = text.rfind("\n", since, span.start) + 1
    heading = heading_before(text, min(span.end, max(span.start, line) + 80), since=since)
    found = heading and _NUMBER_FIRST.match(heading)
    return found[0].rstrip(" .):") if found else None


_NUMBER_FIRST: Final = re.compile(
    r"(?:(?:article|section|clause|schedule|exhibit|annex|appendix|part) \w+(?:\.\d+)*|[\d.]+)",
    re.IGNORECASE,
)


def condition_words(text: str) -> set[str]:
    """Return the words that can reverse or qualify a statement, including short ones."""
    return {" ".join(m[0].casefold().split()) for m in _CUES.finditer(text)}


def omits_a_condition(text: str, quote: Span, sentence: Span) -> bool:
    """Return whether the rest of the sentence could change what the quote says."""
    for cue in _CUES.finditer(text, sentence.start, sentence.end):
        if cue.start() < quote.start or cue.end() > quote.end:
            return True
    # Once more without what may hide a word: invisible characters and line ends.
    for start, end in ((sentence.start, quote.start), (quote.end, sentence.end)):
        rest = unicodedata.normalize("NFKC", _visible(text[start:end]))
        if _CUES.search(rest) or _CUES.search(_WORD_OVER_LINES.sub("", rest)):
            return True
    return False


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
    for match in _BLANK_LINE.finditer(text, start, span.start):
        start = match.end()
    following = _BLANK_LINE.search(text, span.end, end)
    if following:
        end = following.start()
    return Span(start, end)
