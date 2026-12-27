# SPDX-License-Identifier: MIT
"""Numbered units for reading a contract, and quotes turned into offsets.

A labeller never counts characters. It writes ``12|within thirty days``: the
words, and the number of the unit they start in. ``Quotes.find`` turns that into
offsets, or says why it can't.

* ``12#2|Supplier`` is the second "Supplier" that starts in unit 12.
* ``12|The Supplier shall >> 30 days.`` runs from the first words to the next
  place the last words appear, so long spans need not be copied out.

Runs of white space, curly or straight quotes, and kinds of dash all match each
other. Nothing else does.
"""

from __future__ import annotations

import re
from bisect import bisect_left

SAME = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201b": "'", "\u00b4": "'", "`": "'",
    "\u201c": '"', "\u201d": '"', "\u201f": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00ad": "-",
})  # fmt: skip
LONG = 420
SHORT = 160
_BREAK = re.compile(r"(?<=[.;:])([\"”')]*)\s+(?=[A-Z0-9(\"“'‘\[])")
_REFERENCE = re.compile(r"(\d+)(?:#(\d+))?\|(.+)", re.DOTALL)
_WORD = re.compile(r"\w+")
# Compare these markers in order before suggesting a similar phrase. They
# constrain the optional hints only. Exact quote matching never uses this list.
_PROTECTED = re.compile(
    r"\b[a-z]{3} */ *[a-z]{3}\b|\b[a-z]{1,3}\$|\b(?:us|ca|au|nz|hk|sg) \$"
    r"|\b(?:no|not|nor|never|cannot|[a-z]+n't|except|only|unless|without|may|shall|must|or"
    r"|before|after|by|within|until|through|from|earlier|later|inclusive|exclusive|including|excluding"
    r"|(?:(?:business|calendar|working)[ -])?(?:day|week|month|year|quarter|hour)s?|[ap]\.?m"
    r"|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|jun(?:e)?|jul(?:y)?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
    r"|mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?"
    r"|least|most|more|less|fewer|greater|over|under|above|below|equal|minimum|maximum"
    r"|usd|cad|aud|eur|gbp|chf|jpy|cny|sgd|(?:[a-z]+ )?dollars?|pounds?|euros?)\b"
    r"|!=|[<>=≤≥≠]|[+-]?\d+(?:[.,/]\d+)*(?:[ap]\.?m\b)?|[£$¥\u20a0-\u20cf%]"
)


class QuoteError(ValueError):
    """A quote that doesn't point at exactly one place."""


def _markers(text: str) -> list[str]:
    """Treat curly apostrophes, hyphenated units and currency pair spacing consistently."""
    words = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", fold(text)[0].casefold())
    return [mark.replace(" ", "") for mark in _PROTECTED.findall(words)]


def _one_edit(left: list[str], right: list[str]) -> bool:
    """One word may differ, but at least three must stay in place."""
    if len(left) == len(right):
        return len(left) >= 4 and sum(a != b for a, b in zip(left, right, strict=True)) == 1
    shorter, longer = sorted((left, right), key=len)
    return len(shorter) >= 3 and any(shorter == longer[:i] + longer[i + 1 :] for i in range(1, len(longer) - 1))


def units(text: str) -> list[tuple[int, int]]:
    """Split a contract into short pieces to number and read, covering every word."""
    out = []
    for block in re.finditer(r"\S(?:.*?\S)??(?=\s*?\n[ \t\r\f\v\xa0]*\n|\s*\Z)", text, re.DOTALL):
        start, end = block.span()
        if end - start > LONG:
            for gap in _BREAK.finditer(text, start, end):
                if gap.start() - start >= SHORT and end - gap.end() >= 40:
                    out.append((start, gap.end(1)))
                    start = gap.end()
        out.append((start, end))
    return out


def numbered(text: str) -> str:
    """The contract as a labeller sees it."""
    return "\n".join(f"{n}| {' '.join(text[a:b].split())}" for n, (a, b) in enumerate(units(text), 1))


def fold(text: str) -> tuple[str, list[int]]:
    """``text`` with equal-looking characters made equal, and where each came from."""
    chars: list[str] = []
    origin: list[int] = []
    for i, char in enumerate(text.translate(SAME)):
        if char.isspace():
            if chars and chars[-1] != " ":
                chars.append(" ")
                origin.append(i)
        else:
            chars.append(char)
            origin.append(i)
    return "".join(chars), origin


class Quotes:
    """Finds quotes in one contract."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.units = units(text)
        self._folded, self._origin = fold(text)

    def _span(self, first: int, last: int) -> tuple[int, int]:
        return self._origin[first], self._origin[last] + 1

    @staticmethod
    def _parts(reference: str) -> tuple[int, int | None, str, str]:
        match = _REFERENCE.fullmatch(reference.strip())
        if not match:
            raise QuoteError(f"{reference!r}: write it as unit|quote, such as 12|within 30 days")
        try:
            number = int(match[1])
            nth = int(match[2]) if match[2] is not None else None
        except ValueError as error:
            raise QuoteError("the unit or occurrence number is too long") from error
        quote = match[3]
        head, _, tail = quote.partition(" >> ")
        return number, nth, fold(head)[0].strip(), fold(tail)[0].strip()

    def find(self, reference: str) -> tuple[int, int]:
        """Resolve one unambiguous quote to offsets in the original text."""
        number, nth, head, tail = self._parts(reference)
        if not 1 <= number <= len(self.units):
            raise QuoteError(
                f"{reference!r}: there is no unit {number}, the last is {len(self.units)}"
                + self._locations(head, tail, number)
            )
        if not head:
            raise QuoteError(f"{reference!r}: the quote is empty")
        starts = self._in_unit(head, number)
        if not starts:
            raise QuoteError(
                f"{reference!r}: those words don't start in unit {number}" + self._locations(head, tail, number)
            )
        if nth is None and len(starts) > 1:
            raise QuoteError(
                f"{reference!r}: found {len(starts)} times in unit {number}, write {number}#1| to {number}#{len(starts)}|"
            )
        if nth is not None and not 1 <= nth <= len(starts):
            raise QuoteError(f"{reference!r}: found only {len(starts)} times in unit {number}")
        start = starts[(nth or 1) - 1]
        stop = start + len(head)
        if tail:
            stop = self._folded.find(tail, stop)
            while stop != -1 and not self._whole(stop, stop + len(tail)):
                stop = self._folded.find(tail, stop + 1)
            if stop == -1:
                raise QuoteError(
                    f"{reference!r}: the words after >> don't appear later on" + self._locations(head, tail, number)
                )
            stop += len(tail)
        return self._span(start, stop - 1)

    def _in_unit(self, head: str, number: int) -> list[int]:
        low, high = (bisect_left(self._origin, edge) for edge in self.units[number - 1])
        starts = []
        # Only the first character must be in this unit. A quote can cross
        # units, but searching the entire remaining contract wastes work.
        limit = high + len(head) - 1
        at = self._folded.find(head, low, limit)
        while at != -1 and at < high:
            if self._whole(at, at + len(head)):
                starts.append(at)
            at = self._folded.find(head, at + 1, limit)
        return starts

    def _closest(self, head: str, tail: str, number: int) -> list[tuple[int, int, int]]:
        """List the nearest exact starts as (unit, occurrence, folded position)."""
        if not head:
            return []
        end = len(self._folded)
        if tail:
            end = self._folded.rfind(tail)
            while end >= 0 and not self._whole(end, end + len(tail)):
                end = self._folded.rfind(tail, 0, end + len(tail) - 1)
            if end < 0:
                return []
        if self._folded.find(head, 0, end) < 0:
            return []
        choices = []
        # Search outwards before limiting the list. Otherwise the first few
        # copies of a common phrase crowd out nearby ones late in a contract.
        nearest = min(max(number, 1), len(self.units))
        for unit in sorted(range(1, len(self.units) + 1), key=lambda n: abs(n - nearest)):
            for i, start in enumerate(self._in_unit(head, unit), 1):
                if start + len(head) > end:
                    break
                choices.append((unit, i, start))
                if len(choices) > 4:
                    return choices
        return choices

    def _locations(self, head: str, tail: str, number: int) -> str:
        """Suggest exact starts to inspect. Never relocate a label automatically."""
        ordered = self._closest(head, tail, number)
        places = [f"{unit}#{nth}|" for unit, nth, _ in ordered[:4]]
        if len(ordered) > 4:
            places.append("...")
        return ". Check exact matches at " + ", ".join(places) if places else ""

    def candidates(self, reference: str) -> list[tuple[str, int, int]]:
        """Source excerpts for manual inspection after find() has refused a quote."""
        try:
            number, _, head, tail = self._parts(reference)
        except QuoteError:
            return []
        if tail or not head or len(head) > 200:
            return []
        places = self._closest(head, "", number)
        spans = [(unit, nth, *self._span(at, at + len(head) - 1)) for unit, nth, at in places[:4]]
        if not places and 1 <= number <= len(self.units):
            for a, b in self._similar(head, number):
                starts = self._in_unit(fold(self.text[a:b])[0], number)
                at = bisect_left(self._origin, a)
                if at in starts:
                    spans.append((number, starts.index(at) + 1, a, b))
        return [
            (f"{unit}#{nth}|{self.text[a:b]}", a, b)
            for unit, nth, a, b in spans
            if b - a <= 200 and " >> " not in self.text[a:b]
        ]

    def _similar(self, head: str, number: int) -> list[tuple[int, int]]:
        """Only within the named unit, with both ends and at least three words in common."""
        wanted = [word.casefold() for word in _WORD.findall(head)]
        size = len(wanted)
        if not 3 <= size <= 16 or not head[0].isalnum() or not head[-1].isalnum():
            return []
        tokens = list(_WORD.finditer(self.text, *self.units[number - 1]))
        words = [token[0].casefold() for token in tokens]
        protected = _markers(head)
        same_words, one_edit = [], []
        for i, token in enumerate(tokens):
            if words[i] != wanted[0]:
                continue
            for j in range(i + max(3, size - 1), min(len(tokens), i + size + 1) + 1):
                if words[j - 1] != wanted[-1]:
                    continue
                a, b = token.start(), tokens[j - 1].end()
                if b - a > 200:
                    continue
                if _markers(self.text[a:b]) != protected:
                    continue
                found = words[i:j]
                if wanted == found:
                    same_words.append((a, b))
                    if len(same_words) == 4:
                        return same_words
                elif len(one_edit) < 4 and _one_edit(wanted, found):
                    one_edit.append((a, b))
        return (same_words + one_edit)[:4]

    def _whole(self, start: int, stop: int) -> bool:
        """Whether neither edge cuts a word or number in two."""
        text = self._folded
        left = start > 0 and text[start - 1].isalnum() and text[start].isalnum()
        right = stop < len(text) and text[stop - 1].isalnum() and text[stop].isalnum()
        return not left and not right

    def every(self, words: list[str]) -> list[tuple[int, int, str]]:
        """Every whole-word use of any of ``words``, longest first, none overlapping."""
        found: list[tuple[int, int, str]] = []
        used = bytearray(len(self._folded))
        for word in sorted(set(words), key=lambda w: (-len(w), w)):
            wanted = fold(word)[0].strip()
            at = self._folded.find(wanted) if wanted else -1
            while at != -1:
                stop = at + len(wanted)
                if self._whole(at, stop) and not any(used[at:stop]):
                    used[at:stop] = b"\1" * len(wanted)
                    found.append((*self._span(at, stop - 1), word))
                at = self._folded.find(wanted, at + 1)
        return sorted(found)
