"""Prepare a document for a model: hide names, number passages, fill windows."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Final

from lexnext.ai.errors import MaskLeakError
from lexnext.ai.models import estimate_tokens
from lexnext.ai.quotes import merge_spans, sentences
from lexnext.core.document import Document
from lexnext.core.model import Span
from lexnext.core.views import TextView, ViewBuilder, source_view

_SMALL_PASSAGE: Final = 300
_LARGE_PASSAGE: Final = 1500


class Mask:
    """Swaps names for stand-ins before anything is sent, and back afterwards.

    Give a mapping such as ``{"Acme Ltd": "Buyer One"}``, or a list of names to
    have stand-ins made up. A name is found whatever its case, spacing, shape of
    dashes and apostrophes or way of storing accents, and also across a line break.

    Only the names given are hidden, so list every form that is used, and also
    words that contain a name, such as "AcmeSoft".
    """

    def __init__(self, names: Mapping[str, str] | Iterable[str]) -> None:
        if isinstance(names, str):
            raise TypeError("give a list of names or a mapping, not one string")
        if isinstance(names, Mapping):
            pairs = dict(names)
        else:
            unique = dict.fromkeys(names)
            pairs = {name: f"Name{number}" for number, name in enumerate(unique, 1)}
        by_key: dict[str, tuple[str, str]] = {}
        for name, stand_in in pairs.items():
            if not name.strip() or not re.fullmatch(r"\w[\w .-]*", stand_in):
                raise ValueError("names must not be blank, and stand-ins must be plain words")
            by_key[_key(name)] = (name, stand_in)
        stand_ins = [stand_in.casefold() for _, stand_in in by_key.values()]
        if len(set(stand_ins)) != len(stand_ins):
            raise ValueError("every name needs its own stand-in")
        self._names: Final = _Swap(tuple(by_key.values()))
        self._stand_ins: Final = _Swap([(new, name) for name, new in by_key.values()])
        if any(self._names.found_in(new) for _, new in by_key.values()):
            raise ValueError("a stand-in must not contain one of the names")

    def __bool__(self) -> bool:
        return bool(self._names.pairs)

    def __repr__(self) -> str:
        return f"Mask(names={len(self._names.pairs)})"

    def view(self, document: Document) -> TextView:
        """Return the document as the model will see it, with a map back to the source."""
        if not self:
            return source_view(document)
        if self._stand_ins.found_in(document.text):
            raise ValueError("a stand-in is already used in the document; choose another")
        builder = ViewBuilder(document)
        for start, end, stand_in, gap in self._names.swaps(document.text):
            builder.keep_until(start)
            builder.replace(end - start, stand_in)
            builder.insert(gap)
        builder.keep_until(len(document.text))
        return builder.build("masked")

    def hide(self, text: str) -> str:
        """Swap names for stand-ins in a question or description."""
        return self._names.apply(text)

    def reveal(self, text: str) -> str:
        """Swap stand-ins back for names in what the model wrote."""
        return self._stand_ins.apply(text)

    def check(self, *texts: str) -> None:
        """Raise if a name is still there. Runs on every request, right before it is sent."""
        if any(self._names.found_in(text) for text in texts):
            raise MaskLeakError(
                "a masked name was still in the request, so it was not sent. It may be in a "
                "choice or field name, or be a word that the instructions to the model use"
            )


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


# Letters of scripts that put spaces between words. A Chinese or Arabic letter, a digit or a
# line to sign on can touch a name without making it another word: "Acme Ltd1", "__Acme__".
_LETTER: Final = r"[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u02af\u0370-\u058f\u1e00-\u1fff]"
_DASHES: Final = "-\u2010\u2011\u2012\u2013\u2014\u2212"
_APOSTROPHES: Final = "'\u2018\u2019\u02bc\u00b4`"
_UNSEEN: Final = "\u00ad\u200b-\u200f\u2060\ufeff"
_BETWEEN: Final = rf"(?:[{_UNSEEN}]|[{_DASHES}][^\S\n]*\n\s*)*"
# The model's own words come back to it with escapes, such as a line break written as "\\n".
_GAP: Final = rf"(?:[\s_{_UNSEEN}]|\\(?:[nrtfv]|x[0-9a-f]{{2}}|u[0-9a-f]{{4}}))+"
_JOINED: Final[Mapping[str, str]] = {
    "ffi": "\ufb03|\ufb00i|f\ufb01",
    "ffl": "\ufb04|\ufb00l|f\ufb02",
    "ff": "\ufb00",
    "fi": "\ufb01",
    "fl": "\ufb02",
    "ss": "\u00df",
}
"""Letters that a PDF or a typist may have merged into one character."""
_PART: Final = re.compile("|".join((*_JOINED, ".")), re.IGNORECASE | re.DOTALL)


class _Swap:
    """Finds the first text of each pair and puts the second in its place."""

    def __init__(self, pairs: Sequence[tuple[str, str]]) -> None:
        # The longest first, so that "Acme Holdings" is not taken for "Acme".
        self.pairs: Final = sorted(pairs, key=lambda pair: len(pair[0]), reverse=True)
        options = "|".join(f"({_pattern(old)})" for old, _ in self.pairs)
        # Looking at the first letter alone makes a long list of names much faster.
        starts = "|".join({_any_form(_PART.findall(old.strip())[0]) for old, _ in self.pairs})
        self._regex: Final = re.compile(
            f"(?={starts})(?:{options})" if options else r"(?!)", re.IGNORECASE
        )

    def found_in(self, text: str) -> bool:
        return self._regex.search(text) is not None

    def swaps(self, text: str) -> Iterator[tuple[int, int, str, str]]:
        """Yield start, end, new text, and a space if digits after it would run into it."""
        for match in self._regex.finditer(text):
            # Each pair has one group, and there are no others.
            new = self.pairs[(match.lastindex or 1) - 1][1]
            runs_on = new[-1].isdigit() and text[match.end() : match.end() + 1].isdigit()
            yield match.start(), match.end(), new, " " if runs_on else ""

    def apply(self, text: str) -> str:
        parts, position = [], 0
        for start, end, new, gap in self.swaps(text):
            parts += [text[position:start], new, gap]
            position = end
        return "".join(parts) + text[position:]


def _pattern(name: str) -> str:
    words = unicodedata.normalize("NFC", name).split()
    pattern = _GAP.join(_BETWEEN.join(map(_any_form, _PART.findall(word))) for word in words)
    return _edge(words[0][0], "?<!") + pattern + _edge(words[-1][-1], "?!")


def _any_form(part: str) -> str:
    """Return a pattern for one letter, or for a few that can be written as one."""
    if len(part) > 1:
        return f"(?:{_JOINED[part.lower()]}|{_BETWEEN.join(part)})"
    for alike in (_DASHES, _APOSTROPHES):
        if part in alike:
            return f"[{alike}]"
    if part.isascii():
        return re.escape(part)
    # A capital can be longer ("\u00df" and "SS"), and an accent a character of its own.
    cases = {part, part.lower(), part.upper(), part.casefold()}
    forms = {unicodedata.normalize(form, case) for case in cases for form in ("NFC", "NFD")}
    return f"(?:{'|'.join(map(re.escape, sorted(forms, key=lambda f: (-len(f), f))))})"


def _edge(char: str, look: str) -> str:
    """Return the condition that keeps a name from being found inside another word or number."""
    if char.isdigit():
        return rf"({look}\d)"
    return f"({look}{_LETTER})" if re.match(_LETTER, char) else ""


@dataclass(frozen=True, slots=True)
class Passage:
    """A numbered piece of the text as the model sees it."""

    number: int
    span: Span
    """Positions in the view."""


@dataclass(frozen=True, slots=True)
class Window:
    """The passages that go into one request."""

    passages: tuple[Passage, ...]

    @property
    def spans(self) -> tuple[Span, ...]:
        """The parts of the view that are shown, joined where they touch."""
        return merge_spans(p.span for p in self.passages)

    def halves(self) -> tuple[Window, Window] | None:
        """Split a window that turned out too large. One passage stays in both halves."""
        middle = len(self.passages) // 2
        if middle == 0:
            return None
        overlap = 1 if len(self.passages) > 2 else 0
        return Window(self.passages[: middle + overlap]), Window(self.passages[middle:])


_PARAGRAPH: Final = re.compile(r"\n[^\S\n]*\n\s*")
_LINE: Final = re.compile(r"\n\s*")
_SENTENCE: Final = re.compile(r"(?<=[.;:])\s+")
_SPACE: Final = re.compile(r"\s+")


def _pieces(text: str, span: Span, dividers: tuple[re.Pattern[str], ...]) -> Iterable[Span]:
    if span.end - span.start <= _LARGE_PASSAGE:
        yield span
        return
    if not dividers:
        for start in range(span.start, span.end, _LARGE_PASSAGE):
            yield Span(start, min(start + _LARGE_PASSAGE, span.end))
        return
    start = span.start
    group_start = start
    for match in dividers[0].finditer(text, span.start, span.end):
        # Join small neighbours, so that a page of short lines is not a hundred passages.
        if match.end() - group_start > _LARGE_PASSAGE and start > group_start:
            yield from _pieces(text, Span(group_start, start), dividers[1:])
            group_start = start
        start = match.end()
        if start - group_start >= _SMALL_PASSAGE:
            yield from _pieces(text, Span(group_start, start), dividers[1:])
            group_start = start
    if group_start < span.end:
        yield from _pieces(text, Span(group_start, span.end), dividers[1:])


def readable_runs(view: TextView) -> tuple[Span, ...] | None:
    """Map runs of consecutive pages to the masked text, or None for an unbroken text."""
    gaps = []
    size = len(view.document.text)
    for mark in view.document.annotations:
        if mark.kind != "reading.gap":
            continue
        left = view.to_view(Span(0, mark.start))
        right = view.to_view(Span(mark.end, size))
        low = left.end if left else 0
        high = right.start if right else len(view.text)
        # A stand-in that spans the gap belongs to neither side.
        gaps.append(Span(min(low, high), max(low, high)))
    if not gaps:
        return None
    runs = []
    start = 0
    for gap in merge_spans(gaps):
        if start < gap.start:
            runs.append(Span(start, gap.start))
        start = gap.end
    if start < len(view.text):
        runs.append(Span(start, len(view.text)))
    return tuple(runs)


def split_passages(text: str) -> tuple[Passage, ...]:
    """Cut a text into numbered passages. Together they cover all of it."""
    if not text:
        return ()
    dividers = (_PARAGRAPH, _LINE, _SENTENCE, _SPACE)
    # Start one level down for the whole text, however short, to respect paragraphs.
    spans: list[Span] = []
    start = 0
    for match in _PARAGRAPH.finditer(text):
        if match.end() - start >= _SMALL_PASSAGE:
            spans.extend(_pieces(text, Span(start, match.end()), dividers[1:]))
            start = match.end()
    if start < len(text):
        spans.extend(_pieces(text, Span(start, len(text)), dividers[1:]))
    return tuple(
        Passage(number, span)
        for number, span in enumerate((s for s in spans if text[s.start : s.end].strip()), 1)
    )


def passages_in(text: str, runs: Sequence[Span]) -> tuple[Passage, ...]:
    """Give passages consecutive numbers across the breaks in a document."""
    passages: list[Passage] = []
    for run in runs:
        for part in split_passages(text[run.start : run.end]):
            span = Span(run.start + part.span.start, run.start + part.span.end)
            passages.append(Passage(len(passages) + 1, span))
    return tuple(passages)


def cost(text: str, passage: Passage) -> int:
    """Return a cautious guess of the tokens a passage takes with its number."""
    return estimate_tokens(text[passage.span.start : passage.span.end]) + 6


def make_windows(text: str, passages: Sequence[Passage], budget: int) -> tuple[Window, ...]:
    """Fill windows up to a token budget. Neighbouring windows share one passage.

    The shared passage keeps a clause that runs over a boundary readable.
    """
    windows: list[Window] = []
    current: list[Passage] = []
    used = 0
    for passage in passages:
        size = cost(text, passage)
        if current and used + size > budget:
            windows.append(Window(tuple(current)))
            shared = current[-1]
            shared_size = cost(text, shared)
            fits = len(current) > 1 and shared_size + size <= budget
            current = [shared] if fits else []
            used = shared_size if fits else 0
        current.append(passage)
        used += size
    if current:
        windows.append(Window(tuple(current)))
    return tuple(windows)


_WORD: Final = re.compile(r"[^\W_]+")
_COMMON: Final = frozenset(
    (  # noqa: SIM905 - a sentence is easier to read than fifty strings
        "a an and any are as at be by can do does for from has have how if in is it its may of "
        "on or shall that the there this to under what when where which who will with"
    ).split()
)


def _terms(text: str) -> list[str]:
    words = (w.casefold() for w in _WORD.findall(text))
    return [_stem(w) for w in words if w not in _COMMON]


def _stem(word: str) -> str:
    for ending in (
        "ations",
        "ation",
        "ingly",
        "ments",
        "ment",
        "ings",
        "ing",
        "ies",
        "ed",
        "es",
        "s",
    ):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[: -len(ending)]
    return word


class PassageIndex:
    """Token costs and word counts shared by the questions about one masked document."""

    def __init__(self, text: str, passages: Sequence[Passage]) -> None:
        self.text: Final = text
        self.passages: Final = tuple(passages)
        self._sentences: Final[dict[Span, tuple[Span, ...]]] = {}

    def pieces(self, window: Window) -> tuple[Span, ...]:
        """Return sentences in window order. Split only the passages actually read."""
        pieces: list[Span] = []
        for passage in window.passages:
            span = passage.span
            if span not in self._sentences:
                self._sentences[span] = sentences(self.text, span)
            pieces.extend(self._sentences[span])
        return tuple(pieces)

    @cached_property
    def costs(self) -> tuple[int, ...]:
        """The token estimates in passage order."""
        return tuple(cost(self.text, p) for p in self.passages)

    @cached_property
    def _words(self) -> tuple[dict[str, list[tuple[int, int]]], list[float]]:
        """For each word, where it appears and how often, with BM25 length corrections."""
        places: dict[str, list[tuple[int, int]]] = {}
        sizes = []
        for index, p in enumerate(self.passages):
            words = _terms(self.text[p.span.start : p.span.end])
            sizes.append(len(words))
            for term, count in Counter(words).items():
                places.setdefault(term, []).append((index, count))
        average = (sum(sizes) / len(sizes) if sizes else 0) or 1.0
        return places, [1.2 * (0.25 + 0.75 * size / average) for size in sizes]

    def relevance(self, query: str) -> tuple[float, ...]:
        """Return how much each passage shares with the query (BM25)."""
        places, adjustment = self._words
        scores = [0.0] * len(self.passages)
        for term in sorted(set(_terms(query))):  # add in the same order on every run
            found = places.get(term)
            if not found:
                continue
            rarity = math.log(1 + (len(scores) - len(found) + 0.5) / (len(found) + 0.5))
            for index, often in found:
                scores[index] += rarity * often * 2.2 / (often + adjustment[index])
        return tuple(scores)

    def most_relevant(self, query: str, budget: int) -> tuple[Passage, ...]:
        """Take the most relevant passages that fit, in document order."""
        scores = self.relevance(query)
        chosen: list[int] = []
        used = 0
        for index in sorted(range(len(scores)), key=lambda i: -scores[i]):
            size = self.costs[index]
            if not chosen or used + size <= budget:
                chosen.append(index)
                used += size
        return tuple(self.passages[i] for i in sorted(chosen))


def relevance(text: str, passages: Sequence[Passage], query: str) -> tuple[float, ...]:
    """Return how much each passage shares with the query (BM25)."""
    return PassageIndex(text, passages).relevance(query)


def most_relevant(
    text: str, passages: Sequence[Passage], query: str, budget: int
) -> tuple[Passage, ...]:
    """Choose the passages that share most with the query, up to a token budget."""
    return PassageIndex(text, passages).most_relevant(query, budget)
