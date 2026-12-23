"""Prepare a document for a model: hide names, number passages, fill windows."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from lexnext.ai.errors import MaskLeakError
from lexnext.ai.models import estimate_tokens
from lexnext.ai.quotes import merge_spans
from lexnext.core.document import Document
from lexnext.core.model import Span
from lexnext.core.views import TextView, ViewBuilder, source_view

_SMALL_PASSAGE: Final = 300
_LARGE_PASSAGE: Final = 1500


class Mask:
    """Swaps names for stand-ins before anything is sent, and back afterwards.

    Give a mapping such as ``{"Acme Ltd": "Buyer One"}``, or a list of names to
    have stand-ins made up. Case and spacing do not matter when names are looked
    up. Only the names given are hidden, so list every form that is used.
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
        self._by_key: Final = by_key
        self._originals: Final = {_key(s): name for name, s in by_key.values()}
        self._names: Final = _any_of(name for name, _ in by_key.values())
        self._stand_ins: Final = _any_of(s for _, s in by_key.values())

    def __bool__(self) -> bool:
        return bool(self._by_key)

    def __repr__(self) -> str:
        return f"Mask(names={len(self._by_key)})"

    def view(self, document: Document) -> TextView:
        """Return the document as the model will see it, with a map back to the source."""
        if not self._by_key:
            return source_view(document)
        if self._stand_ins.search(document.text):
            raise ValueError("a stand-in is already used in the document; choose another")
        builder = ViewBuilder(document)
        for match in self._names.finditer(document.text):
            builder.keep_until(match.start())
            builder.replace(len(match.group()), self._by_key[_key(match.group())][1])
        builder.keep_until(len(document.text))
        return builder.build("masked")

    def hide(self, text: str) -> str:
        """Swap names for stand-ins in a question or description."""
        if not self._by_key:
            return text
        return self._names.sub(lambda m: self._by_key[_key(m.group())][1], text)

    def reveal(self, text: str) -> str:
        """Swap stand-ins back for names in what the model wrote."""
        if not self._by_key:
            return text
        return self._stand_ins.sub(lambda m: self._originals[_key(m.group())], text)

    def check(self, *texts: str) -> None:
        """Raise if a name is still there. Runs on every request, right before it is sent."""
        if self._by_key and any(self._names.search(text) for text in texts):
            raise MaskLeakError("a masked name was still in the request, so it was not sent")


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


def _any_of(names: Iterable[str]) -> re.Pattern[str]:
    ordered = sorted(names, key=len, reverse=True)
    if not ordered:
        return re.compile(r"(?!)")
    options = "|".join(r"\s+".join(map(re.escape, name.split())) for name in ordered)
    # Letters on either side would make it another word. Punctuation in the name is kept.
    return re.compile(rf"(?<!\w)(?:{options})(?!\w)", re.IGNORECASE)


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
    ["a", "an", "and", "any", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "has", "have", "how", "if", "in", "is", "it", "its", "may", "of", "on", "or", "shall", "that", "the", "there", "this", "to", "under", "what", "when", "where", "which", "who", "will", "with"]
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


def most_relevant(
    text: str, passages: Sequence[Passage], query: str, budget: int
) -> tuple[Passage, ...]:
    """Choose the passages that share most with the query (BM25), up to a token budget."""
    counts = [Counter(_terms(text[p.span.start : p.span.end])) for p in passages]
    sizes = [sum(c.values()) for c in counts]
    average = (sum(sizes) / len(sizes) if sizes else 0) or 1.0
    wanted = set(_terms(query))
    present = {term: sum(term in c for c in counts) for term in wanted}
    scores: list[tuple[float, int]] = []
    for index, (count, size) in enumerate(zip(counts, sizes, strict=True)):
        score = 0.0
        for term in wanted & count.keys():
            rarity = math.log(1 + (len(counts) - present[term] + 0.5) / (present[term] + 0.5))
            often = count[term]
            score += rarity * often * 2.2 / (often + 1.2 * (0.25 + 0.75 * size / average))
        scores.append((-score, index))
    chosen: set[int] = set()
    used = 0
    for _, index in sorted(scores):
        size = cost(text, passages[index])
        if used + size <= budget:
            chosen.add(index)
            used += size
    return tuple(passages[i] for i in sorted(chosen))
