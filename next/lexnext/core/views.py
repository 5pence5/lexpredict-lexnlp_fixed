"""Text views: a changed copy of the text plus an exact map back to it."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Callable
from typing import Final, final

from lexnext.core.document import Document
from lexnext.core.errors import UngroundedSpanError
from lexnext.core.model import Span

SOURCE: Final = "source"
WHITESPACE: Final = "whitespace"

_KEEP: Final = 0
_REPLACE: Final = 1
_INSERT: Final = 2

type ViewBuilderFunction = Callable[[Document], "TextView"]


@final
class TextView:
    """Text to search in, with a map from its positions to the source.

    Create one with :class:`ViewBuilder`. The map is stored as runs and looked
    up by binary search.
    """

    __slots__ = (
        "_ends",
        "_grounded_ends",
        "_grounded_starts",
        "_kinds",
        "_next",
        "_previous",
        "_starts",
        "document",
        "name",
        "text",
    )

    def __init__(
        self,
        document: Document,
        name: str,
        text: str,
        runs: list[tuple[int, int, int, int]] | None,
    ) -> None:
        # Each run is (view start, operation, source start, source end).
        # ``None`` means the view equals the source.
        self.document = document
        self.name = name
        self.text = text
        self._starts: list[int] | None = None
        if runs is None:
            return
        self._starts = [run[0] for run in runs]
        self._kinds = [run[1] for run in runs]
        self._grounded_starts = [run[2] for run in runs]
        self._grounded_ends = [run[3] for run in runs]
        # The nearest run at or after, and at or before, that has source text.
        self._previous: list[int] = []
        last = -1
        for index, run in enumerate(runs):
            if run[1] != _INSERT:
                last = index
            self._previous.append(last)
        self._next: list[int] = [0] * len(runs)
        following = len(runs)
        for index in range(len(runs) - 1, -1, -1):
            if runs[index][1] != _INSERT:
                following = index
            self._next[index] = following

    def __repr__(self) -> str:
        return f"TextView(name={self.name!r}, length={len(self.text)})"

    def to_source(self, start: int, end: int) -> Span:
        """Return the source span of a view span."""
        if not 0 <= start < end <= len(self.text):
            raise ValueError("a view span must be non-empty and inside the view")
        starts = self._starts
        if starts is None:
            return Span(start, end)
        first_run = bisect_right(starts, start) - 1
        last_run = bisect_right(starts, end - 1) - 1
        first = self._next[first_run]
        last = self._previous[last_run]
        if first > last:
            raise UngroundedSpanError("the span contains only inserted text")
        low = self._grounded_starts[first]
        if self._kinds[first] == _KEEP and first == first_run:
            low += start - starts[first]
        high = self._grounded_ends[last]
        if self._kinds[last] == _KEEP and last == last_run:
            high = self._grounded_starts[last] + end - starts[last]
        return Span(low, high)

    def to_view(self, span: Span) -> Span | None:
        """Return the view span that shows a source span, or ``None`` if none does."""
        if not span.start < span.end <= len(self.document.text):
            return None
        starts = self._starts
        if starts is None:
            return span
        # Inserted runs carry the source position they were inserted at, so
        # source starts never go down and can be searched directly.
        first = bisect_right(self._grounded_ends, span.start)
        first = self._next[first] if first < len(starts) else len(starts)
        last = bisect_right(self._grounded_starts, span.end - 1) - 1
        last = self._previous[last] if last >= 0 else -1
        if first > last:
            return None
        low = starts[first]
        if self._kinds[first] == _KEEP:
            low += max(0, span.start - self._grounded_starts[first])
        run_end = starts[last + 1] if last + 1 < len(starts) else len(self.text)
        if self._kinds[last] == _KEEP:
            run_end -= max(0, self._grounded_ends[last] - span.end)
        return Span(low, run_end)


@final
class ViewBuilder:
    """Builds a view by walking the source from left to right."""

    __slots__ = ("_document", "_length", "_pieces", "_position", "_runs")

    def __init__(self, document: Document) -> None:
        self._document = document
        self._position = 0
        self._length = 0
        self._pieces: list[str] = []
        self._runs: list[tuple[int, int, int, int]] = []

    @property
    def position(self) -> int:
        """How far the source has been consumed."""
        return self._position

    def _advance(self, count: int) -> tuple[int, int]:
        start = self._position
        if count < 0 or start + count > len(self._document.text):
            raise ValueError("the edit runs past the end of the source")
        self._position = start + count
        return start, start + count

    def _emit(self, operation: int, start: int, end: int, text: str) -> None:
        if not text:
            return
        if self._runs:
            view_start, previous, old_start, old_end = self._runs[-1]
            if previous == operation == _KEEP and old_end == start:
                self._runs[-1] = (view_start, _KEEP, old_start, end)
                self._pieces.append(text)
                self._length += len(text)
                return
        self._runs.append((self._length, operation, start, end))
        self._pieces.append(text)
        self._length += len(text)

    def keep(self, count: int) -> None:
        """Copy the next ``count`` characters."""
        start, end = self._advance(count)
        self._emit(_KEEP, start, end, self._document.text[start:end])

    def replace(self, count: int, text: str) -> None:
        """Swap the next ``count`` characters for ``text``."""
        start, end = self._advance(count)
        self._emit(_REPLACE if count else _INSERT, start, end, text)

    def delete(self, count: int) -> None:
        """Skip the next ``count`` characters."""
        self._advance(count)

    def insert(self, text: str) -> None:
        """Add text that has no counterpart in the source."""
        self._emit(_INSERT, self._position, self._position, text)

    def keep_until(self, position: int) -> None:
        """Copy everything up to a source position."""
        self.keep(position - self._position)

    def build(self, name: str) -> TextView:
        """Finish the view. All source text must have been consumed."""
        if self._position != len(self._document.text):
            raise ValueError("the edits do not cover the whole source")
        return TextView(self._document, name, "".join(self._pieces), self._runs)


def source_view(document: Document) -> TextView:
    """Return the unchanged text as a view."""
    return TextView(document, SOURCE, document.text, None)


# Exactly the characters for which ``str.isspace()`` is true. ``\s`` in ``re``
# uses the same test for ``str`` patterns.
_CHANGED_WHITESPACE: Final = re.compile(r"\s{2,}|[^\S ]")


def whitespace_view(document: Document) -> TextView:
    """Return the text with each run of whitespace turned into one space."""
    builder = ViewBuilder(document)
    for match in _CHANGED_WHITESPACE.finditer(document.text):
        builder.keep_until(match.start())
        builder.replace(match.end() - match.start(), " ")
    builder.keep_until(len(document.text))
    return builder.build(WHITESPACE)
