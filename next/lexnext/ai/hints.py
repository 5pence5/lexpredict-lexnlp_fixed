"""Facts that other programs found, shown to the model as hints.

They never become an answer. The model still has to point at the document, and its
answer is checked as always, without the hints. When it has no firm answer, they are
returned beside it as :attr:`~lexnext.ai.Answer.unconfirmed`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from itertools import islice
from typing import Final, Protocol

from lexnext.ai.reading import Mask
from lexnext.ai.results import Unconfirmed
from lexnext.core.document import Document
from lexnext.core.model import Span
from lexnext.core.views import TextView

MOST_HINTS: Final = 5
_LONGEST_LIST: Final = 900
_LONGEST_KIND: Final = 60
_LONGEST_WORDS: Final = 200
_LONGEST_MEANING: Final = 300


class Hint(Protocol):
    """A fact that may bear on a question."""

    @property
    def kind(self) -> str:
        """What sort of fact it is."""
        ...

    @property
    def start(self) -> int:
        """Where its words begin in the document."""
        ...

    @property
    def end(self) -> int:
        """Where its words end."""
        ...

    @property
    def text(self) -> str:
        """Its words, exactly as they stand in the document."""
        ...

    @property
    def says(self) -> str | None:
        """What it means in one plain line, with its values."""
        ...

    @property
    def clause(self) -> str | None:
        """The number of the clause it stands in."""
        ...


type ChooseHints = Callable[[str], Iterable[Hint]]
"""Returns the facts that bear on a question, the best first."""


def facts_as_hints(document: Document) -> ChooseHints | None:
    """Read the document with every extractor. ``None`` if it cannot be read that way."""
    # Loaded late: most of the package is behind these two.
    from lexnext.core.api import extract  # noqa: PLC0415
    from lexnext.core.errors import CoreError  # noqa: PLC0415
    from lexnext.graph import FactPicker  # noqa: PLC0415

    try:
        return FactPicker(extract(document, on_error="collect")).choose
    except CoreError:
        return None  # For example, a language that no extractor knows.


def chosen(document: Document, hints: Iterable[Hint]) -> tuple[Unconfirmed, ...]:
    """Take the best few, and make sure that they are about this document."""
    taken = []
    for hint in islice(hints, MOST_HINTS):
        if (
            not 0 <= hint.start < hint.end <= len(document.text)
            or document.text[hint.start : hint.end] != hint.text
        ):
            raise ValueError("these hints were found in another document")
        taken.append(
            Unconfirmed(hint.kind, hint.start, hint.end, hint.text, hint.says, hint.clause)
        )
    return tuple(taken)


def described(hints: Iterable[Unconfirmed], mask: Mask) -> tuple[str, ...]:
    """Return one line for each hint, with names hidden. Those that do not fit are left out."""
    lines: list[str] = []
    room = _LONGEST_LIST
    for hint in hints:
        # Names are hidden first. Cutting first could leave half a name, which is not found.
        words = _short(mask.hide(hint.text), _LONGEST_WORDS)
        says = _short(mask.hide(hint.says or ""), _LONGEST_MEANING)
        line = f'{_short(mask.hide(hint.kind), _LONGEST_KIND)}: "{words}"'
        if says and says != words:
            line += f" ({says})"
        room -= len(line)
        if room < 0:
            break
        lines.append(line)
    return tuple(lines)


def brought_forward(
    scores: Sequence[float],
    passages: Sequence[Span],
    view: TextView,
    hints: Sequence[Unconfirmed],
) -> list[float]:
    """Raise the scores of the passages that hold a hint, the best hint most."""
    best = max(scores, default=0.0) or 1.0
    raised = list(scores)
    for rank, hint in enumerate(hints, 1):
        place = view.to_view(hint.span)
        if place is None:
            continue
        for index, passage in enumerate(passages):
            if passage.overlaps(place):
                raised[index] += best / rank
    return raised


def _short(words: str, most: int) -> str:
    line = " ".join(words.split())
    return line if len(line) <= most else line[: most - 1].rstrip() + "…"
