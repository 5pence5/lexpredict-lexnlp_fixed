"""What a page looks like before anything is known about its structure.

Coordinates are in points from the top left of the page. They are *layout*
coordinates: a page that lies on its side, or a crooked scan, is first turned
upright. ``Page.shown`` converts a box back to the page as a viewer displays it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from ._bent import Unbent


class Box(NamedTuple):
    """A rectangle: left, top, right, bottom."""

    x0: float
    y0: float
    x1: float
    y1: float


class Affine(NamedTuple):
    """The map ``x' = a*x + c*y + e``, ``y' = b*x + d*y + f``."""

    a: float = 1.0
    b: float = 0.0
    c: float = 0.0
    d: float = 1.0
    e: float = 0.0
    f: float = 0.0

    def point(self, x: float, y: float) -> tuple[float, float]:
        """Map one point."""
        return self.a * x + self.c * y + self.e, self.b * x + self.d * y + self.f

    def box(self, x0: float, y0: float, x1: float, y1: float) -> Box:
        """Map a rectangle to the smallest upright rectangle around its image."""
        corners = [self.point(x, y) for x in (x0, x1) for y in (y0, y1)]
        xs, ys = [p[0] for p in corners], [p[1] for p in corners]
        return Box(min(xs), min(ys), max(xs), max(ys))

    def then(self, other: Affine) -> Affine:
        """Return the map that applies this one first and ``other`` second."""
        e, f = other.point(self.e, self.f)
        return Affine(
            other.a * self.a + other.c * self.b,
            other.b * self.a + other.d * self.b,
            other.a * self.c + other.c * self.d,
            other.b * self.c + other.d * self.d,
            e,
            f,
        )

    def inverse(self) -> Affine:
        """Return the map that undoes this one."""
        det = self.a * self.d - self.b * self.c
        a, b, c, d = self.d / det, -self.b / det, -self.c / det, self.a / det
        return Affine(a, b, c, d, -(a * self.e + c * self.f), -(b * self.e + d * self.f))


@dataclass(slots=True, eq=False)
class Word:
    """Characters printed together without a space."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    base: float
    """The height of the baseline."""
    size: float
    """The height of the font, not of the letters."""
    page: int
    bold: bool = False
    italic: bool = False
    underline: bool = False
    raised: bool = False
    soft_hyphen: bool = False
    confidence: float | None = None
    other: str | None = None
    """What a second reader wrote here, if it differs."""


@dataclass(slots=True, eq=False)
class Rule:
    """A printed line, horizontal or vertical."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def horizontal(self) -> bool:
        """Whether the line runs across the page."""
        return self.x1 - self.x0 >= self.y1 - self.y0


@dataclass(slots=True, eq=False)
class Page:
    """The words and printed lines of one page."""

    number: int
    width: float
    height: float
    words: list[Word] = field(default_factory=list)
    rules: list[Rule] = field(default_factory=list)
    stray: list[Word] = field(default_factory=list)
    """Words at an angle to the rest, such as watermarks and side stamps."""
    source: str = "digital"
    """``digital``, ``text-layer`` (a scan with hidden text) or ``ocr``."""
    shown: Affine | Unbent = field(default_factory=Affine)
    label: str | None = None


@dataclass(slots=True, eq=False)
class Table:
    """A grid of cells. A cell is a list of paragraphs, and those are lists of lines."""

    page: int
    box: Box
    columns: list[float]
    """The left edge of each column, then the right edge of the last."""
    rows: list[list[list[Line]]]
    ruled: bool
    keep_open: bool = False


@dataclass(slots=True, eq=False)
class Line:
    """Words next to each other in one column."""

    words: list[Word]
    left: float
    """The left edge of the column that the line is in."""
    right: float
    region: int = 0
    leading: float = 0.0
    """The usual distance between baselines in this column."""
    centred: bool = False

    @property
    def x0(self) -> float:
        """Left edge of the first word."""
        return self.words[0].x0

    @property
    def x1(self) -> float:
        """Right edge of the last word."""
        return self.words[-1].x1

    @property
    def y0(self) -> float:
        """Top edge."""
        return min(w.y0 for w in self.words)

    @property
    def y1(self) -> float:
        """Bottom edge."""
        return max(w.y1 for w in self.words)

    @property
    def page(self) -> int:
        """Number of the page, from 1."""
        return self.words[0].page

    @property
    def base(self) -> float:
        """Baseline shared by most of the line."""
        return middle([w.base for w in self.words if not w.raised] or [self.words[0].base])

    @property
    def size(self) -> float:
        """Usual font height."""
        return middle([w.size for w in self.words if not w.raised] or [self.words[0].size])

    @property
    def text(self) -> str:
        """The words with single spaces between them."""
        return " ".join(w.text for w in self.words)


def middle(values: Iterable[float]) -> float:
    """Return the upper median, which is always one of the values."""
    ordered = sorted(values)
    return ordered[len(ordered) // 2] if ordered else 0.0


def around(items: Sequence[Word] | Sequence[Line]) -> Box:
    """Return the smallest rectangle around some words or lines."""
    return Box(
        min(i.x0 for i in items),
        min(i.y0 for i in items),
        max(i.x1 for i in items),
        max(i.y1 for i in items),
    )
