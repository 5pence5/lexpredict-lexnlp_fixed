"""Documents: the original text, plus whatever structure a reader found in it."""

from __future__ import annotations

import hashlib
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from itertools import accumulate
from typing import Final, Literal, Protocol, cast

from lexnext.core.model import Issue, Span, is_kind

type DocScalar = str | int | float | bool | None
type DocAttributes = tuple[tuple[str, DocScalar], ...]
type LabelOrigin = Literal["automatic", "typed", "inferred"]

_STRIDE: Final = 1024


def _freeze(items: Mapping[str, DocScalar] | Iterable[tuple[str, DocScalar]]) -> DocAttributes:
    return tuple(sorted(dict(items).items()))


@dataclass(frozen=True, slots=True)
class Label:
    """The number or letter of a clause, as printed and as understood."""

    text: str
    """As it appears in the text, such as ``(a)``."""
    full: str | None = None
    """With its parents, such as ``2.1(a)``."""
    value: tuple[int, ...] = ()
    """As numbers, such as ``(2, 1, 1)``."""
    origin: LabelOrigin = "typed"
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class Block:
    """A piece of document structure, such as a clause, heading, table or cell."""

    id: str
    kind: str
    start: int
    end: int
    parent: str | None = None
    """The id of the enclosing block."""
    label: Label | None = None
    attributes: DocAttributes = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "attributes", _freeze(self.attributes))
        if not is_kind(self.kind):
            raise ValueError("a block kind must look like 'clause' or 'table.cell'")

    @property
    def span(self) -> Span:
        """The position of the block."""
        return Span(self.start, self.end)


@dataclass(frozen=True, slots=True)
class Annotation:
    """Something attached to a place in the text: a comment, note or tracked change."""

    kind: str
    start: int
    end: int
    text: str | None = None
    attributes: DocAttributes = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "attributes", _freeze(self.attributes))
        if not is_kind(self.kind):
            raise ValueError("an annotation kind must look like 'comment' or 'revision.insert'")


@dataclass(frozen=True, slots=True)
class Origin:
    """Where a stretch of text came from in the original file."""

    start: int
    end: int
    locator: str
    """Format specific, such as ``docx:word/document.xml#p12`` or ``pdf:page=3``."""
    attributes: DocAttributes = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "attributes", _freeze(self.attributes))


class _Placed(Protocol):
    @property
    def start(self) -> int: ...
    @property
    def end(self) -> int: ...


class Intervals[T: _Placed]:
    """Finds the items that touch a range without looking at all of them."""

    __slots__ = ("_items", "_reach", "_starts")

    def __init__(self, items: Iterable[T]) -> None:
        self._items = sorted(items, key=lambda item: item.start)
        self._starts = [item.start for item in self._items]
        self._reach: list[int] = list(accumulate((item.end for item in self._items), max))

    def containing(self, start: int, end: int) -> list[T]:
        """Return the items that contain the whole range."""
        found: list[T] = []
        index = bisect_right(self._starts, start) - 1
        while index >= 0 and self._reach[index] >= end:
            if self._items[index].end >= end:
                found.append(self._items[index])
            index -= 1
        return found

    def overlapping(self, start: int, end: int) -> list[T]:
        """Return items that share a position with the range, in order of start."""
        if end <= start:
            return []
        found: list[T] = []
        index = bisect_left(self._starts, end) - 1
        while index >= 0 and self._reach[index] > start:
            item = self._items[index]
            if item.end > start and item.end > item.start:
                found.append(item)
            index -= 1
        return found[::-1]


class _OffsetMap:
    """Converts between code points and the units of one encoding."""

    __slots__ = ("_marks", "_text", "_utf16")

    def __init__(self, text: str, *, utf16: bool) -> None:
        self._text = text
        self._utf16 = utf16
        marks = [0]
        for start in range(0, len(text), _STRIDE):
            marks.append(marks[-1] + self._units(text[start : start + _STRIDE]))
        self._marks = marks

    def _units(self, text: str) -> int:
        if text.isascii():
            return len(text)
        if self._utf16:
            return len(text.encode("utf-16-le", "surrogatepass")) // 2
        return len(text.encode("utf-8", "surrogatepass"))

    def forward(self, offset: int) -> int:
        if not 0 <= offset <= len(self._text):
            raise ValueError("offset is outside the document")
        block = offset // _STRIDE
        return self._marks[block] + self._units(self._text[block * _STRIDE : offset])

    def inverse(self, offset: int) -> int:
        if not 0 <= offset <= self._marks[-1]:
            raise ValueError("offset is outside the document")
        block = bisect_right(self._marks, offset) - 1
        position = min(block * _STRIDE, len(self._text))
        units = self._marks[block]
        while units < offset:
            units += self._units(self._text[position])
            position += 1
        if units != offset:
            raise ValueError("offset is inside a character")
        return position


@dataclass(frozen=True, slots=True)
class Document:
    """An original text and its known structure. The text is never changed.

    ``blocks``, ``annotations`` and ``origins`` are filled by readers such as
    the Word and PDF readers. All of their positions refer to ``text``.
    """

    text: str
    source_id: str | None = None
    blocks: tuple[Block, ...] = field(default=(), kw_only=True)
    annotations: tuple[Annotation, ...] = field(default=(), kw_only=True)
    origins: tuple[Origin, ...] = field(default=(), kw_only=True)
    issues: tuple[Issue, ...] = field(default=(), kw_only=True)
    metadata: DocAttributes = field(default=(), kw_only=True)
    _cache: dict[object, object] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("Document text must be str; to read a file, use open_document(path)")
        for name in ("blocks", "annotations", "origins", "issues"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "metadata", _freeze(self.metadata))
        size = len(self.text)
        placed: tuple[Block | Annotation | Origin, ...] = (
            *self.blocks,
            *self.annotations,
            *self.origins,
        )
        for item in placed:
            if not 0 <= item.start <= item.end <= size:
                raise ValueError("a block, annotation or origin is outside the text")
        if self.blocks:
            self._check_blocks()

    def _check_blocks(self) -> None:
        by_id = {block.id: block for block in self.blocks}
        if len(by_id) != len(self.blocks):
            raise ValueError("block ids must be unique")
        settled: set[str] = set()
        for block in self.blocks:
            trail: set[str] = set()
            current = block
            while current.id not in settled:
                if current.id in trail:
                    raise ValueError("blocks must not contain themselves")
                trail.add(current.id)
                if current.parent is None:
                    break
                parent = by_id.get(current.parent)
                if parent is None:
                    raise ValueError("a block names a parent that does not exist")
                if not (parent.start <= current.start and current.end <= parent.end):
                    raise ValueError("a block must lie inside its parent")
                current = parent
            settled |= trail

    def __repr__(self) -> str:
        return (
            f"Document(source_id={self.source_id!r}, length={len(self.text)}, "
            f"blocks={len(self.blocks)})"
        )

    def __getstate__(self) -> tuple[object, ...]:
        return (
            self.text,
            self.source_id,
            self.blocks,
            self.annotations,
            self.origins,
            self.issues,
            self.metadata,
        )

    def __setstate__(self, state: tuple[object, ...]) -> None:
        names = ("text", "source_id", "blocks", "annotations", "origins", "issues", "metadata")
        for name, value in zip(names, state, strict=True):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_cache", {})

    @property
    def sha256(self) -> str:
        """Hash of the text as UTF-8, with lone surrogates passed through."""
        found = self._cache.get("sha256")
        if not isinstance(found, str):
            found = hashlib.sha256(self.text.encode("utf-8", "surrogatepass")).hexdigest()
            self._cache["sha256"] = found
        return found

    def derived[T](self, key: str, build: Callable[[Document], T]) -> T:
        """Return ``build(self)``, worked out once and remembered for this document.

        Use a dotted key that starts with the name of your package. The result
        must depend on nothing but the document. Two threads that ask at the
        same moment may both build it.
        """
        found = self._cache.get(("derived", key), self)
        if found is self:
            found = self._cache[("derived", key)] = build(self)
        return cast("T", found)

    # Structure

    def _blocks_by_id(self) -> dict[str, Block]:
        found = self._cache.get("by_id")
        if not isinstance(found, dict):
            found = {block.id: block for block in self.blocks}
            self._cache["by_id"] = found
        return found

    def has_block(self, block_id: str) -> bool:
        """Return whether a block with this id exists."""
        return block_id in self._blocks_by_id()

    def block(self, block_id: str) -> Block:
        """Return the block with this id, or raise ``KeyError``."""
        return self._blocks_by_id()[block_id]

    def children(self, block_id: str | None) -> tuple[Block, ...]:
        """Return the direct children of a block, or the top-level blocks for ``None``."""
        found = self._cache.get("children")
        if not isinstance(found, dict):
            groups: dict[str | None, list[Block]] = {}
            for block in self.blocks:
                groups.setdefault(block.parent, []).append(block)
            self._cache["children"] = found = groups
        return tuple(found.get(block_id, ()))

    def blocks_of(self, kind: str) -> tuple[Block, ...]:
        """Return all blocks of a kind, sub-kinds included."""
        return tuple(b for b in self.blocks if b.kind == kind or b.kind.startswith(kind + "."))

    def block_at(self, start: int, end: int | None = None) -> Block | None:
        """Return the smallest block that contains a position or a span."""
        stop = start + 1 if end is None else end
        best: tuple[int, int] | None = None
        answer: Block | None = None
        # Blocks lie inside their parents, so only matching branches are followed.
        branches: list[tuple[str | None, int]] = [(None, 0)]
        while branches:
            parent, depth = branches.pop()
            for block in self._index(parent).containing(start, stop):
                rank = (block.end - block.start, -depth)
                if best is None or rank < best:
                    best, answer = rank, block
                branches.append((block.id, depth + 1))
        return answer

    def _index(self, parent: str | None) -> Intervals[Block]:
        found = self._cache.get(("index", parent))
        if not isinstance(found, Intervals):
            found = Intervals(self.children(parent))
            self._cache[("index", parent)] = found
        return found

    def origins_of(self, start: int, end: int) -> tuple[Origin, ...]:
        """Return where a span came from in the original file."""
        found = self._cache.get("origins")
        if not isinstance(found, Intervals):
            found = Intervals(self.origins)
            self._cache["origins"] = found
        return tuple(found.overlapping(start, end))

    # Offsets for callers that do not count code points

    def _offsets(self, encoding: Literal["utf8", "utf16"]) -> _OffsetMap:
        found = self._cache.get(encoding)
        if not isinstance(found, _OffsetMap):
            found = _OffsetMap(self.text, utf16=encoding == "utf16")
            self._cache[encoding] = found
        return found

    def to_utf8(self, offset: int) -> int:
        """Convert a position to a UTF-8 byte offset."""
        return self._offsets("utf8").forward(offset)

    def from_utf8(self, offset: int) -> int:
        """Convert a UTF-8 byte offset to a position."""
        return self._offsets("utf8").inverse(offset)

    def to_utf16(self, offset: int) -> int:
        """Convert a position to a UTF-16 code unit offset, as used by JavaScript."""
        return self._offsets("utf16").forward(offset)

    def from_utf16(self, offset: int) -> int:
        """Convert a UTF-16 code unit offset to a position."""
        return self._offsets("utf16").inverse(offset)


def line_starts(text: str) -> list[int]:
    """Return the position at which each line begins. Lines end at a line feed."""
    starts = [0]
    position = text.find("\n")
    while position != -1:
        starts.append(position + 1)
        position = text.find("\n", position + 1)
    return starts


def line_and_column(starts: list[int], offset: int) -> tuple[int, int]:
    """Return the 1-based line and column of a position, given ``line_starts``."""
    line = bisect_left(starts, offset + 1)
    return line, offset - starts[line - 1] + 1
