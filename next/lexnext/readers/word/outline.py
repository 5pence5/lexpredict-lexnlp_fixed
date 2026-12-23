"""Decides which clause each paragraph belongs to.

Word stores paragraphs in a row and no tree. Three signals show the tree: the levels of a list,
the numbers themselves, and the indents. They are used in that order of trust.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, TypeGuard

from lexnext.readers.word.labels import Reading, Shape
from lexnext.readers.word.numbering import join_labels, strip_period

_SLACK: Final = 120
"""Indents closer than this, in twentieths of a point, count as equal."""
_AHEAD: Final = 60
"""How many later numbers may help to place one."""
MAX_DEPTH: Final = 40
"""Word has nine list levels, so a deeper tree is a mistake or an attack."""


@dataclass(slots=True)
class Entry:
    """What placing a numbered paragraph depends on."""

    text: str
    """The printed number."""
    readings: tuple[Reading, ...]
    list_id: int | None = None
    level: int = 0
    complete: bool = False
    """Whether the number shows its parents, as ``2.1`` does and ``(a)`` does not."""
    number_left: int = 0
    text_left: int = 0
    outline: int | None = None
    look: tuple[str, bool] = ("", False)
    """The style of the paragraph, and whether all of it is bold or in capitals."""
    order: int = -1
    """Its place among the numbered paragraphs of the story."""
    titled: bool = False
    """Whether an unnumbered heading stands between it and the number before it."""

    def is_title(self) -> bool:
        """Return whether the paragraph looks like a title."""
        return self.outline is not None or self.look[1]


@dataclass(slots=True)
class Open:
    """A clause or attachment that can still receive children."""

    node: int
    shape: Shape | None
    value: tuple[int, ...]
    full: str
    list_id: int | None = None
    level: int = 0
    number_left: int = 0
    text_left: int = 0
    outline: int | None = None
    look: tuple[str, bool] = ("", False)
    attachment: str | None = None
    bare: bool = False
    """Whether it has only a title so far, so that the next text belongs to it."""

    def is_title(self) -> bool:
        """Return whether the paragraph that opened it looks like a title."""
        return self.outline is not None or self.look[1]


@dataclass(frozen=True, slots=True)
class Placement:
    """Where a numbered paragraph goes."""

    keep: int
    """How many open clauses stay open. The last of them is the parent."""
    reading: Reading
    full: str
    value: tuple[int, ...]


@dataclass(slots=True)
class Outline:
    """The clauses that are open at one point of a story."""

    stack: list[Open] = field(default_factory=list)
    context: Open | None = None
    """The clause around this story, for a table cell inside a numbered row."""
    entries: list[Entry] = field(default_factory=list)
    """All numbered paragraphs of the story, so that a number can be judged by what follows it."""
    _homes: dict[int, tuple[int, int]] = field(default_factory=dict)
    """For each list and its level, the node its last clause was put under."""

    def _floor(self) -> int:
        """Return how many entries only another attachment may close."""
        count = 0
        for index, item in enumerate(self.stack, 1):
            if item.attachment is not None:
                count = index
        return count

    def attached(self) -> int:
        """Return how many clauses only another attachment, or a higher title, may close."""
        return self._floor()

    def parent(self) -> int | None:
        """Return the innermost open clause."""
        return self.stack[-1].node if self.stack else None

    def cut(self, keep: int) -> None:
        """Close all but the outermost ``keep`` clauses."""
        del self.stack[keep:]

    def place(self, entry: Entry) -> Placement:
        """Work out the parent of a numbered paragraph. Changes nothing."""
        reading = self._read(entry)
        keep = min(self._find(entry, reading), MAX_DEPTH)
        parent = self.stack[keep - 1] if keep else self.context
        own = entry.text.strip()
        if (
            parent is None
            or parent.attachment is not None
            or entry.complete
            or parent.shape is None
        ):
            return Placement(keep, reading, strip_period(own), reading.value)
        same_list = entry.list_id is not None and entry.list_id == parent.list_id
        dressed = reading.shape.numeral != "decimal" or reading.shape.dress in {"()", ")"}
        if reading.shape.rank or not (same_list or dressed) or parent.shape.rank in {1, 2}:
            return Placement(keep, reading, strip_period(own), reading.value)
        full = strip_period(join_labels(parent.full + _tail(parent), own))
        return Placement(keep, reading, full, (*parent.value, *reading.value[-1:]))

    def push(self, entry: Entry, placement: Placement, node: int) -> None:
        """Open a clause."""
        self.cut(placement.keep)
        if self.stack:
            self.stack[-1].bare = False
        if entry.list_id is not None:
            above = self.stack[-1].node if self.stack else -1
            self._homes[entry.list_id] = (entry.level, above)
        self.stack.append(
            Open(
                node,
                placement.reading.shape,
                placement.value,
                placement.full,
                entry.list_id,
                entry.level,
                entry.number_left,
                entry.text_left,
                entry.outline,
                entry.look,
            )
        )

    def attach(
        self, word: str, value: tuple[int, ...], node: int, keep: int, outline: int | None = None
    ) -> None:
        """Open a schedule, exhibit, annex or appendix."""
        self.cut(keep)
        self._homes.clear()
        self.stack.append(Open(node, None, value, "", attachment=word, outline=outline))

    def attachment_depth(self, word: str, value: tuple[int, ...]) -> int:
        """Return how many attachments stay open when this one begins."""
        opened = [(i, item) for i, item in enumerate(self.stack) if item.attachment is not None]
        for index, item in opened:
            if item.attachment == word:
                return index
        # An annex inside a schedule starts its own count. A later one of another kind
        # that goes on counting stands beside it.
        if opened and word != "schedule" and value == (1,):
            return opened[-1][0] + 1
        return 0

    def _read(self, entry: Entry) -> Reading:
        """Choose between a letter and a Roman number by what came before and what follows."""
        if len(entry.readings) == 1:
            return entry.readings[0]
        follows = self._next_like(entry)
        going_on = [
            reading
            for item in reversed(self.stack)
            for reading in entry.readings
            if is_alike(item.shape, reading.shape) and item.value[-1:] == (reading.value[-1] - 1,)
        ]
        for reading in going_on:
            if reading in follows or not follows:
                return reading
        if going_on and not any(reading.value == (1,) for reading in follows):
            return going_on[0]
        return follows[0] if follows else entry.readings[0]

    def _next_like(self, entry: Entry) -> list[Reading]:
        """Return the readings that a later number goes on from, as (ii) does from (i)."""
        for later in self._later(entry):
            found = [
                reading
                for reading in entry.readings
                for other in later.readings
                if is_alike(other.shape, reading.shape) and other.value == (reading.value[-1] + 1,)
            ]
            if found:
                return found
        return []

    def _later(self, entry: Entry) -> list[Entry]:
        if entry.order < 0:
            return []
        return self.entries[entry.order + 1 : entry.order + 1 + _AHEAD]

    def _find(self, entry: Entry, reading: Reading) -> int:
        floor = self._floor()
        deeper: int | None = None
        if entry.list_id is not None:
            found, deeper = self._by_list(entry, floor)
            if found is not None:
                return found
        for found in (
            self._by_number(reading, floor),
            self._by_count(entry, reading, floor),
            deeper,
            self._by_start(entry, reading, floor),
        ):
            if found is not None:
                return found
        found = self._by_shape(entry, reading, floor)
        if found is not None:
            return found
        above = self.stack[-1] if len(self.stack) > floor else None
        if (
            above is not None
            and reading.value == (1,)
            and is_small(reading.shape)
            and entry.outline is not None
            and entry.outline == above.outline
            and is_main(above.shape)
            and len(above.value) > 1
        ):
            return len(self.stack)  # (a) under 8.7, when one style serves for both.
        if entry.outline is not None and any(
            o.outline is not None and o.outline != entry.outline for o in self.stack[floor:]
        ):
            keep = len(self.stack)
            while keep > floor:
                outline = self.stack[keep - 1].outline
                if outline is not None and outline < entry.outline:
                    break
                keep -= 1
            return keep
        return self._by_indent(entry, reading, floor)

    def _by_list(self, entry: Entry, floor: int) -> tuple[int | None, int | None]:
        """Put a list item under the level above it, or beside its own level.

        The second result stands in when only deeper items of the list are open.
        """
        lowest: int | None = None
        for index in range(len(self.stack) - 1, floor - 1, -1):
            item = self.stack[index]
            if item.list_id != entry.list_id:
                continue
            if item.level < entry.level:
                return index + 1, None
            lowest = index
            if item.level == entry.level:
                return index, None
        if lowest is not None:
            return None, lowest
        home = self._homes.get(entry.list_id if entry.list_id is not None else -1)
        if home is not None and home[0] == entry.level and entry.readings[0].value[-1:] != (1,):
            for index in range(floor, len(self.stack)):
                if self.stack[index].node == home[1]:
                    return index + 1, None
        return None, None

    def _by_number(self, reading: Reading, floor: int) -> int | None:
        """Put 2.1 under 2, and beside 2.2."""
        if len(reading.value) < 2:
            return None
        best: tuple[int, int] | None = None
        for index in range(len(self.stack) - 1, floor - 1, -1):
            item = self.stack[index]
            if item.shape is None or item.shape.numeral not in {"decimal", "ROMAN", "LETTER"}:
                continue
            size = len(item.value)
            if best is not None and size <= best[0]:
                continue  # 2.4.2 goes beside 2.4.1, whatever small list stands between them.
            if size < len(reading.value) and item.value == reading.value[:size]:
                best = size, index + 1
            elif size == len(reading.value) and item.value[:-1] == reading.value[:-1]:
                best = size, index
        if best is not None:
            return best[1]
        # 13.1 ends clause 12, even when clause 13 has no paragraph of its own.
        for index in range(floor, len(self.stack)):
            item = self.stack[index]
            article = item.shape is not None and item.shape.rank > 2
            if (is_main(item.shape) or article) and item.value != reading.value[: len(item.value)]:
                return index
        return None

    def _by_count(self, entry: Entry, reading: Reading, floor: int) -> int | None:
        """Put clause 3 beside clause 2, even when another list or hand wrote it."""
        if len(reading.value) != 1 or reading.shape.rank:
            return None
        best: tuple[int, int] | None = None
        for index in range(len(self.stack) - 1, floor - 1, -1):
            item = self.stack[index]
            if item.shape is None or item.value[-1:] != (reading.value[0] - 1,):
                continue
            if is_main(reading.shape) and len(item.value) != 1:
                continue
            beside = abs(item.number_left - entry.number_left) <= _SLACK
            likeness = 4 * is_alike(item.shape, reading.shape) + 2 * beside
            likeness += item.look == entry.look
            if likeness < 4 and not _is_slip(item, entry, reading.shape):
                continue
            if best is None or likeness > best[0]:
                best = likeness, index
        if best is not None:
            return best[1]
        if (
            is_main(reading.shape)
            and reading.value == (1,)
            and all(is_small(item.shape) for item in self.stack[floor:])
            and not self._returns_to(entry, reading, floor)
        ):
            return floor  # Parties (1) and (2) or recitals (A) and (B) never hold clause 1.
        return None

    def _by_start(self, entry: Entry, reading: Reading, floor: int) -> int | None:
        """Tell a new list inside the open clause from a count that begins again beside it."""
        if reading.value != (1,) or reading.shape.rank:
            return None
        opened = self.stack[floor:]
        untitled = not is_small(reading.shape) and not any(item.is_title() for item in opened)
        if entry.list_id is not None or entry.titled:
            return floor if untitled and entry.is_title() else None
        if self._returns_to(entry, reading, floor) is not None:
            return len(self.stack)
        if untitled and entry.is_title():
            return floor
        for index in range(len(self.stack) - 1, floor - 1, -1):
            item = self.stack[index]
            if is_alike(item.shape, reading.shape):
                further = entry.number_left > item.number_left + _SLACK
                alike = item.look == entry.look or (
                    entry.outline is not None and item.outline == entry.outline
                )
                alike = alike or is_small(reading.shape)
                return len(self.stack) if further or not alike else None
        return None

    def _returns_to(self, entry: Entry, reading: Reading, floor: int) -> int | None:
        """Return the open clause whose count goes on after the list that starts here.

        After clause 5 the numbers 1, 2 and 6 show that 1 and 2 are parts of clause 5.
        """
        opened = {
            item.value[-1]: index
            for index, item in enumerate(self.stack[floor:], floor)
            if item.value and is_alike(item.shape, reading.shape)
        }
        last = 1
        for later in self._later(entry) if opened else ():
            for other in later.readings:
                if len(other.value) != 1 or not is_alike(other.shape, reading.shape):
                    continue
                value = other.value[0]
                if value - 1 in opened and value != last + 1:
                    return opened[value - 1]
                if value not in {1, last + 1}:
                    return None
                last = value
                break
        return None

    def _by_shape(self, entry: Entry, reading: Reading, floor: int) -> int | None:
        """Put a number beside the last one that looks the same."""
        for index in range(len(self.stack) - 1, floor - 1, -1):
            item = self.stack[index]
            if item.shape != reading.shape:
                continue
            follows = item.value[-1:] == (reading.value[-1] - 1,)
            if entry.number_left > item.number_left + _SLACK and not follows:
                return None
            return index
        rank = reading.shape.rank
        if rank:
            for index in range(floor, len(self.stack)):
                shape = self.stack[index].shape
                if shape is not None and shape.rank == rank:
                    return index
            keep = len(self.stack)
            while keep > floor:
                shape = self.stack[keep - 1].shape
                if shape is not None and 0 < shape.rank < rank:
                    break
                chapter = shape is not None and shape.numeral in {"ROMAN", "LETTER"}
                if chapter and rank > 2 and self.stack[keep - 1].is_title():
                    break  # II. OBLIGATIONS holds Article 5.
                keep -= 1
            return keep
        return None

    def _by_indent(self, entry: Entry, reading: Reading, floor: int) -> int:
        small = is_small(reading.shape)
        keep = len(self.stack)
        while keep > floor:
            item = self.stack[keep - 1]
            if keep - 1 == floor and is_small(item.shape):
                beside = abs(item.number_left - entry.number_left) <= _SLACK
                recital = reading.shape.numeral == "LETTER" and item.shape.numeral == "decimal"
                if not small or (recital and beside and reading.value[-1:] == (1,)):
                    keep -= 1  # Parties, (1) and (2), hold neither clause 1 nor recital (A).
                    continue
            if item.number_left <= entry.number_left + _SLACK or item.shape is None:
                break
            if item.shape.rank:
                break
            if small and not is_small(item.shape) and item.shape.numeral == "decimal":
                break  # (a) always belongs to the numbered clause above it.
            keep -= 1
        return keep

    def keep_for_text(self, left: int, *, closes_list: bool = False) -> int:
        """Return how many clauses stay open for an unnumbered paragraph.

        ``closes_list`` says that its words end the sentence that the list before it is part of.
        """
        floor = self._floor()
        if closes_list and len(self.stack) > floor + 1:
            last = self.stack[-1]
            hangs = last.text_left > last.number_left + _SLACK and left + _SLACK >= last.text_left
            if is_small(last.shape) and not hangs:
                return len(self.stack) - 1
        if len(self.stack) > floor and self.stack[-1].bare:
            return len(self.stack)
        for index in range(len(self.stack) - 1, floor - 1, -1):
            if self.stack[index].text_left <= left + _SLACK:
                return index + 1
        # Text at the margin continues the main clause, whose number merely hangs further in.
        return min(floor + 1, len(self.stack))

    def keep_for_table(self, left: int, *, introduced: bool) -> int:
        """Return how many clauses stay open for a table.

        A table that nothing leads up to does not belong to the clause just above it.
        """
        everything = len(self.stack)
        if introduced or not everything or self.stack[-1].bare:
            return everything
        keep = self.keep_for_text(left)
        beside = self.stack[-1].text_left > left + _SLACK
        return keep - 1 if keep == everything and beside and keep > self._floor() else keep

    def add_text(self, left: int) -> None:
        """Note that the innermost clause now has text, and where that text begins."""
        if self.stack:
            item = self.stack[-1]
            if item.bare:
                item.text_left = min(item.text_left, left)
                item.bare = False

    def keep_for_subheading(self) -> int:
        """Return how many clauses stay open for a heading over a list of small numbers."""
        keep = len(self.stack)
        while keep > self._floor() and is_small(self.stack[keep - 1].shape):
            keep -= 1
        return keep

    def keep_for_heading(self, outline: int | None) -> int:
        """Return how many clauses stay open for an unnumbered heading."""
        for index, item in enumerate(self.stack):
            higher = outline is not None and item.outline is not None and outline < item.outline
            if item.attachment is not None and higher:
                return index  # A title above the title of an annex ends the annex.
        keep = len(self.stack)
        floor = self._floor()
        while keep > floor:
            level = self.stack[keep - 1].outline
            if outline is not None and level is not None and level < outline:
                break
            keep -= 1
        return keep


def is_main(shape: Shape | None) -> bool:
    """Return whether a number looks like that of a main clause, such as ``2.`` or ``2.1``."""
    return (
        shape is not None
        and shape.numeral == "decimal"
        and not shape.rank
        and shape.dress not in {"()", ")"}
    )


def is_alike(shape: Shape | None, other: Shape) -> bool:
    """Return whether two numbers can belong to one count, as ``3.`` and ``4`` or ``b)`` can."""
    return (
        shape is not None
        and not shape.rank
        and shape.numeral == other.numeral
        and (shape.dress == "()") == (other.dress == "()")
    )


def _is_slip(item: Open, entry: Entry, shape: Shape) -> bool:
    """Return whether a count goes on in other dress: (c) after b), or a title 6. after Art. 5."""
    if item.shape is None or item.shape.numeral != shape.numeral:
        return False
    if is_small(item.shape) and is_small(shape):
        return True
    return is_main(shape) and item.shape.rank > 2 and item.look[1] and entry.look[1]


def is_small(shape: Shape | None) -> TypeGuard[Shape]:
    """Return whether a number looks like that of a sub-clause, such as ``(a)``."""
    if shape is None or shape.rank:
        return False
    return shape.dress in {"()", ")"} or shape.numeral in {"letter", "roman"}


def _tail(parent: Open) -> str:
    """Give back the full stop between ``1`` and ``a``."""
    return "." if parent.shape is not None and parent.shape.dress == "." else ""
