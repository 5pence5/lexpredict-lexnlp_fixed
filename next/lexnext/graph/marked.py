# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001 - quotation marks and dashes are matched on purpose
"""Changes that a document shows by striking words out and underlining others.

Many amendments attach the whole contract and say "delete the stricken text and add the
double-underlined text". ``without_struck`` takes the struck words out, so that everything
else reads the wording that is left, and ``Marks`` remembers where they stood.
``find_edits`` compares the copy, as it was before the marks, with the contract, and gives
the place of every change in it.
"""

from __future__ import annotations

import difflib
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise
from typing import Final

from lexnext.core.document import Annotation, Block, Document
from lexnext.core.document import Origin as Place
from lexnext.structure.contents import contents

type Range = tuple[int, int]


@dataclass(frozen=True, slots=True, kw_only=True)
class Marks:
    """The marked words of a text from which the struck ones were taken out."""

    struck: tuple[tuple[int, str], ...] = ()  # where each run stood, and its words
    twice: tuple[Range, ...] = ()  # words underlined twice
    once: tuple[Range, ...] = ()  # words underlined, once or twice

    def within(self, start: int, end: int) -> Marks:
        """Return the marks in a range, counted from its start."""

        def cut(ranges: Iterable[Range]) -> tuple[Range, ...]:
            return tuple(
                (max(a, start) - start, min(b, end) - start)
                for a, b in ranges
                if a < end and b > start
            )

        return Marks(
            struck=tuple((at - start, words) for at, words in self.struck if start <= at <= end),
            twice=cut(self.twice),
            once=cut(self.once),
        )

    def count(self, start: int, end: int) -> int:
        """Return how many runs of words are marked in a range."""
        runs = [at for at, _ in self.struck] + [at for at, _ in self.twice or self.once]
        return sum(start <= at < end for at in runs)

    @property
    def last(self) -> int:
        """Where the last marked words stand."""
        return max((at for at, _ in (*self.struck, *(self.twice or self.once))), default=0)

    def __bool__(self) -> bool:
        return bool(self.struck or self.twice)


def _merged(ranges: Iterable[Range]) -> list[Range]:
    out: list[Range] = []
    for start, end in sorted(ranges):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(end, out[-1][1]))
        else:
            out.append((start, end))
    return out


def _origins(places: Iterable[Place], struck: Sequence[Range]) -> Iterator[Place]:
    """Split a run wherever a deletion breaks its sequence of source offsets."""
    ends = [end for _, end in struck]
    for place in places:
        n = bisect_right(ends, place.start)
        if n == len(struck) or struck[n][0] >= place.end:
            yield place
            continue
        attrs = dict(place.attributes)
        offset = attrs.get("offset")
        if not isinstance(offset, int):
            yield place
            continue
        pos = place.start
        while pos < place.end:
            end = min(place.end, struck[n][0]) if n < len(struck) else place.end
            if pos < end:
                attrs["offset"] = offset + pos - place.start
                yield replace(place, start=pos, end=end, attributes=tuple(attrs.items()))
            if end == place.end:
                break
            pos = ends[n]
            n += 1


def without_struck(document: Document) -> tuple[Document, Marks]:
    """Return the document without the words that are struck out, and where the marks are."""
    of = {
        name: _merged(
            (a.start, a.end)
            for a in document.annotations
            if a.kind == f"emphasis.{name}" and a.start < a.end
        )
        for name in ("strike", "double_underline", "underline")
    }
    struck = of["strike"]
    starts = [start for start, _ in struck]
    gone = [0, *accumulate(end - start for start, end in struck)]

    def move(at: int) -> int:
        n = bisect_right(starts, at)
        return at - gone[n] + (max(0, struck[n - 1][1] - at) if n else 0)

    def moved(ranges: Iterable[Range]) -> tuple[Range, ...]:
        found = ((move(start), move(end)) for start, end in ranges)
        return tuple((start, end) for start, end in found if start < end)

    text = document.text
    marks = Marks(
        struck=tuple((move(start), text[start:end]) for start, end in struck),
        twice=moved(of["double_underline"]),
        once=moved(_merged([*of["underline"], *of["double_underline"]])),
    )
    if not struck:
        return document, marks
    edges = [0, *(x for pair in struck for x in pair), len(text)]

    def notes() -> Iterator[Annotation]:
        for note in document.annotations:
            if note.kind == "emphasis.strike":
                continue
            start, end = move(note.start), move(note.end)
            words = note.text
            # An existing point can hold a whole tracked deletion. Keep it, as
            # well as the author and words of a revision covered by the strike.
            if start == end and note.start < note.end:
                if note.kind.startswith("revision."):
                    words = words or text[note.start : note.end]
                elif note.kind != "comment":
                    continue
            yield replace(note, start=start, end=end, text=words)

    def shifted[T: (Block, Place)](items: Iterable[T]) -> tuple[T, ...]:
        found = (replace(x, start=move(x.start), end=move(x.end)) for x in items)
        return tuple(x for x in found if x.start < x.end)

    blocks = shifted(document.blocks)
    kept = {b.id for b in blocks}
    return (
        Document(
            "".join(text[a:b] for a, b in zip(edges[::2], edges[1::2], strict=True)),
            document.source_id,
            blocks=tuple(b if b.parent in kept else replace(b, parent=None) for b in blocks),
            annotations=tuple(notes()),
            origins=shifted(_origins(document.origins, struck)),
            issues=document.issues,
            metadata=document.metadata,
        ),
        marks,
    )


# ----------------------------------------------------------------- comparing words

_WORD: Final = re.compile(r"\w+|[^\w\s]")
_SAME: Final = str.maketrans("“”„«»‘’`´–—−", '"""""\'\'\'\'---')
_PAGE_LINE: Final = re.compile(  # a paragraph that is only a page number
    r"(?m)(?:(?<=\n\n)|(?<=\n\r\n)|\A)[^\S\n]*[-–—(\[]?\s?(?:[A-Z]-)?(?:\d{1,3}|[ivxl]{1,6})"
    r"\s?[-–—)\]]?[^\S\n]*(?=\r?\n[^\S\n]*\r?\n|\Z)"
)
_SHORT_LINE: Final = re.compile(r"(?m)^[^\S\n]*(?=[^\n]*\d)[^\s][^\n]{2,70}$")
_NUMBER: Final = re.compile(r"\d+")
_PAGE_WORD: Final = re.compile(r"\bpage\b|[\\#]|\d{6}", re.IGNORECASE)
_ON_EVERY_PAGE: Final = 5


def without_page_lines(text: str) -> str:
    """Put spaces in place of page numbers and of footers that are on every page."""

    def blank(m: re.Match[str]) -> str:
        return " " * len(m[0])

    lines = [m for m in _SHORT_LINE.finditer(text) if _PAGE_WORD.search(m[0])]
    kinds = [_NUMBER.sub("0", m[0].strip()) for m in lines]
    often = Counter(kinds)
    parts: list[str] = []
    at = 0
    for m, kind in zip(lines, kinds, strict=True):
        if often[kind] >= _ON_EVERY_PAGE:
            parts += [text[at : m.start()], blank(m)]
            at = m.end()
    parts.append(text[at:])
    return _PAGE_LINE.sub(blank, "".join(parts))


_RUNS: Final = (12, 6, 3)  # words in a row that are looked for, longest first
_SMALL: Final = 250_000  # pairs of words that are compared one by one
_LONGEST_SIDE: Final = 4_000


@dataclass(frozen=True, slots=True)
class _Words:
    text: tuple[str, ...]
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    @classmethod
    def of(cls, text: str, breaks: Iterable[int] = ()) -> _Words:
        """Read the words. One that runs over a place in ``breaks`` counts as two."""
        plain = without_page_lines(text.translate(_SAME))
        cuts = sorted({0, *breaks, len(text)})
        found = [
            (m[0], m.start(), m.end())
            for a, b in pairwise(cuts)
            for m in _WORD.finditer(plain, a, b)
        ]
        return cls(
            tuple(w.casefold() for w, _, _ in found),
            tuple(s for _, s, _ in found),
            tuple(e for _, _, e in found),
        )

    def covering(self, start: int, end: int) -> Range:
        """Return the words that a range touches."""
        return bisect_right(self.ends, start), bisect_left(self.starts, end)


def _increasing(pairs: Sequence[Range]) -> list[Range]:
    """Return the longest part of the pairs that goes up on both sides."""
    tails: list[int] = []
    last: list[int] = []
    before: list[int] = []
    for n, (_, b) in enumerate(pairs):
        at = bisect_left(tails, b)
        before.append(last[at - 1] if at else -1)
        if at == len(tails):
            tails.append(b)
            last.append(n)
        else:
            tails[at] = b
            last[at] = n
    out: list[Range] = []
    n = last[-1] if last else -1
    while n >= 0:
        out.append(pairs[n])
        n = before[n]
    return out[::-1]


def match_words(one: Sequence[str], two: Sequence[str]) -> list[int]:
    """Return, for each word of ``one``, its place in ``two``, or -1."""
    out = [-1] * len(one)
    waiting = [(0, len(one), 0, len(two), 0)]
    while waiting:
        a0, a1, b0, b1, level = waiting.pop()
        while a0 < a1 and b0 < b1 and one[a0] == two[b0]:
            out[a0] = b0
            a0, b0 = a0 + 1, b0 + 1
        while a0 < a1 and b0 < b1 and one[a1 - 1] == two[b1 - 1]:
            a1, b1 = a1 - 1, b1 - 1
            out[a1] = b1
        if a0 == a1 or b0 == b1:
            continue
        if (a1 - a0) * (b1 - b0) <= _SMALL and max(a1 - a0, b1 - b0) <= _LONGEST_SIDE:
            matcher = difflib.SequenceMatcher(None, one[a0:a1], two[b0:b1], autojunk=False)
            for a, b, size in matcher.get_matching_blocks():
                for k in range(size):
                    out[a0 + a + k] = b0 + b + k
            continue
        if level == len(_RUNS):
            continue
        size = _RUNS[level]
        there = _once(two, b0, b1, size)
        here = _once(one, a0, a1, size)
        anchors = _increasing([(at, there[run]) for run, at in here.items() if run in there])
        ends = [(a0, b0), *anchors, (a1, b1)]
        waiting.extend(
            (x[0], y[0], x[1], y[1], level if anchors else level + 1)
            for x, y in pairwise(ends)
            if x != y
        )
    return out


def _once(words: Sequence[str], start: int, end: int, size: int) -> dict[tuple[str, ...], int]:
    """Return the runs of words that stand in a range only once, in order."""
    runs = [tuple(words[k : k + size]) for k in range(start, end - size + 1)]
    count = Counter(runs)
    return {run: start + n for n, run in enumerate(runs) if count[run] == 1}


# ------------------------------------------------------------------ finding changes


@dataclass(frozen=True, slots=True)
class Edit:
    """One marked change, with its place in the contract.

    ``at`` is ``None`` when the contract does not have the words around it.
    """

    at: Range | None
    new: Range  # the new words in the copy; empty for words that only go
    struck: str = ""  # the words that go, as the copy shows them


@dataclass(frozen=True, slots=True)
class Comparison:
    """A marked copy against the contract it was made from."""

    edits: tuple[Edit, ...]
    known: float  # share of the copy's old words that the contract has
    covered: float  # share of the contract's words that the copy has
    unmarked: int  # places where the two differ and the copy marks nothing

    @property
    def placed(self) -> float:
        """The share of the changes whose place in the contract is known."""
        return sum(e.at is not None for e in self.edits) / max(1, len(self.edits))


@dataclass(slots=True)
class _Hunk:
    old: Range  # in the copy as it was before the changes
    new: Range  # in the copy without the struck words


_DIGITS_ONLY: Final = re.compile(r"[\d\W]*")


def find_edits(contract: str, copy: str, marks: Marks) -> Comparison:
    """Find every marked change of ``copy`` in ``contract``.

    ``copy`` is the text without the struck words and ``marks`` are counted from its start.
    Words underlined twice are new. Underlining also serves for titles, so words underlined
    once are new only when the contract does not have them in that place.
    """
    base = _Words.of(contract)
    added = _merged([*marks.twice, *_new_underlined(base, copy, marks)])
    added = _merged(_with_its_number(copy, marks, *new) for new in added)
    old, hunks = _before(copy, marks.struck, added)
    words = _Words.of(old, (x for h in hunks for x in h.old))
    place = match_words(words.text, base.text)
    twins = _Twins(words, base)
    edits = _worth_making(
        copy,
        [
            replace(e, at=None) if twins.are_at(words.covering(*_tight(old, *h.old))) else e
            for h in hunks
            if not _already_there(h, old, copy, words, base, place)
            for e in (_place(h, old, copy, words, base, place, contract),)
        ],
    )
    marked = set[int]()
    for hunk in hunks:
        marked.update(range(*words.covering(*hunk.old)))
    known = sum(at >= 0 for at in place) / max(1, len(place))
    reached = {at for at in place if at >= 0}
    return Comparison(
        edits,
        known,
        len(reached) / max(1, len(base.text)),
        _unmarked(place, marked, words, base),
    )


_ITS_NUMBER: Final = re.compile(
    r"\n[^\S\n]*(?P<label>(?:(?:section|article|clause)\s)?(?:\(\w{1,5}\)|\d{1,3}(?:\.\d{1,3})*"
    r"|[a-z]|[ivx]{1,5})[.)]?)\s*\Z",
    re.IGNORECASE,
)


def _with_its_number(copy: str, marks: Marks, start: int, end: int) -> Range:
    """Take the number of a new clause with it: automatic numbers are often not underlined."""
    label = _ITS_NUMBER.search(copy, max(0, start - _FEW), start)
    if label is None or not _LINE_AFTER.match(copy, end):
        return start, end
    if any(label.start() <= at <= end and _has_letters(words) for at, words in marks.struck):
        return start, end
    return label.start("label"), end


def _has_letters(words: str) -> bool:
    """Say whether there are real words, not only page numbers and file numbers."""
    return any(
        sum(c.isalpha() for c in word) > 1 and not any(c.isdigit() or c in "\\_" for c in word)
        for word in words.split()
    )


def _new_underlined(base: _Words, copy: str, marks: Marks) -> list[Range]:
    """Return the underlined words that the contract does not have in that place."""
    twice = _merged(marks.twice)
    old, hunks = _before(copy, marks.struck, twice)
    words = _Words.of(old, (x for h in hunks for x in h.old))
    place = match_words(words.text, base.text)
    out: list[Range] = []
    steps = sorted([(at, len(w)) for at, w in marks.struck] + [(b, a - b) for a, b in twice])
    ats = [at for at, _ in steps]
    sizes = [0, *accumulate(size for _, size in steps)]
    new = [a for a, _ in twice]
    for start, end in marks.once:
        n = bisect_right(new, start)
        if n and start < twice[n - 1][1]:
            continue
        shift = sizes[bisect_right(ats, start)]
        low, high = words.covering(start + shift, end + shift)
        found = [place[k] >= 0 for k in range(low, high)]
        if not found or sum(found) * 2 >= len(found):
            continue
        before = place[low - 1] if low else -1
        there = base.text[before + 1 : before + 1 + high - low]
        if there != words.text[low:high]:
            out.append((start, end))
    return out


def _before(
    copy: str, struck: Sequence[tuple[int, str]], added: Sequence[Range]
) -> tuple[str, list[_Hunk]]:
    """Return the copy as it was before the changes, and each change in both."""
    steps = sorted(
        [(at, 0, at, words) for at, words in struck] + [(a, 1, b, "") for a, b in added],
        key=lambda s: s[:2],
    )
    bare = without_page_lines(copy)
    parts: list[str] = []
    size = at = 0
    hunks: list[_Hunk] = []
    for start, _, end, words in steps:
        start = max(start, at)  # noqa: PLW2901  # struck words inside new ones
        parts.append(copy[at:start])
        size += start - at
        last = hunks[-1] if hunks else None
        if last is not None and not bare[last.new[1] : start].strip():
            between = start - last.new[1]
            last.new = (last.new[0], max(start, end))
            last.old = (last.old[0], last.old[1] + between + len(words))
        else:
            hunks.append(_Hunk((size, size + len(words)), (start, max(start, end))))
        parts.append(words)
        size += len(words)
        at = max(start, end)
    parts.append(copy[at:])
    old = "".join(parts)
    return old, [h for h in hunks if old[slice(*h.old)].split() != copy[slice(*h.new)].split()]


def _tight(text: str, start: int, end: int) -> Range:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _place(
    hunk: _Hunk,
    old: str,
    copy: str,
    words: _Words,
    base: _Words,
    place: Sequence[int],
    contract: str,
) -> Edit:
    struck = " ".join(old[slice(*hunk.old)].split())
    start, end = _tight(copy, *hunk.new)
    run = words.covering(*_tight(old, *hunk.old))
    at = _where(words, base, place, run)
    if at is None and start < end and not _has_letters(struck):
        # Old page numbers are struck out together with the words between them.
        run = (run[0], run[0]) if run[0] and place[run[0] - 1] >= 0 else (run[1], run[1])
        at = _where(words, base, place, run) or _next_line(
            base, place, run, copy, (start, end), contract
        )
    if at is None:
        return Edit(None, (start, end), struck)
    if at[0] < at[1]:
        if start == end:
            at = _with_a_space(contract, *at)
        return Edit(at, (start, end), struck)
    # Only new words. They bring the space that is on one side of them.
    if start and not copy[start - 1].isspace():
        return Edit(at, (start, end))
    here = at[0]
    while here < len(contract) and contract[here].isspace():
        here += 1
    if here < len(contract) and (here > at[0] or end == len(copy) or copy[end].isspace()):
        while end < len(copy) and copy[end].isspace():
            end += 1
        return Edit((here, here), (start, end))
    while start and copy[start - 1].isspace():
        start -= 1
    return Edit(at, (start, end))


def _already_there(
    hunk: _Hunk, old: str, copy: str, words: _Words, base: _Words, place: Sequence[int]
) -> bool:
    """Return whether the contract has the new words in that place, from an earlier change."""
    low, high = words.covering(*_tight(old, *hunk.old))
    new = _Words.of(copy[slice(*hunk.new)]).text
    before = place[low - 1] if low else -1
    if low < high or not new or before < 0:
        return False
    return base.text[before + 1 : before + 1 + len(new)] == new


class _Twins:
    """Finds places that the contract has more often than the copy, so either could be meant."""

    def __init__(self, words: _Words, base: _Words) -> None:
        self._words = words.text
        self._copy = self._joined(words.text)
        self._base = self._joined(base.text)

    @staticmethod
    def _joined(words: Sequence[str]) -> str:
        return " " + "  ".join(words) + " "  # two spaces, so that runs side by side both count

    def are_at(self, run: Range) -> bool:
        for near in _AROUND:
            around = self._joined(self._words[max(0, run[0] - near) : run[1] + near])
            if there := self._base.count(around):
                return there > self._copy.count(around)
        return False


_AROUND: Final = (20, 8)  # words on each side of a change
_ALIKE: Final = 0.8
_NEAR: Final = 12


def _where(words: _Words, base: _Words, place: Sequence[int], run: Range) -> Range | None:
    """Find where a run of the copy's old words stands in the contract.

    An empty run gives the end of the word before it.
    """
    low, high = run
    found = place[low:high]
    if found and found[0] >= 0 and list(found) == list(range(found[0], found[0] + high - low)):
        return base.starts[found[0]], base.ends[found[-1]]
    left, right = low - 1, high
    while left >= 0 and place[left] < 0 and low - left <= _NEAR:
        left -= 1
    while right < len(place) and place[right] < 0 and right - high <= _NEAR:
        right += 1
    first = place[left] if left >= 0 else -1
    last = place[right] if right < len(place) else len(base.text)
    if (left >= 0 and first < 0) or not first < last:
        return None
    if left == low - 1 and right == high and low == high:
        return (base.ends[first], base.ends[first]) if last == first + 1 and first >= 0 else None
    here = range(first + 1, last)
    if len(here) > 3 * (right - left) + _NEAR:
        return None
    if low == high and all(
        not w.isalnum() for w in (*words.text[left + 1 : right], *(base.text[k] for k in here))
    ):  # they differ in a comma there; the new words go behind the word before it
        return (base.ends[first], base.ends[first]) if first >= 0 else None
    # The same letters may be cut into words in another way: "Lender" and a struck "s".
    if "".join(words.text[left + 1 : right]) == "".join(base.text[k] for k in here):
        before = sum(map(len, words.text[left + 1 : low]))
        size = sum(map(len, words.text[low:high]))
        start = _after(base, here, before, begin=high > low)
        end = _after(base, here, before + size, begin=False)
        return (start, end) if start is not None and end is not None else None
    if left == low - 1 and right == high and here and high > low:
        alike = difflib.SequenceMatcher(
            None, words.text[low:high], base.text[first + 1 : last], autojunk=False
        )
        if alike.ratio() >= _ALIKE:
            return base.starts[first + 1], base.ends[last - 1]
    return None


def _next_line(
    base: _Words,
    place: Sequence[int],
    run: Range,
    copy: str,
    new: Range,
    contract: str,
) -> Range | None:
    """Find the place of whole new lines from the line before or the line after them."""
    before = place[run[0] - 1] if run[0] else -1
    after = place[run[1]] if run[1] < len(place) else -1
    opens = _LINE_BEFORE.search(copy, max(0, new[0] - _FEW), new[0])
    closes = _LINE_AFTER.match(copy, new[1])
    if before >= 0 and (opens or closes):
        at = base.ends[before]
        if _LINE_AFTER.match(contract, at):
            return at, at
    if after >= 0 and (opens or closes):
        at = base.starts[after]
        if _LINE_BEFORE.search(contract, max(0, at - _FEW), at):
            return at, at
    return None


_FEW: Final = 40
_LINE_BEFORE: Final = re.compile(r"\n\s*\Z")
_LINE_AFTER: Final = re.compile(r"\s*(?:\n|\Z)")


def _after(base: _Words, here: range, letters: int, *, begin: bool) -> int | None:
    """Return the place in the contract after some letters of a run of its words."""
    if not letters and here:
        return base.starts[here[0]] if begin else base.ends[here[0] - 1] if here[0] else 0
    for k in here:
        size = len(base.text[k])
        if letters < size or (letters == size and not begin):
            return base.starts[k] + letters
        letters -= size
    return None


_PAGE: Final = re.compile(r"[\divxl\s.-]{0,12}", re.IGNORECASE)
_FILE_NUMBER: Final = re.compile(r"(?=.*\d)[\w\\/.#-]*(?:\s[vV]?\d{1,3})?")
_REPEATED: Final = 4


def _worth_making(copy: str, edits: Sequence[Edit]) -> tuple[Edit, ...]:
    """Leave out page numbers in a table of contents, and the file number on every page."""
    listed = contents(copy)
    starts = [start for start, _ in listed]
    often = Counter((e.struck, copy[slice(*e.new)]) for e in edits)

    def is_furniture(e: Edit) -> bool:
        words = copy[slice(*e.new)]
        if not (_PAGE.fullmatch(words) and _PAGE.fullmatch(e.struck)):
            numbers = _FILE_NUMBER.fullmatch(words) and _FILE_NUMBER.fullmatch(e.struck)
            return e.at is None and bool(numbers) and often[e.struck, words] >= _REPEATED
        n = bisect_right(starts, e.new[0])
        return bool(n) and e.new[1] <= listed[n - 1][1] + _LAST_PAGE

    return tuple(e for e in edits if not is_furniture(e))


_LAST_PAGE: Final = 12


def _with_a_space(text: str, start: int, end: int) -> Range:
    """Take the space on one side away together with the words."""
    if end < len(text) and text[end].isspace() and (not start or text[start - 1].isspace()):
        while end < len(text) and text[end].isspace():
            end += 1
    elif start and text[start - 1] in " \t" and (end == len(text) or not text[end].isalnum()):
        while start and text[start - 1] in " \t":
            start -= 1
    return start, end


def _unmarked(place: Sequence[int], marked: set[int], words: _Words, base: _Words) -> int:
    """Count the places where the two differ without a mark, page numbers left out."""
    count = 0
    previous, run = -1, list[str]()
    for n, at in enumerate(place):
        if at < 0:
            if n not in marked:
                run.append(words.text[n])
            continue
        skipped = base.text[previous + 1 : at]
        if any(not _DIGITS_ONLY.fullmatch(w) for w in (*run, *skipped)):
            count += 1
        previous, run = at, []
    return count
