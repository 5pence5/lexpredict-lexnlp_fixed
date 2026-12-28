"""Turns lines in reading order into paragraphs, headings, clauses and notes."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Final

from ._labels import Found, Hint, Reading, decode, readings
from ._page import Line, Table, Word, middle

_LEADERS: Final = re.compile(r"(?:\.\s?){5,}|\u2026{2,}|_{8,}\s*\d+$")
_ENTRY_END: Final = re.compile(r"(?:^|[\s.\u2026])(?:\d{1,3}|[ivxl]{1,6}|[A-Z]-?\d{1,3})$")
_CONTENTS: Final = re.compile(
    r"\W*(?:table of )?contents(?: page)?\W*$|\W*index\W*$", re.IGNORECASE
)
_NOTE: Final = re.compile(
    r"(?P<mark>\d{1,3}|[*\u2020\u2021\u00a7]{1,3})(?=\s|[A-Z(\"\u201c\u2018]|$)"
)
_LIST_END: Final = re.compile(r"(?:^|[;:,]\s)(?:and|or|and/or|but)$")
_UNFINISHED: Final = re.compile(
    r"\b(?:the|a|an|of|to|in|with|by|for|from|under|section|sections|clause|clauses|schedule|"
    r"exhibit|article|paragraph|paragraphs|and|or|this|such|any|its|their|on|at|per|no)$",
    re.IGNORECASE,
)
_FINAL: Final = tuple(".;:?!")
_OPENERS: Final = "\"'\u201c\u2018([\u2022\u25cf\u25aa\u2013-"
_GLUED: Final = re.compile(r".*[a-z)\"\u201d][.,;:]?(?P<mark>[1-9]\d?)")
_BULLET: Final = re.compile(
    r"[\u2022\u25cf\u25aa\u25e6\u00b7\uf0b7\u2023\u25ab\u25a0\u27a2](?:\s|$)|[o\u2013*-]\s"
)
_SMALL_TEXT: Final = (
    "a an and as at by for from in into nor of on or over per the to under upon via with within "
    "without"
)
_SMALL: Final = frozenset(_SMALL_TEXT.split())
_NOT_TITLE: Final = re.compile(
    r"^[\"\u201c\u2018']|\b(?:means|shall|will|is|are|was|has|have|may|must)\b"
)


@dataclass(slots=True, eq=False)
class Label:
    """A decoded label with the words it is made of."""

    found: Found
    key: int
    words: int
    """How many words of the paragraph belong to the label."""
    chars: int
    """How many characters of the next word belong to it too, as in ``(a)actual``."""


@dataclass(slots=True, eq=False)
class Paragraph:
    """Lines that belong together."""

    lines: list[Line]
    labels: list[Label] = field(default_factory=list)
    kind: str = "paragraph"
    title: int = 0
    """How many words after the label are the heading of the clause."""
    title_of_previous: bool = False
    """Whether this whole paragraph is the heading of the label before it."""

    @property
    def text(self) -> str:
        """All words, with single spaces."""
        return " ".join(line.text for line in self.lines)

    @property
    def words(self) -> list[Word]:
        """All words in order."""
        return [w for line in self.lines for w in line.words]

    @property
    def x(self) -> float:
        """Left edge of the leftmost line, from the edge of the column."""
        return min(line.x0 - line.left for line in self.lines) / max(1.0, self.lines[0].size)


@dataclass(slots=True, eq=False)
class Note:
    """A footnote."""

    mark: str
    lines: list[Line]
    page: int


@dataclass(slots=True, eq=False)
class Flow:
    """The content of consecutive pages in reading order."""

    first_page: int
    last_page: int
    items: list[Paragraph | Table]
    notes: list[Note]
    found: list[Found]


def read_flows(regions: Sequence[Sequence[Line | Table]]) -> list[Flow]:
    """Never infer a sentence, table or clause across missing or reordered pages."""
    flows: list[Flow] = []
    run: list[Sequence[Line | Table]] = []
    last = 0
    for region in regions:
        if not region:
            continue
        page = region[0].page
        if run and page != last and page != last + 1:
            flows.append(_read_flow(run))
            run = []
        run.append(region)
        last = page
    if run:
        flows.append(_read_flow(run))
    return flows


def _read_flow(regions: Sequence[Sequence[Line | Table]]) -> Flow:
    """Work out paragraphs, headings, clause numbers and footnotes."""
    # Joining two tables changes the page number of the first.
    first, last = regions[0][0].page, regions[-1][0].page
    lines_of_all = [i for region in regions for i in region if isinstance(i, Line)]
    body_size = _body_size(lines_of_all)
    marks = {w.text.strip("()[]") for line in lines_of_all for w in line.words[1:] if w.raised} | {
        m for line in lines_of_all for w in line.words if (m := _glued_mark(w))
    }
    notes: list[Note] = []
    stream: list[Line | Table] = []
    last_mark = "0"
    for number, region in enumerate(regions):
        kept, taken = _take_notes(list(region), body_size, marks | _next_mark(last_mark))
        _split_marks(kept, {n.mark for n in taken})
        notes += taken
        last_mark = notes[-1].mark if notes else "0"
        for item in kept:
            if isinstance(item, Line):
                item.region = number
            stream.append(item)
    stream = _joined_tables(stream)
    _share_leading(regions)

    lines = [i for i in stream if isinstance(i, Line)]
    _find_centred(lines)
    contents = _contents(lines)
    before = _before(stream)
    for index in range(1, len(lines)):
        if index - 1 in contents and index not in contents:
            before[index] = None
    hints: list[Hint] = []
    counted = _counted(lines)
    alternatives = _supported_labels(lines)
    for index, line in enumerate(lines):
        chance = _chance(before[index], line)
        if index in counted:
            chance = max(chance, 0.8)
        hints.append(
            Hint(
                line.text,
                chance,
                (line.x0 - line.left) / max(1.0, line.size),
                _stands_out(line, body_size),
                scanned=line.words[0].confidence is not None,
                introduced=index > 0 and lines[index - 1].text.endswith((":", ":-")),
                fenced=index in contents,
                alternative=alternatives.get(index),
            )
        )
    found = decode(hints)
    items = _paragraphs(stream, before, hints, found, contents)
    _find_titles(items, body_size)
    return Flow(first, last, items, notes, found)


_COUNTED: Final = re.compile(r"\(?(\d{1,3})[.)]\s")


def _supported_labels(lines: Sequence[Line]) -> dict[int, Reading]:
    """Offer a disputed number to the decoder only in an uninterrupted count.

    For 1., 2.1, 3. the second reader's 2. may be right. In 1., 2.1,
    2.2, 3. it has no such support. Keep the printed words either way.
    """
    if not any(line.words[0].other for line in lines):
        return {}
    numbered = [
        i
        for i, line in enumerate(lines)
        if re.fullmatch(r"\d{1,3}(?:\.\d{1,3})*\.?", line.words[0].text)
    ]
    out = {}
    for left, index, right in zip(numbered, numbered[1:], numbered[2:], strict=False):
        line = lines[index]
        word = line.words[0]
        if not word.other or not re.fullmatch(r"\d{1,3}\.", word.other):
            continue
        if not word.text.startswith(word.other) or word.text == word.other:
            continue
        n = int(word.other[:-1])
        if lines[left].words[0].text != f"{n - 1}." or lines[right].words[0].text != f"{n + 1}.":
            continue
        if any(
            lines[i].region != line.region or abs(lines[i].x0 - line.x0) > 1.5
            for i in (left, right)
        ):
            continue
        out[index] = Reading("1", (n,), word.text, len(word.text), str(n), 0.8, repaired=True)
    return out


def _counted(lines: Sequence[Line]) -> set[int]:
    """Find lines that begin with 1, 2, 3 and so on, one below the other."""
    out: set[int] = set()
    runs: list[list[tuple[int, int]]] = []
    for index, line in enumerate(lines):
        if not (m := _COUNTED.match(line.text)):
            continue
        value = int(m[1])
        for run in reversed(runs[-3:]):
            last = lines[run[-1][0]]
            same_column = last.region != line.region or abs(last.x0 - line.x0) < 1.5
            if run[-1][1] + 1 == value and same_column:
                run.append((index, value))
                break
        else:
            runs.append([(index, value)])
    for run in runs:
        if len(run) > 3:
            out |= {index for index, _ in run}
    return out


def _body_size(lines: Sequence[Line]) -> float:
    sizes: list[float] = []
    for line in lines:
        sizes += [round(line.size, 1)] * len(line.words)
    if not sizes:
        return 10.0
    # Long footnotes can have more words than the text above them.
    usual = middle(sizes)
    large = [s for s in set(sizes) if s > usual and sizes.count(s) > 0.2 * len(sizes)]
    return max(large, default=usual)


def _share_leading(regions: Sequence[Sequence[Line | Table]]) -> None:
    """Give columns with few lines the line distance of the rest of the document."""
    groups = [[i for i in region if isinstance(i, Line)] for region in regions]
    ratios = [line.leading / line.size for g in groups if len(g) >= 8 for line in g]
    if not ratios:
        return
    usual = middle(ratios)
    for group in groups:
        if len(group) < 8:
            for line in group:
                line.leading = usual * line.size


def _glued_mark(word: Word) -> str | None:
    """Return the footnote number that OCR reads as the end of a word, as in ``sum.1``."""
    if word.confidence is None:
        return None
    found = _GLUED.fullmatch(word.text)
    return found["mark"] if found else None


def _split_marks(region: Sequence[Line | Table], marks: set[str]) -> None:
    """Take the footnote numbers off the words that they were read with."""
    for item in region:
        if not marks or isinstance(item, Table):
            continue
        words: list[Word] = []
        for word in item.words:
            mark = _glued_mark(word)
            words.append(word)
            if mark in marks and mark is not None:
                cut = word.x1 - (word.x1 - word.x0) * len(mark) / len(word.text)
                tail = replace(word, text=mark, x0=cut, raised=True)
                word.text, word.x1 = word.text[: -len(mark)], cut
                words.append(tail)
        item.words = words


# Footnotes


def _take_notes(
    region: list[Line | Table], body_size: float, marks: set[str]
) -> tuple[list[Line | Table], list[Note]]:
    """Split off the footnotes at the bottom of a column."""
    start = len(region)
    small = False
    for index in range(len(region) - 1, -1, -1):
        item = region[index]
        if isinstance(item, Table) or middle([w.size for w in item.words]) > 0.93 * body_size:
            break
        mark = _note_mark(item)
        if mark and (item.words[0].raised or mark in marks):
            start = index
            small = True
    if not small:
        return region, []
    # A page in small print can be numbered like notes, but notes do not fill a page.
    if not any(_is_raised_note(i) for i in region[start:]) and start < 0.4 * len(region):
        return region, []
    notes: list[Note] = []
    for item in region[start:]:
        if isinstance(item, Table):
            continue
        mark = _note_mark(item)
        expected = not notes or not mark or not mark.isdigit() or not notes[-1].mark.isdigit()
        if mark and (expected or int(mark) == int(notes[-1].mark) + 1):
            notes.append(Note(mark, [_without(item, mark)], item.page))
        else:
            notes[-1].lines.append(item)
    return region[:start], notes


def _is_raised_note(item: Line | Table) -> bool:
    return isinstance(item, Line) and item.words[0].raised


def _next_mark(mark: str) -> set[str]:
    """Return the number that the next footnote should have, even if its mark was not seen."""
    return {str(int(mark) + 1)} if mark.isdigit() else set()


def _note_mark(line: Line) -> str | None:
    first = line.words[0].text
    if m := _NOTE.match(first):
        whole = m["mark"] == first
        if whole or not m["mark"].isdigit() or line.words[0].raised:
            return m["mark"]
    return None


def _without(line: Line, mark: str) -> Line:
    first = line.words[0]
    if first.text == mark:
        return Line(line.words[1:] or line.words, line.left, line.right, line.region, line.leading)
    first.text = first.text[len(mark) :]
    return line


# Tables that go on over a page break


def _joined_tables(stream: list[Line | Table]) -> list[Line | Table]:
    out: list[Line | Table] = []
    for item in stream:
        last = out[-1] if out else None
        if (
            isinstance(item, Table)
            and isinstance(last, Table)
            and item.page > last.page
            and _same_columns(item, last)
        ):
            rows = item.rows
            if _row_text(rows[0]) == _row_text(last.rows[0]) and any(_row_text(rows[0])):
                rows = rows[1:]
            elif rows and last.keep_open and last.ruled and not _row_text(rows[0])[0]:
                for cell, more in zip(last.rows[-1], rows[0], strict=True):
                    cell.extend(more)
                rows = rows[1:]
            last.rows += rows
            last.page = item.page
            last.keep_open = item.keep_open
            continue
        out.append(item)
    return out


def _same_columns(a: Table, b: Table) -> bool:
    if len(a.columns) != len(b.columns):
        return False
    apart = [abs(x - y) > 8 for x, y in zip(a.columns, b.columns, strict=True)]
    if a.ruled or b.ruled:
        return not any(apart)
    # Without borders, only the text shows the edges: the left one, or the right one for figures.
    return not any(apart[:-2]) and not (apart[-2] and apart[-1])


def _row_text(row: list[list[Line]]) -> list[str]:
    return [" ".join(line.text for line in cell) for cell in row]


# Contents pages


def _contents(lines: Sequence[Line]) -> set[int]:
    leaders = {
        i
        for i, line in enumerate(lines)
        if _LEADERS.search(line.text) and _ENTRY_END.search(line.text)
    }
    ends = {
        i
        for i, line in enumerate(lines)
        if len(line.words) > 1
        and _ENTRY_END.search(line.text)
        and line.words[-1].x0 - line.words[-2].x1 > 1.2 * line.size
        and line.right - line.x1 < 3 * line.size
    }
    out: set[int] = set()
    run: list[int] = []
    title = -9
    for i, line in enumerate(lines):
        if _CONTENTS.fullmatch(line.text):
            title = i
        if i in leaders or i in ends:
            run.append(i)
        elif run and i - run[-1] >= 3:
            _keep_run(run, out, leaders, title)
            run = []
    _keep_run(run, out, leaders, title)
    if title + 1 in out or title + 2 in out:
        return out  # what follows the last page number is the contract
    return out | _plain_contents(lines, title)


def _plain_contents(lines: Sequence[Line], title: int) -> set[int]:
    """Find a list of contents without page numbers: its titles all come again later."""
    if title < 0:
        return set()
    later = Counter(_squeezed(line.text) for line in lines)
    end = title
    for i in range(title + 1, len(lines)):
        words = lines[i].words
        again = later[_squeezed(lines[i].text)] > 1
        entry = len(words) <= 14 and bool(readings(lines[i].text)) and lines[i].text[-1:].isalnum()
        if not entry and not again:
            break
        if again and i > title + 1 and _squeezed(lines[i].text) == _squeezed(lines[title + 1].text):
            break  # the first clause itself
        end = i
    return set(range(title + 1, end + 1)) if end - title >= 5 else set()


def _squeezed(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def _keep_run(run: list[int], out: set[int], leaders: set[int], title: int) -> None:
    if not run:
        return
    dotted = sum(i in leaders for i in run)
    titled = 0 <= run[0] - title <= 3
    if dotted >= 3 or len(run) >= 6 or (titled and len(run) >= 2):
        # A page number that a scan lost does not end the list.
        out.update(range(title + 1 if titled else run[0], run[-1] + 1))


# Paragraph breaks


def _find_centred(lines: Sequence[Line]) -> None:
    for line in lines:
        left, right = line.x0 - line.left, line.right - line.x1
        line.centred = min(left, right) > 2 * line.size and abs(left - right) < 1.6 * line.size


def _before(stream: Sequence[Line | Table]) -> list[Line | None]:
    """Return the line before each line, or ``None`` after a table."""
    out: list[Line | None] = []
    last: Line | None = None
    for item in stream:
        if isinstance(item, Table):
            last = None
        else:
            out.append(last)
            last = item
    return out


def _emphasis(words: Sequence[Word]) -> str:
    """Return how most of the words stand out, or an empty string."""
    letters = [w for w in words if any(c.isalpha() for c in w.text)]
    if not letters:
        return ""
    if sum(w.bold for w in letters) >= 0.8 * len(letters):
        return "bold"
    if sum(w.underline for w in letters) >= 0.8 * len(letters):
        return "underline"
    text = "".join(c for w in letters for c in w.text if c.isalpha())
    if len(text) > 3 and sum(c.isupper() for c in text) > 0.9 * len(text):
        return "caps"
    if sum(w.italic for w in letters) >= 0.9 * len(letters):
        return "italic"
    return ""


def _stands_out(line: Line, body_size: float) -> bool:
    if line.size > 1.12 * body_size or line.centred:
        return True
    return _emphasis(line.words) in {"bold", "caps", "underline"}


def _chance(before: Line | None, line: Line) -> float:  # noqa: PLR0915
    """Estimate how likely it is that a paragraph starts with this line."""
    lower = line.text.lstrip(_OPENERS)[:1].islower() and not readings(line.text)
    if before is None:
        return 0.35 if lower else 0.85
    ends = before.text.rstrip("\"'\u201d\u2019)]")
    closed = ends.endswith(_FINAL) or bool(_LIST_END.search(ends))
    hanging = 0.45 if not closed and _UNFINISHED.search(ends) else 0.0
    if before.region != line.region:
        # The top of a column or page: only the words can tell.
        score = 0.5 + (0.35 if closed else -0.25) - (0.35 if lower else 0.0)
        if _fits(before, line):
            score += 0.35
        elif closed and not readings(line.text):
            score -= 0.4  # the line before is full, so the sentence end may be chance
        if _emphasis(line.words) and _emphasis(line.words) != _emphasis(before.words):
            score += 0.3
        return min(1.0, max(0.0, score - hanging))
    score = -hanging
    gap = (line.base - before.base) / max(1.0, line.leading)
    if gap > 1.18:
        score += min(0.85, 0.4 + 1.2 * (gap - 1.18))
    if _fits(before, line):
        score += 0.55
        if (
            not closed
            and gap < 1.1
            and not readings(line.text)
            and before.x1 - before.left > 0.72 * (before.right - before.left)
        ):
            score -= 0.25  # one very long line can make all others look short
    if closed:
        score += 0.3 if readings(line.text) else 0.2
    elif ends.endswith(","):
        score -= 0.2
    shift = (line.x0 - before.x0) / max(1.0, line.size)
    if shift > 0.8 and not _hangs(before):
        score += 0.3
    if shift < -3 and closed:
        score += 0.15
    if shift < -1.5 and not closed and readings(line.text):
        score += 0.25  # back out from a hanging paragraph to the next number
    if lower:
        score -= 0.35
    if line.centred != before.centred and (gap > 1.05 or line.centred):
        score += 0.15
    look, look_before = _emphasis(line.words), _emphasis(before.words)
    settled = closed or gap > 1.1 or look_before in _LOUD
    if look != look_before and settled and {look, look_before} & {"bold", "caps", "underline"}:
        score += 0.3
    if abs(line.size - before.size) > 0.12 * line.size:
        score += 0.4
    if _BULLET.match(line.text):
        score += 0.4
    if len(before.words) < 10 and _NAMED_TITLE.match(before.text) and _SENTENCE.match(line.text):
        score += 0.55
    if _FILING_STAMP.fullmatch(before.text):
        return 1.0
    if _SIGNED.search(line.text):
        score += 0.5
    if len(line.words) == 1 and _COMPANY.fullmatch(line.text) and not closed:
        score -= 0.6  # the end of a company name
    if lower and not closed and ends[-1:] not in {":", "-", "\u2014"} and look == look_before == "":
        score = min(score, 0.4)  # the middle of a sentence, whatever stood between the lines
    return min(1.0, max(0.0, score))


_NAMED_TITLE: Final = re.compile(r"(?:clause|section|article)\s+\w{1,5}[:.]\s", re.IGNORECASE)
_SENTENCE: Final = re.compile(
    r"(?:The|This|These|Each|Any|All|No|If|In|Where|When|You|We|Either|Neither|Subject|For)\s"
)
_FILING_STAMP: Final = re.compile(r"exhibit \d+\.\d+", re.IGNORECASE)


def _fits(before: Line, line: Line) -> bool:
    """Return whether the first word would have fitted on the line before.

    Text is set by filling each line, so a word that would have fitted was put
    on a new line on purpose.
    """
    word = line.words[0]
    room = before.right - before.x1
    if before.centred:
        room *= 2
    return room > (word.x1 - word.x0) + 1.6 * line.size


def _hangs(line: Line) -> bool:
    return bool(readings(line.text)) or bool(_BULLET.match(line.text))


def _paragraphs(
    stream: Sequence[Line | Table],
    before: Sequence[Line | None],
    hints: Sequence[Hint],
    found: Sequence[Found],
    contents: set[int],
) -> list[Paragraph | Table]:
    by_line: dict[int, list[int]] = {}
    for key, label in enumerate(found):
        by_line.setdefault(label.line, []).append(key)
    items: list[Paragraph | Table] = []
    index = -1
    for item in stream:
        if isinstance(item, Table):
            items.append(item)
            continue
        index += 1
        last = items[-1] if items else None
        keys = by_line.get(index, [])
        kind = "contents" if index in contents else "paragraph"
        if not (
            keys
            or not isinstance(last, Paragraph)
            or last.kind != kind
            or kind == "contents"
            or _breaks(before[index], item, hints[index])
        ):
            last.lines.append(item)
            continue
        paragraph = Paragraph([item], kind=kind)
        for key in keys:
            paragraph.labels.append(_place(item, found[key], key))
        items.append(paragraph)
    return items


def _breaks(before: Line | None, line: Line, hint: Hint) -> bool:
    if before is None:
        return True
    limit = 0.5
    wide = before.x1 - before.x0 > 0.7 * (before.right - before.left)
    if line.centred and (before.centred or wide) and before.region == line.region:
        limit = 0.65 if before.centred else 0.5
        same = _emphasis(line.words) == _emphasis(before.words) != ""
        close = line.base - before.base < 1.3 * max(line.leading, 1.1 * line.size)
        if same and close and abs(line.size - before.size) < 0.5:
            return False
    return hint.starts >= limit


def _place(line: Line, found: Found, key: int) -> Label:
    """Find the words that make up a label."""
    target = found.offset + found.reading.end
    position = 0
    for count, word in enumerate(line.words):
        end = position + len(word.text)
        if target <= position:
            return Label(found, key, count, 0)
        if target < end:
            return Label(found, key, count, target - position)
        position = end + 1
    return Label(found, key, len(line.words), 0)


# Headings


def _find_titles(items: Sequence[Paragraph | Table], body_size: float) -> None:
    for index, item in enumerate(items):
        if not isinstance(item, Paragraph) or item.kind != "paragraph":
            continue
        previous = items[index - 1] if index else None
        if item.labels:
            _own_title(item, items[index + 1] if index + 1 < len(items) else None)
        elif (
            isinstance(previous, Paragraph)
            and previous.labels
            and _is_empty(previous)
            and _is_heading(item, body_size, after_label=True)
        ):
            item.kind = "heading"
            item.title_of_previous = True
        elif _is_heading(item, body_size):
            item.kind = "heading"
    _find_plain_titles(items)


def _find_plain_titles(items: Sequence[Paragraph | Table]) -> None:
    """Find headings that look like the text after them, from their pattern.

    One clause that starts with a short sentence proves nothing. When most
    clauses of a series do, those sentences are headings.
    """
    series: dict[tuple[str, int | None], list[tuple[Paragraph, int]]] = {}
    for item in items:
        if isinstance(item, Paragraph) and item.labels:
            found = item.labels[-1].found
            words = _rest(item)
            count = next((n for n, w in enumerate(words[:8], 1) if w.text.endswith((".", ":"))), 0)
            text = " ".join(w.text for w in words[:count])
            fits = 0 < count < len(words) and words[count].text.lstrip(_OPENERS)[:1].isupper()
            fits = fits and text[:1].isupper() and not _NOT_TITLE.search(text) and len(text) > 2
            depth = found.full.count("(") + found.full.count(".")
            series.setdefault((found.reading.style, depth), []).append((item, count if fits else 0))
    for group in series.values():
        titled = sum(bool(count or item.title) for item, count in group)
        if titled >= 3 and titled >= 0.5 * len(group):
            for item, count in group:
                if count and not item.title and not item.labels[-1].chars:
                    item.title = count


def _rest(paragraph: Paragraph) -> list[Word]:
    label = paragraph.labels[-1]
    return paragraph.words[label.words :]


def _is_empty(paragraph: Paragraph) -> bool:
    return not any(any(c.isalnum() for c in w.text) for w in _rest(paragraph))


def _is_heading(paragraph: Paragraph, body_size: float, *, after_label: bool = False) -> bool:
    words = paragraph.words
    text = paragraph.text.strip()
    if not any(c.isalpha() for c in text) or len(words) > 24 or len(paragraph.lines) > 4:
        return False
    if text.endswith((",", ";")) or _SIGNED.search(text) or _BULLET.match(text):
        return False
    if _COMPANY.search(text) or text[0].islower():
        return False
    if _CAPTION.fullmatch(text):
        return True
    look = _emphasis(words)
    centred = all(line.centred for line in paragraph.lines)
    large = middle([w.size for w in words]) > 1.12 * body_size
    if after_label and (centred or look or large):
        return True
    if text.endswith(".") and not look:
        return False
    if text[:1] in '"\u201c\u2018[' and not large:
        return False
    if look in {"bold", "caps", "underline"} or large:
        return len(words) <= 16 or look == "caps" or large
    if look == "italic":
        return len(words) <= 8 and not text.endswith(".")
    return centred and len(words) <= 10 and _title_case(words) and not text.endswith(".")


_CAPTION: Final = re.compile(
    r"(?:the )?(?:background|recitals|parties|agreed terms|operative provisions|introduction|"
    r"preamble|"
    r"witnesseth|definitions|interpretation|execution|signatures)[.:]?",
    re.IGNORECASE,
)
_COMPANY: Final = re.compile(
    r"\b(?:limited|ltd|llc|l\.l\.c|inc|corp|corporation|plc|llp|l\.p|gmbh|s\.a|b\.v|trust)\.?,?$|^dated\b",
    re.IGNORECASE,
)
_SIGNED: Final = re.compile(
    r"_{4,}|^(?:by|name|title|date|its|signed)\s*:|^signed (?:for|by|as)\b", re.IGNORECASE
)


def _title_case(words: Sequence[Word]) -> bool:
    main = [w.text.strip("\"'\u201c\u201d\u2018\u2019(),.;:") for w in words]
    main = [w for w in main if w and w[0].isalpha() and w.casefold() not in _SMALL]
    return bool(main) and all(w[0].isupper() for w in main)


_LOUD: Final = frozenset({"bold", "underline", "caps"})


def _own_title(paragraph: Paragraph, after: Paragraph | Table | None) -> None:
    """Find the heading of a clause, on its own line or at the start of the text."""
    label = paragraph.labels[-1]
    words = _rest(paragraph)
    if label.chars:
        words = words[1:]
    if not words or not any(c.isalpha() for w in words for c in w.text):
        return
    text = " ".join(w.text for w in words)
    whole = _emphasis(words)
    attachment = label.found.reading.style in {
        "attachment",
        "article",
        "chapter",
        "part I",
        "part A",
        "part",
    }
    top = label.found.reading.style in {"1", "section", "I.", "A."}
    short = len(words) <= 16
    if (
        short
        and not text.endswith((";", ","))
        and (whole in _LOUD or text[-1:] != ":")
        and not _NOT_TITLE.search(text)
    ):
        sentence = text.endswith(".") and len(words) > 7 and whole != "caps"
        if (whole in _LOUD and not sentence) or attachment:
            paragraph.title = len(_rest(paragraph))
            return
        plain = len(words) <= 9 and _title_case(words) and not text.endswith(".")
        followed = isinstance(after, Paragraph) and not after.labels
        plain = plain and (followed or bool(label.found.children))
        if plain and (top or label.found.children or len(words) <= 5):
            paragraph.title = len(_rest(paragraph))
            return
        numbered = label.found.reading.style in {"1", "1.1", "section"}
        begins = isinstance(after, Paragraph) and (after.labels or not after.text[:1].islower())
        if numbered and begins and len(words) <= 7 and text[:1].isupper() and text[-1:].isalpha():
            paragraph.title = len(_rest(paragraph))
            return
    count = _run_in(words)
    if count:
        paragraph.title = count + (1 if label.chars else 0)


def _run_in(words: Sequence[Word]) -> int:
    """Return how many words at the start are a heading, as in ``Term. This Agreement``."""
    tests: tuple[Callable[[Word], bool], ...] = (
        lambda w: w.underline,
        lambda w: w.bold,
        lambda w: w.text.upper() == w.text,
        lambda w: w.italic,
    )
    for test in tests:
        count = 0
        while count < len(words) and (
            (test(words[count]) and any(c.isalpha() for c in words[count].text))
            or (words[count].text in {"&", "-", "\u2013", "/"} and count)
        ):
            count += 1
        if 0 < count <= 14 and count < len(words):
            text = " ".join(w.text for w in words[:count])
            closed = text.endswith((".", ":", "-", "\u2013", "\u2014")) or words[count].text in {
                "-",
                "\u2013",
                "\u2014",
                ".",
                ":",
            }
            if closed and len(text) > 3 and not _NOT_TITLE.search(text):
                return count
    # "Governing Law. This Agreement is": capitals and a full stop, but no other sign
    for count, word in enumerate(words[:9], 1):
        if word.text.endswith("."):
            heading = words[:count]
            follows = words[count].text[:1] if count < len(words) else ""
            text = " ".join(w.text for w in heading)
            if (
                follows.isupper()
                and _title_case(heading)
                and not _NOT_TITLE.search(text)
                and len(text) > 4
            ):
                return count
            break
    return 0
