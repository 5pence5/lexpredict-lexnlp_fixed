"""Writes the text of a document and records where every piece of it came from."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import chain, zip_longest
from typing import Final

from lexnext.core.document import Annotation, Block, DocScalar, Document, Label, Origin
from lexnext.core.model import Issue

from ._flow import Flow, Paragraph
from ._furniture import Furniture
from ._page import Line, Page, Table, Word
from .doubt import DOUBTFUL, word_risk

_PREFIX_WORDS: Final = (
    "non self co pre post third long short well sub anti cross ex inter intra multi part pro "
    "quasi semi so sole one two three four five six seven eight nine ten twenty thirty first "
    "second full half high low e in on off up day month year above below pari"
)
_PREFIXES: Final = frozenset(_PREFIX_WORDS.split())
_SUFFIX_WORDS: Final = (
    "free up off out keeping term time party day month year wide based related compete standing "
    "made owned to paid end user down going being payment current level enforcement"
)
_SUFFIXES: Final = frozenset(_SUFFIX_WORDS.split())


@dataclass(slots=True)
class _Open:
    """A block whose end is not known yet."""

    id: str
    kind: str
    start: int
    parent: str | None
    label: Label | None
    attributes: dict[str, DocScalar]
    key: int = -1
    x: float = 0.0
    reach: int = 0
    """Where the last block inside this one ends."""


@dataclass(slots=True)
class _Writer:
    pages: dict[int, Page]
    vocabulary: Counter[str]
    hyphenates: bool
    parts: list[str] = field(default_factory=list)
    size: int = 0
    blocks: list[Block] = field(default_factory=list)
    order: dict[str, int] = field(default_factory=dict)
    origins: list[Origin] = field(default_factory=list)
    annotations: list[Annotation] = field(default_factory=list)
    stack: list[_Open] = field(default_factory=list)

    def add(self, text: str) -> None:
        self.parts.append(text)
        self.size += len(text)

    def new_id(self) -> str:
        name = f"b{len(self.order) + 1}"
        self.order[name] = len(self.order)
        return name

    def open(
        self,
        kind: str,
        label: Label | None = None,
        *,
        key: int = -1,
        x: float = 0.0,
        **more: DocScalar,
    ) -> _Open:
        parent = self.stack[-1].id if self.stack else None
        block = _Open(self.new_id(), kind, self.size, parent, label, dict(more), key, x)
        self.stack.append(block)
        return block

    def close(self) -> None:
        block = self.stack.pop()
        end = self.size
        # A block does not include the line break after it.
        for part in reversed(self.parts):
            if part not in {"\n", "\t", " "} or end <= block.start:
                break
            end -= 1
        end = max(block.start, block.reach, end)
        if self.stack:
            self.stack[-1].reach = max(self.stack[-1].reach, end)
        self.blocks.append(
            Block(
                block.id,
                block.kind,
                block.start,
                end,
                parent=block.parent,
                label=block.label,
                attributes=tuple(block.attributes.items()),
            )
        )

    def word(
        self, word: Word, text: str | None = None, share: tuple[float, float] = (0, 1)
    ) -> None:
        text = word.text if text is None else text
        if not text:
            return
        page = self.pages[word.page]
        width = word.x1 - word.x0
        box = page.shown.box(
            word.x0 + share[0] * width, word.y0, word.x0 + share[1] * width, word.y1
        )
        where: dict[str, DocScalar] = {
            "page": word.page,
            "x0": round(box.x0, 2),
            "y0": round(box.y0, 2),
            "x1": round(box.x1, 2),
            "y1": round(box.y1, 2),
        }
        if word.confidence is not None:
            where["confidence"] = round(word.confidence, 3)
        if word.other is not None:
            where["other_reading"] = word.other
        self.origins.append(
            Origin(self.size, self.size + len(text), f"pdf:page={word.page}", tuple(where.items()))
        )
        self.add(text)

    def words(self, words: Sequence[Word], *, first_share: float = 0.0) -> None:
        """Write words with spaces between them, and mend words split over two lines."""
        looks: dict[str, tuple[int, int]] = {}
        for index, word in enumerate(words):
            begin = self.size
            text, share = word.text, (0.0, 1.0)
            if index == 0 and first_share:
                text = text[round(first_share * len(text)) :]
                share = (first_share, 1.0)
            after = words[index + 1] if index + 1 < len(words) else None
            glue = " "
            if after is not None and _splits_address(word, after):
                glue = ""
            elif after is not None and _wraps(word, after):
                keep = self._keeps_hyphen(word, after)
                if keep is not None:
                    glue = ""
                    if not keep:
                        text = text[:-1]
            self.word(word, text, share)
            for look, on in (
                ("bold", word.bold),
                ("italic", word.italic),
                ("underline", word.underline),
            ):
                known = looks.get(look)
                if on:
                    looks[look] = (known[0] if known else begin, self.size)
                elif known:
                    self._emphasise(look, looks.pop(look))
            if after is not None and glue:
                self.add(glue)
        for look, place in looks.items():
            self._emphasise(look, place)

    def _emphasise(self, look: str, place: tuple[int, int]) -> None:
        if place[1] > place[0]:
            self.annotations.append(Annotation(f"emphasis.{look}", *place))

    def _keeps_hyphen(self, word: Word, after: Word) -> bool | None:
        """Decide about a hyphen at the end of a line. ``None`` means it is a dash."""
        left = re.search(r"([A-Za-z]+)[-\u2010]$", word.text)
        if left is None:
            return (
                True
                if re.search(r"\w[-\u2010/]$", word.text) and after.text[:1].isalnum()
                else None
            )
        right = re.match(r"[A-Za-z]+", after.text)
        if right is None:
            return True
        if not right[0][0].islower():
            return True
        joined = (left[1] + right[0]).casefold()
        apart = f"{left[1]}-{right[0]}".casefold()
        if self.vocabulary[joined] != self.vocabulary[apart]:
            return self.vocabulary[apart] > self.vocabulary[joined]
        if (
            "-" in word.text[:-1]
            or left[1].casefold() in _PREFIXES
            or right[0].casefold() in _SUFFIXES
        ):
            return True
        if left[1].casefold() == "re" and right[0][0] == "e":
            return True  # as in "re-enacted"
        return not self.hyphenates and self.vocabulary[left[1].casefold()] > 0


def _splits_address(word: Word, after: Word) -> bool:
    """Return whether a web address goes on at the start of the next line."""
    if not re.search(r"https?://|www\.", word.text) or after.base - word.base < 0.5 * word.size:
        return False
    return not word.text.endswith((".", ",", ";", ")")) and bool(
        re.search(r"\w[-/.]\w", after.text)
    )


def _wraps(word: Word, after: Word) -> bool:
    return (
        word.text.endswith(("-", "\u2010", "/"))
        and len(word.text) > 1
        and (
            after.page != word.page
            or after.base - word.base > 0.5 * word.size
            or after.x0 < word.x0
        )
    )


def build(
    pages: Sequence[Page],
    flows: Sequence[Flow],
    furniture: Sequence[Furniture],
    issues: Sequence[Issue],
    *,
    source_id: str | None,
    metadata: dict[str, DocScalar],
) -> Document:
    """Return the finished document."""
    vocabulary, hyphenates = _vocabulary(flows)
    out = _Writer({p.number: p for p in pages}, vocabulary, hyphenates)
    problems = list(issues)
    margins: dict[int, list[Furniture]] = {}
    for piece in furniture:
        if piece.kind in {"header", "footer", "stamp"}:
            margins.setdefault(piece.page, []).append(piece)
    marks = []
    last = None
    for flow in flows:
        if not flow.items and not flow.notes:
            continue
        if last is not None:
            problems.append(_gap(out, last, flow.first_page))
        first = len(out.origins)
        _write_body(out, flow)
        while out.stack:
            out.close()
        marks.extend(_write_notes(out, flow, first))
        for page in range(flow.first_page, flow.last_page + 1):
            _write_margins(out, margins.pop(page, ()))
        last = flow.last_page
    # A page with no body can still have a stamp or a header.
    for remaining in margins.values():
        _write_margins(out, remaining)
    text = "".join(out.parts).rstrip("\n") + ("\n" if out.parts else "")
    out.blocks.sort(key=lambda b: out.order[b.id])
    return Document(
        text,
        source_id,
        blocks=tuple(out.blocks),
        annotations=(*out.annotations, *marks, *_doubts(out.origins)),
        origins=tuple(out.origins),
        issues=tuple(problems),
        metadata=tuple(metadata.items()),
    )


def _write_margins(out: _Writer, pieces: Sequence[Furniture]) -> None:
    for piece in pieces:
        out.open(piece.kind, page=piece.page)
        out.words(piece.words)
        out.close()
        out.add("\n")


def _gap(out: _Writer, before: int, after: int) -> Issue:
    """Show the break without assigning invented words or coordinates to a page."""
    out.add("\n")
    start = out.size
    out.add("[…]")
    out.annotations.append(
        Annotation(
            "reading.gap", start, out.size, attributes=(("before", before), ("after", after))
        )
    )
    out.add("\n\n")
    return Issue("pdf.page_gap", f"the text jumps from page {before} to page {after}")


def _doubts(origins: Sequence[Origin]) -> list[Annotation]:
    """Mark the words that OCR may have read wrongly."""
    found: list[Annotation] = []
    for origin in origins:
        rating = dict(origin.attributes).get("confidence")
        if isinstance(rating, float) and (risk := word_risk(rating)) >= DOUBTFUL:
            found.append(
                Annotation(
                    "reading.doubtful", origin.start, origin.end, attributes=(("risk", risk),)
                )
            )
    return found


def _vocabulary(flows: Sequence[Flow]) -> tuple[Counter[str], bool]:
    """Collect the words of a document, and find out if it splits words at line ends."""
    words: Counter[str] = Counter()
    ends: list[tuple[str, str]] = []
    for item in chain.from_iterable(flow.items for flow in flows):
        paragraphs: Iterable[list[Line]]
        if isinstance(item, Table):
            paragraphs = [cell for row in item.rows for cell in row]
        else:
            paragraphs = [item.lines]
        for lines in paragraphs:
            for line, after in zip_longest(lines, lines[1:]):
                for word in line.words[: -1 if after else None]:
                    words.update(
                        m.casefold() for m in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", word.text)
                    )
                if after and (m := re.search(r"([A-Za-z]+)[-\u2010]$", line.words[-1].text)):
                    ends.append((m[1], after.words[0].text))
    split = sum(
        words[re.sub(r"\W.*", "", a + b).casefold()] > 0
        or (a.casefold() not in _PREFIXES and len(a) < 4)
        for a, b in ends
    )
    return words, bool(ends) and split >= 1


def _write_body(out: _Writer, flow: Flow) -> None:
    items = flow.items
    parents = {key: found.parent for key, found in enumerate(flow.found)}
    index = 0
    while index < len(items):
        item = items[index]
        if isinstance(item, Table):
            _write_table(out, item)
        elif item.labels:
            after = items[index + 1] if index + 1 < len(items) else None
            if isinstance(after, Paragraph) and after.title_of_previous:
                index += 1
            else:
                after = None
            _write_clause(out, item, after, parents)
        elif item.kind == "heading":
            _leave_for_heading(out, items[index + 1 :], parents)
            _write_plain(out, item)
        else:
            _leave_for_text(out, item)
            _write_plain(out, item)
        index += 1


def _write_plain(out: _Writer, item: Paragraph) -> None:
    out.open(item.kind)
    out.words(item.words)
    out.close()
    out.add("\n")


def _leave_for_heading(
    out: _Writer, rest: Sequence[Paragraph | Table], parents: dict[int, int | None]
) -> None:
    """Close the clauses that an unnumbered heading does not belong to."""
    following = next((p.labels[0].key for p in rest if isinstance(p, Paragraph) and p.labels), None)
    if following is None:
        while out.stack and out.stack[-1].kind != "attachment":
            out.close()
        return
    _leave_until(out, parents[following])


def _leave_until(out: _Writer, key: int | None) -> None:
    """Close open clauses down to the one with this key."""
    while out.stack and out.stack[-1].key != (-1 if key is None else key):
        out.close()


def _leave_for_text(out: _Writer, item: Paragraph) -> None:
    """Close the clauses that are indented deeper than a paragraph without a number."""
    if item.lines[0].centred:
        return
    while out.stack and out.stack[-1].kind != "attachment":
        above = out.stack[-2] if len(out.stack) > 1 else None
        if above is None or above.kind == "attachment" or item.x >= out.stack[-1].x - 0.8:
            return
        out.close()


def _write_clause(
    out: _Writer, item: Paragraph, title: Paragraph | None, parents: dict[int, int | None]
) -> None:
    words = item.words
    position = 0
    chars = 0
    for label in item.labels:
        found = label.found
        _leave_until(out, parents[label.key])
        kind = _kind(found.reading.style)
        public = Label(
            found.reading.text,
            found.full,
            _values(found.reading.value, out),
            "inferred" if found.reading.repaired else "typed",
        )
        out.open(kind, public, key=label.key, x=item.x, certainty=found.certainty)
        stop = label.words + (1 if label.chars else 0)
        for index in range(position, stop):
            word = words[index]
            low = chars if index == position else 0
            high = label.chars if index == label.words else len(word.text)
            size = max(1, len(word.text))
            out.word(word, word.text[low:high], (low / size, high / size))
            if index + 1 < stop:
                out.add(" ")
        out.add("\t")
        position, chars = label.words, label.chars
    rest = words[position:]
    share = chars / max(1, len(rest[0].text)) if rest and chars else 0.0
    if item.title:
        head, tail = rest[: item.title], rest[item.title :]
        skip = 0
        while skip < len(head) and not any(c.isalnum() for c in head[skip].text):
            skip += 1
        if skip:
            out.words(head[:skip])
            out.add(" ")
            share = 0.0
        out.open("heading")
        out.words(head[skip:], first_share=share)
        out.close()
        if tail:
            out.add(" ")
        rest, share = tail, 0.0
    elif title is not None:
        if rest:
            out.words(rest, first_share=share)
            out.add(" ")
            rest = []
        out.open("heading")
        out.words(title.words)
        out.close()
    if rest:
        out.open("paragraph")
        out.words(rest, first_share=share)
        out.close()
    out.add("\n")


def _kind(style: str) -> str:
    if style == "attachment":
        return "attachment"
    if style == "article":
        return "clause.article"
    return "clause.part" if style.startswith("part") else "clause"


def _values(value: tuple[int, ...], out: _Writer) -> tuple[int, ...]:
    """Return the full value of a label. Decimal numbers already hold their parents."""
    if len(value) > 1:
        return value
    for block in reversed(out.stack):
        if block.kind == "clause" and block.label:
            return (*block.label.value, *value)
        return value
    return value


def _write_table(out: _Writer, table: Table) -> None:
    out.open("table", rows=len(table.rows), columns=len(table.columns) - 1, ruled=table.ruled)
    for number, row in enumerate(table.rows):
        out.open("table.row", row=number)
        for column, lines in enumerate(row):
            out.open("table.cell", row=number, column=column)
            for index, paragraph in enumerate(_cell_paragraphs(lines)):
                if index:
                    out.add("\n")
                out.words([w for line in paragraph for w in line.words])
            _close_cell(out)
            if column + 1 < len(row):
                out.add("\t")
        out.close()
        out.add("\n")
    out.close()


def _close_cell(out: _Writer) -> None:
    """Close a cell, which may be empty."""
    if out.stack[-1].start == out.size:
        block = out.stack.pop()
        out.stack[-1].reach = max(out.stack[-1].reach, block.start)
        out.blocks.append(
            Block(
                block.id,
                block.kind,
                block.start,
                block.start,
                parent=block.parent,
                attributes=tuple(block.attributes.items()),
            )
        )
    else:
        out.close()


def _cell_paragraphs(lines: Sequence[Line]) -> list[list[Line]]:
    out: list[list[Line]] = []
    for line in lines:
        last = out[-1][-1] if out else None
        if last is not None:
            word = line.words[0]
            fits = last.right - last.x1 > (word.x1 - word.x0) + 1.8 * line.size
            if not fits:
                out[-1].append(line)
                continue
        out.append([line])
    return out


def _write_notes(out: _Writer, flow: Flow, first: int) -> list[Annotation]:
    """Append this run's footnotes and point to them from their marks."""
    if not flow.notes:
        return []
    notes: dict[tuple[int, str], str] = {}
    for note in flow.notes:
        block = out.open("footnote", Label(note.mark, note.mark), page=note.page)
        notes.setdefault((note.page, note.mark), block.id)
        out.add(note.mark + "\t")
        out.words([w for line in note.lines for w in line.words])
        out.close()
        out.add("\n")
    raised = {
        (w.page, round(box.x0, 2), round(box.y0, 2)): w.text.strip("()[]")
        for item in flow.items
        if isinstance(item, Paragraph)
        for w in item.words
        if w.raised
        for box in [out.pages[w.page].shown.box(w.x0, w.y0, w.x1, w.y1)]
    }
    found: list[Annotation] = []
    for i in range(first, len(out.origins)):
        origin = out.origins[i]
        where = dict(origin.attributes)
        page = where["page"]
        mark = raised.get((page, where["x0"], where["y0"]))  # type: ignore[arg-type]
        if mark is not None and isinstance(page, int) and (page, mark) in notes:
            found.append(
                Annotation(
                    "footnote.ref",
                    origin.start,
                    origin.end,
                    attributes=(("target", notes[page, mark]),),
                )
            )
    return found
