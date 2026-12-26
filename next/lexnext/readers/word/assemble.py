"""Builds the text, the blocks and the annotations of a document from its laid-out stories."""

# ruff: noqa: RUF001

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import groupby, pairwise
from typing import Final

from lexnext import Annotation, Block, Label, Origin
from lexnext.core.document import LabelOrigin
from lexnext.readers.word.labels import (
    ATTACHMENT_WORDS,
    AttachmentTitle,
    Numeral,
    Reading,
    Shape,
    TypedLabel,
    division_rank,
    dress_of,
    read_attachment,
    read_loose,
    read_mixed,
    read_typed,
)
from lexnext.readers.word.numbering import ListItem
from lexnext.readers.word.outline import Entry, Open, Outline, is_alike, is_small
from lexnext.readers.word.properties import Look
from lexnext.readers.word.story import BlockItem, Change, Field, Mark, Text
from lexnext.readers.word.view import NOWHERE, Grid, Line, Shown, remains

_NUMERALS: Final[dict[str, Numeral]] = {
    "upperRoman": "ROMAN", "lowerRoman": "roman", "upperLetter": "LETTER",
    "lowerLetter": "letter", "ordinalText": "word", "cardinalText": "word",
}  # fmt: skip
_CONTENTS_STYLE: Final = re.compile(
    r"(?:toc (?:\d|heading)|table of (?:figures|authorities)|index \d)$", re.IGNORECASE
)
_CONTENTS_TITLE: Final = re.compile(
    r"\W*(?:(?:table of )?contents(?: page)?|index|inhoud(?:sopgave)?|inhalt(?:sverzeichnis)?|"
    r"sommaire|table des matières|[íi]ndice|sumário|sommario|spis treści|obsah|innehåll)\W*",
    re.IGNORECASE,
)
# A title needs at least one letter. Start the search for a page number
# after the first one, instead of starting it again at every letter.
_PAGE: Final = re.compile(r"[\W\d_]*+[^\W\d_].*(?:\s|\.\.|…)(?P<page>[0-9]{1,3})$", re.DOTALL)
_LEADER: Final = re.compile(r"(?:\t|\.{3,}|…|\s{3,})\s*[0-9]{1,3}$")
"""What fills the line between a title and its page."""
_CLOSING: Final = re.compile(
    r"\W*(?:in witness|as witness|signed\b|executed (?:as|by|on)|this (?:agreement|deed|contract)"
    r" (?:has been|is) (?:entered|executed|signed)|sign(?:ature|ing)s?(?: pages?)?\W*$"
    r"|signatures? (?:page|begin|follow)"
    r"|done (?:at|in)\b|en foi de quoi|fait [àa]\b|zu urkund|en fe de lo cual|en prueba de"
    r"|aldus overeengekomen|in fede|drept pentru care|p[ăa]r[țţt]ile au [îi]n[țţt]eles"
    r"|e,? por estarem|(?:por|y) estar(?:em)?\b|assim ajustad|w dowód czego)",
    re.IGNORECASE,
)
_OPENING: Final = re.compile(
    r"\W*(?:the )?(?:between|parties|recitals?|background|whereas|preamble|agreed terms|operative "
    r"(?:provisions|part|terms)|overwegende(?: dat)?|partijen|präambel|vorbemerkung(?:en)?"
    r"|considerando(?: que)?|exponen|manifiestan|attendu que|préambule|premesso che|premesse"
    r"|bakgrunn|bakgrund|preambul)\W*",
    re.IGNORECASE,
)
"""Headings of the parts of a contract that come before its clauses."""
_AGREED: Final = re.compile(
    r"\W*(?:now,? therefore|(?:now,? )?it is (?:hereby )?agreed|"
    r"(?:the parties )?(?:have |hereby )*agreed? as follows)\b.{0,80}$",
    re.IGNORECASE,
)
_BETWEEN: Final = re.compile(r"\W*(?:and|en|und|et|y|e|och|og|ja|i|a|și|şi)\W*", re.IGNORECASE)
"""What stands on a line of its own between two parties."""
_TOGETHER: Final = re.compile(
    r"\W*(?:together|each|collectively|jointly|hereinafter|\(?the)\b.{0,60}\bpart(?:y|ies)\W*$",
    re.IGNORECASE,
)
_DEFINITION: Final = re.compile(
    r"[“\"‘']?[A-Z][^.;:]{0,70}[”\"’']?:?\s+(?:means?|has the (?:same )?meaning|shall mean)\b"
)
_EMPTY: Final = re.compile(
    r"\W*(?:not used|reserved|omitted|deleted|(?:intentionally|deliberately) (?:left )?"
    r"(?:blank|omitted|deleted))\W*",
    re.IGNORECASE,
)
"""What stands in a clause whose text was taken out."""
_LIST_END: Final = re.compile(r"[a-z]|(?:Then|In each case|Provided that|In either case)\b")
"""How the words begin that end a sentence after its list."""
_SENTENCE_END: Final = re.compile(r"[.;:,]\s*$")
_ATTACHMENT_LABEL: Final = re.compile(rf"\s*(?:{ATTACHMENT_WORDS})\b", re.IGNORECASE)
_BREAK_AFTER_TITLE: Final = re.compile(r"\s*(?:$|\n|\t|[:–—(\[-]|\.\s|\s{2,})")
_CLOSING_MARKS: Final = frozenset(".,;:!?)]}%’”»")
_NEAR: Final = 40
"""How many paragraphs away the neighbour of an unsure number may be."""
_DOTTED: Final = re.compile(r"[0-9]{1,4}(?:\.[0-9]{1,4})+")
_EMPHASIS: Final = ("bold", "italic", "underline")
_MARKS: Final = (*_EMPHASIS, "double_underline", "strike")
_CROSS_REFERENCES: Final = frozenset({"REF", "PAGEREF", "NOTEREF", "HYPERLINK"})


@dataclass(slots=True)
class Node:
    """A block while its end is still moving."""

    kind: str
    start: int
    end: int
    parent: int | None
    label: Label | None = None
    attributes: dict[str, str | int | float | bool | None] = field(default_factory=dict)


@dataclass(slots=True)
class Plan:
    """What the assembler worked out about a paragraph before writing it."""

    line: Line
    pieces: list[Text | Mark]
    text: str
    entry: Entry | None = None
    typed_end: int = 0
    weak: bool = False
    """Whether the loose number may be a mere amount, so that only a sure neighbour proves it."""
    loose: TypedLabel | None = None
    """A number that counts only if a neighbour of it is found."""
    attachment: AttachmentTitle | None = None
    number: ListItem | None = None
    bullet: str = ""
    inner: Entry | None = None
    """A second number right after the first, as in ``25. (1)``."""
    inner_end: int = 0
    contents: bool = False
    heading: bool = False
    outline: int | None = None


@dataclass(slots=True)
class Reference:
    """A cross-reference whose target may still lie ahead."""

    field: Field
    start: int
    end: int


@dataclass(slots=True)
class NoteCall:
    """A place in the text that points to a footnote or endnote."""

    kind: str
    id: str
    at: int
    custom: bool
    section: int = 0
    changes: tuple[Change, ...] = ()
    """Set when the call was deleted, or not yet inserted, in this view."""
    marked: tuple[Change, ...] = ()
    """The changes to a call that is in this view."""


@dataclass(slots=True)
class CommentRange:
    """The text a comment is about."""

    id: str
    start: int
    end: int | None = None


class Assembler:
    """Writes stories one after another into one text."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.annotations: list[Annotation] = []
        self.origins: list[Origin] = []
        self.references: list[Reference] = []
        self.calls: list[NoteCall] = []
        self.comments: dict[str, CommentRange] = {}
        self.bookmarks: dict[str, tuple[int, str | None]] = {}
        self.links: list[tuple[int, int, object]] = []
        """Links to other files and web pages: start, end, and where the file keeps the address."""
        self.pictures = 0
        self.before: dict[tuple[str, int], str] = {}
        """The number each paragraph had before the tracked changes."""
        self._parts: list[str] = []
        self._fields: dict[int, tuple[Field, int]] = {}
        """Open fields with their starts. Holding the field keeps its id from being used again."""
        self._targets: dict[int, object] = {}
        self._controls: dict[int, tuple[object, int, str | None, bool]] = {}
        self._section = 0
        self._boxes: list[tuple[list[Shown], tuple[Change, ...]]] = []
        self._joining: Line | None = None
        """A paragraph whose line the next one continues."""
        self._region: str | None = None
        """What is being remembered when it is not in the text, such as ``footnote``."""
        self._in_margin = False
        self.position = 0

    @property
    def text(self) -> str:
        """The text so far."""
        return "".join(self._parts)

    # Writing

    def _write(self, text: str) -> None:
        self._parts.append(text)
        self.position += len(text)

    def _end_line(self) -> None:
        self._write("\n")

    def open(self, kind: str, parent: int | None) -> int:
        """Begin a block at the current position."""
        self.nodes.append(Node(kind, self.position, self.position, parent))
        return len(self.nodes) - 1

    def close(self, node: int | None) -> None:
        """Stretch a block and everything around it to the current position."""
        while node is not None:
            block = self.nodes[node]
            block.end = self.position
            node = block.parent

    # Stories

    def story(
        self,
        shown: list[Shown],
        container: int | None = None,
        *,
        in_cell: bool = False,
        in_margin: bool = False,
        context: Open | None = None,
    ) -> None:
        """Write paragraphs and tables, with their own tree of clauses.

        ``context`` is the clause around a cell, whose number belongs before those in the cell.
        """
        outline = Outline(context=context)
        idle = _idle_levels(shown)
        plans = [i if isinstance(i, Grid) else self._plan(i, in_cell, idle) for i in shown]
        written = [plan for plan in plans if isinstance(plan, Plan)]
        if not in_cell and not in_margin:
            _find_contents(written)
        _drop_wrapped_references(written)
        _prove_loose_numbers(written)
        _find_inner_numbers(written)
        if in_cell and len(plans) == 1 and isinstance(only := plans[0], Plan):
            _drop_lone_number(only)
        for plan in plans if in_margin else ():
            if isinstance(plan, Plan):
                _drop_typed_number(plan)  # Headers and footers number pages, not clauses.
        titled = False
        for plan in plans:
            if not isinstance(plan, Plan):
                continue
            titled = titled or plan.heading
            if plan.entry is not None:
                plan.entry.titled, titled = titled, False
                plan.entry.look = (plan.line.style_name, _is_strong(plan))
                plan.entry.order = len(outline.entries)
                outline.entries.append(plan.entry)
                if plan.inner is not None:
                    plan.inner.order = len(outline.entries)
                    outline.entries.append(plan.inner)
        for position, plan in enumerate(plans):
            if isinstance(plan, Grid) and plan.is_gone():
                self._marks(plan.memory())
            elif isinstance(plan, Grid):
                before = _previous(plans, position)
                led = isinstance(before, Plan) and before.text.endswith(":")
                outline.cut(outline.keep_for_table(plan.indent, introduced=led))
                parent = outline.parent()
                self._table(plan, container if parent is None else parent)
            else:
                self._paragraph(plan, plans, position, outline, container)

    # Understanding a paragraph

    def _plan(self, line: Line, in_cell: bool, idle: frozenset[int] = frozenset()) -> Plan:
        pieces = _trim(_visible(line))
        text = "".join(p.text for p in pieces if isinstance(p, Text))
        plan = Plan(line, pieces, text)
        properties = line.properties
        outline = properties.outline
        if outline is not None and 0 <= outline <= 8 and outline not in idle:
            plan.outline = outline
        # Contents pages without a field are known by their style. A list number means that the
        # style was borrowed for real headings.
        plan.contents = line.source.in_contents or (
            line.number is None and bool(_CONTENTS_STYLE.match(line.style_name))
        )
        if plan.contents:
            return plan
        number = line.number
        unseen = line.mark_hidden and not line.has_visible_text()  # Its number counts all the same.
        if number is not None and not number.hidden and not unseen and number.text.strip():
            if number.bullet or not any(c.isalnum() for c in number.text):
                plan.bullet = number.text.strip()
            else:
                plan.number = number
        strong = plan.outline is not None or _is_strong(plan) or bool(properties.centred)
        if plan.number is not None:
            if _ATTACHMENT_LABEL.match(plan.number.text) and len(plan.text) < 300:
                found = read_attachment(plan.number.text.strip())
                word = found.word if found else "schedule"
                plan.attachment = AttachmentTitle(0, word, (plan.number.value,))
            else:
                plan.entry = _entry_from_list(plan)
        elif text and not plan.bullet:
            found = read_attachment(text)
            if (
                found is not None
                and (found.value or strong)
                and len(text) < 200
                and (_BREAK_AFTER_TITLE.match(text, found.end) or _is_named(plan, found))
                and (
                    strong
                    or properties.new_page
                    or len(text) < found.end + 3
                    or text[: found.end].isupper()
                )
            ):
                plan.attachment = found
            else:
                typed = read_typed(text, strong=strong, heading=plan.outline is not None)
                if typed is not None:
                    _number_by_hand(plan, typed)
                else:
                    plan.loose = read_loose(text)
                    plan.weak = not strong and text[:1].isdigit() and "." not in text[:3]
        plan.heading = (
            plan.entry is None
            and plan.attachment is None
            and not plan.bullet
            and (plan.outline is not None or not in_cell)
            and (_is_title(plan, text) or bool(_OPENING.fullmatch(text)))
        )
        return plan

    # Writing a paragraph

    def _paragraph(
        self,
        plan: Plan,
        plans: list[Plan | Grid],
        position: int,
        outline: Outline,
        container: int | None,
    ) -> None:
        continues = self._joining is not None
        if not plan.text and plan.number is None:
            self._silent(plan, container, self._last_parent(outline, container))
            return
        if self._joining is not None:
            self._join(self._joining, plan)
            self._joining = None
        first = len(self.nodes)
        node: int | None = None
        content = plan.pieces
        if continues:
            parent = self._last_parent(outline, container)
        elif plan.contents:
            outline.cut(0)
            parent = container
        elif plan.attachment is not None:
            node = self._open_attachment(plan, plan.attachment, outline, container)
            parent = node
        elif plan.entry is not None:
            node, content = self._open_clause(plan, plan.entry, outline, container)
            parent = node
        else:
            outline.cut(self._keep(plan, plans, position, outline))
            above = outline.parent()
            parent = container if above is None else above
        if node is not None:
            self._history(plan, node)
        self._bookmarks(plan, node)
        if plan.contents:
            line = self.open("contents", parent)
            self._style(line, plan)
            self._write_number(plan, line)
            self._pieces(content)
            self.close(line)
        else:
            titled = self._titled(content, plan, parent, following=_next(plans, position))
            if plan.entry is not None and node is not None:
                outline.stack[-1].bare = titled
            elif not continues and plan.attachment is None and not plan.heading:
                outline.add_text(plan.line.left)
        self.close(node)
        if plan.line.gone and node is None and first < len(self.nodes):
            self._history(plan, first)
        self._section += plan.line.source.section_end
        if plan.line.joined:
            self._joining = plan.line
            return
        self._end_line()
        self._flush_boxes(self._last_parent(outline, container))

    def _join(self, line: Line, plan: Plan) -> None:
        """Write the space, if any, between two paragraphs that share a line."""
        space = _edge(line, last=True) or _edge(plan.line, last=False)
        if space is not None:
            self._pieces([space])
        elif plan.text[:1] not in _CLOSING_MARKS:
            self._write(" ")

    def _open_attachment(
        self, plan: Plan, title: AttachmentTitle, outline: Outline, container: int | None
    ) -> int:
        """Begin a schedule, exhibit, annex or appendix."""
        keep = outline.attachment_depth(title.word, title.value)
        outline.cut(keep)
        above = outline.parent()
        node = self.open("attachment", container if above is None else above)
        shown = plan.number.text.strip() if plan.number else plan.text[: title.end]
        origin: LabelOrigin = "automatic" if plan.number else "typed"
        shown = " ".join(shown.split())
        self.nodes[node].label = Label(shown, _tidy(shown), title.value, origin)
        self._write_number(plan, node)
        outline.attach(title.word, title.value, node, keep, plan.outline)
        return node

    def _open_clause(
        self, plan: Plan, entry: Entry, outline: Outline, container: int | None
    ) -> tuple[int, list[Text | Mark]]:
        """Begin a clause, and return it with what follows its number."""
        content = plan.pieces
        placement = outline.place(entry)
        outline.cut(placement.keep)
        above = outline.parent()
        node = self.open("clause", container if above is None else above)
        automatic = plan.number is not None or _is_generated(plan)
        self.nodes[node].label = Label(
            entry.text.strip(),
            placement.full,
            placement.value,
            "automatic" if automatic else "typed",
        )
        if plan.number is not None:
            self.nodes[node].attributes["level"] = plan.number.level + 1
        self._write_number(plan, node)
        if plan.typed_end:
            content = self._write_typed_number(plan.pieces, plan.typed_end)
        outline.push(entry, placement, node)
        if plan.inner is not None:
            within = outline.place(plan.inner)
            node = self.open("clause", node)
            self.nodes[node].label = Label(
                plan.inner.text.strip(), within.full, within.value, "typed"
            )
            content = self._write_typed_number(content, plan.inner_end)
            outline.push(plan.inner, within, node)
        return node, content

    def _last_parent(self, outline: Outline, container: int | None) -> int | None:
        parent = outline.parent()
        return container if parent is None else parent

    def _keep(self, plan: Plan, plans: list[Plan | Grid], position: int, outline: Outline) -> int:
        everything = len(outline.stack)
        if plan.bullet or (everything and _EMPTY.fullmatch(plan.text)):
            return everything
        if _CLOSING.match(plan.text) or plan.text.startswith("SIGNATURES"):
            return outline.keep_for_heading(None)
        if _OPENING.fullmatch(plan.text) or _AGREED.match(plan.text):
            return outline.keep_for_heading(None)
        if plan.heading:
            following = _next(plans, position)
            above = outline.keep_for_heading(plan.outline)
            if plan.outline is not None and above < outline.attached():
                return above
            for later in plans[position + 1 : position + 5]:
                if not isinstance(later, Plan) or later.heading or later.attachment is not None:
                    break
                if later.entry is not None:
                    following = later
                    break
            if following is not None and following.entry is not None:
                if is_small(following.entry.readings[0].shape):
                    return min(outline.keep_for_subheading(), everything)
                # A heading belongs beside the clause it introduces.
                return min(everything, outline.place(following.entry).keep)
            if plan.outline is not None or plan.line.properties.centred:
                return outline.keep_for_heading(plan.outline)
        if len(outline.stack) == 1 and _BETWEEN.fullmatch(plan.text):
            return outline.keep_for_heading(None)
        if len(outline.stack) == 1 and _TOGETHER.match(plan.text):
            return outline.keep_for_heading(None)
        if _DEFINITION.match(plan.text):
            return min(outline.keep_for_subheading(), outline.keep_for_text(plan.line.left))
        closes = bool(_LIST_END.match(plan.text)) and not plan.heading
        return outline.keep_for_text(plan.line.left, closes_list=closes)

    def _history(self, plan: Plan, node: int) -> None:
        source = plan.line.lead
        before = self.before.get((source.part, source.index))
        now = plan.number.text.strip() if plan.number else None
        if before is not None and before != now and (now is not None or plan.line.gone):
            self.nodes[node].attributes["label_before"] = before

    def _write_number(self, plan: Plan, node: int) -> None:
        """Write a number that Word computes, which has no characters in the file."""
        if plan.number is None:
            return
        start = self.position
        self._write(plan.number.text.strip())
        source = plan.line.source
        self.origins.append(
            Origin(
                start,
                self.position,
                f"docx:{source.part}#p={source.index}",
                (("generated", "number"), ("num_id", plan.number.num_id)),
            )
        )
        self.close(node)
        if plan.text:
            self._write("\t")

    def _write_typed_number(self, pieces: list[Text | Mark], end: int) -> list[Text | Mark]:
        """Write a number that is part of the text, and return what follows it."""
        text = "".join(p.text for p in pieces if isinstance(p, Text))
        head, rest = _split(pieces, end)
        self._pieces(head)
        separator: list[Text | Mark] = []
        body = list(rest)
        gap = len(text) - end - len(text[end:].lstrip())
        if gap:
            separator, body = _split(rest, gap)
            for piece in separator:
                if isinstance(piece, Mark):
                    self._mark(piece)
            if any(isinstance(p, Text) for p in body):
                self._write("\t")
        return body

    def _titled(
        self,
        content: list[Text | Mark],
        plan: Plan,
        parent: int | None,
        following: Plan | None,
    ) -> bool:
        """Write the words of a paragraph, with its title as a block of its own.

        Returns whether there was nothing but a title.
        """
        text = "".join(p.text for p in content if isinstance(p, Text))
        if plan.bullet:
            node = self.open("paragraph", parent)
            self.nodes[node].attributes["bullet"] = plan.bullet
            start = self.position
            self._write(plan.bullet)
            source = plan.line.source
            where = f"docx:{source.part}#p={source.index}"
            self.origins.append(Origin(start, self.position, where, (("generated", "bullet"),)))
            if text:
                self._write("\t")
            self._style(node, plan)
            self._pieces(content)
            self.close(node)
            return False
        if not text:
            self._pieces(content)
            return True
        title = plan.attachment is not None or plan.heading
        if plan.entry is not None:
            deeper = (
                following is not None
                and following.entry is not None
                and following.entry.number_left >= plan.entry.number_left
                and following.entry.level > plan.entry.level
            )
            title = _is_title(plan, text) or (deeper and _is_short_title(text))
        if title or plan.line.joined:
            self._body(content, "heading", parent, plan)
            return not plan.line.joined
        cut = _run_in_title(content) if plan.entry is not None else 0
        if cut:
            head, rest = _split(content, cut)
            self._body(head, "heading", parent, plan)
            gap = len(text[cut:]) - len(text[cut:].lstrip())
            between, rest = _split(rest, gap)
            self._pieces(between)
            content = rest
        self._body(content, "paragraph", parent, plan)
        return False

    def _body(self, content: list[Text | Mark], kind: str, parent: int | None, plan: Plan) -> None:
        node = self.open(kind, parent)
        self._style(node, plan)
        self._pieces(content)
        self.close(node)

    def _style(self, node: int, plan: Plan) -> None:
        attributes = self.nodes[node].attributes
        if plan.line.style_name:
            attributes["style"] = plan.line.style_name
        if plan.outline is not None:
            attributes["outline_level"] = plan.outline + 1

    def _bookmarks(self, plan: Plan, node: int | None) -> None:
        if node is None:
            node = len(self.nodes)  # The paragraph block that is about to be opened.
        number: str | None = None
        for piece in plan.pieces:
            if not isinstance(piece, Mark):
                continue
            if piece.kind == "bookmark_start" and isinstance(piece.value, tuple):
                self.bookmarks.setdefault(piece.value[1], (node, number))

    def _silent(self, plan: Plan, container: int | None, parent: int | None) -> None:
        """Handle a paragraph that prints nothing but may hold a picture or a comment."""
        self._bookmarks(plan, container if container is not None else None)
        self._pieces(plan.pieces)
        self._section += plan.line.source.section_end
        if self._joining is not None and not plan.line.ghost:
            if plan.line.joined:
                return
            self._joining = None
            self._end_line()
        if self._joining is None:
            self._flush_boxes(parent)

    def _flush_boxes(self, parent: int | None) -> None:
        """Write the text boxes of a paragraph after it."""
        boxes, self._boxes = self._boxes, []
        for box, changes in boxes:
            if not has_text(box):
                self.remember(box)
                continue
            node = self.open("textbox", parent)
            start = self.position
            self.story(box, node, in_margin=self._in_margin)
            self._drop_line_end(node)
            for change in changes:
                self._change(change, start, self.position, part="textbox")
            self.close(node)
            self._end_line()

    def _marks(self, marks: list[Mark]) -> None:
        for mark in marks:
            self._mark(mark)

    def remember(self, shown: list[Shown], region: str | None = None) -> None:
        """Keep what a story without visible text says about its changes."""
        self._region = region
        for item in shown:
            if isinstance(item, Line):
                self._marks([i for i in _visible(item) if isinstance(i, Mark)])
                continue
            self._marks(item.memory())
            for _, cells in item.rows:
                for cell in cells or ():
                    self.remember(cell.lines, region)
        self._region = None

    def _drop_line_end(self, node: int) -> None:
        """Take back the line end that the last paragraph of a block wrote."""
        if self.position > self.nodes[node].start and self._parts[-1] == "\n":
            self._parts.pop()
            self.position -= 1

    # Tables and notes

    def _table(self, grid: Grid, parent: int | None) -> None:
        table = self.open("table", parent)
        numbers = self._numbered_rows(grid)
        outline = Outline()
        shown = -1
        for number, (row, cells) in enumerate(grid.rows):
            lost = grid.lost.get(number, [])
            if cells is None:
                self._marks([mark for _, marks in lost for mark in marks])
                continue
            shown += 1
            plan = numbers.get(number)
            if plan is not None and plan.entry is not None:
                placement = outline.place(plan.entry)
                outline.cut(placement.keep)
                above = outline.parent()
                node = self.open("clause", table if above is None else above)
                self.nodes[node].label = Label(
                    plan.entry.text.strip(),
                    placement.full,
                    placement.value,
                    "typed" if plan.number is None else "automatic",
                )
                outline.push(plan.entry, placement, node)
            elif cells and cells[0].rows and has_text(cells[0].lines):
                outline.cut(0)
            above = outline.parent()
            line = self.open("table.row", table if above is None else above)
            if row.header:
                self.nodes[line].attributes["header"] = True
            for index, cell in enumerate(cells):
                self._marks([mark for at, marks in lost if at == index for mark in marks])
                if index:
                    self._write("\t")
                if not cell.rows:
                    continue  # The cell above reaches down to here.
                node = self.open("table.cell", line)
                attributes = self.nodes[node].attributes
                attributes["row"] = shown
                attributes["column"] = cell.source.column
                if cell.source.columns > 1:
                    attributes["columns"] = cell.source.columns
                if cell.rows > 1:
                    attributes["rows"] = cell.rows
                before = self.position
                if plan is not None and not index:
                    self._number_cell(plan, node, cell.lines)
                else:
                    context = outline.stack[-1] if outline.stack else None
                    self.story(cell.lines, node, in_cell=True, context=context)
                self._drop_line_end(node)
                for part, changes in (("row", row.changes), ("cell", cell.source.changes)):
                    for change in changes:
                        self._change(change, before, self.position, part=part)
                self.close(node)
            self._marks([mark for at, marks in lost if at >= len(cells) for mark in marks])
            self.close(line)
            self._end_line()

    def _numbered_rows(self, grid: Grid) -> dict[int, Plan]:
        """Find the clause numbers of a contract laid out as a table.

        Such a table has the numbers alone in its first column and the words beside them. An
        ordinary table can begin with numbers too, so most rows must hold real sentences.
        """
        found: dict[int, Plan] = {}
        for number, (_, cells) in enumerate(grid.rows):
            if not cells or len(cells) < 2:
                continue
            lines = [line for line in cells[0].lines if isinstance(line, Line)]
            lines = [line for line in lines if line.has_visible_text() or line.number is not None]
            if len(lines) != 1 or len(cells[0].lines) - len(lines) > 2:
                continue
            if any(isinstance(item, Grid) for item in cells[0].lines):
                continue
            plan = self._plan(lines[0], in_cell=True)
            if plan.entry is None or plan.text[plan.typed_end :].strip():
                continue
            if plan.number is None and plan.entry.text.strip().isdecimal():
                continue
            found[number] = plan
        return found if len(found) >= 2 and _is_prose(grid, found) else {}

    def _number_cell(self, plan: Plan, cell: int, shown: list[Shown]) -> None:
        """Write a cell that holds nothing but the number of its row."""
        node = self.open("paragraph", cell)
        self._bookmarks(plan, node)
        if plan.number is not None:
            self._write_number(plan, node)
        self._pieces(plan.pieces)
        for item in shown:
            if isinstance(item, Line) and item is not plan.line:
                self._pieces(_trim(_visible(item)))
        self.close(node)
        self._end_line()

    def forget_open(self) -> None:
        """Drop fields and controls that a story left open, before the next one begins."""
        self._fields.clear()
        self._targets.clear()
        self._controls.clear()

    def note(self, call: NoteCall, number: str | None, shown: list[Shown]) -> int:
        """Write a footnote or endnote, link its mark to it, and return its block."""
        self.forget_open()
        node = self.open(call.kind, None)
        if number is not None:
            self.nodes[node].label = Label(number, number, (), "automatic")
            start = self.position
            self._write(number)
            where = f"docx:note#{call.kind}={call.id}"
            self.origins.append(Origin(start, self.position, where, (("generated", "number"),)))
            self._write("\t")
        start = self.position
        self.story(shown, node)
        self._drop_line_end(node)
        self.close(node)
        self._end_line()
        for change in call.marked:
            self._change(change, start, self.nodes[node].end, part=call.kind)
        self.point_to_note(call, number, node)
        return node

    def point_to_note(self, call: NoteCall, number: str | None, node: int) -> None:
        """Link a mark in the text to a note."""
        self.annotations.append(
            Annotation(f"{call.kind}.ref", call.at, call.at, number, (("target", block_id(node)),))
        )

    def lost_note(self, call: NoteCall, items: list[BlockItem]) -> None:
        """Remember a note whose mark is not in this view."""
        here, self.position = self.position, call.at
        self._region = call.kind
        self._marks(remains(items, call.kind, call.changes))
        self._region = None
        self.position = here

    def unused_region(self, kind: str, text: str) -> None:
        """Remember a header or footer that Word never prints."""
        self.annotations.append(
            Annotation("hidden", self.position, self.position, text, (("part", kind),))
        )

    def region(self, kind: str, shown: list[Shown], attributes: dict[str, str | int]) -> None:
        """Write a header or footer."""
        self.forget_open()
        node = self.open(kind, None)
        self.nodes[node].attributes.update(attributes)
        self._in_margin = True
        self.story(shown, node, in_margin=True)
        self._in_margin = False
        self._drop_line_end(node)
        self.close(node)
        self._end_line()

    def blocks(self) -> list[Block]:
        """Return the finished blocks, in reading order."""
        return [
            Block(
                block_id(index),
                node.kind,
                node.start,
                node.end,
                None if node.parent is None else block_id(node.parent),
                node.label,
                tuple(node.attributes.items()),
            )
            for index, node in enumerate(self.nodes)
        ]

    # Fields

    def _open_field(self, found: Field) -> None:
        self._fields[id(found)] = (found, self.position)

    def _close_field(self, found: Field) -> None:
        opened = self._fields.pop(id(found), None)
        if opened is None:
            return
        start = opened[1]
        if found.name == "HYPERLINK" and not found.option("l") and found.argument():
            self.links.append((start, self.position, found.argument()))
        elif found.name in _CROSS_REFERENCES:
            self.references.append(Reference(found, start, self.position))

    def _close_link(self, found: Field) -> None:
        opened = self._fields.pop(id(found), None)
        where = self._targets.pop(id(found), None)
        if opened is None:
            return
        start = opened[1]
        if isinstance(where, tuple) and where[1]:
            self.links.append((start, self.position, where))
        elif found.argument():
            self.references.append(Reference(found, start, self.position))

    def _close_control(self, key: object) -> None:
        found = self._controls.pop(id(key), None)
        if found is None:
            return
        _, start, name, placeholder = found
        if placeholder and self.position > start:
            self.annotations.append(
                Annotation("placeholder", start, self.position, None, (("name", name),))
            )
        elif name:
            self.annotations.append(
                Annotation("control", start, self.position, None, (("name", name),))
            )

    # Writing characters

    def _pieces(self, pieces: list[Text | Mark]) -> None:
        """Write text and handle the marks between it."""
        changes: dict[Change, tuple[int, int]] = {}
        emphasis: dict[str, int] = {}
        for piece in pieces:
            if isinstance(piece, Mark):
                self._mark(piece)
                continue
            start = self.position
            self._write(piece.text)
            self._origin(piece, start)
            for name in _MARKS:
                on = bool(getattr(piece.look, name))
                if on and name not in emphasis:
                    emphasis[name] = start
                elif not on and name in emphasis:
                    self._emphasis(name, emphasis.pop(name), start)
            for change in piece.changes:
                begun = changes.get(change)
                if begun is not None and begun[1] == start:
                    changes[change] = (begun[0], self.position)
                else:
                    if begun is not None:
                        self._change(change, *begun)
                    changes[change] = (start, self.position)
        for name, start in emphasis.items():
            self._emphasis(name, start, self.position)
        for change, (start, end) in changes.items():
            self._change(change, start, end)

    def _origin(self, piece: Text, start: int) -> None:
        place = piece.place
        if place.run < 0 and not piece.generated:
            return
        locator = f"docx:{place.part}#p={place.paragraph}"
        if place.run >= 0:
            locator += f";r={place.run}"
        if piece.generated:
            self.origins.append(Origin(start, self.position, locator, (("generated", "field"),)))
            return
        last = self.origins[-1] if self.origins else None
        if last is not None and last.end == start and last.locator == locator:
            begun = dict(last.attributes).get("offset")
            if isinstance(begun, int) and begun + last.end - last.start == place.offset:
                self.origins[-1] = replace(last, end=self.position)
                return
        self.origins.append(Origin(start, self.position, locator, (("offset", place.offset),)))

    def _emphasis(self, name: str, start: int, end: int) -> None:
        self.annotations.append(Annotation(f"emphasis.{name}", start, end))

    def _change(
        self,
        change: Change,
        start: int,
        end: int,
        text: str | None = None,
        *,
        part: str | None = None,
    ) -> None:
        part = self._region or part
        extra = () if part is None else (("part", part),)
        self.annotations.append(
            Annotation(
                f"revision.{change.kind}",
                start,
                end,
                text,
                (("author", change.author), ("date", change.date), ("id", change.id), *extra),
            )
        )

    def _mark(self, mark: Mark) -> None:
        value = mark.value
        kind = mark.kind
        if kind == "removed" and isinstance(value, Text):
            self._removed(value.text, value.changes)
        elif kind == "removed_part" and isinstance(value, tuple):
            for change in mark.changes:
                self._change(change, self.position, self.position, value[1], part=value[0])
        elif kind == "break":
            for change in mark.changes:
                self._change(change, self.position, self.position, "\n", part="paragraph")
        elif kind == "hidden" and isinstance(value, str):
            self.annotations.append(Annotation("hidden", self.position, self.position, value))
            self._removed(value, mark.changes)
        elif kind == "note" and isinstance(value, tuple):
            self.calls.append(
                NoteCall(
                    value[0], value[1], self.position, value[2], self._section, marked=mark.changes
                )
            )
        elif kind == "removed_note" and isinstance(value, tuple):
            self.calls.append(
                NoteCall(value[0], value[1], self.position, value[2], changes=mark.changes)
            )
        elif kind == "comment_start" and isinstance(value, str):
            self.comments.setdefault(value, CommentRange(value, self.position))
        elif kind == "comment_end" and isinstance(value, str):
            if value in self.comments:
                self.comments[value].end = self.position
        elif kind == "comment_ref" and isinstance(value, str):
            found = self.comments.setdefault(value, CommentRange(value, self.position))
            if found.end is None:
                found.end = self.position
        elif kind == "field_start" and isinstance(value, Field):
            self._open_field(value)
        elif kind == "field_end" and isinstance(value, Field):
            self._close_field(value)
        elif kind == "link_start" and isinstance(value, tuple):
            self._open_field(value[0])
            self._targets[id(value[0])] = value[1]
        elif kind == "link_end" and isinstance(value, Field):
            self._close_link(value)
        elif kind == "control_start" and isinstance(value, tuple):
            self._controls[id(value[0])] = (value[0], self.position, value[1], value[2])
        elif kind == "control_end":
            self._close_control(value)
        elif kind == "picture":
            self.pictures += 1
        elif kind == "textbox" and isinstance(value, list):
            self._boxes.append((value, mark.changes))

    def _removed(self, text: str, changes: tuple[Change, ...]) -> None:
        """Remember text that is not in this view, with every change made to it."""
        for change in changes:
            self._change(change, self.position, self.position, text)


def block_id(index: int) -> str:
    """Return the id of the block with this number."""
    return f"b{index}"


def _next(plans: list[Plan | Grid], position: int) -> Plan | None:
    """Return the next paragraph that prints, unless a table comes first."""
    for plan in plans[position + 1 : position + 6]:
        if isinstance(plan, Grid):
            return None
        if plan.text:
            return plan
    return None


def has_text(shown: list[Shown]) -> bool:
    """Return whether anything of a story prints outside its text boxes."""
    for item in shown:
        if isinstance(item, Grid):
            if any(has_text(cell.lines) for _, cells in item.rows for cell in cells or ()):
                return True
        elif item.has_visible_text() or item.number is not None:
            return True
    return False


def _tidy(label: str) -> str:
    """Write ``SCHEDULE 1:`` as ``Schedule 1``, so that references find it in any capitals."""
    word, space, number = label.rstrip(" .:–-").partition(" ")
    return word.capitalize() + space + number


def _is_prose(grid: Grid, numbered: dict[int, Plan]) -> bool:
    """Return whether the cell after each number usually holds a sentence or a title."""
    lengths = sorted(
        len(plain_text(cells[1].lines))
        for number, (_, cells) in enumerate(grid.rows)
        if number in numbered and cells
    )
    return lengths[len(lengths) // 2] >= 60 and lengths[0] > 0


def _drop_typed_number(plan: Plan) -> None:
    """Take a typed number as plain text."""
    if plan.number is None:
        plan.entry = None
        plan.typed_end = 0


def _drop_lone_number(plan: Plan) -> None:
    """Take a typed number with nothing after it as the plain content of its cell."""
    if not plan.text[plan.typed_end :].strip():
        _drop_typed_number(plan)


def _previous(plans: list[Plan | Grid], position: int) -> Plan | Grid | None:
    """Return what comes before, passing over what is not in this view."""
    for plan in reversed(plans[max(0, position - 50) : position]):
        if not (plan.is_gone() if isinstance(plan, Grid) else plan.line.ghost):
            return plan
    return None


def _visible(line: Line) -> list[Text | Mark]:
    """Settle hidden text, number fields and page breaks."""
    out: list[Text | Mark] = []
    for (kind, _), group in groupby(line.items, _unseen):
        if kind == "hidden":
            hidden = [i for i in group if isinstance(i, Text)]
            out.append(Mark("hidden", "".join(i.text for i in hidden), hidden[0].changes))
            continue
        if kind == "removed":
            texts = [i.value for i in group if isinstance(i, Mark) and isinstance(i.value, Text)]
            out.append(Mark("removed", replace(texts[0], text="".join(t.text for t in texts))))
            continue
        for item in group:
            if isinstance(item, Mark) and item.kind == "list_number":
                text = line.inline_numbers.get(id(item), "")
                if text and isinstance(item.value, tuple):
                    out.append(Text(text, item.value[1], item.value[2], item.changes, True))
            elif isinstance(item, Mark) and item.kind == "page_break":
                place = replace(NOWHERE, part=line.source.part)
                out.append(Text("\n", place, Look(), item.changes))
            else:
                out.append(item)
    return out


def _unseen(item: Text | Mark) -> tuple[str, object]:
    """Group neighbours that become one annotation."""
    if isinstance(item, Text):
        return ("hidden", item.changes) if item.look.hidden else ("", None)
    if item.kind == "removed" and isinstance(item.value, Text):
        return ("removed", item.value.changes)
    return ("", None)


def _trim(pieces: list[Text | Mark]) -> list[Text | Mark]:
    """Drop white space at both ends of a paragraph."""
    out = list(pieces)
    for index, piece in enumerate(out):
        if isinstance(piece, Text):
            left = piece.text.lstrip()
            cut = len(piece.text) - len(left)
            moved = replace(piece.place, offset=piece.place.offset + cut)
            out[index] = replace(piece, text=left, place=moved)
            if left:
                break
    for index in range(len(out) - 1, -1, -1):
        piece = out[index]
        if isinstance(piece, Text):
            right = piece.text.rstrip()
            out[index] = replace(piece, text=right)
            if right:
                break
    kept: list[Text | Mark] = []
    for piece, before in zip(out, pieces, strict=True):
        if isinstance(piece, Mark) or piece.text:
            kept.append(piece)
        elif piece.changes:
            kept.append(Mark("removed", before))  # A tracked space is remembered all the same.
    return kept


def _edge(line: Line, *, last: bool) -> Text | None:
    """Return the white space at one end of a paragraph."""
    pieces = [piece for piece in _visible(line) if isinstance(piece, Text)]
    if not pieces:
        return None
    piece = pieces[-1 if last else 0]
    kept = len(piece.text.rstrip()) if last else 0
    space = piece.text[kept:] if last else piece.text[: -len(piece.text.lstrip()) or None]
    if not space:
        return None
    place = replace(piece.place, offset=piece.place.offset + kept)
    return replace(piece, text=space, place=place)


def _split(pieces: list[Text | Mark], at: int) -> tuple[list[Text | Mark], list[Text | Mark]]:
    """Cut a paragraph after a number of characters."""
    head: list[Text | Mark] = []
    for index, piece in enumerate(pieces):
        if at <= 0:
            return head, pieces[index:]
        if isinstance(piece, Text) and len(piece.text) > at:
            moved = replace(piece.place, offset=piece.place.offset + at)
            rest = replace(piece, text=piece.text[at:], place=moved)
            return [*head, replace(piece, text=piece.text[:at])], [rest, *pieces[index + 1 :]]
        head.append(piece)
        if isinstance(piece, Text):
            at -= len(piece.text)
    return head, []


def _entry_from_list(plan: Plan) -> Entry:
    """Describe a number that Word computed."""
    number = plan.number
    if number is None:
        raise ValueError("the paragraph has no number")
    label = number.text.strip()
    shown = sorted(number.shown)
    values = tuple(number.path[i] for i in shown) or (number.value,)
    numeral: Numeral = _NUMERALS.get(number.format, "decimal")
    if len(shown) > 1:
        numeral = "decimal"
    mixed = read_mixed(label)
    if mixed is not None:
        values = mixed.readings[0].value
        numeral = "decimal"
    printed = _DOTTED.search(label)
    if mixed is None and printed is not None and numeral == "decimal":
        # Some lists type the parent's number into the level instead of asking for it.
        values = tuple(int(part) for part in printed[0].split("."))
    depth = max(1, len(values))
    shape = Shape(numeral, dress_of(label), depth, division_rank(label))
    whole = depth > 1 or (number.level not in number.shown and bool(shown))
    return Entry(
        label,
        (Reading(shape, values),),
        number.list_id,
        number.level,
        complete=whole,
        number_left=plan.line.left + plan.line.first,
        text_left=plan.line.left,
        outline=plan.outline,
    )


def _is_named(plan: Plan, title: AttachmentTitle) -> bool:
    """Return whether this is a title such as ``ANNEX Contacts``, with a name but no number."""
    rest = plan.text[title.end :].strip()
    marked = plan.outline is not None or bool(plan.line.properties.new_page)
    return (
        not title.value
        and (marked or plan.text[: title.end].isupper())
        and rest[:1].isupper()
        and len(rest.split()) <= 12
    )


def _number_by_hand(plan: Plan, typed: TypedLabel) -> None:
    """Take the start of a paragraph for its clause number."""
    first = typed.readings[0]
    plan.typed_end = typed.end
    plan.entry = Entry(
        plan.text[: typed.end],
        typed.readings,
        complete=first.shape.depth > 1 or first.shape.rank > 0,
        number_left=plan.line.left + plan.line.first,
        text_left=plan.line.left,
        outline=plan.outline,
    )


def _idle_levels(shown: list[Shown]) -> frozenset[int]:
    """Return the outline levels that a file gives to ordinary text, so that they mean nothing."""
    counts: Counter[int] = Counter()
    for line in shown:
        if isinstance(line, Grid) or line.number is not None or line.source.in_contents:
            continue
        level = line.properties.outline
        if level is None:
            continue
        text = "".join(i.text for i in line.items if isinstance(i, Text)).strip()
        if len(text) > 200 and read_typed(text) is None:
            counts[level] += 1
    return frozenset(level for level, count in counts.items() if count > 2)


def _prove_loose_numbers(plans: list[Plan]) -> None:
    """Accept ``(c)Title`` or ``3 Title`` where the number before or after it is near."""
    if not any(plan.loose is not None for plan in plans):
        return
    found = [
        (at, plan, plan.entry.readings if plan.entry else plan.loose.readings if plan.loose else ())
        for at, plan in enumerate(plans)
        if plan.entry is not None or plan.loose is not None
    ]
    seen: dict[tuple[object, ...], list[int]] = {}
    sure: dict[tuple[object, ...], list[int]] = {}
    parents: dict[tuple[int, ...], list[int]] = {}
    for at, plan, readings in found:
        for reading in readings:
            seen.setdefault(_count_of(reading, 0), []).append(at)
            if plan.entry is not None:
                sure.setdefault(_count_of(reading, 0), []).append(at)
            if len(reading.value) == 2:
                parents.setdefault(reading.value[:1], []).append(at)
    # Numbers proved on this pass can help later ones. The most recent
    # occurrence is always the closest, so the original lists stay sorted.
    proved: dict[tuple[object, ...], int] = {}
    for at, plan, readings in found:
        if plan.entry is not None or plan.loose is None:
            continue
        for reading in readings:
            wanted = (_count_of(reading, -1), _count_of(reading, 1))
            places = parents.get(reading.value, []) if reading.shape.numeral == "decimal" else []
            begins = _between(places, at + 1, at + 3)
            proof = sure if plan.weak else seen
            reach = 10 * _NEAR if _is_strong(plan) else _NEAR
            if begins or any(
                _between(proof.get(key, []), at - reach, at + reach)
                or (key in proved and proved[key] >= at - reach)
                for key in wanted
            ):
                _number_by_hand(plan, plan.loose)
                proved[_count_of(reading, 0)] = at
                plan.heading = False
                break


def _find_contents(plans: list[Plan]) -> None:
    """Find a contents page that was typed by hand: lines that end in rising page numbers."""
    lines: list[Plan] = []
    pages: list[int] = []
    titled = False
    since = 0
    for plan in [*(p for p in plans if p.text), None]:
        found = _PAGE.match(plan.text) if plan and len(plan.text) < 160 else None
        page = int(found["page"]) if found else 0
        if plan and found and not plan.contents and page >= (pages[-1] if pages else 1):
            lines.append(plan)
            pages.append(page)
            continue
        spread = len(set(pages)) >= 3 and all(_LEADER.search(p.text) for p in lines)
        if (titled and len(lines) >= 3) or (len(lines) >= 6 and spread):
            for line in lines:
                line.contents, line.heading, line.typed_end = True, False, 0
                line.entry = line.loose = line.attachment = None
                line.bullet = ""
        since = 0 if lines else since + 1
        lines, pages = [], []
        if plan and _CONTENTS_TITLE.fullmatch(plan.text):
            titled, since = True, 0
        elif since > 3:
            titled = False


def _drop_wrapped_references(plans: list[Plan]) -> None:
    """Forget ``Section 22.`` where it is the end of a sentence that begins on the line above."""
    for before, plan in pairwise(plans):
        if plan.entry is None or not plan.typed_end or not plan.entry.readings[0].shape.rank:
            continue
        alone = not plan.text[plan.typed_end :].strip(" .;,") and not _is_strong(plan)
        if alone and len(before.text) > 60 and before.text[-1].isalnum():
            plan.entry, plan.typed_end = None, 0


def _find_inner_numbers(plans: list[Plan]) -> None:
    """Find the ``(1)`` of ``25. (1)``, where a later ``(2)`` shows that it is a number."""
    waiting: list[tuple[int, Plan, TypedLabel]] = []
    for at, plan in enumerate(plans):
        if plan.entry is None:
            continue
        first = plan.entry.readings
        for item in waiting:
            _, opener, typed = item
            reading = next((r for r in typed.readings if r.value == (1,)), None)
            if reading is not None and any(
                is_alike(other.shape, reading.shape) and other.value == (2,) for other in first
            ):
                opener.inner_end = typed.end
                opener.inner = Entry(
                    opener.text[opener.typed_end :].lstrip()[: typed.end],
                    (reading,),
                    number_left=opener.line.left,
                    text_left=opener.line.left,
                )
                waiting.remove(item)
                break
        waiting = [item for item in waiting if at - item[0] < _NEAR][-8:]
        rest = plan.text[plan.typed_end :].lstrip()
        inner = read_typed(rest) or read_loose(rest)
        if (
            inner is not None
            and any(r.value == (1,) and is_small(r.shape) for r in inner.readings)
            and not any(is_alike(r.shape, inner.readings[0].shape) for r in first)
        ):
            waiting.append((at, plan, inner))


def _count_of(reading: Reading, step: int) -> tuple[object, ...]:
    """Return what the number before or after this one looks like, apart from its full stop."""
    shape = reading.shape
    value = (*reading.value[:-1], reading.value[-1] + step)
    return shape.numeral, shape.dress in {"()", ")"}, shape.rank, value


def _between(places: list[int], start: int, end: int) -> bool:
    index = bisect_left(places, start)
    return index < len(places) and places[index] <= end


def _is_generated(plan: Plan) -> bool:
    """Return whether a number at the start of the text comes from a number field."""
    first = next((p for p in plan.pieces if isinstance(p, Text)), None)
    return first is not None and first.generated


def _is_strong(plan: Plan) -> bool:
    """Return whether a whole paragraph is bold, underlined or in capitals."""
    looks = [p.look for p in plan.pieces if isinstance(p, Text) and not p.text.isspace()]
    if not looks:
        return False
    return (
        all(look.bold for look in looks)
        or all(look.underline for look in looks)
        or all(look.caps for look in looks)
        or (plan.text.isupper() and len(plan.text) > 3)
    )


def _is_title(plan: Plan, text: str) -> bool:
    words = text.split()
    if not any(char.isalpha() for char in text) or len(text) > 200:
        return False
    if plan.outline is not None or plan.line.style_name.lower() in {"title", "subtitle"}:
        return len(words) <= 25 and (not _SENTENCE_END.search(text) or len(words) <= 8)
    return _is_strong(plan) and len(words) <= 15 and not _SENTENCE_END.search(text)


def _is_short_title(text: str) -> bool:
    return len(text.split()) <= 10 and text[:1].isupper() and not _SENTENCE_END.search(text)


def _run_in_title(content: list[Text | Mark]) -> int:
    """Return the length of a title such as ``Supply.`` that begins a paragraph, or 0."""
    texts = [p for p in content if isinstance(p, Text)]
    if len(texts) < 2:
        return 0
    first = texts[0].look
    for name in _EMPHASIS:
        if not getattr(first, name):
            continue
        length = 0
        for piece in texts:
            if not piece.text.isspace() and not getattr(piece.look, name):
                break
            length += len(piece.text)
        whole = "".join(p.text for p in texts)
        if length >= len(whole):
            continue
        title = whole[:length].rstrip()
        rest = whole[len(title) :]
        if title[-1:] not in {".", ":", "–", "—", "-"}:
            mark = re.match(r"\s*[.:–—]", rest)
            if mark is None:
                continue
            title += rest[: mark.end()]
        if 0 < len(title.split()) <= 15 and title[0].isalnum() and title[0].upper() == title[0]:
            return len(title)
    return 0


def printed_text(shown: list[Shown]) -> str:
    """Return the text of a story and of the text boxes in it."""
    out = [plain_text(shown)]
    for item in shown:
        if isinstance(item, Grid):
            out.extend(printed_text(cell.lines) for _, cells in item.rows for cell in cells or ())
        else:
            boxes = (i.value for i in item.items if isinstance(i, Mark) and i.kind == "textbox")
            out.extend(printed_text(box) for box in boxes if isinstance(box, list))
    return "\n".join(part for part in out if part)


def plain_text(shown: list[Shown]) -> str:
    """Return only the text of a story, for comments."""
    out: list[str] = []
    for item in shown:
        if isinstance(item, Grid):
            out.extend(plain_text(cell.lines) for _, cells in item.rows for cell in cells or ())
        else:
            text = "".join(p.text for p in _trim(_visible(item)) if isinstance(p, Text))
            number = item.number.text.strip() + "\t" if item.number is not None else ""
            out.append(number + text)
    return "\n".join(line for line in out if line)
