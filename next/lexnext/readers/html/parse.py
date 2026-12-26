# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001 - printed bullets are matched on purpose
"""Turns the tags of a web page into a flat list of events, however badly they are nested."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Final, Literal

from .look import INLINE, PLAIN, Look, Style, read_style

type What = Literal["text", "line", "block", "heading", "end", "table", "row", "cell"]

MAX_DEPTH: Final = 400
_LEFT_OUT: Final = frozenset(
    {"script", "style", "head", "template", "noscript", "object", "svg", "math", "iframe"}
    | {"audio", "video", "canvas", "select", "textarea", "button", "datalist"}
)
_EMPTY: Final = frozenset(
    {"area", "base", "basefont", "bgsound", "br", "col", "embed", "frame", "hr", "img", "input"}
    | {"keygen", "link", "meta", "param", "source", "track", "wbr"}
)
_BLOCKS: Final = frozenset(
    {"address", "article", "aside", "blockquote", "body", "caption", "center", "dd", "details"}
    | {"dir", "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form", "header"}
    | {"hr", "li", "main", "menu", "nav", "ol", "p", "pre", "section", "summary", "table", "ul"}
    | {"h1", "h2", "h3", "h4", "h5", "h6", "legend", "listing", "plaintext", "xmp"}
)
_HEADINGS: Final = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_LISTS: Final = frozenset({"ol", "ul", "menu", "dir"})
_CELLS: Final = frozenset({"td", "th"})
_AFTER_A_CLOSED_BLOCK: Final = frozenset(  # these go on after it, when they were not closed
    {"a", "b", "big", "code", "em", "font", "i", "nobr", "s", "small", "strike", "strong", "tt"}
    | {"u"}
)
_REPLACES: Final = {  # a new one ends the last one, up to the element that holds both
    "li": (frozenset({"li"}), _LISTS),
    "dd": (frozenset({"dd", "dt"}), frozenset({"dl"})),
    "dt": (frozenset({"dd", "dt"}), frozenset({"dl"})),
    "td": (_CELLS, frozenset({"tr", "table"})),
    "th": (_CELLS, frozenset({"tr", "table"})),
    "tr": (frozenset({"tr"}), frozenset({"table"})),
}
_WALLS: Final = frozenset({"table", "td", "th", "caption"})
_TITLE_LENGTH: Final = 300

# Old plain filings use <TABLE>, <CAPTION> and <S> as column markers. An
# attributed tag or a closing </s> still identifies HTML, even in a fragment.
_TAGS: Final = (
    _BLOCKS
    | _EMPTY
    | _LEFT_OUT
    | INLINE
    | _CELLS
    | {"html", "title", "tr", "thead", "tbody", "tfoot", "time", "data", "kbd", "samp"}
    | {"hgroup", "bdi", "bdo", "output", "picture"}
) - {"table", "caption", "s"}
_MARKUP: Final = re.compile(
    r"(?i)<(?:!doctype\s|/s\s*>|(?:s|table|caption)\s+[a-z]|(?:"
    + "|".join(sorted(_TAGS))
    + r")(?:\s[^<>]*)?/?>)"
)


def has_markup(text: str) -> bool:
    """Distinguish a web page or fragment from an old plain-text filing."""
    return _MARKUP.search(text) is not None or ("<!--" in text and "-->" in text)


@dataclass(slots=True)
class Event:
    """One step in the page. ``end`` closes the block, table, row or cell opened last."""

    what: What
    text: str = ""
    look: Look = PLAIN
    keeps_space: bool = False
    generated: bool = False
    layout: bool = False  # a table that only places a number next to its text
    size: int = 0


@dataclass(slots=True)
class _List:
    kind: str
    number: int | None
    step: int
    count: int = 0
    waiting: list[tuple[Event, str]] = field(default_factory=list)

    def mark(self, event: Event, kind: str, value: int | None) -> None:
        """Count one item, even if it has no printed marker."""
        self.count += 1
        if value is not None:
            self.number = value
        if self.number is None:
            # A reversed list without a start begins at its final item count.
            self.waiting.append((event, kind))
        else:
            _label(event, kind, self.number)
            self.number += self.step

    def finish(self) -> None:
        """Fill the unnumbered prefix once the length of this list is known."""
        for index, (event, kind) in enumerate(self.waiting):
            _label(event, kind, self.count - index)


def _label(event: Event, kind: str, number: int) -> None:
    shown = bullet(kind, number)
    if shown:
        event.text = shown + "\t"


@dataclass(slots=True)
class _Open:
    tag: str
    look: Look
    keeps_space: bool
    displayed: bool = True
    visible: bool | None = None
    excluded: bool = False  # display: none here or on an ancestor
    hidden: bool = False  # no text or layout to write
    event: bool = False  # it has an ``end`` to write
    gap_after: bool = False
    listing: _List | None = None

    def inside(self, parent: _Open) -> None:
        """Inherit visibility unless specified. An excluded parent hides all its children."""
        self.excluded = parent.excluded or not self.displayed
        self.hidden = self.excluded or (parent.hidden if self.visible is None else not self.visible)


@dataclass(slots=True)
class _Table:
    event: Event
    layout: bool = False  # it holds another table
    rows: list[list[str]] = field(default_factory=list)


class PageParser(HTMLParser):
    """Collects events. Nothing in the page is run or fetched."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.events: list[Event] = []
        self.title = ""
        self.codes: set[str] = set()
        self._stack = [_Open("", PLAIN, False)]
        self._tables: list[_Table] = []
        self._skipping: list[str] = []
        self._in_title = False

    # Tags

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Open an element."""
        if tag == "title" and not self.title:
            self._in_title = True
            return
        if self._skipping == ["head"] and (tag == "body" or tag in _BLOCKS or tag in INLINE):
            self._skipping.clear()  # the <head> was never closed
        if self._skipping or tag in _LEFT_OUT:
            if tag in _LEFT_OUT and len(self._skipping) < MAX_DEPTH:
                self._skipping.append(tag)
            return
        if tag in _EMPTY and tag not in {"br", "hr"}:
            return
        given = {name: value or "" for name, value in reversed(attrs)}
        self._open(tag, given)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Open an element that is written as ``<p/>``."""
        self.handle_starttag(tag, attrs)  # browsers do not let "/" close an element

    def _open(self, tag: str, given: dict[str, str]) -> None:
        style = read_style(tag, given.get("style", ""))
        if tag in _REPLACES:
            self._replace(tag)
        elif tag in _BLOCKS:
            self._close_paragraph()
        if len(self._stack) >= MAX_DEPTH:
            self.codes.add("html.too_deep")
            return
        top = self._stack[-1]
        displayed = style.displayed if style.displayed is not None else "hidden" not in given
        if not displayed or style.visible is False:
            self.codes.add("html.hidden_text")
        keeps = top.keeps_space if style.keeps_space is None else style.keeps_space
        if tag in {"pre", "listing", "xmp", "plaintext"}:
            keeps = True
        look = style.on(top.look)
        opened = _Open(tag, look, keeps, displayed, style.visible)
        opened.inside(top)
        if tag in {"br", "hr"}:
            if not opened.hidden:
                if tag == "br":
                    self._add(Event("line"), always=True)
                elif style.block is not False:
                    self._add(Event("block"), always=True)
                    self._add(Event("end"), always=True)
            return
        event = None if opened.hidden else self._event_of(tag, style, given)
        gap = tag in INLINE and event is None and not opened.hidden
        opened.event = event is not None
        opened.gap_after = gap and style.gap_after
        if gap and style.gap_before:
            self._add(Event("text", " ", top.look))
        if tag in _LISTS:
            usual = "decimal" if tag == "ol" else "disc"
            kind = style.list_type or given.get("type", "") or usual
            step = -1 if tag == "ol" and "reversed" in given else 1
            first = _number(given.get("start", ""))
            if first is None and step == 1:
                first = 1
            opened.listing = _List(kind, first, step)
        if event is not None:
            self._add(event, always=True)
        self._stack.append(opened)
        if tag == "li" and not opened.excluded:
            self._bullet(style, given)

    def _event_of(self, tag: str, style: Style, given: dict[str, str]) -> Event | None:
        if tag == "table":
            for outer in self._tables:
                outer.layout = True
            self._tables.append(_Table(Event("table")))
            return self._tables[-1].event
        if tag == "tr" and self._tables:
            self._tables[-1].rows.append([])
            return Event("row")
        if tag in _CELLS and self._tables:
            if not self._tables[-1].rows:
                self._tables[-1].rows.append([])
            self._tables[-1].rows[-1].append("")
            return Event("cell", size=min(_number(given.get("colspan", "")) or 1, 1000))
        if tag in _HEADINGS:
            return Event("heading", size=int(tag[1]))
        if (tag in _BLOCKS and style.block is not False) or style.block:
            return Event("block")
        return None

    def _bullet(self, style: Style, given: dict[str, str]) -> None:
        """Write the number that a browser prints before an item of a list."""
        holder = next((e.listing for e in reversed(self._stack) if e.listing is not None), None)
        if holder is None:
            return
        kind = style.list_type or given.get("type", "") or holder.kind
        event = Event("text", look=self._stack[-1].look, keeps_space=True, generated=True)
        holder.mark(event, kind, _number(given.get("value", "")))
        self._add(event)

    def handle_endtag(self, tag: str) -> None:
        """Close an element."""
        if tag == "title":
            self._in_title = False
        elif self._skipping:
            if tag in self._skipping:
                while self._skipping.pop() != tag:
                    pass
        elif tag == "br":
            self._add(Event("line"))
        elif tag in _HEADINGS:
            self._close(_HEADINGS, frozenset({"table", "td", "th"}))
        elif tag in INLINE:
            self._close_inline(tag)
        elif tag == "table":
            self._close(frozenset({tag}), frozenset())
        elif tag not in _EMPTY:
            self._close(frozenset({tag}), frozenset({"table"}) if tag != "tr" else frozenset())

    def _replace(self, tag: str) -> None:
        old, holders = _REPLACES[tag]
        self._close(old, holders)

    def _close_paragraph(self) -> None:
        self._close(frozenset({"p"}), _WALLS | _LISTS | {"li", "div", "center", "blockquote"})

    def _close(self, tags: frozenset[str], walls: frozenset[str]) -> None:
        """End the last of these elements, unless a wall stands before it."""
        for index in range(len(self._stack) - 1, 0, -1):
            tag = self._stack[index].tag
            if tag in tags:
                break
            if tag in walls:
                return
        else:
            return
        above = self._stack[index + 1 :]
        for entry in reversed(self._stack[index:]):
            self._end(entry)
        base = self._stack[index - 1]
        del self._stack[index:]
        if tag in _WALLS or tag == "tr":
            return
        for entry in above:  # <p><u>one</p><p>two</u></p> underlines both
            if entry.tag in _AFTER_A_CLOSED_BLOCK and not entry.event:
                entry.inside(self._stack[-1])
                entry.keeps_space = base.keeps_space
                self._stack.append(entry)

    def _close_inline(self, tag: str) -> None:
        """End words in one style. Others that began inside it go on: <b><i></b></i>."""
        for index in range(len(self._stack) - 1, 0, -1):
            entry = self._stack[index]
            if entry.tag == tag:
                break
            if entry.tag in _WALLS:
                return
        else:
            return
        inside = self._stack[index + 1 :]
        parent = self._stack[index - 1]
        for later in inside:
            later.inside(parent)
            parent = later
        if any(e.tag not in INLINE for e in inside):
            # It ends inside a later block, as in <u><p>one</u> two</p>.
            for later in inside:
                later.look = _without(later.look, entry.look, self._stack[index - 1].look)
            del self._stack[index]
            if entry.event:
                self._add(Event("end"), always=True)
            return
        self._end(entry)
        del self._stack[index]
        for later in inside:
            later.look = _without(later.look, entry.look, self._stack[index - 1].look)

    def _end(self, entry: _Open) -> None:
        if entry.listing is not None:
            entry.listing.finish()
        if entry.gap_after:
            self._add(Event("text", " ", PLAIN))
        if not entry.event:
            return
        self._add(Event("end"), always=True)
        if entry.tag == "table" and self._tables:
            table = self._tables.pop()
            table.event.layout = table.layout or all(map(_is_text_row, table.rows))

    def close(self) -> None:
        """Finish the page, and end what was left open."""
        super().close()
        for entry in reversed(self._stack):
            self._end(entry)
        del self._stack[1:]

    # Words

    def handle_data(self, data: str) -> None:
        """Take over words."""
        if self._in_title:
            self.title = (self.title + data)[:_TITLE_LENGTH]
            return
        top = self._stack[-1]
        if self._skipping or top.hidden:
            return
        if self._tables and self._tables[-1].rows and self._tables[-1].rows[-1]:
            row = self._tables[-1].rows[-1]
            if len(row[-1]) <= _LABEL_LENGTH:
                row[-1] = (row[-1] + data.strip())[: _LABEL_LENGTH + 1]
        self.events.append(Event("text", data, top.look, top.keeps_space))

    def _add(self, event: Event, *, always: bool = False) -> None:
        if always or not self._stack[-1].hidden:
            self.events.append(event)


_LABEL_LENGTH: Final = 16
_LABEL: Final = re.compile(
    r"\(?(?:[a-z]{1,2}|[ivxlc]{1,6}|\d{1,3}(?:\.\d{1,3}){0,5})[.):]{0,2}(?:\([a-z0-9]{1,5}\)){0,3}"
    r"|(?:section|article|clause|§)\s*[\divxlc.]{1,8}|[•·●○▪■◦§o*–—-]",
    re.IGNORECASE,
)


def _is_text_row(row: list[str]) -> bool:
    """Return whether a row is running text: alone, or next to its number or bullet."""
    filled = [cell for cell in row if cell.strip()]
    if len(filled) < 2:
        return True
    first = filled[0]
    return len(filled) == 2 and len(first) <= _LABEL_LENGTH and bool(_LABEL.fullmatch(first))


def _without(look: Look, ended: Look, base: Look) -> Look:
    """Take the marks away that ``ended`` had added to ``base``."""
    return Look(
        *(
            getattr(base, name) if getattr(ended, name) != getattr(base, name)
            else getattr(look, name)
            for name in ("bold", "italic", "underline", "double_underline", "strike")
        )
    )  # fmt: skip


def _number(value: str) -> int | None:
    found = re.match(r"\s*([+-]?\d{1,6})(?!\d)", value)
    return int(found[1]) if found else None


def bullet(kind: str, number: int) -> str:
    """Return the number or sign that is printed before an item of a list."""
    kind = {"1": "decimal", "a": "lower-alpha", "A": "upper-alpha", "i": "lower-roman",
        "I": "upper-roman"}.get(kind, kind.lower())  # fmt: skip
    if kind == "none":
        return ""
    if kind.endswith(("alpha", "latin")) and number > 0:
        text = ""
        while number > 0:
            number, rest = divmod(number - 1, 26)
            text = chr(97 + rest) + text
    elif kind.endswith("roman") and 0 < number < 4000:
        text = _roman(number)
    elif kind in {"disc", "circle", "square"}:
        return "•"
    else:
        text = str(number)
    return (text.upper() if kind.startswith("upper") else text) + "."


def _roman(number: int) -> str:
    signs = zip(
        (1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1),
        ("m", "cm", "d", "cd", "c", "xc", "l", "xl", "x", "ix", "v", "iv", "i"),
        strict=True,
    )
    out = ""
    for value, sign in signs:
        count, number = divmod(number, value)
        out += sign * count
    return out
