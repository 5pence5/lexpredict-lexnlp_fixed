"""Works out the numbers that Word computes and never stores in the file.

The rules, and the evidence for each, are in NUMBERING.md. In short: counters belong to the
abstract list, not to the ``w:num`` that points to it; a start override fires once; a skipped
level takes its start value and uses it up.
"""

# ruff: noqa: RUF001

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Final
from xml.etree import ElementTree as ET

from lexnext.readers.word.numformat import format_number, is_supported
from lexnext.readers.word.properties import (
    EMPTY,
    PLAIN,
    Look,
    ParagraphProperties,
    Styles,
    int_child,
    is_on,
    read_look,
    read_paragraph_properties,
    to_int,
)

_PLACEHOLDER: Final = re.compile(r"%([1-9])")
_MAX_LABEL: Final = 255
LEVELS: Final = 9

# Glyphs of the symbol fonts that bullets commonly use.
_SYMBOLS: Final = {
    0x2D: "−", 0xA7: "▪", 0xA8: "◻", 0xB7: "•", 0x6C: "●", 0x6E: "■", 0x6F: "□", 0x71: "❑",
    0x75: "◆", 0x76: "❖", 0xD8: "➢", 0xE0: "→", 0xF0: "⇨", 0xFC: "✓", 0xFE: "☑", 0xD2: "®",
}  # fmt: skip


@dataclass(frozen=True, slots=True)
class Level:
    """One level of a list definition."""

    start: int = 0
    format: str = "decimal"
    text: str = ""
    suffix: str = "tab"
    restart: int | None = None
    legal: bool = False
    style: str | None = None
    picture: bool = False
    look: Look = PLAIN
    paragraph: ParagraphProperties = EMPTY

    @property
    def is_bullet(self) -> bool:
        """Whether this level shows a bullet and no number."""
        return self.format == "bullet" or self.picture


@dataclass(frozen=True, slots=True)
class ListItem:
    """The computed number of one paragraph."""

    text: str
    """What Word prints, such as ``2.1`` or ``(a)``. Empty when nothing is printed."""
    suffix: str
    list_id: int
    """The abstract list that counts this paragraph."""
    num_id: int
    level: int
    value: int
    path: tuple[int, ...]
    """Counters from the outermost level to this one."""
    shown: frozenset[int]
    """The levels whose numbers appear in ``text``."""
    bullet: bool
    full: str
    """The number with its parents, as Word's own full-context references print it."""
    format: str
    hidden: bool = False


@dataclass(slots=True)
class _Abstract:
    levels: dict[int, Level] = field(default_factory=dict)
    style_link: str | None = None
    name: str | None = None
    single: bool = False
    """Whether the list has only one level, whatever its paragraphs ask for."""


@dataclass(slots=True)
class _Num:
    abstract: int
    starts: dict[int, int] = field(default_factory=dict)
    levels: dict[int, Level] = field(default_factory=dict)


def _read_level(element: ET.Element) -> Level:
    format_name = "decimal"
    declared = element.find("w_numFmt")
    choice = element.find("mc_AlternateContent/mc_Choice/w_numFmt")
    if choice is not None:
        declared = choice
    if declared is not None:
        format_name = declared.get("w_val", "decimal")
        if format_name == "custom":
            format_name = "custom:" + declared.get("w_format", "")[:100]
    text_element = element.find("w_lvlText")
    text = ""
    if text_element is not None and text_element.get("w_null", "0") in {"0", "false", "off"}:
        text = text_element.get("w_val", "")[:_MAX_LABEL]
    suffix = element.find("w_suff")
    style = element.find("w_pStyle")
    return Level(
        start=int_child(element, "w_start") or 0,
        format=format_name,
        text=text,
        suffix="tab" if suffix is None else suffix.get("w_val", "tab"),
        restart=int_child(element, "w_lvlRestart"),
        legal=bool(is_on(element.find("w_isLgl"))),
        style=None if style is None else style.get("w_val"),
        picture=element.find("w_lvlPicBulletId") is not None,
        look=read_look(element.find("w_rPr")),
        paragraph=read_paragraph_properties(element.find("w_pPr")),
    )


def _bullet_text(level: Level) -> str:
    if level.picture:
        return "•"
    out = []
    for char in level.text:
        code = ord(char)
        if 0xF000 <= code <= 0xF0FF:
            out.append(_SYMBOLS.get(code - 0xF000, "•"))
        elif char == "o" and len(level.text) == 1:
            out.append("◦")
        else:
            out.append(char)
    return "".join(out)


class Numbering:
    """The list definitions of a file."""

    def __init__(self, root: ET.Element | None, styles: Styles) -> None:
        self._styles = styles
        self._abstracts: dict[int, _Abstract] = {}
        self._nums: dict[int, _Num] = {}
        if root is not None:
            self._read(root)
        self._resolved: dict[int, _Abstract | None] = {}
        self._names: dict[str, int] | None = None

    def _read(self, root: ET.Element) -> None:
        for element in root.findall("w_abstractNum"):
            identifier = to_int(element.get("w_abstractNumId"))
            if identifier is None:
                continue
            abstract = _Abstract()
            for definition in element.findall("w_lvl"):
                index = to_int(definition.get("w_ilvl"))
                if index is not None and 0 <= index < LEVELS:
                    abstract.levels[index] = _read_level(definition)
            link = element.find("w_numStyleLink")
            abstract.style_link = None if link is None else link.get("w_val")
            name = element.find("w_name")
            abstract.name = None if name is None else name.get("w_val")
            kind = element.find("w_multiLevelType")
            abstract.single = kind is not None and kind.get("w_val") == "singleLevel"
            self._abstracts[identifier] = abstract
        for element in root.findall("w_num"):
            identifier = to_int(element.get("w_numId"))
            target = int_child(element, "w_abstractNumId")
            if identifier is None or target is None:
                continue
            num = _Num(target)
            for override in element.findall("w_lvlOverride"):
                index = to_int(override.get("w_ilvl"))
                if index is None or not 0 <= index < LEVELS:
                    continue
                start = int_child(override, "w_startOverride")
                if start is not None:
                    num.starts[index] = start
                level = override.find("w_lvl")
                if level is not None:
                    num.levels[index] = _read_level(level)
            self._nums[identifier] = num

    def _abstract(self, identifier: int) -> _Abstract | None:
        """Return a list definition, following links to a numbering style."""
        if identifier in self._resolved:
            return self._resolved[identifier]
        seen = {identifier}
        abstract = self._abstracts.get(identifier)
        while abstract is not None and not abstract.levels and abstract.style_link:
            style = self._styles.get(abstract.style_link)
            num = self._nums.get(style.paragraph.num_id or 0) if style else None
            if num is None or num.abstract in seen:
                break
            if num.abstract in self._resolved:
                abstract = self._resolved[num.abstract]
                break
            seen.add(num.abstract)
            abstract = self._abstracts.get(num.abstract)
        self._resolved.update(dict.fromkeys(seen, abstract))
        return abstract

    def list_id(self, num_id: int) -> int | None:
        """Return the abstract list behind a ``numId``."""
        num = self._nums.get(num_id)
        return None if num is None else num.abstract

    def named(self, name: str) -> int | None:
        """Return the first ``numId`` whose list has this name, for ``LISTNUM`` fields."""
        if self._names is None:
            self._names = {}
            for num_id, num in self._nums.items():
                abstract = self._abstracts.get(num.abstract)
                if abstract is not None and abstract.name:
                    self._names.setdefault(abstract.name.lower(), num_id)
        return self._names.get(name.lower())

    def fit(self, num_id: int, index: int) -> int:
        """Return the level that a paragraph really gets.

        A list made with a single level puts everything there. Word on the Mac printed so.
        """
        num = self._nums.get(num_id)
        abstract = None if num is None else self._abstract(num.abstract)
        if num is None or abstract is None or not abstract.single:
            return index
        return index if index in abstract.levels or index in num.levels else 0

    def level(self, num_id: int, index: int) -> Level | None:
        """Return a level as this ``numId`` shows it."""
        num = self._nums.get(num_id)
        if num is None:
            return None
        if index in num.levels:
            return num.levels[index]
        return self.base_level(num_id, index)

    def base_level(self, num_id: int, index: int) -> Level | None:
        """Return a level of the abstract list, without overrides."""
        num = self._nums.get(num_id)
        abstract = None if num is None else self._abstract(num.abstract)
        return None if abstract is None else abstract.levels.get(index)

    def start_override(self, num_id: int, index: int) -> int | None:
        """Return the start value that this ``numId`` forces on a level."""
        num = self._nums.get(num_id)
        return None if num is None else num.starts.get(index)


class Counters:
    """The running numbers of one story, such as the body or one text box."""

    def __init__(self, numbering: Numbering, language: str) -> None:
        self._numbering = numbering
        self._language = language
        self._values: dict[int, dict[int, int]] = {}
        self._seen: set[int] = set()
        self._waiting: dict[tuple[int, int], int] = {}
        """Start values that wait for the first paragraph of a deeper level."""
        self._context: dict[int, dict[int, str]] = {}
        self.met_unknown_format = False

    def advance(self, num_id: int, index: int, *, force: int | None = None) -> ListItem | None:
        """Count one paragraph and return its number."""
        numbering = self._numbering
        list_id = numbering.list_id(num_id)
        level = numbering.level(num_id, index)
        if list_id is None or level is None:
            return None
        base = numbering.base_level(num_id, index) or level
        values = self._values.setdefault(list_id, {})
        restarts = False
        if num_id not in self._seen:
            # The start overrides of a num act once, when the num is first met. Word does not
            # save them for later: a level above the first one used just goes on counting.
            self._seen.add(num_id)
            restarts = numbering.start_override(num_id, index) is not None
            for deeper in range(index + 1, LEVELS):
                override = numbering.start_override(num_id, deeper)
                if override is not None:
                    values.pop(deeper, None)
                    self._waiting[num_id, deeper] = override
        waiting = self._waiting.pop((num_id, index), None)
        if force is not None:
            values[index] = force
        elif restarts:
            values[index] = numbering.start_override(num_id, index) or 0
        elif index in values:
            values[index] += 1
        elif waiting is not None:
            values[index] = waiting
        else:
            values[index] = base.start
        for deeper in [i for i in values if i > index]:
            below = numbering.base_level(num_id, deeper)
            restart = None if below is None else below.restart
            limit = deeper if restart is None or restart > deeper else restart
            if index < limit:
                del values[deeper]
        for higher in range(index):
            if higher not in values:
                above = numbering.base_level(num_id, higher)
                values[higher] = 0 if above is None else above.start
        return self._item(num_id, list_id, index, level, values)

    def _item(
        self, num_id: int, list_id: int, index: int, level: Level, values: dict[int, int]
    ) -> ListItem:
        shown: set[int] = set()
        if level.is_bullet:
            text = _bullet_text(level)
        else:
            text = self._expand(num_id, index, level, values, shown)
        context = self._context.setdefault(list_id, {})
        for deeper in [i for i in context if i >= index]:
            del context[deeper]
        full = text
        if not level.is_bullet and text:
            # Only a real paragraph above adds its number. A skipped level adds nothing.
            parents = [i for i in context if i < index]
            if parents and not any(i < index for i in shown):
                full = join_labels(context[max(parents)], text)
            context[index] = full
        return ListItem(
            text=text,
            suffix=level.suffix,
            list_id=list_id,
            num_id=num_id,
            level=index,
            value=values[index],
            path=tuple(values[i] for i in range(index + 1)),
            shown=frozenset(shown),
            bullet=level.is_bullet,
            full=strip_period(full),
            format=level.format,
            hidden=bool(level.look.hidden),
        )

    def _expand(
        self, num_id: int, index: int, level: Level, values: dict[int, int], shown: set[int]
    ) -> str:
        """Fill in the ``%1`` to ``%9`` of a level."""
        too_deep = False

        def fill(match: re.Match[str]) -> str:
            nonlocal too_deep
            wanted = int(match[1]) - 1
            if wanted > index:
                too_deep = True
                return ""
            source = self._numbering.level(num_id, wanted)
            name = "decimal" if source is None else source.format
            if name in {"none", "bullet"}:
                return ""
            if level.legal and name != "decimalZero":
                name = "decimal"
            shown.add(wanted)
            self.met_unknown_format |= not is_supported(name, self._language)
            return format_number(values.get(wanted, 0), name, self._language)

        text = _PLACEHOLDER.sub(fill, level.text)
        # Word prints nothing at all when a level asks for a number below its own.
        return "" if too_deep else text[:_MAX_LABEL]


def strip_period(label: str) -> str:
    """Drop one full stop from the end of a number, as Word's references do."""
    label = label.strip()
    return label[:-1] if label.endswith(".") and len(label) > 1 else label


def join_labels(parent: str, own: str) -> str:
    """Join a number to the number of its parent, as Word's references do."""
    parent = parent.strip()
    own = own.strip()
    if parent.endswith(".") and not own[:1].isalnum():
        parent = parent[:-1]
    return parent + own
