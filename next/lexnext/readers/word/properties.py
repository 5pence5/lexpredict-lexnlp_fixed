"""Paragraph and character properties, and how styles hand them down."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Final
from xml.etree import ElementTree as ET

_OFF: Final = frozenset({"0", "false", "off", "none"})
_MAX_NUMBER: Final = 2_147_483_647


def is_on(element: ET.Element | None) -> bool | None:
    """Return the state of an on/off property, or ``None`` when it is not there."""
    if element is None:
        return None
    return element.get("w_val", "1").strip().lower() not in _OFF


def to_int(value: str | None) -> int | None:
    """Read a whole number the way Word does, and ignore what is not one."""
    if value is None:
        return None
    try:
        number = int(float(value)) if "." in value else int(value)
    except (ValueError, OverflowError):
        return None
    return number if abs(number) <= _MAX_NUMBER else None


def int_child(parent: ET.Element | None, tag: str) -> int | None:
    """Return the ``w:val`` of a child as a number."""
    child = parent.find(tag) if parent is not None else None
    return None if child is None else to_int(child.get("w_val"))


@dataclass(frozen=True, slots=True)
class Look:
    """Character properties that change what a reader sees. ``None`` means not stated."""

    bold: bool | None = None
    italic: bool | None = None
    underline: bool | None = None
    caps: bool | None = None
    hidden: bool | None = None
    size: int | None = None
    double_underline: bool | None = None
    strike: bool | None = None

    def over(self, base: Look) -> Look:
        """Return these properties with gaps filled from ``base``."""
        return Look(
            base.bold if self.bold is None else self.bold,
            base.italic if self.italic is None else self.italic,
            base.underline if self.underline is None else self.underline,
            base.caps if self.caps is None else self.caps,
            base.hidden if self.hidden is None else self.hidden,
            base.size if self.size is None else self.size,
            base.double_underline if self.double_underline is None else self.double_underline,
            base.strike if self.strike is None else self.strike,
        )

    def toggled(self, other: Look) -> Look:
        """Combine a character style with a paragraph style. Setting both switches off."""

        def flip(one: bool | None, two: bool | None) -> bool | None:
            if one is None or two is None:
                return two if one is None else one
            return one != two

        return Look(
            flip(self.bold, other.bold),
            flip(self.italic, other.italic),
            other.underline if self.underline is None else self.underline,
            flip(self.caps, other.caps),
            flip(self.hidden, other.hidden),
            other.size if self.size is None else self.size,
            other.double_underline if self.double_underline is None else self.double_underline,
            flip(self.strike, other.strike),
        )


PLAIN: Final = Look()


def read_look(properties: ET.Element | None) -> Look:
    """Read the character properties from a ``w:rPr`` element."""
    if properties is None or not len(properties):
        return PLAIN
    underline = properties.find("w_u")
    line = None if underline is None else underline.get("w_val", "single").lower()
    lines = is_on(properties.find("w_strike")), is_on(properties.find("w_dstrike"))
    return Look(
        is_on(properties.find("w_b")),
        is_on(properties.find("w_i")),
        None if line is None else line != "none",
        is_on(properties.find("w_caps")),
        is_on(properties.find("w_vanish")),
        int_child(properties, "w_sz"),
        None if line is None else "double" in line,
        None if lines == (None, None) else any(lines),
    )


@dataclass(frozen=True, slots=True)
class ParagraphProperties:
    """What one ``w:pPr`` element says. ``None`` means not stated."""

    style: str | None = None
    num_id: int | None = None
    level: int | None = None
    outline: int | None = None
    left: int | None = None
    first: int | None = None
    centred: bool | None = None
    new_page: bool | None = None

    def over(self, base: ParagraphProperties) -> ParagraphProperties:
        """Return these properties with gaps filled from ``base``."""
        return ParagraphProperties(
            self.style,
            base.num_id if self.num_id is None else self.num_id,
            base.level if self.level is None else self.level,
            base.outline if self.outline is None else self.outline,
            base.left if self.left is None else self.left,
            base.first if self.first is None else self.first,
            base.centred if self.centred is None else self.centred,
            base.new_page if self.new_page is None else self.new_page,
        )


EMPTY: Final = ParagraphProperties()


def read_paragraph_properties(properties: ET.Element | None) -> ParagraphProperties:
    """Read a ``w:pPr`` element."""
    if properties is None:
        return EMPTY
    style = properties.find("w_pStyle")
    numbering = properties.find("w_numPr")
    indent = properties.find("w_ind")
    alignment = properties.find("w_jc")
    left = first = None
    if indent is not None:
        left = to_int(indent.get("w_left") or indent.get("w_start"))
        hanging = to_int(indent.get("w_hanging"))
        first = to_int(indent.get("w_firstLine")) if hanging is None else -hanging
    return ParagraphProperties(
        None if style is None else style.get("w_val"),
        int_child(numbering, "w_numId"),
        int_child(numbering, "w_ilvl"),
        int_child(properties, "w_outlineLvl"),
        left,
        first,
        None if alignment is None else alignment.get("w_val") == "center",
        is_on(properties.find("w_pageBreakBefore")),
    )


@dataclass(frozen=True, slots=True)
class Style:
    """A style with everything it inherits already filled in."""

    id: str
    name: str = ""
    paragraph: ParagraphProperties = EMPTY
    look: Look = PLAIN


@dataclass(slots=True)
class Styles:
    """The styles part."""

    default_look: Look = PLAIN
    default_paragraph: ParagraphProperties = EMPTY
    default_style: str | None = None
    language: str = "en"
    _raw: dict[str, ET.Element] = field(default_factory=dict)
    _done: dict[str, Style] = field(default_factory=dict)

    @classmethod
    def read(cls, root: ET.Element | None) -> Styles:
        """Read the styles part, which may be missing."""
        styles = cls()
        if root is None:
            return styles
        run_defaults = root.find("w_docDefaults/w_rPrDefault/w_rPr")
        styles.default_look = read_look(run_defaults)
        if run_defaults is not None and (lang := run_defaults.find("w_lang")) is not None:
            styles.language = lang.get("w_val") or "en"
        styles.default_paragraph = read_paragraph_properties(
            root.find("w_docDefaults/w_pPrDefault/w_pPr")
        )
        for element in root.iter("w_style"):
            identifier = element.get("w_styleId")
            if identifier is None or identifier in styles._raw:
                continue
            styles._raw[identifier] = element
            kind = element.get("w_type", "paragraph")
            if kind == "paragraph" and element.get("w_default", "0") not in _OFF:
                styles.default_style = identifier
        return styles

    def get(self, identifier: str | None) -> Style | None:
        """Return a style with inherited properties, or ``None`` when it does not exist."""
        if identifier is None or identifier not in self._raw:
            return None
        found = self._done.get(identifier)
        if found is not None:
            return found
        chain: dict[str, None] = {}
        current: str | None = identifier
        while current in self._raw and current not in chain and current not in self._done:
            chain[current] = None
            based = self._raw[current].find("w_basedOn")
            current = None if based is None else based.get("w_val")
        base = self._done.get(current or "") or Style("")  # A circle begins from nothing.
        for name in reversed(chain):
            element = self._raw[name]
            title = element.find("w_name")
            own = read_paragraph_properties(element.find("w_pPr"))
            base = Style(
                name,
                "" if title is None else title.get("w_val", ""),
                replace(own.over(base.paragraph), style=name),
                read_look(element.find("w_rPr")).over(base.look),
            )
            self._done[name] = base
        return base
