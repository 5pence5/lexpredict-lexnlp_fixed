# SPDX-License-Identifier: MIT
"""How the words of a web page are printed, from its tags and their ``style`` attributes."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Final

_BOLD: Final = frozenset({"b", "strong"})
_ITALIC: Final = frozenset({"i", "em", "cite", "dfn", "var"})
_UNDERLINE: Final = frozenset({"u", "ins"})
_STRIKE: Final = frozenset({"s", "strike", "del"})
INLINE: Final = (
    _BOLD
    | _ITALIC
    | _UNDERLINE
    | _STRIKE
    | {"a", "abbr", "big", "code", "font", "label", "mark", "nobr", "q", "small", "span"}
    | {"sub", "sup", "tt"}
)
_LONGEST_STYLE: Final = 5_000


@dataclass(frozen=True, slots=True)
class Look:
    """What a reader sees at a place in the page."""

    bold: bool = False
    italic: bool = False
    underline: bool = False
    double_underline: bool = False
    strike: bool = False


PLAIN: Final = Look()


@dataclass(frozen=True, slots=True)
class Style:
    """What one element says about itself. ``None`` means that it does not say."""

    bold: bool | None = None
    italic: bool | None = None
    underline: bool = False
    double_underline: bool = False
    strike: bool = False
    hidden: bool = False
    block: bool | None = None
    keeps_space: bool | None = None
    list_type: str | None = None
    gap_before: bool = False  # room that a reader sees as a space
    gap_after: bool = False

    def on(self, base: Look) -> Look:
        """Return the look inside this element. A line through or below words cannot be undone."""
        return replace(
            base,
            bold=base.bold if self.bold is None else self.bold,
            italic=base.italic if self.italic is None else self.italic,
            underline=base.underline or self.underline,
            double_underline=base.double_underline or self.double_underline,
            strike=base.strike or self.strike,
        )


@lru_cache(maxsize=4096)
def read_style(tag: str, text: str) -> Style:
    """Read what a tag and its ``style`` attribute say."""
    given: dict[str, str] = {}
    for item in text[:_LONGEST_STYLE].lower().split(";"):
        name, colon, value = item.partition(":")
        if colon:
            given[name.strip()] = value.replace("!important", "").strip()
    line = " ".join(
        given.get(name, "")
        for name in ("text-decoration", "text-decoration-line", "text-decoration-style")
    ).split()
    border = given.get("border-bottom", "") + " " + given.get("border-bottom-style", "")
    below = set(border.split()) if tag in INLINE else set[str]()
    double = "double" in below or ("underline" in line and "double" in line)
    plain = "none" in line  # <u style="text-decoration: none">
    display = given.get("display", "")
    space = given.get("white-space", "")
    return Style(
        bold=_is_bold(given.get("font-weight", "")) if "font-weight" in given
        else True if tag in _BOLD else None,
        italic=given["font-style"].startswith(("italic", "oblique")) if "font-style" in given
        else True if tag in _ITALIC else None,
        underline=double or "solid" in below or "underline" in line
        or (tag in _UNDERLINE and not plain),
        double_underline=double,
        strike="line-through" in line or (tag in _STRIKE and not plain),
        hidden=display == "none" or given.get("visibility") in {"hidden", "collapse"},
        block=None if not display else display in {"block", "list-item", "flex", "grid"},
        keeps_space=None if not space else space.startswith(("pre", "break-spaces")),
        list_type=given.get("list-style-type") or _first_known(given.get("list-style", "")),
        gap_before=any(_is_wide(given.get(f"{n}-left", "")) for n in ("padding", "margin")),
        gap_after=any(_is_wide(given.get(f"{n}-right", "")) for n in ("padding", "margin"))
        or (
            display.startswith("inline-")
            and any(_is_wide(given.get(n, "")) for n in ("width", "min-width"))
        ),
    )  # fmt: skip


_LENGTH: Final = re.compile(r"(\d{0,6}(?:\.\d{1,6})?)(pt|px|em|rem|in|cm|mm|%)")
_WIDE: Final = {"pt": 3, "px": 4, "em": 0.25, "rem": 0.25, "in": 0.04, "cm": 0.1, "mm": 1, "%": 1}


def _is_wide(value: str) -> bool:
    """Return whether room beside words is at least as wide as a space."""
    found = _LENGTH.fullmatch(value)
    if found is None or not found[1].strip("."):
        return False
    return float(found[1]) >= _WIDE[found[2]]


def _is_bold(value: str) -> bool:
    return value in {"bold", "bolder"} or bool(re.fullmatch(r"[6-9]\d\d|1000", value))


def _first_known(value: str) -> str | None:
    known = {"none", "decimal", "disc", "circle", "square"}
    known |= {f"{size}-{kind}" for size in ("lower", "upper") for kind in ("alpha", "latin")}
    known |= {"lower-roman", "upper-roman"}
    return next((word for word in value.split() if word in known), None)
