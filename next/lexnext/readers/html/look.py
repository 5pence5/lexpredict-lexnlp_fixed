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
_IMPORTANT: Final = re.compile(r"!\s*important$")
_SPECIAL: Final = re.compile(
    r"""(?s)/\*.*?(?:\*/|\Z)|"(?:[^"\\]|\\.)*(?:"|\Z)|'(?:[^'\\]|\\.)*(?:'|\Z)|\\.|[()]"""
)
_DISPLAY: Final = frozenset(
    {"none", "contents", "block", "inline", "run-in", "flow", "flow-root", "list-item"}
    | {"inline-block", "flex", "inline-flex", "grid", "inline-grid", "table", "inline-table"}
    | {"table-row-group", "table-header-group", "table-footer-group", "table-row", "table-cell"}
    | {"table-column-group", "table-column", "table-caption", "ruby", "ruby-base", "ruby-text"}
    | {"ruby-base-container", "ruby-text-container", "inherit", "initial", "unset", "revert"}
    | {"revert-layer"}
)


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
    displayed: bool | None = None
    visible: bool | None = None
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


def _properties(text: str) -> dict[str, str]:
    """Keep the last declaration of each property at the highest priority."""
    given: dict[str, str] = {}
    important: set[str] = set()
    for item in _outside_literals(text.lower()).split(";"):
        name, colon, value = item.partition(":")
        if not colon:
            continue
        name = name.strip()
        value = value.strip()
        priority = _IMPORTANT.search(value)
        if priority:
            value = value[: priority.start()].rstrip()
        if not value or (name == "display" and not _DISPLAY.issuperset(value.split())):
            continue
        # A shorthand sets both, even when it gives only one of them.
        names = (
            ("text-decoration-line", "text-decoration-style")
            if name == "text-decoration"
            else (name,)
        )
        for key in names:
            if priority:
                important.add(key)
            elif key in important:
                continue
            given[key] = value
    return given


def _outside_literals(text: str) -> str:
    """Ignore comments, strings and function arguments, including semicolons in them."""
    out: list[str] = []
    depth = start = 0
    for token in _SPECIAL.finditer(text):
        if not depth:
            out.append(text[start : token.start()])
            out.append(" " if token[0].startswith("/*") else "?")
        if token[0] == "(":
            depth += 1
        elif depth and token[0] == ")":
            depth -= 1
        start = token.end()
    if not depth:
        out.append(text[start:])
    return "".join(out)


def read_style(tag: str, text: str) -> Style:
    """Read what a tag and its ``style`` attribute say."""
    return _style(tag, text[:_LONGEST_STYLE])


@lru_cache(maxsize=4096)
def _style(tag: str, text: str) -> Style:
    given = _properties(text) if text else {}
    line = given.get("text-decoration-line", "").split()
    default = not line or line[0] in {"revert", "revert-layer"}
    underline = tag in _UNDERLINE if default else "underline" in line
    strike = tag in _STRIKE if default else "line-through" in line
    border = given.get("border-bottom", "") + " " + given.get("border-bottom-style", "")
    below = set(border.split()) if tag in INLINE else set[str]()
    double = "double" in below or (
        underline and "double" in given.get("text-decoration-style", "").split()
    )
    display = given.get("display", "")
    visibility = given.get("visibility")
    space = given.get("white-space", "")
    return Style(
        bold=_is_bold(given.get("font-weight", "")) if "font-weight" in given
        else True if tag in _BOLD else None,
        italic=given["font-style"].startswith(("italic", "oblique")) if "font-style" in given
        else True if tag in _ITALIC else None,
        underline=double or "solid" in below or underline,
        double_underline=double,
        strike=strike,
        displayed=None if display in {"", "revert", "revert-layer"} else display != "none",
        visible=False if visibility in {"hidden", "collapse"}
        else True if visibility in {"visible", "initial"} else None,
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
