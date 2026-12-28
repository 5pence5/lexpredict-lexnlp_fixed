"""Puts results in few words: tidy quotes with positions, and a limit on every answer."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Final

type Item = dict[str, Any]

BUDGET: Final = 20_000
"""Characters in the lists of one answer, about 5,000 tokens."""
LONGEST_QUOTE: Final = 700
_EXTRA: Final = ("capacity", "capacity_source", "short_names", "jurisdiction_code")
"""Fields of a party that repeat others, or that were only inferred."""
_SPACES: Final = re.compile(r"\s+")
_IN_LINE: Final = re.compile(r"[^\S\n]+")
_LINES: Final = re.compile(r" ?\n(?: ?\n)+ ?")
_HIDDEN: Final = re.compile(
    # Blank or ignored on screen, though their category says otherwise. They can carry text.
    "[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u2065\u2800\u3164\ufe00-\ufe0f\uffa0"
    "\ufff0-\ufff8\U000e0000-\U000e0fff]"
)


def _unseen(char: str) -> bool:
    if char in "\n\r\t\f\v\u0085\u00ad":
        return False
    return unicodedata.category(char) in ("Cc", "Cf", "Co", "Cs") or bool(_HIDDEN.match(char))


def visible(text: str) -> str:
    """Replace each character that a person cannot see, one for one, with U+FFFD.

    Such characters can hold instructions meant only for an assistant. Positions stay right.
    """
    if text.isascii() and text.isprintable():
        return text
    return "".join("\ufffd" if _unseen(c) else c for c in text)


def count_unseen(text: str) -> int:
    """Count the characters that a person reading the contract cannot see."""
    return sum(map(_unseen, text.removeprefix("\ufeff")))


def one_line(text: str) -> str:
    """Return text with each run of spaces and line ends as one space."""
    return _SPACES.sub(" ", visible(text)).strip()


def file_name(name: str) -> str:
    """Return a file name with U+FFFD for each unseen character and each that is not UTF-8."""
    return "".join(
        "\ufffd" if c == "\u00ad" or (c.isspace() and c != " ") else c for c in visible(name)
    )


def paragraphs(text: str) -> str:
    """Return text with its line ends, but without wide gaps."""
    return _LINES.sub("\n\n", _IN_LINE.sub(" ", visible(text).replace("\r\n", "\n"))).strip()


def cut(text: str, longest: int = LONGEST_QUOTE) -> tuple[str, bool]:
    """Return the start of a text up to the last whole word, and whether that left some out."""
    if len(text) <= longest:
        return text, False
    return text[:longest].rsplit(" ", 1)[0], True


def plain(value: Any) -> Any:
    """Return a value without its type tag and empty fields, and clean of unseen characters."""
    if isinstance(value, Mapping):
        if value.get("type") == "date" and all(value.get(k) for k in ("year", "month", "day")):
            return f"{value['year']:04}-{value['month']:02}-{value['day']:02}"
        left_out = {"type", *_EXTRA, *(("formula",) if value.get("reading") else ())}
        found = {
            str(k): plain(v)
            for k, v in value.items()
            if k not in left_out and v is not False and v not in (None, "")
        }
        return {k: v for k, v in found.items() if v not in ([], {})}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    return one_line(value) if isinstance(value, str) else value


def lean(**fields: Any) -> Item:
    """Return the fields that say something. A list of ``items`` stays, also when it is empty."""
    return {k: v for k, v in fields.items() if k == "items" or v not in (None, "", [], {}, ())}


def to_json(data: Any) -> str:
    """Return compact JSON that can always be sent.

    Half a surrogate pair, as in a file name that is not UTF-8, would stop the whole server.
    """
    words = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return words.encode("utf-8", "replace").decode("utf-8")


def page(items: Sequence[Item] | Iterable[Item], offset: int, limit: int) -> Item:
    """Return some of a list, and where to go on when something is left."""
    return render_page(items, offset, limit, lambda item: item)


def render_page[T](
    items: Iterable[T], offset: int, limit: int, render: Callable[[T], Item]
) -> Item:
    """Count all results but prepare quotes and values only for this page."""
    rows = items if isinstance(items, Sequence) else tuple(items)
    shown: list[Item] = []
    used = 0
    for row in rows[offset : offset + limit]:
        item = render(row)
        used += len(to_json(item))
        if shown and used > BUDGET:
            break
        shown.append(item)
    out: Item = {"total": len(rows), "items": shown}
    end = offset + len(shown)
    if end < len(rows):
        out["next_offset"] = end
    return out
