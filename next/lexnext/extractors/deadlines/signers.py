# SPDX-License-Identifier: MIT
"""Says who signed on a date, where the page leaves no doubt.

Signature pages come in columns, and many texts run the columns together: two
names, then two dates. Dates in one row go with as many names in the same order.
When the numbers differ, or the names have no label, nobody is named.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

from .dates import DateMention

_WORD: Final = r"(?:[A-Z][\w'\u2019-]*\.?|(?:de|van|von|der|la|di|da|del|du)\b)"
_PERSON: Final = rf"(?P<name>[A-Z][\w'\u2019-]*\.?(?:[ \t]{{1,2}}{_WORD}){{1,4}})"
_NAMED: Final = re.compile(
    r"\b(?:Name|NAME|Print(?:ed)?\s+[Nn]ame|PRINT(?:ED)?\s+NAME)"
    rf"(?:\s+of\s+[Aa]uthori[sz]ed\s+[Ss]ignatory)?[ \t]*[:.]?\s{{0,30}}{_PERSON}"
)
_SIGNED: Final = re.compile(rf"(?:/s/:?|\\s\\|\b[Dd]igitally\s+signed\s+by)\s{{0,30}}{_PERSON}")
# Words that follow a name in a text without its line breaks, and are no part of it
_STOP: Final = re.compile(
    r"[ \t]+(?:Name|NAME|Title|TITLE|Its|ITS|By|BY|Date|DATE|Dated|DATED|Signature|"
    r"Printed|Print|Position|Chief|President|Market|Head|Vice|Director|Secretary|Chairman|Chair|CEO|CFO|COO|Manager|Managing|Executive|Senior|Authori[sz]ed|"
    r"Witness|For|On|Company|Inc|LLC|Ltd|Limited|Corporation|Corp|PLC|Plc|LP|LLP|Partner|"
    r"Treasurer|General|Member|Officer|Attorney|Notary)\b.*$",
    re.DOTALL,
)
_NO_PERSON: Final = re.compile(
    r"\b(?:Title|Name|Date|Dated|By|Its|Inc|LLC|Ltd|Limited|Corporation|Corp|Company|PLC|LLP|Bank|Trust|Agreement|"
    r"Signature|Position|Illegible|ILLEGIBLE|Redacted|REDACTED|Department|Authori[sz]ed)\b"
)
_REACH: Final = 700
"""How far a date may stand from the name of the one who signed."""

_NEXT: Final = 250
"""How far the signature may stand below its date."""
_NAME_NEXT: Final = re.compile(r"\s*(?:Print(?:ed)?\s+)?Name\b", re.IGNORECASE)
_DIGITAL: Final = re.compile(r"\b[Dd]igitally\s+signed\s+by\b")
_TOP: Final = 2500
"""A date this near the start of a long text belongs to the text, not to one person."""

type Span = tuple[int, int]


def signers(text: str, dates: Sequence[DateMention], signing: frozenset[int]) -> dict[int, Span]:
    """Return where the name of the signer stands, by the start of the date."""
    rows = _rows(text, [d for d in dates if d.start in signing and not _for_all(text, d)])
    if not rows:
        return {}
    first = rows[0]
    above = max(0, first[0].start - _REACH), first[0].start
    labelled = bool(_names(_NAMED, text, *above))
    # Some pages put the date above the name. Then each name follows its date.
    follows = not labelled and not _names(_SIGNED, text, *above)
    found: dict[int, Span] = {}
    for number, row in enumerate(rows):
        if follows:
            stop = rows[number + 1][0].start if number + 1 < len(rows) else len(text)
            people = _names(_SIGNED, text, row[-1].end, min(stop, row[-1].end + _NEXT))
            if len(people) != len(row):
                return {}  # one date without its name puts the order of the page in doubt
        else:
            begin = rows[number - 1][-1].end if number else 0
            begin, end = max(begin, row[0].start - _REACH), row[0].start
            people = _people(text, begin, end, len(row), labelled=labelled)
        if len(people) == len(row) and not _mixed(text, people):
            found.update(zip((d.start for d in row), people, strict=True))
    return found


def _for_all(text: str, date: DateMention) -> bool:
    """Tell whether a sentence gives the date for everybody, or a letter its own."""
    return (
        (date.start < _TOP and len(text) > 2 * _TOP)
        or re.search(r"\bday\b", text[date.start : date.end], re.IGNORECASE) is not None
        or re.search(r"\b(?:this|the|on)\s+$", text[max(0, date.start - 10) : date.start])
        is not None
    )


def _rows(text: str, dates: Sequence[DateMention]) -> list[list[DateMention]]:
    """Put dates together when nothing but labels and spaces stands between them."""
    rows: list[list[DateMention]] = []
    for date in dates:
        if rows:
            gap = text[rows[-1][-1].end : date.start]
            if len(gap) < 200 and not re.sub(r"(?i)\bdated?\b|[\s:_|.-]", "", gap):
                rows[-1].append(date)
                continue
        rows.append([date])
    return rows


def _people(text: str, start: int, end: int, count: int, *, labelled: bool) -> list[Span]:
    """Return the names beside labels or signatures, if both tell the same."""
    named = _names(_NAMED, text, start, end)
    signed = _names(_SIGNED, text, start, end)
    if not labelled and _NAME_NEXT.match(text, start, end):
        named = []  # that name stands below the date before it, and so may the others
    if len(_DIGITAL.findall(text, start, end)) > max(count, len(signed)):
        return []
    if not named or not signed:
        return named or signed
    if len(named) == len(signed):
        same = all(
            set(text[slice(*a)].lower().split()) & set(text[slice(*b)].lower().split())
            for a, b in zip(named, signed, strict=True)
        )
        return named if same else []
    # One signed without a printed name, or is printed twice
    return signed if count > 1 and len(signed) == count else []


def _mixed(text: str, people: Sequence[Span]) -> bool:
    """Tell whether one name holds another: two columns have run together."""
    words = [frozenset(text[slice(*person)].lower().split()) for person in people]
    return any(a != b and len(a & b) > 1 for a in words for b in words)


def _names(pattern: re.Pattern[str], text: str, start: int, end: int) -> list[Span]:
    spans = []
    for match in pattern.finditer(text, start, end):
        name = _STOP.sub("", match["name"])
        words = name.split()
        half = len(words) // 2
        if len(words) in (4, 6) and words[:half] == words[half:]:  # "Jo Roe Jo Roe"
            name = name[
                : name.index(words[half - 1], len(" ".join(words[: half - 1])))
                + len(words[half - 1])
            ]
        if name.endswith(".") and words[-1] not in ("Jr.", "Sr."):
            name = name[:-1]
        if len(words) < 2 or len(words[-1].strip(".")) < 2 or _NO_PERSON.search(name):
            continue
        spans.append((match.start("name"), match.start("name") + len(name)))
    return spans
