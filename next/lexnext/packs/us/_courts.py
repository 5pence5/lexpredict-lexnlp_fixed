"""Courts named in full, as forum clauses name them."""

from __future__ import annotations

import re

from lexnext.scanning import Scanner

from ._data import Court, court_key, courts
from ._ref import Ref

_ANCHOR = Scanner(r"\b(?:Courts?|COURTS?|Chancery|CHANCERY)\b")
_TOKEN = re.compile(r"[^\s,;()“”\"]+,?")
_GENERIC = frozenset(
    [
        "courtofchancery",
        "supremecourt",
        "districtcourt",
        "courtofappeals",
        "superiorcourt",
        "circuitcourt",
        "chancerycourt",
        "bankruptcycourt",
    ]
)
_SMALL = frozenset(
    [
        "of",
        "the",
        "for",
        "and",
        "in",
        "district",
        "southern",
        "northern",
        "eastern",
        "western",
        "central",
        "middle",
    ]
)


_PARLIAMENT = court_key("General Court")
"""The parliaments of Massachusetts and New Hampshire. Virginia had a court of that name."""


def find_courts(text: str) -> list[Ref]:
    """Every court that a table names, in order, without overlaps."""
    refs: list[Ref] = []
    seen: dict[str, Court] = {}
    last = 0
    for m in _ANCHOR.finditer(text):
        if m.start() < last:
            continue
        found = _widest(text, m)
        if found is None:
            continue
        start, end, court, sure = found
        if court_key(text[start:end]) == _PARLIAMENT and "Virginia" not in text:
            continue
        key = court_key(text[start:end])
        if not sure:
            if key not in seen:
                continue
            court = seen[key]
        refs.append(_ref(start, end, court, "court.name" if sure else "court.again"))
        last = end
        for short in _shorter(text[start:end]):
            seen.setdefault(short, court)
    return refs


def _shorter(name: str) -> list[str]:
    parts = re.split(
        r"\s+(?:of|for)\s+the\s+(?:State|Commonwealth|District|\w+\s+District)\b", name
    )
    return [court_key(parts[0])] if len(parts) > 1 and len(parts[0].split()) > 1 else []


def _widest(text: str, m: re.Match[str]) -> tuple[int, int, Court, bool] | None:
    low = max(0, m.start() - 70)
    gap = max(text.rfind(c, low, m.start()) for c in ';()“”"')
    before = list(_TOKEN.finditer(text, max(low, gap + 1), m.start()))
    starts = [m.start()]
    for word in reversed(before[-8:]):
        if _ANCHOR.match(word[0]) or not (
            word[0][0].isupper() or word[0].lower().strip(",") in _SMALL
        ):
            break
        if word[0][0].isupper():
            starts.append(word.start())
    ends = [m.end()]
    for word in _TOKEN.finditer(text, m.end(), min(len(text), m.end() + 110)):
        if len(ends) > 14 or not (
            word[0][0].isupper() or word[0].lower().strip(",") in _SMALL or word[0][0].isdigit()
        ):
            break
        if text[ends[-1] : word.start()].count("\n") > 1 or word[0].startswith(("Court", "COURT")):
            break
        ends.append(word.end() - word[0].endswith(","))
    if len(starts) == len(ends) == 1:
        return None
    table = courts()
    for start in reversed(starts):
        for end in reversed(ends):
            if len(text[start:end].split()) < 2:
                continue
            hits = table.get(court_key(text[start:end]))
            if hits:
                states = {c.id for c in hits}
                name = text[start:end]
                if re.search(r"[a-z]{5}\.$", name):
                    name = name[:-1]  # the full stop of the sentence
                sure = (
                    court_key(name) not in _GENERIC
                    and len(states) == 1
                    and (len(name.split()) > 3 or hits[0].place != "us")
                )
                return start, start + len(name), hits[0], sure
    if len(starts) > 1 or len(ends) > 2:
        bare = re.match(
            r"Court\s+of\s+Chancery|Supreme\s+Court|District\s+Court",
            text[m.start() : m.start() + 20],
        )
        if bare:
            return m.start(), m.start() + bare.end(), Court("", "", "", "", 0, 0), False
    return None


def _ref(start: int, end: int, court: Court, rule: str) -> Ref:
    ref = Ref(start, end, "court", rule, form="named", jurisdiction=court.place)
    ref.id = ref.work_id = f"uscourt:{court.id}"
    ref.court = court.id
    ref.title = court.name
    ref.raw_score = 0.95 if rule == "court.name" else 0.85
    return ref
