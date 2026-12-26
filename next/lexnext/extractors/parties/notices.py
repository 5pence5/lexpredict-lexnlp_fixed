# SPDX-License-Identifier: MIT

"""Reading party addresses from the notices clause."""

from __future__ import annotations

import re

from lexnext.scanning import may_have_words

from .identity import CompanyNames
from .introduction import Draft, clean
from .legal_forms import strip_form
from .places import PLACE
from .records import Alias, Value

_NOTICE = re.compile(r"(?i)\bnotices?\b[^.]{0,250}?(?:address|writing|written|deliver|sent|mail)")
_END = re.compile(
    r"(?i)\s{0,6}(?:\n\s{0,6}\n|\b(?:attn|attention|att|tel|telephone|phone|fax|facsimile|telecopy|telecopier|telex|e-?mail|with\s{1,6}(?:a\s{1,6})?(?:copy|copies)|copy\s{1,6}to|if\s{1,6}to|and\s{1,6}(?:if\s{1,6})?to|to\s{0,6}:|or\s{1,6}to|contact|princip(?:al|le)\s{1,6}contact)\b|;(?!\s{0,6}(?:suite|floor|unit|room|[A-Z][a-z]+,\s[A-Z]{2}\s))|\n\s{0,6}\(?[a-z0-9]{1,3}[).]\s)"
)
_ZIP = re.compile(
    r"\b[A-Z]{2}\.?,?\s+\d{5}(?:-\d{4})?\b|\b\d{5}(?:-\d{4})?\b|\b[A-Z]{1,2}\d[\dA-Z]?\s?\d[A-Z]{2}\b|\b[A-Z]\d[A-Z]\s?\d[A-Z]\d\b|"
    + PLACE
)


def notice_addresses(text: str, drafts: list[Draft], shorts: list[list[Alias]]) -> dict[int, Value]:
    """Return notice addresses, by position in ``drafts``."""
    out: dict[int, Value] = {}
    cues = [m.start() for m in _NOTICE.finditer(text)]
    companies = CompanyNames(drafts)
    for at in reversed(cues):
        region_end = min(len(text), at + 2600)
        for i, draft in enumerate(drafts):
            if i in out:
                continue
            forms = [f for f in (draft.name, strip_form(draft.name) if draft.name else None) if f]
            forms += [a.text for a in draft.aliases] + [a.text for a in shorts[i]]
            for form in sorted(set(forms), key=len, reverse=True):
                words = [w for w in re.split(r"[\s,]+", form) if w]
                if not may_have_words(text, words, at, region_end):
                    continue
                pattern = re.compile(
                    r"(?i)(?:(?:if\s+)?(?:to|for)\s+(?:the\s+)?|\n\s*(?:the\s+)?|:\s*(?:the\s+)?|\)\s*)"
                    + "("
                    + r"[\s,]+".join(map(re.escape, words))
                    + r")(?!\w)"
                )
                value = None
                for match in pattern.finditer(text, at, region_end):
                    end = match.end()
                    if resolved := companies.resolve(text, match.start(1), end):
                        if i not in resolved.parties:
                            continue
                        end = resolved.end
                    value = _read(text, end, min(region_end, end + 420))
                    if value:
                        break
                if value:
                    out[i] = value
                    break
        if len(out) == len(drafts):
            break
    return out


def _read(text: str, start: int, end: int) -> Value | None:
    first = re.compile(
        r"(?:\d{1,6}[A-Z]?(?:-\d+)?,?\s+(?:[A-Z]|\d+(?:st|nd|rd|th))|(?:One|Two|Three|Suite|Room|Unit|Floor|P\.?\s?O\.?\s+Box|Building|c/o)\s+[\w#])"
    ).search(text, start, end)
    if not first or first.start() - start > 220:
        return None
    if re.search(
        r"(?i)\bif\s+to\b|with\s+a\s+copy|copy\s+to|\bshall\b|days?\b", text[start : first.start()]
    ):
        return None
    stop = _END.search(text, first.start() + 8, end)
    limit = stop.start() if stop else end
    # Lines of an address can be separated by blank lines, so read up to the postcode or country.
    marks = [
        m.end() for m in _ZIP.finditer(text, first.start() + 6, min(limit, first.start() + 220))
    ]
    if not marks:
        return None
    finish = marks[0]
    for mark in marks[1:]:
        if mark - finish <= 16:
            finish = mark
    return Value(clean(text[first.start() : finish]), first.start(), finish, "notices")
