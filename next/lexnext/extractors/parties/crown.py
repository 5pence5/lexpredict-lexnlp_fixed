# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001 - long patterns, and quotes as contracts print them
"""Finding who is bound when an office holder signs, and who a one-sided promise is made to.

"The Honourable A. Reed, Premier of the State of Alder, acting for and on behalf of the said
State (the “State”)" makes the State the party, not the Premier.
"""

from __future__ import annotations

import re

from .introduction import Draft, clean
from .names import has_form, read_name
from .records import Alias
from .roles import is_role, only_role

_OFFICER = re.compile(
    r"\b(?i:the\s+)?(?:(?i:(?:right\s+)?honou?rable)|(?i:minister|premier|treasurer|governor|attorney[\s-]general)\b)"
)
_STATE = r"(?i:state|commonwealth|crown|government|province|territory)"
_BEHALF = re.compile(
    rf"\bon\s+behalf\s+of\s+(?:the\s+)?(?P<said>said\s+)?(?P<what>{_STATE}\b(?:\s+of\s+(?:the\s+)?[A-Z][A-Za-z]+(?:\s[A-Z][A-Za-z]+){{0,2}})?)"
)
_NAMED_STATE = re.compile(
    rf"\b{_STATE}\s+of\s+(?:the\s+)?[A-Z][A-Za-z]+(?:\s(?!(?i:and)\b)[A-Z][A-Za-z]+){{0,2}}"
)
_LABEL = re.compile(
    r"[^()\"“;]{0,120}\(\s*(?:here(?:in)?after\s+(?:called|referred\s+to\s+as)\s+)?[\"“‘']?(?:[Tt]he\s+)?(?P<label>[A-Z][A-Za-z]+(?:\s[A-Z][a-z]+)?)[\"”’']?\s*\)"
)


def bind_states(text: str, drafts: list[Draft]) -> list[Draft]:
    """Put the State in the place of the minister who acts for it in the opening."""
    out = list(drafts)
    for behalf in _BEHALF.finditer(text, 0, min(len(text), 8000)):
        begin = max(0, behalf.start() - 450)
        officers = list(_OFFICER.finditer(text, begin, behalf.start()))
        if not officers:
            continue
        # The first office holder after the last full label is the one who acts.
        closed = text.rfind(")", begin, behalf.start())
        officers = [o for o in officers if o.start() > closed] or officers[-1:]
        start = officers[0].start()
        span = behalf.span("what")
        if " of " not in text[slice(*span)].lower():
            named = list(_NAMED_STATE.finditer(text, start, behalf.start()))
            if not named:
                continue
            span = named[-1].span()
        label = _LABEL.match(text, behalf.end())
        if label is None:
            continue
        name = clean(text[slice(*span)])
        end = label.end()
        alias = Alias(label["label"], *label.span("label"), is_role(label["label"]))
        inside = [d for d in out if start <= d.start < end]
        state = Draft(name, *span, kind="government", aliases=[alias], score=5.0, sure=True)
        out = [d for d in out if d not in inside and d.name != name]
        out.append(state)
        return sorted(out, key=lambda d: d.start)
    return out


_PROMISED = re.compile(
    r"\b(?i:undertakings?|assurances?|commitments?)\s+(?:(?:is|are)\s+)?(?:given\s+|made\s+)?(?:to|in\s+favou?r\s+of)\s+(?:the\s+)?(?=[A-Z])"
)
# "By THE CROWN ... in favour of: ALDER LIMITED"
_FAVOUR = re.compile(r"\b(?i:in\s+favou?r\s+of)\s*:?\s+(?:the\s+)?(?=[A-Z])")
_BY = re.compile(r"(?m)^[ \t]*(?:By|BY)\s*:?\s+(?=[A-Z])")
_PLAIN_LABEL = re.compile(r"\s{0,3}\(\s*(?:the\s+)?([A-Z][A-Za-z]+(?:\s[A-Z][A-Za-z]+){0,2})\s*\)")
_BODY_END = re.compile(
    r"(?i)\b(?:commission|authority|council|agency|office|department|ministry|regulator|board|secretary\s+of\s+state.*|commissioners?.*)$"
)


def _party_at(text: str, pos: int) -> Draft | None:
    span = read_name(text, pos, min(len(text), pos + 300))
    if span is None:
        return None
    name = clean(text[slice(*span)])
    if only_role(name):
        return None
    draft = Draft(name, *span, score=3.0)
    if not has_form(name):
        draft.kind = "government"
    after = re.compile(r"[^()\n;]{0,200}").match(text, span[1])
    if label := _PLAIN_LABEL.match(text, after.end() if after else span[1]):
        draft.aliases.append(Alias(clean(label[1]), *label.span(1), is_role(label[1])))
    return draft


def promise_parties(text: str, drafts: list[Draft]) -> list[Draft]:
    """Add who a deed or an undertaking is given to, when one party or none is known."""
    window = min(len(text), 4000)
    favour = _FAVOUR.search(text, 0, window)
    by = _BY.search(text, 0, favour.start()) if favour else None
    if favour and by:
        pair = [_party_at(text, by.end()), _party_at(text, favour.end())]
        both = [d for d in pair if d is not None]
        if len(both) == 2:
            return both
    if len(drafts) != 1:
        return drafts
    for match in _PROMISED.finditer(text, 0, window):
        taker = _party_at(text, match.end())
        if taker and taker.name != drafts[0].name and _BODY_END.search(taker.name or ""):
            return sorted([*drafts, taker], key=lambda d: d.start)
    return drafts
