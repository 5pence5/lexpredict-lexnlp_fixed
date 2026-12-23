# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001 - long patterns, and dashes and quotes as contracts print them
"""Reading the parties of a form that prints one party in each numbered line.

"(1) [INSERT NAME] whose office is at [address] (the Institution); and (2) [Developer name]
... (Developer)". The label is then all that is known of a party, and each line is one party.
"""

from __future__ import annotations

import re

from .introduction import Draft, _describe, clean, kind_of
from .legal_forms import GOVERNMENT_RE
from .names import has_form, looks_organisational, read_name
from .records import Alias
from .roles import is_role, only_role

_OPEN = re.compile(
    r"\b(?:BETWEEN|Between|between|AMONG|among|PARTIES|Parties)\b[ \t]*:?[ \t]*(?=\n|\(1\)|[\[<])"
)
_NUMBER = re.compile(r"(?m)^[ \t]*\(?(\d)[.)]\s{1,12}(?=\S)")
_END = re.compile(
    r"\b(?:RECITALS?|BACKGROUND|WHEREAS|Recitals?|Background|Whereas|whereas|IT\s+IS\s+(?:HEREBY\s+)?AGREED|It\s+is\s+(?:hereby\s+)?agreed|NOW\s+THEREFORE)"
    r"|(?m:^[ \t]*(?:\(A\)|A\.|1\.)\s)|\beach\s+a\s+[\"“]"
)
_WORD = r"[A-Z][\w&\-]*(?:\s[A-Z][\w&\-]*){0,3}"
_LABEL = re.compile(
    rf"\(\s*(?:hereinafter\s+(?:called\s+|referred\s+to\s+as\s+)?)?[\"“‘']?\[?\s*(?i:the\s+)?[\"“‘']?(?P<a>{_WORD})\]?\s*[\"”’']?\s*(?=[),\[]|\s+or\b)"
    rf"|[-–—]\s{{0,12}}[\"“‘'](?i:the\s+)?(?P<b>{_WORD})[\"”’']"
)
# A label after a dash and an address.
_DASHED = re.compile(r"[-–—]\s*[\"“‘'](?i:the\s+)?$")
_NOT_NAMED = re.compile(
    r"\s*(?:[\[<]|_{3,}|\.{4,}|…|x{3,}|(?:The|the|A|An|Any)\s+(?:[a-z]+\s){1,3}(?:that|which|who|whose|named))"
)


def _label(text: str, start: int, end: int) -> Alias | None:
    """Return the label of one line: the last one that reads as a role, or the last of all."""
    found = [
        Alias(clean(m[m.lastgroup or "a"]), *m.span(m.lastgroup or "a"), False)
        for m in _LABEL.finditer(text, start, end)
        if not re.fullmatch(
            r"(?i)parties|party|limited|plc|company\s+number", clean(m[m.lastgroup or "a"])
        )
    ]
    roles = [a for a in found if is_role(a.text) or a.text.endswith(" User")]
    best = (roles or found)[:1]
    return (
        Alias(best[0].text, best[0].start, best[0].end, True)
        if best and roles
        else (best[0] if best else None)
    )


def _items(text: str, start: int, end: int) -> list[tuple[int, int]]:
    numbers: list[re.Match[str]] = []
    for match in _NUMBER.finditer(text, start, end):
        if int(match[1]) == len(numbers) + 1:
            numbers.append(match)
    if len(numbers) >= 2:
        stops = [m.start() for m in numbers[1:]] + [end]
        return [(m.end(), stop) for m, stop in zip(numbers, stops, strict=True)]
    # Without numbers, each paragraph is a party and "and" can stand between two.
    out: list[tuple[int, int]] = []
    for part in re.compile(r"\S(?:[^\n]|\n(?![ \t]*\n))*").finditer(text, start, end):
        if not re.fullmatch(r"(?i)\W*and\W*", part[0]):
            out.append(part.span())
    blank = any(text[a] in "[<_" for a, _ in out)
    return out if len(out) == 2 and blank and all(b - a < 900 for a, b in out) else []


def template_parties(text: str) -> list[Draft]:
    """Return one draft for each line of a form, when the usual reading would miss one."""
    window = min(len(text), 14000)
    for opening in _OPEN.finditer(text, 0, window):
        stop = _END.search(text, opening.end(), min(len(text), opening.end() + 5000))
        if stop is None:
            continue
        drafts: list[Draft] = []
        nameless = False
        plain = True
        for start, end in _items(text, opening.end(), stop.start()):
            label = _label(text, start, end)
            if label is None:
                drafts = []
                break
            span = None if _NOT_NAMED.match(text, start) else read_name(text, start, end)
            name = clean(text[slice(*span)]) if span else ""
            known = has_form(name) or looks_organisational(name) or GOVERNMENT_RE.match(name)
            dashed = bool(_DASHED.search(text[max(0, label.start - 20) : label.start]))
            sure = known or name.isupper() or (dashed and len(name.split()) > 1)
            plain = plain and bool(known) and not dashed
            if span and (only_role(name) or not sure):
                drafts = []
                break
            if span:
                draft = Draft(name, *span, kind=kind_of(name, described=False), score=4.0)
            else:
                nameless = True
                label = Alias(label.text, label.start, label.end, True)
                draft = Draft(None, label.start, label.end, kind="other", score=3.0)
            if span:
                _describe(text, draft, end)
                draft.kind = kind_of(name, draft.entity_type is not None)
            draft.aliases.append(label)
            drafts.append(draft)
        labels = {d.aliases[0].text for d in drafts}
        if len(drafts) >= 2 and (nameless or not plain) and len(labels) == len(drafts):
            return drafts
    return []
