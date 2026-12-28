# SPDX-License-Identifier: MIT
# ruff: noqa: E501, RUF001 - long patterns, and dashes and quotes as contracts print them
"""Reading the parties of a form that prints one party in each numbered line.

"(1) [INSERT NAME] whose office is at [address] (the Institution); and (2) [Developer name]
... (Developer)". The label is then all that is known of a party, and each line is one party.
"""

from __future__ import annotations

import re
from itertools import islice

from .introduction import Draft, _describe, clean, kind_of
from .legal_forms import GOVERNMENT_RE
from .names import has_form, looks_organisational, read_name
from .records import Alias
from .roles import is_role, only_role

_OPEN = re.compile(
    r"\b(?:BETWEEN|Between|between|AMONG|among|PARTIES|Parties)\b[ \t]*:?-?[ \t]*(?=\r?\n|\(1\)|[\[<])|(?m:^[ \t]*By:\d?[ \t]*$)|(?m:^)(?=\(1\)\s+[A-Z]{3})"
)
_NUMBER = re.compile(r"(?m)^[ \t]*\(?(\d)[.)]\s{1,12}(?=\S)")
_END = re.compile(
    r"\b(?:RECITALS?|BACKGROUND|WHEREAS|Recitals?|Background|Whereas|whereas|IT\s+IS\s+(?:HEREBY\s+)?AGREED|It\s+is\s+(?:hereby\s+)?agreed|NOW\s+(?:THEREFORE|IT\s+IS)|Agreed\s+terms)"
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
    # Without numbers, each line that ends in a label is a party.
    lines = [m.span() for m in re.compile(r"[^\n]*\S[^\n]*").finditer(text, start, end)]
    if 2 <= len(lines) <= 6 and all(re.match(r"\s*[\[<_]", text[a:b]) for a, b in lines):
        return lines
    # Or each paragraph is one, and "and" can stand between two.
    out: list[tuple[int, int]] = []
    for part in re.compile(r"\S(?:[^\n]|\n(?![ \t]*\n))*").finditer(text, start, end):
        if not re.fullmatch(r"(?i)\W*and\W*", part[0]):
            out.append(part.span())
    blank = any(text[a] in "[<_" for a, _ in out)
    return out if len(out) == 2 and blank and all(b - a < 900 for a, b in out) else []


_FIELD = re.compile(
    r"(?im)^[ \t]*(?:\(\d\)[ \t]*)?\[[ \t]*(?:insert[ \t]+)?(?:full[ \t]+)?name[ \t]+of[ \t]+(?:the[ \t]+)?(?P<role>[a-z]{4,20})[ \t]*\][ \t]*$"
)


def _cover_fields(text: str) -> list[Draft]:
    """Read a title page of "[INSERT NAME OF OWNER]" lines."""
    drafts: list[Draft] = []
    previous = None
    for match in _FIELD.finditer(text, 0, min(len(text), 3000)):
        if previous is not None and text[previous : match.start()].strip().lower() == "or":
            return []  # alternatives, not the names of two parties
        previous = match.end()
        role = match["role"].title()
        used = re.search(rf"\b{role}\b", text)
        spot = used.span() if used else match.span("role")
        if any(a.text == role for d in drafts for a in d.aliases):
            continue
        label = Alias(role, *spot, True)
        drafts.append(Draft(None, *match.span("role"), kind="other", aliases=[label], score=2.0))
    return drafts if len(drafts) >= 2 else []


# "Department: <Department Name>" on a line of its own
_HOLDER = re.compile(
    r"(?m)^[ \t]*(?P<role>[A-Z][A-Za-z]+(?:\s[A-Z][a-z]+)?)(?:\s[Nn]ame)?[ \t]*:[ \t]*(?:<[^<>\n]{3,60}>|\[[^\[\]\n]{3,60}\])[ \t]*$"
)


def _holder_fields(text: str) -> list[Draft]:
    """Read a details page that has a place holder for the name of each party."""
    out: dict[str, Draft] = {}
    for match in _HOLDER.finditer(text, 0, min(len(text), 5000)):
        role = match["role"]
        if is_role(role) and role not in out and re.search(rf"\b[Tt]he\s+{role}\b", text):
            label = Alias(role, *match.span("role"), True)
            out[role] = Draft(None, *match.span("role"), kind="other", aliases=[label], score=3.0)
    return list(out.values()) if 2 <= len(out) <= 4 else []


# "(1) THE KEEPER OF THE RECORDS ..., whose office is at": capitals up to the comma are one name.
_CAPITALS = re.compile(
    r"\s*(?:THE\s+)?(?P<name>[A-Z][A-Z'’&\-]+(?:,?\s+[A-Z][A-Z'’&\-]*){3,24})(?=,\s+(?:whose|a|of|having)\s)"
)

# A form can offer a choice between a person's and a company's particulars on each side.
# Keep one slot per side. Do not read the first clause to get a label for an empty slot.
_JOIN = re.compile(r"(?im)^[ \t]*and[ \t]*\r?$")
_NAME_SLOT = re.compile(
    r"(?i)\[\s*(?:insert\s+)?(?:full\s+)?(?:legal\s+)?(?:party\s+)?name"
    r"(?:\s+of\s+(?:the\s+)?(?:individual|person|company|party|organi[sz]ation|firm))?\s*\]"
)
_CHOICE = re.compile(r"(?i)\bor\s*$")


def _blank_pair(text: str, start: int, end: int) -> list[Draft]:
    """Read two blank names separated by a line saying 'and'."""
    join = _JOIN.search(text, start, end)
    if not join or _JOIN.search(text, join.end(), end):
        return []
    pair: list[Draft] = []
    for left, right in ((start, join.start()), (join.end(), end)):
        slots = list(_NAME_SLOT.finditer(text, left, right))
        if not slots or len(slots) > 2 or text[left : slots[0].start()].strip():
            return []
        if len(slots) == 2 and not _CHOICE.search(text, slots[0].end(), slots[1].start()):
            return []
        draft = Draft(None, *slots[0].span(), kind="other", score=2.0)
        if label := _label(text, slots[-1].end(), right):
            if not label.is_role:
                return []
            draft.aliases.append(label)
        pair.append(draft)
    return pair


def template_parties(text: str) -> list[Draft]:
    """Return one draft for each line of a form, when the usual reading would miss one."""
    window = min(len(text), 40000)  # a long contents page can come first
    for opening in islice(_OPEN.finditer(text, 0, window), 60):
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
            if span and (whole := _CAPITALS.match(text, start, end)):
                span = whole.span("name")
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
        if (
            opening.start() < 1600
            and opening[0].casefold().startswith(("parties", "between"))
            and (pair := _blank_pair(text, opening.end(), stop.start()))
        ):
            return pair
    return _cover_fields(text) or _holder_fields(text)
