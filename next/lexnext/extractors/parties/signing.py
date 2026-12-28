# SPDX-License-Identifier: MIT
# ruff: noqa: E501, RUF001 - long patterns, and dashes and quotes as contracts print them
"""Finding parties that only the signature pages name, such as the lenders under a loan.

The opening of a loan says "the lenders party hereto", and each lender then signs in
a block of its own. This reads those blocks line by line: a company's name on a line,
and a signature line under it.
"""

from __future__ import annotations

import re
from bisect import bisect_left

from .introduction import _NOT_A_NAME, AS_ROLE, Draft, clean
from .legal_forms import same_name, strip_form
from .names import has_form, looks_organisational, read_name
from .records import Alias
from .roles import is_role, only_role
from .signatures import _ANNEX, _same_person, find_zones

_MARK = re.compile(r"(?<!\w)(?:By|BY|Per)\s*:|(?<!\w)/[sS]/|(?m:^\s*(?:By|BY)\s*_{3,})")
_LINE = re.compile(
    r"(?m)^[ \t]*(?:[A-Z]{5,}(?:[ ][A-Z]+)?:[ \t]+)?(?:(?:for|FOR|For)\s+)?(?=[A-Z0-9])"
)
_TWO = re.compile(
    r"(?P<first>.{4,60}?,?\s(?:INC\.?|LLC|L\.L\.C\.|LTD\.?|LIMITED(?!\s+(?:LIABILITY|PARTNERSHIP)\b)|CORP(?:ORATION|\.)?|L\.?P\.?|N\.A\.|S\.?A\.?|Inc\.|LLC|Ltd\.?|Corp\.))\s+(?P<second>(?!OF\b|CO\b|COMPANY)[A-Z][\w&.'’\-]+,?\s.{3,70})$",
    re.S,
)
_REST = re.compile(
    r"[\s,.]{0,20}(?:(?:an?|as|in\s+its|by\s+its|by|f/k/a|formerly|d/b/a|on\s+behalf|acting|the|successor|its)\b|\(|:|$)",
    re.I,
)
_ACTS_FOR = re.compile(
    r"(?i)[\s,]{0,9}(?:as\s+)?(?:(?:its|the|a|sole|their)\s+)?(?:sole\s+|managing\s+)?(?:general\s+partner|managing\s+member|sole\s+member|manager|investment\s+(?:manager|adviser|advisor)|attorney)\b"
)
_GROUP = re.compile(
    r"(?m)^[ \t]*(?:THE\s+|The\s+)?(?:OTHER\s+|Other\s+)?(?P<label>[A-Z][A-Za-z\- ]{3,40}?)\s*:[ \t]*$"
)
_BEFORE_BY = re.compile(
    r"(?<!\S)(?P<name>[A-Z0-9][\w.&'’\-/]*,?(?:\s(?:[A-Z(][\w.&'’)\-/]*,?|of|and|the|&)){1,11})\s+(?:as\s+[^:]{3,40}\s)?By\s*:"
)
_JOB = re.compile(
    r"\b(?:President|Director|Officer|Manager|Secretary|Treasurer|Signatory|Counsel|Principal|Partner|Associate|Agent|Chairman|\d{4})\s+|-{3,}\s*"
)
# "the lenders party hereto (the "Lenders")", "each of the undersigned (each a "Guarantor")"
_UNLISTED = re.compile(
    r"(?i:\b(?:banks|lenders|institutions|subsidiaries|guarantors|investors|holders|purchasers|stockholders|shareholders|persons|entities|undersigned)\b)[^.()\"“”]{0,200}"
    r"\((?:[^()\"“”]{0,60})[\"“](?P<label>[A-Z][A-Za-z]+(?:\s[A-Z][a-z]+)?)[\"”]"
)
_LENDING = frozenset({"Lender", "Bank"})
_NOISE = re.compile(
    r"(?i)\b(?:signature|page|agreement|amendment|exhibit|schedule|witness|title|name|notary|county|attest|counterpart|continued|address)\b"
)


def _lines(text: str, start: int, end: int) -> list[tuple[int, int, int]]:
    """Return ``(start, end, line end)`` of each company name that opens a line."""
    out: list[tuple[int, int, int]] = []
    for match in _LINE.finditer(text, start, end):
        if out and match.end() < out[-1][1]:
            continue
        stop = text.find("\n", match.end(), end)
        stop = end if stop < 0 else stop
        # A long name may go on in the next line, which can be far to the right.
        follow = re.compile(r"\s*[^\n]{0,80}").match(text, stop, min(end, stop + 200))
        span = read_name(text, match.end(), max(stop, follow.end() if follow else stop))
        if span is None or not 3 < len(clean(text[slice(*span)])) < 110:
            continue
        inner = _TWO.match(text, *span)
        if inner:  # "ACME, INC. BETA SUPPLY, LLC" stand side by side
            span = (span[0], inner.end("first"))
            stop = max(stop, span[1])
        name = clean(text[slice(*span)])
        if _NOISE.search(name) or _NOT_A_NAME.match(name) or only_role(name):
            continue
        if not looks_organisational(name) or len(name.split()) < 2:
            continue
        stop = max(stop, span[1])
        if inner or _REST.match(text[span[1] : stop].rstrip() or " "):
            out.append((*span, stop))
            if inner:
                out.append((inner.start("second"), inner.end(), stop))
    return out or _flat(text, start, end)


def _flat(text: str, start: int, end: int) -> list[tuple[int, int, int]]:
    """Read blocks that lost their line breaks: "Vice President HARBOR BANK By: /s/ Ann Lee"."""
    out: list[tuple[int, int, int]] = []
    if text.count("\n", start, end) * 300 > end - start:
        return out
    for match in _BEFORE_BY.finditer(text, start, end):
        a = match.start("name")
        jobs = list(_JOB.finditer(text, a, match.end("name")))
        a = jobs[-1].end() if jobs else a
        span = read_name(text, a, match.end("name"))
        if span is None:
            continue
        name = clean(text[slice(*span)])
        if (
            looks_organisational(name)
            and len(name.split()) > 1
            and not _NOISE.search(name)
            and not _NOT_A_NAME.match(name)
            and not only_role(name)
        ):
            out.append((*span, span[1]))
    return out


def _printed(text: str, start: int, end: int) -> int:
    """Count the characters between two places, with each run of white space as one."""
    if end - start > 3000:
        return end - start
    return len(re.sub(r"\s+", " ", text[start:end]))


def names_a_group(text: str) -> bool:
    """Say whether the opening gives a label to parties it does not list, as in "the Lenders"."""
    return bool(_UNLISTED.search(text, 0, 9000))


def signing_parties(text: str, drafts: list[Draft]) -> list[Draft]:
    """Return the companies that sign ``text`` and are not in ``drafts``."""
    zones = find_zones(text, drafts)
    if not zones:
        return []
    first = zones[0][0]
    annex = next(
        (m.start() for m in _ANNEX.finditer(text, first) if _MARK.search(text, first, m.start())),
        len(text),
    )
    found: list[Draft] = []
    for start, stop_at in zones:
        if start >= annex:
            break
        end = min(stop_at, annex)
        names = _lines(text, start, end)
        marks = [m.start() for m in _MARK.finditer(text, start, end)]
        signs = [False] * len(names)
        for i in range(len(names) - 1, -1, -1):
            stop = names[i][2]
            at = bisect_left(marks, names[i][1])
            following = marks[at] if at < len(marks) else None
            nxt = names[i + 1][0] if i + 1 < len(names) else None
            if following is not None and (nxt is None or following < nxt):
                signs[i] = _printed(text, names[i][1], following) < 330
            elif nxt is not None and _printed(text, stop, nxt) < 160:
                signs[i] = signs[i + 1]  # several companies above one signature
        for (begin, b, stop), signed in zip(names, signs, strict=True):
            a = begin
            before = text[max(start, a - 60) : a]
            if (
                not signed
                or _ACTS_FOR.match(text, b, min(end, b + 80))
                or re.search(r"(?i)(?:\bby|\bof|\bper|name|/s/|general\s+partner)\s*:?\s*$", before)
            ):
                continue
            label = re.match(
                r"(?:(?:ACCEPTED|ACKNOWLEDGED|AGREED|CONFIRMED|SIGNATURES?|AND|TO|BY|THE)\s+){0,6}(?:SIGNATURES?|AGREED(?:\s+TO)?|ACCEPTED|COMPANY|TENANT|LANDLORD|BUYER|SELLER|PURCHASER|BORROWER|LENDER|GUARANTOR|LICENSOR|LICENSEE|EMPLOYER|ADMINISTRATIVE|AGENT|LESSOR|LESSEE)\s+(?=[A-Z][\w.&,]+\s)",
                text[a:b],
            )
            if label and has_form(text[a:b]):
                a += label.end()  # "COMPANY ACME, INC."
            name = clean(text[a:b])
            if any(d.name and _is_same(d.name, name) for d in [*drafts, *found]):
                continue
            draft = Draft(name, a, b, kind="company", source="signature", score=2.0)
            _add_role(text, draft, start, stop)
            found.append(draft)
    _share_labels(text, found)
    return found


def _share_labels(text: str, found: list[Draft]) -> None:
    """Give signers the label the opening has for a group it does not list ("the Lenders")."""
    groups: dict[str, Alias] = {}
    for match in _UNLISTED.finditer(text, 0, min(len(text), 9000)):
        label = clean(match["label"])
        if is_role(label) or is_role(label.removesuffix("s")):
            groups.setdefault(
                label.removesuffix("s"),
                Alias(label, match.start("label"), match.end("label"), True),
            )
    for draft in found:
        if draft.aliases or not groups:
            continue
        lends = bool(re.search(r"(?i)\bbank|\bN\.?A\.?$|\bcredit|\blending", draft.name or ""))
        fitting = [a for k, a in groups.items() if (k in _LENDING) == lends]
        if len(groups) == 1 or len(fitting) == 1:
            draft.aliases.append(fitting[0] if len(fitting) == 1 else next(iter(groups.values())))


def _is_same(known: str, name: str) -> bool:
    a, b = strip_form(known).lower(), strip_form(name).lower()
    if re.sub(r"\W", "", known).lower().endswith(re.sub(r"\W", "", name).lower()):
        return True  # the second line of a long name
    if len(a) > 5 and re.search(rf"\w\s+(?:for\s+)?{re.escape(a)}\b", b):
        return True  # a heading or title runs into the name
    if same_name(known, name) or (not looks_organisational(known) and _same_person(known, name)):
        return True
    # A heading may shorten or lengthen a name: "Harbor Bank" for "Harbor Bank, N.A.".
    return not (has_form(known) and has_form(name)) and (a.startswith(b) or b.startswith(a))


def _add_role(text: str, draft: Draft, floor: int, stop: int) -> None:
    """Take the role from ", as a Lender" or from a heading such as "GUARANTORS:"."""
    match = AS_ROLE.match(text, draft.end, min(len(text), stop + 80))
    if match and is_role(role := clean(match["role"])):
        draft.aliases.append(Alias(role, match.start("role"), match.end("role"), True))
        return
    headings = [
        m
        for m in _GROUP.finditer(text, max(floor, draft.start - 12000), draft.start)
        if is_role(m["label"].strip())
    ]
    if headings and draft.start - headings[-1].end() < 12000:
        last = headings[-1]
        draft.aliases.append(
            Alias(clean(last["label"]), last.start("label"), last.end("label"), True)
        )
