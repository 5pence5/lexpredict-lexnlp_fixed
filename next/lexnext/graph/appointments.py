# SPDX-License-Identifier: MIT
"""Read a defined appointment corroborated by a later duty of that office holder."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Final

from .agencies import AGENCY
from .facts import Facts, Party, Range, Term

APPOINTMENT: Final = "graph.appointment"
NON_CONTRACTING: Final = frozenset((AGENCY, APPOINTMENT))

_WORD: Final = r"[A-Z][A-Za-z-]{1,35}"
_POST: Final = r"(?:Director|Manager|Investigator|Administrator|Coordinator|Supervisor|Officer)"
_APPOINT: Final = re.compile(
    rf"(?:[Tt]he\s+)?(?P<work>{_WORD}(?:\s+{_WORD}){{0,2}})\s+"
    r"(?:(?:shall|will)\s+be|is)\s+(?:managed|directed|administered|coordinated|supervised)\s+by\s+"
    rf"(?:the\s+)?(?P<post>(?P<owner>{_WORD}(?:\s+{_WORD}){{0,4}})['\u2019]s\s+"
    rf"(?:{_WORD}\s+){{0,2}}{_POST})\s*\(\s*(?:the\s+)?"
    rf'(?P<opening>["\u201c])(?:[Tt]he\s+)?(?P<role>\w+(?:\s+\w+){{0,2}}\s+{_POST})'
    r'(?P<closing>["\u201d])\s*\)'
)
_START: Final = re.compile(r"(?:\A|[.!?]\s+)(?:\d+(?:\.\d+)*\.?\s+)?\Z")
_END: Final = re.compile(
    r"(?:\s+as\s+(?:identified|listed|named|specified)\s+in\s+"
    r"(?:Appendix|Schedule|Exhibit|Annex)\s+[A-Z0-9]{1,8})?\s*(?:[.!](?=\s|\Z)|\Z)"
)
_UNSETTLED: Final = re.compile(
    r"\b(?:and|or|any|either|possible|proposed|candidate|replacement|successor|former|"
    r"interim|acting|alternate|joint|retired|prospective|nominee)\b",
    re.I,
)
_SUBJECT: Final = re.compile(r"(?:\A|[.!?]\s+)(?:\d+(?:\.\d+)*\.?\s+)?(?:[Tt]he\s+)?\Z")
_DIRECT: Final = re.compile(
    r"\s+(?:shall|must|will)\s++(?:not\s++)?+(?=[^\W\d_])"
    r"(?!(?:be|cease|vacate|join|leave|appoint)\b)",
    re.I,
)
_STATUS: Final = re.compile(
    r"\b(?:signator(?:y|ies)|resign\w*|replac\w*|retire\w*|becom\w*|step\s+down|"
    r"as\s+(?:(?:an?|the)\s+)?party|"
    r"(?:sign|execute|enter\s+into|join)\s+(?:(?:an?|the|this)\s+)?(?:agreement|contract))\b",
    re.I,
)
_ATTACHMENT: Final = re.compile(
    r"(?:^[ \t]*|(?<=[.!?])\s+)(?:exhibit|schedule|appendix|annex|attachment)\b", re.I | re.M
)


def _name(words: str) -> str:
    return " ".join(words.split()).casefold().removeprefix("the ").replace("\u2019", "'")


def _designation(text: str, term: Term) -> re.Match[str] | None:
    """Require a whole appointment sentence, not a condition, proposal or list."""
    if term.end - term.start > 280 or not re.search(_POST, term.term):
        return None
    m = _APPOINT.fullmatch(text, *term.range)
    if (
        not m
        or _UNSETTLED.search(m[0])
        or not _START.search(text, max(0, term.start - 60), term.start)
        or not _END.match(text, term.end)
        or (m["opening"] == '"') != (m["closing"] == '"')
        or _name(m["role"]) != _name(term.term)
        or _name(m["role"].rsplit(maxsplit=1)[0]) != _name(m["work"])
    ):
        return None
    return m


def _uses(facts: Facts, term: Term, title: str, role: str, post: str) -> tuple[Range, ...]:
    """Trust a global name only when every use is a direct, unambiguous subject.

    An actor tag can cover just “Project Manager” in “the Supplier Project
    Manager”. Check the words before the tag too. A conflicting employer,
    replacement, signature or reference outside these duties blocks the name.
    """
    text = facts.text
    allowed: dict[int, Range] = {}
    confirmed = False
    for duty in facts.norms:
        if not duty.bearer or duty.kind not in ("obligation", "prohibition"):
            continue
        a, b = duty.bearer
        if a < term.end or not _SUBJECT.search(text, max(0, a - 60), a):
            continue
        label = _name(text[a:b])
        if (
            label in (title, role, post)
            and _DIRECT.match(text, b, duty.end)
            and not _STATUS.search(text, b, duty.end)
        ):
            allowed[b] = duty.bearer
            confirmed |= label == title
    if not confirmed:
        return ()
    # A definition in an attachment can have a different scope.
    end = max(allowed)
    if _ATTACHMENT.search(text, 0, end) or any(
        c.start < end and _ATTACHMENT.match(c.label) for c in facts.clauses
    ):
        return ()
    phrase = "|".join(re.escape(name) for name in (title, post, role)).replace(r"\ ", r"\s+")
    phrase = phrase.replace("'", r"['\u2019]")
    for m in re.finditer(rf"\b(?:{phrase})\b", text, re.I):
        if term.start <= m.start() and m.end() <= term.end:
            continue
        if not (span := allowed.get(m.end())) or m.start() < span[0]:
            return ()
    return tuple(sorted(allowed.values()))


def with_appointment(facts: Facts) -> Facts:
    """Recognise one office holder while keeping the original contracting parties."""
    if not facts.parties or not facts.terms or not facts.norms:
        return facts
    matches = [(t, m) for t in facts.terms if (m := _designation(facts.text, t))]
    if len(matches) != 1:
        return facts
    ((term, m),) = matches
    owner, role, post = _name(m["owner"]), _name(m["role"]), _name(m["post"])
    title = f"{owner} {role}"
    labels = {role, title, post}
    identifier = f"appointment-{term.start}"
    owners = []
    for party in facts.parties:
        known = {_name(s) for s in (party.name, *party.aliases)}
        if known & labels or any(_name(facts.text[a:b]) in labels for a, b in party.mentions):
            return facts
        if owner in known:
            owners.append(party)
    if (
        len(owners) != 1
        or owners[0].end > term.start
        or owners[0].rule in NON_CONTRACTING
        or any(t is not term and _name(t.term) in labels for t in facts.terms)
        or any(t.start >= term.start and _name(t.term) == owner for t in facts.terms)
        or any(f.id == identifier for f in facts.all())
        or not (uses := _uses(facts, term, title, role, post))
    ):
        return facts
    holder = Party(
        id=identifier,
        start=term.start,
        end=term.end,
        rule=APPOINTMENT,
        confidence=min(term.confidence, owners[0].confidence),
        name=" ".join(m["role"].split()),
        aliases=(" ".join(m["post"].split()), " ".join((m["owner"] + " " + m["role"]).split())),
        mentions=uses,
    )
    return replace(facts, parties=(*facts.parties, holder))
