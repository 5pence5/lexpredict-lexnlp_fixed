# ruff: noqa: RUF001
"""Checks for rights that one side can use alone."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Final

from .contract import EVERYONE, Contract, Sentence, rx
from .model import Point

_MAY: Final = (
    r"(?:may|can|(?:shall|will)\s+(?:have|be)\s+(?:the\s+)?(?:right|entitled|free)\s+to"
    r"|ha(?:s|ve)\s+the\s+(?:\w+\s+)?right\s+to|is\s+entitled\s+to"
    r"|reserves?\s+the\s+(?:\w+\s+)?right(?:\s*,[^,]{0,60},)?\s+to)"
)
_CHANGES: Final = rx(
    rf"""\b(?P<may>{_MAY})\s+(?P<between>(?:[^.;]{{0,80}}?[\s,])?)
    (?P<verb>change|modify|amend|revise|alter|increase|adjust|vary|update)\s+
    (?P<object>(?:(?!(?:timing|times?|dates?|methods?|due|of)\b)[\w'’-]+[\s,]+(?:(?:and
        |or)\s+)?){{0,5}}?)
    \b(?P<what>prices?|pricing|fees?|charges|rates?|royalt(?:y|ies)|commissions?
        |terms(?:\s+and\s+conditions)?|this\s+agreement|agreement|polic(?:y|ies)|price\s+list
        |discounts?|territory|minimum\w*|rent)\b"""
)
_ALONE: Final = rx(
    r"""\b(?:at\s+any\s+time|from\s+time\s+to\s+time|(?:sole|absolute
        |own)\s+(?:and\s+\w+\s+)?(?:discretion|option)|unilateral\w*
        |without\s+(?:the\s+)?(?:prior\s+|further\s+)?(?:notice|consent|approval)
        |(?:up)?on\s+(?:[\w()'’-]+\s+){0,8}?notice
        |by\s+(?:giving\s+)?(?:[\w()'’-]+\s+){0,8}?notice)\b"""
)
_TOGETHER: Final = rx(
    r"""\b(?:mutual\w*|both\s+parties|agreed?\s+(?:in\s+writing|by|upon)
        |written\s+(?:agreement|consent)
        |with\s+(?:\S+\s+){0,4}?(?:consent|approval)|signed\s+by
        |consent\s+of|approval\s+of|only\s+by|once\s+(?:per|a|each|every)
        |consumer\s+price\s+index|cpi|may\s+not|not\s+(?:to\s+)?exceed
        |shall\s+not\s+be\s+(?:increased|more))\b"""
)


_GUARDED: Final = rx(
    r"""\badvers\w+|\bdetriment\w*|\b(?:substantially|materially)\s+(?:diminish|reduce
        |degrade|decrease)|\b(?:may|shall|will)\s+not\s+(?:be\s+)?(?:\w+\s+){0,3}?(?:increas
        |chang|amend|modif)\w*|\bno\s+(?:such\s+)?(?:change|increase|amendment
        |modification)"""
)


def changes_alone(contract: Contract) -> Iterator[Point]:
    """Find a right of one side to change the price or the terms."""
    seen: set[str] = set()
    for sentence, match in contract.having(_CHANGES):
        near = sentence.text[max(0, match.start() - 160) : match.end() + 220]
        following = contract.sentence_after(sentence)
        if _GUARDED.search(sentence.text + " " + (following.text[:400] if following else "")):
            continue
        if (
            not _ALONE.search(near)
            or _TOGETHER.search(near)
            or re.search(r"\bnot\b", match["between"], re.I)
        ):
            continue
        at = sentence.start + match.start()
        who = contract.last_meant(max(sentence.start, at - 60), at)
        if len(who) != 1 or EVERYONE in who:
            continue
        name = contract.name(next(iter(who)))
        what = " ".join(match["what"].lower().split())
        money = re.match(r"pric|fee|charge|rate|royalt|commission|discount|rent", what) is not None
        thing = (
            "the price"
            if money
            else "the terms"
            if re.match(r"terms|this|agree", what)
            else f"the {what}"
        )
        if thing in seen:
            continue
        seen.add(thing)
        other = re.match(
            r"\s+of\s+(?!this\b|the\s+agreement\b)", sentence.text[match.end() :], re.I
        )
        owns = re.search(
            r"\b(?:its|their|his|her)\s+(?:own\s+)?(?:\w+\s+){0,3}$",
            sentence.text[: match.start("what")],
            re.I,
        )
        yield Point(
            check="change_alone",
            group="one_sided",
            title=f"{name} can change {thing} on its own.",
            why="Check whether the other side can object, or leave without a penalty.",
            quotes=(contract.quote_around(sentence, *match.span()),),
            sure=thing in {"the price", "the terms"} and not other and not (owns and not money),
            weight=84 if thing == "the terms" else 78,
            party=name,
        )


_TRANSFER: Final = r"(?:assign|transfer|novate)\b(?:\s*(?:,|or|and|/)\s*(?:\w+\s+){0,2}?\w+){0,5}?"
_CONTRACT: Final = (
    r"(?:this|the)\s+(?:\w+\s+){0,2}?(?:agreement|contract|lease|licen[cs]e|deed)"
    r"|(?:its|any|all|such|the)\s+(?:of\s+its\s+)?(?:\w+\s+){0,3}?"
    r"(?:rights?|interests?|obligations|duties|benefits?)"
)
_FREE: Final = rx(
    rf"""\b(?:may|can|(?:shall|will)\s+(?:have\s+the\s+right|be\s+(?:entitled|free))\s+to
        |has\s+the\s+right\s+to)\s+(?P<between>(?:\w+[\s,]+){{0,8}}?){_TRANSFER}[^.;]{{0,60}}?\b(?:{_CONTRACT})\b"""
)
_BARRED: Final = rx(
    rf"""\b(?:shall\s+not|may\s+not|will\s+not|must\s+not|cannot|agrees?\s+not\s+to
        |not\s+(?:be\s+)?(?:entitled|permitted)\s+to
        |no\s+right\s+to)\s+(?:\w+[\s,]+){{0,8}}?{_TRANSFER}[^.;]{{0,60}}?\b(?:{_CONTRACT})\b
    |\b(?:{_CONTRACT})\b[^.;]{{0,120}}?\b(?:may\s+not|shall\s+not|cannot|will\s+not
        |not)\s+be\s+(?:\w+[\s,]+){{0,4}}?(?:assigned|transferred|assignable)\b
    |\b(?:neither|no)\s+part(?:y|ies)\b[^.;]{{0,60}}?\b{_TRANSFER}"""
)
_CONSENT: Final = rx(
    r"\b(?:only\s+with|with\s+the|subject\s+to\s+(?:the\s+)?|obtain\w*"
    r"|prior)\b[^.;]{0,30}\b(?:consent|approval)\b"
)
_WITHOUT: Final = rx(
    r"\bwithout\b[^.;]{0,60}\b(?:consent|approval|notice)\b|\bfreely\b"
    r"|\bat\s+any\s+time\b|\bsole\s+discretion\b"
)
_LIMITED: Final = rx(
    r"\b(?:affiliate[sd]?|subsidiar\w+|merger|successor|acqui\w+|substantially\s+all"
    r"|lenders?|financing|securit\w+|provided)\b"
)


_PASS_ON: Final = rx(
    r"""\b(?:assign(?:s|ed|ing|ment|able)?|transfer(?:s|red|ring|able)?)\b[^.;]{0,80}?\b(?:this
        |the|its|their|any)\s+(?:\w+\s+){0,4}?(?:agreement|contract|rights|obligations
        |licen[cs]e|lease)\b
    |\b(?:agreement|contract|licen[cs]e|lease|rights|obligations|interests?)\b[^.;]{0,120}?
        \b(?:assign(?:ed|able)|transferred|transferable)\b"""
)


_CONSENT_ASKED: Final = re.compile(r"\b(?:consent|approval|permission)\b", re.I)


def _needs_consent_alone(
    contract: Contract, barred: list[tuple[Sentence, re.Match[str], frozenset[str]]]
) -> Iterator[Point]:
    """Find a contract that bars one side from passing it on and says nothing of the other."""
    tied = frozenset[str]().union(*(who for _, _, who in barred))
    if len(tied) != 1 or len(contract.party_ids) != 2:
        return
    ruled = {sentence.start for sentence, _, _ in barred}
    for sentence, match in contract.having(_PASS_ON):
        # Any other rule on passing it on may bind the other side as well.
        if sentence.start not in ruled and re.search(
            r"\b(?:may|shall|will|must|consent|void)\b", sentence.text, re.I
        ):
            named = contract.meant(sentence.start, sentence.start + match.end())
            if not named or named - tied:
                return
    name = contract.name(next(iter(tied)))
    other = contract.name(next(p for p in contract.party_ids if p not in tied))
    sentence, match, _ = barred[0]
    yield Point(
        check="transfer_one_sided",
        group="one_sided",
        title=f"Only {name} may not pass the contract on without consent."
        if _CONSENT_ASKED.search(sentence.text)
        else f"Only {name} may not pass the contract on.",
        why=f"No such limit was found for the other side, so {name} could find itself dealing "
        "with someone it did not choose.",
        quotes=(contract.quote_around(sentence, *match.span()),),
        weight=56,
        party=other,
    )


def transfer_by_one(contract: Contract) -> Iterator[Point]:
    """Find a contract that one side may pass on freely while the other may not."""
    free: list[tuple[Sentence, re.Match[str], str]] = []
    barred: list[tuple[Sentence, re.Match[str], frozenset[str]]] = []
    for sentence in contract.sentences:
        for match in _BARRED.finditer(sentence.text):
            at = sentence.start + match.start()
            who = contract.last_meant(max(sentence.start, at - 200), at)
            if re.search(r"\bbe\s+(?:\w+\W+){0,4}?assign|\bbe\s+transferred", match[0], re.I):
                by = re.compile(r"[^.;]{0,30}?\bby\s+", re.I).match(
                    contract.text, at + len(match[0]), sentence.end
                )
                who = (
                    contract.first_meant(by.end(), min(by.end() + 60, sentence.end))
                    if by
                    else frozenset({EVERYONE})
                )
            if re.match(r"neither|no\b", match[0], re.I):
                who = frozenset({EVERYONE})
            barred.append((sentence, match, who))
        found = _FREE.search(sentence.text)
        if found and not re.search(r"\bnot\b", found["between"], re.I):
            at = sentence.start + found.start()
            who = contract.last_meant(max(sentence.start, at - 200), at)
            rest = sentence.text[found.start() :]
            if (
                len(who) == 1
                and EVERYONE not in who
                and _WITHOUT.search(rest)
                and not (
                    _LIMITED.search(rest)
                    or _CONSENT.search(re.sub(r"without[^.;]{0,60}", "", rest, flags=re.I))
                )
            ):
                free.append((sentence, found, next(iter(who))))
    if not barred or any(not who or EVERYONE in who for _, _, who in barred):
        return
    if not free:
        yield from _needs_consent_alone(contract, barred)
        return
    sentence, match, owner = free[0]
    tied = [b for b in barred if b[2] != {owner}]
    if len(tied) != len(barred):
        return
    name = contract.name(owner)
    other = contract.name(next(iter(tied[0][2])))
    quotes = [contract.quote_around(sentence, *match.span())]
    if tied[0][0] is not sentence:
        quotes.append(contract.quote_around(tied[0][0], *tied[0][1].span()))
    yield Point(
        check="transfer_one_sided",
        group="one_sided",
        title=f"{name} can pass the contract on freely, but {other} needs consent.",
        why=f"{other} could find itself dealing with someone it did not choose.",
        quotes=tuple(quotes),
        weight=62,
        party=name,
    )
