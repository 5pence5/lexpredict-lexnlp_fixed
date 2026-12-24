# ruff: noqa: RUF001
"""Checks on what a side ties itself to: exclusivity, competing, audits, insurance, its own work.

They start from the ``contract.*`` facts and speak only when the sentence also says plainly who is
bound. Those facts miss some clauses, so nothing here is ever reported as missing.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any, Final

from lexnext.core.values import DurationValue

from .contract import EVERYONE, Contract, Sentence, rx
from .ending import bans_after_the_end, days, said
from .model import Point

_MODAL: Final = (
    r"(?:shall|will|must|may|can|agrees?|covenants?|undertakes?|is|are|has|have|hereby|does)"
)
_DOES: Final = rx(rf"\b{_MODAL}\b")
_FAR: Final = 260


def _facts(contract: Contract, kind: str) -> Iterator[tuple[Sentence, Any, int, int]]:
    """Yield the sentence of each fact, its value, and where its words stand in the text."""
    for fact in contract.result.of_kind(kind):
        if fact.value is None or contract.attachment_at(fact.start):
            continue
        at = next((p for p in fact.parts if p.role == "action"), fact)
        sentence = Sentence(fact.start, fact.end, contract.text[fact.start : fact.end])
        yield sentence, fact.value, at.start, at.end


def _doer(contract: Contract, sentence: Sentence, at: int) -> str | None:
    """Return the one party that is the subject of the verb at a position."""
    who = contract.subject_of(max(sentence.start, at - _FAR), at)
    return None if who is None or who == EVERYONE else who


def _point(
    contract: Contract,
    sentence: Sentence,
    at: int,
    end: int,
    *,
    check: str,
    title: str,
    why: str,
    weight: int,
    sure: bool = True,
    party: str = "",
    group: Any = "one_sided",
) -> Point:
    return Point(
        check=check,
        group=group,
        title=re.sub(r"^you\b", "You", title),
        why=why,
        quotes=(contract.quote_around(sentence, at - sentence.start, end - sentence.start),),
        sure=sure,
        weight=weight,
        party=party,
    )


# -- being the only one ----------------------------------------------------------------

_BUYS: Final = rx(
    rf"""\b(?P<modal>{_MODAL})\b[^.;]{{0,60}}?\b(?:purchase|buy|order|source|procure)\b"""
)
_NOBODY_ELSE: Final = rx(
    r"""\b(?P<modal>shall|will|may|must|agrees?|covenants?|undertakes?)\s+(?:\w+\s+){0,2}?not\b"""
)
_ANYONE: Final = rx(
    r"""\bany\s+other\b|\bother\s+than\b|\banyone\b|\banybody\b|\bothers\b|\bexclusively\b"""
)
"""Without these, "any third party" may only say who the customers are."""
_GIVEN: Final = rx(
    r"""\b(?P<verb>grants?|appoints?|engages?|licen[cs]es|designates?|retains)\s+
        (?:to\s+)?(?P<to>[^.;]{0,90}?)\b(?:an?|the|its|as)\s+(?:\w+,?\s+){0,3}?
        (?:sole|exclusive)\b"""
)
_HAS_IT: Final = rx(
    r"""\b(?P<modal>shall|will|has|have|is|receives?)\s+(?:(?:have|be|receive|hereby
        |granted)\s+)*(?:an?|the)\s+(?:\w+\s+){0,2}?(?:sole|exclusive)\b"""
)
_TRADE_RIGHT: Final = rx(
    r"""\b(?:distribut\w+|resell\w*|sell|selling|market|marketing|agen(?:t|cy)|suppl(?:y|ier)
        |representative|manufactur\w+|dealer|franchise\w*|sponsor\w*|licen[cs]\w+|promot\w+
        |commerciali[sz]\w+|publish\w*|provider)\b"""
)
_OWN_AFFAIRS: Final = rx(
    r"""\b(?:prosecut\w+|defen[ds]\w*|settle|litigat\w+|negotiat\w+|terminat\w+|enforce\w*
        |inconsistent|contrary|conflict\w*|publici\w+|press\s+release|imply|governmental|securities|offering|placement|merger|acquisition\s+proposal|escrow|proxy)\b"""
)


_ONLY_IF: Final = rx(r"\W*(?:\([a-z\d]+\)\s*)?(?:if|in\s+the\s+event|should|where)\b")
"""The duty may never arise."""


def exclusivity(contract: Contract) -> Iterator[Point]:
    """Find a promise to deal with nobody else, or to make somebody the only one."""
    found: list[Point] = []
    rivals = {f.start for f in contract.result.of_kind("contract.non_compete")}
    for sentence, value, at, end in _facts(contract, "contract.exclusivity"):
        near = contract.text[max(sentence.start, at - 160) : min(sentence.end, end + 160)]
        if value.form == "others" and sentence.start in rivals:
            continue  # told as a limit on competing
        if _OWN_AFFAIRS.search(near):
            continue
        if value.form == "purchase":
            verb = _BUYS.search(contract.text, max(sentence.start, at - 80), end)
            who = _doer(contract, sentence, verb.start()) if verb else None
            if who:
                name = contract.name(who)
                found.append(
                    _point(
                        contract,
                        sentence,
                        at,
                        end,
                        check="exclusivity",
                        title=f"{name} must buy from one source only.",
                        why="Check what happens if that source cannot deliver or raises its price.",
                        weight=60,
                        sure=not _ONLY_IF.match(sentence.text),
                    )
                )
        elif value.form == "others":
            ban = _NOBODY_ELSE.search(contract.text, max(sentence.start, at - 80), end)
            who = _doer(contract, sentence, ban.start()) if ban else None
            if who:
                name = contract.name(who)
                found.append(
                    _point(
                        contract,
                        sentence,
                        at,
                        end,
                        check="exclusivity",
                        title=f"{name} may not deal with others on this subject.",
                        why="Check how far this goes, how long it lasts and what is excepted.",
                        weight=58,
                        sure=_ANYONE.search(near) is not None,
                    )
                )
        elif _TRADE_RIGHT.search(near):
            found.extend(_only_one(contract, sentence, at, end))
    if found:
        yield max(found, key=lambda p: (p.sure, p.weight, -p.quotes[0].start))


def _only_one(contract: Contract, sentence: Sentence, at: int, end: int) -> Iterator[Point]:
    begin = max(sentence.start, at - _FAR)
    given = None
    for match in _GIVEN.finditer(contract.text, begin, end):
        given = match
    if given is not None:
        giver = _doer(contract, sentence, given.start("verb"))
        taker = contract.first_meant(given.start("to"), given.end())
        if giver is None or len(taker) != 1 or EVERYONE in taker or giver in taker:
            return
        holder = next(iter(taker))
    else:
        has = _HAS_IT.search(contract.text, max(begin, at - 60), end)
        found = _doer(contract, sentence, has.start()) if has else None
        if found is None:
            return
        holder = found
    name = contract.name(holder)
    yield _point(
        contract,
        sentence,
        at,
        end,
        check="exclusivity",
        title=f"{name} gets an exclusive right.",
        why="Check for what, where and how long, and how it can be lost. "
        "Others are shut out while it lasts.",
        weight=54,
        party=name,
    )


# -- competing while the contract runs ------------------------------------------------------

_FORBIDS: Final = rx(
    r"""\b(?P<modal>shall|will|may|must|agrees?|covenants?|undertakes?)\b[^.;]{0,40}?
        \b(?:not(?!\s+(?:be\s+)?limited)|refrain)\b"""
)
_RIVAL: Final = rx(r"\bcompet(?:e|es|ing|itive|itors?|ition)\b")
_NOT_A_BAN: Final = rx(
    r"""\b(?:except\s+(?:as|that)|provided|nothing|enforceab\w+|reform\w*|court
        |reasonable\s+and\s+necessary|acknowledges?|stock|shares|bids?|bidding
        |competitive\s+(?:and|pric\w+|rates?|terms|basis|advantage))\b"""
)


def competing_now(contract: Contract) -> Iterator[Point]:
    """Find a ban on competing that is not already told as a long ban after the end."""
    if any("compete" in p.title for p in bans_after_the_end(contract)):
        return
    for sentence, value, at, end in _facts(contract, "contract.non_compete"):
        near = contract.text[at : min(sentence.end, end + 80)]
        ban = _FORBIDS.search(contract.text, max(sentence.start, at - 60), end)
        if ban is None or not _RIVAL.search(near) or _NOT_A_BAN.search(near):
            continue
        both = value.scope == "both"
        who = None if both else _doer(contract, sentence, ban.start())
        if not both and who is None:
            continue
        name = "Each side" if both else contract.name(str(who))
        length = value.length if isinstance(value.length, DurationValue) else None
        if value.after_end and length is not None:
            when = f" for {said(length)} after the end"
        elif value.after_end:
            when = ", also after the end"
        else:
            when = ""
        yield _point(
            contract,
            sentence,
            at,
            end,
            check="competing",
            title=f"{name} must accept limits on competing or working with competitors{when}.",
            why="Check which business it covers and where. It may reach further than this deal.",
            weight=60 if both else 64,
            sure=not (value.after_end and (length is None or days(length) > 3650)),
        )
        return


# -- audits --------------------------------------------------------------------------------

_LOOKS: Final = rx(
    r"""\b(?P<modal>may|can|(?:shall|will)\s+(?:have|be)\b|has|have|is|reserves?)\b[^.;]{0,120}?
        \b(?:audit|inspect|examine)\b"""
)
_LIMITS: Final = rx(
    r"""\bnotice\b|\breasonabl\w+|\bbusiness\s+hours\b|\bworking\s+hours\b|\bmutually\b
        |\bonce\b|\btwice\b|\bmore\s+than\b|\bper\s+(?:year|annum|calendar)\b|\bannual\w*
        |\bappointment\b|\badvance\b|\bconvenient\b|\bday\w*['’]?\b|\bregular\s+hours\b"""
)
_INSPECTS_GOODS: Final = rx(r"\b(?:goods|deliver\w+|shipments?|materials?|samples?)\b")


def audit_without_limits(contract: Contract) -> Iterator[Point]:
    """Find a right to look at the other side's books or premises with no limit beside it."""
    first: Point | None = None
    for sentence, value, at, end in _facts(contract, "contract.audit"):
        after = contract.sentence_after(sentence)
        before = contract.sentence_at(sentence.start - 2)
        around = " ".join(s.text for s in (before, sentence, after) if s is not None)
        if _LIMITS.search(around):
            return  # a limit in one place may well be meant for all
        if first is not None or not value.covers or value.scope == "both":
            continue
        looks = _LOOKS.search(contract.text, max(sentence.start, at - 80), sentence.end)
        who = _doer(contract, sentence, looks.start()) if looks else None
        if looks is None or who is None or _INSPECTS_GOODS.search(sentence.text):
            continue
        things = " and ".join(value.covers)
        name = contract.name(who)
        first = _point(
            contract,
            sentence,
            at,
            end,
            check="audit_unlimited",
            title=f"{name} may inspect {things}, and no notice or limit was found.",
            why="Check when, how often and at whose cost this can happen.",
            weight=56,
            party=name,
        )
    if first is not None:
        yield first


# -- insurance ------------------------------------------------------------------------------

_INSURES: Final = rx(
    r"""\b(?P<modal>shall|will|must|agrees?\s+to|undertakes?\s+to)\s+(?!not\b)[^.;]{0,140}?
        \b(?:maintain|carry|obtain|procure|purchase|keep|have|provide|secure|effect
        |take\s+out)\b[^.;]{0,300}?\binsur"""
)
_TYPES: Final = {
    "general_liability": "general liability",
    "product_liability": "product liability",
    "professional_liability": "professional liability",
    "employers_liability": "employer’s liability",
    "workers_compensation": "workers’ compensation",
    "automobile": "vehicles",
    "property": "property",
    "umbrella": "umbrella cover",
    "cyber": "cyber risks",
    "clinical_trials": "clinical trials",
    "business_interruption": "business interruption",
    "cargo": "cargo",
    "media": "media liability",
}


def insurance(contract: Contract) -> Iterator[Point]:
    """Find a duty of one side to hold named types of insurance."""
    found: dict[str, tuple[Sentence, int, int, list[str]]] = {}
    others = False
    for sentence, value, at, end in _facts(contract, "contract.insurance"):
        types = [_TYPES[c] for c in value.covers if c in _TYPES]
        if re.search(r"\ball\s+risks\s+(?:that|which)\b", sentence.text, re.I):
            types = [t for t in types if t != "property"]  # whatever may go wrong, not "all risks"
        others = others or value.additional_insured
        if value.scope == "both":
            return
        duty = _INSURES.search(contract.text, max(sentence.start, at - 80), sentence.end)
        if duty and re.search(r"\binformation\b|\b(?:coverage|cover)\s+under\b", duty[0], re.I):
            continue  # what is needed to take out a policy, or a place under one that exists
        who = _doer(contract, sentence, duty.start()) if duty else None
        if who and types and who not in found:
            found[who] = (sentence, at, end, types)
        elif who and types:
            found[who][3].extend(t for t in types if t not in found[who][3])
    if len(found) != 1:
        return
    who, (sentence, at, end, types) = next(iter(found.items()))
    listed = ", ".join(types[:4]) + (" and more" if len(types) > 4 else "")
    name = contract.name(who)
    yield _point(
        contract,
        sentence,
        at,
        end,
        check="insurance",
        title=f"{name} must hold insurance ({listed}).",
        why="Check that the policies it has cover this"
        + (", and that the others named in the contract are on them." if others else "."),
        weight=46,
        group="money",
    )


# -- who owns the work ------------------------------------------------------------------------

_MADE_BY: Final = rx(
    r"""\b(?:made|created|developed|conceived|prepared|produced|authored|invented|generated
        |discovered|written|reduced\s+to\s+practice|performed)\b[^.;]{0,120}?\bby\s+"""
)
_MAKES: Final = rx(
    r"""\b(?:may|shall|will|has|have|is|are|might)?\s*(?:solely\s+or\s+jointly\s+)?
        (?:conceives?|creates?|develops?|makes?|invents?|prepares?|authors?|discovers?
        |conceived|created|developed|made)\b"""
)
_GIVES_UP: Final = rx(
    r"""\b(?P<modal>(?:does\s+)?hereby|agrees?\s+to|shall|will|irrevocably|assigns?)\b[^.;]{0,120}?
        \b(?:assigns?|conveys?|transfers?)\b"""
)
_BELONGS: Final = rx(
    r"""\b(?:property\s+of|owned\s+(?:\w+\s+)?by|vests?\s+(?:\w+\s+)?in|belongs?\s+to
        |for\s+the\s+benefit\s+of|works?[\s-]+(?:made[\s-]+)?for[\s-]+hire[^.;]{0,40}?\b(?:for|of))\s+"""
)
_OWNS: Final = rx(r"\b(?:shall|will)\s+(?:\w+\s+){0,3}?(?:own|be\s+the\s+(?:\w+\s+){0,3}?owner)\b")
_OLD_RIGHTS: Final = rx(
    r"""\b(?:purchase\s+price|bill\s+of\s+sale|schedules?\s+[a-z\d]|acquired\s+assets
        |assigned\s+(?:intellectual|patents?|trademarks?)|(?:upon|after|following|surviv\w+|if|unless)\s+[^.;]{0,60}?\b(?:terminat\w+
        |expir\w+)|regulatory\s+(?:filings?|approvals?)|joint\w*\s+(?:own\w*|inventions?)|jointly\s+(?:by|owned))\b"""
)


_NOT_ITS: Final = rx(r"\b(?:shall|will|does|do)\s+not\s+(?:\w+\s+){0,2}?(?:own|acquire|claim)\b")

_NEW_WORK: Final = rx(
    r"""\b(?:work\s+products?|deliverables|foreground\s+\w+|(?:such|any|all)\s+(?:new\s+)?
        (?:developments|works|inventions|improvements|materials|results))\b"""
)

_SHARED_OUT: Final = rx(
    r"\b(?:either|both|each|solely|independent\w*|relat\w+\s+(?:solely|exclusively))\b"
)
"""Each side may own its share, or what comes from its own material."""


def ownership(contract: Contract) -> Iterator[Point]:
    """Find a rule that what one side makes belongs to the other."""
    best: Point | None = None
    makers: set[str] = set()
    unnamed: dict[str, Point] = {}
    for sentence, value, at, end in _facts(contract, "contract.ip_ownership"):
        if (
            value.scope == "both"
            or _OLD_RIGHTS.search(sentence.text)
            or _NOT_ITS.search(sentence.text)
        ):
            continue
        givers = {
            _doer(contract, sentence, sentence.start + m.start())
            for m in _GIVES_UP.finditer(sentence.text)
        }
        if len(givers - {None}) > 1:
            continue  # each side gives the other what is based on its material
        maker, owner = _maker(contract, sentence), _owner(contract, sentence, at, end)
        if maker is None and value.how in {"assigned", "promised"}:
            gives = _GIVES_UP.search(contract.text, max(sentence.start, at - 60), end)
            if gives and _MAKES.search(sentence.text):
                maker = _doer(contract, sentence, gives.start())
        if (
            maker is None
            and owner is not None
            and _NEW_WORK.search(sentence.text)
            and not _SHARED_OUT.search(sentence.text)
        ):
            named = contract.name(owner)
            unnamed.setdefault(
                owner,
                _point(
                    contract,
                    sentence,
                    at,
                    end,
                    check="work_ownership",
                    title=f"New work under this contract belongs to {named}.",
                    why="Check what counts as new work, and whether whoever makes it may use it.",
                    weight=56,
                    sure=value.how != "promised",
                    party=named,
                ),
            )
        if maker is None or owner is None or maker == owner:
            continue
        makers.add(maker)
        now = value.how != "promised"
        a, b = contract.name(maker), contract.name(owner)
        point = _point(
            contract,
            sentence,
            at,
            end,
            check="work_ownership",
            title=f"What {a} makes under this contract belongs to {b}."
            if now
            else f"{a} must sign over to {b} the rights in what it makes.",
            why=f"Check that this leaves {a} what it had before, and whether it may use the work.",
            weight=62 if now else 58,
            party=b,
        )
        if best is None or point.weight > best.weight:
            best = point
    if best is not None:
        if len(makers) == 1:
            yield best
    elif len(unnamed) == 1:
        yield from unnamed.values()


def _maker(contract: Contract, sentence: Sentence) -> str | None:
    for match in _MADE_BY.finditer(contract.text, sentence.start, sentence.end):
        named = contract.first_meant(match.end(), min(sentence.end, match.end() + 40))
        if len(named) == 1 and EVERYONE not in named:
            return next(iter(named))
        if named:
            return None
    return None


def _owner(contract: Contract, sentence: Sentence, at: int, end: int) -> str | None:
    text = contract.text
    if owns := _OWNS.search(text, sentence.start, sentence.end):
        return _doer(contract, sentence, owns.start())
    if belongs := _BELONGS.search(text, sentence.start, sentence.end):
        named = contract.first_meant(belongs.end(), min(sentence.end, belongs.end() + 40))
    elif gives := _GIVES_UP.search(text, max(sentence.start, at - 60), end):
        to = re.compile(r"\bto\s+(?:the\s+)?", re.I).search(text, gives.end(), sentence.end)
        if to is None:
            return None
        named = contract.first_meant(to.start(), min(sentence.end, to.end() + 30))
    else:
        return None
    return next(iter(named)) if len(named) == 1 and EVERYONE not in named else None
