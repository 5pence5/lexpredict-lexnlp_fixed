# ruff: noqa: RUF001
"""Checks on who pays when something goes wrong, and how much."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

from .contract import EVERYONE, Contract, Sentence, rx
from .model import Point

_DENIED: Final = (
    r"(?:(?:under|in)\s+no\s+(?:event|case|circumstances?)|not|no|neither|never|none|nor|cannot)"
)
_LOSSES: Final = (
    r"(?:(?:consequential|indirect|special|incidental(?!\s+to\b)|punitive"
    r"|exemplary)(?=[^.;]{0,120}?\b(?:damage|loss))"
    r"|loss(?:es)?\s+of\s+(?:\w+\s+){0,2}(?:profits?|revenue|business|data|goodwill"
    r"|use|savings|opportunit(?:y|ies))"
    r"|lost\s+(?:\w+\s+)?(?:profits?|revenues?|business|savings))"
)
_EXCLUDED: Final = rx(
    rf"""(?>\b{_DENIED}\b[^.;]{{0,240}}?\b(?:liable|liability|responsible)\b).{{0,600}}?\b{_LOSSES}\b
    |\b(?:waives?|disclaims?|excludes?)\b[^.;]{{0,160}}?\b{_LOSSES}\b
    |\b(?:no|neither|not)\b[^.;]{{0,120}}?\b(?:entitled|right|permitted)\s+to\s+(?:recover|claim|seek)\b[^.;]{{0,160}}?\b{_LOSSES}\b
    |\bliability\b[^.;]{{0,60}}?\bfor\b[^.;]{{0,80}}?\b{_LOSSES}\b[^.;]{{0,200}}?\b(?:is|are|shall\s+be)\s+(?:\w+\s+)?excluded\b
    |\bonly\s+be\s+(?:liable|responsible)\b[^.;]{{0,80}}?\bfor\s+(?:\w+\s+){{0,2}}?(?:direct|actual)\s+(?:damages|loss(?:es)?)\b"""
)
_CAPPED: Final = rx(
    rf"""\bliab(?:ility|ilities|le)\b[^;]{{0,700}}?\b(?:(?:not|no\s+event|never|nor
        |neither)\b[^.;]{{0,160}}?\b(?:exceed\w*|(?:be\s+)?(?:greater|more)\s+than
        |in\s+excess\s+of)
       |(?:be|is|are)\s+(?:\w+\s+){{0,3}}?(?:limited|capped)\s+(?:to|at|in))\b
    |(?>\b{_DENIED}\b[^;]{{0,400}}?\bliab(?:ility|ilities|le)\b)[^;]{{0,700}}?\b(?:exceed\w*
        |(?:greater|more)\s+than|in\s+excess\s+of)\b
    |\b(?:maximum|total|aggregate
        |entire)\s+(?:\w+\s+){{0,3}}?liability\b[^.;]{{0,200}}?\b(?:is|be|equal|limited|exceed)\b"""
)
ANY_LIMIT: Final = rx(
    r"""\b(?:liab\w+|damages|claims?|losses|indemni\w+
        |recover\w*)\b[^;]{0,500}?\b(?:exceed\w*|limited\s+to|limit\w*|capped|cap|maximum
        |greater\s+than|more\s+than|in\s+excess|sole\s+(?:and\s+exclusive\s+)?remedy
        |exclusive\s+remedy)\b
    |\b(?:limit\w*|cap|maximum|exceed)\b[^;]{0,300}?\bliab\w+
    |\b(?:no|not|neither|nor|without|never)\b[^.;]{0,160}?\b(?:liable|liability|responsible)\b"""
)
_OTHER_LIMIT: Final = rx(
    r"""\blimited\s+liability\s+(?:company|partnership)\b|\blimited\s+to\s+the\s+following\b
    |\b(?:not|without)\s+(?:be(?:ing)?\s+)?limited\s+to\b(?=[^;]{0,20}$)|\binsur(?:ance
        |ed)\b|\bcontribut(?:e|ion)\b"""
)
_GUARANTOR: Final = rx(r"\b(?:guarantors?|suret(?:y|ies))\b")
_ONE_MATTER: Final = rx(
    r"\bwith\s+(?:regard|respect)\s+to\s+(?:an?|such)\s|\bunder\s+this\s+(?:section"
    r"|article|clause|paragraph)\b"
)
_SMALL_WORDS: Final = rx(
    r"\b(?:be|will|shall|it|its|the|whatsoever|have|has|any|not|or|and|total|aggregate"
    r"|maximum|no)\b|\W"
)
_OWNER: Final = rx(r"\w(?P<mark>['’]s|(?<=s)['’])\s+(?:[\w,-]+\s+){0,6}$")
_NO_EVENT: Final = rx(r"\b(?:in|under)\s+no\s+(?:event|case|circumstances?)\b")
_AGAINST: Final = rx(r"\b(?:from|against)\s+")
_BOTH_WAYS: Final = rx(r"\bnor\s+(?:shall|will|is|are)\b|\bto\s+(?:the|each)\s+other\b")


@dataclass(frozen=True, slots=True)
class Shield:
    """A sentence that protects someone from liability."""

    sentence: Sentence
    span: tuple[int, int]
    protects: frozenset[str]


def _subject(contract: Contract, sentence: Sentence, match: re.Match[str]) -> frozenset[str]:
    """Return whose liability a sentence limits."""
    word = re.search(
        r"\bliab(?:le|ility|ilities)\b|\bresponsible\b|\bwaives?\b|\bdisclaims?\b"
        r"|\bexcludes?\b|\b(?:recover|claim|seek)\b",
        match[0],
        re.I,
    )
    if word is None:
        return frozenset()
    # "Except for liability under clause 5, in no event shall ... liability ...": the second counts.
    if no_event := _NO_EVENT.search(match[0], word.end()):
        second = re.compile(r"\bliab(?:le|ility|ilities)\b", re.I)
        word = second.search(match[0], no_event.end()) or word
    if _BOTH_WAYS.search(match[0]):
        return frozenset({EVERYONE})
    at = sentence.start + match.start() + word.start()
    owner = None
    if word[0].lower().startswith("liabilit"):
        owner = _OWNER.search(contract.text, max(sentence.start, at - 90), at)
    if owner:  # "the Supplier's total liability"
        return contract.last_meant(max(sentence.start, owner.start() - 160), owner.start("mark"))
    after = re.match(
        r"[\w]+\s+(?:\([^)]{0,80}\)\s*)?(?:incurred\s+by|of)\s+", contract.text[at : at + 120]
    )
    if after and word[0].lower().startswith("liabilit"):  # "the liability of the Supplier"
        named = contract.first_meant(at + after.end(), at + after.end() + 60)
        if named:
            return named
    if word[0].lower().startswith(("waive", "recover", "claim", "seek")):
        return _spared(contract, sentence, at)
    begin = sentence.start + max(0, match.start() - 200)
    # A comma or bracket before the subject often names the exceptions: "Except for the Buyer's ..."
    lead = contract.text[begin:at]
    cue = [
        m.end()
        for m in re.finditer(
            r"\b(?:event|circumstances?|case)\b(?:\s+(?:shall|will|whatsoever))?|,", lead, re.I
        )
    ]
    for start in reversed(cue[-3:]):
        named = contract.first_meant(begin + start, at)
        if named or _SMALL_WORDS.sub("", contract.text[begin + start : at]):
            return named  # empty when someone unknown is named here
    return contract.last_meant(begin, at)


def _spared(contract: Contract, sentence: Sentence, at: int) -> frozenset[str]:
    """Return whom a claim is given up against: "the Buyer waives claims against the Supplier"."""
    giver = contract.last_meant(max(sentence.start, at - 200), at)
    if EVERYONE in giver or len(giver) > 1:
        return frozenset({EVERYONE})
    against = _AGAINST.search(contract.text, at, min(sentence.end, at + 400))
    if against is None:
        return frozenset()
    return contract.first_meant(against.end(), min(sentence.end, against.end() + 40)) - giver


_NOT_LIABILITY: Final = rx(
    r"""\b(?:permit|allow|cause)\b[^.;]{0,80}\bliabilities\b
        |\b(?:withholding|tax)\s+(?:\w+\s+)?liabilit(?:y|ies)\b
        |\bliable\s+for\s+(?:[^\s.;]+\s+){0,8}?(?:costs?|expenses|fees|taxes|rent)\b[^.;]{0,40}?
            \b(?:that|which)\s+exceeds?\b
        |\bliable\s+to\s+(?:pay|fund|reimburse)\b"""
)
"""A promise about debts, tax to be withheld, or a share of a cost: not what a mistake costs."""


def _shields(contract: Contract, pattern: re.Pattern[str]) -> list[Shield]:
    out = []
    for sentence, match in contract.having(pattern):
        if _OTHER_LIMIT.search(match[0]) or _ONE_MATTER.search(match[0]):
            continue
        if re.search(r"\binsurance\b", sentence.text[: match.start()], re.I):
            continue  # what a policy covers
        if _NOT_LIABILITY.search(sentence.text):
            continue
        out.append(Shield(sentence, match.span(), _subject(contract, sentence, match)))
    return out


def caps(contract: Contract) -> list[Shield]:
    """Return the sentences that set a most that someone can be made to pay."""
    return _shields(contract, _CAPPED)


def exclusions(contract: Contract) -> list[Shield]:
    """Return the sentences that exclude lost profits and similar losses."""
    return _shields(contract, _EXCLUDED)


def _only(contract: Contract, shields: list[Shield]) -> str | None:
    """Return the one party that all of these protect, or ``None``."""
    named = [s.protects for s in shields]
    if not named or any(not who or EVERYONE in who for who in named):
        return None
    whom = frozenset[str]().union(*named)
    if len(whom) != 1 or len(contract.party_ids) < 2:
        return None
    party = next(iter(whom))
    # A guarantor's limit is the point of a guarantee, not a lopsided one.
    return None if _GUARANTOR.search(contract.name(party)) else party


def limits_for_one(contract: Contract) -> Iterator[Point]:
    """Find a cap or an exclusion of losses that only one party has."""
    capped, excluded = caps(contract), exclusions(contract)
    cap_for, loss_for = _only(contract, capped), _only(contract, excluded)
    if cap_for and (not excluded or loss_for == cap_for):
        name = contract.name(cap_for)
        yield Point(
            check="limit_one_sided",
            group="one_sided",
            title=f"Only {name}’s liability is limited.",
            why="No limit was found for the other side, so its liability may have no ceiling.",
            quotes=tuple(
                contract.quote_around(s.sentence, *s.span) for s in _spread(capped, excluded)
            ),
            weight=80,
            party=name,
        )
    elif cap_for:
        name = contract.name(cap_for)
        yield Point(
            check="limit_one_sided",
            group="one_sided",
            title=f"Only {name}’s liability has a ceiling.",
            why="No ceiling was found for the other side.",
            quotes=tuple(contract.quote_around(s.sentence, *s.span) for s in capped[:2]),
            weight=70,
            party=name,
        )
    elif loss_for:
        name = contract.name(loss_for)
        yield Point(
            check="limit_one_sided",
            group="one_sided",
            title=f"Only {name} is protected against claims for indirect or similar losses.",
            why="No such protection was found for the other side.",
            quotes=tuple(contract.quote_around(s.sentence, *s.span) for s in excluded[:2]),
            weight=65,
            party=name,
        )


def _spread(capped: list[Shield], excluded: list[Shield]) -> list[Shield]:
    out = capped[:1]
    out += [s for s in excluded[:1] if all(s.sentence is not o.sentence for o in out)]
    return out


# -- no limit at all --------------------------------------------------------------

_UNLIMITED: Final = rx(
    r"""\bunlimited\s+(?:liability|indemnit(?:y|ies))\b
    |\bliabilit(?:y|ies)\b[^.;]{0,160}?\b(?:shall|will|is|are|be)\s+(?:be\s+)?(?:unlimited
        |uncapped|without\s+(?:any\s+)?limit(?:ation)?\b(?!\s+(?:to|the)))
    |\bno\s+(?:limit|cap|limitation)\s+(?:on|to|of)\s+(?:\w+\s+){0,4}?liabilit(?:y|ies)\b"""
)
_BY_LAW: Final = rx(
    r"""\b(?:death|personal\s+injur\w+|fraud\w*|cannot\s+be\s+(?:limited|excluded)|by\s+law
        |partners?hip|general\s+partner|unlimited\s+liability\s+compan\w+)\b"""
)


def unlimited(contract: Contract) -> Iterator[Point]:
    """Find liability that the contract says has no limit."""
    for sentence, match in contract.having(_UNLIMITED):
        if _BY_LAW.search(sentence.text) or re.search(r"\b(?:not|no\s+event)\b", match[0], re.I):
            continue
        who = contract.meant(sentence.start + match.start(), sentence.start + match.end())
        who = who or contract.first_meant(sentence.start, sentence.start + match.start())
        names = [contract.name(p) for p in who if p != EVERYONE]
        whose = (
            f"{names[0]}’s liability" if len(names) == 1 and EVERYONE not in who else "Liability"
        )
        yield Point(
            check="unlimited_liability",
            group="money",
            title=f"{whose} has no limit here.",
            why="The contract says so in words, so any cap elsewhere may not apply.",
            quotes=(contract.quote_around(sentence, *match.span()),),
            weight=88,
        )


# -- indemnities --------------------------------------------------------------------

_INDEMNIFIES: Final = rx(
    r"""\b(?:shall|will|must|agrees?\s+to|undertakes?\s+to|hereby|does|do
        |is\s+obligated\s+to|be\s+required\s+to)\s+(?:(?:at\s+(?:its|their|his
        |her)\s+(?:own\s+|sole\s+)?(?:cost|expense)|fully|jointly|severally|also|hereby
        |protect|defend|and|release|save|hold|harmless|further|to\s+the\s+(?:fullest
        |maximum)\s+extent\s+permitted\s+by\s+(?:applicable\s+)?law)[\s,]+){0,8}?indemnif(?:y
        |ies)\b
    |\bindemnif(?:ies|y)\s+and\s+(?:hold|save|defend|agrees?)\b|\b(?:shall
        |will)\s+(?:\w+\s+){0,4}hold\s+(?:\w+\s+){0,8}harmless\b"""
)
_TO_COME: Final = rx(r"\bagreement\s+(?:will|shall)\s+(?:provide|contain|include)\b")
_EACH_OTHER: Final = rx(r"[^.;]{0,60}?\b(?:each\s+other|one\s+another|the\s+other)\b")
_ANY_INDEMNITY: Final = rx(
    r"\bindemnif\w+|\bindemnit(?:y|ies)\b|\bhold\s+(?:\S+\s+){0,12}?harmless\b"
)
_OWN_FAULT: Final = rx(
    r"""\b(?:even\s+if|whether\s+or\s+not|regardless\s+of\s+whether|notwithstanding
        |including)\b[^.;]{0,160}?
    \b(?:caused|arising|resulting|due|attributable|result(?:s|ed)?|contributed)\b[^.;]{0,120}?
    \b(?:sole|joint|concurrent|contributory|active|passive
        |own)\b[^.;]{0,60}?\bnegligence\b[^.;]{0,30}?\bof\s+(?:the\s+|any\s+|such\s+)?(?:indemni\w+
        |[A-Z]\w+)"""
)


def one_indemnity(contract: Contract) -> Iterator[Point]:
    """Find an indemnity that only one party gives."""
    givers: list[tuple[Sentence, re.Match[str], frozenset[str]]] = []
    for sentence, match in contract.having(_INDEMNIFIES):
        who = contract.last_meant(
            sentence.start + _subject_from(sentence, match), sentence.start + match.start()
        )
        if _TO_COME.search(sentence.text, 0, match.start()):
            continue
        if _EACH_OTHER.match(sentence.text, match.end()):
            who = frozenset({EVERYONE})
        givers.append((sentence, match, who))
    if not givers or any(not who or EVERYONE in who for _, _, who in givers):
        return
    whom = frozenset[str]().union(*(who for _, _, who in givers))
    if len(whom) != 1 or len(contract.party_ids) < 2:
        return
    giver = next(iter(whom))
    # The other side may give one in words that were not recognised as a promise.
    known = {id(s) for s, _, _ in givers}
    others = [
        s
        for s, m in contract.having(_ANY_INDEMNITY)
        if id(s) not in known and _hints_at_other(contract, s, m, giver)
    ]
    name = contract.name(giver)
    sentence, match, _ = givers[0]
    yield Point(
        check="indemnity_one_sided",
        group="one_sided",
        title=f"Only {name} gives an indemnity.",
        why="It must cover the other side’s losses, and nothing was found the other way round.",
        quotes=(contract.quote_around(sentence, *match.span()),),
        sure=not others,
        weight=60,
    )


def _subject_from(sentence: Sentence, match: re.Match[str]) -> int:
    """Return where to start looking for who indemnifies."""
    lead = sentence.text[: match.start()]
    stops = [m.end() for m in re.finditer(r"[;:]|\bthat\b|\.\s", lead)]
    return stops[-1] if stops else 0


def _hints_at_other(contract: Contract, s: Sentence, match: re.Match[str], giver: str) -> bool:
    who = contract.meant(s.start, s.start + match.start())
    return bool(who - {giver}) or bool(
        re.search(r"\bindemnif(?:ying|ied)\s+part|\bmutual", s.text, re.I)
    )


def own_fault(contract: Contract) -> Iterator[Point]:
    """Find an indemnity that covers the protected side's own negligence."""
    for sentence, match in contract.having(_OWN_FAULT):
        if not _ANY_INDEMNITY.search(sentence.text) or re.search(
            r"\breleased\s+(?:part|person)", sentence.text, re.I
        ):
            continue  # a release gives up claims and pays nobody
        if re.search(
            r"\b(?:except|other\s+than|excluding|but\s+not)\b[^.;]{0,120}$",
            sentence.text[: match.start() + 30],
            re.I,
        ):
            continue
        yield Point(
            check="indemnity_own_fault",
            group="money",
            title="The indemnity also covers the protected side’s own negligence.",
            why="Whoever gives it pays even when the other side was at fault.",
            quotes=(contract.quote_around(sentence, *match.span()),),
            weight=82,
        )
        return


# -- interest ---------------------------------------------------------------------

_RATE: Final = rx(
    r"""(?<![\d.,/])(?=[\d.½])(?P<rate>\d+(?:\.\d+)?|\.\d+)?(?:(?:\s*-\s*|\s+
        |(?<!\d))(?P<top>\d)/(?P<bottom>\d)|(?P<half>½))?
    \s*(?:%|percent|per\s*cent(?:um)?)\s*\)?\s*(?:\([^()]{0,40}\)\s*)?(?:interest\s+)?
    (?:(?:per|a|each|every)\s+(?P<per>day|week|month|annum|year)|(?P<ly>daily|weekly|monthly
        |annually|yearly))"""
)
_LATE: Final = rx(
    r"\b(?:late|overdue|past\s+due|unpaid|not\s+(?:been\s+)?paid|delinquent|when\s+due|default)\b"
)
_YEARLY: Final = {
    "day": 365, "daily": 365, "week": 52, "weekly": 52, "month": 12, "monthly": 12,
    "annum": 1, "year": 1, "annually": 1, "yearly": 1,
}  # fmt: skip
_NOUN: Final = {
    "daily": "day",
    "weekly": "week",
    "monthly": "month",
    "annually": "year",
    "yearly": "year",
    "annum": "year",
}
_HIGH: Final = 18
_ABSURD: Final = 200
"""More than this a year is a page number or another figure that was read as a rate."""


_AS_ALLOWED: Final = rx(
    r"""\b(?:maximum|highest|greatest)\s+(?:\w+\s+){0,3}?(?:rate|amount|interest|extent)\b[^.;]{0,60}?
        \b(?:law|lawful\w*|legal\w*|permitted|permissible|allowed|allowable)\b
    |\b(?:maximum|highest)\s+(?:legal|lawful|permitted|permissible|allowable)\b"""
)


def late_interest(contract: Contract) -> Iterator[Point]:
    """Find interest on late payment that comes to 18% a year or more."""
    told = set()
    for sentence in contract.sentences:
        if not re.search(
            r"\binterest\b|\blate\s+(?:charge|fee|payment)|\bservice\s+charge|\bfinance\s+charge",
            sentence.text,
            re.I,
        ):
            continue
        if not _LATE.search(sentence.text):
            continue
        for match in _RATE.finditer(sentence.text):
            rate = _rate(match)
            period = (match["per"] or match["ly"]).lower()
            yearly = rate * _YEARLY[period]
            if not _HIGH <= yearly <= _ABSURD:
                continue
            given = f"{rate:g}% a {_NOUN.get(period, period)}"
            if given in told:
                break  # the same rate in another clause
            told.add(given)
            simple = "" if yearly == rate else f", which is {yearly:g}% a year"
            yield Point(
                check="late_interest",
                group="money",
                title=f"Late payment costs {given}{simple}.",
                why="That is high, though the clause goes no further than the law allows."
                if _AS_ALLOWED.search(sentence.text)
                else "That is high. The law in some places limits it or does not enforce it.",
                quotes=(contract.quote_around(sentence, *match.span()),),
                weight=45 if yearly <= 24 else 70,
            )
            break


def _rate(match: re.Match[str]) -> float:
    """Read "1.5", "1 1/2", "1-1/2" and "1½"."""
    whole = float(match["rate"] or 0)
    if match["half"]:
        return whole + 0.5
    if match["top"] and match["bottom"] != "0":
        return whole + int(match["top"]) / int(match["bottom"])
    return whole


_SOLE_REMEDY: Final = rx(
    r"""\b(?:sole|only|exclusive|entire)\s+(?:and\s+(?:sole|exclusive|entire|only)\s+)?
        (?:\w+\s+)?(?:remed(?:y|ies)|recourse)\b"""
)
_NOT_SOLE: Final = rx(
    r"\b(?:not|nor|never|without|unless|except\s+where|in\s+addition\s+to)\b|\bnon-"
)
_FAILURE: Final = rx(
    r"""\b(?:breach\w*|fail\w*|defect\w*|default|warrant\w+|claims?|damages?|infring\w+|loss(?:es)?
        |delay\w*|(?:non-?)?conform\w*|liability|obligations?)\b"""
)


def sole_remedy(contract: Contract) -> Iterator[Point]:
    """Find failures for which the contract allows one remedy and no other."""
    quotes = []
    losers: set[frozenset[str]] = set()
    for sentence, match in contract.having(_SOLE_REMEDY):
        before = match.string[max(0, match.start() - 60) : match.start()]
        if _NOT_SOLE.search(before) or not _FAILURE.search(match.string):
            continue
        loser: frozenset[str] = frozenset()
        if owned := re.search(r"['’]s?\s+$", before):  # "the Customer's sole remedy"
            mark = sentence.start + match.start() - len(before) + owned.start()
            loser = contract.last_meant(max(sentence.start, mark - 60), mark)
        losers.add(loser)
        quotes.append(contract.quote_near(sentence, *match.span()))
    if not quotes:
        return
    title = "For some failures the contract allows only one remedy."
    if len(losers) == 1:
        loser = next(iter(losers))
        if len(loser) == 1 and EVERYONE not in loser:
            title = f"For some failures {contract.name(*loser)} has only one remedy."
    yield Point(
        check="sole_remedy",
        group="money",
        title=title,
        why="Whatever the loss, nothing else can be claimed for them. See if the remedy is enough.",
        quotes=tuple(quotes[:3]),
        weight=48,
    )
