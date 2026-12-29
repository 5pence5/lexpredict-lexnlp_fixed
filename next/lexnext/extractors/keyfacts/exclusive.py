# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001  # contracts use curly quotes
"""Reading promises to be the only one, and promises not to compete."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from lexnext import DurationValue

from .chain import Step, find_chain
from .term import Lasting, lengths_in
from .values import ExclusivityValue, NonCompeteValue


@dataclass(frozen=True, slots=True)
class ExclusivityFind:
    """A promise of exclusivity and where its words stand."""

    value: ExclusivityValue
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class NonCompeteFind:
    """A ban on competing, where its words stand, and where its length stands."""

    value: NonCompeteValue
    start: int
    end: int
    length: tuple[int, int] | None


_LONGEST: Final = 2500
_ROLE: Final = (
    r"(?:licen[cs]es?|licensee|distributors?|distributorship|agents?|agency|representatives?|resellers?|dealers?|franchisee|suppliers?|"
    r"providers?|vendors?|manufacturers?|sponsors?|sponsorship|partners?|advis[eo]rs?|underwriters?|consultants?|marketers?|sellers?|"
    r"publishers?|carriers?|broker|contractors?|retailers?|servicers?|appointment|option|basis|distribution|marketing|promotional)"
)
_LONE: Final = (
    r"(?<!non-)(?<!non)(?<!non )(?<!co-)"
    r"(?:exclusive|sole(?=\s+(?:and|distributor|agent|supplier|provider|source|licen)))"
)
_ASIDE: Final = r"\((?:[^()]|\([^()]{0,20}\)){0,160}\)"
_RIGHTS: Final = re.compile(
    # "an exclusive, royalty-free licence", "the exclusive distributor"
    rf"\b{_LONE}\b(?:\s*{_ASIDE})?[\s,]+(?:(?!(?:right|title|property|owner|remed|jurisdiction|venue|control|benefit)\w*)[\w.’'&/()-]+[\s,]+){{0,9}}?{_ROLE}\b"
    # "the exclusive right to sell"
    rf"|\b{_LONE}\b(?:\s*{_ASIDE})?[\s,]+(?:(?!(?:title|property|owner|remed|jurisdiction|venue)\w*)[\w.’'&/()-]+[\s,]+){{0,6}}?(?:rights?|privileges?)\b"
    r"(?!\s*,?\s*(?:and\s+)?(?:title|interest|of\s+(?:ownership|control)))"
    r"|\b(?:licen[cs]e|rights?|appointment)\s+[^.;]{0,120}?\b(?:is|are|shall\s+be|will\s+be)\s+(?:sole\s+and\s+)?exclusive\b"
    r"|\b(?:be|as)\s+the\s+only\s+(?:\w+\s+){0,3}?(?:distributor|agent|supplier|provider|sponsor|licensee|reseller)\b"
    r"|\b(?:loses?|maintain|retain)\s+(?:its\s+|the\s+)?exclusivity\b",
    re.IGNORECASE,
)
_PURCHASE: Final = re.compile(
    r"\b(?:purchase|buy|obtain|order|source|procure|acquire)\w*\b[^.;]{0,160}?\b(?:exclusively|solely|only)\s+(?:from|through)\b"
    r"|\b(?:exclusively|solely)\s+(?:purchase|buy|obtain|order|source|procure)\b"
    r"|\bnot\s+(?:\w+,?\s+(?:or\s+)?){0,4}?(?:purchase|buy|obtain|order|source|procure)\b[^.;]{0,140}?\bfrom\s+[^.;]{0,60}?\b(?:any\s+(?:other|third)|other\s+than)\b"
    r"|\b(?:purchase|buy|obtain|order|procure)\w*\b[^.;]{0,120}?\ball\s+(?:of\s+)?(?:its|their|his)\s+(?:\w+\s+){0,3}?(?:requirements|needs)\b",
    re.IGNORECASE,
)
_ONLY_WITH: Final = re.compile(
    r"\b(?:deal|work|supply|sell|provide|negotiate|distribute|manufacture|cooperate|perform)\w*\b[^.;]{0,120}?\bexclusively\s+(?:to|with|for|and|through)\b"
    r"|\bexclusively\s+(?:deal|work|supply|sell|provide|negotiate|distribute|manufacture|license|engage)\b",
    re.IGNORECASE,
)
_BANS: Final = re.compile(
    r"\b(?:(?:shall|will|may|must|agrees?|covenants?|undertakes?|promises?|prohibited|warrants?)\b"
    r"[^.;]{0,60}?\bnot|neither|nor|no\s+(?:participant|party|member|partner)|cannot|"
    r"prohibited\s+from|refrain\s+from|has\s+not\s+granted)\b",
    re.IGNORECASE,
)
_STOP: Final = re.compile(r"[.;]")
_DEALS: Final = re.compile(
    r"\b(?:appoint\w*|grant\w*|licen[cs]\w+|engage\w*|enter\w*\s+into|endorse\w*|authori[sz]e|"
    r"solicit|sell|offer|supply|provide|deliver|negotiate|contract\s+with|work|participat\w+|"
    r"deal\w*)\b",
    re.IGNORECASE,
)
_ANYBODY_ELSE: Final = re.compile(
    r"\b(?:any\s+other\s+(?:\w+,?\s+(?:or\s+)?){0,3}?(?:part(?:y|ies)|persons?|entit(?:y|ies)|"
    r"compan(?:y|ies)|firms?|vendors?|sponsors?|distributors?|licensees?|agents?|dealers?|"
    r"providers?|suppliers?|customers?|franchisees?|endorsements?|brands?|products?|sources?|"
    r"(?:joint\s+venture|marketing|sponsorship|distribution|endorsement|similar|such)"
    r"(?:\W+\w+){0,2}?\s+agreements?)|any\s+third[\s-]+part(?:y|ies)|"
    r"(?:anyone|anybody|entity|person|party|sponsor|company|source|"
    r"(?:franchises?|licen[cs]es?|rights?)\b[^.;]{0,80}?)\s+other\s+than|to\s+others)\b(?!['’])",
    re.IGNORECASE,
)
_OTHERS: Final = (Step(_BANS), Step(_DEALS, 260, _STOP), Step(_ANYBODY_ELSE, 200, _STOP))
_ENDORSES: Final = (
    Step(_BANS),
    Step(re.compile(r"\bendors\w+\b", re.IGNORECASE), 160, _STOP),
    Step(re.compile(r"\bany\s+other\b", re.IGNORECASE), 120, _STOP),
)
# Other clauses also forbid things with third parties
_NOT_OTHERS: Final = re.compile(
    r"\b(?:confidential\w*|disclos\w+|assign\w*|proprietary|data|indemnif\w+|infring\w+|sublicen[cs]\w*|personal\s+(?:data|information)|reverse[\s-]+engineer\w*|"
    r"decompile|liab(?:le|ility|ilities)|encumber|mortgage|lien|violat\w+|conflict\w*|settle\w*|third[\s-]+party\s+(?:beneficiar\w+|rights)|waive\w*|trademarks?|marks|logo|benefit|law|"
    r"access|rent|lend|resell|sell\s+or\s+transfer|sell\s+or\s+(?:otherwise\s+)?dispose|transfer\s+or\s+sell|at\s+a\s+price|"
    r"remed(?:y|ies)|employ\w*|consent\s+to\s+(?:any\s+)?judgment|merge|amend\w*|required|prevented|confidence|prevent|interfere)\b",
    re.IGNORECASE,
)
# "sole and exclusive remedy", "exclusive property", "exclusive right to control the defence"
_NOT_RIGHTS: Final = re.compile(
    r"\bexclusive\s+(?:\w+\s+){0,3}?(?:remed\w+|jurisdiction|venue|forum|property|owner\w*|courts?|title|discretion|control|liab\w+|purpose|warrant\w+|possession|agreement|statement)\b|"
    r"\bright,?\s+title\b|\brights\s+and\s+interests\s+in\b|\bremed(?:y|ies)\b|\bwarrant(?:y|ies)\b|\b(?:right|responsib\w+|authority)\s+(?:and\s+\w+\s+)?(?:to|of|for)\s+(?:\w+\s+){0,3}?(?:control|exercise|vote|interpret|consent|appoint|prosecut\w+|defen[ds]\w*|enforce|terminate|determine|settle|do\s+so|direct|decide|file|"
    r"institute|bring|manage|initiate|maintain|own|register|apply|approve|select|establish|set)\b|\bmembership\b",
    re.IGNORECASE,
)
_NOT_GRANTED: Final = re.compile(
    r"\b(?:does\s+not|not\s+(?:be\s+)?|no)\s+(?:\w+\s+){0,4}?exclusiv\w+\b|\bnon-?\s?exclusiv\w+",
    re.IGNORECASE,
)


# A union that speaks for the staff, what managers decide, a consent, or no promise at all
_IN_PASSING: Final = re.compile(
    r"\bbargaining\b|\bunions?\b(?!\s+(?:products?|marks?))|\bgrievances?\b"
    r"|\bexclusive\s+(?:\w+\s+){0,3}?(?:rights?|authority|function)\b[^.;]{0,40}?\bto\s+(?:\w+,?\s+){0,2}?(?:hire|fire|disciplin\w+|dismiss|suspend|schedule|classify|lay\s+off)\b"
    r"|\bnothing\b[^.;]{0,160}?\bexclusiv\w+|\bappl(?:y|ication)\s+for\s+(?:an?\s+)?exclusive\b"
    r"|\b(?:solely|exclusively|only)\s+through\s+(?:\w+\s+){0,2}?(?:bidding|tender\w*|procurement)\b"
    r"|\bexclusive\s+(?:use\s+of\s+the\s+(?:staff|members|employees|residents)|agents?\s+of\s+the\s+(?:settlement\s+)?class|benefits)\b"
    r"|\bsovereign\b[^.;]{0,40}?\bexclusive\b"
    r"|\bcourts?\b[^.;]{0,80}?\bexclusive\s+rights?\b|\bexclusive\s+rights?\s+to\s+hear\b",
    re.IGNORECASE,
)
# "Once the cancellation takes effect, Birch may not sell the beer"
_ONCE_ENDED: Final = re.compile(
    r"\W*(?:\d[\d.]*\s+)?(?:once|after|upon|following)\b[^.;,]{0,60}?"
    r"\b(?:cancellation|termination|expiry|expiration)\b",
    re.IGNORECASE,
)
_A_CONSENT: Final = re.compile(
    r"\bobtain\w*\s+(?:\w+\s+){0,3}?(?:consents?|approvals?|permission|permits?|authori[sz]ation|licen[cs]es?|orders?)\b",
    re.IGNORECASE,
)
_DEFINES: Final = re.compile(
    r"^\W*(?:the\s+terms?\s+)?[“\"][^”\"]{2,60}[”\"]\s+(?:shall\s+)?means?\b", re.IGNORECASE
)
# What a sentence needs to give the right, and not only to speak of it
_GIVES: Final = re.compile(
    r"\b(?:grants?|granted|gives?|appoints?|appointed|designat\w+|engages?|retains?|hires?|licen[cs]es|assigns|provides?|accepts?|agrees?|acknowledges?|shall|will|is|are|be|has|have|receives?|entitled|"
    r"undertakes?|serves?|loses|remains?)\b",
    re.IGNORECASE,
)
# Recitals, headings and definitions
_ONLY_SPEAKS: Final = re.compile(
    r"\bwhereas\b|\bconflicts?\s+with\b|\bpreviously\s+granted\b|\breserves?\b|\brecitals?\b|\b(?:desires?|wish(?:es)?|wants?)\s+to\b|\bcumulative\b|\bexclusive\s+(?:of|to\s+the\s+extent)\b|^\W*[“\"][^”\"]{2,60}[”\"]\s+(?:shall\s+)?means?\b",
    re.IGNORECASE,
)
_FEWEST_WORDS: Final = 6


def _is_heading(text: str, start: int, end: int) -> bool:
    return len(text[start : min(end, start + 200)].split()) < _FEWEST_WORDS


def find_exclusivity(text: str, start: int, end: int) -> ExclusivityFind | None:
    """Return the promise of exclusivity that a sentence makes."""
    end = min(end, start + _LONGEST)
    if _is_heading(text, start, end) or _IN_PASSING.search(text, start, end):
        return None
    if (found := _PURCHASE.search(text, start, end)) and not _A_CONSENT.search(found[0]):
        return ExclusivityFind(ExclusivityValue("purchase"), found.start(), found.end())
    for found in _RIGHTS.finditer(text, start, end):
        around = text[max(start, found.start() - 40) : min(end, found.end() + 60)]
        if _NOT_RIGHTS.search(around) or _NOT_GRANTED.search(around):
            continue
        before = text[max(start, found.start() - 300) : found.end()]
        if _GIVES.search(before) is None or _ONLY_SPEAKS.search(before):
            continue
        return ExclusivityFind(ExclusivityValue("rights"), found.start(), found.end())
    if _ONCE_ENDED.match(text, start, end):
        return None
    defines = _DEFINES.match(text[start:end]) is not None
    if not defines and (found := _ONLY_WITH.search(text, start, end)):
        return ExclusivityFind(ExclusivityValue("others"), found.start(), found.end())
    run = find_chain(text, start, end, _OTHERS) or find_chain(text, start, end, _ENDORSES)
    if run and not _NOT_OTHERS.search(text, run[0], min(end, run[1] + 60)):
        return ExclusivityFind(ExclusivityValue("others"), *run)
    return None


_RIVAL: Final = (
    r"(?:compet(?:e|es|ing|itive|itors?|itions?)\b(?!\s+(?:bid\w*|pric\w+|rates?|terms|advantage|position|quot\w+|market\s+price|harm|information|injury|disadvantage))|"
    r"(?:substantially\s+)?similar\s+(?:to\s+the\s+)?(?:products?|services?|business\w*|goods)\b|"
    r"(?:products?|services?|business)\s+(?:\w+\s+){0,3}?similar\b|substantially\s+similar\s+(?:to|in)\b|same\s+or\s+(?:substantially\s+)?similar\s+(?:\w+\s+){0,2}?(?:business\w*|products?|services?|commitments?|activit\w+|lines?|goods))"
)
_DOES: Final = (
    r"(?:compete|engag\w+|own\w*|operat\w+|manag\w+|participat\w+|carry\s+on|carrying\s+on|sell\w*|market\w*|promot\w+|distribut\w+|develop\w*|manufactur\w+|"
    r"offer\w*|provid\w+|render\w*|endors\w+|represent\w*|work\w*|invest\w*|assist\w*|commerciali[sz]\w+|deal\w*|handl\w+|have\s+(?:\w+\s+){0,6}?interest|"
    r"be\s+(?:\w+\s+){0,4}?(?:employed|engaged|involved|connected|interested)|enter\w*|advertis\w+|obtain\w*|solicit\w*|divert\w*|drive|serve|cooperate\w*|permit\w*|perform\w*|commence|join|control|establish|act)"
)
_OWNS_OR_WORKS: Final = re.compile(
    r"\b(?:directly\s+or\s+indirectly|directly,?\s+or|either\s+directly|"
    r"on\s+(?:his|her|its|their)\s+own|in\s+any\s+(?:manner|capacity|way)|own|engage|participate|"
    r"be\s+employed)\b",
    re.IGNORECASE,
)
_COMPETING: Final = re.compile(
    r"\b(?:compet(?:e|es|ing|itive|itors?|ition\s+with)|Restricted\s+Business|Competing\s+Business)\b"
    r"(?!\s+(?:advantage|harm|injury|position|bid\w*|information))",
    re.IGNORECASE,
)
_NO_COMPETING: Final = (
    (
        Step(_BANS),
        Step(re.compile(rf"\b{_DOES}\b", re.IGNORECASE), 420, _STOP),
        Step(re.compile(rf"\b{_RIVAL}", re.IGNORECASE), 420, re.compile(";")),
    ),
    # A list may stand between the ban and the rival business
    (
        Step(_BANS),
        Step(_OWNS_OR_WORKS, 300, _STOP),
        Step(_COMPETING, 1500, re.compile(r"\.(?!\w)")),
    ),
    # "will not, directly or indirectly, own or be employed by any business that sells steel"
    (
        Step(_BANS),
        Step(re.compile(r"\b(?:in)?directly\b", re.IGNORECASE), 400),
        Step(
            re.compile(
                r"\b(?:engaged?|employed|own|participate|interest|serve|render|assist)\b",
                re.IGNORECASE,
            ),
            600,
        ),
        Step(
            re.compile(
                r"\b(?:(?:business(?:es)?|enterprise|activity)\s+"
                r"(?:that|which|of|involving|engaged|similar)|"
                r"(?-i:(?:the|Similar|Restricted|Competitive)\s+Business))\b",
                re.IGNORECASE,
            ),
            400,
        ),
    ),
)
_COVENANT: Final = re.compile(
    r"\b(?:shall|will|may)\s+not\s+(?:\w+\s+){0,3}?compete\b"
    r"|\b(?:covenants?|duty|agree(?:s|ment)?|obligations?|undertak\w+)\s+not\s+to\s+compete\b"
    r"|\bnon-?\s?compet(?:e|ition)\s+(?:covenants?|obligations?|restrictions?|period)\b",
    re.IGNORECASE,
)
_TRADE: Final = (
    r"(?:sell|market|manufactur\w+|make|develop|promot\w+|distribut\w+|commerciali[sz]\w+|offer\s+for\s+sale|research|import|engag\w+\s+in\s+(?:\w+\s+){0,2}?(?:business|enterprise|development)|"
    r"business\s+of|conduct)"
)
# "neither Alder nor its affiliates shall, directly or indirectly, make or sell any sleep aid"
_NO_TRADING: Final = re.compile(
    rf"(?:\b(?:shall|will|may|agrees?|covenants?|undertakes?)\b[^.;]{{0,60}}?\bnot\b|\bneither\b)(?=[^.;]{{0,160}}?\b(?:directly\s+or\s+indirectly|affiliates?|itself)\b)"
    rf"[^.;]{{0,260}}?\b{_TRADE}\b[^.;]{{0,60}}?\b{_TRADE}\b[^.;]{{0,120}}?\b(?:any|products?|business|devices?|compounds?)\b"
    # "shall not, directly or indirectly, engage in the business of renting cars"
    rf"|(?:\b(?:shall|will|may|agrees?|covenants?|undertakes?)\b[^.;]{{0,60}}?\bnot\b|\bneither\b)[^.;]{{0,200}}?\b(?:directly\s+or\s+indirectly)\b[^.;]{{0,60}}?\bengage\s+in\s+(?:the|any)\s+(?:\w+\s+)?business\b"
    # "shall not develop, make, sell or distribute more than two products"
    rf"|\b(?:shall|will|agrees?)\s+not\s+(?:to\s+)?{_TRADE},\s+{_TRADE},\s+[^.;]{{0,60}}?\b{_TRADE}\b[^.;]{{0,80}}?\b(?:products?|machines?|devices?|compounds?)\b",
    re.IGNORECASE,
)
_OWN_GOODS: Final = re.compile(
    r"\boutside\b|\bintellectual\s+property\b|\bcopy\b|\bmodif\w+|\bstandstill\b|\bsecurities\b|\bshares\b|\bspecifications?\b|\bcompl(?:y|iance)\b|\bthe\s+Products?\b(?!\))",
)
_NOT_COMPETING: Final = re.compile(
    r"\bunfair\s+competition\b|\babus\w+|\bdisparag\w+\b|\bdisclos\w+\b|\bprudent\b|\bpledge\b|\bviolat\w+\b|\binfring\w+\b|\bsupersed\w+\b|\bneither\s+owns\b|\bdescribe\s+itself\b|"
    r"\bno\s+(?:duty|obligation)\b|\brenounc\w+\b|\bnot\s+be\s+(?:deemed|considered|construed|a\s+violation|a\s+breach)\b|\b(?:nothing|(?<!but\s)not\s+(?:be\s+)?(?:prevent|restrict|prohibit|preclude|limit)\w*)\b|\bnot\s+(?:\w+\s+){0,2}?compet(?:e|itive)\s+with\s+other\b|"
    r"\bconfidential\s+information\b|\bantitrust\b|\bassign(?:ed|ment)?\b|\b(?:partnership\s+)?interests?\s+to\b|\bconsent\s+to\s+(?:a|the|any)\b|\bpress\b|\bparty\s+to\s+any\b|\bdoes\s+not\s+contain\b|\bshares\b|\bsecurities\b|\bcontemplated\b|\bfree\s+to\b",
    re.IGNORECASE,
)
_AFTER_END: Final = re.compile(
    r"\b(?:after|following|thereafter|subsequent\s+to|post|from\s+the\s+(?:\w+\s+){0,2}?(?:date\s+of\s+)?(?:termination|expiration)|beyond|surviv\w+|commencing\s+(?:on|upon|with))\b"
    r"[^.;]{0,140}?\b(?:terminat\w+|expir\w+|end|cessation|ceases?|transfer|closing|clos\w+|agreement|term|contract)\b"
    r"|\bthereafter\b|\bfrom\s+(?:the\s+)?(?:effective\s+)?(?:date\s+of\s+)?(?:such\s+)?(?:termination|expiration)\b|\bupon\s+(?:the\s+)?(?:termination|expiration)\b",
    re.IGNORECASE,
)
_BOTH: Final = re.compile(
    r"\b(?:neither|either|no|each|both|the)\s+(?:(?:of\s+)?the\s+)?(?:part(?:y|ies)|participants?|members?)\b(?!['’])(?!\s+(?:in|whose|who|shall\s+cause)\b)",
    re.IGNORECASE,
)


_NEAR: Final = 200


def _find_ban(text: str, start: int, end: int) -> tuple[int, int] | None:
    runs = [run for steps in _NO_COMPETING if (run := find_chain(text, start, end, steps))]
    if plain := _COVENANT.search(text, start, end):
        runs.append(plain.span())
    if runs:
        return min(runs)
    trade = _NO_TRADING.search(text, start, end)
    if trade and not _OWN_GOODS.search(text, trade.start(), min(end, trade.end() + 80)):
        return trade.span()
    return None


def find_non_compete(
    text: str, start: int, end: int, lengths: Sequence[Lasting]
) -> NonCompeteFind | None:
    """Return the ban on competing that a sentence sets."""
    end = min(end, start + _LONGEST)
    if _is_heading(text, start, end):
        return None
    ban = _find_ban(text, start, end)
    if (
        ban is None
        or _ON_LEAVE.search(text, start, end)
        or _NOT_COMPETING.search(text, max(start, ban[0] - 60), min(ban[1], ban[0] + _NEAR))
        or _THROUGH_OTHERS.search(text, ban[0], end)
    ):
        return None
    low, high = max(start, ban[0] - 320), min(end, ban[1] + 320)
    after = goes_on_after(text, low, high)
    lasts = how_long(lengths, text, low, high)
    scope = names_both(text, max(start, ban[0] - 60), ban[0] + 60)
    value = NonCompeteValue(scope, after, lasts.value if lasts else None)
    return NonCompeteFind(value, ban[0], ban[1], (lasts.start, lasts.end) if lasts else None)


# A rule for staff who are away, not a ban on competing
_ON_LEAVE: Final = re.compile(
    r"\bleaves?\s+of\s+absence\b|\bon\s+(?:\w+\s+){0,2}?leave\b", re.IGNORECASE
)
# "will not itself sell them but will do so through its licensees"
_THROUGH_OTHERS: Final = re.compile(r"\bbut\s+(?:will|shall|may)\s+do\s+so\b", re.IGNORECASE)
_FOR: Final = re.compile(r"\b(?:for|within|during|period|until|and)\b[^.;]{0,40}$", re.IGNORECASE)
_SHORT: Final = frozenset(["hour", "minute", "second"])


# "Neither Alder nor the Agent shall", "Both Alder and Birch must", "Owner and Tenant shall each"
_SIDE: Final = r"(?!(?:its|any|their|his|her)\b)(?:[Tt]he\s+)?[A-Z][^.;,]{1,60}?"
_BOUND: Final = r"\s+(?:shall|will|may|must)\b"
_EACH_BY_NAME: Final = re.compile(
    r"\W*(?:\d[\d.]*\s+)?(?:"
    rf"[Nn]either\s+{_SIDE}\s+nor\s+{_SIDE}{_BOUND}"
    rf"|[Bb]oth\s+{_SIDE}\s+and\s+{_SIDE}{_BOUND}"
    rf"|{_SIDE}\s+and\s+{_SIDE}{_BOUND}(?:\s+each\b|[^.;]{{0,140}}?\beach\s+other\b))"
)


def each_by_name(text: str, start: int, end: int) -> bool:
    """Tell whether a sentence opens by naming two sides that are both bound."""
    return _EACH_BY_NAME.match(text, start, min(end, start + 200)) is not None


def names_both(text: str, low: int, high: int) -> Literal["both", "one"]:
    """Tell whether the words name every party or one side."""
    return "both" if _BOTH.search(text, low, high) else "one"


def goes_on_after(text: str, low: int, high: int) -> bool:
    """Tell whether the words speak of a time after the end."""
    return _AFTER_END.search(text, low, high) is not None


def how_long(lengths: Sequence[Lasting], text: str, low: int, high: int) -> Lasting | None:
    """Return how long a ban lasts, from the words between two places."""
    for item in lengths_in(lengths, low, high):
        if (
            low <= item.start
            and item.end <= high
            and isinstance(item.value, DurationValue)
            and item.value.unit not in _SHORT
            and _FOR.search(text, max(low, item.start - 60), item.start)
        ):
            return item
    return None
