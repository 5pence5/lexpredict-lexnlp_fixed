# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001  # contracts use curly quotes
"""Reading who may transfer a contract, and who may end it without a reason."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from lexnext import DurationValue

from .exclusive import each_by_name
from .scope import is_about
from .term import Lasting, lengths_in
from .values import AssignmentValue, TerminationValue


@dataclass(frozen=True, slots=True)
class AssignmentFind:
    """A rule about transfer and where its words stand."""

    value: AssignmentValue
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class TerminationFind:
    """A right to end the contract, and where the notice stands."""

    value: TerminationValue
    part: tuple[int, int] | None


_LONGEST: Final = 2500
_THE_CONTRACT: Final = (
    r"(?:(?:this|the|such|said)\s+(?:(?!(?:of|to|in|for|or|under|by|with|on|from)\b)[\w’'&-]+\s+){0,4}?"
    r"(?:agreement|contract|lease|licen[cs]e|franchise|deed|engagement|appointment|memorandum|mou|venture|arrangement)|hereunder|hereof|herein)\b"
)
_SHARE: Final = (
    r"(?:(?:any|all|totally|partially|either|its|their|his|her|the|such|some|part|portion|or|and|of|in|whole|to|both|rights?|title|interests?|benefits?|"
    r"obligations?|duties|privileges|burdens?|responsibilities|performance|licen[cs]es?|entire(?:ty)?|directly|indirectly|"
    r"each|respective|otherwise|a|under|granted|encumber|pledge|sublicen[cs]e|subcontract|convey|sell|dispose|mortgage|"
    r"assign|transfer|delegate|novate|voluntarily|involuntarily|by|operation|law)\b[\s,/()]*)"
)
_VERB: Final = r"(?:assign|transfer|delegat(?:e|ing)|novate|assigning|transferring)"
_TRANSFERS: Final = re.compile(
    # "assign any of its rights under this Agreement"
    rf"\b{_VERB}\b[\s,/()]*(?:{_SHARE}|to\s+any\s+(?:other\s+|third\s+)?(?:person|party|entity),?\s|,?\s*without\s+[^,.;]{{5,80}}?(?:consent|approval)(?:\s+of\s+[^,.;]{{3,40}})?,?\s){{0,24}}?(?:{_THE_CONTRACT}|(?:its|their|his|her|any|the)\s+(?:rights?|obligations?|duties|interests?)\b)"
    # "This Agreement may not be assigned", "the rights hereunder are not assignable"
    rf"|{_THE_CONTRACT}(?:[^.;:]{{0,200}}?)(?:\b(?:may|shall|will|can|cannot|must)\b[^.;:]{{0,130}}?\bbe\s+(?:\w+,?\s+(?:or\s+)?){{0,3}}?"
    r"(?:assigned|transferred|delegated|novated)\b|\b(?:is|are|be)\s+(?:\w+\s+){0,4}?(?:non-?)?(?:assignable|transferable)\b)"
    # "assignment of this Agreement requires consent"
    rf"|\b(?:assignment|transfer|novation|delegation)\s+(?:\w+\s+){{0,3}}?of\s+{_SHARE}{{0,8}}?{_THE_CONTRACT}",
    re.IGNORECASE,
)
# Other things that are assigned, or words that only sound like it
_NOT_THIS: Final = re.compile(
    r"\b(?:benefit\s+of\s+(?:its\s+|the\s+|any\s+)?creditors|meanings?|hereby\s+(?:\w+,?\s+){0,3}?(?:assign|transfer)|agrees?\s+to\s+(?:assign|transfer)|"
    r"(?:attempted|purported|such|permitted)\s+(?:\w+\s+){0,2}?(?:assignment|transfer)|represents?\s+and\s+warrants?|required\s+to\s+transfer|(?:vacation|leave|holidays?)\s+(?:\w+\s+){0,2}under)\b|\brights\s+manager\b",
    re.IGNORECASE,
)
_CONSENT: Final = re.compile(
    r"\b(?:consent|approval|approved|permission|authori[sz]ation|agree(?:ment|d)?\s+(?:to\s+(?:it|this|that)\s+)?in\s+writing)\b",
    re.IGNORECASE,
)
_BARS: Final = re.compile(
    r"\b(?:neither|nor|no|not|none|never|cannot|without|void|prohibited|requires?|null)\b|\bnon-?(?:assignable|transferable)\b|"
    r"\b(?:only|unless)\b|\bsubject\s+to\b|\bshall\s+(?:\w+\s+)?obtain\b|\bwith\s+the\s+(?:\w+\s+){0,4}consent\b",
    re.IGNORECASE,
)
_FREE: Final = re.compile(
    r"\b(?:may|can|shall\s+(?:have|be)\s+(?:the\s+right|entitled|free)|(?:has|have)\s+the\s+(?:\w+\s+)?right|is\s+(?:freely|fully)|freely|entitled|permitted)\b"
    r"(?!\s+not\b)[^.;]{0,400}?\b(?:assign\w*|transfer\w*|delegat\w*)\b",
    re.IGNORECASE,
)
_DENIED: Final = re.compile(
    r"\b(?:neither|no|nor|not|none|cannot|never)\b[^.;]{0,260}?\b(?:assign\w*|transfer\w*|delegat\w*)\b|"
    r"\b(?:assign\w*|transfer\w*|delegat\w*)\b[^.;]{0,260}?\b(?:only\s+(?:with|upon|if|after)|not\s+(?:be\s+)?(?:assign|transfer|permitted|valid)|void|prohibited|requires?|unless)\b|"
    r"\bnon-?(?:assignable|transferable)\b|\b(?:is|are)\s+(?:personal|not\s+(?:assignable|transferable))\b|\bshall\s+not\b",
    re.IGNORECASE,
)
_NO_CONSENT_NEEDED: Final = re.compile(
    r"\bwithout\s+[^.;]{0,80}?\b(?:consent|approval|permission)\b|\b(?:no|not\s+require\w*)\s+(?:\w+\s+){0,4}consent",
    re.IGNORECASE,
)
_CONTROL: Final = re.compile(
    r"\bchange\s+(?:of|in)\s+(?:\w+\s+)?control\b|\bmerger\b|\bmerg(?:e|es|ed|ing)\b|\bconsolidation\b|\b(?:sale|transfer|acquisition|purchase\w*|acquires?)\s+of\s+(?:\w+\s+){0,6}?(?:assets|stock|shares|business|ownership|equity)\b|"
    r"\boperation\s+of\s+law\b|\bsuccessor\s+(?:in|to)\b",
    re.IGNORECASE,
)
_EXCEPTED: Final = re.compile(
    r"\b(?:except|provided|unless|other\s+than|however|notwithstanding|excluding)\b", re.IGNORECASE
)
_COUNTS: Final = re.compile(
    r"\b(?:deemed|constitutes?|considered|includ\w+|whether)\b|\bby\s+(?:operation\s+of\s+law|merger|change)",
    re.IGNORECASE,
)
_BOTH: Final = re.compile(
    r"(?i:\b(?:neither|either|no|each|both|(?<!to\s)any|the)\s+(?:(?:of\s+)?the\s+)?part(?:y|ies)\b(?!['’])|\bby\s+either\b)|"
    r"(?i:\bnot\s+be\s+(?:assign|transfer)\w*)\b(?![^.;]{0,90}?\b[Bb]y\s+(?:the\s+)?[A-Z])",
)
# "assign the duties of the position", as a manager does
_WORK: Final = re.compile(
    r"\s+(?:of|to)\s+(?:each|the|an?|any|all|such|other)\s+(?:\w+\s+){0,2}?(?:position|employees?|jobs?|posts?|staff|workers?|classification|grade)\b",
    re.IGNORECASE,
)
# "except that the Bank may assign it to an affiliate without consent"
_FREE_EXCEPTION: Final = re.compile(
    r"\b(?:except|provided|save|but|however)\b(?:(?!\b(?:not|neither|nor|no|cannot)\b)[^.;]){0,160}?"
    r"\bmay\b(?:(?!\b(?:not|neither|nor|no|cannot)\b)[^.;]){0,120}?"
    r"\bwithout\b[^.;]{0,60}?\b(?:consent|approval|permission)\b",
    re.IGNORECASE,
)
# "This license may not be assigned" in a contract that is no licence: the use of a logo
_THIS_GRANT: Final = re.compile(r"[Tt]his\s+licen[cs]e\b")
# "may delegate its duties to other firms": helpers, not a new party
_HELPERS: Final = re.compile(
    r"delegat\w+\s+(?:any\s+of\s+)?(?:its|their|his|her|his\s+or\s+her)\s+duties", re.IGNORECASE
)
# "A proxy may delegate its right to vote"
_A_PROXY: Final = re.compile(r"\s+to\s+(?:represent|vote|attend|speak)\b", re.IGNORECASE)
_THE_PAPER: Final = re.compile(
    rf"[^.;,]{{0,40}}?\b(?:under|in|of)\s+{_THE_CONTRACT}|\s+hereunder", re.IGNORECASE
)
_KEEPS_FREE: Final = re.compile(
    r"\bnothing\b[^.;]{0,80}?\b(?:prevents?|restricts?|prohibits?|precludes?|limits?)\b[^.;]{0,60}?\bfrom\s+(?:assigning|transferring)\s+"
    r"(?:any\s+of\s+|all\s+)?(?:its|this|the|their)\s+(?:rights|agreement|contract|interests?|benefits?)\b",
    re.IGNORECASE,
)
# "The Licensee covenants that this Licence shall not be assigned"
_ONE_PROMISES: Final = re.compile(
    r"\W*(?:\d[\d.]*\s+)?the\s+(?!part(?:y|ies)\b)(?:\w+\s+){1,3}?(?:covenants?|agrees?|undertakes?|acknowledges?)\b",
    re.IGNORECASE,
)
_PAPERS: Final = re.compile(r"\bSecurities\s+Act\b", re.IGNORECASE)


def find_assignment(text: str, start: int, end: int) -> AssignmentFind | None:
    """Return what a sentence says about transferring the contract."""
    end = min(end, start + _LONGEST)
    verb = _TRANSFERS.search(text, start, end)
    if kept := _KEEPS_FREE.search(text, start, end):
        return AssignmentFind(AssignmentValue("free", "one", None), kept.start(), kept.end())
    if verb is None or _PAPERS.search(text, start, end):
        return None
    if _NOT_THIS.search(text, max(start, verb.start() - 60), verb.end() + 30):
        return None
    if _THIS_GRANT.match(verb[0]) and not (is_about(text, "license") or is_about(text, "licence")):
        return None
    if _HELPERS.fullmatch(verb[0]) and _THE_PAPER.match(text, verb.end()) is None:
        return None
    if _A_PROXY.match(text, verb.end()):
        return None
    if verb[0].lower().endswith("duties") and _WORK.match(text, verb.end()):
        return None
    words = text[start:end]
    at = verb.start() - start
    near = words[max(0, at - 260) : verb.end() - start + 420]
    consent = _CONSENT.search(near) is not None
    denied, free = _DENIED.search(near), _FREE.search(near)
    if denied is None and free is None and not (consent and _BARS.search(near)):
        return None
    rule: Literal["consent", "free", "barred"]
    if free and (denied is None or free.start() < denied.start()):
        rule = "free" if not consent or _NO_CONSENT_NEEDED.search(near) else "consent"
    else:
        needed = consent and _CONSENT.search(_FREE_EXCEPTION.sub("", near))
        rule = "consent" if needed else "barred"
    control = _control(words, rule)
    scope: Literal["both", "one"] = (
        "both"
        if each_by_name(text, start, end) or (_BOTH.search(near) and not _ONE_PROMISES.match(words))
        else "one"
    )
    return AssignmentFind(AssignmentValue(rule, scope, control), verb.start(), verb.end())


def _control(words: str, rule: str) -> Literal["allowed", "counts"] | None:
    """Tell what becomes of a merger or a sale of the business."""
    counts = False
    for named in _CONTROL.finditer(words):
        if rule == "free" or _EXCEPTED.search(words, 0, named.start()):
            return "allowed"
        counts = counts or (
            _COUNTS.search(words, max(0, named.start() - 90), named.end() + 90) is not None
        )
    return "counts" if counts else None


# Somebody is given the power to end the contract
_ENDS_IT: Final = re.compile(
    rf"\b(?:may|can|(?:the\s+)?(?:\w+\s+)?(?:right|option|power)(?:\s*,[^,;.]{{0,60}},|\s+(?:at|during|upon|in|by)\b[^.;:,]{{0,60}}?)?\s+to|entitled\s+to|elect\s+to|permitted\s+to|wish(?:es|ing)\s+to)(?!\s+not\b)\s*,?\s+"
    rf"(?:[^.;:]{{0,140}}?[\s,])?(?:terminat(?:e|ing)|cancel|end)\s+(?:(?!under\b)\w+[\s,]+){{0,6}}?(?:{_THE_CONTRACT}|(?:the\s+)?\w+['’]s\s+(?:employment|engagement))"
    rf"|{_THE_CONTRACT}\s+(?:\([^)]*\)\s+)?(?:\w+\s+){{0,2}}?(?:may|can)\s+(?:\w+\s+){{0,2}}?be\s+(?:\w+\s+){{0,2}}?(?:terminated|cancell?ed)"
    r"|\bterminable\b|\buntil\s+(?:\w+\s+){0,2}?(?:terminated|cancell?ed)\s+by\b",
    re.IGNORECASE,
)
# An appointment or an arrangement that the contract only deals with
_OF_A_THIRD: Final = re.compile(
    r"\s+of\s+(?:the|an?|any|such|its|their|each)\s+(?:[\w-]+\s+){0,2}?(?:auditors?|arbitrat\w+|experts?|adjudicat\w+|mediat\w+|umpires?|"
    r"doctors?|parking|trustees?|sub-?contractors?|engineers?|architects?|chair\w*|directors?|members?|officers?|commissioners?|surveyors?|"
    r"assessors?|accountants?|administrators?|sub-?processors?|representatives?|nominees?|managers?|monitors?)\b",
    re.IGNORECASE,
)
_SOME_ARRANGEMENT: Final = re.compile(r"\bthe\s+(?:[\w-]+\s+){0,4}arrangement$", re.IGNORECASE)
_NO_REASON: Final = re.compile(
    r"\bfor\s+(?:any|no)\s+(?:or\s+no\s+)?(?:reason|cause)|\b(?:with(?:out)?|with\s+or\s+without)\s+(?:any\s+)?(?:cause|reason)\b|\bfor\s+(?:its\s+|their\s+|the\s+|\w+['’]s\s+)?(?:\w+\s+)?convenience\b|\bat\s+will\b|"
    r"\bat\s+any\s+time\b|\b(?:sole|absolute)\s+(?:and\s+\w+\s+)?discretion\b",
    re.IGNORECASE,
)
_ONLY_IF: Final = re.compile(
    r"\b(?:if|in\s+the\s+event|in\s+case|upon\s+(?:the\s+|a\s+|any\s+)?(?:\w+\s+)?(?:breach|default|failure|occurrence|bankruptcy)|breach(?:es|ed)?|default(?:s|ed)?|for\s+cause|fails?|failure|insolv\w+|bankrupt\w*|"
    r"in\s+the\s+cases?\s+(?:described|listed|set\s+out|specified|provided|mentioned)|(?:for|on)\s+(?:any\s+of\s+)?the\s+(?:following\s+)?(?:reasons|grounds)|mutual(?:ly)?|because|due\s+to|force\s+majeure|ceases?|should)\b",
    re.IGNORECASE,
)
_PLAINLY: Final = re.compile(
    r"\bfor\s+(?:any|no)\s+(?:or\s+no\s+)?(?:reason|cause)|\bwith(?:out)?\s+(?:or\s+without\s+)?(?:any\s+)?(?:cause|reason)\b|"
    r"\bfor\s+(?:its\s+|their\s+|the\s+|\w+['’]s\s+)?(?:\w+\s+)?convenience\b|\bat\s+will\b",
    re.IGNORECASE,
)
_STARTS_WITH_IF: Final = re.compile(
    r"\W*(?:[\w.()]+\s+){0,6}?(?:if|in\s+the\s+event|in\s+case|should|upon\s+the\s+occurrence)\b",
    re.IGNORECASE,
)
_SOUND: Final = re.compile(r"\bso\s+long\s+as\s+no\s+default\b[^,;]{0,120},?", re.IGNORECASE)
# "at any time upon thirty (30) days' notice", with nothing asked for in between
_SIMPLY: Final = re.compile(
    r"[^.;]{0,60}?\b(?:at\s+any\s+time|by|(?:up)?on|with|after)\b[^.;:]{0,90}?\bnotice\b",
    re.IGNORECASE,
)
# "at least 30 days before the end of the term": this stops a renewal
_AT_THE_END: Final = re.compile(
    r"\brenew\w*|\b(?:end|expir\w+|conclusion|anniversary)\s+(?:date\s+)?of\s+(?:\w+[\s-]+){0,5}?(?:terms?|years?)\b|\bthen[\s-]current\b",
    re.IGNORECASE,
)
_TELLS: Final = re.compile(r"\b(?:notice|notification|notify\w*|advance|prior)\b", re.IGNORECASE)
_PER_ORDER: Final = re.compile(
    r"\b(?:purchase\s+order|work\s+order|statement\s+of\s+work|sow)\b", re.IGNORECASE
)
_SHORT: Final = frozenset(["hour", "minute", "second"])


def _own_role(text: str, words: str) -> bool:
    """Tell whether "of the Manager" names a party that the opening introduces."""
    name = re.escape(words.rsplit(maxsplit=1)[-1])
    return re.search(rf"[\"“][^\"”\n]{{0,30}}\b{name}[\"”]", text[:4000], re.IGNORECASE) is not None


def find_termination(
    text: str, start: int, end: int, lengths: Sequence[Lasting]
) -> TerminationFind | None:
    """Return the right to end the contract with no reason that a sentence gives."""
    end = min(end, start + _LONGEST)
    ends = _ENDS_IT.search(text, start, end)
    if ends is None or _SOME_ARRANGEMENT.search(ends[0]):
        return None
    if (third := _OF_A_THIRD.match(text, ends.end())) and not _own_role(text, third[0]):
        return None
    low, high = max(start, ends.start() - 200), min(end, ends.end() + 300)
    words = _SOUND.sub(lambda m: " " * len(m[0]), text[low:high])
    at = ends.start() - low, ends.end() - low
    free = _NO_REASON.search(words)
    notice = notice_near(lengths, text, low, high)
    simply = _SIMPLY.match(words, at[1])
    first = simply.end() if simply else at[1]
    if _STARTS_WITH_IF.match(text, start, end) and not _PLAINLY.search(words, at[0]):
        return None
    no_reason = _PLAINLY.search(words, at[0], first + 160)
    if no_reason is None and _ONLY_IF.search(words, 0, first + 130):
        return None
    if free is None and not (notice and (simply or _TELLS.search(words))):
        return None
    if free is None and _AT_THE_END.search(words):
        return None
    scope: Literal["both", "one"] = "both" if EITHER.search(text, low, high) else "one"
    part = (notice.start, notice.end) if notice else None
    return TerminationFind(TerminationValue(scope, notice.value if notice else None), part)


EITHER: Final = re.compile(
    r"\b(?:either|any|each|both|a|by\s+one)\s+(?:of\s+the\s+)?part(?:y|ies)\b|\bby\s+either\b",
    re.IGNORECASE,
)


def notice_near(lengths: Sequence[Lasting], text: str, low: int, high: int) -> Lasting | None:
    """Return the length of notice that stands between two places in the text."""
    for item in lengths_in(lengths, low, high):
        if low <= item.start and item.end <= high and isinstance(item.value, DurationValue):
            if item.value.unit in _SHORT:
                continue
            if _TELLS.search(text, max(low, item.start - 60), min(high, item.end + 60)):
                return item
    return None
