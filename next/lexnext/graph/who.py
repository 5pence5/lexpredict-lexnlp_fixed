# SPDX-License-Identifier: MIT
"""Work out which parties a piece of text means."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Final

from .appointments import APPOINTMENT, NON_CONTRACTING
from .facts import Clause, Facts, Norm, Party, Range, Term
from .words import FAILURE

# "Customer Data" and "Supplier Personnel" are not the Customer or the Supplier.
_COMPOUND: Final = re.compile(
    r"\s+(?!(?:Ltd|Limited|Inc|Incorporated|Corp|Corporation|Company|Group\s+(?:Ltd|Limited|plc)"
    r"|Shall|Must|Will|May|Agrees?|And|Or)\b)[A-Z][a-z]+(?:-[A-Z]?[a-z]+)*\b"
)
_OFFICE_HOLDER: Final = re.compile(
    r"\s+(?:(?:project|program(?:me)?|contract|consortium|site|account|case|operations|"
    r"principal|chief|senior|branch)\s+)?"
    r"(?:manager|director|investigator|officer|co-?ordinator|supervisor|representative|employee)\b",
    re.I,
)
_ALL: Final = re.compile(
    r"\b(?:each|every|either|neither|no|any|both|all|a|one|the|such|that|whichever|defaulting"
    r"|breaching|non-\w+)\s+(?:of\s+(?:the|them)\s*)?(?:\w+\s+)?(?:part(?:y|ies)|sides?)\b(?!['\u2019]s)",
    re.I,
)
_FIRST_FEW: Final = re.compile(
    r"(?:(?:each|either|neither|both|all)(?:\s+of)?\s+)?"
    r"(?:the\s+)?first\s+(two|three|four)\s+parties",
    re.I,
)
_COUNT: Final = {"two": 2, "three": 3, "four": 4}
_BODY_NAME: Final = re.compile(
    r"(?P<title>[\w'\u2019 -]{0,80}?\b(?P<body>[a-z]{3,30}))\s+(?:of|for|in)\s+\S", re.I
)
_SPEAKERS: Final = re.compile(
    r"^[ \t]*(?:(?:although|though)\s+)?we\s+"
    r"(?:are\s+(?:made\s+up\s+of|composed\s+of|a\s+group\s+of)|consist\s+of)\s+"
    r"(two|three|four)\s+(organi[sz]ations|companies|partners|agencies|institutions)\b",
    re.I | re.M,
)
_NAMED_VOICE: Final = re.compile(
    r"\b(?P<declaration>(?P<subject>we)\s+\(\s*(?:the\s+)?(?P<name>[\w ,.&'\u2019-]{3,120})\))"
    r"\s+(?:shall|must|will)\s+",
    re.I,
)
_VOICE_START: Final = re.compile(
    r"(?:\A|(?<=[.!?;\n]))\s*(?:for\s+(?:this|that|these|those)\s+purposes?,\s+)?\Z", re.I
)
_COMPETING_VOICE: Final = re.compile(
    r"""\bwe\s+\(|["'\u2018“](?:we|our|us)["'\u2019”]|\bwe\s+(?:means|refers\s+to)\b""", re.I
)
_INTRODUCTION: Final = re.compile(
    r"\b(?:agreement|contract)\s+(?:is\s+)?(?:made\s+|entered\s+into\s+)?"
    r"(?:by\s+and\s+)?(?:between|among)\s+(?:the\s+)?$",
    re.I,
)
_BULLET: Final = re.compile(r"(?:\r?\n[ \t]*)+[-*\u2022][ \t]+([^\r\n]{1,1500})(?=[\r\n]|\Z)")
_BULLET_START: Final = re.compile(r"(?:\r?\n[ \t]*)+[-*\u2022]")
_HEADING: Final = re.compile(
    r"([^()]{1,180}?)(?:\s+\(([A-Za-z.-]{2,15})\))?(?:,\s+including\s+.+)?"
)
_OTHER: Final = re.compile(
    r"\b(?:the\s+)?other\s+(?:\w+\s+)?(?:part(?:y|ies)|sides?)\b|\b(?:the|those)\s+others?\s*$",
    re.I,
)
_JOINT: Final = re.compile(
    r"""\b(?:collectively|jointly|together)\b[^"“”'\u2018\u2019();]{0,80}"""
    r"""["“'\u2018]\s*(?:the\s+)?([^"“”'\u2019]{1,80})["”'\u2019]""",
    re.I,
)
_EITHER: Final = re.compile(r"\b(either|neither)\s+(?:the\s+)?$", re.I)
_OR: Final = re.compile(r"\s*,?\s*(or|nor)\s+(?:the\s+)?", re.I)
_SUBSET: Final = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+|some|several"
    r"|majority|minority|more|fewer|subset)\s+of\s+(?:the\s+)?$",
    re.I,
)
_PRONOUN: Final = re.compile(r"\b(?:it|they|he|she|the\s+same|such\s+part(?:y|ies))\b", re.I)
_IMPERSONAL: Final = re.compile(
    r"it\s+(?:(?:will|would|may|might|shall|could|can)\s+depend|depends)\s+"
    r"(?:on|upon)\b[^.;?!]{1,200}\bwhether\b",
    re.I,
)
_OF_THEM: Final = re.compile(r"\b(?:each|either|neither|both|all|any|none|one)\s+of\s+them\b", re.I)
# "May be terminated by the Buyer": the party that acts comes after the verb.
_PARTICIPLE: Final = r"\w+(?:ed|en|de|ld|nt|ought|aid)"
_DONE_BY: Final = re.compile(
    rf"\bbe\s+(?:\w+\s+){{0,3}}?{_PARTICIPLE}\s+(?:[\w-]+\s+){{0,4}}?by\s+", re.I
)
_RELATIVE_PASSIVE: Final = re.compile(
    r"\b(?:as|which|that|who)\s+(?:must|shall|will|may|might|can|could|would|should)\s+"
    r"(?:not\s+)?(?:\w+ly\s+)?be\b",
    re.I,
)
_MODIFIED_NOUN: Final = re.compile(
    rf"\b(?:as|(?:on|to|in|under|with|for)\s+(?:the|an?|any)\s+[\w-]+)\s+{_PARTICIPLE}\s+by\s+\Z",
    re.I,
)
# The tenant in “the tenant cannot be evicted” is protected by the ban.
_PROTECTED: Final = re.compile(
    r"(?:\((?:s|es|ies)\))?\s+(?:(?:must|shall|may|can|will|should)\s+(?:not|never)"
    r"|cannot|(?:ca|must|sha|wo|should)n['\u2019]t)\s+(?:\w+ly\s+)?be\s+(?:\w+ly\s+)?"
    r"(?P<act>billed|charged|denied|dismissed|evicted|excluded|expelled|fined|harassed|penali[sz]ed"
    r"|prevented|refused|removed|sued|threatened)\b",
    re.I,
)
_OWNER: Final = re.compile(r"\b(?:owner|holder|creator)\s+of\s+", re.I)
_ROLE: Final = re.compile(
    r"\bmeans?\b(?:[^.;]{0,60}?,)?\s+(?:\w+\s+){0,3}?part(?:y|ies)\s+(?:\w+\s+){0,3}?"
    r"(?:that|which|who|named|identified|designated|appointed|shown|listed|giving|receiving|making|disclosing|seeking|entitled|liable|obliged|required|in\s+breach)\b",
    re.I,
)
_IN_TURN: Final = re.compile(
    r"\beach\s+(?:party|of\s+the\s+parties)(?:\s+to\s+this\s+(?:agreement|contract|deed))?"
    r"\s+(?:is|shall\s+be)\s+(?:referred\s+to\s+as|known\s+as|called)\s+"
    r"(?:the\s+)?[\"'\u2018\u201c]?(?:the\s+)?(?P<role>[a-z]+(?:[- \t]+[a-z]+){0,2}?)"
    r"[\"'\u2019\u201d]?,?\s+(?:when(?:ever)?|while|if)\s+(?:it|(?:that|such)\s+party)\s+"
    r"(?:receives|discloses|provides|supplies|sends|uses|shares|delivers|borrows|lends)\b"
    r"[^.;]{0,180}(?=[.;]|$)",
    re.I,
)


@dataclass(frozen=True, slots=True)
class Who:
    """The parties meant, and how that was worked out. No parties means not known."""

    parties: tuple[str, ...] = ()
    rule: str = "unknown"
    confidence: float = 0.0
    role: str = ""
    """A role that passes between the parties, such as "receiving party"."""
    alternatives: bool = False
    """The two sides can trade places, as in "neither Alder nor Birch may bind the other"."""
    evidence: tuple[Range, ...] = ()
    """Citations when the extracted bearer alone does not identify the holder."""

    @property
    def generic(self) -> bool:
        """Whether the text means the parties in general, not one by name."""
        return self.rule in {"every_party", "role"}


UNKNOWN: Final = Who()
_AMBIGUOUS: Final = Who(rule="ambiguous")
_NOMINAL_FAULT: Final = re.compile(
    r"(?:breach(?:es)?|defaults?|failures?|refusals?|violations?|neglect|non-?compliance"
    r"|non-?payment|late\s+(?:rent|payments?|instal{1,2}ments?)|overdue\s+payments?)\b",
    re.I,
)
_POSSESSIVE: Final = re.compile(
    r"(?:['\u2019]s|(?<=s)['\u2019])\s+"
    r"(?:(?:material|substantial|repeated|serious|continued|persistent|wilful|willful|uncured|own)\s+){0,2}$",
    re.I,
)
_HOLDER: Final = r"[\w][\w\s.,&'\u2019-]{0,99}?"
_GENITIVE: Final = r"(?:['\u2019]s|(?<=s)['\u2019])"
_DUTY: Final = r"(?:(?:sole|primary|exclusive)\s+)?(?:duty|responsibility|obligation)"
_IS: Final = r"(?:is|remains|(?:shall|will)\s+(?:be|remain))"
_AS_ROLE: Final = re.compile(
    rf"\b(?:(?P<duty>it\s+{_IS}\s+your\s+{_DUTY})|you,?)\s+as\s+"
    r"(?P<label>(?:the|an?)\s+(?:original\s+)?)",
    re.I,
)
_READER_DEFINITION: Final = re.compile(
    r"""["'\u2018“]you(?:rs?)?["'\u2019”]|\byou\s+(?:means|refers\s+to)\b""", re.I
)
_ADDRESS_START: Final = re.compile(
    r"(?:\A|(?<=[.!?;])|(?<=\n\n))\s*"
    r"(?:(?:additionally|furthermore|in\s+particular|on\s+request|however),\s+)?\Z",
    re.I,
)
_DIRECT_DUTY: Final = re.compile(
    r"\s+(?:must|shall|will|cannot|may\s+not|are\s+(?:required|obliged|expected)\s+to)\b",
    re.I,
)
_ACTIVE_SUBJECT: Final = re.compile(
    r"(?:\A|\r?\n[ \t]*\r?\n)\s*"
    r"(?:(?:\((?:\d+|[a-z]|[ivx]{1,5})\)|\d+[.)]|\d+(?:\.\d+)+[.)]?)\s+)?"
    r"(?P<name>\S(?:[^\r\n]{0,148}\S)?)\s+"
    r"(?:(?:must|shall|will)(?:\s+not)?|cannot|may\s+not)\s+\Z",
    re.I,
)
_PASSIVE_OPEN: Final = re.compile(r"(?:\w+\s+){0,3}(?:be|been|become|get)\b", re.I)
_COMMANDS: Final = re.compile(
    r"\s*(?P<number>\d+(?:\.\d+)*)[.)]?\s+(?P<holder>\w[\w ,.&'\u2019-]{0,99}?)(?<!\s)\s+"
    r"(?:(?:shall|must|will)\s++(?P<earlier>[^.:;!?()]{1,320}?)(?<!\s)\s+and\s+"
    r"(?:(?:also|in\s+particular|without\s+limitation)\s+){0,2})?"
    r"(?P<modal>shall|must|will)"
    r"(?:\s+\(and\s+(?:shall|must|will)\s+(?:procure|ensure)\s+that\s+"
    r"(?:its|their)\s++[^.:;!?()]{1,96}(?<!\s)\s+(?:shall|must|will)\))?"
    r"(?:\s+at\s+(?:its|their)\s+own\s+(?:cost|expense))?\s*:\s*(?:[-\u2013\u2014]\s*)?",
    re.I,
)
_OTHER_CLAUSE: Final = re.compile(
    r"\b(?:shall|must|will|may|cannot|if|unless|whether|when|where|that|which|who|"
    r"ensure|require|procure|instruct)\b",
    re.I,
)
_INSTRUCTION: Final = re.compile(
    r"(?!(?:the|a|an|not|its|their|if|unless|where)\b)[a-z-]{2,32}\s++"
    r"(?!(?:shall|must|may|will|cannot)\b)"
)
_DUTY_OF: Final = re.compile(
    rf"\bit\s+{_IS}\s+(?:(?P<owner>{_HOLDER}){_GENITIVE}\s+{_DUTY}"
    rf"|(?:the\s+)?{_DUTY}\s+of\s+(?P<holder>{_HOLDER}))\s+to\s+"
    r"(?:[a-z]{2,30},?\s+and\s+(?:from\s+time\s+to\s+time\s+)?(?:to\s+)?)?\Z",
    re.I,
)
_DUTY_SUBJECT: Final = re.compile(
    rf"(?P<owner>{_HOLDER}){_GENITIVE}\s+(?:{_DUTY}|role)\s+{_IS}\s+to\s+", re.I
)
_GENERIC_OWNER: Final = re.compile(
    r"\b(?:(?:either|any|each|all|both|breaching|defaulting|the\s+other|a|one|such)\s+"
    r"part(?:y|ies)|the\s+parties|the\s+other)$",
    re.I,
)
_JOINED_OWNER: Final = re.compile(r"(?:['\u2019]s?)?\s+(and|or)\s+(?:the\s+)?$", re.I)
_DELEGATE: Final = (
    r"(?:(?:independent|outside|authori[sz]ed)\s+)?"
    r"(?:(?:sub-?)?contractors?|employees?|representatives?|agents?|consultants?|staff|"
    r"officers?|affiliates?)\b"
)
_FOR_ROLE: Final = rf"{_DELEGATE}\s+(?:of|for)\s+(?:(?:an?|the|any)\s+)?"
_ACTS_FOR: Final = re.compile(rf"\b{_FOR_ROLE}$", re.I)
_ROLE_AGENT: Final = re.compile(rf"(?:['\u2019]s)?\s+{_DELEGATE}", re.I)
_ROLE_LEAD: Final = re.compile(
    r"(?:^|[.;:,()\n]|\b(?:if|when|unless|where|that|upon|(?:event|case)\s+of|should|because))\s*"
    r"(?:(?:the|an?|any|each|such)\s+)?$",
    re.I,
)
_ROLE_ACT: Final = re.compile(
    r"(?:['\u2019]s)?\s+(?:(?:has|had|shall|will|commit(?:s|ted)?|an?|any|"
    r"material(?:ly)?|repeated(?:ly)?|serious|knowingly|intentionally|wilfully|own)\s+){0,4}",
    re.I,
)
_ROLE_BY: Final = re.compile(
    r"\s+(?:(?:of|under)\s+(?:(?:this|the|its|any)\s+)?"
    r"(?:agreement|contract|obligations?|(?:section|clause|article|paragraph)\s+"
    r"[\w.()\-]{1,20})\s+)?by\s+(?:(?:the|an?|any|each)\s+)?"
    rf"(?P<delegate>{_FOR_ROLE})?",
    re.I,
)
_AFTER_ROLE: Final = re.compile(
    r"\s*(?:$|[.,;:)]|\b(?:of|under|in|against|shall|must|may|will|to|that)\b)", re.I
)
_ARTICLE: Final = re.compile(r"the(?:\s+|$)", re.I)
_ALTERNATIVE: Final = re.compile(r"[,/&]|\b(?:and|or)\b", re.I)
_OPEN: Final = re.compile(
    r"""(?:(?P<speaker>\b(?:you|us|we))\s+)?\(\s*["'\u201c\u2018]?(?:the\s+)?$""", re.I
)
_PRONOUN_TAIL: Final = re.compile(
    r"""["'\u201d\u2019]?\s*(?:[,/]|\bor\b)\s*([^()\n]{1,50})\)""", re.I
)
_END_OF_INTRO: Final = re.compile(r"[.;!?]\s|\n\s*\n|\b(?:agrees?|shall|must|will|may)\b", re.I)
_INTRODUCES: Final = re.compile(
    r"(?P<full>[^;]{3,200}?)(?:,\s*|\s*(?P<open>\()\s*)"
    r"(?:hereinafter|hereafter)\s+(?:(?:called|known as|referred to as)\s+)?(?:the\s+)?"
    r"""(?P<quote>["'\u2018\u201c])(?P<label>[\w -]{3,80})(?P<end>["'\u2019\u201d])"""
    r"(?(open)\s*\))[,.;]?",
    re.I,
)
_CLOSE: Final = {'"': '"', "'": "'", "\u2018": "\u2019", "\u201c": "\u201d"}
_COLLECTIVE: Final = re.compile(
    r"""(?:^|["'\u2019\u201d],\s+(?:and\s+)?)(?P<each>each of )?"""
    r"""(?P<left>[^;"\u2018\u2019\u201c\u201d]{1,100}?) and """
    r"""(?P<right>[^;"\u2018\u2019\u201c\u201d]{1,100}?) (?(each)is|are each) """
    r"(?:(?:hereafter|hereinafter) )?"
    r"""(?:called|referred to as|known as) an? (?P<q1>["'\u2018\u201c])"""
    r"""(?P<one>[\w -]{3,60})(?P<e1>["'\u2019\u201d]),? and (?:collectively|together) """
    r"""(?:as )?(?:the )?(?P<q2>["'\u2018\u201c])(?P<many>[\w -]{3,60})"""
    r"""(?P<e2>["'\u2019\u201d])\.?$""",
    re.I,
)
_LIST_LABEL: Final = re.compile(
    r"\(\s*(?:each\s+an?\s+"
    r"""(?P<q>["'\u2018\u201c])(?P<one>[\w -]{3,80})(?P<e>["'\u2019\u201d])\s+and\s+)?"""
    r"(?:collectively|jointly|together)\s*,?\s*(?:as\s+)?(?:the\s+)?"
    r"""(?P<open>["'\u2018\u201c])(?P<label>[\w -]{3,80})(?P<close>["'\u2019\u201d])\s*\)""",
    re.I,
)
_GROUP_CUE: Final = re.compile(r"\b(?:collectively|jointly|together)\b", re.I)
_SIDE_NAME: Final = re.compile(
    r"""(?P<name>.+?) \((?:the )?(?P<q>["'\u2018\u201c])(?P<role>[\w -]{2,80})"""
    r"""(?P<e>["'\u2019\u201d])\)""",
    re.I,
)
_SIDES: Final = re.compile(
    r"(?P<each>each of )?(?P<members>[^;]{3,400}?)"
    r"(?:(?: (?:is|are)(?: hereafter| hereinafter)?(?: individually| each)?"
    r"(?: referred to| known| called)(?: herein)?(?: each)?(?: as)?"
    r"|,(?: each)?| (?P<paired>\()(?:each|individually)) "
    r"""a (?P<q1>["'\u2018\u201c])Party(?P<e1>["'\u2019\u201d])"""
    r"(?: to this (?:agreement|contract))?,? and (?:collectively|together),?(?: as)?"
    r"| are(?: hereafter| hereinafter)? collectively (?:referred to|known) as"
    r"| (?P<open>\()(?:collectively|together),?(?: as)?)"
    r""" (?:the )?(?P<q2>["'\u2018\u201c])(?:the )?Parties\.?(?P<e2>["'\u2019\u201d])"""
    r"(?(open)\))(?(paired)\))",
    re.I,
)
_BOUNDARY: Final = re.compile(r"""(?:[.;(]|\.[\"'\u2019\u201d]|\bbetween|\bamong)$""", re.I)
_END_LABEL: Final = re.compile(r"""[.]?["'\u2019\u201d]?\)?""")
_SIDE_OPEN: Final = re.compile(r"\s*(?:(?:if|when|unless|where)\s+)?(?:the\s+)?", re.I)
_SIDE_EXTRA: Final = re.compile(
    r"\s*(?:[,/&]|\b(?:and|or|nor|acting|through|as|with|on\s+behalf)\b)", re.I
)
_LEGAL_FORM: Final = re.compile(
    r",\s+an?\s+(?:[A-Z][a-z]+\s+){0,3}"
    r"(?:corporation|limited partnership|limited liability company|private limited company)"
)
_ATTACHMENT: Final = re.compile(r"(?:exhibit|schedule|appendix|annex)\s+[\w.-]+", re.I)
_ATTACHED_ROLE: Final = re.compile(
    r"(?:\s+with\s+(?:its|a)\s+principal\s+place\s+of\s+business\s+at\s+"
    r"[\w\s,.#*\[\]\-]{1,160})?\s*\(\s*(?:the\s+)?"
    r"""(["'\u2018\u201c])([\w -]{3,60})(["'\u2019\u201d])\s*\)"""
)

_GENERIC: Final = frozenset(
    {
        "party",
        "parties",
        "agreement",
        "contract",
        "either",
        "both",
        "all",
        "you",
        "our",
        "ltd",
        "limited",
        "inc",
        "llc",
        "plc",
        "corp",
    }
)


def _bare(name: str) -> str:
    name = " ".join(name.split())
    article = _ARTICLE.match(name)
    return name[article.end() :] if article else name


def _passing_roles(
    facts: Facts, names: dict[str, set[str]]
) -> tuple[re.Pattern[str] | None, dict[str, Range]]:
    """Find roles that pass from party to party, with their conditions when stated."""
    definitions: dict[str, list[Term]] = {}
    roles = []
    for term in facts.terms:
        key = _bare(term.term).casefold()
        definitions.setdefault(key, []).append(term)
        if len(names.get(key, ())) != 1 and _ROLE.search(facts.text[term.start : term.end]):
            roles.append(term.term.lower())
    # The end of a definition can be the closing quote, before "when it ...".
    evidence = {}
    if definitions:
        for match in _IN_TURN.finditer(facts.text):
            key = _bare(match["role"]).casefold()
            if key in names or key in _GENERIC or len(definitions.get(key, ())) != 1:
                continue
            # "If each party is called ..." does not itself name the role.
            before = facts.text[max(0, match.start() - 100) : match.start()].rstrip()
            if (
                before
                and before[-1] not in ".:;)"
                and not re.search(r"(?:^|\n)\s*\d{1,3}$", before)
            ):
                continue
            term = definitions[key][0]
            if term.start <= match.start("role") and match.end("role") <= term.end:
                evidence[key] = match.span()
                roles.append(key)
    pattern = re.compile(rf"\b(?:{'|'.join(map(re.escape, roles))})\b", re.I) if roles else None
    return pattern, evidence


def _first_parties(text: str, parties: tuple[Party, ...]) -> tuple[str, ...]:
    """Read only a complete reference to a group in introduction order."""
    few = _FIRST_FEW.fullmatch(text.strip())
    if not few:
        return ()
    count = _COUNT[few[1].lower()]
    ordered = sorted(parties, key=lambda p: p.start)
    if count > len(ordered) or (
        count < len(ordered) and ordered[count - 1].start == ordered[count].start
    ):
        return ()
    return tuple(p.id for p in ordered[:count])


def _full_name(name: str) -> str:
    """Ignore a comma or full stop at a word end, retaining company suffixes."""
    return re.sub(r"(?<=\w)[,.](?=\s|$)", "", _bare(name).casefold())


def _quoted_alias(opening: str, label: str, closing: str) -> str | None:
    """Check the spelling and quotes of a proposed alternative party name."""
    alias = _bare(label)
    if (
        closing != _CLOSE[opening]
        or alias.casefold() in _GENERIC
        or sum(c.isalpha() for c in alias) < 3
        or not alias[0].isupper()
        or _ALTERNATIVE.search(alias)
    ):
        return None
    return alias


def _introduced(facts: Facts) -> tuple[Party, ...]:
    """Read an explicit quoted name for a party from a complete term declaration."""
    if not facts.terms or not facts.parties:
        return facts.parties
    owners: dict[str, set[str]] = {}
    for party in facts.parties:
        name = _full_name(party.name)
        if len(name.split()) >= 2 and sum(c.isalpha() for c in name) >= 4:
            owners.setdefault(name, set()).add(party.id)
    if not owners:
        return facts.parties
    counts = Counter(_bare(t.term).casefold() for t in facts.terms)
    declared: dict[str, list[tuple[str, str]]] = {}
    for term in facts.terms:
        said = " ".join(facts.text[term.start : term.end].split())
        intro = _INTRODUCES.fullmatch(said)
        if not intro:
            continue
        alias = _quoted_alias(intro["quote"], intro["label"], intro["end"])
        key = _bare(term.term).casefold()
        if not alias or alias.casefold() != key:
            continue
        # Both the complete name and the term must be in this declaration.
        # A prefix, a group of parties or two indistinguishable names is unsafe.
        candidates = owners.get(_full_name(intro["full"]))
        if candidates and len(candidates) == 1:
            declared.setdefault(key, []).append((next(iter(candidates)), alias))
    extra: dict[str, list[str]] = {}
    for key, links in declared.items():
        if len(links) == counts[key]:  # no other definition of this term
            for owner, alias in links:
                extra.setdefault(owner, []).append(alias)
    return tuple(
        replace(p, aliases=tuple(dict.fromkeys((*p.aliases, *extra[p.id])))) if p.id in extra else p
        for p in facts.parties
    )


def _full_mentions(
    facts: Facts, start: int, end: int, names: dict[str, set[str]]
) -> list[tuple[int, int, str]]:
    """Read complete party names at tagged locations, including repeated introductions."""
    text = facts.text
    return sorted(
        {
            (a, b, p.id)
            for p in facts.parties
            if names.get(_bare(p.name).casefold()) == {p.id}
            for a, b in (p.range, *p.mentions)
            if start <= a < b <= end and _full_name(text[a:b]) == _full_name(p.name)
        }
    )


def _list_members(
    facts: Facts, start: int, end: int, names: dict[str, set[str]]
) -> tuple[str, ...]:
    text = facts.text
    people = _full_mentions(facts, start, end, names)
    ids = tuple(owner for _, _, owner in people)
    if len(ids) < 2 or len(set(ids)) != len(ids):
        return ()
    pos = start
    for i, (a, b, _) in enumerate(people):
        if a < pos:
            return ()
        gap = " ".join(text[pos:a].split()).casefold()
        if not i:
            if gap not in ("", "the"):
                return ()
        else:
            joins = ("and", ", and", "; and") if i == len(people) - 1 else (",", ";")
            if gap.removesuffix(" the") not in joins:
                return ()
        company = _LEGAL_FORM.match(text, b, end)
        pos = company.end() if company else b
    return () if text[pos:end].strip() else ids


def _repeated_opening(facts: Facts, parties: list[Party]) -> tuple[Range, Range] | None:
    """Check that the entire opening list is repeated before 'agree as follows'."""
    text = facts.text
    a, b = parties[0].start, parties[-1].end
    if not _INTRODUCTION.search(text, max(0, a - 120), a) or not 0 < b - a < 1000:
        return None
    names = {_bare(p.name).casefold(): {p.id} for p in parties}
    if text[b : b + 1] != "." or _list_members(facts, a, b, names) != tuple(p.id for p in parties):
        return None
    labels = re.escape(" ".join(text[a:b].split())).replace(r"\ ", r"\s+")
    repeat = re.compile(
        r"^[ \t]*(?:now,?\s+therefore,?\s+)?(?:the\s+)?"
        rf"(?P<list>{labels})\s+(?:do\s+)?(?:hereby\s+)?agree\s+as\s+follows\b",
        re.I | re.M,
    ).search(text, b, b + 5000)
    return ((a, b), repeat.span("list")) if repeat else None


def _first_attachment(facts: Facts) -> int:
    return min(
        (c.start for c in facts.clauses if _ATTACHMENT.fullmatch(c.label)), default=len(facts.text)
    )


def _attachment_limits(facts: Facts) -> dict[int, int]:
    """Stop at a new attachment even if a parent clause includes it."""
    attachments = [(c.start, c.end) for c in facts.clauses if _ATTACHMENT.fullmatch(c.label)]
    scopes: dict[int, int] = {}
    following = len(facts.text)
    for start, end in sorted(attachments, reverse=True):
        if start == following:
            scopes.pop(start, None)  # disagreeing boundaries
        else:
            scopes[start] = min(end, following)
        following = start
    return scopes


def _attached_names(
    facts: Facts, names: dict[str, set[str]]
) -> tuple[dict[str, str], dict[Range, list[str]]]:
    """Bind only tagged uses of two roles introduced in an attached agreement."""
    text = facts.text
    owners: dict[str, str] = {}
    uses: dict[Range, list[str]] = {}
    if not facts.terms or len(facts.parties) < 2 or not (scopes := _attachment_limits(facts)):
        return owners, uses
    starts: dict[int, list[Term]] = {}
    for term in facts.terms:
        if (
            term.uses
            and term.start in scopes
            and term.end <= min(scopes[term.start], term.start + 1200)
        ):
            starts.setdefault(term.start, []).append(term)
    if not starts:
        return owners, uses
    counts = Counter(_bare(t.term).casefold() for t in facts.terms)
    for start, terms in starts.items():
        end = max(t.end for t in terms)
        people = _full_mentions(facts, start, end, names)
        if (
            len(people) != 2
            or people[0][2] == people[1][2]
            or any(len(_full_name(text[a:b]).split()) < 2 for a, b, _ in people)
        ):
            continue
        before = text[start : people[0][0]]
        if not re.search(r"\bagreement\b", before, re.I) or not re.search(
            r"\bbetween\s+(?:the\s+)?$", before, re.I
        ):
            continue
        pair: list[tuple[Term, str]] = []
        for _, b, party in people:
            company = _LEGAL_FORM.match(text, b, end)
            pos = company.end() if company else b
            for term in terms:
                label = _bare(term.term)
                if label.casefold() in names or counts[label.casefold()] != 1:
                    continue
                role = _ATTACHED_ROLE.fullmatch(text, pos, term.end)
                if role and _quoted_alias(role[1], role[2], role[3]) == label:
                    pair.append((term, party))
        if len(pair) != 2 or pair[0][1] == pair[1][1]:
            continue
        first, last = pair[0][0], pair[1][0]
        if not re.fullmatch(r",?\s+and\s+(?:the\s+)?", text[first.end : people[1][0]], re.I):
            continue
        if not re.match(r"\s*(?:[.;(]|$)", text[last.end : scopes[start]]):
            continue
        for term, party in pair:
            owners[term.id] = party
            for a, b in term.uses:
                if last.end <= a < b <= scopes[start] and _bare(text[a:b]) == _bare(term.term):
                    article = _ARTICLE.match(text, a, b)
                    uses.setdefault((article.end() if article else a, b), []).append(party)
    return owners, uses


def _direct_statement(text: str, start: int) -> bool:
    """Exclude quotations and reports of what someone else said."""
    lead = text[max(0, start - 256) : start].rsplit("\n", 1)[-1].rstrip()
    return not (
        lead.count('"') % 2
        or lead.rfind("“") > lead.rfind("”")
        or lead.endswith((":", "'", "\u2018"))
        or re.search(r"\b(?:how|whether|why|that|says?|said|states?|wrote)$", lead, re.I)
    )


@dataclass(frozen=True, slots=True)
class _Speakers:
    after: int
    counted: str
    who: Who

    def refers(self, text: str, where: Range) -> bool:
        """Limit first-person references to direct statements after the list."""
        start, end = where
        if start < self.after or " ".join(text[start:end].split()).casefold() not in (
            "we",
            self.counted,
        ):
            return False
        return _direct_statement(text, start)


def _speakers(facts: Facts, names: dict[str, set[str]]) -> _Speakers | None:
    """Read 'we are made up of three companies' only with two matching lists of names."""
    if len(facts.parties) < 2 or {"we", "us", "our"}.intersection(names):
        return None
    text = facts.text
    parties = sorted(facts.parties, key=lambda p: p.start)
    start = parties[0].start
    if not _INTRODUCTION.search(text, max(0, start - 120), start):
        return None
    mark = _SPEAKERS.search(text)
    if (
        not mark
        or _SPEAKERS.search(text, mark.end())
        or any(_bare(t.term).casefold() in ("we", "our", "us") for t in facts.terms)
    ):
        return None
    count = _COUNT[mark[1].lower()]
    parties = parties[:count]
    end = parties[-1].end
    if len(parties) != count or end >= mark.start() or text[end] not in ".;\r\n":
        return None
    ids = _list_members(facts, start, end, names)
    if len(ids) != count:
        return None
    # A list of other bodies, even if the count agrees, tells us nothing
    # about the speaker. Match each separate heading to one full name.
    remaining = {_full_name(p.name): p.id for p in parties}
    pos = text.find("\n", mark.end(), mark.end() + 240)
    if pos == -1 or re.search(r"[.:?!;]\s*\S", text[mark.end() : pos]):
        return None
    for _ in range(count):
        item = _BULLET.match(text, pos)
        if not item:
            return None
        heading = _HEADING.fullmatch(item[1].partition(":")[0].strip())
        if not heading or not (owner := remaining.pop(_full_name(heading[1]), None)):
            return None
        if heading[2] and names.get(heading[2].casefold()) != {owner}:
            return None
        pos = item.end()
    if _BULLET_START.match(text, pos):
        return None
    counted = f"the {mark[1]} {mark[2]}".casefold()
    return _Speakers(pos, counted, Who(ids, "collective", 0.85))


@dataclass(frozen=True, slots=True)
class _Addressee:
    start: int
    end: int
    party: str
    declaration: Range
    reference: Range

    def duty(self, text: str, norm: Norm) -> Who:
        """Only direct instructions to the reader, never an alias throughout the graph."""
        if norm.kind not in ("obligation", "prohibition") or not norm.bearer:
            return UNKNOWN
        a, b = norm.bearer
        # "It" in the declaration is a placeholder, even after a named duty.
        if (
            norm.kind == "obligation"
            and norm.action
            and a == self.declaration[0]
            and text[a:b].casefold() == "it"
            and re.fullmatch(r"\s+to\s+", text[self.declaration[1] : norm.action[0]], re.I)
        ):
            return Who((self.party,), "responsibility", 0.9, evidence=(self.declaration,))
        if (
            self.start <= a < b <= self.end
            and re.fullmatch(r"(?:however,?\s+)?you", text[a:b], re.I)
            and _ADDRESS_START.search(text, max(0, a - 80), a)
            and _direct_statement(text, a)
            and _DIRECT_DUTY.match(text, b, self.end)
        ):
            evidence = (norm.bearer, self.declaration, self.reference)
            return Who((self.party,), "addressed", 0.85, evidence=evidence)
        return UNKNOWN


def _addressee(
    facts: Facts, names: dict[str, set[str]], signers: tuple[str, ...]
) -> _Addressee | None:
    """Require both 'your duty as the X' and a separate 'you as the X'."""
    pronouns = {"you", "your", "yours"}
    text = facts.text
    if not signers or pronouns.intersection(names) or not _AS_ROLE.search(text):
        return None
    if _READER_DEFINITION.search(text) or any(
        _bare(t.term).casefold() in pronouns for t in facts.terms
    ):
        return None
    end = _first_attachment(facts)
    mentions: dict[int, list[tuple[int, Party]]] = {}
    for party in facts.parties:
        for a, b in party.mentions:
            if _bare(text[a:b]).casefold() in pronouns:
                return None
            mentions.setdefault(a, []).append((b, party))
    holders: set[tuple[str, int, str]] = set()
    declaration = reference = None
    for mark in _AS_ROLE.finditer(text, 0, end):
        hits = mentions.get(mark.end(), [])
        if len(hits) != 1 or not _direct_statement(text, mark.start()):
            return None
        b, party = hits[0]
        key = _bare(text[mark.end() : b]).casefold()
        if not party.end <= mark.start() < b <= end:
            return None
        if party.id not in signers or key in _GENERIC or names.get(key) != {party.id}:
            return None
        if mark["duty"]:
            if not _ADDRESS_START.search(text, max(0, mark.start() - 80), mark.start()):
                return None
            if not re.match(r"\s+to\b", text[b : b + 12], re.I):
                return None
            declaration = mark.start(), b
        else:
            if text[b : b + 1] not in (".", ";", ","):
                return None
            reference = mark.start(), b
        label = " ".join(text[mark.start("label") : b].split()).casefold()
        holders.add((party.id, party.end, label))
    if len(holders) != 1 or not declaration or not reference:
        return None
    owner, start, _ = holders.pop()
    return _Addressee(start, end, owner, declaration, reference)


def _listed_group(
    facts: Facts, term: Term, names: dict[str, set[str]]
) -> tuple[tuple[str, ...], str] | None:
    """Require a complete list of party introductions before '(collectively, the "Sellers")'."""
    text = facts.text
    # A tag may end at the last letter of the name. Read its closing
    # punctuation from the document, never infer a missing quote.
    end = term.end
    if text[end : end + 1] in _CLOSE.values():
        end += 1
    if text[end : end + 1] == ")":
        end += 1
    marker = _LIST_LABEL.search(text, term.start, end)
    if not marker or marker.end() != end:
        return None
    label = _quoted_alias(marker["open"], marker["label"], marker["close"])
    if not label or label.casefold() != _bare(term.term).casefold():
        return None
    ids = _list_members(facts, term.start, marker.start(), names)
    if not ids:
        return None
    if not marker["one"]:
        return ids, ""
    role = _quoted_alias(marker["q"], marker["one"], marker["e"])
    if not role or names.get(role.casefold()) != set(ids):
        return None
    return ids, role.casefold()


def _paired_roles(
    text: str, one: Term, many: Term, match: re.Match[str], end: int, previous: int
) -> bool:
    """Check two term spans naming the same people, down to the singular label."""
    if one.start != many.start or match.start() or one.end >= many.end:
        return False
    first = " ".join(text[one.start : one.end].split())
    if first not in (match.string[: match.end("one")], match.string[: match.end("e1")]):
        return False
    # Allow a series of definitions, never a local qualification before or after it.
    prior = text[max(0, many.start - 50) : many.start].rstrip()
    if (
        prior
        and not _BOUNDARY.search(prior)
        and not (
            0 < previous < many.start <= previous + 32
            and re.fullmatch(r"\s*,\s*(?:and\s+)?", text[previous : many.start], re.I)
        )
    ):
        return False
    after = text[end : end + 80].lstrip()
    return not after or bool(re.match(r"[.;]|,\s*(?:and\s+)?each\s+of\b", after, re.I))


def _collectives(facts: Facts, names: dict[str, set[str]]) -> dict[str, tuple[str, ...]]:
    """Recognise a plural name only for exactly the parties declared to share the role."""
    groups: dict[str, tuple[str, ...]] = {}
    if len(facts.parties) < 2:
        return groups

    def members(name: str) -> tuple[str, ...]:
        key = _bare(name).casefold()
        ids = names.get(key)
        return tuple(ids) if ids and len(ids) == 1 else groups.get(key, ())

    counts = Counter(_bare(t.term).casefold() for t in facts.terms)
    single = {
        _bare(t.term).casefold(): t for t in facts.terms if counts[_bare(t.term).casefold()] == 1
    }
    previous = 0
    for term in sorted(facts.terms, key=lambda t: t.end):
        label = _bare(term.term).casefold()
        if label in names or counts[label] != 1 or not label.endswith("s"):
            continue
        if listed := _listed_group(facts, term, names):
            ids, role = listed
            groups[label] = ids
            if role and counts[role] <= 1 and f"each {role}" not in names:
                # Only the complete distributive phrase names the whole group.
                groups[f"each {role}"] = ids
            continue
        if label[:-1] not in names and label[:-1] not in single:
            continue
        end = term.end
        if facts.text[end : end + 1] in _CLOSE.values():
            end += 1
        said = " ".join(facts.text[term.start : end].split())
        match = _COLLECTIVE.search(said)
        if not match or any(_CLOSE[match[q]] != match[e] for q, e in (("q1", "e1"), ("q2", "e2"))):
            continue
        role = _bare(match["one"]).casefold()
        if role in _GENERIC or role + "s" != label or _bare(match["many"]).casefold() != label:
            continue
        left, right = members(match["left"]), members(match["right"])
        if not left or not right or not set(left).isdisjoint(right):
            continue
        if role in names:
            if set(left + right) != names[role]:
                continue
        elif role not in single or not _paired_roles(
            facts.text, single[role], term, match, end, previous
        ):
            continue
        elif f"each {role}" not in names:
            groups[f"each {role}"] = left + right
        groups[label] = left + right
        previous = end
    return groups


@dataclass(frozen=True, slots=True)
class _Signatories:
    """The parties to the agreement, and any expressly designated joint side."""

    members: tuple[str, ...]
    joint: tuple[tuple[str, ...], tuple[str, ...]] | None = None


def _agreement_parties(
    facts: Facts, names: dict[str, set[str]], groups: dict[str, tuple[str, ...]]
) -> _Signatories | None:
    """Limit 'either Party' to the two sides of a single explicit definition."""
    if len(facts.parties) < 3 or not facts.terms or "parties" in names or "party" in names:
        return None
    terms = [t for t in facts.terms if _bare(t.term).casefold() == "parties"]
    if len(terms) != 1:
        return None
    term = terms[0]
    if any(
        _bare(t.term).casefold() == "party" and not (t.start == term.start and t.end < term.end)
        for t in facts.terms
    ):
        return None
    text = facts.text
    prior = text[max(0, term.start - 80) : term.start].rstrip()
    if prior and not _BOUNDARY.search(prior):
        return None  # "For the purposes of this clause only, ..."
    # A term may end inside a quote. Only close it with actual punctuation.
    close = _END_LABEL.match(text, term.end)
    end = close.end() if close else term.end
    said = " ".join(text[term.start : end].split())
    following = text[end : end + 32].lstrip()
    if (
        following
        and following[0] not in ".;"
        and not re.search(r"""\.["'\u2019\u201d]?\)?$""", said)
    ):
        return None
    said = said.removesuffix(".")
    if prior.endswith("("):
        if not said.endswith(")"):
            return None
        said = said[:-1]
    match = _SIDES.fullmatch(said)
    if not match or _CLOSE[match["q2"]] != match["e2"]:
        return None
    if match["q1"] and _CLOSE[match["q1"]] != match["e1"]:
        return None

    def side(name: str) -> tuple[str, ...]:
        label = _SIDE_NAME.fullmatch(name)
        key = _bare(label["name"] if label else name).casefold()
        ids = names.get(key)
        found = tuple(ids) if ids and len(ids) == 1 else groups.get(key, ())
        if label and (
            _CLOSE[label["q"]] != label["e"]
            or names.get(_bare(label["role"]).casefold()) != set(found)
        ):
            return ()
        return found

    members = match["members"]
    pairs = []
    for split in re.finditer(r" and ", members, re.I):
        left, right = side(members[: split.start()]), side(members[split.end() :])
        if left and right and set(left).isdisjoint(right):
            pairs.append((left, right))
    if len(pairs) != 1:
        return None
    left, right = pairs[0]
    # Two vendors are a single opposite side only when the agreement
    # expressly calls each side a Party. A plural term alone is insufficient.
    each = match["q1"] and (
        match["each"]
        or re.search(
            r"\b(?:each|individually)\b", said[match.end("members") : match.start("q1")], re.I
        )
    )
    members = left + right
    joint = (left, right) if each and len(members) > 2 else None
    if len(members) == len(facts.parties):
        if not joint:
            return None
        members = tuple(p.id for p in facts.parties)
    return _Signatories(members, joint)


def _reserved_names(facts: Facts, groups: dict[str, tuple[str, ...]]) -> re.Pattern[str]:
    """Keep an outsider or an incomplete reference to “East Parties” from binding every party."""
    protected = set(groups)
    for term in facts.terms:
        key = _bare(term.term).casefold()
        if key.endswith((" parties", " sides")) and _GROUP_CUE.search(
            facts.text, term.start, term.end
        ):
            protected.add(key)
    labels = [r"(?:third|outside|external|unrelated)[\s-]+part(?:y|ies)"]
    labels.extend(re.escape(name).replace(r"\ ", r"\s+") for name in sorted(protected))
    return re.compile(rf"\b(?:{'|'.join(labels)})\b", re.I)


def _pronouns(party: Party, text: str) -> list[str]:
    """Read “we/us/our” or “(Provider, us or we)” only where the party is introduced."""
    groups = [a for a in party.aliases if _ALTERNATIVE.search(a)]
    labels = {_bare(n).casefold() for n in (party.name, *party.aliases)}
    for start, end in (party.range, *party.mentions):
        if not party.start <= start <= party.end + 500:
            continue
        opening = _OPEN.search(text, max(0, start - 20), start)
        if not opening:
            continue
        # A parenthetical choice of two people, "(Pike or you)", does not
        # give Pike a second name. "you (Customer or you)" does.
        label = _bare(text[start:end]).casefold()
        if label == _bare(party.name).casefold() and not opening["speaker"]:
            continue
        tail = _PRONOUN_TAIL.match(text, end)
        if tail and label in labels and not _END_OF_INTRO.search(text, party.end, start):
            groups.append(f"{opening['speaker'] or ''}/{tail[1]}")
    out: set[str] = set()
    for group in groups:
        words = {
            w.strip(" \"'\u2018\u2019\u201c\u201d").casefold() for w in _ALTERNATIVE.split(group)
        }
        words.discard("")
        # Mixed groups like “you or us” are alternatives, not names of one person.
        if words <= {"we", "us", "our", "ours"}:
            out.update(words & {"we", "us"})
        elif words <= {"you", "your", "yours"} and "you" in words:
            out.add("you")
    return sorted(out)


def _joint_labels(facts: Facts) -> dict[str, set[str]]:
    """Find shared labels like "Sellers" that can refer to several parties at one place.

    "Seller" can name either one of them. Require an explicit collective
    definition before reading a singular label as a group.
    """
    labels: dict[str, set[str]] = {}
    for party in facts.parties:
        for label in party.aliases:
            labels.setdefault(_bare(label).casefold(), set()).add(party.id)
    shared = {key: ids for key, ids in labels.items() if len(ids) > 1}
    if not shared:
        return {}
    together = {_bare(m[1]).casefold() for m in _JOINT.finditer(facts.text)}
    return {
        key: ids
        for key, ids in shared.items()
        if key in together
        or (key.endswith("s") and not key.endswith("ss") and key not in {"us", "ours"})
    }


def _names_for(entries: tuple[Party, ...], text: str) -> tuple[dict[str, set[str]], set[str]]:
    """Keep agency names and office titles out of first-person aliases for the signers."""
    names: dict[str, set[str]] = {}
    as_given: set[str] = set()
    for party in entries:
        pronouns = _pronouns(party, text) if party.rule not in NON_CONTRACTING else []
        for name in (party.name, *party.aliases, *pronouns):
            if bare := _bare(name):
                as_given.add(bare)
                names.setdefault(bare.casefold(), set()).add(party.id)
    return names, as_given


def _group_pattern(groups: dict[str, tuple[str, ...]]) -> re.Pattern[str] | None:
    labels = "|".join(map(re.escape, sorted(groups, key=len, reverse=True))).replace(r"\ ", r"\s+")
    if not labels:
        return None
    return re.compile(
        r"\s*(?:(?:if|when|unless|where)\s+)?(?:(?:each|all)\s+of\s+)?(?:the\s+)?"
        rf"({labels})(?!\w|['\u2019])",
        re.I,
    )


def _instructions(text: str, clause: Clause, norms: list[Norm], lead: Range) -> list[str]:
    """Require an action at the item label and only coordinated actions after that."""
    commands: list[str] = []
    pos = clause.start
    for norm in sorted(norms, key=lambda n: n.action or n.range):
        if norm.kind != "obligation" or not norm.action:
            return []
        if norm.bearer and not lead[0] <= norm.bearer[0] < norm.bearer[1] <= lead[1]:
            return []
        a, b = norm.action
        if not pos <= a < b <= clause.end or not _INSTRUCTION.match(text, a, b):
            return []
        if _PASSIVE_OPEN.match(text, a, b):
            return []
        if commands:
            if not re.fullmatch(r",?\s+and\s+", text[pos:a], re.I):
                return []
        elif text[pos:a].strip().rstrip(".") != clause.label.rstrip("."):
            return []
        commands.append(norm.id)
        pos = b
    return commands


class Parties:
    """Finds the parties named, or meant, in any range of one document."""

    def __init__(self, facts: Facts) -> None:
        self._text = facts.text
        self.entries = _introduced(facts)
        # Agencies and office holders can have duties without signing the contract.
        self.appointments = {p.id: p.range for p in self.entries if p.rule == APPOINTMENT}
        self._contracting = tuple(p for p in self.entries if p.rule not in NON_CONTRACTING)
        self.ids = tuple(p.id for p in self._contracting)
        names, as_given = _names_for(self.entries, facts.text)
        # A name that two parties share says nothing about which is meant.
        self._names = {name: next(iter(ids)) for name, ids in names.items() if len(ids) == 1}
        contract, roles = facts, names
        if len(self.entries) != len(self.ids):
            contract = replace(facts, parties=self._contracting)
            roles = {name: ids for name, ids in names.items() if ids.issubset(self.ids)}
        self._groups = _collectives(contract, roles)
        self._signers = _agreement_parties(contract, roles, self._groups) or _Signatories(self.ids)
        self._speakers = _speakers(contract, roles)
        self._addressee = _addressee(facts, names, self._signers.members)
        self._reserved = _reserved_names(facts, self._groups)
        self._group = _group_pattern(self._groups)
        self._local_names, found = _attached_names(contract, names)
        for party in facts.parties:
            for mention in party.mentions:
                start, end = mention
                if self._text[start] == "[" and self._text[end - 1] == "]":
                    start, end = start + 1, end - 1  # a blank in a form: "[Buyer's name] shall"
                if article := _ARTICLE.match(self._text, start, end):
                    start = article.end()
                if start >= end:
                    continue
                found.setdefault((start, end), []).append(party.id)
        if names:
            by_length = sorted(as_given, key=lambda n: (-len(n), n))
            pattern = "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in by_length)
            for match in re.finditer(rf"(?<!\w)(?:{pattern})(?!\w)", self._text, re.I):
                said = " ".join(match[0].split())
                key = said.casefold()
                if said == "US" and said not in as_given:
                    continue  # "US law" is about a country.
                if key in names and (said[0].isupper() or said in as_given):
                    owner = self._names.get(key)
                    found.setdefault(match.span(), [owner] if owner else [])
        groups = _joint_labels(facts)
        shared_names = {key for key, ids in names.items() if len(ids) > 1}
        self._mentions: list[tuple[int, int, tuple[str, ...]]] = []
        for (start, end), parties in sorted(found.items()):
            owners = tuple(dict.fromkeys(parties))
            # Keep unresolved mentions so a later object cannot become
            # the apparent subject of the same condition.
            if len(owners) > 1:
                label = _bare(self._text[start:end]).casefold()
                if not groups.get(label) == set(owners) == names.get(label):
                    owners = ()
            elif (
                owners and shared_names and _bare(self._text[start:end]).casefold() in shared_names
            ):
                owners = ()
            self._mentions.append((start, end, owners))
        self._role, self._turns = _passing_roles(facts, names)

        shared = [
            re.escape(term.term)
            for term in facts.terms
            if re.search(
                r"\b(?:a|any|each|either|the)\s+(?:part(?:y|ies)|sides?)\b",
                self._text[term.start : term.end],
                re.I,
            )
        ]
        self._shared = re.compile(rf"\b(?:{'|'.join(shared)})\b") if shared else None

    def lookup(self, name: str) -> str | None:
        """Return the party with exactly this name or role name."""
        return self._names.get(_bare(name).casefold())

    def definition(self, term: Term) -> str | None:
        """Look up a term at its definition, including a role local to an exhibit."""
        return self._local_names.get(term.id) or self.lookup(term.term)

    def collective(self, name: str) -> Who:
        """Return the members of an expressly named group, if there is one."""
        if self._signers.members != self.ids and _bare(name).casefold() == "parties":
            return Who(self._signers.members, "every_party", 0.9)
        if not self._groups:
            return UNKNOWN
        ids = self._groups.get(_bare(name).casefold())
        return Who(ids, "collective", 0.9) if ids else UNKNOWN

    @property
    def names(self) -> dict[str, str]:
        """Name without its capitals to party id."""
        return dict(self._names)

    def named_in(self, start: int, end: int) -> list[tuple[int, int, str]]:
        """Mentions inside a range. Not "the Supplier's staff", which is not the Supplier."""
        return [(s, e, p) for s, e, owners in self._inside(start, end) for p in owners]

    def _failure_role(self, trigger: Range, at: int) -> tuple[Range, Who] | None:
        """Read a defined role acting in a default, even if every signer can fill it."""
        if not self._role:
            return None
        text = self._text
        cue = FAILURE.search(text, at, min(trigger[1], at + 120))
        if not cue:
            return None
        for role in self._role.finditer(text, max(0, cue.start() - 140), cue.end() + 150):
            if role.end() <= cue.start():
                lead = text[max(0, role.start() - 64) : role.start()]
                agent = _ROLE_AGENT.match(text, role.end(), cue.start())
                if not _ROLE_ACT.fullmatch(text, agent.end() if agent else role.end(), cue.start()):
                    continue
                if agent or _ACTS_FOR.search(lead):
                    return trigger, UNKNOWN
                if not _ROLE_LEAD.search(lead):
                    continue
            elif role.start() >= cue.end():
                # A recipient of a notice of breach is not necessarily the
                # party identified in "a breach of section 4 by the Supplier".
                by = _ROLE_BY.fullmatch(text, cue.end(), role.start())
                if not by:
                    continue
                if by["delegate"] or _ROLE_AGENT.match(text, role.end()):
                    return trigger, UNKNOWN
                if not _AFTER_ROLE.match(text, role.end()):
                    continue
            else:
                continue
            who = self.subject(role.span())
            if who.role:
                return (min(trigger[0], role.start()), max(trigger[1], role.end())), who
        return None

    def failure_owner(self, trigger: Range, *, at: int | None = None) -> tuple[Range, Who] | None:
        """Read "Pike's breach", including a possessive outside a tagged trigger.

        An unidentified owner still blocks guessing another party. In
        "Pike's agent's breach" the agent is the one in breach.
        """
        at = trigger[0] if at is None else at
        if self._role and (role := self._failure_role(trigger, at)):
            return role
        if not _NOMINAL_FAULT.match(self._text, at):
            return None
        mark = _POSSESSIVE.search(self._text, max(0, at - 80), at)
        if not mark:
            return None
        end = mark.start()
        if _GENERIC_OWNER.search(self._text, max(0, end - 40), end):
            return None
        names = self._inside(max(0, end - 160), end)
        if not names or names[-1][1] != end:
            return trigger, UNKNOWN
        start, _, owners = names[-1]
        if not owners:
            return trigger, _AMBIGUOUS
        # "Pike or Lark's breach" and "Pike's or Lark's breach".
        either = False
        if join := _JOINED_OWNER.search(self._text, max(0, start - 24), start):
            prior = self._inside(max(0, join.start() - 160), join.start())
            if prior and prior[-1][1] == join.start() and prior[-1][2]:
                start = prior[-1][0]
                owners = tuple(dict.fromkeys((*prior[-1][2], *owners)))
                either = join[1].lower() == "or"
        return (min(start, trigger[0]), trigger[1]), Who(owners, "named", 0.9, alternatives=either)

    def _inside(self, start: int, end: int) -> list[tuple[int, int, tuple[str, ...]]]:
        """Keep unresolved mentions so the next person named cannot take their place."""
        out: list[tuple[int, int, tuple[str, ...]]] = []
        for k in range(bisect_left(self._mentions, (start,)), len(self._mentions)):
            s, e, owners = self._mentions[k]
            if s >= end:
                break
            # The bearer can end at “tenant” inside “tenant(s)”. Keep it only
            # if the shorter spelling independently names the very same party.
            if (
                len(owners) == 1
                and e > end
                and not self._text[end].isalnum()
                and self._text[end] != "_"
                and self.lookup(self._text[s:end]) == owners[0]
            ):
                e = end
            if e < end and (title := _OFFICE_HOLDER.match(self._text, e, end)):
                # “The ABX project manager” names an individual. Require
                # the complete title, even when ABX is a known employer.
                # Keep the slot when unresolved so a later payee cannot
                # take the manager's place as subject of a condition.
                e = title.end()
                holder = self.lookup(self._text[s:e])
                owners = (holder,) if holder else ()
            if e <= end and not self._possessive(e, end) and not self._part(e, end):
                if len(owners) > 1 and _SUBSET.search(self._text, max(start, s - 80), s):
                    owners = ()  # "one of the Vendors" does not identify a member
                if out and s < out[-1][1]:  # keep the longer of two overlapping mentions
                    if e - s > out[-1][1] - out[-1][0]:
                        out[-1] = (s, e, owners)
                    continue
                out.append((s, e, owners))
        return out

    def _part(self, position: int, end: int) -> bool:
        """Whether a name is only the first word of the name of a thing."""
        return bool(_COMPOUND.match(self._text, position, end))

    def _possessive(self, position: int, end: int) -> bool:
        if re.search(
            r"\b(?:our|your|my|their)$", self._text[max(0, position - 6) : position], re.I
        ):
            return True
        return self._text[position : min(position + 2, end)] in {"'s", "\u2019s", "' ", "\u2019 "}

    def _alternatives(self, mentions: Sequence[tuple[int, int, tuple[str, ...]]]) -> bool:
        """Read 'either A or B' even when the bearer span starts at A."""
        if len(mentions) != 2:
            return False
        (start, end, left), (second, _, right) = mentions
        if len(left) != 1 or len(right) != 1 or left == right:
            return False
        pair = _EITHER.search(self._text, max(0, start - 40), start)
        join = _OR.fullmatch(self._text, end, second)
        if not pair or not join:
            return False
        return (pair[1].lower(), join[1].lower()) in {("either", "or"), ("neither", "nor")}

    def role_condition(self, role: str) -> Range | None:
        """Return the passage that states when a party acts in this capacity."""
        return self._turns.get(role.casefold())

    def resolve(self, where: Range | None, before: Sequence[Range | Who] = ()) -> Who:
        """Who a bearer means.

        ``before`` lists places to look for the person "it" stands for, nearest first.
        """
        if where is None:
            return UNKNOWN
        text = self._text[where[0] : where[1]]
        if self._speakers and self._speakers.refers(self._text, where) and not self._inside(*where):
            return self._speakers.who
        if self._group and (group := self._group.fullmatch(text.rstrip())):
            return self.collective(group[1])
        if first := _first_parties(text, self._contracting):
            return Who(first, "listed_order", 0.8)
        if other := _OTHER.search(text):
            return self.other_than(before, singular=not other[0].rstrip().lower().endswith("s"))
        if re.fullmatch(r"\s*(?:we\s+both|both\s+of\s+us)\s*", text, re.I):
            speaker, reader = self.lookup("we"), self.lookup("you")
            if speaker and reader and speaker != reader:
                return Who((speaker, reader), "both", 0.85)
            return UNKNOWN
        mentions = self._inside(*where)
        named = tuple(dict.fromkeys(p for _, _, owners in mentions for p in owners))
        if named:
            pair = self._alternatives(mentions)
            return Who(named, "named", 0.98, alternatives=pair)
        if mentions:
            return _AMBIGUOUS
        if self._reserved.search(text):
            return _AMBIGUOUS  # "one of the East Parties" does not mean every party.
        if self._role and (role := self._role.search(text)):
            return Who(self._signers.members, "role", 0.8, role[0].lower())
        if _OF_THEM.search(text):
            for place in before:
                if not isinstance(place, Who):
                    them = tuple(dict.fromkeys(p for _, _, p in self.named_in(*place)))
                    if len(them) > 1:
                        return Who(them, "of_them", 0.85)
            return Who(self._signers.members, "every_party", 0.7)
        if _PRONOUN.search(text) and not _ALL.search(text.replace("such", "")):
            if _IMPERSONAL.match(self._text, where[0]):
                return UNKNOWN
            return self._antecedent(before)
        owner = _OWNER.search(text)
        if owner and self._shared and self._shared.search(text, owner.end()):
            return Who(
                self._signers.members, "every_party", 0.5
            )  # whichever party the asset belongs to
        if _ALL.search(text) or re.fullmatch(r"\s*part(?:y|ies)\s*", text, re.I):
            return Who(self._signers.members, "every_party", 0.9)
        return UNKNOWN

    def subject(self, where: Range) -> Who:
        """Return the first party named, as in "If the Supplier fails to pay the Client"."""
        text = self._text[where[0] : where[1]]
        hits: list[tuple[int, Who]] = []
        named = self._inside(*where)
        if (
            self._group
            and (group := self._group.match(text))
            and not _COMPOUND.match(text, group.end())
            and not _OFFICE_HOLDER.match(text, group.end())
        ):
            return self.collective(group[1])
        if named:
            first = named[0]
            offset = first[0] - where[0]
            parties = first[2]
            if parties and len(named) > 1 and named[1][2]:
                between = self._text[first[1] : named[1][0]]
                if re.fullmatch(r"\s*(?:,|and|or|nor|and/or)?\s*(?:the\s+)?", between, re.I):
                    parties = tuple(dict.fromkeys((*parties, *named[1][2])))
            pair = len(parties) == 2 and self._alternatives(named[:2])
            who = Who(parties, "named", 0.9, alternatives=pair) if parties else _AMBIGUOUS
            hits.append((offset, who))
            # "A Party" is still generic even if someone uses the label
            # "Party". A full name like "the Receiving Party" takes priority.
            end = first[1] - where[0]
            generic = text[offset:end].casefold() in {"party", "parties"}
            text = text[: end if generic else offset]
        if partial := self._reserved.search(text):
            hits.append((partial.start(), _AMBIGUOUS))
            text = text[: partial.start()]
        role = self._role.search(text) if self._role else None
        if role:
            hits.append((role.start(), Who(self._signers.members, "role", 0.8, role[0].lower())))
        every = _ALL.search(text)
        if every and not (role and every.start() <= role.start() < every.end()):
            hits.append((every.start(), Who(self._signers.members, "every_party", 0.8)))
        return min(hits, key=lambda h: h[0])[1] if hits else UNKNOWN

    def doer(self, where: Range) -> Who:
        """Who acts in "may be terminated by the Buyer". Nobody if a party does not follow "by"."""
        match = _DONE_BY.search(self._text, *where)
        if not match:
            return UNKNOWN
        # A party can approve the currency or the form without having to
        # issue the document. Keep the agent of that modifier out of the duty.
        relatives = _RELATIVE_PASSIVE.finditer(
            self._text, max(where[0], match.start() - 64), match.end()
        )
        if any(m.end() > match.start() for m in relatives) or _MODIFIED_NOUN.search(
            self._text, *match.span()
        ):
            return UNKNOWN
        start = match.end()
        who = self.subject((start, min(where[1], start + 100)))
        lead = re.compile(r"(?:the\s+|either\s+|both\s+|each\s+|any\s+)?", re.I).match(
            self._text, start, where[1]
        )
        named = self.named_in(start, where[1])
        direct = lead is not None and bool(named) and named[0][0] <= lead.end()
        if who.generic and (every := _ALL.match(self._text, start, where[1])):
            end = every.end()
        elif (
            who.rule == "collective"
            and self._group
            and (group := self._group.match(self._text, start, where[1]))
        ):
            end = group.end()
        elif direct and who.parties:
            actors = named[: len(who.parties)]
            if tuple(p for _, _, p in actors) != who.parties:
                return UNKNOWN
            end = actors[-1][1]
        else:
            return UNKNOWN
        rule = who.rule if who.generic else "done_by"
        return Who(who.parties, rule, 0.85, who.role, evidence=((match.start(), end),))

    def _confirmed_name(self, name: str, where: Range) -> str | None:
        """Require one complete party name and one matching mention."""
        key = _bare(name).casefold()
        if key in _GENERIC or not (party := self._names.get(key)):
            return None
        return party if [ids for _, _, ids in self._inside(*where)] == [(party,)] else None

    def counted_subjects(self, facts: Facts) -> dict[str, Who]:
        """Resolve 'the two Councils' when both lists name the same two Councils."""
        parties = sorted(self._contracting, key=lambda p: p.start)
        if len(parties) < 2 or not (first := _BODY_NAME.match(_bare(parties[0].name).casefold())):
            return {}
        members: list[Party] = []
        for party in parties:
            name = _BODY_NAME.match(_bare(party.name).casefold())
            if not name or name["body"] != first["body"]:
                continue
            if name["title"] != first["title"] or self.lookup(party.name) != party.id:
                return {}
            members.append(party)
        count = next((word for word, size in _COUNT.items() if size == len(members)), None)
        if not count or members != parties[: len(members)]:
            return {}
        if any(p.id not in self._signers.members for p in members):
            return {}
        body = first["body"]
        plural = body[:-1] + "ies" if re.search(r"[^aeiou]y$", body) else body + "s"
        label = f"{count} {plural}"
        if any(_bare(t.term).casefold() in (label, plural) for t in facts.terms):
            return {}
        declarations = _repeated_opening(facts, members)
        if not declarations:
            return {}
        end = _first_attachment(facts)
        references = {f"the {label}", f"each of the {label}", f"and each of the {label}"}
        out: dict[str, Who] = {}
        for norm in facts.norms:
            if not norm.bearer or not declarations[1][1] <= norm.bearer[0] < norm.bearer[1] <= end:
                continue
            a, b = norm.bearer
            words = " ".join(facts.text[a:b].split()).casefold()
            if (
                words in references
                and _direct_statement(facts.text, a)
                and not _SUBSET.search(facts.text, max(0, a - 48), a)
                and facts.text[b : b + 1] not in ("'", "\u2019")
                and not _COMPOUND.match(facts.text, b)
            ):
                evidence = (norm.bearer, *declarations)
                out[norm.id] = Who(tuple(p.id for p in members), "counted", 0.85, evidence=evidence)
        return out

    def named_voice(self, facts: Facts) -> dict[str, Who]:
        """Limit 'we (the Full Name) will' to direct instructions in the same clause."""
        text = self._text
        mark = _NAMED_VOICE.search(text)
        if not mark or self._speakers or not _direct_statement(text, mark.start()):
            return {}
        pronouns = {"we", "us", "our", "ours"}
        if (
            pronouns.intersection(self._names)
            or any(
                _bare(t.term).casefold() in pronouns and t.range != mark.span("subject")
                for t in facts.terms
            )
            or any(
                _bare(alias).casefold() in pronouns for p in facts.parties for alias in p.aliases
            )
            or not _VOICE_START.search(text, max(0, mark.start() - 80), mark.start())
            or _COMPETING_VOICE.search(text, 0, mark.start())
            or _COMPETING_VOICE.search(text, mark.end())
        ):
            return {}
        name = mark["name"]
        actor = self._confirmed_name(name, mark.span("name"))
        if not actor or actor not in self._signers.members or len(name.split()) < 2:
            return {}
        party = next(p for p in self._contracting if p.id == actor)
        if (
            party.end > mark.start()
            or _bare(party.name).casefold() != _bare(name).casefold()
            or mark.span("name") not in party.mentions
            or any(
                _bare(text[a:b]).casefold() in pronouns
                for other in facts.parties
                if other.id != actor
                for a, b in other.mentions
            )
        ):
            return {}
        # Without a containing clause only the declaration itself is local.
        end = min(
            (c.end for c in facts.clauses if c.start <= mark.start() < mark.end() <= c.end),
            default=mark.end(),
        )
        end = min((c.start for c in facts.clauses if mark.end() <= c.start < end), default=end)
        out: dict[str, Who] = {}
        for norm in facts.norms:
            if not norm.action or norm.kind not in ("obligation", "prohibition"):
                continue
            if _PASSIVE_OPEN.match(text, *norm.action):
                continue
            evidence: tuple[Range, ...] = (mark.span("declaration"),)
            if norm.action[0] != mark.end():
                if not norm.bearer or not mark.end() <= norm.bearer[0] < norm.action[0] < end:
                    continue
                a, b = norm.bearer
                if (
                    text[a:b].casefold() != "we"
                    or not _direct_statement(text, a)
                    or not _VOICE_START.search(text, max(0, a - 80), a)
                    or not re.fullmatch(
                        r"\s+(?:shall|must|will)\s+", text[b : norm.action[0]], re.I
                    )
                ):
                    continue
                evidence = (norm.bearer, *evidence)
            out[norm.id] = Who((actor,), "named_voice", 0.9, evidence=evidence)
        return out

    def command_list(
        self, parent: Clause, items: list[tuple[Clause, list[Norm]]]
    ) -> dict[str, Who]:
        """Carry a named actor across an explicit 'X shall: 1.1 inspect ... 1.2 supply ...'."""
        if len(items) < 2:
            return {}
        start, end = parent.start, items[0][0].start
        if not 0 < end - start <= 600 or items[-1][0].end > parent.end:
            return {}
        match = _COMMANDS.fullmatch(self._text, start, end)
        if not match or match["number"] != parent.label:
            return {}
        if match["earlier"] and _OTHER_CLAUSE.search(match["earlier"]):
            return {}
        if not (party := self._confirmed_name(match["holder"], match.span("holder"))):
            return {}
        actor = Who(
            (party,), "numbered_list", 0.85, evidence=(match.span("holder"), match.span("modal"))
        )
        found: dict[str, Who] = {}
        for number, (clause, norms) in enumerate(items, 1):
            if clause.heading or clause.label != f"{parent.label}.{number}":
                return {}
            commands = _instructions(self._text, clause, norms, (start, end))
            if not commands:
                return {}  # A new subject or a gap breaks the chain.
            found.update(dict.fromkeys(commands, actor))
        return found

    def _active_subject(self, norm: Norm) -> Who:
        """Recover an omitted subject only from a complete, active 'X shall act'."""
        if not norm.action or norm.kind not in ("obligation", "prohibition"):
            return UNKNOWN
        end = norm.action[0]
        if end <= norm.start or _PASSIVE_OPEN.match(self._text, *norm.action):
            return UNKNOWN
        # A tagged condition can precede the subject, as can a separate heading.
        start = max(
            (b for a, b in (*norm.conditions, *norm.exceptions) if norm.start == a < b < end),
            default=norm.start,
        )
        if start > norm.start:
            if self._text[start] == ",":
                start += 1
            elif self._text[start - 1] != ",":
                return UNKNOWN
        if end - start > 400:
            return UNKNOWN
        match = _ACTIVE_SUBJECT.search(self._text[start:end])
        if not match:
            return UNKNOWN
        name = match["name"]
        form = re.fullmatch(r"\((?:insert\s+)?(.+\s+name)\)", name, re.I)
        holder = start + match.start("name"), start + match.end("name")
        if not (party := self._confirmed_name(form[1] if form else name, holder)):
            return UNKNOWN
        return Who((party,), "active_subject", 0.9, evidence=(holder,))

    def _responsible(self, norm: Norm) -> Who:
        """Read an explicit assignment of responsibility immediately before the action."""
        if norm.kind != "obligation" or not norm.action:
            return UNKNOWN
        start = (norm.bearer or norm.range)[0]
        end = norm.action[0]
        # The extracted words can start at "is" or just at the possessive.
        match = _DUTY_OF.search(self._text, max(0, start - 24, end - 220), end)
        if not match and norm.bearer:
            match = _DUTY_SUBJECT.fullmatch(self._text, start, end)
        if not match:
            return UNKNOWN
        group = "owner" if match["owner"] else "holder"
        name = match[group]
        # Require the whole name. The Supplier's manager is a different person.
        if _bare(name).casefold() in _GENERIC or not (party := self.lookup(name)):
            return _AMBIGUOUS  # The introductory "it" cannot refer to the previous actor.
        return Who((party,), "responsibility", 0.9, evidence=(match.span(group),))

    def bearer(self, norm: Norm, before: Sequence[Range | Who], local: Who = UNKNOWN) -> Who:
        """Prefer the doer of a forbidden act over the person protected from it."""
        if norm.kind == "prohibition" and norm.bearer:
            tail = norm.bearer[1], (norm.action or norm.range)[1]
            protected = _PROTECTED.match(self._text, *tail)
            if protected and (not norm.action or norm.action[0] <= protected.start("act")):
                return self.doer(tail)
        who = self.resolve(norm.bearer, before)
        if who is UNKNOWN and local.parties:
            return local
        if who.rule in ("unknown", "pronoun"):
            if not norm.bearer and (subject := self._active_subject(norm)).parties:
                return subject
            if self._addressee and (reader := self._addressee.duty(self._text, norm)).parties:
                return reader
            assigned = self._responsible(norm)
            if assigned is not UNKNOWN:
                return assigned
        return who if who.parties else self.doer(norm.action or norm.range)

    def _antecedent(self, before: Sequence[Range | Who]) -> Who:
        for place in before:
            who = place if isinstance(place, Who) else self.subject(place)
            if who is _AMBIGUOUS:
                return _AMBIGUOUS
            if who.parties:
                rule = who.rule if who.generic else "pronoun"
                return replace(
                    who, rule=rule, confidence=round(who.confidence * 0.85, 3), evidence=()
                )
        return UNKNOWN

    def _whole_side(self, place: Range | Who, who: Who) -> bool:
        """Check that the condition actually starts with the complete named side."""
        if who.alternatives:
            return False
        if isinstance(place, Who):
            return True
        start, stop = place
        if self._group and (group := self._group.match(self._text, start, stop)):
            end = group.end()
        else:
            mentions = self._inside(*place)
            if not mentions or not _SIDE_OPEN.fullmatch(self._text, start, mentions[0][0]):
                return False
            _, end, owners = mentions[0]
            if len(mentions) > 1:
                second, finish, others = mentions[1]
                if re.fullmatch(r"\s+and\s+(?:the\s+)?", self._text[end:second], re.I):
                    end = finish
                    owners += others
            if set(owners) != set(who.parties):
                return False
        return not _SIDE_EXTRA.match(self._text, end, stop)

    def other_than(self, before: Sequence[Range | Who], *, singular: bool = False) -> Who:
        """Who "the other party" is, given places that say who the first one is."""
        members = self._signers.members
        if len(members) < 2:
            return UNKNOWN
        for place in before:
            who = place if isinstance(place, Who) else self.subject(place)
            if who is _AMBIGUOUS:
                return _AMBIGUOUS
            if not set(who.parties) <= set(members):
                return UNKNOWN
            if self._signers.joint and who.parties and not who.generic:
                if not self._whole_side(place, who):
                    return UNKNOWN
                left, right = self._signers.joint
                if set(who.parties) == set(left):
                    return Who(right, "the_other", 0.8)
                if set(who.parties) == set(right):
                    return Who(left, "the_other", 0.8)
                return UNKNOWN
            if who.alternatives and len(who.parties) < len(members):
                # The two sides can trade places. A third party cannot.
                return Who(who.parties, "the_other", 0.7, alternatives=True)
            if who.generic or who.alternatives:
                return Who(who.parties, "every_party", 0.7)
            if who.parties:
                rest = tuple(p for p in members if p not in who.parties)
                if not rest or (singular and len(rest) != 1):
                    return UNKNOWN
                return Who(rest, "the_other", 0.8 if len(rest) == 1 else 0.5)
        return UNKNOWN
