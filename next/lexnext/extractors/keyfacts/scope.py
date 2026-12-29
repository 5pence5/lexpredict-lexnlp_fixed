# SPDX-License-Identifier: MIT
"""Telling this contract from the other papers and things that it speaks of.

A bank guarantee that expires, an insurance policy that is renewed or a specimen in an
annex uses the words of a contract, and says nothing about the contract itself.
"""

from __future__ import annotations

import re
from itertools import islice
from typing import Final

from lexnext import Span

# Promises to pay or to go on paying, not promises that goods are sound
MONEY_GUARANTEE: Final = (
    r"(?:(?:bank|banker['\u2019]?s|performance|(?:advance\s+|down\s+)?payment|bid|tender|financial|"
    r"parent(?:\s+company)?|corporate|salary|wages?|pay|earnings|income|employment|job|minimum|"
    r"credit|price|rate|loan|retention|security|completion|government|state|sovereign|surety|"
    r"demand|personal)\s+guarant(?:ee|y|ie)s?)"
)
_OTHER_PAPER: Final = re.compile(
    rf"\b(?:{MONEY_GUARANTEE}|letters?\s+of\s+credit"
    r"|(?:performance|payment|surety|bid|maintenance|fidelity)\s+bonds?)\b",
    re.IGNORECASE,
)
_VERB: Final = re.compile(r"\b(?:shall|will|must|may|agrees?|is|are)\b", re.IGNORECASE)
_TOP: Final = 800


def is_about(text: str, name: str) -> bool:
    """Tell whether a title line at the top of the text has this name for the paper."""
    words = r"\s+".join(re.escape(word) for word in name.split())
    for line in re.finditer(rf"^[^\n]{{0,60}}?\b{words}\b[^\n]{{0,60}}$", text[:_TOP], re.I | re.M):
        if _VERB.search(line[0]) is None:
            return True
    return False


_ATTACHED: Final = re.compile(
    r"^[ \t]*(?P<label>(?:annex(?:ure)?|appendix|schedule|exhibit|attachment|enclosure)"
    r"[ \t]+(?:no\.?[ \t]*)?[A-Z0-9][A-Z0-9.-]{0,5})\b(?P<rest>[^\n]{0,120})$",
    re.IGNORECASE | re.MULTILINE,
)
_SPECIMEN: Final = re.compile(
    r"^[\W_]*(?:(?:standard\s+|agreed\s+)?forms?\s+of|specimen|template|pro[\s-]?forma|sample|"
    r"model\s+(?:form|agreement|contract|clauses?|letter|guarantee))\b",
    re.IGNORECASE,
)
_RUNNING: Final = re.compile(r"\b(?:shall|will|must|may|agrees?)\b", re.IGNORECASE)
_LEAST_BEFORE: Final = 0.2


def specimens(text: str) -> list[Span]:
    """Return the attached forms that a contract only shows, such as "Annex A, form of guarantee".

    The contract must cite the attachment before, so that a form that is the whole
    text, as in many public filings, still counts as the contract.
    """
    heads = [
        m
        for m in _ATTACHED.finditer(text)
        if not re.search(r"(?:\.{3,}|\s{2,}|\t)\s*\d{1,3}\s*$", m["rest"])
        and _RUNNING.search(m["rest"]) is None
    ]
    last = {_name(m["label"]): m for m in heads}
    places = sorted(last.values(), key=lambda m: m.start())
    out: list[Span] = []
    for i, m in enumerate(places):
        if m.start() < len(text) * _LEAST_BEFORE or _RUNNING.search(text, 0, m.start()) is None:
            continue
        below = [line for line in text[m.end() : m.end() + 400].splitlines() if line.strip()][:2]
        title = [m["rest"]]
        for line in below:
            if _RUNNING.search(line) or len(line) > 120:
                break
            title.append(line)
        if not any(_SPECIMEN.match(line) for line in title):
            continue
        cited = re.compile(
            r"[^\n]*\b" + r"\s+".join(map(re.escape, _name(m["label"]).split())) + r"\b", re.I
        )
        if not any(
            _RUNNING.search(text, max(0, c.start() - 300), c.end())
            for c in cited.finditer(text, 0, m.start())
        ):
            continue
        end = places[i + 1].start() if i + 1 < len(places) else len(text)
        out.append(Span(m.start(), end))
    return out


def _name(label: str) -> str:
    return " ".join(label.lower().split())


_POLICY_WORDS: Final = re.compile(
    r"\b(?:policy[\s-]?holders?|sum\s+insured|insured\s+(?:person|event|property|vehicle)|"
    r"this\s+insurance|(?:your|this)\s+(?:insurance\s+)?policy|insurance\s+conditions)\b",
    re.IGNORECASE,
)
_INSURES: Final = re.compile(
    r"\b(?:insurers?|we)\s+(?:shall|will)\s+(?:not\s+)?(?:pay|cover|indemnify|insure|provide|compensate|reimburse)\b",
    re.IGNORECASE,
)
_ENOUGH: Final = 4
# Those who sell policies or look after them are not insured by their contract
_FOR_AN_INSURER: Final = re.compile(
    r"\b(?:agen(?:cy|ts?)|producers?|brokers?|brokerage|marketing|administrat(?:ion|ive|or)|services?|reinsurance)"
    r"(?:['\u2019]s)?\s+(?:\w+\s+)?(?:agreement|contract)\b",
    re.IGNORECASE,
)


def is_insurance(text: str) -> bool:
    """Tell whether the contract is itself an insurance policy."""
    if _FOR_AN_INSURER.search(text, 0, _TOP):
        return False
    if len(list(islice(_POLICY_WORDS.finditer(text), _ENOUGH))) == _ENOUGH:
        return len(text) <= _ENOUGH * 6000 or _INSURES.search(text) is not None
    return False


_NAMED_PAPER: Final = re.compile(
    r"\b[Tt]he\s+(?P<name>(?:(?!(?:Initial|Original|Said|Present|Entire|Whole|Current|New|Parties|Master|Main|Principal|Term|Duration|Mining|Exploration|Prospecting)\b)[A-Z][\w'\u2019-]*\s+){1,3}"
    r"(?:Agreement|Contract|Lease|Licen[cs]e|Permit))\b"
)
_LOWER_PAPER: Final = re.compile(
    r"\b(?:[Tt]he|[Aa]n?|[Aa]ny|[Ee]ach)\s+(?:software|catering|service|works?|employment|insurance|supply|building|rental|cleaning|maintenance|energy|loan|consultancy|sub-?)"
    r"\s*(?:contracts?|agreements?|licen[cs]es?|leases?)\b"
)


def names_another(text: str, start: int, end: int) -> bool:
    """Tell whether the words open with a paper that is not this one: "The Catering Contract".

    A name counts as this contract's when a line at the top or a definition gives it.
    """
    stop = min(end, start + _REACH)
    if _THIS_WORD.search(text, start, stop):
        return False
    for named in (_NAMED_PAPER.search(text, start, stop), _LOWER_PAPER.search(text, start, stop)):
        if named is None:
            continue
        name = " ".join(named[0].split()[1:])
        quoted = re.escape(name).replace(r"\ ", r"\s+")
        if is_about(text, name):
            continue
        if re.search(rf"[\"\u201c'\u2018]{quoted}[\"\u201d'\u2019]", text, re.IGNORECASE):
            continue
        return True
    return False


_THIS_WORD: Final = re.compile(
    r"\b(?:this\s+(?:[\w-]+\s+){0,3}?(?:agreement|contract|lease|licen[cs]e|deed|amendment|addendum|memorandum|mou|supplement)|here(?:of|under|in))\b",
    re.IGNORECASE,
)
_THIS_PAPER: Final = re.compile(
    r"\b(?:this|the)\s+(?:[\w-]+\s+){0,3}?(?:agreement|contract|lease|licen[cs]e|deed|plan|mou|"
    r"memorandum|arrangement)\b",
    re.IGNORECASE,
)
_REACH: Final = 140


def speaks_of_another(text: str, start: int, end: int) -> bool:
    """Tell whether a sentence opens with another paper: "The bank guarantee shall expire"."""
    stop = min(end, start + _REACH)
    named = _OTHER_PAPER.search(text, start, stop)
    return (
        named is not None
        and _THIS_PAPER.search(text, start, named.start()) is None
        and not is_about(text, named[0])
    )
