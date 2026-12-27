# SPDX-License-Identifier: MIT
"""Everyday words for the things contracts say, as groups of rough synonyms.

Written for this package. Each line is one idea; a question that uses one word of
a line can find a duty that uses another.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Set
from typing import Final

from . import payment_questions, signature_questions
from .words import content, stem

_GROUPS: Final = """
bill invoice
price charge fee cost rate
end terminate terminates finish cancel quit expire exit walk leave
late slow slip delay overdue miss
confidential secret leak disclose divulge private confidence
cap ceiling limit most maximum exceed liability liable
fix repair correct mend remedy replace
bug fault defect error problem crack flaw
tell notify inform notice hear acknowledge alert
hand transfer assign novate
subcontract delegate outsource
insurance cover policy insured
install deploy setup
increase raise rise up uplift higher
refund reimburse credit money compensate
deliver ship delivery send supply arrive
inspect check test examine audit review
keep retain hold store
record log document file
use access
copy duplicate
report statement account update
lose loss damage harm
buy purchase order
sell resell
stop suspend halt pause
poach hire solicit recruit employ
announce publicity press public
destroy delete erase shred
borrow loan lend advance draw
rent lease premises building
tenant occupier
landlord owner
certificate cert
interest
staff personnel people team employee worker
penalty damages fine punish
work job task service
start begin commence
claim demand
allow permit let
stay remain
promise warrant guarantee warranty
visit enter attend
data information
breach break violate
logins login account credential
divide split share allocate apportion
defence defense defend
licence license licensing licences
end termination terminate expiry expiration ending cease
undertake perform carry
meet bear cover cost
modify modification alter alteration change amend
sign execute signed
permission consent approval authorisation authorization
dispute challenge disagree contest question wrong
"""


# These forms fall through the short-stem rule (e.g. "filed" would leave
# only "fil") or lose different endings. Use them to look for passages only.
# Linking a duty to a remedy needs stronger evidence. "Fixed" may describe
# a price, "rating" a score, and "using" often just introduces the means.
_INFLECTIONS: Final = """
annual annually yearly
apply applying
body bodies
box boxes
buy buying
carry carrying
cite cited citing
comply complying
copy copies
cure cured curing
deliver delivered
deny denies
duty duties
early earlier earliest
exceed exceeded
file filed filing
fix fixes fixing
give giving
hire hired hiring
identify identifying
indemnify indemnifying
justify justifying
levy levies
lose losing
make making
modify modifying
move moved moving
name named naming
notify notifying
qualify qualifying
rely relies
reply replying
satisfy satisfying
save saved saving
specify specifying
supply supplying
take taking
tax taxes taxed taxing
transfer transferred
use used
vary varies
verify verifying
vote voted voting
wire wired wiring
withdraw withdrew withdrawn
"""


def _build(lines: str) -> dict[str, frozenset[str]]:
    groups: dict[str, set[str]] = defaultdict(set)
    for line in lines.strip().splitlines():
        ideas = {stem(word) for word in line.split()}
        for idea in ideas:
            groups[idea] |= ideas - {idea}
    return {k: frozenset(v) for k, v in groups.items()}


# A bill can help locate a related remedy. Merely issuing a bill cannot
# establish payment when looking for the action that a party must perform.
NEAR: Final = _build(_GROUPS + "pay settle bill invoice sum payment\nreturn back give\n")
SYNONYMS: Final = _build(_GROUPS + "pay payment\nask request\n")
FORMS: Final = _build(_INFLECTIONS)
RELATED: Final = SYNONYMS | {
    word: forms | SYNONYMS.get(word, frozenset()) for word, forms in FORMS.items()
}

# Read the expression before dropping small words like "give", "back" and
# "up". A duty to give notice says nothing about returning property.
_BACK: Final = re.compile(
    r"\b(?:giv(?:e[sn]?|ing)|gave|hand(?:s|ed|ing)?|bring(?:s|ing)?|brought|send(?:s|ing)?|sent)"
    r"((?:\s+(?!(?:and|or|but|if|when|to|by|from|for|back|days?|weeks?|months?|years?)\b)"
    r"[\w'\u2019-]+){0,5}?)\s+back\b(?![\s-]+(?:up|pay|orders?)\b)"
    r"|\b(?:comes?|came|coming)\s+back\b(?!\s+(?:with|on)\b)",
    re.I,
)
_PRICE: Final = r"(?:prices?|fees?|costs?|rent|rates?|charges?|premiums?|tariffs?|royalties)"
_MONEY: Final = re.compile(rf"\b{_PRICE}\b", re.I)
_DIRECTION: Final = re.compile(
    rf"\b({_PRICE})\s+(?:(?:can|may|might|could|will|would|is|are|have|has|ever|still|to)\s+){{0,3}}"
    r"(?:go(?:es|ing|ne)?|went)\s+(up|down)\b",
    re.I,
)
_PUT_UP: Final = re.compile(
    rf"\bput(?:s|ting)?\s+(?:((?:\w+\s+){{0,3}}{_PRICE})\s+up|up\s+((?:\w+\s+){{0,3}}{_PRICE}))\b",
    re.I,
)
_REPAIR: Final = re.compile(
    r"\b(?:bug|defect|fault|error|issue|problem|leak|crack|machine|device|vehicle|damage|equipment)s?\b",
    re.I,
)
_FIXED: Final = re.compile(
    r"\bfixed\b(?=\s*(?:$|[?.!,;]|(?:by|within|before|after|in|on|under|and|or)\b))", re.I
)

# Match attendance at an event, not turning up the volume or a value
# showing up in a report. Use the same expression when indexing a duty.
_ATTEND: Final = re.compile(
    r"\b(?:turn(?:s|ed|ing)?|show(?:s|ed|n|ing)?)\s+up\s+(?:for|at|to)\s+"
    r"(?=(?:(?:an?|the|any|our|their|its|all|each|every|this|that|next|first|"
    r"annual|monthly|weekly|scheduled|emergency)\s+){0,3}"
    r"(?:meetings?|hearings?|appointments?|interviews?|inspections?|sessions?|"
    r"call[- ]?outs?|emergenc(?:y|ies)(?=\s*(?:$|[.,?;!]|(?:in|at|by|within|and|if|on)\b)))\b)",
    re.I,
)
_FREQUENCY: Final = re.compile(
    r"\b(?:each|every|once\s+(?:a|per))\s+(?:calendar\s+)?(day|week|month|quarter|year)\b(?!-)",
    re.I,
)
_HOW_OFTEN: Final = {
    "day": "daily",
    "week": "weekly",
    "month": "monthly",
    "quarter": "quarterly",
    "year": "annual",
}
# Ask about maintaining insurance. A certificate may literally have to be carried.
_INSURANCE: Final = re.compile(
    r"\bcarr(?:y|ies|ied|ying)\s+(?=(?:(?:public|general|product|professional|adequate|"
    r"commercial|liability|indemnity|health|accident|property|motor)\s+){0,4}"
    r"(?:insurance(?:\s+cover(?:age)?)?|liability\s+cover(?:age)?)\b\s*"
    r"(?:$|[.,?;!]|(?:and|or|with|of|for|at|in|until|throughout|during|against|worth)\b))",
    re.I,
)
_COVER: Final = re.compile(
    r"\b((?:what|which|how\s+much)\s+)(?:insurance|cover(?:age)?)\s+"
    r"((?:do|does|must|shall|should|is|are)\s+(?:(?!and\b|or\b)\w+\s+){0,7})carry\b"
    r"(?=\s*(?:$|[.,?;!]|(?:and|or|for|if|under)\b))",
    re.I,
)
_WITHDRAW: Final = re.compile(
    r"\b(?:gets?|got|getting)\s+out\s+of\s+"
    r"(?=(?:(?:the|a|an|this|that|these|those|our|my|its)\s+)?"
    r"(?:(talks|negotiations|discussions)|agreement|deal|contract|lease)\b)",
    re.I,
)

_BENEFIT: Final = re.compile(r"\b(?:what|which|how\s+much)\s+(?:\w+\s+){0,6}$", re.I)


def _leaving(match: re.Match[str]) -> str:
    # “What do we get out of the deal?” asks about benefits.
    if _BENEFIT.search(match.string, max(0, match.start() - 120), match.start()):
        return match[0]
    return "withdraw from " if match[1] else "terminate "


_REQUEST: Final = (
    r"(?=(?:(?:an?|the|its|that|this|our|my|their|each|every|all|any|such|these|those|"
    r"written|purchase|work|sales?|customer|\w+['\u2019]s)\s+){0,3}"
    r"(?:orders?|requests?|proposals?|applications?|offers?|[ei]nquir(?:y|ies)|"
    r"complaints?|invitations?|bids?)\b)"
)
_REPLY: Final = re.compile(
    r"\b(?:answer(?:s|ed|ing)?|repl(?:y|ies|ied|ying)\s+to|"
    r"(?:gives?|sends?|provides?)\s+(?:a\s+)?response\s+to)\s+" + _REQUEST,
    re.I,
)
_REQUEST_TERMS: Final = frozenset(
    content("order request proposal application offer enquiry inquiry complaint invitation bid")
)
_ACCEPT: Final = r"(?:accept(?:s|ed|ing)?|approv(?:es?|ed|ing))"
_REJECT: Final = r"(?:reject(?:s|ed|ing)?|declin(?:es?|ed|ing))"
_DECISION: Final = re.compile(
    rf"\b(?:{_ACCEPT}\s+or\s+{_REJECT}|{_REJECT}\s+or\s+{_ACCEPT})\s+" + _REQUEST,
    re.I,
)


_POSITIVE: Final = frozenset(content("accept approve"))
_NEGATIVE: Final = frozenset(content("reject decline"))


def _choice(words: Set[str]) -> bool:
    return not _POSITIVE.isdisjoint(words) and not _NEGATIVE.isdisjoint(words)


def asks_for_reply(topic: Set[str]) -> bool:
    """Check for a requested response and the kind of request."""
    return ("respond" in topic or _choice(topic)) and not _REQUEST_TERMS.isdisjoint(topic)


def wording(text: str, *, duty: bool = False) -> str:
    """Read everyday expressions in a working copy, keeping the original quotes intact."""
    lower = text.lower()
    if (
        duty
        and ("accept" in lower or "approv" in lower)
        and ("reject" in lower or "decl" in lower)
        and _DECISION.search(text)
    ):
        # Accepting or rejecting a request is one way to answer it. The
        # reverse need not hold, so add the word to the index only.
        text += " respond"
    if not duty and "settl" in lower:
        text = payment_questions.SETTLE.sub("pay ", text)
    if "answer" in lower or "repl" in lower or "response" in lower:
        text = _REPLY.sub("respond to ", text)
    if "up" in lower and ("turn" in lower or "how" in lower):
        text = _ATTEND.sub("attend ", text)
    if "each" in lower or "every" in lower or "once" in lower:
        text = _FREQUENCY.sub(lambda m: _HOW_OFTEN[m[1].lower()], text)
    if "carr" in lower and ("insurance" in lower or "cover" in lower):
        text = _INSURANCE.sub("maintain ", text)
        text = _COVER.sub(r"\1insurance \2maintain", text)
    if "out" in lower and ("get" in lower or "got" in lower):
        text = _WITHDRAW.sub(_leaving, text)
    if "back" in lower:
        text = _BACK.sub(r"return\1", text)
    if "up" in lower and "put" in lower:
        text = _PUT_UP.sub(r"increase \1\2", text)
    if ("up" in lower or "down" in lower) and ("go" in lower or "went" in lower):
        text = _DIRECTION.sub(
            lambda m: m[1] + (" increase" if m[2].lower() == "up" else " reduce"), text
        )
    if "fixed" in lower and _REPAIR.search(text) and not _MONEY.search(text):
        text = _FIXED.sub("fix", text)
    return text


# “Contract” and “agreement” are usually filler. After an act of
# cancellation they distinguish ending the deal from cancelling an order.
_ENDS_CONTRACT: Final = re.compile(
    r"\b(?:terminat(?:e[ds]?|ing|ion\s+of)|end(?:s|ed|ing)?|cancel(?:s|l?ed|l?ing|lation\s+of)?)"
    r"\s+(?:(?:the|this|that|an?|its|our|their|any)\s+)?(?:contract|agreement|deal)\b"
    r"(?=\s*(?:$|[.,;!?]|(?:at|on|by|for|from|in|as|before|after|when|unless|if|"
    r"and|or|early|earlier|without|with|upon|immediately|following|once|whenever|"
    r"must|shall|will|may|is|can)\b))"
    r"|\b(?:contract|agreement|deal)\s+(?:(?:can|may|must|shall|will|could|is|be|been|"
    r"being|also|only|not|immediately|automatically)\s+){0,4}(?:terminated|ended|cancell?ed)\b",
    re.I,
)


def ends_contract(text: str) -> bool:
    """Look for termination with the contract itself as its object."""
    lower = text.lower()
    # The short prefix also admits an i with a dot or a dotless i in
    # "terminate". Both are accepted by the case-insensitive expression.
    if "term" not in lower and "cancel" not in lower and "end" not in lower:
        return False
    if "contract" not in lower and "agreement" not in lower and "deal" not in lower:
        return False
    return bool(_ENDS_CONTRACT.search(text))


_MONEY_WORDS: Final = frozenset(content("pay payment payable settle bill invoice"))


def subject(text: str) -> set[str]:
    """Words to index for a question, independent of the graph builder's word list."""
    plain = wording(text, duty=True)
    words = content(plain)
    signature_questions.qualify(plain, words)
    if ends_contract(plain):
        words.add("contract")
    if not words.isdisjoint(_MONEY_WORDS) and payment_questions.pays(plain):
        words.update(("pay", "payment"))
    return words


def matching_positions(by_word: Mapping[str, list[int]], topic: Set[str]) -> list[int]:
    """Which passages or duties mention a topic word or an alternative, in source order."""
    found: set[int] = set()
    for word in topic:
        found.update(by_word.get(word, ()))
        for near in RELATED.get(word, ()):
            found.update(by_word.get(near, ()))
    return sorted(found)


_END_ACTIONS: Final = frozenset(content("end terminate cancel"))
_EXIT_TERMS: Final = frozenset(
    content("early earlier notice warning fault cause reason convenience discretion immediately")
)


# Returning a deposit can mean a refund. Require a shared object before
# using verbs with similar meanings in that context.
_COMMANDS: Final = (
    (content("return refund reimburse"), content("deposit money funds fee payment balance")),
    (content("file submit"), content("report statement")),
    (content("submit send deliver provide furnish"), content("report statement")),
    (content("send give issue deliver provide serve"), content("notice")),
    (content("keep maintain carry"), content("insurance coverage")),
)


# A postmodifier describes the object. “Motors supplied by Pike” are
# motors, whereas “motor specifications supplied by Pike” are specifications.
_OBJECT_END: Final = (
    r"(?:after|before|by|within|from|for|upon|of|to|about|in|at|under|on|with|against|"
    r"if|unless|when|following|as|without|which|that|where)"
)
_MODIFIER: Final = (
    rf"(?:{_OBJECT_END}|every|each|alone|immediately|promptly|daily|weekly|monthly|"
    rf"quarterly|annually|yearly|no\s+(?:later|more|less|earlier)|"
    rf"(?:[a-z]{{4,}}ed|used|held|kept|made|named)\s+{_OBJECT_END}|costing\s+(?:more|less))"
)
_ACTIVE_ITEM: Final = re.compile(
    r"^\W*(?:(?:shall|must|will|also|first|then|again|fully|[a-z]{5,}ly|"
    r"as\s+soon\s+as\s+(?:possible|practicable)|on\s+(?:request|demand))\s+){0,3}"
    r"(?P<verb>[^\W\d_]+)\s+(?:(?:an?\s+)?cop(?:y|ies)\s+of\s+)?"
    rf"(?:(?!{_OBJECT_END}\b|and\b|or\b)[\w-]+\s+){{0,6}}?"
    rf"(?P<item>[\w-]+)(?=\s*(?:$|[.,;?!])|\s+{_MODIFIER}\b)",
    re.I,
)


def matches_command(text: str, verb: str, item: frozenset[str]) -> bool:
    """Check an explicit act and single object, keeping their positions distinct.

    In “archive the report file”, neither filing nor sending a report is
    required. A duty to inspect an invoice for motors concerns the invoice.
    """
    head = _ACTIVE_ITEM.match(wording(text, duty=True))
    if not head or head["verb"].lower() == "be" or "contract" in item:
        return mentions_act(subject(text), verb, item)
    requested, stated = stem(verb), stem(head["verb"])
    noun = content(head["item"])
    return (
        (requested == stated or stated in RELATED.get(requested, ()))
        and any(w in noun or not noun.isdisjoint(RELATED.get(w, ())) for w in item)
    ) or any(
        requested in verbs and stated in verbs and bool(noun & item & objects)
        for verbs, objects in _COMMANDS
    )


def mentions_act(words: Set[str], verb: str, topic: frozenset[str]) -> bool:
    """Require the act and, where given, evidence for what it concerns."""
    action = stem(verb)
    evidence = words & {action, *RELATED.get(action, ())}
    if not evidence:
        return False
    # “Store the records” and “store the tools” are distinct permissions.
    other = topic - {action}
    if action == "respond" and asks_for_reply(topic):
        return not words.isdisjoint(topic & _REQUEST_TERMS) and (
            not _choice(topic) or _choice(words)
        )
    if action in _END_ACTIONS:
        if "contract" in topic and "contract" not in words:
            return False
        # Notice alone cannot answer “Can Pike cancel an order without notice?”
        other = other - _EXIT_TERMS or other
    # "Review" can paraphrase "audit", but one verb cannot also
    # supply the missing object in "Can we review the audit?".
    if len(evidence) == 1:
        words = words - evidence
    return not other or any(w in words or not words.isdisjoint(RELATED.get(w, ())) for w in other)


def widen(words: set[str]) -> dict[str, frozenset[str]]:
    """Each word with the words that can stand in for it."""
    return {w: NEAR.get(w, frozenset()) for w in words}


__all__ = [
    "FORMS",
    "NEAR",
    "RELATED",
    "SYNONYMS",
    "asks_for_reply",
    "content",
    "ends_contract",
    "matching_positions",
    "mentions_act",
    "subject",
    "widen",
    "wording",
]
