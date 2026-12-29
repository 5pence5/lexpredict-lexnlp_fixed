"""Sorting events into types, and deadlines into roles."""

from __future__ import annotations

import re
from typing import Final, Literal

type EventType = Literal[
    "receipt", "notice", "delivery", "signature", "effective_date", "termination", "expiry",
    "breach", "invoice", "period_end", "closing", "approval", "request", "payment", "filing",
    "award", "date", "earlier_reference", "choice", "period", "other",
]  # fmt: skip
type Role = Literal["performance", "notice", "cure", "survival", "lookback", "payment"]

_CHOICE: Final = re.compile(
    r"(?:the\s+)?(?:date\s+(?:that|which)\s+is\s+)?(?:the\s+)?(?:earlier|earliest|later|latest|latter|first|sooner|soonest)"
    r"(?:\s+to\s+occur)?\s+(?:of|between)\b",
    re.IGNORECASE,
)
_OPTIONS: Final = re.compile(r"\b(?:and|or)\b", re.IGNORECASE)
_LAST: Final = re.compile(r"(?:the\s+)?last\s+(?:to\s+occur\s+)?(?:of|between)\b", re.IGNORECASE)
_ORDER: Final = (
    r"which(?:ever)?\s+(?:is|occurs|comes|happens)\s+(?:the\s+)?"
    r"(?P<order>later|earlier|first|last|sooner|soonest|latest|earliest)\b"
)
_TAIL: Final = re.compile(
    r"(?:,\s*|\s+)(?:(?P<bracket>\()\s*)?" + _ORDER + r"(?(bracket)\s*\))", re.IGNORECASE
)
_FINAL_ORDER: Final = re.compile(r"\b" + _ORDER + r"\)?$", re.IGNORECASE)


def choice_end(text: str, start: int, end: int, stop: int) -> int:
    """Keep the words that decide between two events in the event span."""
    # "after X or Y, whichever comes first" qualifies the event. In
    # "5 days after X or 10 days after Y, whichever comes first" it does not.
    if not _OPTIONS.search(text, start, end):
        return end
    while end > start and text[end - 1].isspace():
        end -= 1
    tail = _TAIL.match(text, end, stop)
    return tail.end() if tail else end


def choice_name(words: str) -> tuple[str, str]:
    """Keep the order when comparing two ways to name the same event."""
    match = _FINAL_ORDER.search(words)
    if match is None:
        return words, ""
    order = "last" if match["order"].lower() in ("last", "later", "latest") else "first"
    return words[: match.start()].rstrip(" ,("), order


# "receipt of the answer, or, if there was no answer, the date of the meeting"
OR_IF: Final = re.compile(
    r"\s*,?\s+or\s*,?\s+(?:if|where|when)\s+[^,;.\n]{1,80},\s+(?:(?:of|from|after)\s+)?"
    r"(?=(?:the\s+)?(?:date|day|receipt|delivery|end|expiry|expiration)\b)",
    re.IGNORECASE,
)
_REFERENCE: Final = re.compile(
    r"(?:thereafter|hereafter|afterwards?|thereof|thereto|there\s+after|(?:such|that|said)\s+\w+)$",
    re.IGNORECASE,
)
_PERIOD_END: Final = re.compile(
    r"\b(?:end|close|last\s+day|first\s+day|beginning|start|expiration|conclusion)\s+of\s+(?:\w+\s+){0,3}?"
    r"(?:(?:calendar|fiscal|contract)\s+)?(?:day|week|month|quarter|year|period)\b",
    re.IGNORECASE,
)
_BEFORE_NOUN: Final = r"(?:(?!under\b|for\b|in\b|by\b|and\b|or\b)[\w'\u2019-]+\s+){0,4}?"
_DEAL: Final = (
    r"sales?|purchases?|transactions?|mergers?|acquisitions?|transfers?|deal|offering|ipo|"
    r"agreement|deed|amalgamation|arrangement|conveyance|assignment|subscription|financing|"
    r"disposals?|takeover|contribution|separation|spin-off|reorgani[sz]ation|combination"
)
_WORK: Final = (
    r"works?|repairs?|projects?|services?|tasks?|programmes?|programs?|plans?|activit(?:y|ies)|"
    r"construction|duties|functions|operations?|measures?|assignments?|campaigns?|judge?ments?|"
    r"instructions?|trades?|budgets?"
)
# The word that comes first in the text decides: "receipt of notice of breach" is a receipt.
_WORDS: Final[tuple[tuple[EventType, str], ...]] = (
    # "completion of the works" is no closing, and "execution of the repairs" no signature
    (
        "other",
        rf"(?:practical|substantial|mechanical|physical|sectional|satisfactory)\s+completion|"
        rf"complet(?:ion|ing)\s+of\s+(?!{_BEFORE_NOUN}(?:{_DEAL})\b)|"
        rf"execut(?:ion|ing)\s+of\s+(?={_BEFORE_NOUN}(?:{_WORK})\b)",
    ),
    ("receipt", r"receipt|receiv\w+"),
    (
        "effective_date",
        r"effective\s+date|commencement\s+date|date\s+hereof|date\s+of\s+this\s+\w+|start\s+date",
    ),
    ("signature", r"execut(?:ion|ed|es|ing)|sign(?:ing|ed|ature|s)"),
    ("termination", r"terminat\w+|cancel\w+"),
    ("expiry", r"expir\w+|renewal|end\s+of\s+the\s+(?:\w+\s+){0,3}term"),
    ("breach", r"breach\w*|default\w*|fail\w*|violat\w+"),
    ("invoice", r"invoic\w+|bill(?:ing)?|statement"),
    ("payment", r"pa(?:y|id|yment)\w*|due\s+date"),
    ("delivery", r"deliver\w*|ship\w*|deposit\w*|mail(?:ed|ing)|sen[td]|dispatch\w*|posted"),
    ("closing", r"closing|completion|consummation"),
    ("approval", r"approv\w+|accept\w+|consent"),
    ("award", r"award|decision|judgment|ruling|referral"),
    ("filing", r"fil(?:ing|ed)|submi\w+"),
    ("request", r"request(?!ed\s+(?:\w+\s+)?(?:date|time|day)\b)\w*|demand\w*"),
    ("notice", r"noti(?:ce|ces|fied|fies|fy|fication|fications)"),
)
_ANY: Final = re.compile(
    "|".join(rf"(?P<{name}>\b(?:{words})\b)" for name, words in _WORDS), re.IGNORECASE
)
_MONTH_DATE: Final = re.compile(
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d|\d{1,2}/\d"
)


def event_type(text: str) -> EventType:
    """Return what kind of event the words describe."""
    if (
        _CHOICE.match(text)
        or OR_IF.search(text)
        or (_OPTIONS.search(text) and (_FINAL_ORDER.search(text) or _LAST.match(text)))
    ):
        return "choice"
    if _MONTH_DATE.match(text):
        return "date"
    if _PERIOD_END.search(text[:80]):
        return "period_end"
    match = _ANY.search(text)
    if match is not None and match.lastgroup is not None:
        return match.lastgroup  # type: ignore[return-value]  # the group names are event types
    return "earlier_reference" if _REFERENCE.match(" ".join(text.split())) else "other"


_FIX: Final = r"(?:un)?(?:cur(?:e|es|ed|ing)|remed(?:y|ied|ies)|rectif\w+|correct(?:s|ed)?)"
_CURE: Final = re.compile(rf"\b{_FIX}\b", re.IGNORECASE)
_TO_CURE: Final = re.compile(
    rf"\W*(?:(?:with)?in\s+which\s+)?(?:to\s+)?(?:\w+ly\s+)?{_FIX}\b", re.IGNORECASE
)
_NOTIFY: Final = re.compile(r"\b(?:notice|notif\w+)\b", re.IGNORECASE)
_GIVES_NOTICE: Final = re.compile(
    r"\W*(?:s\s+)?(?:(?:advance|prior|written|in|the|other|party|a|or|more|days)\s+){0,5}(?:notice|notification)\b",
    re.IGNORECASE,
)
_SURVIVE: Final = re.compile(
    r"\b(?:surviv\w+|shall\s+not|will\s+not|retain|maintain|keep|preserve)\b", re.IGNORECASE
)
# What somebody does by the deadline. The act nearest to the time decides whether it is a payment:
# "send proof of such payment within 30 days" is none.
_ACT: Final = re.compile(
    r"\b(?:"
    r"(?P<pays>(?:(?:shall|will|must)\s+)?deliver\b[^.;]{0,60}?\bpurchase\s+price|"
    r"(?:re)?pay(?:s|ing)?|(?<!-)(?:re)?paid|receiv(?:e|es|ed)\s+(?:\w+\s+){0,3}payment|(?:re)?payable|(?:is|are|be|becomes?|falls?|fall)\s+(?:\w+\s+)?due|"
    r"due\s+(?:and|within|on|by|net|in)|remit(?:s|ted)?|reimburse[sd]?|refund(?:s|ed)?|(?:units?|shares|awards?|amounts?|invoices?|accounts?|fees)\b[^.;]{0,40}?\bsettled|"
    r"(?:re)?(?:payments?|imbursements?)\b[^.;]{0,60}?\b(?:made|received|due)|mak(?:e|es|ing)\b[^.;]{0,60}?\bpayments?)"
    r"|(?:shall|will|must|may|agrees?\s+to|undertakes?\s+to|is\s+to|are\s+to|required\s+to|entitled\s+to|right\s+to)\s+"
    r"(?:(?:not|also|then|only|promptly|\w+ly)\s+){0,2}(?!(?:not|also|be|have|make|(?:re)?pay|reimburse|remit|refund|\w+ly)\b)[a-z]+"
    r"|(?:is|are|be|been|was|were)\s+(?:deemed|served|given|delivered|submitted|sent|returned|completed|provided|"
    r"invoiced|issued|notified|signed|lodged|filed|terminated|exercised|raised|executed)"
    r"|(?:and|or|to)\s+(?:\w+ly\s+)?(?:deliver|provide|furnish|submit|send|supply|complete|file|return|notify|give|"
    r"commence|execute|prepare|serve|issue|sign|lodge|invoice|terminate|replace|instruct)"
    r"|occur(?:s|red|ring)?|fails?\s+to\s+(?!pay|make|remit)[a-z]+"
    r")\b",
    re.IGNORECASE,
)
# "Payment terms: 30 days", "net 30 days"
_PAYMENT_TERMS: Final = re.compile(r"\b(?:pay(?:ment|ments|able)?|net|invoices?)\b", re.IGNORECASE)
# "in the previous 30 days" measures a past period. In "deliver the goods
# 30 days before closing" the article belongs to the thing being delivered.
_LOOKS_BACK: Final = re.compile(
    r"(?:\b(?:the|any|each|such|last|previous)\s+"
    r"(?:(?:immediately|preceding|previous|prior|last|past|most|recent|full|whole|complete|"
    r"consecutive|trailing|rolling|relevant|applicable|initial|first|final)\s+){0,2}"
    r"|\b(?:period|term)\s+of\s+)[\[(]?\s*$",
    re.IGNORECASE,
)
_PRECEDING: Final = re.compile(
    r"(?:['\u2019]?s?\s*)(?:period\s+)?(?:immediately\s+)?(?:preceding|ending)\b", re.IGNORECASE
)
_THE_DATE: Final = re.compile(r"\b(?:date|day)\s+(?:that\s+is\s+|which\s+is\s+|falling\s+)?$")
_LAST_SENTENCE: Final = re.compile(r"[.;]\s+(?=[A-Z(]|$)")
_NEXT_PART: Final = re.compile(
    r"[.;]\s+(?=[A-Z(\d])|,?\s+and\s+(?=(?:the\s+)?[A-Z]\w+\s+(?:shall|will|must|may)\b)"
)


_STATES: Final = re.compile(r"(?:is|are|was|were|been)\s", re.IGNORECASE)
_NET: Final = re.compile(r"\bnet\s*$", re.IGNORECASE)
# "The report is due no later than"
_PAPERS_DUE: Final = re.compile(
    r"\b(?:reports?|plans?|statements?|forecasts?|notices?|applications?|filings?)\s+(?:(?:is|are|will|shall|must)\s*)?$",
    re.IGNORECASE,
)


def pays(before: str, after: str) -> bool:
    """Return whether the time between these words is one for paying."""
    if _NET.search(before):
        return True
    acts = list(_ACT.finditer(before))
    act = acts[-1] if acts else None
    if act is None:  # "after the notice is delivered, X shall pay": skip what the event itself says
        act = next((a for a in _ACT.finditer(after) if not _STATES.match(a[0]) or a["pays"]), None)
    if act is not None:
        written = act.string[max(0, act.start() - 60) : act.start()]
        return act["pays"] is not None and not (
            act[0].lower().endswith("due") and _PAPERS_DUE.search(written)
        )
    return _PAYMENT_TERMS.search(before[-80:]) is not None


_ASIDE: Final = re.compile(r"\([^()]*\)")
# "the Holder shall deliver the notice; and, within 3 days": a new act follows.
_NEW_ACT: Final = re.compile(
    r";\s+(?:and|or)\s*,?\s+(?=(?:within|no\s+later|not\s+later|on|by|at|promptly)\b[^;]*$)",
    re.IGNORECASE,
)


def _clause_before(text: str, start: int) -> str:
    """Return the words that lead up to a time, without what stands in brackets."""
    words = _ASIDE.sub(" ", text[max(0, start - 500) : start])[-160:]
    return _NEW_ACT.split(_LAST_SENTENCE.split(words)[-1])[-1]


def is_payment_time(text: str, start: int, end: int) -> bool:
    """Return whether "monthly" or "at the Closing" says when money is paid."""
    return pays(
        _clause_before(text, start),
        _NEXT_PART.split(text[end : end + 160])[0],
    )


_LASTS: Final = re.compile(r"\b(?:for|period\s+of)\s*$", re.IGNORECASE)
_LEAVING: Final = re.compile(
    r"\s+(?:after|following|from)\s+(?:[\w\u2019']+\s+){0,4}?notice\s+of\s+(?:[\w\u2019']+\s+){0,2}?(?:resign|terminat)",
    re.IGNORECASE,
)
# "The bonus shall not be paid until eight days after the release is signed."
_NOT_PAID_UNTIL: Final = re.compile(
    r"\bnot\s+(?:be\s+)?(?:paid|payable|due|made)\b[^.;]{0,40}\b(?:until|before)\s+(?:[\w-]+\s+){0,3}$",
    re.IGNORECASE,
)


def role_of(text: str, span: tuple[int, int], trigger_end: int, relation: str, limit: str) -> Role:
    """Return what a deadline is for, judged by the words around it.

    ``span`` is the position of the amount or cue.
    """
    start, end = span
    # A cue can include the act, as in "shall not pay before". Use the same
    # role for the extracted deadline and the choice of payment roll rule.
    if relation == "by" and limit in ("exact", "min"):
        start = end
    before = text[max(0, start - 200) : start]
    after = _NEXT_PART.split(text[end : end + 200])[0]
    near = _LAST_SENTENCE.split(before[-160:])[-1]
    beyond = text[max(end, trigger_end) : max(end, trigger_end) + 60]
    if _CURE.search(near) or _TO_CURE.match(after) or _TO_CURE.match(beyond):
        return "cure"
    if relation == "notice":
        return "notice"
    rest = _NEXT_PART.split(text[max(end, trigger_end) : max(end, trigger_end) + 160])[0]
    paid = pays(_clause_before(text, start), rest)
    if relation == "before":
        if _NOTIFY.search(near) or _GIVES_NOTICE.match(after):
            return "notice"
        looks_back = trigger_end < end or _LOOKS_BACK.search(before) or _PRECEDING.match(after)
        if limit != "min" and looks_back and not _THE_DATE.search(before):
            return "lookback"
        return "payment" if paid else "performance"
    if (
        limit == "exact"
        and (leaving := _LEAVING.match(text, end))
        and (leaving[0].lower().endswith("resign") or not _LASTS.search(before))
    ):
        return "notice"  # "remains employed for 90 days after notice of resignation"
    if paid and _NOT_PAID_UNTIL.search(near):
        return "payment"
    if limit == "exact" and (_SURVIVE.search(near) or _LASTS.search(before)):
        return "survival"
    return "payment" if paid else "performance"
