# SPDX-License-Identifier: MIT
"""Tell whether a number, a time or a name in a duty is really its sum, its limit or its creditor.

"The Buyer may acquire 3% of the royalty for $900,000" holds two numbers, and only
the second is paid. Each check here looks at the words around one value. When they
show that the value does something else in the sentence, the link is not made.
"""

from __future__ import annotations

import re
from typing import Final

from .facts import Amount, Deadline, Norm, Range, Term

_LEAD: Final = 90

# --- amounts

_FACE_VALUE: Final = re.compile(r"\b(?:par|stated|nominal|face)\s+value(?:\s+of)?\s*:?\s*$", re.I)
_CONTRASTED: Final = re.compile(
    r"\b(?:as\s+opposed\s+to|instead\s+of|rather\s+than|in\s+lieu\s+of)"
    r"\s+(?:the\s+)?(?:(?:current|original|former|previous)\s+)?$",
    re.I,
)
_NAMED_BY_IT: Final = re.compile(  # "10% Senior Notes", "50% survivor annuity"
    r"\s+(?:(?:[A-Z][\w-]*\s+){0,4}(?:Notes?|Bonds?|Debentures?|Stock|Shares|Securities)\b"
    r"|(?:joint|survivor|contingent)\b)"
)
_THRESHOLD: Final = re.compile(
    r"\b(?:more|less|greater|fewer)\s+than\s+$|\bat\s+least\s+$|\bin\s+excess\s+of\s+$"
    r"|\b(?:hold|own|represent|constitut|compris)\w*\s+(?:\w+\s+){0,3}$",
    re.I,
)
_VOTES: Final = re.compile(
    r"\s*(?:\([^()]*\)\s*)?(?:or\s+more\s+)?(?:in\s+\w+\s+)?of\s+(?:\S+\s+){0,8}?"
    r"(?:vot(?:es?|ing)|outstanding|shares|stock|holders|members?|membership|equity|ownership"
    r"|directors|lenders|capital)\b",
    re.I,
)
_IS_TRADED: Final = re.compile(  # the share that changes hands, not its price
    r"\b(?:purchase|acquire|buy|sell|transfer|assign|convey|redeem)\s+"
    r"(?:(?:from|to)\s+(?:\S+\s+){1,3})?(?:(?:up\s+to|an?|the|additional|another|all\s+or)\s+){0,3}$",
    re.I,
)
_FOR_A_PRICE: Final = re.compile(r"\bfor\s+(?:\S+\s+){0,6}?(?:[$€£¥]|[A-Z]{3}\s?)\d")
_MONEY: Final = re.compile(r"[$€£¥%]|\b(?:per\s*cent|percent|dollars?|euros?|pounds?)\b", re.I)
_OTHER_UNIT: Final = re.compile(
    r"\b(?:miles?|kilomet(?:er|re)s?|acres?|feet|hours?|days?|months?|years?)\b", re.I
)
_SUM_NAME: Final = re.compile(
    r"\b(?:fees?|prices?|amounts?|sums?|rents?|rentals?|salar(?:y|ies)|payments?|deposits?|caps?"
    r"|rates?|compensation|bonus|premiums?|consideration|charges?|costs?|expenses?|interest"
    r"|royalt(?:y|ies)|commissions?|retainers?|budgets?|loans?|commitments?|penalt(?:y|ies)"
    r"|damages|value|balance|principal|allowances?|contributions?|proceeds|grants?|funding)\b",
    re.I,
)
_NEAR: Final = 60


def is_its_sum(text: str, duty: Norm, amount: Amount) -> bool:
    """Whether an amount in the words of a duty is what is paid, charged or measured."""
    before, after = _around(text, amount)
    said = text[amount.start : amount.end]
    if _FACE_VALUE.search(before) or _CONTRASTED.search(before):
        return False
    # The unit in "USD 100 per day" measures the rate. Currency codes need
    # no second confirmation from a nearby symbol or the word "dollars".
    if (
        not amount.currency
        and _OTHER_UNIT.search(said)
        and not (_MONEY.search(said) or _SUM_NAME.search(said))
    ):
        return False
    if amount.kind != "percent":
        return True
    # A percentage may already hold what it is of: "20% of the shares".
    number = re.match(r"[^%]*?(?:%|per\s*cent)\)?", said, re.I)
    rest = (said[number.end() :] if number else "") + after
    if _NAMED_BY_IT.match(rest) or (_THRESHOLD.search(before) and _VOTES.match(rest)):
        return False
    if not _IS_TRADED.search(before):
        return True
    return not _FOR_A_PRICE.search(text, duty.start, duty.end)


def is_sum_of_term(text: str, term: Term, amount: Amount) -> bool:
    """Whether an amount in the text that defines a term is what the term stands for."""
    if _FACE_VALUE.search(_around(text, amount)[0]):
        return False
    return bool(_SUM_NAME.search(term.term)) or _gap(text, term, amount.range) <= _NEAR


# --- times

_TIME_NAME: Final = re.compile(
    r"\b(?:dates?|periods?|terms?|times?|days?|deadlines?|closing|completion|anniversary|expiry"
    r"|expiration|maturity|years?|quarters?|months?|milestones?|commencement)\b",
    re.I,
)
_A_DAY: Final = re.compile(r"\b(?:date|day|time|closing|completion|deadline)\b", re.I)
_LASTS: Final = re.compile(r"\b(?:for|during|throughout)\b|\bcommencing\b", re.I)
_TO_OR_BY: Final = r"(?:\s+(?:by|to)(?:\s+(?!(?:and|or|must|shall|will|may)\b)[\w'-]+){1,4})?"
_PAST: Final = re.compile(
    r"\b(?:who|that|which)\s+(?:is|was|were|has|had|have)\b"
    r"(?:(?!\b(?:shall|will|must|may)\b)[^,;:]){0,80}$"
    r"|\bas\s+(?:in\s+effect|existing|existed|determined|defined|calculated|amended"
    r"|(?:may|shall|will)\s+be\s+(?:\w+\s+)?(?:determined|agreed))\b[^,;:)]{0,40}$"
    r"|\bdated\s+(?:as\s+of\s+)?$|\b(?:made|entered\s+into)\s+as\s+of\s+$",
    re.I,
)
_EARLIER_EVENT: Final = re.compile(
    r"\b(?:which|that)\s+(?:existed|occurred|arose)\s+$"
    r"|\b(?:as|than)\s+(?:it|they)\s+(?:was|were)\s+$"
    r"|\b(?:was|were)\s+[\w-]+ed(?:\s+as(?:\s+[\w-]+){1,4})?\s+as\s+$"
    r"|\barising\s+(?:before|prior\s+to|after|following)\s+(?:and|or)\s+$"
    rf"|\bpreviously\s+(?:sent|issued|submitted|provided){_TO_OR_BY}\s+$",
    re.I,
)
_PAST_ACT: Final = re.compile(
    r"\b(?:has|had|it|(?:we|they|you)(?:\s+have)?)\s+"
    r"(?:made|sold|paid|received|issued|sent|filed|reported)\s+$",
    re.I,
)
_PRIOR_PERIOD: Final = re.compile(
    r"(?:during|throughout|in)\s+(?:the\s+)?(?:immediately\s+)?(?:prior|previous|preceding|past)\b",
    re.I,
)
_COUNT_OF: Final = re.compile(
    r"\b(?:number|count|volume|quantity)\s+of\s+(?:[\w-]+\s+){1,5}$", re.I
)
_CUMULATIVE: Final = re.compile(
    r"\b(?:and|or)\s+(?:cumulative(?:ly)?|year[-\s]+to[-\s]+date)\b", re.I
)
_COMPLETED_ITEM: Final = re.compile(
    r"\b(?:"
    r"(?:goods|products?|units?|items?)\s+(?:sold|produced|manufactured|shipped)"
    r"|(?:work|services?)\s+(?:performed|done|rendered)"
    r"|(?:fees?|expenses?|costs?|charges?|obligations?)\s+(?:incurred|accrued|earned)"
    r"|(?:claims?|losses|liabilit(?:y|ies))\s+(?:arising|incurred|suffered)"
    r"|(?:invoices?|claims?|notices?|orders?|applications?|endorsements?)"
    r"\s+(?:issued|received|paid|sent|accepted|filed|submitted)"
    r"|(?:service\s+levels?|KPIs?|performance\s+indicators?|targets?|milestones?|metrics?)"
    r"\s+(?:achieved|attained|met|recorded|measured)"
    r"|interest,?\s+(?:compounded|accrued|calculated)(?:\s+(?:daily|monthly|quarterly|annually))?,?"
    rf"){_TO_OR_BY}\s+$",
    re.I,
)
_ARRANGE: Final = re.compile(
    r"\b(?:have|having|get|getting|ensure|require|cause|arrang(?:e|ing)\s+for)\s+"
    r"(?:(?:all|the|its|our|their|any|of|such)\s+){0,4}$",
    re.I,
)
_RECEIPT_OF: Final = re.compile(r"\b(?:receipt\s+of|receiving)\s+(?:[\w'-]+\s+){0,3}$", re.I)
_ITEM_PERIOD: Final = re.compile(
    r"(?:during|throughout|after|following|before|prior\s+to|from)\b", re.I
)
_SAME_ACT: Final = (
    r"(?:(?!(?:and|or|but|must|shall|will|during|before|after|within|upon|on|at|until)\b)"
    r"[\w'-]+\s+)"
)
_NAMED_PERIOD: Final = re.compile(
    r"for\s+the\s+period\s+(?:from|between|starting|beginning|commencing|ending)\b", re.I
)
_PAYMENT: Final = re.compile(r"(?:pay|remit|reimburse|be\s+(?:paid|reimbursed))\b", re.I)
_COVER_COSTS: Final = re.compile(rf"\b(?:to\s+cover|covering)\s+{_SAME_ACT}{{1,8}}$", re.I)
_RECURRING: Final = re.compile(
    r"\b(?:(?:(?:bi|semi)[- ]?)?(?:daily|weekly|monthly|quarterly|annual(?:ly)?|yearly)"
    r"|(?:each|every|per|a)\s+(?:\w+\s+){0,2}(?:days?|weeks?|months?|quarters?|years?)"
    r"|instal{1,2}ments?|recurring)\b",
    re.I,
)
_PURPOSE: Final = re.compile(
    r"\bso\s+that\s+(?:[\w'-]+\s+){1,6}(?:can|could|may|might)\s+"
    rf"{_SAME_ACT}{{1,6}}(?:within\s+)?$",
    re.I,
)
_DESCRIBE: Final = re.compile(
    r"(?:identify|list|specify|describe|report|itemi[sz]e|record)\b", re.I
)
_FUTURE_ITEM: Final = re.compile(
    rf"\b(?:which|that)\s+(?:(?:the\s+)?[\w'-]+(?:\(s\))?\s+)?will\s+{_SAME_ACT}{{1,6}}$",
    re.I,
)
_SUPPLY: Final = re.compile(r"(?:provide|supply|deliver|issue|send|lend|give|lodge)\b", re.I)
_RETURN: Final = re.compile(
    rf"\bwhich\s+(?:must|shall|will)\s+be\s+returned\s+{_SAME_ACT}{{0,5}}(?:within\s+)?$",
    re.I,
)
_ON_DAY: Final = re.compile(r"on\s+(?!or\b)", re.I)
_PRODUCT: Final = re.compile(r"\b(?:the|an?|their|our|its|any)\s+$", re.I)
_ON_DEMAND: Final = re.compile(
    r"on\s+demand\s+(?:services?|products?|program(?:me)?s?|videos?|content|reports?)\b", re.I
)
_AS_OF: Final = re.compile(r"as\s+of\b", re.I)
_FIGURES: Final = re.compile(r"\b(?:published|figures|statistics|values|data)\s*,?\s*$", re.I)
_TAKES_EFFECT: Final = re.compile(
    r"\beffective(?:\s+(?:as\s+of|as\s+from|from|on|upon))?\s*$", re.I
)
_EFFECTIVE_FROM: Final = re.compile(
    r"effective\s+(?:as\s+of|as\s+from|from|on|upon|immediately|\d|[A-Z])"
)
_NOT_AT_ONCE: Final = re.compile(  # "the salary paid immediately prior to the sale"
    r"\s+(?:prior|before|preceding)\b", re.I
)
_STARTS: Final = re.compile(r"\b(?:commenc|begin|start)\w*(?:\s+(?:on|from|as\s+of))?\s*$", re.I)


def is_its_time(text: str, duty: Norm, deadline: Deadline) -> bool:
    """Whether a time in the words of a duty limits the duty, and not something it mentions."""
    before, after = _around(text, deadline)
    said = text[deadline.start : deadline.end].strip()
    lead = before[-(max(0, deadline.start - duty.start)) :] if deadline.start > duty.start else ""
    if deadline.relation == "on" and _ON_DEMAND.match(said) and _PRODUCT.search(lead):
        return False  # "provide the On Demand Services" names the product.
    if duty.action and duty.action[0] < deadline.start:
        # 'Provide keys which shall be returned on expiry' can yield a separate
        # return duty. Only the first action starts before the relative clause.
        action = before[-(deadline.start - duty.action[0]) :]
        if _PURPOSE.search(action):
            return False
        # A payment can cover services or refund fees paid for a named
        # period. Keep the period when it can bound recurring payments.
        if deadline.relation == "during" and _NAMED_PERIOD.match(said):
            if _PAST_ACT.search(action):
                return False
            if (
                _PAYMENT.match(text, *duty.action)
                and _COVER_COSTS.search(action)
                and not _RECURRING.search(text, duty.action[0], deadline.start)
            ):
                return False
        if _RETURN.search(action) and _SUPPLY.match(text, *duty.action):
            return False
        if (
            deadline.relation in ("on", "during", "before", "after")
            and _FUTURE_ITEM.search(action)
            and (duty.kind == "exemption" or _DESCRIBE.match(text, *duty.action))
        ):
            return False
    on_day = deadline.date is not None and deadline.relation == "on"
    if on_day and not _ON_DAY.match(said):
        # 'goods sold on 1 May and 1 June' qualifies both dates alike.
        for start, end in duty.timing:
            if start < deadline.start and deadline.end <= end and _ON_DAY.match(text, start, end):
                lead = text[max(duty.start, start - _LEAD) : start]
                break
    if _PAST.search(lead):
        return False
    if deadline.relation in ("before", "after", "on", "during") and _EARLIER_EVENT.search(lead):
        return False
    if _PRIOR_PERIOD.match(said) and _PAST_ACT.search(lead):
        return False
    # A count for both the period and the year measures what goes in a report.
    if (
        deadline.relation == "during"
        and _COUNT_OF.search(lead)
        and _CUMULATIVE.search(said, 0, _LEAD)
    ):
        return False
    if _AS_OF.match(said) and _FIGURES.search(lead):
        return False
    # 'Bill for work done during April' describes the work. 'Have the work
    # done during April' and 'bill for work done by 1 May' can time the duty.
    if (item := _COMPLETED_ITEM.search(lead)) and not _ARRANGE.search(lead, 0, item.start()):
        if on_day or _ITEM_PERIOD.match(said):
            return False
        # In "pay within 30 days of receipt of invoices issued by 1 May",
        # the calendar date limits issuance, not payment.
        if deadline.date and _RECEIPT_OF.search(lead, 0, item.start()):
            return False
    if lead.strip() and (_TAKES_EFFECT.search(lead) or _EFFECTIVE_FROM.match(said)):
        return False  # when a change takes effect is not when somebody must act
    return not (said.lower() == "immediately" and _NOT_AT_ONCE.match(after))


def is_time_of_term(text: str, term: Term, deadline: Deadline) -> bool:
    """Whether a time in the text that defines a term is what the term stands for.

    "This Guarantee" is defined next to a date, but "under this Guarantee" is no deadline.
    """
    if not _TIME_NAME.search(term.term):
        return False
    if not _A_DAY.search(term.term) and _STARTS.search(_around(text, deadline)[0]):
        return False  # the first day of a period is not when it runs out
    said = text[deadline.start : deadline.end]
    if _A_DAY.search(term.term) and deadline.value is not None and _LASTS.search(said):
        return False  # "three years commencing 1 May (the “Start Date”)"
    return _gap(text, term, deadline.range) <= _NEAR


def nearest_time(text: str, term: Term, found: list[Deadline]) -> list[Deadline]:
    """Keep the date that stands next to a name such as "Effective Date", where several do."""
    if len(found) < 2 or not _A_DAY.search(term.term):
        return found
    return [min(found, key=lambda d: _gap(text, term, d.range))]


# --- the other party

_AGAINST: Final = re.compile(
    r"\b(?:against|from|upon|remove|evict|dismiss|sue|terminate|require|request|charge|bill"
    r"|invoice|oblige|compel|instruct|direct)\s+(?:the\s+|such\s+|any\s+|each\s+)?$",
    re.I,
)


def is_used_against(text: str, duty: Norm, party: Range) -> bool:
    """Whether a right works against a party: "may recover the cost from the Tenant"."""
    if duty.kind not in {"right", "permission"}:
        return False
    return bool(_AGAINST.search(text[max(0, party[0] - _LEAD) : party[0]]))


# --- shared


def _around(text: str, fact: Amount | Deadline) -> tuple[str, str]:
    return text[max(0, fact.start - _LEAD) : fact.start], text[fact.end : fact.end + _LEAD]


def _gap(text: str, term: Term, place: Range) -> int:
    """Return how far a value stands from the name that a text defines."""
    names = [
        (m.start() + term.start, m.end() + term.start)
        for m in re.finditer(re.escape(term.term), text[term.start : term.end])
    ]
    if not names:
        return 0  # the name is written in another way, so nothing speaks against it
    return min(max(start - place[1], place[0] - end, 0) for start, end in names)
