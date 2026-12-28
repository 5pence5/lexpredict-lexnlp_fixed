# SPDX-License-Identifier: MIT
"""Separate the payment that was late from the interest or penalty claimed on it."""

from __future__ import annotations

import re
from typing import Final

from . import breach_topics, payment_events, remittances
from .breach_refs import makes_payment
from .facts import Facts, Norm, Range, Term
from .transfer_events import Recipients
from .who import Parties
from .words import FAILURE, PAYMENT_MADE, PAYS, UNPAID

_CHARGE: Final = (
    r"(?:(?:default\s+)?interest|penalt(?:y|ies)|surcharges?"
    r"|(?:late|finance)\s+(?:payment\s+)?(?:charge|fee)s?)"
)
_LEVY: Final = r"(?:charge|claim|recover|collect|demand|impose|assess|levy)"
_FEE_LABEL: Final = re.compile(r"\blate(?=(?:[\s-]+payment)?[\s-]+(?:fees?|charges?)\b)", re.I)
_DENIED: Final = re.compile(
    rf"\b(?:no|without|free\s+of)\s+{_CHARGE}\b"
    r"|\b(?:shall|will|may|must|need|is|are)\s+(?:not|never)\s+(?:be\s+)?"
    r"(?:(?:entitled|required|have)\s+to\s+)?"
    rf"(?:bear|accrue|pay|{_LEVY})\s+(?:(?:a|any)\s+)?{_CHARGE}\b"
    rf"|\b{_CHARGE}\s+(?:shall|will|is|are|may|must)\s+not\s+(?:be\s+)?"
    r"(?:payable|due|paid|charged|claimed|recovered|imposed|assessed|levied|accrue)\b",
    re.I,
)
_STATUTE: Final = re.compile(
    r"\blate\s+payment\s+(?:of\s+(?:\w+\s+){1,4})?(?:act|regulations?|directive)\b",
    re.I,
)
_SUM: Final = re.compile(
    r"\b(?:payments?|amounts?|sums?|invoices?|balances?|fees?|charges?|rent|mon(?:ey|ies)"
    r"|costs?|royalt(?:y|ies)|deposits?|premiums?|debt|instal?lments?)\b",
    re.I,
)
_SPECIFIC: Final = re.compile(
    r"\b(?:(rent|deposit|premium)s?|(royalt)(?:y|ies))\b"
    r"(?!\s+(?:agreement|deposit|account|schedule|notice)\b)",
    re.I,
)
_INVOICE: Final = r"invoices?\b(?!\s+(?:numbers?|references?|register|copies|copy|processing)\b)"
_INVOICED: Final = r"invoiced\s+(?:amounts?|sums?|fees?|charges?)\b"
_INVOICE_DUE: Final = re.compile(
    rf"\b(?:{_INVOICED}|(?:pay|settle|discharge|clear|remit)\s+"
    rf"(?:(?!(?:without|before|and|or|for|unless|per|about|on|copy|copies)\b)[\w-]+\s+){{0,4}}{_INVOICE}"
    rf"|{_INVOICE}\s+(?:(?:shall|must|will|are|is|be)\s+){{0,3}}(?:paid|settled|payable)\b)",
    re.I,
)
_INVOICE_NAMED: Final = re.compile(rf"\b(?:{_INVOICE}|{_INVOICED})", re.I)
_ON_RECEIPT: Final = re.compile(
    r"\b(?:on|upon|after|of|from|following)\s+(?:the\s+)?(?:receipt|date)\s+of\s+"
    rf"(?:(?:an?|the|each|any|valid|correct|undisputed)\s+){{0,3}}{_INVOICE}",
    re.I,
)
_BILL_NEXT: Final = re.compile(
    r"\s*,?\s*(?:and\s+(?:(?:[\w'-]+\s+){1,4}(?:shall|must|will)\s+)?"
    r"(?:invoice|bill)\s+(?:it|(?:that|this)\s+(?:sum|amount|fee|charge))"
    r"|which\s+(?:[\w'-]+\s+){1,4}(?:shall|must|will)\s+(?:invoice|bill)"
    r"(?!\s+(?:the|an?|another|its|their)\b))\b",
    re.I,
)
LATE_ITEM: Final = re.compile(
    r"\b(?:late|overdue|past[\s-]due)\s+(?:\w+\s+){0,2}?"
    r"(?:reports?|statements?|notices?|records?|receipts?|certificates?)\b",
    re.I,
)
_OTHER_SUM: Final = re.compile(
    r"\b(?:as|in\s+lieu\s+of|instead\s+of|equal\s+to|in\s+respect\s+of|for)\s+"
    r"(?:(?:the|any|additional|a|monthly)\s+){0,3}$",
    re.I,
)
_PASSIVE: Final = re.compile(r"^\s*(?:be\s+)?(?:paid|remitted|payable)\b", re.I)
# A payment can discharge a debt. Discharging a security or settling a
# disagreement does not imply that money changed hands.
_OTHER_ACT: Final = re.compile(
    r"\b(?:discharged?|settled?)\s+"
    r"(?:(?:all|of|the|a|an|any|its|their|each|every|such|this)\s+){0,5}"
    r"(?:obligations?|duties|security|mortgage|disputes?|disagreements?|differences?|amicably)\b",
    re.I,
)
_PAYMENT: Final = re.compile(r"\b(?:pay|paid|payable|make\s+(?:\w+\s+){0,3}payments?)\b", re.I)
_ON: Final = re.compile(
    rf"\b{_CHARGE}\s+"
    r"(?:(?:shall|will|may|automatically|be|accrue|payable|due|charged|paid|imposed|assessed)\s+){0,4}"
    r"(?:on|upon|for|in\s+respect\s+of)\s+",
    re.I,
)
_CONDITION: Final = re.compile(rf"\b{_CHARGE}\s+(?P<if>if|when|where)\b", re.I)
_BEARS: Final = re.compile(
    r"\s+(?:(?:shall|will|must|is|are)\s+)?(?:bear|accrue|incur|carry|attract|bears|accrues)"
    rf"\s+(?:a\s+)?{_CHARGE}\b"
    r"|,\s+(?:\w+\s+){1,5}(?:may|shall|will|must)\s+"
    rf"(?:{_LEVY}|pay)\s+(?:a\s+)?{_CHARGE}\b",
    re.I,
)
_WITHHELD: Final = re.compile(
    r"\b(?:other\s+than|except(?:\s+for)?|excluding)\s+(?:(?:any|the|a|an)\s+)?"
    r"(?:payments?|amounts?|sums?)\s+(?:properly\s+)?(?:withheld|disputed|retained)\b",
    re.I,
)
_EVENT: Final = re.compile(r"\W*in\s+(?:the\s+)?event\s+(?:of|that)\b", re.I)
_GENERIC: Final = re.compile(
    r"\b(?:any|each|every|all|an?)\s+(?:(?:late|unpaid|overdue|outstanding)\s+)?"
    r"(?:payments?|amounts?|sums?)\b",
    re.I,
)
_WIDE: Final = re.compile(
    r"\b(?:this|the)\s+(?:agreement|contract|lease|licen[cs]e|mortgage|memorandum)\b"
    r"|\b(?:under|in)\s+any\s+(?:provision|clause|section|article)\b",
    re.I,
)
_SECTION: Final = re.compile(r"\bpayments?\b", re.I)
_REMEDY: Final = re.compile(r"\b(?:late|overdue|default|interest|penalties|breach)\b", re.I)
_CAPTION: Final = re.compile(
    r"\s*(?:\d+(?:\.\d+)*\.?\s*)?(?:late|overdue)\s+payments?(?:[ \t]*[:.]|\s*\n)\s*",
    re.I,
)
INTEREST_DUE: Final = re.compile(rf"\b{_CHARGE}\b", re.I)
_SERVICE: Final = r"(?:service|administrative|processing)\s+(?:fees?|charges?)\b"
_ASSESSED: Final = r"(?:assessed|charged|subject\s+to)"
_LATE_SUM: Final = r"(?:late|overdue)\s+(?:payments?|amounts?|sums?|invoices?)\b"
SERVICE_CHARGE: Final = re.compile(
    rf"\b{_LATE_SUM}[^;.!?]{{0,120}}?\b{_ASSESSED}\s+"
    rf"(?:(?:an?|any|no|the)\s+)?{_SERVICE}",
    re.I,
)
_ASSESSMENT: Final = re.compile(
    r"\s*(?:\d+(?:\.\d+)*\.?\s+)?"
    rf"(?P<late>(?:(?:any|all|each|every|an?)\s+)?{_LATE_SUM}"
    r"(?:\s+of\s+(?:the\s+)?(?:rent|premiums?|deposits?|royalties))?"
    r"(?:\s+by\s+(?P<actor>[\w-]+(?:\s+[\w-]+){0,4}?))?"
    r"(?:\s+under\s+this\s+(?:agreement|contract|lease|licen[cs]e))?)\s+"
    rf"(?:(?:shall|will|may|must)\s+be|is|are)\s+{_ASSESSED}\s+(?:an?\s+)?{_SERVICE}",
    re.I,
)
_LIMITED: Final = re.compile(
    r"\b(?:unless|except|without|no|not|never|if|provided|subject\s+to|but|waiv\w*)\b", re.I
)
_REMEDIAL: Final = re.compile(
    r"\b(?:refund\w*|reimburse\w*|indemnify|compensate|damages|penalt(?:y|ies)"
    r"|audit\s+costs?|costs?\s+of\s+(?:the\s+)?audit)\b",
    re.I,
)
_OWES: Final = re.compile(
    r"^\s*(?:(?:must|shall|will|agrees?\s+to|also|promptly|then|to)\s+){0,4}(?:pay|repay)\b",
    re.I,
)
_TRANSFER: Final = re.compile(r"\b(?:pay(?:s|ing)?|paid)\b", re.I)
_DEBTOR: Final = re.compile(
    r"\b(?:if|when|where)\s+(?P<name>[\w-]+(?:\s+[\w-]+){0,5}?)\s+"
    r"(?P<failure>(?:fails?|failed|neglects?|refuses?)\s+to\s+pay|"
    r"(?:does|do|did|has|have)(?:n['\u2019]t|\s+not)\s+(?:pay|paid))\b",
    re.I,
)


SCHEDULE: Final = re.compile(
    r"\b(?:fail(?:s|ed)?\s+to|(?:does|did)\s+not)\s+pay\s+the\s+"
    r"(?P<label>[\w-]+)\s+amount\s+(?:as\s+provided\s+in|under|in\s+accordance\s+with)"
    r"\s+the\s+payment\s+schedule\s+(?:(?:set\s+forth|set\s+out|stated)\s+)?in\s+$",
    re.I,
)
_PRINCIPAL: Final = re.compile(
    r"pay\s+(?:to\s+)?(?P<creditor>[\w-]+(?:\s+[\w-]+){0,4}?)\s+"
    r"(?:(?:the\s+sum\s+of\s+)?[$£€]?\d[\d,.]*(?:\s+\([^()]{1,100}\))?\s*(?P<open>\())?"
    r"the\s+(?P<label>[\w-]+)\s+amount(?(open)\))\s*\.?",
    re.I,
)
_REMAINING: Final = re.compile(
    r"\ball\s+(?:the\s+)?(?:remaining\s+payments|payments\s+remaining)"
    r"(?:\s+under\s+(?:this\s+agreement|the\s+(?P<label>[\w-]+)\s+agreement))?"
    r"\s+(?:shall|will|must)\s+$",
    re.I,
)
_DUE_TO: Final = re.compile(
    r"become\s+due\s+and\s+payable\s+to\s+(?P<creditor>[\w-]+(?:\s+[\w-]+){0,4})",
    re.I,
)
_WITHIN: Final = re.compile(
    r"\s+within\s+(?:\d+|[a-z]+(?:-[a-z]+)?(?:\s+\(\d+\))?)\s+(?:business\s+|calendar\s+)?"
    r"(?:days?|weeks?|months?)\b",
    re.I,
)
_DEFAULT: Final = re.compile(
    r"\b(?:default\w*|breach\w*|fail\w*|unless|except|not|overdue|arrears|unpaid"
    r"|non[- ]?payment)\b",
    re.I,
)

_TERMS: Final = r"(?:according\s+to|in\s+accordance\s+with)\s+(?:its|their)\s+terms"
REPAYMENT: Final = re.compile(
    r"(?:if|when|in\s+the\s+event\s+that)\s+(?P<actor>[\w-]+(?:\s+[\w-]+){0,4}?)\s+"
    r"(?:fails?\s+to|(?:do|does)\s+not)\s+repay\s+the\s+"
    rf"(?P<debt>(?:[\w-]+\s+){{1,4}}loans?)\s+{_TERMS}",
    re.I,
)
_COMMAND: Final = re.compile(r"\b(?:shall|will|must|agrees?\s+to)\s+$", re.I)
_REPAY: Final = re.compile(r"repay\s+the\s+", re.I)
_AS_AGREED: Final = re.compile(rf"\s+{_TERMS}\.?", re.I)
_CONTINUED: Final = re.compile(r",?\s+and\s+(?:shall|must|will)\s+", re.I)
_ANOTHER: Final = re.compile(r"\bloans?\s*(?:[,;]|(?:[\w-]+\s+){0,2}(?:and|or)\b)", re.I)
_BY_REPAYING: Final = re.compile(
    r"(?:repay\s+(?:those|these|such)\s+loans|"
    r"(?:extinguish|discharge|release)\s+the\s+(?:[\w-]+\s+){0,2}guarantee\s+"
    rf"on\s+(?:those|these|such)\s+loans\s+by\s+repaying\s+them)\s+{_TERMS}\.?",
    re.I,
)


def promises_repayment(text: str, norm: Norm, debt: Term) -> bool:
    """Keep 'those loans' with the named loans immediately before the command."""
    if (
        norm.kind != "obligation"
        or not norm.action
        or norm.conditions
        or norm.exceptions
        or not _COMMAND.search(text, norm.start, norm.action[0])
    ):
        return False
    start, end = norm.action
    for a, b in debt.uses:
        if not norm.start <= a < b <= end or text[a:b].casefold() != debt.term.casefold():
            continue
        if start <= a < b <= end:
            if _REPAY.fullmatch(text, start, a) and _AS_AGREED.fullmatch(text, b, end):
                return True
        elif (
            _CONTINUED.fullmatch(text, b, start)
            and debt.term.casefold().endswith("loans")
            and not _ANOTHER.search(text, norm.start, a)
            and _BY_REPAYING.fullmatch(text, start, end)
        ):
            return True
    return False


def principal(text: str, norm: Norm, parties: Parties, label: str) -> str | None:
    """Require the debt itself or a sum expressly named by the payment promise."""
    # The parenthetical name may be just outside the supplied action.
    if (
        norm.action
        and (pay := _PRINCIPAL.fullmatch(text, norm.action[0], norm.end))
        and pay["label"].lower() == label.lower()
    ):
        return parties.lookup(pay["creditor"])
    return None


def accelerated_to(text: str, norm: Norm, parties: Parties, label: str) -> str | None:
    """Require a new deadline for all remaining payments. Exclude remedies for default."""
    if norm.exceptions or norm.kind != "obligation" or not norm.action:
        return None
    start, end = norm.action
    if not (action := _DUE_TO.fullmatch(text, start, end)):
        return None
    subject = _REMAINING.search(text, norm.start, start)
    if not subject or (subject["label"] and subject["label"].lower() != label.lower()):
        return None
    if (
        not _WITHIN.match(text, end, norm.end)
        or _DEFAULT.search(text, norm.start, norm.end)
        or any(_DEFAULT.search(text, *condition) for condition in norm.conditions)
    ):
        return None
    return parties.lookup(action["creditor"])


def without_fee_label(said: str) -> str:
    """'Pays the late fee' is performance. Keep all source offsets intact."""
    return _FEE_LABEL.sub("    ", said)


def debts(said: str) -> set[str]:
    """Prefer the underlying debt, as in a late rent invoice."""
    names = {m[1].lower() if m[1] else "royalty" for m in _SPECIFIC.finditer(said)}
    if not names and _INVOICE_NAMED.search(said):
        names.add("invoice")
    return names


def owed(text: str, duty: Range, action: str) -> set[str]:
    """Read a payment's object and how it is billed.

    "Rent shall be paid" can have only "be paid" as its action. In "pay
    a deposit equal to the rent", rent is just a measure of the sum.
    The person issuing the bill may have a separate duty in the same
    sentence, as in "the fee is payable now, and Orla shall invoice it".
    """
    said = text[slice(*duty)]
    words = said if _PASSIVE.match(action) else action
    names = {
        m[1].lower() if m[1] else "royalty"
        for m in _SPECIFIC.finditer(words)
        if not _OTHER_SUM.search(words, max(0, m.start() - 96), m.start())
    }
    if (
        _INVOICE_DUE.search(words)
        or remittances.INVOICED.match(action)
        or _ON_RECEIPT.search(said)
        or (_SUM.search(words) and _BILL_NEXT.match(text, duty[1], duty[1] + 150))
    ):
        names.add("invoice")
    return names


def sum_words(said: str, words: set[str]) -> set[str]:
    """Keep 'the event fee' distinct from 'in the event of any late fee'."""
    if (lead := _EVENT.match(said)) and not re.search(r"\bevents?\b", said[lead.end() :], re.I):
        return words - {"event"}
    return words


def local_group(facts: Facts, place: Range) -> Range | None:
    """Find a payments section containing both the remedy and a payment.

    An unqualified "any payment" in such a section leaves other sections
    in doubt. A sum expressly due under the whole agreement is different.
    """
    if not _GENERIC.search(facts.text, *place) or _WIDE.search(facts.text, *place):
        return None
    groups = (
        c.range
        for c in facts.clauses
        if c.start <= place[0]
        and place[1] <= c.end
        and _SECTION.search(c.heading)
        and not _REMEDY.search(c.heading)
    )
    home = min(groups, key=lambda c: c[1] - c[0], default=None)
    if home is None:
        return None
    for n in facts.norms:
        if n.kind != "obligation" or n.start < home[0] or n.end > home[1]:
            continue
        if n.start < place[1] and place[0] < n.end:
            continue
        a, b = n.action or n.range
        action = facts.text[a:b]
        if INTEREST_DUE.search(action) or other_act(action):
            continue
        if (
            PAYS.search(action)
            or makes_payment(action)
            or PAYMENT_MADE.search(facts.text, *n.range)
        ):
            return home
    return None


def denied(said: str) -> bool:
    """Reject both a denial and a statute title that is the only mention of lateness."""
    if _DENIED.search(said):
        return True
    return bool(_STATUTE.search(said)) and not UNPAID.search(_STATUTE.sub(" ", said))


def regular_payment(text: str, norm: Norm, parties: Parties) -> str | None:
    """Identify the named debtor of an ordinary payment, excluding refunds and penalties."""
    if norm.kind != "obligation" or norm.conditions or norm.exceptions or not norm.bearer:
        return None
    start, end = norm.action or (norm.bearer[1], norm.end)
    action = text[start:end]
    if (
        not (_OWES.match(action) or makes_payment(action))
        or INTEREST_DUE.search(action)
        or _REMEDIAL.search(action)
    ):
        return None
    payer = parties.subject(norm.bearer).parties
    return payer[0] if len(payer) == 1 else None


def service_charge(
    facts: Facts, where: Range, parties: Parties
) -> tuple[Range, str, tuple[Norm, ...]] | None:
    """Resolve a fee imposed directly on late payments, preserving any named payer."""
    text = facts.text
    case = _ASSESSMENT.match(text, *where)
    if not case or _LIMITED.search(text, case.end(), where[1]):
        return None
    owner = parties.lookup(case["actor"]) if case["actor"] else None
    if case["actor"] and not owner:
        return None
    trigger = case.span("late")
    group = local_group(facts, trigger)
    owing = debts(case["late"])
    found: dict[str, list[Norm]] = {}
    for n in facts.norms:
        if n.end > trigger[0] or (group and not (group[0] <= n.start and n.end <= group[1])):
            continue
        payer = regular_payment(text, n, parties)
        if not payer or (owner and owner != payer):
            continue
        if owing and not owing & owed(text, n.range, text[slice(*(n.action or n.range))]):
            continue
        found.setdefault(payer, []).append(n)
    if len(found) != 1:
        return None
    (actor,) = found
    return trigger, actor, tuple(found[actor])


def unpaid(said: str) -> bool:
    """Distinguish monetary failures from other overdue items such as reports."""
    if remittances.missed_payment(said):
        return True
    late = UNPAID.search(said)
    if not late or LATE_ITEM.match(said, late.start()):
        return False
    return not re.fullmatch(r"overdue|past[\s-]due", late[0], re.I) or bool(_SUM.search(said))


def debtor(text: str, place: Range, failure: Range, parties: Parties) -> str | None:
    """Resolve an exact name in 'if the borrower fails to pay', even in lower case."""
    for match in _DEBTOR.finditer(text, *place):
        if match.start("failure") < failure[1] and failure[0] < match.end("failure"):
            return parties.lookup(match["name"])
    return None


def creditor(said: str, recipients: Recipients, start: int, *, failed: bool = False) -> str | None:
    """Read a single explicit payee in the failed event or the commanded payment."""
    if not failed and not (_OWES.match(said) or _PASSIVE.match(said)):
        return None
    pay = _TRANSFER.search(said)
    if not pay or _TRANSFER.search(said, pay.end()):
        return None
    # A payee in the remedy itself may be a different person. For example,
    # the surety might pay an agent if the customer fails to pay the lender.
    if failed and not (
        any(m.start() <= pay.start() < m.end() for m in UNPAID.finditer(said))
        or breach_topics.missed_position(said) == pay.start()
    ):
        return None
    known, local = recipients.names_at(said, start)
    if not (recipient := payment_events.recipient(said, known)):
        return None
    if known and re.search(
        rf"\b(?:and|or)\s+(?:the\s+)?(?:{known})\b", said[recipient.end() :], re.I
    ):
        return None
    return recipients.parties.lookup(recipient["name"]) or local.get(recipient["name"])


def owed_to(norm: Norm, recipients: Recipients) -> str | None:
    """Read the name after 'pay' in the command, not one in a preceding condition."""
    if norm.action:
        start, end = norm.action
    elif norm.bearer and norm.start <= norm.bearer[1] < norm.end:
        start, end = norm.bearer[1], norm.end
    else:
        return None
    return creditor(recipients.text[start:end], recipients, start)


def other_act(action: str) -> bool:
    """Exclude nonfinancial acts, preserving joined promises that also require payment."""
    return bool(_OTHER_ACT.search(action)) and not _PAYMENT.search(action)


def trigger(text: str, place: Range) -> Range:
    """Find the unpaid sum in 'may charge interest on any late payment under 3.1'."""
    start, end = place
    caption = _CAPTION.match(text, start, end)
    if caption and UNPAID.search(text, caption.end(), end):
        start = caption.end()
    lead = _ON.search(text, start, end)
    if lead and not FAILURE.search(text, start, lead.start()):
        start = lead.end()
    elif condition := _CONDITION.search(text, start, end):
        start = condition.start("if")
    late = UNPAID.search(text, start, end)
    if not late:
        # "A late fee on rent" names the charge but says nothing was late.
        return start, end
    if tail := _BEARS.search(text, late.end(), end):
        end = tail.start()
    # A reference here concerns the right to withhold. It neither selects
    # nor excludes the whole clause as a source of unpaid sums.
    if aside := _WITHHELD.search(text, late.end(), end):
        end = start + len(text[start : aside.start()].rstrip(" \n\r\t,("))
    return start, end


_CLAIM: Final = re.compile(
    rf"\b(?:(?:may|can|shall|will|is\s+entitled\s+to)\s+(?:also\s+)?{_LEVY}"
    rf"|is\s+entitled\s+to)\s+(?:a\s+)?{_CHARGE}\b",
    re.I,
)
PAYS_CHARGE: Final = re.compile(
    rf"\b(?:shall|must|will)\s+pay\s+(?:(?:the\s+)?\w+\s+)?(?:a\s+)?{_CHARGE}\b", re.I
)
_IMPOSED: Final = re.compile(
    rf"\b{_CHARGE}\s+(?:shall|will|may|must)\s+be\s+(?:imposed|assessed|charged|levied)\b",
    re.I,
)
_BY: Final = re.compile(
    r"(?:\s+payments?|\s+of\s+(?:the\s+)?(?:rent|royalties|deposits?|premiums?))?"
    r"\s+by\s+(?:the\s+)?",
    re.I,
)
_ACTIVE: Final = re.compile(r"(?:fail|neglect|refus|does\s+not\s+pay\b)", re.I)


def charged(said: str) -> bool:
    """Distinguish a grant or a duty from a mere mention of a penalty."""
    return any(rule.search(said) for rule in (_CLAIM, PAYS_CHARGE, _IMPOSED, _BEARS))


def payer(text: str, sentence: Range, late: Range, parties: Parties) -> tuple[str, ...]:
    """Identify the late payer even in passages with no extracted norm."""
    start, end = sentence
    if actor := debtor(text, sentence, late, parties):
        return (actor,)
    if _ACTIVE.match(text, *late):
        if condition := _CONDITION.search(text, start, late[0]):
            start = condition.start("if")
        return parties.subject((start, late[0])).parties
    if by := _BY.match(text, late[1], end):
        named = parties.named_in(by.end(), min(end, by.end() + 80))
        if named and named[0][0] == by.end():
            return (named[0][2],)
    if claim := _CLAIM.search(text, start, late[0]):
        holder = parties.subject((start, claim.start()))
        if len(holder.parties) == 1:
            return parties.other_than([holder]).parties
    if pays := PAYS_CHARGE.search(text, start, late[0]):
        return parties.subject((start, pays.start())).parties
    return ()
