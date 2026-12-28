# SPDX-License-Identifier: MIT
"""Separate contract defaults, reportable incidents and failures to give notice."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from .breach_topics import handles_invoice, missed_report
from .facts import Norm, Range
from .who import Parties, Who
from .words import content

_NAME: Final = r"[\w-]+(?:\s+[\w-]+){0,4}?"
_NOTICE: Final = (
    r"(?:(?:provide[sd]?|giv(?:e[ns]?|ing)|gave|issue[ds]?|serve[ds]?|sends?|sent|"
    r"submits?|submitted)\s+[^.,;:]{0,70}?)?(?:reports?|notices?|notifications?)"
    r"\s+(?:of|about|regarding)"
)
_REPORT: Final = re.compile(
    rf"\b(?:report(?:s|ing|ed)?(?:\s+to\s+{_NAME})?|reports?\s+by\s+{_NAME}\s+of|{_NOTICE}"
    r"|(?:notif(?:y|ies|ied|ying)|inform(?:s|ed|ing)?)(?:\s+[^.,;:]{1,70}?)?\s+(?:of|about))\s+"
    r"(?:the\s+(?:existence|occurrence)\s+of\s+)?"
    r"(?:(?:any|the|an?|all|such|possible|alleged|suspected|potential|material|serious|actual|promptly)\s+){0,5}$",
    re.I,
)
_THAT: Final = re.compile(
    rf"\breport(?:s|ing|ed)?\s+that\s+(?P<actor>{_NAME})\s+"
    r"(?:(?:has|have|had|is\s+in)\s+)?$",
    re.I,
)
_BY: Final = re.compile(
    r"(?:\w+\s+){0,3}?breach(?:es)?(?:\s+of\s+(?:this|the)\s+"
    r"(?:agreement|contract|lease|licen[cs]e))?"
    rf"\s+by\s+(?P<actor>{_NAME})(?=\s*[,;.:\n]|\s*$)",
    re.I,
)
_INCIDENT: Final = re.compile(
    r"\b(?:data|privacy|security|reportable)\s+breach(?:es)?\b"
    r"|\bbreach(?:es)?\s+(?:of|under)\s+(?:\w+\s+){0,3}data\s+protection\s+"
    r"(?:law|legislation|regulations?)\b",
    re.I,
)
_PASSIVE: Final = re.compile(
    r"(?:\w+\s+){0,3}?breach(?:es)?\b[^.;,:]{0,80}?\s+"
    r"(?:(?:will|shall|must|should|may)\s+be|is|are)\s+(?:promptly\s+)?reported\b",
    re.I,
)
_UNPROVEN: Final = re.compile(r"\b(?:possible|alleged|suspected|potential)\b", re.I)
# A new condition or joined predicate may concern the reporter's own default.
_REPORT_NAME: Final = r"(?!(?:if|when|unless|and|or|but|then|that|because)\b)[\w-]+"
_REPORTED_PARTY: Final = rf"{_REPORT_NAME}(?:\s+{_REPORT_NAME}){{0,4}}?"
_OPEN_QUOTE: Final = r"[\"'\u2018\u201c]"
_REPORTS_INVOICE: Final = re.compile(
    r"\b(?:report(?:s|ed)?|state[sd]?|claim(?:s|ed)?|allege[sd]?|confirm(?:s|ed)?"
    rf"|(?:inform(?:s|ed)?|notif(?:y|ies|ied))\s+{_REPORTED_PARTY})"
    # Without "that" or quotation marks, require what looks like a name.
    # "Reports from Hale fail to record the invoice" concerns the reports.
    rf"(?:\s+that\s+{_OPEN_QUOTE}?|(?:\s+|\s*[,:]\s*){_OPEN_QUOTE}|"
    rf"\s+(?=(?:the\s+)?(?-i:[A-Z]))){_REPORTED_PARTY}\s+"
    r"(?P<miss>(?:(?:has|have|had)\s+)?(?:fail(?:s|ed)?|refus(?:es?|ed)|neglect(?:s|ed)?)\s+to"
    r"|(?:does|do|did|has|have|had)\s+not)\s+"
    r"(?:(?:promptly|timely|fully|yet)\s+)?(?P<verb>[a-z]+)\b"
    r"(?=[^.;:,]{0,90}\binvoices?\b)",
    re.I,
)
_OMITTED: Final = re.compile(
    rf"(?:if|when)\s+(?P<actor>{_NAME})\s+"
    r"(?:proceeds?|continues?|performs?|undertakes?|starts?|begins?|carr(?:y|ies)\s+out)\b"
    r"(?P<event>[^.;:]{0,200}?)\s+without\s+(?:first\s+)?(?:giving|sending|providing)\s+"
    rf"(?:such|that)\s+(?P<written>written\s+)?notice\s+to\s+(?:the\s+)?(?P<to>{_NAME})",
    re.I,
)
_COST: Final = re.compile(
    r"(?:pay|bear|be\s+liable\s+for)\s+(?:(?:any|all|the)\s+)?"
    r"(?:resulting\s+(?:costs?|losses|damages)|(?:costs?|losses|damages)\s+"
    r"(?:arising\s+therefrom|incurred\s+as\s+a\s+result))\.?",
    re.I,
)
_ADVISE: Final = re.compile(
    r"(?:notify|(?:give|send|provide)\s+(?P<written>written\s+)?notice\s+to)"
    rf"\s+(?:the\s+)?(?P<to>{_NAME})(?P<writing>\s+in\s+writing)?",
    re.I,
)
_GAP: Final = re.compile(r"(?:,?\s+and\s+[^.;:]{1,180})?\.\s*", re.I)
_COMMAND: Final = re.compile(r"\s+(?:shall|must|will)\s+(?:(?:promptly|immediately)\s+)?", re.I)
_LIMIT: Final = re.compile(
    r"\b(?:unless|except|subject\s+to|provided\s+that|not|never|without|waiv\w*|"
    r"if|when|notif\w*|notice\w*)\b|\n\s*\n",
    re.I,
)


def reported_invoice(text: str, passage: Range, failure: Range) -> bool:
    """Separate a report about an alleged default from a failure to report."""
    for report in _REPORTS_INVOICE.finditer(text, *passage):
        if (
            report.start("miss") < failure[1]
            and failure[0] < report.end("miss")
            and handles_invoice(report["verb"])
        ):
            # "Fails to report that Pike failed to pay" can breach
            # the reporting duty, not the payment duty inside its object.
            return failure[0] >= report.start() or not missed_report(
                text, report.start(), report.end()
            )
    return False


def omitted(text: str, norm: Norm, parties: Parties, actor: str) -> re.Match[str] | None:
    """Read costs expressly triggered by proceeding without giving such notice."""
    if (
        norm.kind != "obligation"
        or not norm.action
        or not _COST.fullmatch(text, *norm.action)
        or not norm.bearer
        or not _COMMAND.fullmatch(text, norm.bearer[1], norm.action[0])
        or norm.exceptions
        or len(norm.conditions) != 1
        or not (event := _OMITTED.fullmatch(text, *norm.conditions[0]))
        or parties.lookup(event["actor"]) != actor
        or _LIMIT.search(event["event"])
        or parties.named_in(*event.span("event"))
    ):
        return None
    recipient = event["to"]
    # A notice can go to an outside professional. Keep an exact repeated
    # title local to these two sentences, without inventing a contract party.
    addressee = parties.lookup(recipient)
    if not addressee and (
        not all(word[0].isupper() for word in recipient.split())
        or any(
            recipient.casefold() == name.casefold()
            for party in parties.entries
            for name in (party.name, *party.aliases)
        )
    ):
        return None  # Unknown description or a name shared by several parties.
    if addressee == actor or recipient.lower() in {"it", "them", "us", "you"}:
        return None
    return event


def required_notice(text: str, norm: Norm, omitted: re.Match[str]) -> bool:
    """Require one adjacent notice to the very same recipient."""
    if (
        norm.kind != "obligation"
        or not norm.action
        or not norm.bearer
        or not _COMMAND.fullmatch(text, norm.bearer[1], norm.action[0])
        or norm.exceptions
        or len(norm.conditions) > 1
        or not 0 < omitted.start() - norm.action[1] <= 200
        or not (notice := _ADVISE.fullmatch(text, *norm.action))
        or notice["to"].casefold() != omitted["to"].casefold()
        or (omitted["written"] and not (notice["written"] or notice["writing"]))
    ):
        return False
    gap = text[norm.action[1] : omitted.start()]
    if not _GAP.fullmatch(gap) or _LIMIT.search(gap):
        return False
    condition = text[slice(*norm.conditions[0])] if norm.conditions else ""
    event = omitted["event"]
    if condition and len(content(condition) & content(event)) < 2:
        return False
    # Allow a repeated list within the same condition. A fresh alternative
    # could put the omission under a different trigger.
    choices = re.search(r"\b(?:and|or)\b", event, re.I)
    return not choices or event[choices.start() :].rstrip(" ,").casefold() in condition.casefold()


@dataclass(frozen=True, slots=True)
class Report:
    """An explicitly named defaulter, or a separate failure to issue the report itself."""

    breaker: Who | None = None
    missed: bool = False


def read(cue: re.Match[str], parties: Parties) -> Report | None:
    """Resolve an express 'breach by Pike' without blaming the person giving notice."""
    text = cue.string
    at = cue.start()
    before = max(0, at - 160)
    report = _REPORT.search(text, before, at)
    that = _THAT.search(text, before, at)
    if (lead := report or that) and missed_report(text, lead.start(), at):
        return Report(missed=True)
    if _PASSIVE.match(text, at) or any(
        m.start() < cue.end() and at < m.end()
        for m in _INCIDENT.finditer(text, max(0, at - 24), cue.end() + 100)
    ):
        return Report()
    if not lead:
        return None
    if _UNPROVEN.search(text, lead.start(), cue.end()):
        return Report()
    named = that or _BY.match(text, at)
    if named and (actor := parties.lookup(named["actor"])):
        return Report(Who((actor,), "named", 0.9))
    return Report()
