# SPDX-License-Identifier: MIT
"""Separate contract defaults, reportable incidents and failures to give notice."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from .breach_topics import missed_report
from .who import Parties, Who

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
