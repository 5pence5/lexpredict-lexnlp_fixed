# SPDX-License-Identifier: MIT
"""Separate a request for remedies from the event that can trigger them."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Final

CUE: Final = re.compile(
    r"\b(?:if|when|(?P<by>(?:of|from|for)\s+(?:(?:a|the)\s+)?failure\s+by))\s+", re.I
)
_THEN: Final = re.compile(
    r"[,;]\s*(?=(?:what|which|how|is|are|do|does|can|could|may|will)\b)", re.I
)
# A named party in these questions asks what follows. Only the party in the
# event can owe the original duty. Keep requests for specific acts intact.
_PARTY: Final = r"(?:(?:the\s+)?it|we|you|I|they|us|me|them)"
_REQUEST: Final = re.compile(
    rf"""(?:
       what(?:\s+(?:happens?|follows)(?:\s+to\s+{_PARTY})?)?
      |what\s+(?:can|could|may|should)\s+{_PARTY}\s+do
      |how\s+(?:is|are)\s+{_PARTY}\s+protected
      |(?:what|which)\s+(?:remedies|options|recourse|penalt(?:y|ies)|consequences?)
        (?:\s+(?:
              (?:do|does|can|could|may)\s+{_PARTY}\s+(?:have|seek|pursue|claim|use)
             |(?:is|are)\s+available(?:\s+to\s+{_PARTY})?
             |appl(?:y|ies)|follow(?:s)?))?
      |what\s+(?:is|are)\s+(?:the|our|my|their|(?:the\s+)?it['\u2019]s)\s+
        (?:options|remedies|recourse|consequences?|penalt(?:y|ies))
      |(?:is|are)\s+there\s+(?:a|any)\s+(?:penalt(?:y|ies)|consequences?|remed(?:y|ies))
    )""",
    re.I | re.X,
)
# Wholly ordinary conditions, like "What can Orla do if Pike pays?", are
# not evidence of a failure. Nor is "if Pike notifies the inspectors".
_FAILURE: Final = re.compile(
    r"\b(?:fails?|failed|miss(?:es|ed)?|late(?!\s+(?:fees?|charges?|penalt(?:y|ies))\b)"
    r"|overdue|breach(?:es|ed)?|defaults?|"
    r"cannot|never|not(?!\s+(?:only|later|more|less|fewer)\b)|\w+n['\u2019]t)\b",
    re.I,
)
_OMISSION: Final = re.compile(
    r"\b(?:refus(?:es?|ed)|forgets?|forgot|neglect(?:s|ed)?|(?:is|are|was|were)\s+unable"
    r"|never\s+manages?|(?:is|are|was|were)\s+late)\s+to\s+",
    re.I,
)


def focus(
    question: str, cut: re.Match[str], names: Mapping[str, str | None], known: str
) -> tuple[str, str | None]:
    """Read 'What can A do if B fails?' like 'What happens if B fails?'."""
    if cut.start():
        request = question[: cut.start()].rstrip(" ,;")
        event = question[cut.end() :]
    elif then := _THEN.search(question, cut.end()):
        request = question[then.end() :].rstrip(" ?.")
        event = question[cut.end() : then.start()]
    else:
        return question, None
    if not event or CUE.search(event):
        return question, None
    unclear = None
    if known:
        pattern = rf"(?<!\w){known}(?!\w)"
        for match in re.finditer(pattern, request, re.I):
            if names.get(match[0].lower()) is None:
                unclear = match[0]
                break
        request = re.sub(pattern, "it", request, flags=re.I)
    if not _REQUEST.fullmatch(request):
        return question, None
    if cut["by"]:
        # "A failure by the Seller to sign" identifies who should have signed.
        if not known or not (who := re.match(rf"(?:the\s+)?({known})\s+to\s+", event, re.I)):
            return question, None
        event = f"{who[1]} fails to {event[who.end() :]}"
    else:
        # Keep the subject and the act together even in "Orla forgot to sign".
        event = _OMISSION.sub("fails to ", event, count=1)
    if not _FAILURE.search(event):
        return question, None
    return f"What happens if {event}", unclear
