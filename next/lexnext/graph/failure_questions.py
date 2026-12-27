# SPDX-License-Identifier: MIT
"""Separate a request for remedies from the event that can trigger them."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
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
_MISSED_ACT: Final = re.compile(
    rf"^what\s+happens\s+if\s+(?:{_PARTY}|someone|somebody)\s+"
    r"(?:(?:(?:has|have|had)\s+)?(?:fail(?:s|ed)?\s+to|never)|can(?:['\u2019]t|\s*not)|"
    r"(?:do|does|did|has|have|had)(?:n['\u2019]t|\s+not))\s+([^\W\d_]+)\b",
    re.I,
)
# “Pike submits the report late” and “Pike gives written notice late”
# have an active subject. “Pike reports arrive late” can use Pike only as
# a modifier, so look for an inflected verb followed by an apparent object.
PREDICATE: Final = re.compile(
    r"(?:never\b|failed\s+to\b|(?:was|were|had)(?:n['\u2019]t|\s+(?:not|never|failed))\b"
    r"|[^\W\d_]+(?:s|ed)\s+"
    r"(?:(?:an?|the|its|our|their|your|all|any|each|every|some|[^\W\d_]+(?:ed|en|ly))\s+"
    r"\w+|[^\W\d_]{3,}s)\b(?=[^?;]*\blate\b))",
    re.I,
)
_CAN_DO: Final = rf"what\s+(?:can|could|may|should)\s+{_PARTY}\s+do"
_REQUEST: Final = re.compile(
    rf"""(?:
       what(?:\s+(?:happens?|follows)(?:\s+to\s+{_PARTY})?)?
      |{_CAN_DO}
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
LATE_CHARGE: Final = re.compile(
    r"\blate[-\s]+(?:payment[-\s]+)?(?:fees?|charges?|penalt(?:y|ies)|interest)\b", re.I
)
_FEE_PAYMENT: Final = re.compile(
    r"\b(?:pays?|paid|paying|settles?|settled)\s+(?:(?:the|an?|any|all|its|every|such)\s+){0,2}$",
    re.I,
)
_NEGATED: Final = re.compile(
    r"\b(?:not|never|cannot|\w+n['\u2019]t)\s+(?:(?:been|be|ever|have|actually)\s+){0,2}"
    r"(?:fail(?:s|ed|ing)?|miss(?:es|ed)?|default(?:s|ed)?|breach(?:es|ed)?|in\s+(?:default|breach)|"
    r"late|overdue|unable|uncured|unremedied|not|refus(?:e|es|ed)|forget|forgot)\b"
    r"|\bfail(?:s|ed)?\s+(?:not\s+to|to\s+not)\b",
    re.I,
)
_FAILURE: Final = re.compile(
    r"\b(?:fails?|failed|miss(?:es|ed)?|late"
    r"|overdue|breach(?:es|ed)?|defaults?|"
    r"cannot|never|not(?!\s+(?:only|later|more|less|fewer)\b)|\w+n['\u2019]t)\b",
    re.I,
)
_UNCURED: Final = re.compile(r"\b(?:(?:remains?|remained)\s+)?(?:uncured|unremedied)\b", re.I)
_OMISSION: Final = re.compile(
    r"\b(?:refus(?:es?|ed)|forgets?|forgot|neglect(?:s|ed)?|(?:is|are|was|were)\s+unable"
    r"|never\s+manages?|(?:is|are|was|were)\s+late)\s+to\s+",
    re.I,
)


@dataclass(frozen=True, slots=True)
class Event:
    """The event to look for and, if asked, the party seeking a remedy."""

    question: str
    remedy_for: str | None = None
    unclear: str | None = None


def problem(question: str) -> str | None:
    """Refuse to read a negated failure as a failure."""
    cut = CUE.search(question)
    if cut and _NEGATED.search(question, cut.end()):
        return "The question negates a possible failure. State which event occurred."
    if (
        cut
        and re.match(r"^what\s+(?:happens?|follows|if)\b", question, re.I)
        and paid_charge(question[cut.end() :])
    ):
        return "The question describes paying a late charge. Specify which duty was missed."
    return None


def paid_charge(event: str) -> bool:
    """Check a positive condition, including one read from a previously saved graph."""
    fee = LATE_CHARGE.search(event)
    return bool(fee and _FEE_PAYMENT.search(event, 0, fee.start()) and not _failed(event))


def missed_act(text: str) -> str | None:
    """Read one explicit failed act after the question and actor are normalized."""
    match = _MISSED_ACT.match(text)
    if not match or re.search(r"\b(?:and|or|but|if|when|unless)\b", text[match.end() :], re.I):
        return None
    return match[1].lower()


def omission(actor: str, action: str, names: Mapping[str, str | None]) -> tuple[str, str] | None:
    """Rephrase a missed act only for a recognised name or an ordinary pronoun."""
    name = actor.lower().removeprefix("the ")
    if name not in names and name not in {"i", "we", "it", "they", "someone", "you"}:
        return None
    fail = "fail" if name in {"i", "we", "they", "you"} else "fails"
    return f"What happens if {actor} {fail} to {action.strip()}?", action.partition(" ")[0]


def condition_words(text: str) -> str:
    """Compare negative conditions such as “remains uncured” and “is not cured”."""
    return _UNCURED.sub("not cured", _OMISSION.sub("fails to ", text, count=1))


def _failed(event: str) -> bool:
    return bool(_OMISSION.search(event) or _FAILURE.search(LATE_CHARGE.sub("fee", event)))


_PERFORMANCE: Final = re.compile(r"what(?:\s+(?:happens?|follows))?", re.I)
_PAYMENT: Final = re.compile(r"\b(?:pay(?:s|ing)?|paid)\b", re.I)
_AFTER_DUE: Final = re.compile(
    r"\b(?:(?:after|past)\s+(?:(?:the|its)\s+)?(?:due\s+date|deadline)|past\s+due)\b", re.I
)


def ordinary_payment(condition: str) -> bool:
    """Recognise payment without an indication that it was missed or late."""
    return bool(
        _PAYMENT.search(condition) and not _failed(condition) and not _AFTER_DUE.search(condition)
    )


def asks_about_payment(command: str, condition: str) -> bool:
    """Read “What if Pike pays?” as a condition for an act in the contract."""
    return bool(_PERFORMANCE.fullmatch(command.strip(" ,;?.")) and ordinary_payment(condition))


def asks_permission(command: str, condition: str) -> bool:
    """Read a positive condition as a request for the first party's permitted actions."""
    if _failed(condition):
        return False
    return bool(re.fullmatch(_CAN_DO, command.rstrip(" ,;?."), re.I))


def focus(
    question: str,
    cut: re.Match[str],
    names: Mapping[str, str | None],
    known: str,
    asked_by: str | None,
) -> Event | None:
    """Read 'What can A do if B fails?' as a request for A's remedies for B's failure."""
    if cut.start():
        request = question[: cut.start()].rstrip(" ,;")
        event = question[cut.end() :]
    elif then := _THEN.search(question, cut.end()):
        request = question[then.end() :].rstrip(" ?.")
        event = question[cut.end() : then.start()]
    else:
        return None
    if not event or CUE.search(event):
        return None
    unclear = None
    holder = None
    if known:
        pattern = rf"(?<!\w){known}(?!\w)"
        if match := re.search(pattern, request, re.I):
            holder = names.get(match[0].lower())
            if holder is None:
                unclear = match[0]
            request = request[: match.start()] + "it" + request[match.end() :]
    if not _REQUEST.fullmatch(request):
        return None
    if not holder and re.search(r"\b(?:we|I|us|me|our|my)\b", request, re.I):
        holder = asked_by
    # "What happens to us?" asks about exposure, not what we may enforce.
    if re.search(r"\b(?:happens?|follows|penalt(?:y|ies)|consequences?)\b", request, re.I):
        holder = None
    if cut["by"]:
        # "A failure by the Seller to sign" identifies who should have signed.
        if not known or not (who := re.match(rf"(?:the\s+)?({known})\s+to\s+", event, re.I)):
            return None
        event = f"{who[1]} fails to {event[who.end() :]}"
    elif not _failed(event):
        return None
    else:
        # Keep the subject and the act together even in "Orla forgot to sign".
        event = _OMISSION.sub("fails to ", event, count=1)
    return Event(f"What happens if {event}", holder, unclear)
