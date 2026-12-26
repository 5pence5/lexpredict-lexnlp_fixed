# SPDX-License-Identifier: MIT
"""Tell a breach of a whole clause from a failure to perform one act named in it."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from .facts import Range, Term
from .words import IS_BROKEN, NO_DUTY, NO_FAILURE, NOT_AGREED

# "This clause 3" already says which clause. Leave numbered references alone.
LOCAL: Final = re.compile(r"\bthis\s+(?:clause|section|paragraph)\b(?!\s*(?:\d|\([a-z0-9]))", re.I)
COLLECTIVE: Final = re.compile(
    r"\b(?:covenants|obligations|undertakings|duties|provisions|requirements)\b", re.I
)
# "Any breach of the foregoing warranties" is limited to those warranties.
EARLIER: Final = re.compile(
    r"\b(?:foregoing|preceding|above|aforesaid)\s+(?:representations?|warrant(?:y|ies)"
    r"|covenants?|obligations?|undertakings?|restrictions?|promises?|provisions?|requirements?)\b",
    re.I,
)
# All the words between the failure and the reference must be generic.
# "Fail to perform the obligations arising under the terms of ..." qualifies.
# "Fail to perform the reporting obligations under ..." does not.
_WHOLE: Final = re.compile(
    r"\b(?:breach(?:es|ed|ing)?|breaks?|violat(?:e[sd]?|ion)|contraven(?:e[sd]?|tion)"
    r"|non-?(?:observance|compliance|performance)"
    r"|(?:fail(?:s|ed|ure|ing)?\s+to|(?:do|does|did|has|have)\s+not)\s+"
    r"(?:comply|complied|perform(?:ed)?|observ(?:e|ed)|meet|met|fulfil(?:l|led)?))"
    r"(?:\s+(?:the|all|any|each|every|of|in|to|its|their|a|an|and|or|with|this|arising|under"
    r"|non-?observance|obligations?|dut(?:y|ies)|covenants?|undertakings?|requirements?"
    r"|provisions?|terms?|conditions?|set|out|forth|contained|imposed|by)){0,16}\s*$",
    re.I,
)
_NARROW: Final = re.compile(
    r"\s*(?:relating\s+to|concerning|as\s+to|in\s+respect\s+of|regarding|to\s+the\s+extent)\b",
    re.I,
)


def whole(before: str, after: str) -> bool:
    """Return whether the failure names the clause without selecting a particular duty."""
    if _NARROW.match(after):
        return False
    return bool(_WHOLE.search(before) or IS_BROKEN.match(after))


# Only a defined failure can carry the cause of a remedy from another sentence.
# A notice period, interest rate or remedy whose name mentions default cannot.
_EVENT: Final = re.compile(r"\b(?:default|breach|failure|violation|event)\b\W*$", re.I)
_PROCEDURE: Final = re.compile(r"\b(?:notice|rate|period|interest|date|remed(?:y|ies))\b", re.I)
_NAMES_FAILURE: Final = re.compile(
    r"\b(?:fail(?:s|ed|ing|ure)?\s+to|does\s+not|did\s+not|do\s+not|"
    r"breach(?:es|ed)?\s+(?:of\s+)?(?:any|the|its|this|clause|section|paragraph|article)\b|"
    r"non-?(?:payment|compliance|performance)|violat(?:e[sd]?|ion)\s+of)\b",
    re.I,
)
# Some definitions start after a comma or a line break in the sentence
# that defines them. Keep the lead, stopping at a sentence or list boundary.
_END: Final = re.compile(r"(?<=[.;!?])\s+|\n\s*\n(?!\s*\(\d+\))")
_INVOKES: Final = re.compile(
    r"\b(?:upon|after|on|following|during|by\s+reason\s+of|in\s+(?:the\s+)?(?:event|case)\s+of"
    r"|if|when|where|once|while"
    r"|(?P<cure>(?:fail(?:s|ed|ing|ure)?\s+to|do(?:es)?\s+not)\s+(?:cure|remedy|rectify|correct))"
    r"|(?:give|deliver|send|provide|issue)\s+(?:an?\s+)?(?:written\s+)?notice\s+of)"
    r"\s+(?:(?:an?|the|such|any|each)\s+)?$",
    re.I,
)
_NEGATED: Final = re.compile(
    r"\b(?:unless|except|without|never|no|not)\s+(?:in\s+)?(?:the\s+)?"
    r"(?:event\s+of\s+|occurrence\s+of\s+)?(?:an?\s+|any\s+)?$",
    re.I,
)
_NOT_ACTIVE: Final = re.compile(
    r"\s+(?:by\s+(?:\w+\s+){1,4}?)?(?:(?:if|when)\s+it\s+)?"
    r"(?:notice|interest|rate|period|date|certificate|costs?|fees?|remed(?:y|ies)"
    r"|(?:has|have|is|was|does|shall|will)\s+(?:not|never)"
    r"(?!\s+(?:been\s+)?(?:cured|remedied|corrected))"
    r"|(?:(?:has|have)\s+been|is|was)\s+(?:cured|remedied|corrected|waived|found\s+not\s+to\s+exist)"
    r"|never\s+occurs?)\b",
    re.I,
)
_UNCURED: Final = re.compile(
    r"\s+(?:(?:has|have|is|was|are)\s+not\s+(?:been\s+)?(?:cured|remedied|corrected)"
    r"|remains?\s+(?:uncured|unremedied))\b",
    re.I,
)
_CURE_LEAD: Final = re.compile(
    r"\b(?:if|when|where|once|while|after|unless|except)\s+[^,.;:!?]{1,80}$", re.I
)
_BY: Final = re.compile(r"\s+by\s+[^,.;:!?]{1,80}", re.I)
_MAKE_PAYMENT: Final = re.compile(
    r"^\W*make\s+(?:(?:an?|the|any|all|each|its|their|such|one|initial|final|minimum|scheduled"
    r"|annual|monthly|quarterly|weekly|daily|timely|full|partial|advance|instalment|installment)"
    r"\s+){0,3}payments?\b",
    re.I,
)


@dataclass(frozen=True, slots=True)
class Invocation:
    """A passage referring to a defined failure and the definitions it relies on."""

    trigger: Range
    path: tuple[Range, ...]


def definition(text: str, term: Term) -> Range | None:
    """Keep the failure a term names, with its original lead and exact offsets."""
    if not _EVENT.search(term.term) or _PROCEDURE.search(term.term) or term.end - term.start > 1200:
        return None
    start = max(0, term.start - 500)
    for boundary in _END.finditer(text, start, term.end):
        if boundary.end() > term.start:
            break
        start = boundary.end()
    end = term.end
    while end < min(term.end + 3, len(text)) and text[end] in "\u201d\u2019\"')":
        end += 1
    said = text[start:end]
    if NO_FAILURE.search(said) or NO_DUTY.search(said) or NOT_AGREED.search(said):
        return None
    if not (_NAMES_FAILURE.search(said) or _UNCURED.search(said)):
        return None
    return start, end


def invocation(text: str, place: Range, use: Range, *, cure_only: bool) -> Range | None:
    """Recognize an event being invoked or left uncured, not a casual mention."""
    before, after = text[place[0] : use[0]], text[use[1] : place[1]]
    match = _INVOKES.search(before)
    if not match or _NEGATED.search(before):
        return None
    if cure_only and not match["cure"] and not _UNCURED.match(after):
        return None
    if _NOT_ACTIVE.match(after) or _NEGATED.search(before[: match.start()]):
        return None
    # With no extracted condition, the invocation itself supplies the evidence.
    # Keep the party in "if A fails to cure ..." and "... Default by A".
    start, end = place[0] + match.start(), use[1]
    if match["cure"] and (lead := _CURE_LEAD.search(text, max(0, start - 100), start)):
        if re.match(r"(?:unless|except)\b", lead[0], re.I):
            return None
        start = max(place[0], lead.start())
    if tail := _BY.match(after) or _UNCURED.match(after):
        end += len(tail[0].rstrip())
    return start, end


def makes_payment(action: str) -> bool:
    """Recognize the active counterpart of 'a payment shall be made'."""
    return bool(_MAKE_PAYMENT.match(action))
