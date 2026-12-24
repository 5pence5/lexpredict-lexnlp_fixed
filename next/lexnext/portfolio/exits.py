# SPDX-License-Identifier: MIT
"""Finds who may end a contract without giving a reason, and with how much notice.

A right to end counts only when nothing has to go wrong first. "May terminate on a
material breach" is left out, and so is "may terminate if the Buyer is insolvent".
"""

# ruff: noqa: RUF001  # contracts use curly quotes
from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Final

from lexnext.core.model import Span

_ENDS: Final = r"(?:terminat\w+|cancel(?:s|led|ed|lable|able|ling|ing|lation)?|determine)"
_CONTRACT: Final = (
    r"(?:agreement|contract|lease|licen[cs]e|engagement|appointment|term|employment|"
    r"arrangement|deed|tenancy|services?|franchise|sow|order|hereof|hereunder)"
)
_RIGHT: Final = re.compile(
    rf"""\b(?:may|shall\s+be\s+(?:entitled|able|free)\s+to|(?:has|have|had|reserves?|retains?)\s+(?:\w+\s+){{0,2}}(?:right|option)|
    entitled\s+to|can|at\s+liberty\s+to|wish(?:es|ing)\s+to|elects?\s+to)\b[^.;]{{0,160}}?\b{_ENDS}\b
    |\b(?:is|be)\s+(?:earlier\s+|sooner\s+)?(?:terminable|terminated|cancel(?:l?ed|l?able))\b
    |\btermination\s+by\s+(?:either|any|the)\b
    |\bcancell?able\b|\bterminable\b
    |\b(?:until|unless)\b[^.;]{{0,80}}\b(?:terminat\w+|cancel\w+)\s+(?:by|upon|on|at)\b
    |\b(?:termination|cancell?ation)\s+for\s+convenience\b
    |\b(?:notice|decision)\s+(?:\w+\s+){{0,6}}(?:of\s+termination|to\s+terminate)\b
    |\bwithdraw\s+from\s+(?:this|the)\s+(?:agreement|contract|joint\s+venture)\b""",
    re.IGNORECASE | re.VERBOSE,
)
_FREELY: Final = re.compile(
    r"""\bwithout\s+(?:any\s+|good\s+|giving\s+(?:any\s+)?)?(?:cause|reason|fault)\b|\bfor\s+(?:its\s+|their\s+|his\s+|her\s+|\w+['’]s\s+)?(?:own\s+)?convenience\b
    |\bfor\s+(?:any|no|whatever|whatsoever)\s+(?:or\s+no\s+)?(?:other\s+)?(?:lawful\s+)?reason\b|\bwith\s+or\s+without\b
    |\b(?:sole|absolute|own|its|their)\s+(?:and\s+\w+\s+)?(?:discretion|option|election)\b|\bat\s+will\b|\bat\s+the\s+discretion\s+of\b""",
    re.IGNORECASE | re.VERBOSE,
)
_NOTICE: Final = re.compile(
    r"""\bat\s+any\s+time\b
    |\b(?:up)?on\b(?!\s+(?:the\s+)?(?:occurrence|receipt|expir|terminat))[^.;]{0,90}\bnotice\b
    |\b(?:by|with|after|giv(?:e|es|ing)|providing|serving|following|at\s+least)\b[^.;]{0,90}\bnotice\b
    |\bnotice\s+(?:\w+\s+){0,3}(?:of\s+termination|to\s+terminate)\b
    |\bdays?['’]?\s+(?:\w+\s+){0,4}notice\b""",
    re.IGNORECASE | re.VERBOSE,
)
# Something has to happen first. "If" alone is not enough: "if it wishes to terminate".
_CAUSE: Final = re.compile(
    r"""\b(?:breach\w*|defaults?|defaulted|defaulting|insolv\w*|bankrupt\w*|fails?|failure|failed|cure[ds]?|remed(?:y|ied)|for\s+cause|misconduct|force\s+majeure
    |liquidat\w*|receiver\w*|change\s+(?:of|in)\s+control|infring\w*|unable|illegal\w*|unlawful\w*|violat\w*|death|dies|disab\w*|dissol\w*|material(?:ly)?\s+advers\w*
    |suspen(?:d|ds|ded|sion)|damaged|destroy\w*|condemn\w*|in\s+the\s+event\s+(?:that|of)|in\s+case\s+of|ceases?|non-?payment|not\s+paid|unpaid|disapprov\w*|regulat\w+\s+(?:action|authorit\w+))\b
    |\bif\s+(?!it\b|a\s+party\s+wish|either\s+party\s+(?:wish|elect|desire)|(?:the\s+)?\w+\s+(?:wish|elect|desire|so\s+elect))""",
    re.IGNORECASE | re.VERBOSE,
)
# Even "in its sole discretion" is no free choice when the sentence opens with a condition.
_CONDITION: Final = re.compile(
    r"^\W*(?:\w+,?\s+){0,4}?(?:if|whenever|should|where|in\s+the\s+(?:event|case))\b"
    r"|\b(?:if|should|in\s+the\s+(?:event|case)\s+(?:of|that))\b(?!\s+(?:it|a\s+party)\s+(?:wish|elect|desire|so\b))[^.;]{0,200}"
    r"\b(?:breach\w*|default\w*|insolv\w*|bankrupt\w*|fail\w*|terminate\s+for|not\s+(?:been\s+)?met|ceases?)\b",
    re.IGNORECASE,
)
# What ends is something else than the contract, or it is about renewing.
_OTHER: Final = re.compile(
    r"""\b(?:insurance|polic(?:y|ies)\s+(?:shall|may|will|must)|not\s+(?:be\s+)?(?:terminat|cancel|renew)\w*|(?:non-?|not\s+to\s+)renew\w*|surviv\w*|purchase\s+orders?|coverage
    |mutual(?:ly)?|(?:automatically\s+)?(?:renew|prolong|extend)\w*\b.{0,220}\bunless|unless\b.{0,200}\b(?:continue|renew|extend|prolong)\w*|less\s+than
    |notice\b[^.;]{0,80}\b(?:will|shall|must)\s+be\s+(?:sent|in\s+writing|deemed|delivered|given)|other\s+communications?|notice\s+of\s+termination\s+is
    |(?:after|following|upon|on)\s+(?:the\s+|any\s+|such\s+)?(?:expir\w+\s+or\s+|early\s+)?termination|unless\s+(?:earlier|sooner)\s+terminated\s+(?:in\s+accordance|pursuant|as\s+provided|under|by\s+(?:either|the)\s+part\w+\s+(?:in\s+accordance|pursuant|as)))\b""",
    re.IGNORECASE | re.VERBOSE,
)
_NOT_ALLOWED: Final = re.compile(
    r"\b(?:may|shall|can|will)\s+(?:not|only)\b[^.;]{0,30}\b(?:terminat|cancel)|\bneither\s+party\b|\bno\s+(?:right|party)\b|\bhas\s+no\b",
    re.IGNORECASE,
)
_WHO: Final = re.compile(
    r"\b(?P<both>either\s+(?:party|of\s+the\s+parties)|any\s+(?:party|of\s+the\s+parties)|each\s+party|both\s+parties|"
    r"one\s+party|a\s+party|(?:either|any)\s+\w+\s+party)\b",
    re.IGNORECASE,
)
_LEADS_IN: Final = re.compile(r"(?::|—|–|\bfollowing)\s*$")
_NAMES_IT: Final = re.compile(rf"\b{_CONTRACT}\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Exit:
    """One right to end the contract without a reason."""

    span: Span
    """The sentence, or the item of a list."""
    lead: Span | None
    """The words that introduce the list it stands in."""
    either: bool
    """Whether the text gives it to every party."""
    sure: bool
    """Whether the text says that no reason is needed. Otherwise it only names none."""


def find_exits(text: str, sentences: Sequence[Span]) -> Iterator[Exit]:
    """Yield the rights to end the contract that need no reason, in text order."""
    lead: Span | None = None
    for span in sentences:
        words = " ".join(text[span.start : span.end].split())
        intro = " ".join(text[lead.start : lead.end].split()) if lead else ""
        whole = f"{intro} {words}" if intro else words
        yield from _judge(span, lead, words, whole)
        if _LEADS_IN.search(words[-40:]) and len(words) < 600:
            lead = span if _RIGHT.search(words) else None
        elif words.endswith("."):
            lead = None


def _judge(span: Span, lead: Span | None, words: str, whole: str) -> Iterator[Exit]:
    if not _RIGHT.search(whole) or not _NAMES_IT.search(whole):
        return
    pieces = _pieces(words)
    for piece in pieces:
        opening = "" if piece is pieces[0] else f"{pieces[0]} "
        said = f"{whole[: len(whole) - len(words)]}{opening}{piece}"
        right = _RIGHT.search(said)
        if right is None or _OTHER.search(piece) or _NOT_ALLOWED.search(piece):
            continue
        if piece.rstrip().endswith(":") or _CONDITION.search(piece):
            continue
        freely = _FREELY.search(piece)
        if not freely and (_CAUSE.search(piece) or not _NOTICE.search(piece)):
            continue
        yield Exit(span, lead, _WHO.search(said) is not None, freely is not None)
        return


def _pieces(words: str) -> list[str]:
    """Split a sentence at semicolons and at the letters of a list inside it."""
    return [
        p for p in re.split(r";|(?<=[,;:])\s*(?:and|or)?\s*(?=\(?[a-z0-9]{1,4}\)\s)", words) if p
    ]
