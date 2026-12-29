# SPDX-License-Identifier: MIT
"""Reading promises not to contest somebody's rights, and not to sue."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Literal

from .chain import Step, find_chain
from .exclusive import goes_on_after, names_both
from .values import NoChallengeValue


@dataclass(frozen=True, slots=True)
class ChallengeFind:
    """A promise not to contest or sue, and where its words stand."""

    value: NoChallengeValue
    start: int
    end: int


Form = Literal["contest", "sue", "release"]
_LONGEST: Final = 2500
_BREAK: Final = re.compile(r";(?!\s*(?:\(?\w{1,3}\)|or\b|and\b|nor\b))")
_NOT: Final = re.compile(
    r"\b(?:not|never|neither|nor|refrain\s+from|at\s+no\s+time|no\s+(?:party|member))\b",
    re.IGNORECASE,
)
_CONTESTS: Final = re.compile(
    r"\b(?:contest(?:s|ing)?|challeng(?:e|es|ing)|attack(?:s|ing)?|(?<!any\s)(?<!a\s)(?<!the\s)(?<!of\s)(?<!such\s)dispute(?!s?\s+(?:arises?|resol|shall|is|between|with|under))|disputing|impugn|"
    r"oppos(?:e|ing)|question|(?:any\s+)?(?:action|act|thing)\s+inconsistent\s+with)\b",
    re.IGNORECASE,
)
_RIGHTS: Final = re.compile(
    r"\b(?:validity|ownership|title|enforceability|patentability|registrations?|rights?|"
    r"(?:trade)?marks?|patents?|copyrights?|intellectual\s+property|licen[cs]e)\b",
    re.IGNORECASE,
)
_SUES: Final = re.compile(
    r"\b(?:sue|(?:bring|commence|institute|file|assert|petition|join)\b(?=[^.;]{0,120}?"
    r"\b(?:claims?|suits?|actions?|proceedings?|bankruptcy|lawsuits?|litigation)\b))",
    re.IGNORECASE,
)
_PROMISE: Final = re.compile(
    r"\b(?:shall|will|agrees?|covenants?|undertakes?|promises?|must|may)\b", re.IGNORECASE
)
_CONTEST: Final = (Step(_NOT), Step(_CONTESTS, 260, _BREAK), Step(_RIGHTS, 200, _BREAK))
_SUE: Final = (Step(_PROMISE), Step(_NOT, 160, _BREAK), Step(_SUES, 160, _BREAK))
_COVENANT: Final = re.compile(r"\bcovenants?\s+not\s+to\s+sue\b", re.IGNORECASE)
_RELEASES: Final = re.compile(
    r"(?<!this\s)(?<!the\s)(?<!such\s)(?<!general\s)(?<!used\s)\b(?:releases?|discharges?|waives?|forever\s+waive|release\s+and\s+discharge)\b",
    re.IGNORECASE,
)
_CLAIMS: Final = re.compile(
    r"\b(?:any\s+and\s+)?(?:all|whatever)\s+(?:\w+,?\s+){0,3}?(?:claims?|suits|actions|causes\s+of\s+action|"
    r"liabilities|moral\s+rights)\b",
    re.IGNORECASE,
)
_RELEASE: Final = (Step(_RELEASES), Step(_CLAIMS, 160, _BREAK))
# "shall not be questioned", "nothing prevents a party from bringing a claim"
_NOT_THIS: Final = re.compile(
    r"\bnot\s+(?:be\s+)?(?:required|obligat\w+|(?:have\s+)?(?:an?|the)\s+obligation|prevent|limit|prohibit|preclude|restrict|impair|affect)\w*\b"
    r"|\bnothing\b|\brepresents?\s+(?:and\s+warrants?\s+)?that\b|\bno\s+action\b"
    r"|\bbut\s+(?:is\s+)?not\b|\bnot\s+to\s+bring\b(?=[^.;]{0,30}?\bsuit\s+within)"
    r"|\b(?:invalid(?:ity)?|unenforceable|severab\w+|waiver|jurisdiction|venue|settle\w*|"
    r"indemni\w+|jury|defen[cs]es?|forum|amend\w*|consequential|recalled|arbitrat\w+|accounts?\s+receivable)\b"
    r"|\bnot\s+be\s+(?:necessary|obliged|bound)\b|\bunless\s+and\s+until\s+the\s+(?:\w+\s+){0,3}?(?:amount|value|total|sum)\b"
    r"|\bto\s+the\s+(?:best\s+of\s+)?(?:\w+\s+)?knowledge\b",
    re.IGNORECASE,
)
_FEWEST: Final = 8


# Steps in a complaint by staff, and promises not to strike
_STAFF: Final = re.compile(r"\bgriev(?:ances?|ors?)\b|\bstrikes?\b|\block-?outs?\b", re.IGNORECASE)


def find_no_challenge(text: str, start: int, end: int) -> ChallengeFind | None:
    """Return the promise not to contest or sue that a sentence makes."""
    end = min(end, start + _LONGEST)
    if len(text[start:end].split()) < _FEWEST or _STAFF.search(text, start, end):
        return None
    if _NOT_THIS.search(text, start, end):
        return None
    if _PROMISE.search(text, start, end) and (run := find_chain(text, start, end, _CONTEST)):
        return _found("contest", text, start, end, run)
    if plain := _COVENANT.search(text, start, end):
        return _found("sue", text, start, end, plain.span())
    if run := find_chain(text, start, end, _SUE):
        return _found("sue", text, start, end, run)
    if run := find_chain(text, start, end, _RELEASE):
        return _found("release", text, start, end, run)
    return None


def _found(form: Form, text: str, start: int, end: int, run: tuple[int, int]) -> ChallengeFind:
    after = goes_on_after(text, start, end)
    scope = names_both(text, start, min(end, run[0] + 60))
    return ChallengeFind(NoChallengeValue(form, scope, after), *run)
