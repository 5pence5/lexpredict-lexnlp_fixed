# SPDX-License-Identifier: MIT
"""Reading a sentence that a model says states a rule.

The rules must both find a sentence and read it, so they are strict. Here the sentence is known,
so a few plain words decide the value, and what they do not settle is left out.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from .audit import covers_in
from .control import find_change_of_control
from .exclusive import goes_on_after, how_long, names_both
from .insurance import cover_in
from .law import named_laws, place_in
from .rights import notice_near
from .term import Lasting
from .values import (
    AssignmentValue,
    AuditValue,
    ChangeOfControlValue,
    ExclusivityValue,
    FirstRefusalValue,
    InsuranceValue,
    LawValue,
    NoChallengeValue,
    NonCompeteValue,
    NonSolicitValue,
    OwnershipValue,
    RenewalValue,
    TerminationValue,
)

type Scope = Literal["both", "one"]


def _has(words: str) -> Callable[[str], bool]:
    pattern = re.compile(words, re.IGNORECASE)
    return lambda text: pattern.search(text) is not None


_CONSENT: Final = _has(r"\b(?:consent|approv\w+|permission|agreement\s+of|agreed\s+(?:to\s+)?in)\b")
_NOT: Final = _has(r"\b(?:not|neither|nor|no|never|void|prohibited|non-?(?:assign|transfer)able)\b")
_EITHER: Final = _has(r"\b(?:either|each|both|neither|any|a)\s+(?:of\s+the\s+)?part(?:y|ies)\b")
_BY_ITSELF: Final = _has(r"\bautomatic\w*|\bunless\b|\bsuccessive\b|\bcontinue\b")
_TOGETHER: Final = _has(r"\bmutual\w*|\bagree(?:d|ment|s)?\b|\bparties\s+may\b|\bby\s+both\b")
_NO_MORE: Final = _has(r"\b(?:not|no)\b[^.;]{0,40}\b(?:renew|exten)\w*")
_AGAIN: Final = _has(
    r"\b(?:successive|periods|terms|each\s+(?:year|anniversary)|year\s+to\s+year)\b"
)
_STAFF: Final = _has(
    r"\b(?:employ\w*|staff|personnel|hir(?:e|ing)|recruit\w*|consultants?|workers?)\b"
)
_CUSTOMERS: Final = _has(r"\b(?:customers?|clients?|accounts?|suppliers?|vendors?|business)\b")
_ASSIGNS: Final = _has(r"\bhereby\s+(?:\w+\s+){0,3}?(?:assign|transfer|convey)")
_FOR_HIRE: Final = _has(r"\bfor\s+hire\b")
_PROMISES: Final = _has(
    r"\b(?:shall|will|agrees?\s+to)\s+(?:\w+\s+){0,3}?(?:assign|transfer|convey|execute)"
)
_RELEASES: Final = _has(r"\breleas\w*|\bdischarg\w*|\bwaiv\w*|\bacquit\w*")
_CONTESTS: Final = _has(r"\b(?:contest|challenge|dispute|question|attack|oppose)\w*")
_MATCHES: Final = _has(r"\bmatch\w*|\bsame\s+terms\b")
_NEGOTIATES: Final = _has(r"\bnegotiat\w*")
_REFUSES: Final = _has(r"\brefusal\b")
_BUYS: Final = _has(
    r"\b(?:purchase|buy|procure|source|obtain)\b[^.;]{0,80}\b(?:only|exclusively|solely|all)\b"
)
_GRANTS: Final = _has(r"\bexclusive\b|\bsole\b")
_NAMED_TOO: Final = _has(r"\badditional\s+(?:named\s+)?insured|\bnamed\s+insured|\bloss\s+payee")


@dataclass(frozen=True, slots=True)
class _Said:
    """A sentence in its contract, and the lengths of time that the contract names."""

    text: str
    start: int
    end: int
    lengths: Sequence[Lasting]

    @property
    def place(self) -> tuple[str, int, int]:
        return self.text, self.start, self.end

    @property
    def words(self) -> str:
        return self.text[self.start : self.end]

    @property
    def scope(self) -> Scope:
        return "both" if _EITHER(self.words) else names_both(*self.place)


def _law(said: _Said) -> LawValue | None:
    named = (value for value, *_ in named_laws(*said.place) if value.name)
    return next(named, None) or place_in(*said.place)


def _renewal(said: _Said) -> RenewalValue:
    words = said.words
    how: Literal["automatic", "optional", "agreed", "none"] = "optional"
    if _NO_MORE(words) and not _BY_ITSELF(words):
        how = "none"
    elif _BY_ITSELF(words):
        how = "automatic"
    elif _TOGETHER(words):
        how = "agreed"
    return RenewalValue(how, repeats=_AGAIN(words))


def _assignment(said: _Said) -> AssignmentValue:
    words = said.words
    rule: Literal["consent", "free", "barred"] = (
        "consent" if _CONSENT(words) and _NOT(words) else "barred" if _NOT(words) else "free"
    )
    return AssignmentValue(rule, said.scope)


def _termination(said: _Said) -> TerminationValue:
    notice = notice_near(said.lengths, *said.place)
    return TerminationValue(said.scope, notice.value if notice else None)


def _control(said: _Said) -> ChangeOfControlValue:
    found = find_change_of_control(*said.place)
    return found.value if found else ChangeOfControlValue("other", said.scope)


def _exclusivity(said: _Said) -> ExclusivityValue:
    words = said.words
    return ExclusivityValue(
        "purchase" if _BUYS(words) else "rights" if _GRANTS(words) else "others"
    )


def _non_compete(said: _Said) -> NonCompeteValue:
    lasts = how_long(said.lengths, *said.place)
    after = goes_on_after(*said.place)
    return NonCompeteValue(said.scope, after, lasts.value if lasts else None)


def _non_solicit(said: _Said) -> NonSolicitValue:
    words = said.words
    lasts = how_long(said.lengths, *said.place)
    whom: list[Literal["staff", "customers"]] = []
    if _STAFF(words):
        whom.append("staff")
    if _CUSTOMERS(words):
        whom.append("customers")
    after = goes_on_after(*said.place)
    return NonSolicitValue(tuple(whom), said.scope, after, lasts.value if lasts else None)


def _refusal(said: _Said) -> FirstRefusalValue:
    words = said.words
    form: Literal["refusal", "offer", "negotiation", "match"] = (
        "refusal"
        if _REFUSES(words)
        else "match"
        if _MATCHES(words)
        else "negotiation"
        if _NEGOTIATES(words)
        else "offer"
    )
    return FirstRefusalValue(form)


def _audit(said: _Said) -> AuditValue:
    notice = notice_near(said.lengths, *said.place)
    return AuditValue(
        said.scope,
        covers_in(said.text, said.start, said.start, said.end),
        notice.value if notice else None,
    )


def _insurance(said: _Said) -> InsuranceValue:
    return InsuranceValue(said.scope, cover_in(*said.place), _NAMED_TOO(said.words))


def _ownership(said: _Said) -> OwnershipValue:
    words = said.words
    how: Literal["assigned", "promised", "for_hire", "owned"] = (
        "assigned"
        if _ASSIGNS(words)
        else "for_hire"
        if _FOR_HIRE(words)
        else "promised"
        if _PROMISES(words)
        else "owned"
    )
    return OwnershipValue(how, said.scope)


def _challenge(said: _Said) -> NoChallengeValue:
    words = said.words
    form: Literal["contest", "sue", "release"] = (
        "release" if _RELEASES(words) else "contest" if _CONTESTS(words) else "sue"
    )
    return NoChallengeValue(form, said.scope, goes_on_after(*said.place))


_READERS: Final[Mapping[str, Callable[[_Said], object | None]]] = {
    "contract.law": _law,
    "contract.renewal": _renewal,
    "contract.assignment": _assignment,
    "contract.termination": _termination,
    "contract.change_of_control": _control,
    "contract.exclusivity": _exclusivity,
    "contract.non_compete": _non_compete,
    "contract.non_solicit": _non_solicit,
    "contract.first_refusal": _refusal,
    "contract.audit": _audit,
    "contract.insurance": _insurance,
    "contract.ip_ownership": _ownership,
    "contract.no_challenge": _challenge,
}
READ_LOOSELY: Final = frozenset(_READERS)
"""The kinds that can be read once the sentence is known."""


def read_loosely(
    kind: str, text: str, start: int, end: int, lengths: Sequence[Lasting]
) -> object | None:
    """Return the value of a rule of this kind in a sentence that is known to state one."""
    return _READERS[kind](_Said(text, start, end, lengths))
