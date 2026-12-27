# SPDX-License-Identifier: MIT
"""Distinguish sharing credentials from letting another person access a service."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Final, NamedTuple

from .model import ContractGraph, Node
from .topics import subject
from .words import NO_FAILURE

_KEY: Final = r"(?:logins?(?:\s+(?:details|credentials))?|passwords?|credentials|accounts?)"
_CUE: Final = re.compile(rf"\b{_KEY}\b", re.I)
_ARTICLE: Final = r"(?:(?:a|an|the|any|another)\s+)?"
_ROLES: Final = frozenset(subject("researcher contractor consultant reviewer auditor"))
_EXTERNAL: Final = (
    rf"{_ARTICLE}(?:outsiders?|third\s+part(?:y|ies)|(?:outside|external)\s+"
    r"(?:users?|researchers?|contractors?|consultants?|reviewers?|auditors?|person))"
    r"|someone\s+outside\s+(?:our|the)\s+(?:company|organisation|organization)"
)
_UNAUTHORISED: Final = rf"{_ARTICLE}unauthori[sz]ed\s+(?:users?|person|people|persons)"
_RECIPIENT: Final = (
    rf"(?P<person>{_EXTERNAL}|{_UNAUTHORISED}|{_ARTICLE}(?:(?:approved|authori[sz]ed)\s+)?"
    r"(?:employee|colleague|user|contractor)|the\s+[\w-]+)"
)
_ACTOR: Final = r"(?P<actor>[\w-]+(?:\s+[\w-]+){0,5}?)"
_TEAM: Final = re.compile(
    r"(?:someone\s+on\s+)?our\s+team|one\s+of\s+our\s+(?:staff|employees)", re.I
)
_MISSED: Final = (
    r"(?:forget(?:s)?\s+to|forgot\s+to|fail(?:s|ed)?\s+to|never|"
    r"(?:do|does|did)(?:n['\u2019]t|\s+not))"
)
_START: Final = rf"{_ACTOR}\s+(?:(?P<missed>{_MISSED})\s+)?"
_GIVE: Final = r"(?P<verb>gives?|gave|lends?|lent|disclose[ds]?)"
_KEY_GIVEN: Final = rf"(?P<owner>a|an|the|our|my|its|their)\s+(?P<key>{_KEY})"
_SHARE: Final = re.compile(
    rf"{_START}(?P<verb>share[ds]?)\s+(?:(?P<owner>a|an|the|our|my|its|their)\s+)?"
    rf"(?P<key>{_KEY})(?:\s+with\s+{_RECIPIENT})?",
    re.I,
)
_GAVE: Final = re.compile(rf"{_START}{_GIVE}\s+{_KEY_GIVEN}\s+to\s+{_RECIPIENT}", re.I)
_HANDED: Final = re.compile(rf"{_START}{_GIVE}\s+{_RECIPIENT}\s+{_KEY_GIVEN}", re.I)
_LET: Final = re.compile(rf"{_START}(?P<verb>lets?)\s+{_RECIPIENT}\s+use\s+{_KEY_GIVEN}", re.I)

_RESULT: Final = (
    r"(?:(?:could|can|will|might)\s+(?:we|I)\s+lose\s+(?:(?:our|the|my)\s+)?"
    r"(?:licen[cs]e|access)|(?:could|can|will|might)\s+(?:our|the|my)\s+licen[cs]e\s+be\s+"
    r"(?:terminated|revoked)|what\s+happens?)"
)
_ASK: Final = re.compile(rf"(?:what|{_RESULT})\s+if\s+(.+)", re.I)
_FIRST: Final = re.compile(rf"if\s+(.+),\s*{_RESULT}", re.I)
_STORY: Final = re.compile(rf"(.+)[.!]\s+{_RESULT}", re.I)
_BY: Final = re.compile(
    r"(?:could|can|will|might)\s+(we|I)\s+lose\s+(?:(?:our|the|my)\s+)?"
    r"(?:licen[cs]e|access)\s+(?:by|for)\s+sharing\s+(.+)",
    re.I,
)


class Event(NamedTuple):
    """The person acting, the credential transfer, and whether it was omitted."""

    actor: str
    verb: str
    topic: frozenset[str]
    missed: bool


def event(question: str) -> Event | None:
    """Read only a question about what follows from a specific transfer."""
    if not _CUE.search(question):
        return None
    text = question.rstrip(" ?.!")
    if match := _ASK.fullmatch(text) or _FIRST.fullmatch(text) or _STORY.fullmatch(text):
        passage = match[1]
    elif by := _BY.fullmatch(text):
        passage = f"{by[1]} share {by[2]}"
    else:
        return None
    act = (
        _SHARE.fullmatch(passage)
        or _GAVE.fullmatch(passage)
        or _HANDED.fullmatch(passage)
        or _LET.fullmatch(passage)
    )
    if not act:
        return None
    actor = act["actor"]
    person = act["person"] or ""
    target: set[str] = set()
    if re.fullmatch(_UNAUTHORISED, person, re.I):
        target.add("unauthoris")
    elif re.fullmatch(_EXTERNAL, person, re.I):
        target.add("extern")
        target.update(subject(person) & _ROLES)
    # Giving someone a login of their own need not involve sharing credentials.
    issue = act["verb"].lower().startswith("g") and (act["owner"] or "").lower() in {
        "the",
        "a",
        "an",
    }
    verb = "give" if issue else "share"
    if _TEAM.fullmatch(actor):
        actor = "we"
        target.add("team")
    topic = frozenset(subject(f"{verb} {act['key']}") | target)
    return Event(actor, verb, topic, bool(act["missed"]))


_KEYS: Final = frozenset(subject("login password credentials account"))
_TOPIC: Final = _KEYS | _ROLES | frozenset(subject("share give details team external unauthorised"))
_OBJECT: Final = rf"(?:(?:a|an|the|any|their|its|other|user)\s+){{0,2}}{_KEY}"
_OTHERS: Final = (
    r"(?:anyone|anybody|someone)(?:\s+else)?|(?:any|another|a)\s+(?:other\s+)?(?:user|person)"
)
_END: Final = r"(?=\s*[,.;]?\s*$|\s+(?:unless|except|without)\b)"
_DIRECT: Final = re.compile(
    rf"\s*(?P<verb>share|lend|disclose|give)\s+"
    rf"(?P<keys>{_OBJECT}(?:\s+(?:or|and)\s+{_OBJECT}){{0,2}})"
    rf"(?:\s+(?:with|to)\s+(?P<person>{_OTHERS}|{_EXTERNAL}|{_UNAUTHORISED}))?{_END}",
    re.I,
)
_DIGITAL: Final = r"(?:software|(?:online|web)\s+(?:platform|portal|application|service))"
_ACCESS: Final = re.compile(
    r"\s*(?:let|allow|permit)\s+(?:(?:anyone|any\s+person)\s+"
    r"(?:who\s+is\s+not|other\s+than)\s+an?\s+(?P<role>authori[sz]ed\s+user)"
    rf"|{_UNAUTHORISED})\s+(?:to\s+)?(?:use|access)\s+"
    rf"(?:(?:the\s+)?(?:(?P<digital>{_DIGITAL})|platform|portal|application)|(?P<it>it)){_END}",
    re.I,
)
_BEFORE_IT: Final = re.compile(
    rf"\b(?:{_DIGITAL}|platform|portal)\s*[,;.]?\s*(?:or|and)?\s*(?:\(\w{{1,3}}\))?\s*$", re.I
)
_ISSUED: Final = re.compile(
    r"\b(?P<negative>(?:not|never)\s+(?:been\s+)?)?(?:issued|given|assigned|receives?|holds?|with)"
    r"\s+(?:(?:a|their|an)\s+)?(?:logins?|passwords?|credentials)\b",
    re.I,
)
_FAILS: Final = re.compile(rf"\b{_MISSED}\s+", re.I)
_CHECK: Final = "Check whether this person was authorised and actually used the service."


def _service(graph: ContractGraph, duty: Node, action: str) -> bool:
    """Resolve 'use it' only with a credential definition and a nearby digital object."""
    if not (access := _ACCESS.match(action)):
        return False
    if access["digital"]:
        return True
    if not access["role"] or not any(
        term.label.lower() == access["role"].lower()
        and (issued := _ISSUED.search(graph.quote(term.spans[0])))
        and not issued["negative"]
        for term in graph.targets(duty.id, "uses")
    ):
        return False
    if not access["it"]:
        return True
    clause = graph.clause_of(duty.id)
    if not clause or not (parent := graph.clause_of(clause.id)):
        return False
    end = clause.spans[0].start
    preceding = graph.documents[clause.spans[0].doc][max(parent.spans[0].start, end - 100) : end]
    return bool(_BEFORE_IT.search(preceding))


class Request(NamedTuple):
    """A transfer to a third party and a failure to transfer have opposite polarity."""

    topic: frozenset[str]
    missed: bool
    issue: bool

    @property
    def terms(self) -> frozenset[str]:
        """Include the acts describing access, even when a ban doesn't mention logins."""
        return self.topic | _KEYS | {"use", "acces"}

    def direct(self, action: str) -> float:
        """Require the credential itself, excluding logs, expiry notices and reports."""
        if not (match := _DIRECT.match(action)):
            return 0.0
        if self.issue != (match["verb"].lower() == "give"):
            return 0.0
        if person := match["person"]:
            if re.fullmatch(_EXTERNAL, person, re.I) and (
                "extern" not in self.topic or not (subject(person) & _ROLES) <= self.topic
            ):
                return 0.0
            if re.fullmatch(_UNAUTHORISED, person, re.I) and "unauthoris" not in self.topic:
                return 0.0
        keys = subject(match["keys"]) & _KEYS
        if keys & self.topic:
            return 1.0
        if "credenti" in keys and "account" not in self.topic:
            return 1.0
        if "credenti" in self.topic and keys & {"login", "password"}:
            return 0.75
        return 0.0

    def fit(self, graph: ContractGraph, duty: Node, action: str) -> tuple[float, tuple[str, ...]]:
        """Flag indirect evidence for checking before treating it as a breach."""
        if duty.attrs["kind"] != ("obligation" if self.missed else "prohibition"):
            return 0.0, ()
        team = (
            ("Check whether the clause covers this team member's acts.",)
            if "team" in self.topic
            else ()
        )
        if score := self.direct(action):
            if score < 1:
                return score, (*team, "Check which credentials the clause covers.")
            return score, team
        if (
            not (self.missed or self.issue)
            and self.topic & {"extern", "unauthoris"}
            and _service(graph, duty, action)
        ):
            return 0.75, (*team, _CHECK)
        return 0.0, ()

    def stated(self, _graph: ContractGraph, _duty: Node, triggers: Iterable[str]) -> bool:
        """Match a failure to share only to an explicit omission of that transfer."""
        return self.missed and any(
            self.direct(text[failed.end() :]) == 1
            for text in triggers
            if not NO_FAILURE.search(text)
            for failed in _FAILS.finditer(text)
        )


def requested(verb: str, topic: frozenset[str], prohibited: bool) -> Request | None:
    """Keep unrelated objects such as account statements in the ordinary search."""
    if verb not in {"share", "give"} or topic.isdisjoint(_KEYS) or not topic <= _TOPIC:
        return None
    return Request(topic, not prohibited, verb == "give")
