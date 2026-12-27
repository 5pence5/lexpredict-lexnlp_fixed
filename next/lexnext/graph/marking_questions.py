# SPDX-License-Identifier: MIT
"""Find a required marking on an item, keeping both the item and the label."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Final, NamedTuple

from .failure_questions import omission
from .model import ContractGraph, Node
from .topics import subject
from .words import NO_FAILURE, stem

_LABELS: Final = (
    "confidential restricted proprietary secret private public internal approved reviewed fragile"
)
_NAMES: Final = frozenset(subject(_LABELS))
_LABEL: Final = rf"""["'\u2018\u201c]?(?P<label>{"|".join(_LABELS.split())})["'\u2019\u201d]?"""
_VERBS: Final = frozenset({"mark", "label", "stamp"})
_NEGATED: Final = re.compile(rf"\bnot\s+{_LABEL}(?!\w)", re.I)
_MARK: Final = r"(?:mark(?:ing)?|label(?:l?ing)?|stamp(?:ing)?|identify(?:ing)?|designate|classify)"
_CUE: Final = re.compile(r"\b(?:mark|label|stamp|identify|designate|classify)", re.I)
_ACTOR: Final = r"(?P<actor>[\w-]+(?:\s+[\w-]+){0,4}?)"
_ITEM: Final = r"(?P<item>[\w-]+(?:\s+[\w-]+){0,5}?)"
_AS: Final = r"(?:(?:as|with(?:\s+(?:the\s+)?(?:legend|word|label))?)\s+)?"
_DIRECT: Final = re.compile(rf"{_MARK}\s+{_ITEM}\s+{_AS}{_LABEL}", re.I)
_ON: Final = re.compile(rf"{_MARK}\s+{_LABEL}\s+on\s+{_ITEM}", re.I)
_ASK: Final = re.compile(
    r"(?:what\s+(?:happens?\s+)?if|(?:is\s+it\s+a\s+problem|does\s+it\s+matter)"
    r"\s+(?:if|that))\s+(.+)",
    re.I,
)
_FIRST: Final = re.compile(r"if\s+(.+),\s*what\s+(?:happens?|follows)", re.I)
_LOSE: Final = re.compile(
    rf"(?:do|does|will|could)\s+{_ACTOR}\s+lose\s+protection\s+if\s+(?P=actor)\s+(.+)", re.I
)
_LOST: Final = re.compile(rf"(?:have|has)\s+{_ACTOR}\s+lost\s+protection\s+by\s+not\s+(.+)", re.I)
_FAILS: Final = re.compile(
    r"\b(?:(?:forgot|forgets?|fail(?:s|ed|ure)?|neglect(?:s|ed)?)\s+to|"
    r"(?:do|does|did)(?:n['\u2019]t|\s+not))\s+",
    re.I,
)
_LEFT: Final = re.compile(
    rf"{_ACTOR}\s+leaves?\s+(?:the\s+)?{_LABEL}\s+(?:label|marking|stamp)\s+off\s+{_ITEM}", re.I
)
_SENT: Final = re.compile(
    rf"{_ACTOR}\s+(?:sends?|sent)\s+{_ITEM}\s+without\s+(?:a\s+)?{_LABEL}"
    r"\s+(?:label|marking|stamp)",
    re.I,
)


def problem(text: str) -> str | None:
    """Preserve the negation in a label such as "not confidential"."""
    if (act := _CUE.search(text)) and _NEGATED.search(text, act.end()) and _FAILS.search(text):
        return "The question negates a marking. Specify the label the contract requires."
    return None


def rephrase(text: str, names: Mapping[str, str | None]) -> tuple[str, str] | None:
    """Read the omitted act in a question about the consequences of a missing label."""
    if not _CUE.search(text):
        return None
    text = text.rstrip("?. ")
    if lost := _LOST.fullmatch(text):
        actor, action = lost["actor"], lost[2]
    else:
        if question := _ASK.fullmatch(text) or _FIRST.fullmatch(text):
            event = question[1]
        elif lose := _LOSE.fullmatch(text):
            event = f"{lose['actor']} {lose[2]}"
        else:
            return None
        if left := _LEFT.fullmatch(event) or _SENT.fullmatch(event):
            return omission(left["actor"], f"mark {left['item']} as {left['label']}", names)
        if not (missing := _FAILS.search(event)):
            return None
        actor, action = event[: missing.start()].strip(), event[missing.end() :]
    if marked := _DIRECT.fullmatch(action) or _ON.fullmatch(action):
        return omission(actor, f"mark {marked['item']} as {marked['label']}", names)
    return None


_START: Final = re.compile(r"\s*(?:the\s+)?(?:(?:shall|must|will|also|clearly)\s+){0,3}", re.I)
_END: Final = re.compile(
    r"(?=\s*(?:[;,.]|$)|\s+(?:on|in|at|before|by|within|upon|after|unless|except|and|or)\b)", re.I
)
_STAMP: Final = re.compile(_ON.pattern + _END.pattern, re.I)
_MARKED: Final = re.compile(_DIRECT.pattern + _END.pattern, re.I)
_GENERAL: Final = frozenset(subject("all each any written information documents material"))
_WRITING: Final = frozenset(
    subject(
        "written information document material slide deck presentation report file note "
        "drawing letter paper email correspondence attachment"
    )
)
_CHECK: Final = ("Check that this material falls within the clause's marking requirement.",)


class Request(NamedTuple):
    """A marking question identifies a label and an object separately."""

    labels: frozenset[str]
    item: frozenset[str]

    def score(self, action: str) -> float:
        """Require the label to be prescribed by this command."""
        start = _START.match(action)
        pos = start.end() if start else 0
        phrase = _MARKED.match(action, pos) or _STAMP.match(action, pos)
        if not phrase or not self.item or _NEGATED.search(phrase[0]):
            return 0.0
        if self.labels != {stem(phrase["label"].lower())}:
            return 0.0
        words = subject(phrase["item"]) - self.labels
        if self.item <= words and stem(phrase["item"].split()[-1].lower()) in self.item:
            return 1.0
        # A general rule for written information may cover a deck or a
        # report. It cannot establish that a particular file was confidential.
        if words <= _GENERAL and words & {"inform", "docu", "materi"} and self.item <= _WRITING:
            return 0.75
        return 0.0

    def fit(self, _graph: ContractGraph, duty: Node, action: str) -> tuple[float, tuple[str, ...]]:
        """Return possible applications of a general rule with a caution."""
        if duty.attrs["kind"] != "obligation":
            return 0.0, ()
        score = self.score(action)
        return score, _CHECK if 0 < score < 1 else ()

    def stated(self, _graph: ContractGraph, _duty: Node, triggers: Iterable[str]) -> bool:
        """Only an explicit match can stand in for a missing underlying duty."""
        return any(
            self.score(text[failed.end() :]) == 1
            for text in triggers
            if not NO_FAILURE.search(text)
            for failed in _FAILS.finditer(text)
        )


def requested(verb: str, topic: frozenset[str]) -> Request | None:
    """Keep open questions about a duty and questions about an omission separate."""
    if verb not in _VERBS or stem(verb) not in topic or topic.isdisjoint(_NAMES):
        return None
    labels = _NAMES & topic
    return Request(labels, topic - labels - {stem(verb)})
