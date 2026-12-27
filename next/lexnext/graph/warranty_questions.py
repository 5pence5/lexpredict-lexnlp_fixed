# SPDX-License-Identifier: MIT
"""Find repair duties for a named faulty product without deciding warranty coverage."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Final, NamedTuple

from . import defects
from .model import ContractGraph, Node
from .words import stem

_FIX: Final = "fix a defective item"
_REPAIR: Final = "repair a defective item"
_REPLACE: Final = "replace a defective item"
CLAIM: Final = "indemnity for a defective item"
ACTIONS: Final = frozenset({_FIX, _REPAIR, _REPLACE, CLAIM})
CUE: Final = re.compile(
    r"\b(?:fix|repair|replace|mend|sort|fixing|repairing|replacing|indemnify)\b", re.I
)
_DET: Final = r"(?:(?:a|an|the|our|my|these|this|those|that)\s+)?"
_ITEM: Final = r"(?P<item>[\w-]+(?:\s+[\w-]+){0,3}?)"
_FAULT: Final = r"(?:faulty|damaged|defective|broken|cracked|leaking|malfunctioning)"
_AGE: Final = (
    r"(?:\s+after\s+(?:only\s+)?(?:\d{1,4}|an?|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|eighteen|twenty)\s+(?:days?|weeks?|months?|years?)(?:\s+of\s+use)?)?"
)
_SCENARIO: Final = re.compile(
    rf"(?:if\s+|when\s+)?{_DET}{_ITEM}\s+"
    rf"(?:(?:is|are|was|were)\s+{_FAULT}|(?:has\s+|have\s+)?"
    r"(?:broken|cracked|failed|leaked|stopped\s+working|malfunctioned)|broke|fails?|breaks?|leaks?)"
    rf"{_AGE}\s*[,.;?!]\s+",
    re.I,
)
_WHO: Final = r"(?:who|which\s+party)\s+(?:has\s+to|must|shall|will|is\s+required\s+to)"
_CLAIM: Final = re.compile(
    rf"{_WHO}\s+indemnify\s+(?:the\s+)?(?P<party>[\w-]+(?:\s+[\w-]+){{0,3}})", re.I
)
_VERB: Final = r"(?P<verb>fix|repair|replace|mend|sort)"
_ALSO: Final = r"(?:,?\s+and\s+(?:how\s+(?:fast|soon|quickly)|by\s+when|when))?"
_FOLLOW: Final = re.compile(
    rf"(?:{_WHO}|how\s+(?:fast|soon|quickly)\s+(?:must|shall|will)\s+"
    rf"(?:the\s+)?(?P<party>[\w-]+(?:\s+[\w-]+){{0,3}}?))\s+{_VERB}\s+"
    rf"(?:it|them)(?P<out>\s+out)?{_ALSO}",
    re.I,
)
_RESPONSIBLE: Final = re.compile(
    rf"who\s+is\s+responsible\s+for\s+(?P<verb>fixing|repairing|replacing)\s+(?:it|them){_ALSO}",
    re.I,
)
_DIRECT: Final = re.compile(rf"{_WHO}\s+{_VERB}\s+{_DET}{_FAULT}\s+{_ITEM}{_ALSO}", re.I)
_CONNECTOR: Final = re.compile(
    r"\b(?:or|and|not|if|unless|of|by|in|under|within|for|to|on)\b", re.I
)


class Request(NamedTuple):
    """The product and the requested action, with an actor only if specified."""

    item: frozenset[str]
    action: str
    party: str | None


def _part(word: str) -> str:
    # Normalize "batteries" to "battery" before applying the ordinary action stemmer.
    word = word.lower()
    return stem(word[:-3] + "y" if word.endswith("ies") and len(word) > 5 else word)


def _terms(phrase: str) -> frozenset[str]:
    return frozenset(_part(w) for w in phrase.split())


def request(question: str) -> Request | None:
    """Recognize one defective item and a request to fix it, preserving the repair type."""
    text = question.rstrip(" ?!.")
    if problem := _SCENARIO.match(text):
        if claim := _CLAIM.fullmatch(text, problem.end()):
            if _CONNECTOR.search(problem["item"]):
                return None
            return Request(_terms(problem["item"]), CLAIM, claim["party"])
        action = _FOLLOW.fullmatch(text, problem.end()) or _RESPONSIBLE.fullmatch(
            text, problem.end()
        )
        if not action:
            return None
    elif direct := _DIRECT.fullmatch(text):
        problem = action = direct
    else:
        return None
    verb = action["verb"].lower()
    if (verb == "sort") != bool(action.groupdict().get("out")) or _CONNECTOR.search(
        problem["item"]
    ):
        return None
    kind = _REPLACE if verb.startswith("replac") else _REPAIR if verb.startswith("repair") else _FIX
    return Request(_terms(problem["item"]), kind, action.groupdict().get("party"))


# Only the heads of the listed objects count. A pump housing does not warrant the pump.
_MEANS: Final = re.compile(r"\b(?:means|consists\s+of|shall\s+mean)\s+", re.I)
_DETAILS: Final = re.compile(
    r"\s+(?:(?:listed|specified|set\s+out|described|defined|identified)\s+in|"
    r"(?:sold|delivered|supplied|provided)\s+(?:by|under|to))\b",
    re.I,
)
_EXCLUDES: Final = re.compile(r"\b(?:excluding|except|other\s+than|but|not|without|only)\b", re.I)
_JOIN: Final = re.compile(r"\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+", re.I)


def _names(phrase: str, item: frozenset[str]) -> bool:
    words = phrase.split()
    return bool(words and _part(words[-1]) in item and item <= _terms(phrase))


def _product(graph: ContractGraph, duty: Node, name: str, item: frozenset[str]) -> bool:
    if _names(name, item):
        return True
    meanings = [
        t
        for t in graph.nodes("term")
        if t.label.lower().removeprefix("the ") == name
        and t.spans
        and t.spans[0].doc == duty.spans[0].doc
    ]
    if len(meanings) != 1 or meanings[0] not in graph.targets(duty.id, "uses"):
        return False
    meaning = graph.quote(meanings[0].spans[0])
    means = _MEANS.search(meaning)
    if not means or _EXCLUDES.search(meaning):
        return False
    body = _DETAILS.split(meaning[means.end() :].strip(" .;"), maxsplit=1)[0]
    return any(_names(thing, item) for thing in _JOIN.split(body))


_ACT: Final = re.compile(
    r"^\s*(?:(?:must|shall|will|promptly|immediately|also)\s+){0,3}"
    r"(?P<verb>(?:repair|replace|fix|mend)(?:\s+(?:or|and)\s+(?:repair|replace|fix|mend))?)\s+"
    rf"(?:(?:a|an|the|any|all|such)\s+)?(?P<fault>{_FAULT}\s+|defects?\s+in\s+(?:the\s+)?)?"
    rf"{_ITEM}(?=\s*(?:[,.;]|$)|\s+(?:within|at|by|after|if|upon|under|before|without|for)\b)",
    re.I,
)
_NO_DUTY: Final = re.compile(
    r"\b(?:not|never|no\s+(?:duty|obligation))\s+"
    r"(?:(?:be|obliged|required|permitted|to|expected|able)\s+){0,4}"
    r"(?:repair|replace|fix|mend)\b",
    re.I,
)
_MODAL: Final = re.compile(r"\s+(?:shall|must|will|agrees?\s+to)\s+", re.I)
_FAILS: Final = re.compile(
    rf"\b(?:if|where|when)\s+(?:any\s+of\s+)?(?:(?:the|any|a|an|such)\s+)?{_ITEM}"
    r"\s+(?:fails?\s+to|(?:does|do)\s+not)\s+(?:meet|satisfy|conform\s+to|comply\s+with)"
    r"\s+(?:(?:the|this|its|that)\s+)?warrant(?:y|ies)\b",
    re.I,
)
_CHECK: Final = (
    "Check the warranty period, notice and exclusions. The facts in the question "
    "do not establish coverage."
)
_PROMISE: Final = "This is the warranty. Check the separate repair or replacement terms for timing."
_CHOICE: Final = "The clause offers a choice of remedies."


def _repair(graph: ContractGraph, duty: Node, verb: str) -> re.Match[str] | None:
    if duty.attrs["kind"] != "obligation" or _NO_DUTY.search(graph.quote(duty.spans[0])):
        return None
    span = duty.spans[0]
    text = graph.documents[span.doc]
    if action_range := duty.attrs.get("action"):
        start, end = action_range
    else:
        # A supplied norm may omit the verb span. Start just after the
        # subject's own modal, never at "repair" somewhere in a condition.
        bearer = duty.attrs.get("bearer")
        if not bearer or not span.start <= bearer[0] < bearer[1] <= span.end:
            return None
        if not (modal := _MODAL.match(text, bearer[1], span.end)):
            return None
        start, end = modal.end(), span.end
    match = _ACT.match(text[start:end])
    if not match:
        return None
    action = match["verb"].lower()
    if (verb == _REPAIR and "repair" not in action) or (
        verb == _REPLACE and "replace" not in action
    ):
        return None
    return match


_PROTECTED: Final = re.compile(
    r"\bindemnif(?:y|ies)\s+(?:the\s+)?(?P<party>[\w-]+(?:\s+[\w-]+){0,5}?)"
    r"\s+(?:for|from|against|in\s+respect\s+of)\b",
    re.I,
)
_CLAIM_NOTE: Final = (
    "Check the required claim, loss and cause. "
    "A faulty product alone need not trigger this indemnity."
)


def claims(
    graph: ContractGraph,
    item: frozenset[str],
    protected: str | None,
    names: Mapping[str, str | None],
) -> dict[str, tuple[str, ...]]:
    """Require a stated indemnity for defects in this item and the specified beneficiary."""
    found: dict[str, tuple[str, ...]] = {}
    if not protected or not item:
        return found
    for duty in graph.nodes("duty"):
        if duty.attrs["kind"] != "obligation":
            continue
        # A duty can quote a preceding promise as well as the selected action.
        text = duty.label if duty.attrs.get("action") else graph.quote(duty.spans[0])
        target = _PROTECTED.search(text)
        if not target or names.get(" ".join(target["party"].lower().split())) != protected:
            continue
        claim = defects.claim(text)
        if not claim and duty.attrs.get("action") and target.start() == 0:
            claim = defects.harm(text, target.end())
        if claim and _product(graph, duty, claim[0], item):
            found[duty.id] = (_CLAIM_NOTE,)
    return found


def _same_product(
    graph: ContractGraph, duty: Node, name: str, other: str, item: frozenset[str]
) -> bool:
    """Check the object of the repair and any item named in its trigger."""
    if other not in {name, "it", "them", "defects"} and not _names(other, item):
        return False
    if missed := _FAILS.search(graph.quote(duty.spans[0])):
        subject = " ".join(missed["item"].lower().split())
        if subject not in {name, "it", "they"} and not _names(subject, item):
            return False
    return True


def rules(
    graph: ContractGraph, verb: str, item: frozenset[str], actor: str | None
) -> dict[str, tuple[str, ...]]:
    """Keep express repairs and those linked to an express warranty on this product."""
    found: dict[str, tuple[str, ...]] = {}
    if not item:
        return found
    repairs = {}
    for duty in graph.nodes("duty"):
        if actor and not any(e.target == actor for e in graph.out(duty.id, "bound")):
            continue
        if match := _repair(graph, duty, verb):
            name = match["item"].lower()
            notes = (_CHECK, _CHOICE) if " or " in match["verb"].lower() else (_CHECK,)
            repairs[duty.id] = name, notes
            if match["fault"] and _product(graph, duty, name, item):
                found[duty.id] = notes
    for promise in graph.nodes("duty"):
        if promise.attrs["kind"] != "obligation":
            continue
        name = defects.warranted(graph.quote(promise.spans[0]))
        if not name or not _product(graph, promise, name, item):
            continue
        for edge in graph.out(promise.id, "on_breach"):
            if (
                edge.target not in repairs
                or not edge.attrs.get("certain")
                or edge.attrs.get("scope") != "duty"
            ):
                continue
            other, notes = repairs[edge.target]
            if not _same_product(graph, graph.node(edge.target), name, other, item):
                continue
            found[promise.id] = (_PROMISE,)
            found[edge.target] = notes
    return found
