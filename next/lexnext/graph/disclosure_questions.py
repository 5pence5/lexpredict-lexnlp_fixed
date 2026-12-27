# SPDX-License-Identifier: MIT
"""Read disclosure orders and questions about who may see protected information."""

from __future__ import annotations

import re
from typing import Final, NamedTuple

from .model import ContractGraph, Node
from .topics import subject
from .words import stem

_RESPOND: Final = "respond to an order to disclose"
_SHARE: Final = "share information with someone else"
_KEEP: Final = "keep a legal copy"
_RETURN: Final = "return a legal copy"
_DESTROY: Final = "destroy a legal copy"
ACTIONS: Final = frozenset({_RESPOND, _SHARE, _KEEP, _RETURN, _DESTROY})
_AUTHORITY: Final = r"(?:court|judge|regulator)"
_ORDER: Final = r"(?:order|compel|require)"
_DISCLOSE: Final = r"(?:disclose|release|produce|turn\s+over|hand\s+over)"
_CUE: Final = re.compile(rf"\b{_AUTHORITY}\b", re.I)
_ACTOR: Final = r"(?P<actor>[\w-]+(?:\s+[\w-]+){0,4}?)"
_ITEM: Final = (
    r"(?P<item>(?:(?:a|the|these|those|our|their|its|an)\s+)?(?:[\w-]+['\u2019]s\s+)?"
    r"(?:(?:private|protected|commercial|confidential|sensitive|research|test|business|"
    r"customer|client|patient|personal)\s+){0,2}"
    r"(?:documents?|data|information|files?|records?|reports?|results?|material))"
)
_DIRECTION: Final = rf"(?:{_ACTOR}\s+to\s+{_DISCLOSE}|(?:the\s+)?disclosure\s+of)\s+{_ITEM}"
_ASK: Final = (
    r"what(?:\s+(?:(?:must|should|do|can)\s+(?:we|I)\s+(?:(?:have|need)\s+to\s+)?do|"
    r"are\s+our\s+obligations|happens?|next)(?:\s+now)?|\s+now)?"
)
_LAST: Final = re.compile(rf"{_ASK}\s+(?:if|when|after)\s+(.+)", re.I)
_FIRST: Final = re.compile(rf"(?:(?:if|when)\s+)?(.+)[.,!]\s+{_ASK}", re.I)
_ACTIVE: Final = re.compile(
    rf"(?:(?:the|a)\s+)?(?P<authority>{_AUTHORITY})\s+(?:has\s+)?"
    rf"(?:{_ORDER}s?|ordered|compelled|required)\s+{_DIRECTION}",
    re.I,
)
_PASSIVE: Final = re.compile(
    rf"{_ACTOR}\s+(?:were|was|have\s+been|has\s+been)\s+(?:ordered|compelled|required)\s+"
    rf"by\s+(?:the|a)\s+(?P<authority>{_AUTHORITY})\s+to\s+{_DISCLOSE}\s+{_ITEM}",
    re.I,
)
_NOUN: Final = re.compile(
    rf"(?:a|the)\s+(?P<authority>{_AUTHORITY})\s+order\s+to\s+{_DISCLOSE}\s+{_ITEM}", re.I
)
_DENIED: Final = re.compile(
    rf"\b(?:not|never|refuse[ds]?\s+to)\s+(?:{_ORDER}s?|ordered|compelled|required)\b|"
    rf"\bnot\s+to\s+{_DISCLOSE}\b",
    re.I,
)


class Event(NamedTuple):
    """The actor, the requested action and the words distinguishing its subject."""

    actor: str
    verb: str
    topic: frozenset[str]
    problem: str | None = None


def event(question: str) -> Event | None:
    """Keep a direct request for one duty separate from 'what do we do now?'."""
    if _COPY.search(question) and (copy := _archive(question.rstrip(" ?.!"))):
        return copy
    if _AUDIENCE.search(question) and (sharing := _sharing(question.rstrip(" ?.!"))):
        return sharing
    if not _CUE.search(question):
        return None
    text = question.rstrip(" ?.!")
    if not (ask := _LAST.fullmatch(text) or _FIRST.fullmatch(text)):
        return None
    if _DENIED.search(ask[1]) and re.search(r"\bdisclos", ask[1], re.I):
        return Event(
            "we", _RESPOND, frozenset(), "No affirmative order to disclose was identified."
        )
    if not (
        act := _ACTIVE.fullmatch(ask[1]) or _PASSIVE.fullmatch(ask[1]) or _NOUN.fullmatch(ask[1])
    ):
        return None
    authority = "regulator" if act["authority"].lower() == "regulator" else "court"
    actor = act.groupdict().get("actor") or "we"
    words = subject(f"{authority} order disclose {act['item']}")
    return Event(actor, _RESPOND, frozenset(words))


_LAWYER: Final = r"(?:lawyers?|solicitors?|attorneys?|(?:legal\s+)?counsel|legal\s+advis[oe]rs?)"
_PERSON: Final = rf"(?:{_LAWYER}|accountants?|auditors?|competitors?|outsiders?)"
_AUDIENCE: Final = re.compile(rf"\b{_PERSON}\b", re.I)
_TO: Final = rf"(?:(?:our|my|its|the|a|an|outside|external)\s+){{0,2}}(?P<person>{_PERSON})"
_TRANSFER: Final = re.compile(
    rf"(?:shar(?:e|ing)|show(?:ing)?|giv(?:e|ing)|disclos(?:e|ing)|send(?:ing)?)\s+"
    rf"{_ITEM}\s+(?:to|with)\s+{_TO}",
    re.I,
)
_LET: Final = re.compile(rf"let\s+{_TO}\s+see\s+{_ITEM}", re.I)
_PERMIT: Final = re.compile(
    rf"(?:can|could|may)\s+{_ACTOR}\s+"
    r"(?P<act>(?:share|show|give|disclose|send|let)\b.+)",
    re.I,
)
_ALLOWED: Final = re.compile(
    rf"(?:am|are|is)\s+{_ACTOR}\s+(?:allowed|permitted)\s+to\s+(?P<act>.+)", re.I
)
_BREAK: Final = r"(?:break|breach|violate)\s+(?:the|this|our)\s+(?:agreement|contract|deal)"
_BREACH: Final = re.compile(
    rf"(?:do|does|would|will)\s+{_ACTOR}\s+{_BREAK}\s+(?:by|if\s+(?P=actor))\s+(?P<act>.+)", re.I
)
_IMPLIED: Final = re.compile(r"(?:is|would)\s+it\s+(?:be\s+)?a\s+breach\s+to\s+(.+)", re.I)
_WOULD: Final = re.compile(rf"would\s+(.+)\s+{_BREAK}", re.I)
_RECIPIENTS: Final = frozenset(subject("lawyer accountant auditor competitor outsider"))


def _recipient(text: str) -> str:
    if re.fullmatch(_LAWYER, text, re.I):
        return "lawy"
    return stem(text.lower())


def _sharing(text: str) -> Event | None:
    """Keep the recipient of the documents distinct from the person disclosing them."""
    if asked := _PERMIT.fullmatch(text) or _ALLOWED.fullmatch(text) or _BREACH.fullmatch(text):
        actor, action = asked["actor"], asked["act"]
    elif implicit := _IMPLIED.fullmatch(text) or _WOULD.fullmatch(text):
        actor, action = "we", implicit[1]
    else:
        return None
    if not (act := _TRANSFER.fullmatch(action) or _LET.fullmatch(action)):
        return None
    topic = frozenset(subject(f"share {act['item']}")) | {_recipient(act["person"])}
    return Event(actor, _SHARE, topic)


_COPY: Final = re.compile(r"\bcopy\b", re.I)
_LEGAL: Final = rf"(?:{_LAWYER}|legal\s+(?:department|team|files?|archives?|office))"
_HOLDER: Final = rf"(?:(?:our|my|its|the)\s+)?{_LEGAL}"
_ONE: Final = r"(?:(?:one|a\s+single|an?|the|our|its|my)\s+)?"
_TYPE: Final = r"(?:(?:file|legal|archive|archival|record)\s+){0,2}copy"
_HELD: Final = re.compile(
    rf"(?:{_ONE}{_TYPE}(?:\s+of\s+(?:the\s+)?(?:confidential|protected)\s+information)?"
    rf"\s+(?:in|with|for|held\s+by|kept\s+by)\s+{_HOLDER}"
    rf"|{_HOLDER}['\u2019]s?\s+{_TYPE}|{_ONE}legal\s+{_TYPE})",
    re.I,
)
_CUSTODIAN: Final = re.compile(rf"(?:our|my)\s+{_LEGAL}", re.I)
_FILE: Final = re.compile(
    rf"{_ONE}{_TYPE}(?:\s+(?:on\s+file|of\s+(?:the\s+)?(?:files|documents|records)))?", re.I
)
_COPY_ASK: Final = re.compile(
    rf"(?:can|may|could|must|do|does)\s+{_ACTOR}\s+(?:(?:have|need)\s+to\s+)?"
    r"(?P<act>keep|retain|destroy|delete|return)\s+(?P<item>.+?)(?:\s+(?:too|as\s+well))?",
    re.I,
)
_FOLLOW_UP: Final = re.compile(r"what\s+about\s+(.+)\?\s+(.+)\s+it", re.I)


def _archive(text: str) -> Event | None:
    """Read an explicit request about a copy held for the party's legal files."""
    if second := _FOLLOW_UP.fullmatch(text):
        text = f"{second[2]} {second[1]}"
    if not (asked := _COPY_ASK.fullmatch(text)):
        return None
    actor, act, item = asked["actor"], asked["act"].lower(), asked["item"]
    if _CUSTODIAN.fullmatch(actor) and _FILE.fullmatch(item):
        actor = "we"
    elif not _HELD.fullmatch(item):
        return None
    verb = _KEEP if act in {"keep", "retain"} else _RETURN if act == "return" else _DESTROY
    return Event(actor, verb, frozenset(subject(f"{act} legal copy")))


_MANDATE: Final = re.compile(
    rf"\b(?:if|when|where|whenever)\s+(?:a\s+|the\s+)?"
    rf"(?P<authority>{_AUTHORITY}(?:\s+or\s+(?:(?:a|the)\s+)?{_AUTHORITY})?)\s+"
    rf"{_ORDER}s?\s+(?:(?:(?!(?:not|never|or|and|to)\b)[\w-]+\s+){{1,5}}to\s+"
    rf"{_DISCLOSE}|(?:the\s+)?disclosure\s+of)\s+(?:the\s+)?"
    r"(?:confidential|private|protected|sensitive)\s+"
    r"(?:information|data|files|records|documents|material)"
    r"(?=\s*(?:[,;.]|$)|\s+(?:to|of|under|in|held|within|provided|relating)\b)",
    re.I,
)
_FOLLOW: Final = re.compile(
    r"^\s*(?:before|after|upon|prior\s+to)\s+(?:making\s+)?(?:such\s+(?:a\s+)?disclosure|"
    r"(?:a\s+)?disclosure\s+of\s+(?:that|this)\s+kind)\b",
    re.I,
)
_STEP: Final = re.compile(
    r"^\s*(?:notify|inform|give\s+(?:written\s+)?notice|cooperate|assist|"
    r"(?:obtain|seek|apply\s+for)\s+a\s+protective\s+order)\b",
    re.I,
)
_RELEASE: Final = re.compile(rf"^\s*{_DISCLOSE}\b", re.I)
_COVERED: Final = "Check whether these materials are protected and what the order requires."


def _action(graph: ContractGraph, duty: Node) -> str:
    """Read just this command, keeping a clipped trigger out of the action."""
    if not (bounds := duty.attrs.get("action")):
        return ""
    return graph.documents[duty.spans[0].doc][slice(*bounds)]


def _same_party(graph: ContractGraph, first: Node, second: Node) -> bool:
    # In reciprocal agreements the same people can hold opposite roles.
    a = graph.out(first.id, "bound")
    b = graph.out(second.id, "bound")
    if {e.target for e in a} != {e.target for e in b}:
        return False
    if a and not any(e.attrs.get("any_party") and not e.attrs.get("role") for e in (*a, *b)):
        return {str(e.attrs.get("role")) for e in a} == {str(e.attrs.get("role")) for e in b}
    if not (left := first.attrs.get("bearer")) or not (right := second.attrs.get("bearer")):
        return False
    text = graph.documents[first.spans[0].doc]
    name = text[slice(*left)].lower()
    return name not in {"it", "they", "we", "you"} and name == text[slice(*right)].lower()


def _near(graph: ContractGraph, first: Node, second: Node) -> bool:
    """Allow the same paragraph or sibling subclauses of a single section."""
    if first.spans[0].doc != second.spans[0].doc:
        return False
    a, b = graph.clause_of(first.id), graph.clause_of(second.id)
    if not a or not b:
        return False
    if a.id == b.id:
        return True
    parent = graph.clause_of(a.id)
    return parent is not None and parent == graph.clause_of(b.id)


type Rules = dict[str, tuple[str, ...]]


def _orders(graph: ContractGraph, authority: str) -> Rules:
    rules: Rules = {}
    anchor = None
    for duty in sorted(graph.nodes("duty"), key=lambda d: (d.spans[0], d.id)):
        action = _action(graph, duty)
        step = bool(_STEP.match(action))
        if not (step or _RELEASE.match(action)):
            anchor = None
            continue
        # The condition can stop at 'If a court orders'. Require the
        # complete wording in this duty's quote or in a linked condition.
        span = duty.spans[0]
        start = duty.attrs["action"][0]
        prefix = graph.documents[span.doc][span.start : start]
        contexts = [part.label for part in graph.targets(duty.id, "if")]
        if not contexts or any(prefix.lstrip().startswith(trigger) for trigger in contexts):
            contexts.append(prefix)
        if any(
            authority in mandate["authority"].lower().replace("judge", "court")
            for text in contexts
            if (mandate := _MANDATE.search(text))
        ):
            anchor = duty
        elif not (
            anchor
            and step
            and _near(graph, anchor, duty)
            and _same_party(graph, anchor, duty)
            and any(_FOLLOW.match(text) for text in contexts)
        ):
            anchor = None
            continue
        rules[duty.id] = (_COVERED,)
    return rules


_GROUP: Final = r"(?:representatives|agents|advis[oe]rs)"
_END_ROLE: Final = r"(?=\s*[,;.]?\s*$|\s+(?:who|that|if|provided|for|on|under|and|or)\b)"
_PASS_ON: Final = re.compile(
    r"^\s*(?:share|show|give|disclose|send|provide)\s+(?:(?:all|the|any)\s+)?"
    r"(?P<item>(?:(?:confidential|private|protected|sensitive)\s+)?"
    r"(?:information|documents|data|records|reports|files|material))\s+(?:with|to)\s+"
    rf"(?:those\s+of\s+)?(?:(?:its|their|the|external)\s+){{0,2}}"
    rf"(?P<role>{_GROUP}|{_PERSON}|professional\s+advis[oe]rs?){_END_ROLE}",
    re.I,
)
_PROFESSIONAL: Final = re.compile(r"\bprofessional\s+advis[oe]rs?\b", re.I)
_DEFINED: Final = re.compile(r"\b(?:means?|includes?|consists?\s+of)\b", re.I)
_EXCLUDES: Final = re.compile(
    r"\b(?:not|never|excluding|excludes?|except|other\s+than|but\s+for)\b", re.I
)
_RESPONSIBLE: Final = re.compile(
    r"\b(?:is|remains?|shall\s+be|must\s+be)\s+(?:responsible|liable)\s+for\s+"
    r"(?:(?:the|any|all)\s+)?(?:conduct|acts?|omissions?|breaches)"
    rf"\s+(?:of|by)\s+(?:(?:its|their|the)\s+)?(?P<role>{_GROUP})\b",
    re.I,
)
_CHECK_RECIPIENT: Final = (
    "Check whether these materials and the recipient qualify under the disclosure clause."
)


def _responsible(graph: ContractGraph, duty: Node, role: str) -> bool:
    """Require the conduct of these advisers to be in the command, not a condition."""
    if duty.attrs["kind"] != "obligation" or not (action := duty.attrs.get("action")):
        return False
    span = duty.spans[0]
    return any(
        phrase["role"].lower() == role
        and action[0] <= span.start + phrase.start("role") < action[1]
        for phrase in _RESPONSIBLE.finditer(graph.quote(span))
    )


def _included(wording: str, recipient: str) -> bool:
    """Treat a professional adviser as a possible match, subject to the clause."""
    return bool(
        any(_recipient(m[0]) == recipient for m in _AUDIENCE.finditer(wording))
        or (recipient in {"lawy", "accountant", "auditor"} and _PROFESSIONAL.search(wording))
    )


def _covers(graph: ContractGraph, duty: Node, role: str, recipient: str) -> bool:
    if not re.fullmatch(_GROUP, role, re.I):
        return _included(role, recipient)
    definitions = [
        graph.quote(term.spans[0])
        for term in graph.targets(duty.id, "uses")
        if term.label.lower() == role.lower()
    ]
    return bool(definitions) and all(
        _DEFINED.search(text) and not _EXCLUDES.search(text) and _included(text, recipient)
        for text in definitions
    )


def _representatives(graph: ContractGraph, recipient: str, topic: frozenset[str]) -> Rules:
    rules: Rules = {}
    shared = None
    for duty in sorted(graph.nodes("duty"), key=lambda d: (d.spans[0], d.id)):
        if share := _PASS_ON.match(_action(graph, duty)):
            role = share["role"].lower()
            item = stem(share["item"].lower().split()[-1])
            shared = None
            if (item in topic or item in {"inform", "materi"}) and _covers(
                graph, duty, role, recipient
            ):
                shared = duty, role
                rules[duty.id] = (_CHECK_RECIPIENT,)
            continue
        # A separate responsibility sentence can qualify that same permission.
        if shared:
            previous, role = shared
            if (
                (clause := graph.clause_of(previous.id))
                and graph.clause_of(duty.id) == clause
                and _same_party(graph, previous, duty)
                and _responsible(graph, duty, role)
            ):
                rules[duty.id] = (_CHECK_RECIPIENT,)
            shared = None
    return rules


_COPY_RULE: Final = re.compile(
    rf"^\s*(keep|retain|preserve|destroy|return|delete)\s+(?:only\s+)?{_HELD.pattern}"
    r"(?=\s*(?:[,;.]|$)|\s+(?:for|until|while|as|if|provided|within|by|on)\b)",
    re.I,
)
_DISPOSE: Final = re.compile(
    r"^\s*(?P<acts>(?:destroy|delete|return)(?:\s+or\s+(?:destroy|delete|return))?)"
    r"\s+(?:(?:all|any|the)\s+)?(?:copies\s+of\s+)?(?:confidential|protected)\s+"
    r"(?:information|documents|files|material|records|data)"
    r"(?=\s*(?:[,;.]|$)|\s+(?:of|to|from|by|under|on|within|upon|after|if)\b)",
    re.I,
)
_CHECK_COPY: Final = "Check who may keep this copy, where it may be kept and for how long."


def _relevant(verb: str, acts: list[str]) -> bool:
    if verb == _RETURN:
        return "return" in acts
    if verb == _DESTROY:
        return "destroy" in acts or "delete" in acts
    return True


def _copies(graph: ContractGraph, verb: str) -> Rules:
    """Pair retention with the exact disposal clause the contract says it overrides."""
    results: Rules = {}
    for copy in graph.nodes("duty"):
        if not (hit := _COPY_RULE.match(_action(graph, copy))):
            continue
        act = hit[1].lower()
        if act in {"destroy", "return", "delete"}:
            if _relevant(verb, [act]):
                results[copy.id] = (_CHECK_COPY,)
            continue
        results[copy.id] = (_CHECK_COPY,)
        if copy.attrs["kind"] not in {"permission", "right", "obligation"}:
            continue
        if not (source := graph.clause_of(copy.id)):
            continue
        for clause in graph.targets(source.id, "overrides"):
            for duty in graph.targets(clause.id, "contains"):
                if (
                    duty.kind != "duty"
                    or duty.attrs["kind"] != "obligation"
                    or not _same_party(graph, copy, duty)
                    or not (command := _DISPOSE.match(_action(graph, duty)))
                ):
                    continue
                if _relevant(verb, command["acts"].lower().split()):
                    results[duty.id] = (_CHECK_COPY,)
    return results


def rules(graph: ContractGraph, verb: str, topic: frozenset[str]) -> Rules:
    """Find support for the specific event before applying ordinary query limits."""
    authorities = topic & {"court", "regulator"}
    if verb == _RESPOND and len(authorities) == 1:
        return _orders(graph, next(iter(authorities)))
    recipients = topic & _RECIPIENTS
    if verb == _SHARE and len(recipients) == 1:
        return _representatives(graph, next(iter(recipients)), topic)
    if verb in {_KEEP, _RETURN, _DESTROY}:
        return _copies(graph, verb)
    return {}
