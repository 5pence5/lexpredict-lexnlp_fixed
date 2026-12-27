# SPDX-License-Identifier: MIT
"""Match a failure to meet a named service level to the promise to achieve it."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Final

from .facts import Facts, Norm, Range
from .who import Parties

_ITEM: Final = r"(?:\d+(?:\.\d+)*[.)]?|\(\w{1,4}\))\s+"
_FAILS: Final = (
    r"\b(?P<event>(?:if|when|where)\s+(?:(?:the\s+)?(?:level\s+of\s+)?performance\s+of\s+)?"
    r"(?P<actor>[\w-]+(?:\s+[\w-]+){0,5}?)"
    rf"(?:\s*:\s*{_ITEM}|\s+)(?:(?:is|are)\s+likely\s+to\s+or\s+)?"
    r"(?:fails?\s+to|failed\s+to|does\s+not|do\s+not)\s+(?:meet|achieve|attain)"
    r"\s+(?:(?:the|an?|any|each)\s+)?(?P<measure>(?:[\w-]+\s+){0,4}?"
    r"(?:service\s+(?:level|standard)|performance\s+(?:measure|level|indicator|target|standard)"
    r"|KPI)s?))"
)
_CAUSE: Final = re.compile(rf"\s*{_FAILS}\s*[,;]?\s*", re.I)
_BEFORE: Final = (
    rf"(?:^|(?<=[.?!\n]))[ \t]*{_FAILS}"
    rf"(?:\s*;\s*or\s+{_ITEM}(?P<other>(?:(?:is|are)\s+likely\s+to\s+cause\s+or\s+)?"
    r"causes?\s+(?:a|an|any)\s+(?:[\w-]+\s+){1,4}failure\s+to\s+occur))?\s*,\s*"
)
_LEAD: Final = re.compile(rf"{_BEFORE}\Z", re.I)
_TELL: Final = re.compile(
    rf"{_BEFORE}(?:(?P<sender>[\w-]+(?:\s+[\w-]+){{0,5}}?)\s+(?:shall|must|will)\s+"
    r"(?:(?:immediately|promptly)\s+)?(?:notify|inform)\s+"
    r"(?P<recipient>[\w-]+(?:\s+[\w-]+){0,5}?)(?:\s+in\s+writing)?\s+and\s+)?"
    r"(?:the\s+)?\Z",
    re.I,
)
_CHOICES: Final = re.compile(
    r"\s*(?:,\s*(?:at|in)\s+(?:its|their)\s+(?:(?:sole|absolute)\s+)?discretion"
    r"(?:\s+and\s+without\s+limiting\s+any\s+other\s+of\s+(?:its|their)\s+rights)?\s*,\s*)?"
    r"(?:may|can|shall\s+be\s+entitled\s+to)\s*:",
    re.I,
)
_NUMBER: Final = re.compile(
    r"\s*(?:(?:and/or|and|or)\s+)?(?:(?P<series>(?:\w{1,4}\.){0,4})"
    r"(?P<number>[1-9]\d{0,2})[.)]?|\((?P<letter>(?a:[a-z]))\))\s+",
    re.I,
)
_BREAK: Final = re.compile(r"[.!?:]|\b(?:shall|must|may|can|will|unless|except|not)\b", re.I)
_OCCURRED: Final = re.compile(
    r"(?:if|where|when)\s+(?:(?:a|an|any)\s+)?(?:critical\s+)?"
    r"(?P<measure>KPI|service|performance)(?:\s+level)?\s+failure\s+(?:has\s+)?occurred",
    re.I,
)
_RESPONSE: Final = re.compile(
    r"\s*(?:notify|inform|require|instruct|exercise|claim|deduct|retain|recover|withhold"
    r"|terminate|suspend|compensate|rectify|remedy|give\s+notice|pay|credit)\b",
    re.I,
)
_TARGET: Final = re.compile(
    r"\s*(?:(?:provide|supply|deliver|perform)\s+(?:[\w-]+\s+){0,3}"
    r"(?:services?|deliverables?|goods|products?|work)\s+to\s+)?"
    r"(?:meet|achieve|attain|maintain)(?:\s+or\s+exceed)?\s+(?:(?:the|each|any)\s+)?",
    re.I,
)
_QUALIFIED: Final = re.compile(
    r"\b(?:unless|except|other\s+than|subject\s+to|provided\s+that|not|never|efforts?|endeavou?rs?)\b",
    re.I,
)


@dataclass(frozen=True, slots=True)
class Miss:
    """The identified performer and the passages that set out the failure."""

    actor: str
    trigger: Range
    measure: Range
    conditions: tuple[Range, ...]


def missed(text: str, remedy: Norm) -> Miss | None:
    """Keep the actor before a numbered alternative and any further conditions on the remedy."""
    if (
        not remedy.action
        or remedy.kind not in {"obligation", "permission", "right"}
        or remedy.exceptions
        or not _RESPONSE.match(text, *remedy.action)
    ):
        return None
    if remedy.conditions:
        found = _CAUSE.fullmatch(text, *remedy.conditions[0])
        other = remedy.conditions[1:]
    else:
        # A list of conditions may end just before the extracted promise.
        found = _LEAD.search(text, max(0, remedy.start - 400), remedy.start)
        if not found:
            return None
        other = (found.span("other"),) if found["other"] else ()
    if not found or any(_QUALIFIED.search(text, *c) for c in other):
        return None
    # "Does not meet" is the trigger. "Shall not deduct" denies the consequence.
    if _QUALIFIED.search(text, remedy.start, min(remedy.end, found.start())) or _QUALIFIED.search(
        text, max(remedy.start, found.end()), remedy.end
    ):
        return None
    return Miss(found["actor"], found.span("event"), found.span("measure"), other)


def _item_start(text: str, start: int, end: int) -> int | None:
    """Stay inside one uninterrupted list of semicolon-separated options."""
    series = None
    expected = 1
    while label := _NUMBER.match(text, start, end):
        number = (
            int(label["number"]) if label["number"] else ord(label["letter"].lower()) - ord("a") + 1
        )
        if number != expected or (expected > 1 and series != label["series"]):
            return None
        series, expected = label["series"], expected + 1
        stop = text.find(";", label.end(), end)
        if stop < 0:
            return label.end()
        if _BREAK.search(text, label.end(), stop):
            return None
        start = stop + 1
    return None


def listed(text: str, remedy: Norm, parties: Parties, holder: str) -> Miss | None:
    """Read 'if X fails ... Y may: (a) ...; (b) ...' from a shared bearer.

    An intervening notice is allowed only from X to Y. A further condition
    on the exercise of an option stays with that individual option.
    """
    if (
        remedy.kind not in {"right", "permission"}
        or not remedy.bearer
        or not remedy.action
        or remedy.exceptions
        or remedy.bearer[1] >= remedy.start
        or not _RESPONSE.match(text, *remedy.action)
        or _QUALIFIED.search(text, *remedy.range)
    ):
        return None
    a, b = remedy.bearer
    action = remedy.action[0]
    if action - b > 1600 or not (intro := _CHOICES.match(text, b, action)):
        return None
    lead = _TELL.search(text, max(0, a - 600), a)
    if not lead or parties.lookup(text[a:b]) != holder:
        return None
    actor = parties.lookup(lead["actor"])
    if not actor or actor == holder:
        return None
    if lead["sender"] and (
        parties.lookup(lead["sender"]) != actor or parties.lookup(lead["recipient"]) != holder
    ):
        return None
    start = _item_start(text, intro.end(), action)
    if start is None:
        return None
    if remedy.conditions:
        if len(remedy.conditions) != 1:
            return None
        c, d = remedy.conditions[0]
        if c != start or d > action or text[d:action].strip() != ",":
            return None
        gate = _OCCURRED.fullmatch(text, c, d)
        if not gate or gate["measure"].lower() not in lead["measure"].lower().split():
            return None
    elif start != action:
        return None
    extra = (lead.span("other"),) if lead["other"] else ()
    opening = lead.start("sender") if lead["sender"] else a
    return Miss(
        lead["actor"],
        lead.span("event"),
        lead.span("measure"),
        (*extra, (opening, intro.end()), *remedy.conditions),
    )


def promised(text: str, norm: Norm, use: Range) -> bool:
    """Require an undertaking to achieve the level and exclude reporting or best efforts."""
    return bool(
        norm.kind == "obligation"
        and norm.action
        and norm.action[0] < use[0]
        and use[1] <= norm.action[1]
        and not norm.conditions
        and not norm.exceptions
        and _TARGET.fullmatch(text, norm.action[0], use[0])
        and not _QUALIFIED.search(text, *norm.range)
    )


# Without a linked definition, require the same literal level and threshold.
# A monthly availability report and a promise of monthly availability often
# share every topical word. Only the latter commits to the level itself.
_HAS_CREDIT: Final = re.compile(r"\bservice\s+credits?\b", re.I)
_CREDIT: Final = re.compile(
    r"\b(?:shall|will|may|can|must|is\s+entitled\s+to)\s+"
    r"(?:(?P<issue>issue|pay|grant|give|provide)|claim|receive|deduct|recover|withhold)\s+"
    r"(?:(?:the|an?|any|applicable|monthly|corresponding|\d+(?:\.\d+)?%(?:\s+in)?)\s+){0,3}"
    r"service\s+credits?\b(?!\s+(?:cap|calculations?|claims?|reports?|requests?|formula"
    r"|plan|schedule|process|information|records?|policy|table|statements?)\b)",
    re.I,
)
_MEASURE: Final = (
    r"(?P<metric>(?:[\w-]+\s+){0,4}?(?:uptime|availability|response\s+rate|success\s+rate"
    r"|service\s+(?:levels?|standards?)|performance\s+(?:measures?|targets?|standards?)|KPIs?))"
)
_RATE: Final = r"(?P<rate>\d{1,3}(?:\.\d{1,8})?)\s*(?:%|per\s*cent\b)"
_SAID_RATE: Final = re.compile(_RATE, re.I)
_MINIMUM: Final = r"(?:(?:at\s+least|at\s+or\s+above|no\s+less\s+than)\s+)?"
_GOALS: Final = (
    rf"{_MEASURE}(?:\s+(?:of\s+)?{_MINIMUM}{_RATE})?",
    rf"{_MINIMUM}{_RATE}\s+{_MEASURE}",
)
_NAMED: Final = tuple(re.compile(rf"{goal}\s*[.;]?", re.I) for goal in _GOALS)
_WHEN: Final = r"\b(?:if|where|when)\s+"
_LEVEL: Final = r"(?:(?:the|any|each|an?)\s+)?"
_PERIOD: Final = (
    r"(?P<period>\s+(?:in|for|during|after|before|within|and|or)\s+"
    r"(?:[^.,;:\n]|\.(?=\d)){1,85})?"
    r"(?=\s*[,.;]|\s*$)"
)
_SHORTFALL: Final = (
    *(
        re.compile(
            rf"{_WHEN}(?P<actor>[\w-]+(?:\s+[\w-]+){{0,4}}?)\s+"
            r"(?:fails?\s+to|does\s+not|do\s+not)\s+(?:meet|achieve|attain|maintain)\s+"
            rf"{_LEVEL}{goal}{_PERIOD}",
            re.I,
        )
        for goal in _GOALS
    ),
    re.compile(
        rf"(?:{_WHEN}|\bfor\s+(?:each|every)\s+percentage\s+point\s+by\s+which\s+)"
        rf"{_LEVEL}{_MEASURE}\s+(?:falls?|drops?|is)\s+(?:below|under|less\s+than)\s+{_RATE}{_PERIOD}",
        re.I,
    ),
    *(
        re.compile(
            rf"{_WHEN}{_LEVEL}{goal}\s+(?:is|are)\s+not\s+"
            rf"(?:met|achieved|attained|maintained){_PERIOD}",
            re.I,
        )
        for goal in _GOALS
    ),
)
_CONTINGENT: Final = re.compile(
    r"\b(?:if|unless|though|even|where|when|and|or|without|only)\b", re.I
)
_CAPPED: Final = re.compile(
    r"\bsubject\s+to\s+(?:(?:an?|the|monthly|quarterly|annual|contractual)\s+){0,2}"
    r"(?:service\s+credit\s+)?(?:limit|cap)\b",
    re.I,
)
_MUST: Final = re.compile(r"\b(?:must|shall|will|undertakes?\s+to|agrees?\s+to)\s+", re.I)


def _goal(match: re.Match[str]) -> tuple[str, Decimal | None]:
    metric = " ".join(match["metric"].casefold().split())
    return metric, Decimal(match["rate"]) if match["rate"] else None


@dataclass(frozen=True, slots=True)
class Credit:
    """A credit tied to one failed performance target."""

    trigger: Range
    grant: Range | None
    """Absent for a cap, request or calculation that does not grant a credit."""
    goal: tuple[str, Decimal | None]
    performer: str
    issue: bool
    qualified: bool

    @property
    def explicit(self) -> bool:
        """Whether one named failure is sufficient for the credit."""
        return bool(self.performer) and not self.qualified

    def actor(self, _text: str, place: Range, parties: Parties) -> str | None:
        """Identify the party issuing or claiming the credit in an untagged sentence."""
        if not self.grant:
            return None
        start = place[0]
        first = self.trigger[1] if self.trigger[1] <= self.grant[0] else 0
        names = {p for _, _, p in parties.named_in(start + first, start + self.grant[0])}
        return names.pop() if len(names) == 1 else None

    def source(self, facts: Facts, before: int, parties: Parties, holder: str) -> Norm | None:
        """Require exactly one promise to meet this level by the correct performer."""
        if not self.grant or any(t.term.casefold() == self.goal[0] for t in facts.terms):
            return None  # The linked-definition reader handles defined levels.
        actor = parties.lookup(self.performer) if self.performer else None
        if self.performer and not actor:
            return None
        matches = []
        for n in facts.norms:
            if n.end > before or not n.bearer or not self.matches(facts.text, n):
                continue
            who = parties.subject(n.bearer).parties
            if len(who) != 1 or (actor and who != (actor,)):
                continue
            if self.issue == (holder in who):
                matches.append(n)
        return matches[0] if len(matches) == 1 else None

    def matches(self, text: str, norm: Norm) -> bool:
        """Distinguish achieving a target from monitoring it or trying to achieve it."""
        if norm.kind != "obligation" or norm.conditions or norm.exceptions:
            return False
        if _QUALIFIED.search(text, *norm.range):
            return False
        if norm.action:
            a, b = norm.action
        elif modal := _MUST.search(text, *norm.range):
            a, b = modal.end(), norm.end
        else:
            return False
        target = _TARGET.match(text, a, b)
        if not target:
            return False
        # A supplied action can stop before the rate. Read the rest of
        # the promise too, so a contradictory figure cannot disappear.
        if b < norm.end and _SAID_RATE.search(text, b, norm.end):
            b = norm.end
        return any(
            (goal := pattern.fullmatch(text, target.end(), b)) and _goal(goal) == self.goal
            for pattern in _NAMED
        )


def credit(said: str) -> Credit | None:
    """Read an explicit grant and retain any period needed to earn it."""
    if not _HAS_CREDIT.search(said):
        return None
    for pattern in _SHORTFALL:
        if match := pattern.search(said):
            rest = said[: match.start()] + " " + said[match.end() :]
            rest, capped = _CAPPED.subn(" ", rest)
            goal = _goal(match)
            grant = _CREDIT.search(said)
            if (
                _QUALIFIED.search(rest)
                or _CONTINGENT.search(rest)
                or _CONTINGENT.search(match["period"] or "")
                or (goal[1] is not None and goal[1] > 100)
            ):
                # Do not retry a qualified claim using only shared words.
                grant = None
            return Credit(
                match.span(),
                grant.span() if grant else None,
                goal,
                match.groupdict().get("actor", ""),
                bool(grant and grant["issue"]),
                bool(capped or match["period"]),
            )
    return None
