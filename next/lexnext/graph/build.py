# SPDX-License-Identifier: MIT
"""Link one contract's facts into a graph.

Every link records the rule that made it, the text behind it and a confidence.
The confidences are hand-set ranks: they order links, and nobody has measured
them as probabilities.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from itertools import pairwise
from typing import Final

from . import (
    audit_charges,
    breach_refs,
    breach_reports,
    breach_reviews,
    breach_topics,
    confidentiality,
    defects,
    defined_work,
    duty_terms,
    late_payments,
    payment_defaults,
    previous,
    price_lists,
    price_tables,
    recoveries,
    remittances,
    requirements,
    restoration,
    service_levels,
    signature_events,
    signature_failures,
    submissions,
    transfer_events,
    unmet,
)
from .any_breach import (
    MAY_BREACH,
    OTHER_PARTY,
    agreement_actor,
    as_data,
    default_only,
    folded,
    foreign_terms,
    limited_terms,
    read_remedies,
    relative_actor,
    sentences,
)
from .appointments import NON_CONTRACTING
from .condition_times import interruptions, named_period, on_demand
from .facts import (
    Amount,
    Clause,
    Deadline,
    Fact,
    Facts,
    Norm,
    Range,
    Reference,
    Term,
    joined_actions,
)
from .fit import (
    is_its_sum,
    is_its_time,
    is_sum_of_term,
    is_time_of_term,
    is_used_against,
    nearest_time,
)
from .intervals import Smallest as _Smallest
from .intervals import Within as _Within
from .model import ContractGraph, Edge, Node, Span
from .one_duty import read_named
from .timing import read_relation
from .who import UNKNOWN, Parties, Who
from .words import (
    ACTS_ON_BREACH,
    ANY_LOSS,
    ANY_MONEY,
    ANY_SUM,
    AUTOMATIC,
    BARE_BREACH,
    BEYOND_CONTROL,
    BROKE_CLAUSE,
    CAUSED_BY,
    COSTS,
    DEFECTS,
    DENIAL,
    EACH_TIME,
    ELSEWHERE,
    EXCUSED,
    FAILURE,
    GENERAL_BREACH,
    GONE_WRONG,
    INTEREST,
    IS_A_BREACH,
    IS_AN_EVENT,
    IS_BROKEN,
    LATENESS,
    LEANS,
    LIABILITY,
    LIABLE_FOR,
    LIMIT_START,
    MISSED,
    MONEY_BACK,
    NO_CONSENT,
    NO_DUTY,
    NO_FAILURE,
    NO_REMEDY,
    NOT_AGREED,
    ONLY_NAMED,
    ONLY_OWED,
    OWING,
    PAY_AT_MOST,
    PAY_GOODS,
    PAYING,
    PAYMENT_MADE,
    PAYS,
    POINTS_BACK,
    PROVISO,
    PUTS_RIGHT,
    REFUSES,
    RUNS,
    SAME_THING,
    SECOND_CHANCE,
    SOME_DUTIES,
    STATES_FACT,
    SUCH_BREACH,
    SUMS_AT_MOST,
    TAKE_FROM,
    THAT_CASE,
    THEN,
    UNPAID,
    UNTIL_PAID,
    WARRANTY,
    WHEN_LATE,
    content,
)

_THINKS: Final = re.compile(
    r"\b(?:believes?|considers?|determines?|decides?|finds?|learns?|suspects?|discovers?|thinks?"
    r"|(?:is|are)\s+(?:of\s+the\s+(?:opinion|view)|satisfied|aware)|becomes?\s+aware)\b",
    re.I,
)
_SENTENCE_END: Final = re.compile(
    r"(?<=[.;:])\s+(?=[A-Z(\"\u201c])|\n\s*\n|\n(?=\s*\(?\w{1,5}[.)])"
)
_BINDING: Final = frozenset({"obligation", "prohibition"})
_SURVIVES: Final = re.compile(r"\b(?:continue\w*\s+(?:to\s+apply|in\s+force)|surviv\w+)\b", re.I)
_NOT_APPLY: Final = re.compile(
    r"\b(?:(?:do|does|shall|will)\s+not\s+(?:apply|limit)|is\s+not\s+subject)\b", re.I
)
_LIMIT_LIFTED: Final = re.compile(
    r"\b(?:that|this|the|those|these)\s+(?:limits?|caps?|exclusions?|ceilings?)\s+"
    r"(?:do(?:es)?\s+not|do(?:es)?n['\u2019]t|shall\s+not|will\s+not)\s+apply\b",
    re.I,
)
_GIVES_WAY: Final = re.compile(
    r"\b(?:subject\s+to|except\s+(?:as|where|to\s+the\s+extent)?\s*(?:\w+\s+){0,3}(?:in|by|under)"
    r"|unless\s+\w+\s+(?:in|by|under))\s+(?:the\s+provisions\s+of\s+)?$",
    re.I,
)
_WINS: Final = re.compile(
    r"\b(?:notwithstanding|despite|in\s+spite\s+of|regardless\s+of)\s+"
    r"(?:(?:anything|any\s+provision|the\s+provisions?)\s+(?:\w+\s+){0,3}?(?:in|of)\s+)?$",
    re.I,
)
# "Upon a Default", "while an Event of Default is continuing". X stands for the term.
_EVENT: Final = re.compile(
    r"\W*(?:upon|on|after|following|during|while|if|when|where|whenever|once|in\s+case\s+of)\s+"
    r"(?:(?:the\s+occurrence\s+of|the\s+event\s+of)\s+)?(?:an?|any|the|such|each)?\s*X"
    r"(?:\s+(?:has|have|is|shall|occurs?|happens?|arises?|exists?|continues?)\b[^.;]{0,40})?\W*",
    re.I,
)
_DATES_IN: Final = re.compile(
    r"\b(?:dates?|deadlines?|milestones?|times?|targets?)\s+(?:set\s+out\s+|stated\s+|given\s+)?"
    r"(?:in|under|on)\s+(?:the|our|your|this)\s+",
    re.I,
)
_LIMB: Final = re.compile(
    r"\(\s*(?:[ivx]{1,4}|[a-h])\s*\)|\bor\s+(?=(?:fails?|(?:is|are)\s+in|(?:has|have|does|do)\s+not|breach)\b)",
    re.I,
)
_RELEASE: Final = re.compile(
    r"\breleases?\s+(?:\w+\s+){0,2}?(?:half|part|rest|balance|remainder|retention|deposit)\b", re.I
)
_LIABLE: Final = re.compile(rf"{LIABILITY.pattern}|{PAY_AT_MOST.pattern}", re.I)
# Words for money in general, which do not say which sum is meant.
_ANY_SUM: Final = frozenset(
    content(
        "pay payment payable sum amount money invoice fee charge price rent due owed owing full"
        " instalment make receive interest undisputed properly debt"
    )
)
_SHORT: Final = 60  # a passage that says little besides "for any such breach"
_OPENS: Final = re.compile(r"\s*(?:,|:)?\s*(?:\(?\w{1,4}[.)]\s*)?(?:[^.;:]{0,60}[,:]\s*)?")
_EVENT_OF_DEFAULT: Final = re.compile(r"\b(?:event|act)s?\s+of\s+default\b", re.I)
_IS_CAP: Final = re.compile(r"\W*(?:exceed|be\s+(?:limited|capped))\b", re.I)
_SKIPPED: Final = 4  # how many items of a list may hold no duty
_LISTS: Final = re.compile(r"[^.;:]{0,250}:\s*(?=\(?\w{1,3}[.)]\s)")  # "it will: A. pay; B. go"
_ITEM: Final = re.compile(r"(?<![^\s(])(\(?)([a-z]|\d{1,2})([.)])\s*$", re.I)
# "It will do this within 5 days", "Construction will be completed by 1 May".
_SAME_ACT: Final = re.compile(
    r"\b(?:tak(?:e|es|ing) (?:this|that|such) action|do(?:es)? (?:this|that|so)"
    r"|(?:this|that|such (?:work|action)|(?:the )?(?:works?|construction|installation|alterations?"
    r"|modifications?|repairs?|renovations?|improvements?|replacement))"
    r" (?:shall|will|must|is to|are to) be (?:done|completed|finished|made|carried out))\b",
    re.I,
)
_NEXT: Final = 300  # how near "such a breach" must stand to the duty it speaks of
_CONSENT: Final = frozenset(content("prior written consent approval permission either"))
_MADE_GOOD: Final = re.compile(r"\b(?:replac|repair|correct|remed|refund|credit|re-?perform)", re.I)
_LEAD: Final = 90  # how far back from a reference to look for "notwithstanding"


@dataclass(frozen=True, slots=True)
class BuildOptions:
    """Limits on what is linked."""

    minimum_topic_overlap: float = 0.34
    """How much of a failure's wording a duty must share before the two are joined."""


@dataclass(frozen=True, slots=True)
class Passage:
    """Words about a failure that no rule could tie to a duty."""

    remedy: str
    """Id of the duty or right that follows from the failure."""
    quote: str
    remedy_quote: str
    at_fault: tuple[str, ...] = ()
    """Ids of the parties said to have failed. Empty when the text does not say."""


@dataclass(frozen=True, slots=True)
class Candidate:
    """A duty that the failure may be a failure of."""

    duty: str
    quote: str
    clause: str | None
    parties: tuple[str, ...]


type Judge = Callable[[Passage, Sequence[Candidate]], Sequence[str]]


def build_graph(
    facts: Facts, options: BuildOptions | None = None, *, judge: Judge | None = None
) -> ContractGraph:
    """Link the facts of one document. Raises ``ValueError`` if they are not sound.

    ``judge`` is asked only about failures that the rules could not tie to a duty. It
    gets literal quotes and returns the ids of the duties meant, or none. Its links have
    the rule "judge" and a low confidence.
    """
    facts.check()
    return _Builder(facts, options or BuildOptions(), judge).run()


def _timed_duties(facts: Facts) -> ContractGraph:
    """Link actors and deadlines for passage searches without computing remedies."""
    facts.check()
    builder = _Builder(facts, BuildOptions())
    builder.link_duties()
    # A remittance can be a document or a sum. Only the second case
    # supports a payment answer. Other timing queries need no amount links.
    if facts.amounts and "remit" in facts.text.lower():
        builder.link_amounts()
    return builder.g


def _values(fact: Fact, skip: Iterable[str]) -> dict[str, object]:
    left_out = {"id", "start", "end", "confidence", "rule", *skip}
    return {
        f.name: value
        for f in fields(fact)
        if f.name not in left_out and (value := getattr(fact, f.name)) not in (None, (), "")
    }


@dataclass(slots=True, eq=False)
class _Duty:
    norm: Norm
    clause: str | None
    who: Who = UNKNOWN
    words: set[str] = field(default_factory=set)
    timed: bool = False
    denied: bool = False
    """Whether it takes a right away, which nobody can break."""


@dataclass(frozen=True, slots=True)
class _Payment:
    """What a duty says about paying."""

    after_late: bool
    """Whether it follows from late payment."""
    pays: bool
    back: bool
    """Whether it pays something back."""
    owing: bool
    goods: frozenset[str]
    """What it pays for, such as "rent"."""
    debts: frozenset[str]
    """Specific debts paid by the action, excluding incidental mentions."""
    creditor: str | None
    """Recipient directly identified by the payment command, if unambiguous."""


class _Builder:
    def __init__(self, facts: Facts, options: BuildOptions, judge: Judge | None = None) -> None:
        self.f = facts
        self.judge = judge
        self.o = options
        self.text = facts.text
        self.specific_triggers: list[Range] = []
        self.g = ContractGraph({facts.doc: facts.text})
        self.clauses: dict[str, Clause] = {c.id: c for c in facts.clauses}
        self.children: dict[str, list[str]] = defaultdict(list)
        for clause in facts.clauses:
            if clause.parent:
                self.children[clause.parent].append(clause.id)
        self.homes = _Smallest([(c.start, c.end, c.id) for c in reversed(facts.clauses)])
        self.parties = Parties(facts)
        self.recipients = transfer_events.Recipients(self.text, self.parties)
        self.joined = joined_actions(facts.norms)
        self.duties = [
            _Duty(n, self.clause_at(n.start, n.end))
            for n in sorted(facts.norms, key=lambda n: (n.start, n.action or n.range, n.end))
        ]
        self.duty_starts = [d.norm.start for d in self.duties]
        self.dated = {d.id for d in facts.deadlines if d.value is not None or d.date is not None}
        self.by_clause: dict[str, list[_Duty]] = defaultdict(list)
        for duty in self.duties:
            # A reference to a list item follows the act in it. The graph's
            # containment edge still describes the full quotation.
            if home := self.clause_at(*breach_refs.target(duty.norm)):
                self.by_clause[home].append(duty)
        # Two duties may quote the same sentence. Prefer the local action
        # for a sum, date or reference, retaining the shared lead as fallback.
        places = [(*self.joined[d.norm.id], d) for d in self.duties if d.norm.id in self.joined]
        places.extend((d.norm.start, d.norm.end, d) for d in self.duties)
        self.stated = _Smallest(places)
        self.triggers = _Within((s, e, d) for d in self.duties for s, e in d.norm.conditions)
        self.order = {duty: i for i, duty in enumerate(self.duties)}
        self.with_word: dict[str, list[_Duty]] = defaultdict(list)
        self.may_have_failed: dict[tuple[tuple[str, ...], str], dict[_Duty, None]] = {}
        self.payments: dict[_Duty, _Payment] = {}
        self.broken: dict[_Duty, bool] = {}
        self.stating: dict[_Duty, bool] = {}
        self.assurances: dict[str, previous.Assurance | None] = {}
        self.uses = _Within((s, e, t) for t in facts.terms for s, e in t.uses)
        self.deadlines = _Within((d.start, d.end, d) for d in facts.deadlines)
        self.amounts = _Within((a.start, a.end, a) for a in facts.amounts)
        self.references = _Within((r.start, r.end, r) for r in facts.references)
        cuts = [0, *(m.end() for m in _SENTENCE_END.finditer(self.text)), len(self.text)]
        self.cuts = sorted(set(cuts))
        self.party_words = content(" ".join(self.parties.names))

    # -- small helpers -------------------------------------------------------

    def span(self, where: Range) -> Span:
        return Span(self.f.doc, *where)

    def says(self, where: Range) -> str:
        return self.text[where[0] : where[1]]

    def clause_at(self, start: int, end: int) -> str | None:
        return self.homes.around(start, end)

    def under(self, clause_id: str) -> list[str]:
        out = [clause_id]
        for item in out:
            out.extend(self.children.get(item, ()))
        return out

    def duties_under(self, clause_ids: Iterable[str]) -> list[_Duty]:
        ids = dict.fromkeys(i for c in clause_ids for i in self.under(c))
        return [d for i in ids for d in self.by_clause.get(i, ())]

    def sentence(self, position: int) -> Range:
        index = bisect_right(self.cuts, position)
        end = self.cuts[index] if index < len(self.cuts) else len(self.text)
        return (self.cuts[index - 1], end)

    def refs_in(self, start: int, end: int) -> list[Reference]:
        return [
            r for _, _, r in self.references.overlapping(start, end) if isinstance(r, Reference)
        ]

    def link(
        self,
        source: str,
        target: str,
        kind: str,
        rule: str,
        evidence: Iterable[Range] = (),
        confidence: float = 1.0,
        attrs: Mapping[str, object] | None = None,
    ) -> bool:
        spans = tuple(self.span(r) for r in dict.fromkeys(evidence))
        return self.g.add_edge(
            Edge(source, target, kind, rule, spans, round(confidence, 3), attrs or {})
        )

    # -- the build -----------------------------------------------------------

    def link_duties(self) -> None:
        self.add_nodes()
        self.contain()
        self.bind()
        self.link_times()
        self.link_condition_times()

    def run(self) -> ContractGraph:
        self.link_duties()
        self.link_amounts()
        self.link_references()
        self.link_terms()
        self.link_breaches()
        self.link_caps()
        self.note_remedies()
        return self.g

    def note_remedies(self) -> None:
        """Keep the clauses that say what follows. They are joined to a duty when asked."""
        parts = sentences(self.text)
        remedies = read_remedies(self.f, self.parties, parts=parts, terms=self.duty_terms)
        found = [as_data(r) for r in remedies]
        if found:
            self.g.mark(self.document, remedies=found)
        bound = {d.norm.id: d.who.parties for d in self.duties}
        roles = {d.norm.id: d.who.role for d in self.duties if d.who.role}
        matches = read_named(
            self.f, self.parties, bound, roles=roles, parts=parts, terms=self.duty_terms
        )
        if self.specific_triggers:
            # A nearby report about a service or fee can share all its
            # words. Do not let the word matcher retry a resolved object.
            matches = [
                m
                for m in matches
                if not any(a < m.trigger[1] and m.trigger[0] < b for a, b in self.specific_triggers)
            ]
        named = [n.as_data() for n in matches]
        if named:
            self.g.mark(self.document, named_remedies=named)

    def add_nodes(self) -> None:
        f = self.f
        meta = {k: v for k, v in (("title", f.title), ("date", f.date)) if v}
        self.document = f"doc:{f.doc}"
        self.g.add_node(Node(self.document, "document", f.title or f.doc, attrs=meta))
        for clause in f.clauses:
            self.node(clause, "clause", clause.label, skip=("label", "parent"))
        for party in self.parties.entries:
            self.node(party, "party", party.name, skip=("mentions", "name"))
            if party.rule in NON_CONTRACTING:
                self.g.mark(party.id, contracting=False)
            if party.id in self.parties.appointments:
                self.g.mark(party.id, appointment=True)
        for term in f.terms:
            self.node(term, "term", term.term, skip=("uses", "term"))
        for deadline in f.deadlines:
            self.node(deadline, "deadline", self.says(deadline.range))
        for amount in f.amounts:
            self.node(amount, "amount", self.says(amount.range))
        for duty in self.duties:
            norm = duty.norm
            label = self.says(norm.action or norm.range)
            attrs: dict[str, object] = {"kind": norm.kind}
            if norm.action:
                attrs["action"] = norm.action
            if norm.id in self.joined:
                attrs["joined"] = True
                attrs["timing"] = norm.timing
            if norm.bearer:
                attrs["bearer"] = norm.bearer
            self.g.add_node(
                Node(norm.id, "duty", label, (self.span(norm.range),), norm.confidence, attrs)
            )
            for kind, places in (("if", norm.conditions), ("unless", norm.exceptions)):
                for number, place in enumerate(places, 1):
                    node_id = f"{norm.id}/{kind}{number}"
                    self.g.add_node(
                        Node(node_id, "condition", self.says(place), (self.span(place),))
                    )
                    self.link(norm.id, node_id, kind, "extracted", [place], norm.confidence)

    def node(self, fact: Fact, kind: str, label: str, skip: Iterable[str] = ()) -> None:
        attrs = {k: list(v) if isinstance(v, tuple) else v for k, v in _values(fact, skip).items()}
        self.g.add_node(
            Node(fact.id, kind, label, (self.span(fact.range),), fact.confidence, attrs)
        )

    def contain(self) -> None:
        for clause in self.f.clauses:
            self.link(clause.parent or self.document, clause.id, "contains", "numbering")
        for party in self.f.parties:
            self.link(self.document, party.id, "contains", "position")
        for fact in (*self.f.norms, *self.f.deadlines, *self.f.amounts, *self.f.terms):
            home = self.clause_at(fact.start, fact.end) or self.document
            self.link(home, fact.id, "contains", "position")
            if isinstance(fact, Term):
                if home != self.document:
                    self.link(home, fact.id, "defines", "position", [fact.range])
                named = self.parties.definition(fact)
                if named:
                    self.link(fact.id, named, "names", "same_name", [fact.range])
                for member in self.parties.collective(fact.term).parties:
                    self.link(fact.id, member, "names", "collective", [fact.range])

    def local_actors(self) -> dict[str, Who]:
        """Resolve specific bearers without creating document-wide aliases."""
        actors = self.parties.named_voice(self.f)
        actors.update(self.parties.counted_subjects(self.f))
        for parent, children in self.children.items():
            if len(children) < 2 or any(self.children.get(key) for key in children):
                continue
            items = sorted((self.clauses[key] for key in children), key=lambda c: c.start)
            if any(
                left.end > right.start or self.text[left.end : right.start].strip()
                for left, right in pairwise(items)
            ):
                continue
            commands = [(c, [d.norm for d in self.by_clause.get(c.id, ())]) for c in items]
            actors.update(self.parties.command_list(self.clauses[parent], commands))
        return actors

    def bind(self) -> None:
        local = self.local_actors()
        previous: _Duty | None = None
        for duty in self.duties:
            norm = duty.norm
            before: list[Range | Who] = list(norm.conditions)
            if norm.bearer:
                sentence = self.sentence(norm.bearer[0])
                if sentence[0] < norm.bearer[0]:
                    before.append((sentence[0], norm.bearer[0]))
            if previous and previous.clause == duty.clause:
                before.append(previous.who)
            who = self.parties.bearer(norm, before, local.get(norm.id, UNKNOWN))
            duty.who = who
            for party in who.parties:
                self.bound(duty, party, who)
            for place in norm.counterparties:
                if is_used_against(self.text, norm, place):
                    continue
                for party in self.parties.resolve(place, [who, *before]).parties:
                    if party not in who.parties or len(who.parties) > 1:
                        self.link(norm.id, party, "owed_to", "named", [place], 0.8)
            if who.parties:
                previous = duty
            duty.words = content(self.what_it_asks(norm), self.party_words)

    def what_it_asks(self, norm: Norm) -> str:
        """Return the words of a duty without its time limits and conditions."""
        if norm.id in self.joined and norm.action:
            return self.says(norm.action)
        said = list(self.says(norm.range))
        for start, end in (*norm.timing, *norm.conditions, *norm.exceptions):
            for i in range(max(start, norm.start), min(end, norm.end)):
                said[i - norm.start] = " "
        return "".join(said)

    def bound(self, duty: _Duty, party: str, who: Who) -> None:
        evidence = who.evidence or ((duty.norm.bearer,) if duty.norm.bearer else ())
        if appointment := self.parties.appointments.get(party):
            evidence = (*evidence, appointment)
        attrs: dict[str, object] = {"any_party": True} if who.generic else {}
        if who.role:
            attrs["role"] = who.role
            if condition := self.parties.role_condition(who.role):
                attrs["role_condition"] = condition
                evidence = (*evidence, condition)
        self.link(
            duty.norm.id,
            party,
            "bound",
            who.rule,
            evidence,
            who.confidence * duty.norm.confidence,
            attrs,
        )

    # -- time and money ------------------------------------------------------

    def smallest_home(self, fact: Fact) -> _Duty | None:
        """Return the one duty that states a fact, when several duties share a sentence."""
        return self.stated.around(fact.start, fact.end)

    def inside_any(self, fact: Fact, places: Iterable[Range]) -> bool:
        return any(s <= fact.start and fact.end <= e for s, e in places)

    def defined_in(self, term: Term, kind: type[Fact]) -> list[Fact]:
        index = self.deadlines if kind is Deadline else self.amounts
        return [
            f
            for _, _, f in index.overlapping(term.start, term.end)
            if isinstance(f, kind) and term.start <= f.start and f.end <= term.end
        ]

    def link_times(self) -> None:
        homes: dict[str, _Duty | None] = {}
        by_duty: dict[_Duty, list[Deadline]] = defaultdict(list)
        for deadline in self.f.deadlines:
            home = self.smallest_home(deadline)
            homes[deadline.id] = home
            if home is not None:
                by_duty[home].append(deadline)
        for duty in self.duties:
            norm = duty.norm
            interrupted = self.link_interruptions(norm)
            for place in norm.timing:
                stated = [
                    d for _, _, d in self.deadlines.overlapping(*place) if isinstance(d, Deadline)
                ]
                direct = [
                    d
                    for d in stated
                    if d.id not in interrupted
                    and not self.times_condition(norm, d)
                    and is_its_time(self.text, norm, d)
                ]
                for deadline in direct:
                    duty.timed = True
                    self.link(
                        norm.id, deadline.id, "due", "stated", [deadline.range],
                        0.97 * deadline.confidence,
                    )  # fmt: skip
                if stated:
                    continue
                for start, end, term in self.uses.overlapping(*place):
                    if not isinstance(term, Term) or self.is_event(term):
                        continue
                    times = [
                        d
                        for d in self.defined_in(term, Deadline)
                        if isinstance(d, Deadline) and is_time_of_term(self.text, term, d)
                    ]
                    for found in nearest_time(self.text, term, times):
                        if found.relation == "during" and not self.lasts(place, start):
                            continue
                        relation = self.relation_at(place, start)
                        if found.date and relation == "before" and norm.kind == "prohibition":
                            relation = "not_before"
                        duty.timed = True
                        self.link(
                            norm.id, found.id, "due", "defined_term",
                            [(start, end), found.range], 0.92 * found.confidence,
                            {"via": term.id, "relation": relation},
                        )  # fmt: skip
            if not duty.timed:
                for deadline in by_duty.get(duty, ()):
                    if deadline.id in interrupted:
                        continue
                    if self.inside_any(deadline, norm.exceptions):
                        continue
                    if self.inside_any(deadline, norm.conditions) and not on_demand(
                        self.text, norm, deadline
                    ):
                        continue
                    if is_its_time(self.text, norm, deadline):
                        duty.timed = True
                        self.link(
                            norm.id, deadline.id, "due", "same_words", [deadline.range],
                            0.75 * deadline.confidence,
                        )  # fmt: skip
        self.link_opening_times(homes)
        self.link_list_times(homes)
        self.link_same_act(homes)
        self.link_survival(homes)

    def link_interruptions(self, norm: Norm) -> set[str]:
        """Separate periods in 'failed, within ... , to ...' even in a flattened list."""
        blocked: set[str] = set()
        for when, context, role in interruptions(self.text, norm):
            start, end = when
            hits = [d for a, _, d in self.deadlines.overlapping(*when) if start <= a]
            if not hits and not named_period(self.text, when):
                continue
            blocked.update(d.id for d in hits)
            if hits and all(d.end <= end for d in hits):
                for limit in hits:
                    self.link(
                        norm.id,
                        limit.id,
                        "condition_time",
                        "interrupted_failure",
                        [context, limit.range],
                        min(norm.confidence, limit.confidence),
                        {"kind": role},
                    )
                continue
            # A named period can have no numeric value. A raw event can
            # also extend into the resumed act. Quote only the insertion.
            key = f"{norm.id}/period-{start}-{end}"
            confidence = min(0.7, norm.confidence)
            period = Deadline(
                id=key,
                start=start,
                end=end,
                relation=hits[0].relation if hits else read_relation(self.says(when)),
                confidence=confidence,
            )
            self.node(period, "deadline", self.says(when))
            home = self.clause_at(start, end) or self.document
            self.link(home, key, "contains", "position")
            self.link(
                norm.id,
                key,
                "condition_time",
                "interrupted_failure",
                [context, when],
                confidence,
                {"kind": role},
            )
        return blocked

    def is_limit(self, deadline: Deadline) -> bool:
        # A standalone event, such as "upon request", can be both the
        # condition and the time for acting. There is no period to separate.
        return deadline.id in self.dated or deadline.relation in ("within", "by", "at_least_before")

    def times_condition(self, norm: Norm, deadline: Deadline) -> bool:
        """Check for a time in a condition, including one shared by an entire list."""
        return (
            bool(norm.conditions or norm.exceptions)
            and self.is_limit(deadline)
            and self.inside_any(deadline, (*norm.conditions, *norm.exceptions))
        )

    def link_condition_times(self) -> None:
        """Keep time in a trigger apart from the time for exercising the right."""
        for duty in self.duties:
            norm = duty.norm
            if not (norm.conditions or norm.exceptions):
                continue
            due = {e.target for e in self.g.out(norm.id, "due")}
            for kind, places in (("unless", norm.exceptions), ("if", norm.conditions)):
                for place in places:
                    for start, end, limit in self.deadlines.overlapping(*place):
                        if start < place[0] or end > place[1] or limit.id in due:
                            continue
                        if not isinstance(limit, Deadline) or not self.is_limit(limit):
                            continue
                        self.link(
                            norm.id,
                            limit.id,
                            "condition_time",
                            "inside_condition",
                            [place, limit.range],
                            min(norm.confidence, limit.confidence),
                            {"kind": kind},
                        )

    def link_opening_times(self, homes: Mapping[str, _Duty | None]) -> None:
        """Give "Within 15 days of a request, provide the records" to the duty that follows."""
        for deadline in self.f.deadlines:
            if homes[deadline.id] or self.g.into(deadline.id, "due"):
                continue
            end = self.sentence(deadline.start)[1]
            i = bisect_left(self.duty_starts, deadline.end)
            if i == len(self.duties) or self.duty_starts[i] >= end:
                continue
            # Joined duties can share a start but end in a different order.
            stop = bisect_right(self.duty_starts, self.duty_starts[i], i + 1)
            duty = min(self.duties[i:stop], key=lambda d: d.norm.end)
            between = self.text[deadline.end : duty.norm.start]
            if (
                self.has_own_time(duty)
                or not _OPENS.fullmatch(between)
                or self.times_condition(duty.norm, deadline)
            ):
                continue
            duty.timed = True
            self.link(
                duty.norm.id, deadline.id, "due", "opens_sentence", [deadline.range],
                0.7 * deadline.confidence,
            )  # fmt: skip

    def link_list_times(self, homes: Mapping[str, _Duty | None]) -> None:
        """Give "by 1 May the Seller will: A. repair ...; B. paint ..." to every item."""
        for deadline in self.f.deadlines:
            lead = None if homes[deadline.id] else _LISTS.match(self.text, deadline.end)
            if lead is None:
                continue
            style, last = None, 0
            for i in range(bisect_left(self.duty_starts, lead.end()), len(self.duties)):
                duty = self.duties[i]
                start = duty.norm.start
                label = _ITEM.search(self.text, max(lead.end(), start - 8), start)
                if label is None:
                    if style is None:
                        break  # the list does not begin with a duty
                    continue
                name = label[2]
                looks = (label[1], label[3], name.isdigit(), name.isupper())
                place = int(name) if name.isdigit() else ord(name.lower()) - ord("a") + 1
                if style is None:
                    style = looks
                if looks != style:
                    continue
                if not last < place <= last + _SKIPPED:
                    break  # another list
                last = place
                if self.has_own_time(duty) or self.times_condition(duty.norm, deadline):
                    continue
                duty.timed = True
                self.link(
                    duty.norm.id, deadline.id, "due", "opens_list", [deadline.range],
                    0.7 * deadline.confidence,
                )  # fmt: skip

    def has_own_time(self, duty: _Duty) -> bool:
        """Whether a duty has a length of time or a date, not only "promptly"."""
        return any(e.target in self.dated for e in self.g.out(duty.norm.id, "due"))

    def link_same_act(self, homes: Mapping[str, _Duty | None]) -> None:
        """Give "The works will be completed by 1 May" to the duty just before it too."""
        by_end: list[_Duty] | None = None
        for deadline in self.f.deadlines:
            start = self.sentence(deadline.start)[0]
            if not _SAME_ACT.search(self.text, start, deadline.start):
                continue
            if by_end is None:
                # Pick the first of equal ranges, just as for an opening time.
                by_end = sorted(
                    self.duties, key=lambda d: (d.norm.end, d.norm.start, -self.order[d])
                )
            i = bisect_right(by_end, start, key=lambda d: d.norm.end)
            if not i:
                continue
            duty = by_end[i - 1]
            home = homes[deadline.id]
            if duty.timed or self.text[duty.norm.end : start].strip(" \n.;,)]"):
                continue
            if home and home.clause != duty.clause:
                continue
            if self.times_condition(duty.norm, deadline):
                continue
            duty.timed = True
            self.link(
                duty.norm.id, deadline.id, "due", "same_act", [deadline.range],
                0.7 * deadline.confidence,
            )  # fmt: skip

    def lasts(self, place: Range, use: int) -> bool:
        """Whether a duty runs for a defined period, unlike "at the end of the Term"."""
        lead = self.text[place[0] : use]
        return bool(re.search(r"\b(?:for|during|throughout|within|in)\s+(?:\w+\s+)?$", lead, re.I))

    def relation_at(self, place: Range, use: int) -> str:
        """How "by the Delivery Date" uses a date that is defined somewhere else."""
        return read_relation(self.text[place[0] : use])

    def link_survival(self, homes: Mapping[str, _Duty | None]) -> None:
        for deadline in self.f.deadlines:
            if homes[deadline.id] is not None or deadline.relation != "during":
                continue
            start, end = self.sentence(deadline.start)
            cue = _SURVIVES.search(self.text, start, end)
            if not cue:
                continue
            refs = [r for r in self.refs_in(start, deadline.start) if r.end <= cue.start()]
            for ref in refs:
                for duty in self.duties_under(ref.targets):
                    if duty.norm.kind in _BINDING and not self.times_condition(duty.norm, deadline):
                        self.link(
                            duty.norm.id, deadline.id, "due", "survival",
                            [ref.range, deadline.range], 0.85 * deadline.confidence,
                        )  # fmt: skip

    def link_amounts(self) -> None:
        found: set[str] = set()
        limited: set[str] = set()
        review: set[str] = set()
        tables: dict[str, price_tables.PriceTable | None] = {}
        if self.f.amounts:
            for duty in self.duties:
                if duty.norm.id in self.joined:
                    continue
                if group := self.link_price_list(duty):
                    found.add(duty.norm.id)
                    if group.rule == "defined_limits":
                        limited.add(duty.norm.id)
                    elif not group.entries:
                        review.add(duty.norm.id)
        for amount in self.f.amounts:
            home = self.smallest_home(amount)
            if home is None and amount.kind == "rate" and amount.cap is not None:
                # A proviso that limits a rate may itself open another norm.
                # Keep the rate with the action that states the charge.
                quoted = self.stated.around(amount.start, amount.start + 1)
                if (
                    quoted
                    and (action := quoted.norm.action)
                    and action[0] <= amount.start < action[1]
                ):
                    home = quoted
            if home is None:
                continue
            norm = home.norm
            if norm.id in review:
                continue  # Rows are available together for review, not as individual prices.
            if norm.id in limited and amount.kind == "formula":
                continue  # The defined limits replace the placeholder reference.
            asked = norm.action is not None and self.inside_any(amount, [norm.action])
            if not asked and self.inside_any(amount, (*norm.conditions, *norm.exceptions)):
                continue
            if not is_its_sum(self.text, norm, amount):
                continue
            found.add(norm.id)
            self.link(
                norm.id, amount.id, "amount", "stated", [amount.range], 0.95 * amount.confidence
            )
        for duty in self.duties:
            norm = duty.norm
            if norm.id in found:
                continue
            if self.link_schedule(norm, tables):
                continue
            where = self.joined.get(norm.id, norm.range)
            for start, end, term in self.uses.overlapping(*where):
                if not isinstance(term, Term) or any(
                    s <= start < e for s, e in (*norm.conditions, *norm.exceptions, *norm.timing)
                ):
                    continue
                if norm.kind == "exemption" or not self.is_priced(duty):
                    continue
                if re.search(
                    r"\b(?:part|portion|share)\s+of\s+(?:the\s+)?$",
                    self.text[max(0, start - 24) : start],
                ):
                    continue
                for stated in self.defined_in(term, Amount):
                    if not (isinstance(stated, Amount) and is_sum_of_term(self.text, term, stated)):
                        continue
                    self.link(
                        norm.id, stated.id, "amount", "defined_term",
                        [(start, end), stated.range], 0.88 * stated.confidence, {"via": term.id},
                    )  # fmt: skip

    def link_price_list(self, duty: _Duty) -> price_lists.PriceList | None:
        """Check an explicit list before treating its first figure as a standalone price."""
        n = self.order[duty] + 1
        stop = self.duty_starts[n] if n < len(self.duties) else len(self.text)
        prices = price_lists.following(self.text, duty.norm, self.amounts, stop)
        if not prices and self.f.terms:
            prices = price_lists.defined_limits(self.text, duty.norm, self.amounts, self.uses)
        if not prices:
            return None
        if not prices.entries:
            self.g.mark(duty.norm.id, price_review=prices.span, price_note=prices.note)
            for left, right, amount in self.amounts.overlapping(*prices.span):
                if prices.span[0] <= left and right <= prices.span[1] and not amount.caution:
                    self.g.mark(amount.id, caution=prices.note)
            return prices
        for i, entry in enumerate(prices.entries):
            attrs: dict[str, object] = {"caution": prices.note}
            confidence = entry.confidence
            if prices.definition:
                attrs["via"] = prices.definition.id
                confidence = min(confidence, prices.definition.confidence)
            if prices.events and (event := prices.events[i]):
                attrs["payment_time"] = event
            self.link(
                duty.norm.id, entry.id, "amount", prices.rule,
                [prices.lead, entry.range, prices.span], 0.85 * confidence,
                attrs,
            )  # fmt: skip
        return prices

    def link_schedule(self, norm: Norm, tables: dict[str, price_tables.PriceTable | None]) -> bool:
        """Keep an explicit price schedule with its action, reading each table at most once."""
        if not self.f.references or not self.f.amounts:
            return False
        request = price_tables.request(self.text, norm, self.joined.get(norm.id), self.references)
        if not request:
            return False
        subject, ref = request
        clause = self.clauses[ref.targets[0]]
        if clause.start < norm.end and norm.start < clause.end:
            return False
        if clause.id not in tables:
            tables[clause.id] = price_tables.read_table(self.text, clause, self.amounts)
        table = tables[clause.id]
        if not table or table.subject != subject:
            return self.link_named_price(norm, clause, ref)
        for cell in table.entries:
            self.link(
                norm.id, cell.id, "amount", "price_table",
                [ref.range, cell.range, table.span],
                0.8 * min(cell.confidence, ref.confidence, clause.confidence),
                {"via": clause.id},
            )  # fmt: skip
        return True

    def link_named_price(self, norm: Norm, schedule: Clause, ref: Reference) -> bool:
        """Use one named price section when the schedule contains no matching table."""
        if self.g.node(norm.id).attrs.get("price_review"):
            return False
        children = (self.clauses[key] for key in self.children.get(schedule.id, ()))
        price = price_tables.named_price(self.text, norm, ref, schedule, children, self.amounts)
        if not price:
            return False
        section = price.section
        if price.figure is None:
            self.g.mark(
                norm.id,
                price_review=section.range,
                price_section=section.id,
                price_note="Read the cited fee section before assigning an amount to this duty.",
            )
        else:
            cell = price.figure
            self.link(
                norm.id,
                cell.id,
                "amount",
                "named_price",
                [ref.range, cell.range, section.range],
                0.85
                * min(cell.confidence, ref.confidence, schedule.confidence, section.confidence),
                {
                    "via": section.id,
                    "caution": "Check the billing period and terms in the cited price section.",
                },
            )
        return True

    def is_priced(self, duty: _Duty) -> bool:
        """Whether a defined sum in a duty is what it pays, and not what it pays back."""
        action = self.says(duty.norm.action or duty.norm.range)
        if re.search(r"\brefund|\breimburs", action, re.I):
            return False
        return bool(
            PAYS.search(action)
            or "interest" in duty.words
            or re.search(r"\b(?:lend|advance)\b", action)
        )

    # -- references and terms ------------------------------------------------

    def link_references(self) -> None:
        for ref in self.f.references:
            home = self.clause_at(ref.start, ref.end)
            duty = self.smallest_home(ref)
            for target in ref.targets:
                if home and home != target:
                    self.link(home, target, "refers_to", "stated", [ref.range], ref.confidence)
                if duty:
                    self.link(
                        duty.norm.id, target, "refers_to", "stated", [ref.range], ref.confidence
                    )
            if home:
                self.link_priority(ref, home)
        self.link_lifted_limits()

    def link_lifted_limits(self) -> None:
        """Join "That limit does not apply to fraud" to the clause just before it."""
        for siblings in self.children.values():
            for before, after in pairwise(siblings):
                clause = self.clauses[after]
                cue = _LIMIT_LIFTED.search(self.text, clause.start, clause.end)
                if cue and _LIABLE.search(self.says(self.clauses[before].range)):
                    self.link(after, before, "overrides", "lifts_limit", [cue.span()], 0.85)

    def link_priority(self, ref: Reference, home: str) -> None:
        start, end = self.sentence(ref.start)
        lead = self.text[max(start, ref.start - _LEAD) : ref.start]
        # A list such as "clauses 5 and 6" is several references with one lead-in.
        lead = re.sub(r"(?:\b(?:clauses?|sections?|articles?|paragraphs?)\s*)?[\d.()a-z]*"
                      r"\s*(?:,|and|or)\s*$", "", lead)  # fmt: skip
        wins = ref.relation == "notwithstanding" or bool(_WINS.search(lead))
        yields = ref.relation == "subject_to" or bool(_GIVES_WAY.search(lead))
        if not wins and not yields:
            head = self.text[start : ref.start]
            spared = _NOT_APPLY.search(self.text, ref.end, min(end, ref.end + 60))
            wins = bool(spared) and not re.search(r"\b(?:if|under|to)\b", head, re.I)
        family = set(self.under(home))
        for target in ref.targets:
            if target in family or home in self.under(target):
                continue
            if wins:
                self.link(home, target, "overrides", "priority_words", [(start, ref.end)], 0.9)
            elif yields:
                self.link(target, home, "overrides", "gives_way", [(start, ref.end)], 0.9)

    def link_terms(self) -> None:
        for term in self.f.terms:
            for start, end in term.uses:
                home = self.clause_at(start, end)
                if home:
                    self.link(home, term.id, "uses", "stated", [(start, end)], term.confidence)
        for duty in self.duties:
            norm = duty.norm
            where = self.joined.get(norm.id, norm.range)
            for start, end, used in self.uses.overlapping(*where):
                if isinstance(used, Term):
                    self.link(duty.norm.id, used.id, "uses", "stated", [(start, end)])

    # -- what follows from a breach -------------------------------------------

    def read_failure_terms(self) -> None:
        """Index defaults in order so a later event can refer to an earlier one."""
        self.events: dict[str, tuple[Range, ...]] = {}
        for term in sorted(self.f.terms, key=lambda t: (t.start, t.end, t.id)):
            source = breach_refs.definition(self.text, term)
            if not source or self.elsewhere(self.says(source)):
                continue
            # A failure to cure a defined default may itself be given a name.
            if prior := self.event_source(source, cure_only=True):
                if len(prior.path) < 4:
                    self.events[term.id] = (*prior.path, source)
            elif any(ref.targets for ref in self.refs_in(*source)):
                self.events[term.id] = (source,)

    def link_payment_default(self) -> dict[str, Range]:
        """Connect a defined default to the underlying debt before guessing by topic."""
        event = payment_defaults.read(self.f, self.parties)
        if not event:
            return {}
        debts = [
            d
            for d in self.duties
            if d.who.parties == (event.debtor,) and event.promised(self.text, d.norm, self.parties)
        ]
        if len(debts) != 1:
            return {}
        linked = {}
        for remedy in self.duties:
            if (
                remedy.who.parties == (event.creditor,)
                and event.allows(self.text, remedy.norm)
                and not self.gives_chance(remedy)
                and not breach_refs.denies_remedy(self.says(remedy.norm.range))
            ):
                self.breach(
                    debts[0],
                    remedy,
                    "duty",
                    "payment_default",
                    event.definition,
                    0.88,
                    event.event,
                    event.grant,
                )
                linked[remedy.norm.id] = event.event
        return linked

    def link_required_standards(self) -> set[str]:
        """Bind 'these requirements' locally before a general topic match takes over."""
        claims = [
            (d, cue)
            for d in self.duties
            if (cue := requirements.CAUSE.match(self.text, *d.norm.range))
        ]
        if not claims:
            return set()
        sources = {d.norm.id: d for d in self.duties}
        index = requirements.Index(self.f, {key: d.who.parties for key, d in sources.items()})
        for remedy, cue in claims:
            claim = index.read(cue, remedy.norm.end)
            if not claim:
                continue
            children = sorted(
                (self.clauses[k] for k in self.children.get(remedy.clause, ()))
                if remedy.clause
                else (),
                key=lambda c: c.start,
            )
            lead = claim.timetable(self.text, remedy.norm.end, children)
            direct = [sources[key] for key in claim.duties]
            listed = (
                [
                    duty
                    for clause in children
                    for duty in self.by_clause.get(clause.id, ())
                    if duty.norm.kind == "obligation"
                    and duty.timed
                    and not duty.denied
                    and requirements.in_item(self.text, clause, duty.norm.action or duty.norm.range)
                ]
                if lead
                else []
            )
            if len({p for d in direct + listed for p in d.who.parties}) > 1:
                lead = None
            scope = "clause" if lead else "duty"
            for duty in direct:
                self.breach(
                    duty, remedy, scope, "these_requirements", claim.trigger, 0.88, claim.before
                )
            if lead:
                for duty in listed:
                    self.breach(
                        duty,
                        remedy,
                        scope,
                        "these_requirements",
                        claim.trigger,
                        0.82,
                        claim.before,
                        lead,
                    )
        return {d.norm.id for d, _ in claims}

    def link_audit(self, remedy: _Duty) -> bool:
        """Apply a finding of underpayment only to the named debtor and audited fee."""
        norm = remedy.norm
        if len(norm.conditions) != 1:
            return False
        place = norm.conditions[0]
        finding = audit_charges.FINDING.match(self.text, *place)
        if not finding:
            return False
        self.specific_triggers.append(place)
        payer = self.parties.lookup(finding["payer"])
        if (
            not payer
            or remedy.who.parties != (payer,)
            or remedy.who.rule != "named"
            or not norm.action
            or not audit_charges.follows(self.text, norm, finding)
            or breach_refs.denies_remedy(self.says(norm.range))
            or self.elsewhere(self.says(place))
        ):
            return True
        payments = [
            d
            for d in self.duties
            if d.norm.action
            and d.who.rule == "named"
            and d.who.parties == (payer,)
            and late_payments.regular_payment(self.text, d.norm, self.parties) == payer
        ]
        debt = finding["debt"]
        matches = [
            d for d in payments if audit_charges.same_sum(self.text, d.norm, self.parties, debt)
        ]
        if len(matches) == 1:
            source = matches[0]
            if audit_charges.adjustment(self.text, norm, source.norm, self.parties):
                self.breach(
                    source, remedy, "duty", "audit_adjustment", place, 0.88, source.norm.range
                )
        elif not matches and len(payments) == 1 and debt.lower() == "fees":
            self.review_revenue_share(payments[0], remedy, finding)
        return True

    def review_revenue_share(self, source: _Duty, remedy: _Duty, finding: re.Match[str]) -> None:
        """Require a correction to the same payee before suggesting a share could be a fee."""
        place = remedy.norm.conditions[0]
        for _, _, other in self.triggers.overlapping(*place):
            payment = other.norm
            if (
                payment.conditions == (place,)
                and payment.action
                and other.who.rule == "named"
                and other.who.parties == remedy.who.parties
                and audit_charges.follows(self.text, payment, finding)
                and not breach_refs.denies_remedy(self.says(payment.range))
                and audit_charges.same_recipient(
                    self.text, source.norm, remedy.norm, payment, self.parties
                )
            ):
                self.breach(
                    source,
                    remedy,
                    "duty",
                    "audit_adjustment",
                    place,
                    0.78,
                    source.norm.range,
                    payment.action,
                    certain=False,
                )
                break

    def link_defined_work(self, remedy: _Duty) -> bool:
        """Follow the defined object of a failure to provide work back to the promise."""
        case = defined_work.shortfall(self.text, remedy.norm)
        if not case:
            return False
        uses = []
        sources = []
        for a, b, term in self.uses.overlapping(case.after, case.trigger[1]):
            if (
                not isinstance(term, Term)
                or term.end > case.trigger[0]
                or term.term.lower() in {"agreement", "contract"}
            ):
                continue
            uses.append((a, b))
            source = self.stated.around(term.end - 1, term.end)
            if source and defined_work.declared(self.text, source.norm, term):
                sources.append((source, (a, b)))
        if not sources:
            return False
        self.specific_triggers.append(case.trigger)
        actor = self.parties.lookup(case.actor)
        if (
            not actor
            or remedy.who.parties != (actor,)
            or remedy.who.rule != "named"
            or not case.refund(self.text, remedy.norm)
            or breach_refs.denies_remedy(self.says(remedy.norm.range))
            or self.elsewhere(self.says(case.trigger))
            or self.excuses(remedy)
        ):
            return True
        if not case.names(self.text, sorted(uses)):
            # A report on the work may carry its own refund. Require the
            # actual promise to repeat the entire act in that case.
            wording = case.wording(self.text)
            match = self.reviewed_duty(
                remedy,
                case.trigger,
                Who((actor,), "named", 0.9),
                lambda act: " ".join(act.lower().split()).rstrip(",.;") == wording,
            )
            if match:
                self.breach(
                    match, remedy, "duty", "defined_work", case.trigger, 0.9, match.norm.range
                )
            return True
        for duty, use in sources:
            if (
                duty.who.parties == (actor,)
                and duty.who.rule == "named"
                and case.promised(self.text, duty.norm)
            ):
                self.breach(
                    duty,
                    remedy,
                    "duty",
                    "defined_work",
                    case.trigger,
                    0.9,
                    use,
                    duty.norm.range,
                )
        return True

    def link_repayment(self, remedy: _Duty) -> bool:
        """Match a loan by its definition and an express promise by the same borrower."""
        norm = remedy.norm
        if (
            norm.kind != "obligation"
            or not norm.action
            or not PAYS.search(self.says(norm.action))
            or not norm.bearer
            or norm.exceptions
            or len(norm.conditions) != 1
            or not remedy.who.parties
            or remedy.who.rule not in {"named", "collective"}
            or remedy.who.alternatives
            or not (event := late_payments.REPAYMENT.fullmatch(self.text, *norm.conditions[0]))
            or self.says(norm.bearer).casefold() != event["actor"].casefold()
        ):
            return False
        loans = [
            t
            for a, b, t in self.uses.overlapping(*event.span("debt"))
            if isinstance(t, Term)
            and (a, b) == event.span("debt")
            and t.term.casefold() == event["debt"].casefold()
        ]
        if len(loans) != 1:
            return False
        debt = loans[0]
        matches = [
            d
            for d in self.duties
            if debt.end <= d.norm.start
            and d.norm.end <= event.start()
            and d.who.parties == remedy.who.parties
            and not d.who.alternatives
            and d.norm.bearer
            and self.says(d.norm.bearer).casefold() == event["actor"].casefold()
            and late_payments.promises_repayment(self.text, d.norm, debt)
        ]
        if len(matches) != 1:
            return False
        self.breach(
            matches[0], remedy, "duty", "defined_repayment", event.span(), 0.9,
            debt.range, matches[0].norm.range,
        )  # fmt: skip
        return True

    def link_service_level(self, remedy: _Duty) -> bool:
        """Require one performance promise by the actor who failed to meet that very measure."""
        missed = service_levels.missed(self.text, remedy.norm)
        if not missed and len(remedy.who.parties) == 1:
            missed = service_levels.listed(
                self.text, remedy.norm, self.parties, remedy.who.parties[0]
            )
        if not missed or not (actor := self.parties.lookup(missed.actor)):
            return False
        terms = [
            term
            for a, b, term in self.uses.overlapping(*missed.measure)
            if isinstance(term, Term) and (a, b) == missed.measure
        ]
        if len(terms) != 1:
            return False
        matches = [
            (d, use)
            for use in terms[0].uses
            if (d := self.stated.around(*use))
            and d.who.parties == (actor,)
            and service_levels.promised(self.text, d.norm, use)
        ]
        if len(matches) == 1:
            source, measure = matches[0]
            self.breach(
                source,
                remedy,
                "duty",
                "service_level",
                missed.trigger,
                0.88,
                measure,
                terms[0].range,
                *missed.conditions,
            )
            return True
        return False

    def link_credit(self, remedy: _Duty) -> bool:
        """Require one literal performance target when the credit has no linked definition."""
        norm = remedy.norm
        if norm.kind not in {"obligation", "permission", "right"}:
            return False
        start = norm.start
        if not norm.conditions and self.text[max(0, start - 12) : start].rstrip().endswith(","):
            # A percentage-point formula can end just before the extracted grant.
            start = max(self.sentence(start)[0], start - 180)
        credit = service_levels.credit(self.text[start : norm.end])
        if not credit:
            return False
        trigger = start + credit.trigger[0], start + credit.trigger[1]
        if self.refs_in(*trigger):
            return False
        if any(e.rule == "service_level" for e in self.g.into(norm.id, "on_breach")):
            return True
        if norm.conditions and norm.conditions != (trigger,):
            return True  # The supplied conditions add other requirements.
        if norm.exceptions or len(remedy.who.parties) != 1:
            return True
        holder = remedy.who.parties[0]
        actor = credit.actor(self.text, (start, norm.end), self.parties)
        if actor and actor != holder:
            return True
        if source := credit.source(self.f, start, self.parties, holder):
            duty = next(d for d in self.duties if d.norm.id == source.id)
            self.breach(
                duty,
                remedy,
                "duty",
                "service_credit",
                trigger,
                0.87,
                source.range,
                certain=credit.explicit and actor == holder and remedy.who.rule == "named",
            )
        # A report or a different number must not win on topic overlap.
        return True

    def titled_section(self, home: str | None) -> Clause | None:
        """Return the closest clause with a title of its own."""
        while home:
            section = self.clauses[home]
            if section.heading:
                return section
            home = section.parent
        return None

    def link_injunctions(self) -> None:
        """Apply a grant enforcing 'the foregoing restrictions' within its section."""
        for case in confidentiality.grants(self.text):
            home = self.clause_at(case.event[0], case.grant[1])
            section = self.titled_section(home)
            if not section or not (title := confidentiality.title(self.text, section)):
                continue
            sources = [
                d
                for d in self.duties_under([section.id])
                if d.norm.end <= case.event[0]
                and confidentiality.protects(self.text, d.norm, case.event)
                and self.titled_section(d.clause) == section
            ]
            for where, kind in ((case.grant, "injunction"), (case.award, "award_costs")):
                if not where or self.clause_at(*where) != home:
                    break
                if not (remedy := self.stated.around(*where)):
                    continue
                if remedy.clause != home or not case.supports(self.text, remedy.norm, where):
                    break  # A qualified or denied injunction cannot establish a costs award.
                for duty in sources:
                    self.breach(
                        duty, remedy, "clause", kind, case.event, 0.85, title, case.grant, where
                    )

    def link_restraint(self, remedy: _Duty) -> bool:
        """Resolve 'restrain Pike from violating this covenant' within its own clause."""
        norm = remedy.norm
        if norm.kind not in {"right", "permission"}:
            return False
        act = norm.action or norm.range
        case = breach_refs.RESTRAINT.search(self.text, *act)
        if not case:
            return False
        owner = self.parties.lookup(case["actor"])
        home = remedy.clause
        if (
            not owner
            or not home
            or len(remedy.who.parties) != 1
            or remedy.who.rule != "named"
            or norm.exceptions
            or norm.conditions
            or owner in remedy.who.parties
            or not breach_refs.INJUNCTION.search(self.text, norm.start, case.start())
            or re.match(r"\s+\w", self.text[case.end() : norm.end])
            or any(r.targets != (home,) for r in self.refs_in(*case.span("ref")))
        ):
            return True
        earlier = [
            duty
            for duty in self.by_clause[home]
            if duty.norm.end <= norm.start
            and duty.norm.kind == "prohibition"
            and (not duty.who.parties or owner in duty.who.parties)
        ]
        if len(earlier) != 1:
            return True
        duty = earlier[0]
        if duty.who.parties != (owner,) or duty.who.rule != "named":
            return True
        if any(
            d.norm.kind == "obligation"
            and owner in d.who.parties
            and duty.norm.end <= d.norm.start < norm.start
            for d in self.by_clause[home]
        ):
            return True  # A later undertaking could be "this covenant".
        self.breach(duty, remedy, "duty", "restrained_party", case.span(), 0.9, duty.norm.range)
        return True

    def link_decisions(self, remedy: _Duty) -> list[Range]:
        """Keep each reason for refusing or recovering funds with the relevant duty."""
        if filing := self.link_filing_decision(remedy):
            return [filing]
        cases = recoveries.read(
            self.text, remedy.norm, self.parties, self.sentence(remedy.norm.start)[1]
        )
        for case in cases:
            self.specific_triggers.append(case.trigger)
            if isinstance(case, recoveries.Access):
                if case.place:
                    self.link_denied_access(remedy, case)
                continue
            if not case.owner:
                continue
            actor = Who((case.owner,), "named", 0.9)
            matches = []
            for duty in self.able_to_fail(remedy, case.trigger, actor):
                if duty.who.parties != actor.parties or duty.who.rule not in {"named", "addressed"}:
                    continue
                match = case.requires(self.text, duty.norm, self.parties)
                if match is not None:
                    matches.append((duty, match))
            if len(matches) == 1:
                duty, certain = matches[0]
                self.breach(
                    duty,
                    remedy,
                    "duty",
                    "grant_recovery",
                    case.trigger,
                    0.88,
                    duty.norm.range,
                    certain=certain,
                )
        return [case.trigger for case in cases]

    def link_denied_access(self, remedy: _Duty, case: recoveries.Access) -> None:
        """Keep inspection by unspecified authorised staff for review."""
        eligible = [
            d
            for d in self.duties
            if d.norm.kind == "obligation"
            and not d.norm.exceptions
            and d.who.rule in {"named", "addressed"}
            and len(d.who.parties) == 1
            and d.who.parties[0] != case.recipient
        ]
        if not case.delegated:
            entries = [d for d in eligible if case.requires(self.text, d.norm, self.parties)]
            if len(entries) == 1:
                self.breach(
                    entries[0],
                    remedy,
                    "duty",
                    "grant_recovery",
                    case.trigger,
                    0.88,
                    entries[0].norm.range,
                    certain=case.clear,
                )
            return
        pairs = [
            (visit, books)
            for visit, books in pairwise(eligible)
            if visit.clause == books.clause
            and visit.who.parties == books.who.parties
            and case.pair(self.text, visit.norm, books.norm, self.parties)
        ]
        if len(pairs) == 1:
            visit, books = pairs[0]
            for duty in (visit, books):
                self.breach(
                    duty,
                    remedy,
                    "duty",
                    "grant_recovery",
                    case.trigger,
                    0.78,
                    visit.norm.range,
                    books.norm.range,
                    certain=False,
                )

    def link_restoration(self, remedy: _Duty) -> bool:
        """Match a repair to the harm avoided or reconnection to a local disconnection."""
        if remedy.who.rule != "named" or len(remedy.who.parties) != 1:
            return False
        owner = remedy.who.parties[0]
        case = restoration.read(self.text, remedy.norm, owner, self.parties)
        if not case:
            return False
        matches = []
        for duty in self.able_to_fail(remedy, case.trigger, remedy.who):
            if duty.who.parties != (owner,) or duty.who.rule != "named":
                continue
            end, start = duty.norm.end, remedy.norm.start
            adjacent = (
                duty.clause == remedy.clause
                and end <= start <= end + 15
                and not self.text[end:start].strip(" \t\r\n.")
            )
            if case.follows(self.text, duty.norm, local=adjacent):
                matches.append(duty)
        if len(matches) == 1:
            duty = matches[0]
            rule = "caused_damage" if case.item else "reconnection"
            self.breach(
                duty,
                remedy,
                "duty",
                rule,
                case.trigger,
                0.88,
                duty.norm.range,
                certain=case.certain(self.text, duty.norm),
            )
        return True

    def link_filing_decision(self, remedy: _Duty) -> Range | None:
        """Check the sender, recipient and named filing before linking a refusal."""
        actors = remedy.who.parties
        holder = actors[0] if len(actors) == 1 and remedy.who.rule == "named" else ""
        case = submissions.decision(self.text, remedy.norm, holder, self.parties)
        if not case:
            return None
        self.specific_triggers.append(case.fault)
        if case.sender:
            sender = Who((case.sender,), "named", 0.9)
            matches = [
                d
                for d in self.able_to_fail(remedy, case.fault, sender)
                if d.who.parties == sender.parties
                and d.who.rule == "named"
                and case.requires(self.text, d.norm, holder, self.parties)
            ]
            if len(matches) == 1:
                duty = matches[0]
                self.breach(
                    duty, remedy, "duty", "filing_refusal", case.fault, 0.9, duty.norm.range
                )
        return case.fault

    def link_invoice_rejection(self, remedy: _Duty) -> bool:
        """Keep a refusal tied to the specified sender, invoice form and supporting document."""
        case = submissions.rejection(self.text, remedy.norm)
        if not case:
            return False
        sender = self.parties.lookup(self.says(case.sender))
        holder = self.parties.lookup(self.says(case.holder))
        if not sender or not holder or holder == sender or remedy.who.parties != (holder,):
            return True
        for duty in self.able_to_fail(remedy, case.fault, Who((sender,), "named", 0.9)):
            if duty.who.parties != (sender,) or duty.who.rule != "named":
                continue
            if required := case.requires(self.text, duty.norm, holder, self.parties):
                self.breach(
                    duty,
                    remedy,
                    "duty",
                    "invoice_rejection",
                    case.fault,
                    0.9,
                    case.sender,
                    *required,
                )
        return True

    def link_late_filing(self, remedy: _Duty) -> bool:
        """Keep an unnamed filer unresolved if more than one deadline fits."""
        late = submissions.late_filing(self.text, remedy.norm)
        if not late:
            return False
        matches = []
        for duty in self.able_to_fail(remedy, late.fault, UNKNOWN):
            source = late.submission(self.text, duty.norm, local=duty.clause == remedy.clause)
            if source:
                matches.append((duty, source))
        if len(matches) == 1:
            duty, source = matches[0]
            self.breach(duty, remedy, "duty", "late_filing", late.fault, 0.85, source)
        return True

    def link_omitted_notice(self, remedy: _Duty) -> bool:
        """Link the cost of proceeding without the notice required just before."""
        who = remedy.who
        if len(who.parties) != 1 or who.rule not in {"named", "pronoun"}:
            return False
        event = breach_reports.omitted(self.text, remedy.norm, self.parties, who.parties[0])
        if not event:
            return False
        matches = [
            duty
            for duty in self.able_to_fail(remedy, event.span(), who)
            if duty.clause == remedy.clause
            and duty.who.parties == who.parties
            and duty.who.rule in {"named", "pronoun"}
            and breach_reports.required_notice(self.text, duty.norm, event)
        ]
        if len(matches) == 1:
            duty = matches[0]
            self.breach(
                duty, remedy, "duty", "omitted_notice", event.span(), 0.88,
                duty.norm.range, *duty.norm.conditions,
            )  # fmt: skip
            return True
        return False

    def link_service_charge(self, remedy: _Duty) -> bool:
        """Read 'late payments will be assessed a service fee' even with a statutory proviso."""
        norm = remedy.norm
        if not (fee := late_payments.SERVICE_CHARGE.search(self.text, *norm.range)):
            return False
        if norm.kind == "obligation" and not norm.exceptions:
            start, end = self.sentence(fee.start())
            charge = late_payments.service_charge(self.f, (start, max(end, norm.end)), self.parties)
            if charge:
                trigger, payer, debts = charge
                sources = {n.id for n in debts}
                for duty in self.duties:
                    if duty.norm.id in sources and duty.who.parties == (payer,):
                        self.breach(duty, remedy, "duty", "assessed_charge", trigger, 0.88)
        return True

    def link_breaches(self) -> None:
        self.duty_terms = duty_terms.Index(self.f)
        self.read_failure_terms()
        claimed = self.link_payment_default()
        weights: Counter[str] = Counter()
        for duty in self.duties:
            weights.update(duty.words)
            for word in duty.words:
                self.with_word[word].append(duty)
            duty.timed = duty.timed or bool(duty.norm.timing)
            duty.denied = bool(DENIAL.search(self.says(duty.norm.range)))
        standards = self.link_required_standards()
        self.link_injunctions()
        shared: tuple[Range, list[Range]] | None = None
        loose: list[tuple[_Duty, Range, Who]] = []
        for index, duty in enumerate(self.duties):
            if (
                duty.norm.id in standards
                or self.link_audit(duty)
                or (self.f.terms and self.link_defined_work(duty))
                or self.excuses(duty)
                or self.link_invoice_rejection(duty)
                or self.link_late_filing(duty)
            ):
                continue
            resolved = self.link_decisions(duty)
            if (
                resolved
                and len(duty.norm.conditions) == 1
                and any(
                    a < duty.norm.conditions[0][1] and duty.norm.conditions[0][0] < b
                    for a, b in resolved
                )
            ):
                continue
            if (
                breach_refs.denies_remedy(self.says(duty.norm.range))
                or self.link_restraint(duty)
                or self.link_restoration(duty)
                or self.link_omitted_notice(duty)
                or self.link_service_charge(duty)
            ):
                continue
            if self.f.terms and (self.link_service_level(duty) or self.link_repayment(duty)):
                continue
            if self.link_credit(duty) or self.link_unmet(duty):
                continue
            places = self.failures(duty)
            sentence = self.sentence(duty.norm.start)
            if duty.norm.kind == "exemption":
                places = [p for p in places if SAME_THING.search(self.says(p)) or self.cites(p)]
            elif not places and shared and shared[0] == sentence and self.leans(duty):
                places = shared[1]
            if places:
                shared = (sentence, places)
            for limb, at_fault, missed in self.failure_parts(duty, places):
                if claimed.get(duty.norm.id) == limb or any(
                    a < limb[1] and limb[0] < b for a, b in resolved
                ):
                    continue
                before = len(self.g.into(duty.norm.id, "on_breach"))
                self.link_failure(index, duty, limb, at_fault, weights, missed_report=missed)
                if len(self.g.into(duty.norm.id, "on_breach")) == before:
                    loose.append((duty, limb, at_fault))
            said = self.says(duty.norm.range)
            second = THEN.search(said) and not duty.norm.conditions
            if (TAKE_FROM.search(said) or second) and not places:
                self.follow_remedy(index, duty, second=bool(second))
            if not places and DEFECTS.search(said) and not WARRANTY.search(said):
                if self.defect_claim(duty):
                    continue
                self.make_good(duty)
            if not places and PUTS_RIGHT.search(said):
                wrong = [c for c in duty.norm.conditions if GONE_WRONG.search(self.says(c))]
                loose += [(duty, c, UNKNOWN) for c in wrong]
        for remedy, place, at_fault in loose:
            self.leave_open(remedy, place, at_fault)

    def failure_parts(
        self, duty: _Duty, places: Sequence[Range]
    ) -> Iterable[tuple[Range, Who, bool]]:
        """Read each failure with its actor, keeping reports separate from other defaults."""
        if not places:
            return
        named: list[tuple[Range, Who, breach_reports.Report | None]] = []
        general: list[tuple[Range, Who, breach_reports.Report | None]] = []
        for place in places:
            for limb in self.limbs(place):
                cue = GENERAL_BREACH.search(self.says(limb))
                report = breach_reports.read(cue, self.parties) if cue else None
                if report and not report.missed:
                    if report.breaker:
                        general.append((limb, report.breaker, report))
                    continue
                group = general if cue and not report else named
                failure = FAILURE.search(self.text, *limb)
                if failure and breach_reports.reported_invoice(self.text, limb, failure.span()):
                    continue
                if failure and (owner := self.parties.failure_owner(limb, at=failure.start())):
                    span, actor = owner
                    if actor.parties:
                        group.append((span, actor, report))
                else:
                    group.append((limb, self.blame(duty, limb), report))
        # Named failures go first, so that a catch-all does not take their links.
        parts = named + general
        shared = next((actor for _, actor, report in parts if not report and actor.parties), None)
        for limb, actor, report in parts:
            who = shared if shared and not report and not actor.parties else actor
            yield limb, who, bool(report and report.missed)

    def link_unmet(self, remedy: _Duty) -> bool:
        """Suggest one earlier promise that could have prevented the stated event."""
        norm = remedy.norm
        if (
            norm.kind not in {"right", "permission", "obligation"}
            or norm.exceptions
            or len(norm.conditions) > 1
        ):
            return False
        said = self.says(norm.range)
        event = unmet.charge(said)
        if not event and norm.kind in {"right", "permission"}:
            event = unmet.read(said)
        if not event:
            return False
        if event.recipient:
            holder = self.parties.lookup(event.recipient)
        else:
            holder = remedy.who.parties[0] if len(remedy.who.parties) == 1 else None
        if not holder:
            return False
        a, b = event.trigger
        trigger = norm.start + a, norm.start + b
        if (norm.conditions and norm.conditions[0] != trigger) or self.refs_in(*trigger):
            return False
        if source := event.source(self.f, norm.start, self.parties, holder):
            duty = next(d for d in self.duties if d.norm.id == source.id)
            self.breach(duty, remedy, "duty", event.rule, trigger, 0.8, source.range, certain=False)
        # A shared topic alone cannot turn a report of a fault into a duty to cure it.
        return True

    def defect_claim(self, remedy: _Duty) -> bool:
        """Offer a warranty for review when its maker indemnifies for that defect."""
        norm = remedy.norm
        if (
            norm.kind != "obligation"
            or norm.exceptions
            or len(norm.conditions) > 1
            or len(remedy.who.parties) != 1
            or remedy.who.rule != "named"
        ):
            return False
        claim = defects.claim(self.says(norm.range))
        if claim is None:
            return False
        item, (a, b) = claim
        trigger = norm.start + a, norm.start + b
        if norm.conditions:
            start, end = norm.conditions[0]
            if not (start <= trigger[0] and trigger[1] <= end):
                return False
            trigger = start, end
        warranties = [
            d
            for d in self.duties
            if d.norm.end <= norm.start
            and d.norm.kind == "obligation"
            and not (d.norm.conditions or d.norm.exceptions)
            and d.who.rule == "named"
            and d.who.parties == remedy.who.parties
            and defects.warranted(self.says(d.norm.range)) == item
        ]
        if len(warranties) != 1:
            return False
        # A warranty period and an injury requirement can differ. Neither
        # the warranty nor the existence of a defect establishes liability.
        duty = warranties[0]
        self.breach(
            duty, remedy, "duty", "defect_claim", trigger, 0.8, duty.norm.range, certain=False
        )
        return True

    def make_good(self, remedy: _Duty) -> None:
        """Link "any defects must be replaced" to the warranty beside it."""
        said = self.says(remedy.norm.range)
        if remedy.norm.kind != "obligation" or not _MADE_GOOD.search(said):
            return
        warranties = [
            duty
            for duty in self.duties
            if duty is not remedy
            and duty.norm.kind == "obligation"
            and self.may_fail(duty, remedy.who)
            and (duty.clause == remedy.clause or self.siblings(duty, remedy))
            and WARRANTY.search(self.says(duty.norm.range))
            and defects.compatible(self.says(duty.norm.range), said)
        ]
        if len(warranties) == 1:
            self.breach(warranties[0], remedy, "duty", "warranty", remedy.norm.range, 0.8)

    def excuses(self, duty: _Duty) -> bool:
        """Link "not liable for a failure beyond its control" to all it excuses."""
        said = self.says(duty.norm.range)
        if duty.norm.kind != "exemption" or not EXCUSED.search(said):
            return False
        causes = (duty.norm.range, *duty.norm.conditions)
        if not any(BEYOND_CONTROL.search(self.says(c)) for c in causes):
            return False
        for other in self.duties:
            freed = not duty.who.parties or set(other.who.parties) & set(duty.who.parties)
            if other.norm.kind in _BINDING and other.who.parties and freed:
                self.breach(other, duty, "agreement", "excuse", duty.norm.range, 0.8)
        return True

    def leave_open(self, remedy: _Duty, place: Range, at_fault: Who) -> None:
        """Ask the judge what a failure is a failure of, or mark its remedy as unlinked."""
        known = {e.source for e in self.g.into(remedy.norm.id, "on_breach")}
        if (
            self.judge is not None
            and (omitted := breach_refs.exclusions(self.f, place, *remedy.norm.exceptions))
            is not None
        ):
            passage = Passage(
                remedy.norm.id,
                self.says(place),
                self.says(remedy.norm.range),
                at_fault.parties,
            )
            offered = {
                d.norm.id: Candidate(
                    d.norm.id,
                    self.says(d.norm.range),
                    self.clauses[d.clause].label if d.clause else None,
                    d.who.parties,
                )
                for d in self.duties
                if d is not remedy
                and d.norm.kind in _BINDING
                and d.norm.id not in known
                and self.may_fail(d, at_fault)
                and not omitted.excludes(d.norm.action or d.norm.range)
            }
            chosen = list(dict.fromkeys(self.judge(passage, tuple(offered.values()))))
            strange = [c for c in chosen if c not in offered]
            if strange:
                raise ValueError(f"the judge named duties it was not offered: {strange}")
            for duty in self.duties:
                if duty.norm.id in chosen:
                    self.link(
                        duty.norm.id, remedy.norm.id, "on_breach", "judge", [place], 0.6,
                        {"scope": "duty", "certain": False},
                    )  # fmt: skip
            if chosen:
                return
        marks = self.g.node(remedy.norm.id).attrs
        blamed = list(at_fault.parties)
        if marks.get("unlinked"):  # two open failures: keep the wider blame
            old = marks.get("at_fault", [])
            blamed = sorted({*old, *blamed}) if old and blamed else []
        self.g.mark(remedy.norm.id, unlinked=True, at_fault=blamed)

    def leans(self, duty: _Duty) -> bool:
        """Whether a duty is the second half of the remedy before it in its sentence."""
        norm = duty.norm
        said = self.says(norm.range)
        if any(THAT_CASE.search(self.says(c)) for c in norm.conditions):
            return True
        if norm.conditions:
            return False
        return bool((OWING.search(said) and LEANS.search(said)) or THEN.search(said))

    def cites(self, place: Range) -> bool:
        """Whether a failure is measured by a clause: "not labelled as clause 3 requires"."""
        return bool(self.refs_in(*place) and re.search(r"\brequire[sd]?\b", self.says(place), re.I))

    def follow_remedy(self, index: int, duty: _Duty, *, second: bool = False) -> None:
        """Give "may deduct those sums" the causes of the sums it speaks of."""
        for earlier in reversed(self.duties[:index]):
            if earlier.clause != duty.clause and not self.siblings(earlier, duty):
                return
            causes = [
                e for e in self.g.into(earlier.norm.id, "on_breach")
                if e.attrs.get("scope") != "agreement"
            ]  # fmt: skip
            if causes and (second or OWING.search(self.says(earlier.norm.range))):
                for edge in causes:
                    evidence = (*edge.evidence, self.span(duty.norm.range))
                    sure = round(edge.confidence * 0.9, 3)
                    self.g.add_edge(
                        Edge(
                            edge.source,
                            duty.norm.id,
                            "on_breach",
                            "same_sums",
                            evidence,
                            sure,
                            edge.attrs,
                        )
                    )
                return

    def limbs(self, place: Range) -> list[Range]:
        """Split "if (i) A is late or (ii) B is in breach" into its separate failures.

        A defined event, such as an Event of Default, becomes the failures its
        clause lists.
        """
        if (
            self.event_source(place)
            or self.duty_terms.deadlines(place)
            or self.duty_terms.invoked(place)
        ):
            return [place]
        listed = self.listed_events(place)
        if listed:
            return listed
        said = self.says(place)
        cuts = [0, *(m.start() for m in _LIMB.finditer(said)), len(said)]
        out = [
            (place[0] + a, place[0] + b) for a, b in pairwise(cuts) if FAILURE.search(said, a, b)
        ]
        return out or [place]

    def listed_events(self, place: Range) -> list[Range]:
        out: list[Range] = []
        for start, end, term in self.uses.overlapping(*place):
            if not isinstance(term, Term) or start < place[0] or end > place[1]:
                continue
            around = self.text[place[0] : start] + "X" + self.text[end : place[1]]
            event = self.is_event(term) and bool(_EVENT.fullmatch(around))
            if event:
                parts = [
                    c.range
                    for c in self.f.clauses
                    if term.start <= c.start
                    and c.end <= term.end
                    and not self.children.get(c.id)
                    and FAILURE.search(self.says(c.range))
                ]
                out.extend(parts)
                if parts:
                    continue
            before = len(out)
            for ref in self.refs_in(term.start, term.end):
                for clause_id in ref.targets:
                    family = self.under(clause_id)
                    if any(self.by_clause.get(c) for c in family):
                        continue  # it states duties, so it is not a list of events
                    for item in family:
                        clause = self.clauses[item]
                        if not self.children.get(item) and FAILURE.search(self.says(clause.range)):
                            out.append(clause.range)
            if len(out) == before and event and not self.refs_in(term.start, term.end):
                out.append(term.range)
        return list(dict.fromkeys(out))

    def is_event(self, term: Term) -> bool:
        """Whether a term is defined as a failure or a list of them."""
        said = self.says(term.range)
        return bool(
            re.search(r"\b(?:means?|following|is|are|constitutes?)\b", said, re.I)
            and FAILURE.search(said)
            and re.search(r"\b(?:default|breach|failure|event|cause)\b", term.term, re.I)
        )

    def event_source(
        self, place: Range, *, cure_only: bool = False
    ) -> breach_refs.Invocation | None:
        """Follow one named failure back to the clause its definition cites."""
        if not self.events:
            return None
        event = None
        seen = set()
        for start, end, term in self.uses.overlapping(*place):
            if term.id not in self.events or term.end > start or start < place[0] or end > place[1]:
                continue
            seen.add(term.id)
            if len(seen) > 1:
                return None
            trigger = breach_refs.invocation(self.text, place, (start, end), cure_only=cure_only)
            if trigger:
                event = breach_refs.Invocation(trigger, self.events[term.id])
        return event

    def faults(self, place: Range) -> str:
        """Blank out terms that describe an item or charge without implying a failure."""
        said = late_payments.without_fee_label(self.says(place))
        said = breach_topics.without_description(said)
        return ONLY_OWED.sub(lambda m: " " * len(m[0]), said)

    def is_remedy(self, duty: _Duty) -> bool:
        """Whether a norm can be what follows from a breach at all."""
        act = self.says(duty.norm.action or duty.norm.range)
        trigger = IS_A_BREACH.search(act) or IS_AN_EVENT.match(self.says(duty.norm.range))
        whole = not duty.norm.action or duty.norm.action == duty.norm.range
        return not (trigger or NO_REMEDY.search(act) or (whole and default_only(act)))

    def elsewhere(self, said: str) -> bool:
        """Whether it speaks of a default under another contract than this one."""
        found = ELSEWHERE.search(said)
        if found:
            return " ".join(found[1].split()).lower() not in self.f.title.lower()
        return foreign_terms(said, (0, len(said)))

    def failures(self, duty: _Duty) -> list[Range]:
        """Return the passages of a duty that describe somebody's failure."""
        norm = duty.norm
        if not self.is_remedy(duty):
            return []
        if _IS_CAP.match(self.says(norm.action or norm.range)) and not norm.conditions:
            return []  # "liability for any breach shall not exceed £5" limits what others give
        original = self.says(norm.range)
        lower = folded(original)
        charge = late_payments.INTEREST_DUE.search(original)
        if charge and late_payments.denied(original):
            return []
        out = [
            c for c in norm.conditions
            if (FAILURE.search(NO_FAILURE.sub(" ", self.faults(c)))
                or self.event_source(c) or self.listed_events(c))
            and (not NOT_AGREED.search(self.says(c)) or agreement_actor(self.says(c)))
            and breach_refs.can_fail(self.says(c))
            and not (PROVISO.search(self.says(c)) and not UNPAID.search(self.says(c)))
        ]  # fmt: skip
        if norm.conditions:
            if not out and OWING.search(original):
                out = [c for c in norm.conditions if EACH_TIME.search(self.says(c))]
            return out
        if event := self.event_source(norm.range):
            return [event.trigger]
        faults = self.faults(norm.range)
        said = NO_FAILURE.sub(lambda m: " " * len(m[0]), faults)
        if (
            INTEREST.search(said) or (charge and late_payments.charged(original))
        ) and UNPAID.search(said):
            trigger = late_payments.trigger(self.text, norm.range)
            return [trigger] if late_payments.unpaid(self.faults(trigger)) else []
        if (
            MONEY_BACK.search(said)
            and (cue := FAILURE.search(said))
            and (BARE_BREACH.search(cue[0]) or UNPAID.search(said) or CAUSED_BY.search(said))
        ):
            broad = GENERAL_BREACH.search(said)
            start = (
                broad.start()
                if broad and broad.start() <= cue.start() < broad.end()
                else cue.start()
            )
            return [(norm.start + start, norm.end)]
        if norm.kind != "prohibition" and MAY_BREACH.search(lower):
            if faults != original:
                said = NO_FAILURE.sub(lambda m: " " * len(m[0]), original)
            if (
                (broken := GENERAL_BREACH.search(said))
                and not breach_reports.read(broken, self.parties)
                and not re.search(
                    r"\bnotif(?:y|ies)\b|\bgive\w*\s+(?:\w+\s+)?notice\b", original, re.I
                )
                and not NO_DUTY.search(original)
            ):
                return [(norm.start + broken.start(), norm.end)]
        if (
            norm.kind in {"right", "permission"}
            and REFUSES.search(self.says(norm.action or norm.range))
            and (cue := FAILURE.search(self.text, norm.start, norm.end))
            and not NO_DUTY.search(original)
            and not NOT_AGREED.search(original)
        ):
            return [(cue.start(), norm.end)]
        start, _ = self.sentence(norm.start)
        lead = self.text[max(start, norm.start - 40) : norm.start]
        if re.search(r"\b(?:failing\s+which|otherwise)\W*$", lead, re.I):
            return [(norm.start - len(lead.lstrip()), norm.start)]
        return []

    def failure_source(
        self, remedy: _Duty, place: Range, at_fault: Who
    ) -> tuple[Range, tuple[Range, ...], Who] | None:
        """Resolve a named event only if the definition and its use blame the same party."""
        via: tuple[Range, ...] = ()
        if event := self.event_source(place):
            for step in reversed(event.path):
                source = self.blame(remedy, step)
                if not source.parties:
                    continue
                if at_fault.parties and not set(source.parties) & set(at_fault.parties):
                    return None
                at_fault = source
            via = (*event.path[1:], place)
            place = event.path[0]
        return place, via, at_fault

    def failure_targets(
        self,
        remedy: _Duty,
        place: Range,
        at_fault: Who,
        omitted: breach_refs.Exclusions,
        general: re.Match[str] | None,
    ) -> tuple[dict[_Duty, None], Who]:
        """Respect an explicit actor before inferring a default by the opposite party."""
        if general:
            trigger = place[0] + general.start(), place[0] + general.end()
            if named := relative_actor(self.text, trigger, self.parties, holder=remedy.who):
                _, at_fault = named
                if not at_fault.parties:
                    return {}, UNKNOWN
            if not at_fault.parties and len(remedy.who.parties) == 1:
                at_fault = self.parties.other_than([remedy.who])
        targets = self.able_to_fail(remedy, place, at_fault)
        if omitted.clauses:
            targets = dict.fromkeys(
                d for d in targets if not omitted.excludes(d.norm.action or d.norm.range)
            )
        if not general and (verb := breach_topics.missed_act(self.says(place))):
            recipient = self.recipients.missed(self.says(place), verb, place[0])
            operation = breach_topics.invoice_operation(self.says(place))
            targets = dict.fromkeys(
                d
                for d in targets
                if (
                    d.norm.kind != "prohibition"
                    or not breach_topics.forbids(verb, self.says(d.norm.action or d.norm.range))
                )
                and (not recipient or self.recipients.command(d.norm) in {None, recipient})
                and (
                    not operation
                    or breach_topics.compatible_invoice(
                        operation, self.says(d.norm.action or d.norm.range), d.norm.kind
                    )
                )
            )
        if not general and (
            creditor := late_payments.creditor(
                self.says(place), self.recipients, place[0], failed=True
            )
        ):
            # Exclude only contradictions. An unnamed recipient is not evidence
            # either way. Keep the limit through citation and topic fallbacks.
            targets = dict.fromkeys(
                d for d in targets if self.payment(d).creditor in {None, creditor}
            )
        return targets, at_fault

    def specified_failure(
        self,
        index: int,
        remedy: _Duty,
        place: Range,
        at_fault: Who,
        via: tuple[Range, ...],
        omitted: breach_refs.Exclusions,
    ) -> bool:
        """Resolve the source of a named performance before falling back to shared words."""
        if remittances.UNREMITTED.search(self.text, *place):
            if not via and index and not omitted.clauses:
                self.link_remittance(self.duties[index - 1], remedy, place)
            return True
        if standard := breach_reviews.STANDARD.search(self.text, *place):
            if not via and not omitted.clauses and standard.span() == place:
                self.link_standard_review(remedy, place, standard)
            return True
        if assessment := breach_reviews.ASSESSMENT.search(self.text, *place):
            if (
                not via
                and not omitted.clauses
                and not remedy.norm.exceptions
                and self.parties.lookup(assessment["party"]) in at_fault.parties
            ):
                self.link_assessment(remedy, place, assessment.end(), at_fault)
            return True
        if groups := self.duty_terms.invoked(place):
            if len(groups) == 1 and not via:
                self.fail_defined_duties(remedy, place, groups[0], omitted)
            return True
        return False

    def link_signature(
        self,
        remedy: _Duty,
        place: Range,
        at_fault: Who,
        targets: dict[_Duty, None],
        *,
        cited: bool,
    ) -> dict[_Duty, None]:
        """Match the document, leaving clause citations and other acts to their own rules."""
        if signature_failures.crosses_item(self.text, remedy.norm, place):
            return {}
        signing = signature_failures.read(self.text, place, self.parties, self.recipients.known)
        matches = dict.fromkeys(
            d for d in targets if signing.matches(self.text, d.norm, d.who.parties)
        )
        if cited or not signing.document:
            return matches
        if len(matches) == 1:
            duty = next(iter(matches))
            plain = not signing.combined and self.is_plain(duty, remedy, place, at_fault)
            self.breach(
                duty, remedy, "duty", "signed_document", place, 0.88,
                duty.norm.action or duty.norm.range, certain=plain,
            )  # fmt: skip
        return {}

    def link_failure(
        self,
        index: int,
        remedy: _Duty,
        place: Range,
        at_fault: Who,
        weights: Mapping[str, int],
        *,
        missed_report: bool,
    ) -> None:
        source = self.failure_source(remedy, place, at_fault)
        if source is None:
            return
        place, via, at_fault = source
        said = self.faults(place)
        cue = FAILURE.search(said)
        omitted = breach_refs.exclusions(self.f, place, *remedy.norm.exceptions)
        if omitted is None or self.elsewhere(said):
            return
        if self.specified_failure(index, remedy, place, at_fault, via, omitted):
            return
        broad = GENERAL_BREACH.search(said) or breach_refs.OF_AGREEMENT.search(said)
        general = (
            not missed_report
            and broad is not None
            and not limited_terms(said, broad.span())
            and not (
                breach_refs.EARLIER.search(said)
                or (SUCH_BREACH.search(said) and len(said) < _SHORT)
            )
        )
        refs = [r for r in self.failure_references(remedy, place) if not omitted.cites(r.range)]
        if not (general or refs or via) and (actor := agreement_actor(said)):
            self.fail_terms(remedy, place, actor, omitted)
            return
        if (
            general or (refs and remedy.norm.kind in {"permission", "right"})
        ) and self.gives_chance(remedy):
            return
        if not at_fault.parties and late_payments.unpaid(said):
            at_fault = self.late_payer(remedy)
        targets, at_fault = self.failure_targets(
            remedy, place, at_fault, omitted, broad if general and not refs else None
        )
        if not general and signature_events.failed(said):
            targets = self.link_signature(remedy, place, at_fault, targets, cited=bool(refs or via))
            if not targets:
                return
        if remittances.paperwork(said):
            targets = {
                d: None
                for d in targets
                if remittances.describes_form(self.says(d.norm.action or d.norm.range))
            }
        if (
            not refs
            and not via
            and breach_refs.EARLIER.search(said)
            and (prior := previous.promises(self.text, remedy.norm, place))
        ):
            self.fail_previous_list(remedy, prior, targets, at_fault)
            return
        if cue is None:
            targets = self.repeated(index, remedy, said, targets)
        limit = LIMIT_START.search(said, cue.end() if cue else 0)
        topic = said[: limit.start()] if limit else said
        words = content(topic, self.party_words) or content(said, self.party_words)
        words -= content(" ".join(m[0] for m in FAILURE.finditer(said)))
        standards = [] if refs or general else self.standards(remedy, place, targets)
        if standards:
            for duty in standards:
                self.breach(duty, remedy, "clause", "set_standard", place, 0.8)
            return
        if refs:
            self.fail_by_reference(remedy, place, refs, words, targets, at_fault, via)
            return
        if general:
            self.fail_agreement(remedy, place, said, targets, at_fault)
            return
        if NO_CONSENT.search(said):
            banned = [
                d
                for d in targets
                if d.norm.kind == "prohibition"
                and NO_CONSENT.search(self.says(d.norm.range))
                and words & d.words - _CONSENT
            ]
            for duty in banned:
                self.breach(duty, remedy, "duty", "done_without_consent", place, 0.85)
            if banned:
                return
        if self.is_unpaid(index, remedy, said, words):
            if dates := self.duty_terms.deadlines(place):
                if len(dates) == 1:
                    self.fail_by_payment_date(remedy, place, dates[0], targets, at_fault)
                return
            debts = late_payments.debts(said)
            self.fail_by_payment(remedy, place, said, words, targets, at_fault, debts)
            if debts or self.g.into(remedy.norm.id, "on_breach"):
                return
        if not unmet.nonreceipt(said):
            self.fail_by_topic(index, remedy, place, words, targets, weights, at_fault)

    def link_remittance(self, duty: _Duty, remedy: _Duty, place: Range) -> None:
        """Keep a default on 'these amounts' with the person bound to remit them."""
        if (
            len(duty.who.parties) == 1
            and duty.who.parties == remedy.who.parties
            and duty.who.rule == remedy.who.rule == "named"
            and remittances.follows(self.text, duty.norm, remedy.norm, place)
        ):
            self.breach(duty, remedy, "duty", "unremitted", place, 0.9, duty.norm.range)

    def reviewed_duty(
        self,
        remedy: _Duty,
        place: Range,
        at_fault: Who,
        accepts: Callable[[str], bool],
        ref: Reference | None = None,
    ) -> _Duty | None:
        """Identify a single express promise of the party under review."""
        if (
            len(at_fault.parties) != 1
            or remedy.norm.kind not in {"right", "permission", "obligation"}
            or remedy.norm.exceptions
        ):
            return None
        targets = self.able_to_fail(remedy, place, at_fault)
        if ref:
            targets = {d: None for d in self.duties_under(ref.targets) if d in targets}
        matches = [
            d
            for d in targets
            if d.norm.kind == "obligation"
            and d.norm.end <= place[0]
            and d.who.parties == at_fault.parties
            and d.who.rule == "named"
            and not d.norm.conditions
            and not d.norm.exceptions
            and accepts(self.says(d.norm.action or d.norm.range))
        ]
        return matches[0] if len(matches) == 1 else None

    def link_assessment(self, remedy: _Duty, place: Range, start: int, at_fault: Who) -> None:
        """Identify the promise being assessed, without asserting an actual failure."""
        body = start, place[1]
        case = breach_reviews.performance(self.text, body, self.refs_in(*body))
        if case and (duty := self.reviewed_duty(remedy, place, at_fault, case.matches, case.ref)):
            cited = (case.ref.range,) if case.ref else ()
            self.breach(
                duty, remedy, "duty", "performance_review", place, 0.88,
                *cited, duty.norm.action or duty.norm.range, certain=bool(case.ref),
            )  # fmt: skip

    def link_standard_review(self, remedy: _Duty, place: Range, case: re.Match[str]) -> None:
        """Require the reviewer to act on a finding about the other party's own product."""
        reviewer = self.parties.lookup(case["reviewer"])
        owner = self.parties.lookup(case["owner"])
        norm = remedy.norm
        if (
            not reviewer
            or not owner
            or owner == reviewer
            or remedy.who.parties != (reviewer,)
            or remedy.who.rule != "named"
            or norm.conditions != (place,)
            or not norm.action
            or not (norm.start <= place[0] and place[1] <= norm.action[0])
            or breach_reviews.TENTATIVE.search(self.text, place[1], norm.end)
        ):
            return
        duty = self.reviewed_duty(
            remedy,
            place,
            Who((owner,), "named", 0.9),
            lambda act: breach_reviews.maintains(case, act),
        )
        if duty and not breach_reviews.TENTATIVE.search(self.text, *duty.norm.range):
            self.breach(duty, remedy, "duty", "maintained_standard", place, 0.9, duty.norm.range)

    def fail_previous_list(
        self, remedy: _Duty, prior: previous.Promises, targets: dict[_Duty, None], at_fault: Who
    ) -> None:
        """Link the acts in an immediately preceding list introduced as warranties or covenants."""
        if self.f.clauses and self.clause_at(prior.lead[0], prior.trigger[1]) is None:
            return
        if (
            remedy.norm.kind not in {"obligation", "permission", "right"}
            or not remedy.who.parties
            or self.gives_chance(remedy)
            or not ACTS_ON_BREACH.search(self.says(remedy.norm.action or remedy.norm.range))
        ):
            return
        speaker = self.parties.subject(prior.speaker)
        if not speaker.parties or speaker.alternatives:
            return
        if prior.actor:
            at_fault = self.parties.subject(prior.actor)
        elif not at_fault.parties:
            at_fault = (
                remedy.who
                if remedy.norm.kind == "obligation"
                else self.parties.other_than([remedy.who])
            )
        if set(at_fault.parties).isdisjoint(speaker.parties):
            return
        for duty in targets:
            if (
                duty.norm.kind == prior.kind
                and (duty.norm.action or duty.norm.range)[0] in prior.starts
                and self.may_fail(duty, speaker)
                and not self.states_fact(duty)
            ):
                self.breach(
                    duty, remedy, "clause", "previous_list", prior.trigger, 0.87, prior.lead
                )

    def fail_terms(
        self, remedy: _Duty, place: Range, name: str, omitted: breach_refs.Exclusions
    ) -> None:
        """Require the named party and keep a local failure narrower than a shared lead."""
        norm = remedy.norm
        if actor := self.parties.lookup(name):
            who = Who((actor,), "named", 0.9)
        elif OTHER_PARTY.fullmatch(name):
            who = self.parties.other_than([remedy.who], singular=not name.lower().endswith("s"))
        else:
            return
        if not who.parties or place not in norm.conditions or self.gives_chance(remedy):
            return
        if norm.exceptions and not omitted.clauses:
            return
        if place[1] <= norm.start and any(
            norm.start <= c[0] and FAILURE.search(self.says(c)) for c in norm.conditions
        ):
            return  # e.g. a right of entry only on a failure to repair
        targets = {
            d: None
            for d in self.able_to_fail(remedy, place, who)
            if not omitted.excludes(d.norm.action or d.norm.range)
        }
        self.fail_agreement(remedy, place, self.says(place), targets, who, express=True)

    def fail_agreement(
        self,
        remedy: _Duty,
        place: Range,
        said: str,
        targets: dict[_Duty, None],
        at_fault: Who,
        *,
        express: bool = False,
    ) -> None:
        """Link a general breach to duties of the parties at fault."""
        act = self.says(remedy.norm.action or remedy.norm.range)
        sure = (
            (express or bool(GENERAL_BREACH.search(_EVENT_OF_DEFAULT.sub(" ", said))))
            and not SOME_DUTIES.search(said)
            and bool(ACTS_ON_BREACH.search(act))
        )
        extra = tuple(c for c in remedy.norm.conditions if c != place) if express else ()
        # A reciprocal right for a named pair does not cover an unknown outsider.
        unnamed = len(at_fault.parties) > 1 and not at_fault.alternatives
        for duty in targets:
            if self.states_fact(duty):
                continue
            if duty.who.parties or (unnamed and self.can_be_broken(duty)):
                self.breach(
                    duty,
                    remedy,
                    "agreement",
                    "general_breach",
                    place,
                    0.8,
                    *extra,
                    certain=sure and bool(duty.who.parties),
                )

    def fail_defined_duties(
        self,
        remedy: _Duty,
        place: Range,
        mention: tuple[int, int, Term],
        omitted: breach_refs.Exclusions,
    ) -> None:
        """Read a breach of a named set of clauses without expanding to the agreement."""
        a, b, term = mention
        trigger = self.duty_terms.failure(place, (a, b))
        if trigger is None or self.gives_chance(remedy):
            return
        if not remedy.norm.conditions and not ACTS_ON_BREACH.search(
            self.says(remedy.norm.action or remedy.norm.range)
        ):
            return
        refs = self.refs_in(*term.range)
        if not refs or any(not r.targets for r in refs):
            return
        named = {t for r in refs for t in r.targets}
        labels = duty_terms.labels(self.text, term, len(named))
        if len(named) != len(labels) or {self.clauses[t].label for t in named} != labels:
            return
        if place in remedy.norm.conditions:
            trigger = place  # Preserve an explicit "by Pike" and any printed exceptions.
        actor = self.blame(remedy, trigger)
        if (
            not actor.parties
            and remedy.norm.kind in {"right", "permission"}
            and len(remedy.who.parties) == 1
        ):
            actor = self.parties.other_than([remedy.who])
        able = self.able_to_fail(remedy, place, actor)
        causes = {
            d: r
            for r in refs
            for d in self.duties_under(r.targets)
            if d in able and not omitted.excludes(d.norm.action or d.norm.range)
        }
        scope = "clause" if len(causes) > 1 else "duty"
        for duty, ref in causes.items():
            basis = self.clause_promise(duty)
            self.breach(
                duty,
                remedy,
                scope,
                "defined_duties",
                trigger,
                0.88,
                (a, b),
                term.range,
                ref.range,
                *(basis or ()),
                certain=basis is not None,
            )

    def fail_by_payment_date(
        self,
        remedy: _Duty,
        place: Range,
        mention: tuple[int, int, Term],
        targets: dict[_Duty, None],
        at_fault: Who,
    ) -> None:
        """Trace a missed defined deadline to a single cited payment."""
        a, b, date = mention
        refs = self.refs_in(*date.range)
        if len(refs) != 1 or len(refs[0].targets) != 1 or self.gives_chance(remedy):
            return
        ref = refs[0]
        payer = self.duty_terms.payer(date, ref.range)
        if not payer:
            return
        who = self.parties.subject(payer)
        if who.parties and at_fault.parties and not set(who.parties).intersection(at_fault.parties):
            return
        goods = {
            m[1].lower()
            for where in (date.range, place)
            for m in PAY_GOODS.finditer(self.text, *where)
        }
        candidates = [
            d
            for d in self.duties_under(ref.targets)
            if d in targets
            and d.norm.kind == "obligation"
            and self.may_fail(d, who)
            and self.payment(d).pays
            and not self.payment(d).after_late
            and goods <= self.payment(d).goods
        ]
        if len(candidates) == 1:
            self.breach(
                candidates[0],
                remedy,
                "duty",
                "defined_payment_date",
                place,
                0.9,
                (a, b),
                date.range,
                ref.range,
            )

    def fail_by_payment(
        self,
        remedy: _Duty,
        place: Range,
        said: str,
        words: set[str],
        targets: dict[_Duty, None],
        at_fault: Who,
        debts: set[str],
    ) -> None:
        goods = {m[1].lower() for m in PAY_GOODS.finditer(said)}
        if ANY_MONEY.search(said):
            goods |= {"charge", "fee", "price", "rent", "invoice"}
        # Interest that is itself unpaid counts, but interest does not run on interest.
        every = bool(UNPAID.search(said)) and not RUNS.search(self.says(remedy.norm.range))
        owed = [d for d in targets if self.is_payment(d, goods, at_fault, interest=every)]
        if debts:
            owed = [d for d in owed if self.payment(d).debts & debts]
        words = late_payments.sum_words(said, words)
        apart = words - _ANY_SUM  # what tells the sum apart: "rent", "deposit"
        qualifier = set()
        if debts == {"invoice"} and (bill := re.search(r"\binvoices?\b", said, re.I)):
            qualifier = apart & content(said[: bill.start()])
        any_sum = bool(ANY_SUM.search(said))
        asked = any(c[0] <= place[0] < c[1] for c in remedy.norm.conditions)
        charge = len(debts) == 1 and bool(
            late_payments.INTEREST_DUE.search(self.says(remedy.norm.range))
        )
        late = asked or bool(WHEN_LATE.search(said)) or bool(charge and FAILURE.search(said))
        group = late_payments.local_group(self.f, place)
        owed = self.which_sum(owed, goods, words)
        if len(debts) == 1 and at_fault.parties:
            # Prefer an obligation of the payer to a passive restatement
            # of the same sum, such as where it is to be remitted.
            owed = [d for d in owed if d.who.parties] or owed
        invoice = (
            debts == {"invoice"}
            and len(owed) == 1
            and len(at_fault.parties) == 1
            and len(self.f.parties) == 2
            and remedy.norm.kind in {"right", "permission"}
            and len(remedy.who.parties) == 1
            and remedy.who.parties != at_fault.parties
            and remittances.invoice(said, self.parties, remedy.who.parties)
        )
        for duty in owed:
            owes = not at_fault.parties or set(duty.who.parties) == set(at_fault.parties)
            named = 2 * len(apart & duty.words) >= len(apart) if apart else False
            local = group is None or (group[0] <= duty.norm.start and duty.norm.end <= group[1])
            plain = (
                owes
                and (named or any_sum or invoice or (charge and bool(duty.who.parties)))
                and (not qualifier or invoice or bool(qualifier & duty.words))
                and late
                and local
            )
            self.breach(duty, remedy, "duty", "unpaid", place, 0.8, certain=plain)

    def able_to_fail(self, remedy: _Duty, place: Range, at_fault: Who) -> dict[_Duty, None]:
        """Return the duties that these parties may have failed in, in order."""
        key = (at_fault.parties, at_fault.role)
        found = self.may_have_failed.get(key)
        if found is None:
            found = self.may_have_failed[key] = dict.fromkeys(
                d
                for d in self.duties
                if d.norm.kind in _BINDING and not d.denied and self.may_fail(d, at_fault)
            )
        able = found.copy()
        able.pop(remedy, None)
        for _, _, duty in self.triggers.overlapping(*place):
            # Two things that follow from one failure are not breaches of each other.
            able.pop(duty, None)
        return able

    def gives_chance(self, remedy: _Duty) -> bool:
        """Whether it only lets a breach be put right, apart from what it says of timing."""
        norm = remedy.norm
        said = self.says(norm.range)
        for start, end in norm.timing:
            a, b = max(0, start - norm.start), max(0, end - norm.start)
            said = said[:a] + " " * (min(b, len(said)) - a) + said[b:]
        return bool(SECOND_CHANCE.search(said))

    @staticmethod
    def which_sum(owed: list[_Duty], goods: set[str], words: set[str]) -> list[_Duty]:
        """Keep the sum a failure names: "the balance" is not the deposit."""
        apart = words - _ANY_SUM
        if len(owed) < 2 or not apart or len(goods) > 1:
            return owed
        shared = [len(apart & d.words) for d in owed]
        best = max(shared)
        return [d for d, n in zip(owed, shared, strict=True) if n == best]

    def failure_references(self, remedy: _Duty, place: Range) -> list[Reference]:
        """Read "this clause" locally, including when the reference points at a parent.

        A clause that only gives a remedy for the surrounding covenants can
        itself be the final subclause in that group.
        """
        refs = [r for r in self.refs_in(*place) if r.targets]
        if refs and signature_events.failed(event := self.says(place)):
            # Signing Schedule 2 is a duty concerning that document. Only
            # "under Schedule 2" locates the duty inside it.
            refs = [
                ref
                for ref in refs
                if not signature_events.signed_attachment(event, ref.start - place[0])
            ]
        match = breach_refs.LOCAL.search(self.text, *place)
        if match:
            before, after = self.text[place[0] : match.start()], self.text[match.end() : place[1]]
            home = self.clause_at(*match.span())
            if home and breach_refs.whole(before, after):
                has_duty = any(
                    d.norm.kind in _BINDING
                    and (d.norm.action or d.norm.range)[1] <= match.start()
                    and d is not remedy
                    for d in self.by_clause.get(home, ())
                )
                target = home if has_duty else self.clauses[home].parent
                if target and (has_duty or breach_refs.COLLECTIVE.search(before)):
                    refs = [r for r in refs if r.end <= match.start() or r.start >= match.end()]
                    refs.append(
                        Reference(
                            id="this", start=match.start(), end=match.end(), targets=(target,)
                        )
                    )
        return refs or self.this_article(remedy, place)

    def this_article(self, remedy: _Duty, place: Range) -> list[Reference]:
        """Read "the insurance required by this Article" as a reference to the whole of it."""
        said = re.search(r"\bthis\s+(?:article|part|schedule|chapter)\b", self.says(place), re.I)
        if not said or not remedy.clause:
            return []
        top = self.clauses[remedy.clause]
        while top.parent:
            top = self.clauses[top.parent]
        start, end = place[0] + said.start(), place[0] + said.end()
        return [Reference(id="this", start=start, end=end, targets=(top.id,))]

    def late_payer(self, remedy: _Duty) -> Who:
        """Who has not paid, judged by who has the remedy."""
        norm = remedy.norm
        if norm.kind in {"permission", "right"} and len(remedy.who.parties) == 1:
            return self.parties.other_than([remedy.who])
        act = self.says(norm.action or norm.range)
        if INTEREST.search(act) or late_payments.INTEREST_DUE.search(act):
            return remedy.who  # whoever pays the interest is the one who paid late
        return UNKNOWN

    def is_unpaid(self, index: int, remedy: _Duty, said: str, words: set[str]) -> bool:
        """Whether a failure is late payment, said outright or clear from what is around it."""
        if late_payments.unpaid(said):
            return True
        if words or not re.search(r"\blate\b", said, re.I):
            return False  # it says what is late
        if UNTIL_PAID.search(self.says(remedy.norm.range)) or INTEREST.search(
            self.says(remedy.norm.range)
        ):
            return True
        before = self.duties[index - 1] if index else None
        return bool(
            before
            and (before.clause == remedy.clause or self.siblings(before, remedy))
            and any(e.rule == "unpaid" for e in self.g.into(before.norm.id, "on_breach"))
        )

    def standards(self, remedy: _Duty, place: Range, targets: dict[_Duty, None]) -> list[_Duty]:
        """Find the duties a missed standard or date is set by, when they stand elsewhere.

        "Misses a Service Level" means the clause that the definition points to. "For each
        one you miss", after "the dates in the work plan", means the clause of that name.
        """
        if not MISSED.search(self.says(place)):
            return []
        homes: list[str] = []
        for _, _, term in self.uses.overlapping(*place):
            if isinstance(term, Term):
                homes += [t for r in self.refs_in(term.start, term.end) for t in r.targets]
        dated = False
        if not homes and remedy.clause:
            start = self.clauses[remedy.clause].start
            for lead in _DATES_IN.finditer(self.text, start, place[1]):
                after = " ".join(self.text[lead.end() : lead.end() + 80].lower().split())
                for clause in self.f.clauses:
                    heading = " ".join((clause.heading or "").lower().split())
                    if len(heading) > 3 and re.match(rf"{re.escape(heading)}\b", after):
                        homes.append(clause.id)
                        dated = True
        return [
            d
            for d in self.duties_under(homes)
            if d in targets
            and d.norm.kind == "obligation"
            and (d.timed or not dated)
            and not any(FAILURE.search(self.says(c)) for c in d.norm.conditions)
        ]

    def repeated(
        self, index: int, remedy: _Duty, said: str, targets: dict[_Duty, None]
    ) -> dict[_Duty, None]:
        """Find what "each time that happens" is about: a ban, or the duty before it."""
        near = [d for d in targets if d.clause == remedy.clause or self.siblings(d, remedy)]
        if SAME_THING.search(said):
            return dict.fromkeys(d for d in near if self.order[d] < index)
        return dict.fromkeys(d for d in near if d.norm.kind == "prohibition")

    def blame(self, remedy: _Duty, place: Range) -> Who:
        """Who a passage says has failed."""
        if assessment := breach_reviews.ASSESSMENT.search(self.text, *place):
            actor = self.parties.lookup(assessment["party"])
            return Who((actor,), "named", 0.9) if actor else UNKNOWN
        cue = FAILURE.search(self.says(place))
        return self.at_fault(remedy, place, cue.start() if cue else place[1] - place[0])

    def at_fault(self, remedy: _Duty, place: Range, cue: int) -> Who:
        """Who has failed. Empty when the wording is about a thing and not a party."""
        lead = (place[0], place[0] + cue) if cue else place
        said = self.says(place)
        thinks = _THINKS.search(self.says(lead)) if cue else None
        if thinks:  # "if the Buyer believes that the Seller has failed" does not blame the Buyer
            lead = (lead[0] + thinks.end(), lead[1])
        if re.search(r"\bthe\s+others?\b", self.says(lead) or said, re.I):
            return self.parties.other_than([remedy.who])
        who = self.parties.subject(lead) if cue and lead[0] < lead[1] else UNKNOWN
        if (
            who == UNKNOWN
            and cue < len(said)
            and (
                payer := late_payments.debtor(
                    self.text, place, (place[0] + cue, place[0] + cue + 1), self.parties
                )
            )
        ):
            return Who((payer,), "named", 0.9)
        heard = re.search(r"\b(?:heard|received|had|got)\b[^.;,]{0,40}?\bfrom\s+", said[cue:], re.I)
        if heard:  # "if you have not heard from us" is the silence of "us"
            silent = self.parties.subject((place[0] + cue + heard.end(), place[1]))
            who = silent if silent.parties else who
        if not who.parties:
            by = re.search(r"\bby\s+|^(?:default|breach|failure)\s+of\s+", said[cue:], re.I)
            if by:
                start = place[0] + cue + by.end()
                who = self.parties.subject((start, min(place[1], start + 60)))
        if not who.parties and re.search(r"\bits\s+(?:own\s+)?(?:breach|fail|default)", said):
            who = remedy.who
        return who

    @staticmethod
    def may_fail(duty: _Duty, at_fault: Who) -> bool:
        if not at_fault.parties or not duty.who.parties:
            return True
        if at_fault.role and duty.who.role and at_fault.role != duty.who.role:
            return False
        return bool(set(duty.who.parties) & set(at_fault.parties))

    def can_be_broken(self, duty: _Duty) -> bool:
        """Whether a duty that names nobody asks for something, or just states an effect."""
        known = self.broken.get(duty)
        if known is None:
            said = self.says(duty.norm.range)
            asks = re.search(r"\b(?:shall|must|will|payable|interest)\b", said, re.I)
            known = self.broken[duty] = bool(asks) and not AUTOMATIC.search(said)
        return known

    def states_fact(self, duty: _Duty) -> bool:
        """Whether a duty says how things are, which nobody can fail to do."""
        known = self.stating.get(duty)
        if known is None:
            act = self.says(duty.norm.action or duty.norm.range)
            known = self.stating[duty] = bool(STATES_FACT.search(act))
        return known

    def clause_promise(self, duty: _Duty, *, whole: bool = True) -> tuple[Range, ...] | None:
        """Supply the undertaking for a list item, or return None for a mere statement."""
        if not self.states_fact(duty):
            return ()
        norm = duty.norm
        if not whole or norm.kind != "obligation" or not norm.action or not norm.bearer:
            return None
        if norm.conditions or norm.exceptions:
            return None
        home = self.clause_at(*norm.action)
        if not home or not (parent := self.clauses[home].parent):
            return None
        if parent not in self.assurances:
            items = [self.clauses[i] for i in self.children[parent]]
            nested = any(self.children.get(item.id) for item in items)
            self.assurances[parent] = (
                None if nested else previous.assurance(self.text, self.clauses[parent], items)
            )
        shared = self.assurances[parent]
        if shared and norm.bearer == shared.who and norm.action[0] in shared.starts:
            return (shared.lead,)
        return None

    def payment(self, duty: _Duty) -> _Payment:
        """Read what a duty says about paying. The same duty is asked about many times."""
        known = self.payments.get(duty)
        if known is None:
            norm = duty.norm
            said = self.says(norm.range)
            action = self.says(norm.action or norm.range)
            known = self.payments[duty] = _Payment(
                after_late=any(UNPAID.search(self.says(c)) for c in norm.conditions),
                pays=not late_payments.other_act(action)
                and bool(
                    PAYS.search(action)
                    or remittances.INVOICED.match(action)
                    or breach_refs.makes_payment(action)
                    or PAYMENT_MADE.search(said)
                    or (norm.action is None and PAYING.search(action))
                ),
                back=bool(re.search(r"\b(?:refund|reimburse)", action, re.I)),
                owing=bool(OWING.search(action)),
                goods=frozenset(m[1].lower() for m in PAY_GOODS.finditer(said)),
                debts=frozenset(late_payments.owed(self.text, norm.range, action)),
                creditor=late_payments.owed_to(norm, self.recipients),
            )
        return known

    def is_payment(
        self, duty: _Duty, goods: set[str], at_fault: Who, *, interest: bool = False
    ) -> bool:
        """Whether a duty is one that "if any sum is unpaid" speaks of."""
        norm = duty.norm
        about = self.payment(duty)
        if about.after_late:
            # It is itself what follows from late payment.
            said = self.says(norm.range)
            owed = set(duty.who.parties) or {
                p
                for e in self.g.into(norm.id, "on_breach")
                for p in (t.id for t in self.g.targets(e.source, "bound"))
            }
            blamed = not at_fault.parties or not owed or owed & set(at_fault.parties)
            return bool(interest and not goods and RUNS.search(said) and blamed)
        if norm.kind != "obligation":
            return False
        if goods:
            same = about.goods & goods or ("invoice" in goods and about.goods) or "it" in goods
            return bool(about.pays and not about.back and same)
        named = at_fault.parties and duty.who.parties
        return bool(about.pays or (named and about.owing))

    def follow_assessment(
        self,
        remedy: _Duty,
        place: Range,
        ref: Reference,
        referral: _Duty,
        targets: dict[_Duty, None],
        at_fault: Who,
    ) -> bool:
        """Follow a finding citing a referral clause back to the question under review."""
        norm = referral.norm
        if (
            not norm.action
            or not breach_reviews.REFERRAL.match(self.text, *norm.action)
            or not any(breach_reviews.ASSESSMENT.search(self.text, *c) for c in norm.conditions)
            or not (finding := breach_reviews.FINDING.search(self.text, *place))
        ):
            return False
        # A passive referral is not the performance being challenged. Suggest
        # the subject of a single earlier review only for the same actor and act.
        prior = self.g.into(norm.id, "on_breach")
        case = breach_reviews.performance(self.text, (finding.end(), place[1]), [ref])
        if not case or len(prior) != 1 or prior[0].rule != "performance_review":
            return True
        review = prior[0]
        for duty in targets:
            if (
                duty.norm.id == review.source
                and duty.who.parties == at_fault.parties
                and case.matches(self.says(duty.norm.action or duty.norm.range))
            ):
                evidence = [(s.start, s.end) for s in review.evidence]
                self.breach(
                    duty, remedy, "duty", "review_finding", place, 0.79,
                    ref.range, norm.action, *evidence, certain=False,
                )  # fmt: skip
        return True

    def scheduled_balance(
        self,
        label: str,
        here: list[_Duty],
        chosen: list[_Duty],
        at_fault: Who,
    ) -> tuple[_Duty, Range] | None:
        """Tie an accelerated balance to the named debt in the cited schedule."""
        if len(at_fault.parties) != 1 or at_fault.rule != "named":
            return None
        promise = [
            (d, creditor)
            for d in chosen
            if d.norm.kind == "obligation"
            and d.who.parties == at_fault.parties
            and d.who.rule == "named"
            and not d.norm.conditions
            and not d.norm.exceptions
            and (creditor := late_payments.principal(self.text, d.norm, self.parties, label))
        ]
        if len(promise) != 1:
            return None
        anchor, creditor = promise[0]
        if creditor in at_fault.parties:
            return None
        payments = set(chosen)
        balances = [
            d
            for d in here
            if d not in payments
            and d.norm.start >= anchor.norm.end
            and late_payments.accelerated_to(self.text, d.norm, self.parties, label) == creditor
        ]
        return (balances[0], anchor.norm.range) if len(balances) == 1 else None

    def fail_by_reference(
        self,
        remedy: _Duty,
        place: Range,
        refs: list[Reference],
        words: set[str],
        targets: dict[_Duty, None],
        at_fault: Who,
        via: tuple[Range, ...],
    ) -> None:
        said = self.says(place)
        unpaid = late_payments.unpaid(said)
        for ref in refs:
            before = self.text[place[0] : ref.start]
            all_duties = breach_refs.whole(before, self.text[ref.end : place[1]])
            for clause_id in ref.targets:
                here = [d for d in self.duties_under([clause_id]) if d in targets]
                if not here:
                    continue
                if (
                    not all_duties
                    and not via
                    and len(refs) == len(here) == 1
                    and self.follow_assessment(remedy, place, ref, here[0], targets, at_fault)
                ):
                    continue
                chosen = here
                if not all_duties and unpaid:
                    chosen = [
                        d for d in here
                        if self.is_payment(d, set(), at_fault)
                        or _RELEASE.search(self.says(d.norm.range))
                    ]  # fmt: skip
                    goods = {m[1].lower() for m in PAY_GOODS.finditer(said)}
                    if goods and any(self.payment(d).goods for d in chosen):
                        chosen = [d for d in chosen if self.payment(d).goods & goods]
                    if debts := late_payments.debts(said):
                        chosen = [d for d in chosen if self.payment(d).debts & debts]
                elif len(here) > 1 and not all_duties:
                    share = {id(d): len(words & d.words) for d in here}
                    top = max(share.values())
                    if top:
                        chosen = [d for d in here if share[id(d)] == top]
                    elif LATENESS.search(said) and any(d.timed for d in here):
                        chosen = [d for d in here if d.timed]
                scope = "clause" if len(chosen) > 1 else "duty"
                sure = all_duties or (
                    bool(BROKE_CLAUSE.search(before)) and not ONLY_NAMED.search(before)
                )
                sure = sure or bool(IS_BROKEN.match(self.text, ref.end, place[1]))
                if (
                    sure
                    and unpaid
                    and not all_duties
                    and len(refs) == len(ref.targets) == 1
                    and (schedule := late_payments.SCHEDULE.search(before))
                    and (
                        balance := self.scheduled_balance(schedule["label"], here, chosen, at_fault)
                    )
                ):
                    owing, promise = balance
                    self.breach(
                        owing, remedy, "clause", "scheduled_balance", place, 0.88,
                        ref.range, promise, *owing.norm.conditions, *via,
                    )  # fmt: skip
                for duty in chosen:
                    basis = self.clause_promise(duty, whole=all_duties and not via)
                    goal = not all_duties and breach_refs.unmet_goal(
                        self.says(duty.norm.action or duty.norm.range), said
                    )
                    self.breach(
                        duty, remedy, scope, "defined_failure" if via else "cited_clause",
                        place, 0.88 if via else 0.93, ref.range, *via, *(basis or ()),
                        certain=sure and basis is not None and not goal,
                    )  # fmt: skip
                if remedy.who.generic and remedy.norm.bearer and self.is_breacher(remedy):
                    self.narrow(remedy, chosen)

    def is_breacher(self, remedy: _Duty) -> bool:
        """Whether it reads "A party that breaches clause 5 shall pay"."""
        bearer = remedy.norm.bearer
        if bearer is None:
            return False
        after = self.text[bearer[1] : bearer[1] + 40]
        return bool(
            re.match(r"\s*,?\s*(?:that|which|who|in)\s+(?:has\s+)?(?:breach|fail|def)", after)
        )

    def narrow(self, remedy: _Duty, breached: list[_Duty]) -> None:
        """Only those bound by the cited clause can have breached it."""
        able = {p for d in breached for p in d.who.parties}
        if able and able < set(remedy.who.parties):
            remedy.who = Who(
                tuple(p for p in remedy.who.parties if p in able), "bound_by_cited_clause", 0.85
            )
            self.may_have_failed.clear()
            self.g.drop_edges(remedy.norm.id, "bound")
            for party in remedy.who.parties:
                self.bound(remedy, party, remedy.who)

    def fail_by_topic(
        self,
        index: int,
        remedy: _Duty,
        place: Range,
        words: set[str],
        targets: dict[_Duty, None],
        weights: Mapping[str, int],
        at_fault: Who,
    ) -> None:
        said = self.says(place)
        late = bool(LATENESS.search(said))
        last = self.duties[index - 1] if index else None
        if (
            last in targets
            and last is not None
            and SUCH_BREACH.search(said)
            and 0 <= remedy.norm.start - last.norm.end < _NEXT
        ):
            self.breach(
                last,
                remedy,
                "duty",
                "previous_duty",
                place,
                0.85,
                certain=self.is_plain(last, remedy, place, at_fault),
            )
            return
        if SAME_THING.search(said):
            near = [
                d for d in self.duties[:index]
                if d.clause == remedy.clause and d in targets and (d.timed or not late)
                and not self.pays_for_breach(d)
            ]  # fmt: skip
            if near:
                duty = max(near, key=lambda d: (len(words & d.words), d.norm.start))
                if SUCH_BREACH.search(said):
                    duty = near[-1]
                self.breach(
                    duty,
                    remedy,
                    "duty",
                    "previous_duty",
                    place,
                    0.85,
                    certain=self.is_plain(duty, remedy, place, at_fault),
                )
                return
        # A word that no duty uses says little about which duty is meant.
        total = sum(1 / weights[w] if w in weights else 0.3 for w in words)
        scored: list[tuple[float, _Duty]] = []
        least = 0.75 if POINTS_BACK.search(said) else self.o.minimum_topic_overlap
        telling = self.telling(words, weights, 0.8 * least * total)
        alike = {d for w in telling for d in self.with_word.get(w, ()) if d in targets}
        for duty in sorted(alike, key=self.order.__getitem__):
            shared = words & duty.words
            score = sum(1 / weights.get(w, 1) for w in shared) / total
            if late and not duty.timed:
                score *= 0.5
            if duty.clause == remedy.clause:
                score *= 1.5
            elif self.siblings(duty, remedy):
                score *= 1.25
            scored.append((score, duty))
        if len(scored) > 1 and (verb := breach_topics.missed_act(said)):
            direct = [
                (score, d)
                for score, d in scored
                if breach_topics.same_act(verb, words, self.says(d.norm.action or d.norm.range))
            ]
            scored = direct or scored
        scored.sort(key=lambda s: (-s[0], abs(s[1].norm.start - remedy.norm.start)))
        best = scored[0][0] if scored else 0.0
        back = SAME_THING.search(said)
        if best >= least:
            if back:
                scored = scored[:1]  # "that time" is the time of one duty
            for score, duty in scored:
                if score >= best * 0.8:
                    self.breach(
                        duty,
                        remedy,
                        "duty",
                        "same_subject",
                        place,
                        min(0.85, 0.4 + score / 3),
                        certain=self.is_plain(duty, remedy, place, at_fault),
                    )
            return
        if back:
            for duty in reversed(self.duties[:index]):
                if duty.clause != remedy.clause and not self.siblings(duty, remedy):
                    return
                if late and duty.norm.kind in {"permission", "right"} and duty.timed:
                    return  # an option not taken up in time, which is no breach
                if duty in targets and (duty.timed or not late):
                    self.breach(
                        duty,
                        remedy,
                        "duty",
                        "previous_duty",
                        place,
                        0.8,
                        certain=self.is_plain(duty, remedy, place, at_fault),
                    )
                    return

    @staticmethod
    def telling(words: set[str], weights: Mapping[str, int], enough: float) -> set[str]:
        """Return the words without which no duty can score enough.

        Hundreds of duties may share "deliver" or "pay". A duty that shares only such words
        with the failure scores too little to matter, so it need not be looked at.
        """
        telling = {w for w in words if w in weights}
        spent = 0.0
        for word in sorted(telling, key=lambda w: (-weights[w], w)):
            spent += 1.5 / weights[word]  # the most a word adds, in the same clause
            if spent >= 0.999 * enough:
                break
            telling.discard(word)
        return telling

    def is_plain(self, duty: _Duty, remedy: _Duty, place: Range, at_fault: Who) -> bool:
        """Whether shared words are enough to say that a remedy is for this duty.

        They are when the text says who failed, that party alone owes the duty, and the
        two stand together. On real contracts, shared words alone were mostly chance.
        """
        said = self.says(place)
        if SUCH_BREACH.search(said):
            index = self.order[remedy]
            plain = index > 0 and self.duties[index - 1] is duty
        else:
            near = duty.clause == remedy.clause or self.siblings(duty, remedy)
            plain = (
                near and bool(at_fault.parties) and set(duty.who.parties) == set(at_fault.parties)
            )
        if not plain:
            return False
        act = self.says(duty.norm.action or duty.norm.range)
        return not breach_refs.unmet_goal(act, said) and breach_topics.consistent(
            said, act, duty.norm.kind
        )

    def pays_for_breach(self, duty: _Duty) -> bool:
        """Whether a duty is the price of a breach. "Still not open" is not about the price."""
        return bool(
            duty.norm.conditions
            and self.g.into(duty.norm.id, "on_breach")
            and PAYS.search(self.says(duty.norm.action or duty.norm.range))
        )

    def siblings(self, one: _Duty, two: _Duty) -> bool:
        a, b = one.clause and self.clauses[one.clause], two.clause and self.clauses[two.clause]
        return bool(
            a
            and b
            and ((a.parent == b.parent and a.parent) or a.parent == b.id or b.parent == a.id)
        )

    def breach(
        self,
        duty: _Duty,
        remedy: _Duty,
        scope: str,
        rule: str,
        place: Range,
        confidence: float,
        *evidence: Range,
        certain: bool = True,
    ) -> None:
        self.link(
            duty.norm.id, remedy.norm.id, "on_breach", rule, [place, *evidence],
            confidence * remedy.norm.confidence * (1 if certain else 0.5),
            {"scope": scope, "certain": certain},
        )  # fmt: skip

    # -- limits on what it can cost -------------------------------------------

    def link_caps(self) -> None:
        for duty in self.duties:
            said = self.says(duty.norm.range)
            if duty.norm.kind != "exemption" and "liab" not in said.lower():
                continue
            if not _LIABLE.search(said):
                continue
            for edge in self.g.out(duty.norm.id, "amount"):
                if self.g.node(edge.target).attrs.get("kind") != "cap":
                    continue
                cited = self.capped_clauses(duty)
                if cited:
                    self.cap_cited(edge.target, duty, cited)
                    continue
                spared = self.carved_out(duty)
                sums = SUMS_AT_MOST.search(said)
                about = LIABLE_FOR.search(said)
                loss = content(about[1], self.party_words) - ANY_LOSS if about else set()
                hurt = content(about[1]) & content("loss damage") if about and loss else set()
                for other in self.duties:
                    if other.norm.id in spared or not self.costs(other):
                        continue
                    if sums and not duty.who.parties:
                        reached = self.is_called(other, sums[1])
                    else:
                        reached = bool(self.payers(other) & set(duty.who.parties))
                    if reached and loss:
                        told = self.cause_words(other)
                        reached = bool(loss & told and (not hurt or hurt & told))
                    if reached:
                        self.link(
                            edge.target, other.norm.id, "limits", "liability_cap",
                            [duty.norm.range], 0.7,
                        )  # fmt: skip

    def costs(self, duty: _Duty) -> bool:
        said = self.says(duty.norm.range)
        if AUTOMATIC.search(said) or (UNPAID.search(said) and RUNS.search(said)):
            return False
        if OWING.search(said):
            return True
        return bool(
            COSTS.search(said)
            and any(
                e.attrs.get("scope") != "agreement" for e in self.g.into(duty.norm.id, "on_breach")
            )
            and duty.norm.kind != "exemption"
        )

    def is_called(self, duty: _Duty, noun: str) -> bool:
        """Whether a sum goes by a name, such as "credits", in its words or its headings."""
        said = self.says(duty.norm.range)
        home = self.clauses.get(duty.clause or "")
        while home:
            said += " " + (home.heading or "")
            home = self.clauses.get(home.parent or "")
        return bool(self.payers(duty)) and bool(content(noun) & content(said))

    def cause_words(self, remedy: _Duty) -> set[str]:
        """Return the words of a remedy with those of the passages that lead to it."""
        out = content(self.says(remedy.norm.range))
        for edge in self.g.into(remedy.norm.id, "on_breach"):
            for span in (*edge.evidence, *self.g.node(edge.source).spans):
                out |= content(self.g.quote(span))
        return out

    def capped_clauses(self, cap: _Duty) -> list[str]:
        """Find the clauses a cap is about, as in "liability under clause 5 is limited"."""
        out: list[str] = []
        for ref in self.refs_in(*cap.norm.range):
            if self.inside_any(ref, cap.norm.exceptions):
                continue
            lead = self.text[max(cap.norm.start, ref.start - _LEAD) : ref.start]
            if re.search(r"\b(?:under|for|of|with|by)\s+$", lead, re.I) and not (
                _GIVES_WAY.search(lead) or _WINS.search(lead)
            ):
                out.extend(ref.targets)
        return out

    def cap_cited(self, amount: str, cap: _Duty, clauses: list[str]) -> None:
        for duty in self.duties_under(clauses):
            owed = [duty.norm.id] if OWING.search(self.says(duty.norm.range)) else []
            for edge in self.g.out(duty.norm.id, "on_breach"):
                if edge.attrs.get("scope") != "agreement" and OWING.search(
                    self.g.quote(self.g.node(edge.target).spans[0])
                ):
                    owed.append(edge.target)
            for item in owed:
                paid = {e.target for e in self.g.out(item, "bound")}
                if not paid or not cap.who.parties or paid & set(cap.who.parties):
                    self.link(amount, item, "limits", "cited_cap", [cap.norm.range], 0.8)

    def payers(self, remedy: _Duty) -> set[str]:
        """Who bears the cost of a remedy. Empty when the duty is not a remedy at all."""
        norm = remedy.norm
        if any(UNPAID.search(self.says(c)) for c in norm.conditions):
            return set()  # interest and suspension for late payment are not damages
        causes = [
            e.source
            for e in self.g.into(norm.id, "on_breach")
            if e.attrs.get("scope") != "agreement"
        ]
        indemnity = re.search(r"\bindemnif", self.says(norm.range), re.I)
        if not causes and not indemnity:
            return set()
        if norm.kind in _BINDING and remedy.who.parties:
            return set(remedy.who.parties)
        return {e.target for c in causes for e in self.g.out(c, "bound")}

    def carved_out(self, cap: _Duty) -> set[str]:
        """Duties under clauses that the cap is said not to reach, and their remedies."""
        if not cap.clause:
            return set()
        out: set[str] = set()
        places = [
            winner.range
            for edge in self.g.into(cap.clause, "overrides")
            if (winner := self.clauses.get(edge.source))
        ]
        places += cap.norm.exceptions
        for place in places:
            for ref in self.refs_in(*place):
                if cap.clause in ref.targets:
                    continue
                for duty in self.duties_under(ref.targets):
                    out.add(duty.norm.id)
                    out.update(
                        e.target
                        for e in self.g.out(duty.norm.id, "on_breach")
                        if e.attrs.get("scope") != "agreement"
                    )
        return out
