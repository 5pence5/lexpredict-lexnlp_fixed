# SPDX-License-Identifier: MIT
"""Ask a contract graph for duties, with what follows if they are not performed.

``find`` takes an exact ``Query`` and returns every match: nothing about it is a
guess. ``ask`` turns a plain question into a ``Query`` first, and says how it read the
question.

Neither can tell that a contract is silent: a clause may have been missed or not
linked. So they only ever say that something was not found, and ``look_at`` holds
the passages to read before relying on that.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from decimal import MAX_EMAX, MIN_EMIN, Context, Decimal, DecimalException, Inexact
from functools import lru_cache
from math import isfinite, log
from typing import Final

from .any_breach import from_data
from .confirm import BreachLink, Confirm, excerpt
from .locations import Scope, citation, read_clause
from .look import Look
from .model import ContractGraph, Edge, Node, Span
from .timing import TIME_UNIT, UNITS, Length, read_length
from .topics import NEAR
from .words import FAILURE, STOP, content, stem

ALL_KINDS: Final = frozenset({"obligation", "prohibition", "permission", "right", "exemption"})
_MUST: Final = frozenset({"obligation"})
_MUST_NOT: Final = frozenset({"prohibition"})
_MAY: Final = frozenset({"permission", "right"})
_NEED_NOT: Final = frozenset({"exemption"})
_TIME_LIMITS: Final = frozenset({"within", "by"})


@dataclass(frozen=True, slots=True)
class Query:
    """What to look for. Every field that is set narrows the search."""

    party: str | None = None
    """Id of the party who must, may or must not act."""
    kinds: frozenset[str] = ALL_KINDS
    within: Length | None = None
    """Only duties whose time limit is no longer than this."""
    ahead: Length | None = None
    """Only duties with this minimum notice before something else."""
    topic: frozenset[str] = frozenset()
    """Stems of the words the duty should be about."""
    clause: str | None = None
    """Only duties in this clause and those under it, e.g. 2(a) or Schedule 1, 2."""
    caps: bool = False
    """Only limits on what a party can be made to pay."""
    consequences: bool = False
    """Also say what applies when each duty is not performed."""
    minimum_topic: float = 0.4
    """How much of the topic a duty must cover."""
    passages: tuple[Span, ...] = ()
    """Only duties stated inside one of these passages. Empty means everywhere."""
    strict_within: bool = False
    """Exclude a time limit equal to ``within``, for "under" or "less than"."""
    ambiguous_party: str | None = None
    """A name used for two parties. Do not search all parties in its place."""


@dataclass(frozen=True, slots=True)
class Quote:
    """A literal passage, and the clause that holds it."""

    text: str
    span: Span
    clause: str | None


NEXT_SENTENCE: Final = "next_sentence"
ANY_BREACH: Final = "any_breach"
MAYBE_ANY_BREACH: Final = "maybe_any_breach"
LATE_PAYMENT: Final = "late_payment"
NAMES_DUTY: Final = "names_duty"
MAYBE_NAMES_DUTY: Final = "maybe_names_duty"
_SAID: Final = frozenset({NEXT_SENTENCE, ANY_BREACH, LATE_PAYMENT, NAMES_DUTY})
PASSAGE: Final = "passage"
_READ: Final = 8  # passages for a model to read, besides the links the rules made


@dataclass(frozen=True, slots=True)
class Consequence:
    """What applies when a duty is not performed."""

    duty: str
    """Id of the remedy. Empty when the text states it as a fact, not as a duty or a right."""
    scope: str
    """"duty", "clause", or "agreement" for a remedy that any serious breach triggers."""
    who: tuple[str, ...]
    amounts: tuple[Quote, ...]
    limits: tuple[Quote, ...]
    """Caps on liability that reach this consequence."""
    quote: Quote
    why: tuple[Quote, ...]
    """The words that join it to the duty."""
    rule: str
    confidence: float
    certain: bool = True
    """False when only shared words join the two."""
    confirmed: bool | None = None
    """What a model said, when one was asked with ``confirm``."""

    @property
    def stated(self) -> bool:
        """Whether to show this as what follows, and not only as a passage to check.

        True when a model confirmed it, when the next sentence says "failure to do so", or
        when a clause covers any breach by this party, or any late payment, or tells of a
        failure that fits this duty.
        """
        return self.confirmed is True or (self.confirmed is None and self.rule in _SAID)


@dataclass(frozen=True, slots=True)
class Match:
    """One duty that answers the query."""

    duty: str
    kind: str
    who: tuple[str, ...]
    """Names of the parties bound. Empty when it is not clear who, which the text may still say."""
    quote: Quote
    deadlines: tuple[Quote, ...]
    amounts: tuple[Quote, ...]
    conditions: tuple[Quote, ...]
    exceptions: tuple[Quote, ...]
    gives_way_to: tuple[Quote, ...]
    """Clauses that say they come first."""
    consequences: tuple[Consequence, ...]
    """What was found to follow from a failure. Empty does not mean that nothing follows."""
    confidence: float
    notes: tuple[str, ...] = ()
    look_at: tuple[Quote, ...] = ()
    """Where to check, when consequences were asked for and none was found for this duty."""


@dataclass(frozen=True, slots=True)
class Answer:
    """Matches, how the question was read, and what could not be settled."""

    query: Query
    matches: tuple[Match, ...] = ()
    unnamed: tuple[Match, ...] = ()
    """Duties that fit, but where it is not clear who must act."""
    reason: str = ""
    """Why there is no answer. It never means that the contract is silent."""
    check: tuple[Match, ...] = ()
    """Remedies the contract states for some failure, which could not be tied to one duty.

    Filled when consequences are asked for. A person should check whether they apply.
    """
    look_at: tuple[Quote, ...] = ()
    """Where to check, when no answer was found. Passages that use the words of the question."""
    closest: tuple[Match, ...] = ()
    """Duties in the first of those passages. They may be the answer."""

    def __bool__(self) -> bool:
        return bool(self.matches)


# -- exact search --------------------------------------------------------------


def find(graph: ContractGraph, query: Query, *, confirm: Confirm | None = None) -> Answer:
    """Every duty that fits the query, in the order of the contract.

    ``confirm`` is asked about each remedy that may follow from a breach of those duties.
    Raises ``ValueError`` if ``query.party`` is not the id of a party in the graph.
    """
    _check_party(graph, query.party)
    if query.ambiguous_party and query.party is None:
        return Answer(
            query,
            reason=(
                f'"{query.ambiguous_party}" could refer to more than one party. '
                "Use a full name or a role that identifies one party."
            ),
        )
    scope = Scope(graph, query.clause, query.passages)
    if query.clause and not scope.clauses:
        return Answer(query, (), reason=f"Clause {query.clause} was not found.")
    index = _Index(graph) if query.topic else None
    fits: list[_Fit] = []
    for duty in graph.nodes("duty"):
        notes = _eligible(graph, duty, query, scope)
        if notes is None:
            continue
        bound = {e.target for e in graph.out(duty.id, "bound")}
        if query.party and bound and query.party not in bound:
            continue
        score = index.score(duty.id, query.topic) if index else 1.0
        if score >= (query.minimum_topic if query.topic else 0):
            fits.append((score, duty, notes, bool(bound)))
    if query.topic and fits:
        best = max(f[0] for f in fits)
        near = 0.5 if query.kinds == _MUST_NOT else 0.8  # a list of bans is wanted whole
        fits = [f for f in fits if f[0] >= near * best]
        if query.kinds == _MUST_NOT:
            fits = _bans_beside(graph, fits, query, scope)
        if query.consequences:
            fits = _causes(graph, fits, query, scope)
    fits.sort(key=lambda f: (f[1].spans[0].doc, f[1].spans[0].start))
    named = [f for f in fits if f[3] or not query.party]
    unnamed = [f for f in fits if not f[3] and query.party]
    show = _Show(graph, query, Look(graph), confirm, scope)
    made, loose = show.matches(index, named), [show.match(f) for f in unnamed]
    check = _unlinked(graph, [*made, *loose]) if query.consequences else ()
    apart = [m.quote.span for m in check]  # these are shown by themselves
    made, loose = ([_without(m, apart) for m in ms] for ms in (made, loose))
    if made:
        return Answer(query, tuple(made), tuple(loose), check=check)
    if loose:
        return Answer(query, (), tuple(loose), "It was not found who this applies to.", check)
    places = _places(graph, query, scope, show.look)
    return Answer(
        query, reason=NOT_FOUND, look_at=places, closest=_closest(graph, query, places, scope)
    )


def _eligible(
    graph: ContractGraph, duty: Node, query: Query, scope: Scope
) -> tuple[str, ...] | None:
    """Apply the same limits to direct hits, neighbours and duties found through remedies.

    A remedy may belong to the other party, so the caller checks who is responsible.
    """
    if duty.attrs["kind"] not in query.kinds and not (
        query.kinds == _MUST_NOT and _needs_leave(graph, duty)
    ):
        return None
    if not scope.allows(duty) or (query.caps and not _is_cap(graph, duty)):
        return None
    if query.ahead and not _is_ahead(graph, duty, query.ahead):
        return None
    return _fits(graph, duty, query.within, query.strict_within) if query.within else ()


@dataclass(frozen=True, slots=True)
class _Show:
    """Turns the duties that fit a query into matches."""

    graph: ContractGraph
    query: Query
    look: Look
    confirm: Confirm | None
    scope: Scope

    def match(self, fit: _Fit) -> Match:
        _, duty, notes, _ = fit
        return _match(self.graph, duty, self.query.consequences, notes, self.look, self.confirm)

    def matches(self, index: _Index | None, fits: list[_Fit]) -> list[Match]:
        """Return the matches. An event described in the words of the question goes first."""
        graph, query = self.graph, self.query
        if not query.consequences or index is None:
            return [self.match(f) for f in fits]
        said = [(f[1], f[2]) for f in fits if _by_its_words(graph, index, f[1], query)]
        ids = {d.id for d, _ in said}
        made = [self.match(f) for f in fits if f[1].id not in ids]
        known = {f[1].id for f in fits} | {c.duty for m in made for c in m.consequences}
        other = _follows(graph, index, query, known, self.scope)
        own, more = (
            [_match(graph, d, False, (BY_ITS_WORDS, *notes)) for d, notes in duties]
            for duties in (said, other)
        )
        return [*own, *made, *more]


BY_ITS_WORDS: Final = "Its own words describe the failure. The duty behind it was not found."


def _by_its_words(graph: ContractGraph, index: _Index, duty: Node, query: Query) -> bool:
    failed = [n.label for n in graph.targets(duty.id, "if") if FAILURE.search(n.label)]
    if not failed or graph.into(duty.id, "on_breach"):
        return False
    words = dict.fromkeys(content(" ".join(failed)), 1.0)
    return index.cover(words, query.topic) >= _SAME_FAILURE


def _closest(
    graph: ContractGraph, query: Query, places: tuple[Quote, ...], scope: Scope
) -> tuple[Match, ...]:
    """Return the duties in the passages that come first, when none fits the query well."""
    found = []
    for place in places[:2]:
        for duty in graph.nodes("duty"):
            if not place.span.contains(duty.spans[0]):
                continue
            bound = {e.target for e in graph.out(duty.id, "bound")}
            if not bound or (query.party and query.party not in bound):
                continue
            notes = _eligible(graph, duty, query, scope)
            if notes is not None:
                found.append(_match(graph, duty, False, notes))
    return tuple(found[:3])


def _follows(
    graph: ContractGraph, index: _Index, query: Query, known: set[str], scope: Scope
) -> list[tuple[Node, tuple[str, ...]]]:
    """Return what follows from a failure that is described in the words of the question.

    "If the Provider does not sign, the Council may stop paying" answers a question
    about the Provider, although the right is the Council's.
    """
    scored = []
    for duty in graph.nodes("duty"):
        if duty.id in known or graph.into(duty.id, "on_breach"):
            continue
        failed = [n.label for n in graph.targets(duty.id, "if") if FAILURE.search(n.label)]
        at_fault = duty.attrs.get("at_fault")
        if not failed or (query.party and at_fault and query.party not in at_fault):
            continue
        score = index.cover(dict.fromkeys(content(" ".join(failed)), 1.0), query.topic)
        if score >= _SAME_FAILURE and (notes := _eligible(graph, duty, query, scope)) is not None:
            scored.append((score, duty, notes))
    best = max((s for s, _, _ in scored), default=0.0)
    return [(d, notes) for s, d, notes in scored if s >= 0.8 * best]


_SAME_FAILURE: Final = 0.5


def _without(match: Match, spans: list[Span]) -> Match:
    left = tuple(q for q in match.look_at if not any(q.span.overlaps(s) for s in spans))
    return match if left == match.look_at else replace(match, look_at=left)


NOT_FOUND: Final = "No answer was found. The contract may still have one."


def _places(
    graph: ContractGraph, query: Query, scope: Scope, look: Look | None = None
) -> tuple[Quote, ...]:
    """Where a person should look for what was not found."""
    found = (look or Look(graph)).about(
        query.topic,
        prohibits=query.kinds == frozenset({"prohibition"}),
        caps=query.caps,
        within=None if query.strict_within else query.within,
        scope=scope,
    )
    return tuple(_quote(graph, span, clause) for span, clause in found)


def _check_party(graph: ContractGraph, party: str | None) -> None:
    known = [n.id for n in graph.nodes("party")]
    if party is not None and party not in known:
        raise ValueError(f"no party has the id {party!r}; the ids are {known}")


def _unlinked(graph: ContractGraph, matches: list[Match]) -> tuple[Match, ...]:
    """Remedies with no known cause that may follow from a breach of the matched duties."""
    if not matches:
        return ()
    shown = {m.duty for m in matches} | {c.duty for m in matches for c in m.consequences}
    bound = [{e.target for e in graph.out(m.duty, "bound")} for m in matches]
    anyone = not all(bound)
    parties: set[str] = set().union(*bound)
    return tuple(
        _match(graph, duty, False, ())
        for duty in graph.nodes("duty")
        if duty.attrs.get("unlinked")
        and duty.id not in shown
        and (anyone or not duty.attrs.get("at_fault") or parties & set(duty.attrs["at_fault"]))
    )


type _Fit = tuple[float, Node, tuple[str, ...], bool]


def _bans_beside(graph: ContractGraph, fits: list[_Fit], query: Query, scope: Scope) -> list[_Fit]:
    """Add the other bans in the same list as one that fits: "shall not (a) ..., (b) ..."."""

    def lists(duty: Node) -> tuple[str | None, tuple[Edge, ...]]:
        clause = graph.clause_of(duty.id)
        above = graph.clause_of(clause.id) if clause and "(" in clause.label else None
        home = above or clause
        return home.id if home else None, tuple(graph.out(duty.id, "bound"))

    known = {f[1].id for f in fits}
    homes = {(home, tuple(e.target for e in who)) for home, who in (lists(f[1]) for f in fits)}
    homes = {h for h in homes if h[0] and h[1]}
    for duty in graph.nodes("duty"):
        if duty.id in known or duty.attrs["kind"] not in query.kinds:
            continue
        home, who = lists(duty)
        if (home, tuple(e.target for e in who)) in homes:
            notes = _eligible(graph, duty, query, scope)
            if notes is not None:
                fits.append((query.minimum_topic, duty, notes, True))
    return fits


def _causes(graph: ContractGraph, fits: list[_Fit], query: Query, scope: Scope) -> list[_Fit]:
    """Swap a remedy for the duty whose breach triggers it.

    "What interest runs if we pay late?" matches the interest clause by its words,
    but it asks about the duty to pay.
    """
    out: dict[str, _Fit] = {}
    best = max(f[0] for f in fits)
    ids = {f[1].id for f in fits}
    # A plain duty that fits best is what is asked about, so no remedy stands in for it.
    plain = any(f[0] == best and not graph.into(f[1].id, "on_breach") for f in fits)
    for score, duty, notes, named in fits:
        causes = [
            graph.node(e.source)
            for e in graph.into(duty.id, "on_breach")
            if e.attrs.get("scope") == "duty"
        ]
        if causes and plain and score < best:
            continue
        known = [c for c in causes if c.id in ids]
        replaced = False
        relevant = False
        for cause in known or causes:
            bound = {e.target for e in graph.out(cause.id, "bound")}
            if query.party and bound and query.party not in bound:
                continue
            relevant = True
            earlier = _eligible(graph, cause, query, scope)
            if earlier is not None:
                out.setdefault(cause.id, (score, cause, earlier, bool(bound)))
                replaced = True
        # If the triggering duty lies outside the requested clause or time, keep
        # the direct hit. A failure by a different party still rules it out.
        if not causes or (relevant and not replaced):
            out[duty.id] = (score, duty, notes, named)
    return list(out.values())


def _is_cap(graph: ContractGraph, duty: Node) -> bool:
    return duty.attrs["kind"] == "exemption" and any(
        n.attrs.get("kind") == "cap" for n in graph.targets(duty.id, "amount")
    )


def _shift_days(length: Length, shift: int) -> Length | None:
    """Count an adjacent whole day, keeping business days on their own scale."""
    if length.unit == "week":
        length = Length(7 * length.value, "day")
    if length.unit not in ("day", "business_day") or not length.value.is_integer():
        return None  # a month less one day needs a calendar date
    count = length.value + shift
    return Length(count, length.unit) if count >= 0 else None


def _length(node: Node) -> Length | None:
    """Return the distance to compare, leaving the stated numbers in the graph."""
    value, unit = node.attrs.get("value"), node.attrs.get("unit")
    if value is None or unit not in UNITS:
        return None
    name, scale = UNITS[unit]
    minimum = node.attrs.get("minimum")
    try:
        high = Length(float(value) * scale, name)
        low = Length(float(minimum) * scale, name) if minimum is not None else None
    except (ValueError, TypeError, OverflowError):
        return None
    if not isfinite(high.value) or high.value < 0:
        return None
    if low is not None and not 0 <= low.value <= high.value:
        return None
    # Before an event the shorter notice sets the last day. After an event
    # the longer allowance sets it. An excluded week boundary costs one day.
    ahead = node.attrs.get("relation") == "at_least_before"
    more = node.attrs.get("lower_open") is True
    less = node.attrs.get("upper_open") is True
    clear = node.attrs.get("clear_days") is True and (ahead or low is not None or more or less)
    if not (clear or more or less):
        return low if ahead and low is not None else high
    if low is None:
        return _shift_days(high, int(clear) + int(more) - int(less))
    shorter = _shift_days(low, int(clear) + int(more))
    longer = _shift_days(high, int(clear) - int(less))
    if shorter is None or longer is None or shorter.value > longer.value:
        return None
    return shorter if ahead else longer


def _fits(graph: ContractGraph, duty: Node, limit: Length, strict: bool) -> tuple[str, ...] | None:
    """Return notes about a fit, or ``None`` when no time limit of the duty is short enough."""
    possible = None
    for edge in graph.out(duty.id, "due"):
        node = graph.node(edge.target)
        relation = node.attrs.get("relation")
        length = _length(node)
        if edge.attrs.get("relation") == "after":  # "after the Delivery Period" is no limit
            continue
        if relation not in _TIME_LIMITS or length is None:
            continue
        fit = length.fits(limit, strict=strict)
        if fit == "yes":
            return ()
        if fit == "depends" and possible is None:
            wording = "under" if strict else "within"
            possible = (f"Whether {length} is {wording} {limit} depends on the calendar.",)
    return possible


_LEAVE: Final = re.compile(
    r"\b(?:obtain|seek|get|secure|have)\s+(?:\w+['\u2019]?s?\s+){0,5}?(?:consent|approval|permission"
    r"|agreement|authori[sz]ation)\b[^.;]*?\b(?:before|prior\s+to|to\s+any)\b",
    re.I,
)


def _needs_leave(graph: ContractGraph, duty: Node) -> bool:
    """Whether a duty is a ban in other words: "shall obtain consent before it lets the flat"."""
    return duty.attrs["kind"] == "obligation" and bool(_LEAVE.search(graph.quote(duty.spans[0])))


def _is_ahead(graph: ContractGraph, duty: Node, wanted: Length) -> bool:
    """Match the required minimum notice, including equivalent units."""
    for node in graph.targets(duty.id, "due"):
        if node.attrs.get("relation") != "at_least_before" or not (length := _length(node)):
            continue
        if length == wanted:
            return True
        if {length.unit, wanted.unit} in ({"week", "day"}, {"month", "year"}) and (
            length.fits(wanted) == wanted.fits(length) == "yes"
        ):
            return True
    return False


def _time_caution(node: Node) -> str | None:
    if node.attrs.get("value") is not None and _length(node) is None:
        return "Check the deadline. The time filter cannot resolve this interval."
    warning = node.attrs.get("caution")
    return str(warning) if warning else None


def _quote(graph: ContractGraph, span: Span, clause: str | None = None) -> Quote:
    return Quote(graph.quote(span), span, clause)


def _clause_label(graph: ContractGraph, node_id: str) -> str | None:
    return citation(graph, graph.clause_of(node_id))


def _quotes(graph: ContractGraph, edges: list[Edge]) -> tuple[Quote, ...]:
    # A condition has no clause of its own: it sits in its duty's clause.
    return tuple(
        _quote(
            graph,
            graph.node(e.target).spans[0],
            _clause_label(graph, e.target) or _clause_label(graph, e.source),
        )
        for e in edges
    )


def _names(graph: ContractGraph, duty_id: str) -> tuple[str, ...]:
    return tuple(n.label for n in graph.targets(duty_id, "bound"))


def describe(
    graph: ContractGraph,
    duty_id: str,
    *,
    consequences: bool = True,
    confirm: Confirm | None = None,
) -> Match:
    """Everything the graph knows about one duty."""
    return _match(graph, graph.node(duty_id), consequences, (), confirm=confirm)


def _match(
    graph: ContractGraph,
    duty: Node,
    breach: bool,
    notes: tuple[str, ...],
    look: Look | None = None,
    confirm: Confirm | None = None,
) -> Match:
    clause = graph.clause_of(duty.id)
    first = graph.into(clause.id, "overrides") if clause else []
    bound = graph.out(duty.id, "bound")
    due = graph.out(duty.id, "due")
    cautions = (_time_caution(graph.node(edge.target)) for edge in due)
    notes = (*notes, *dict.fromkeys(note for note in cautions if note))
    used = [e.confidence for e in due] + [max((e.confidence for e in bound), default=1.0)]
    remedies = [_consequence(graph, e) for e in graph.out(duty.id, "on_breach")] if breach else []
    look = look or Look(graph)
    if breach:
        remedies = _with_next_sentence(graph, duty, remedies, look)
        remedies = _with_named(graph, duty, remedies)
    if confirm and breach:
        remedies = _read_by_model(graph, duty, remedies, look, confirm)
    if breach:
        remedies = _with_any_breach(graph, duty, remedies)
    order = {"duty": 0, "clause": 1, "agreement": 2}
    remedies.sort(key=lambda c: (order.get(c.scope, 3), -c.confidence))
    lost = breach and not any(c.stated and c.scope != "agreement" for c in remedies)
    shown = [c.quote.span for c in remedies]
    places = look.after_failure(duty) if lost else []
    places = [p for p in places if not any(p[0].overlaps(s) for s in shown)]
    return Match(
        duty=duty.id,
        kind=str(duty.attrs["kind"]),
        who=_names(graph, duty.id),
        quote=_quote(graph, duty.spans[0], citation(graph, clause)),
        deadlines=_quotes(graph, due),
        amounts=_quotes(graph, graph.out(duty.id, "amount")),
        conditions=_quotes(graph, graph.out(duty.id, "if")),
        exceptions=_quotes(graph, graph.out(duty.id, "unless")),
        gives_way_to=tuple(
            _quote(graph, graph.node(e.source).spans[0], citation(graph, graph.node(e.source)))
            for e in first
        ),
        consequences=tuple(remedies),
        confidence=round(min([duty.confidence, *used]), 3),
        notes=notes,
        look_at=tuple(_quote(graph, span, label) for span, label in places),
    )


def _with_next_sentence(
    graph: ContractGraph, duty: Node, remedies: list[Consequence], look: Look
) -> list[Consequence]:
    """Add what the next sentence says of a failure: "Failure to do so will ..."."""
    found = look.next_says(duty)
    if found is None:
        return remedies
    span, label = found
    same = [c for c in remedies if c.quote.span.overlaps(span)]
    if same:
        return [replace(c, rule=NEXT_SENTENCE, certain=True) if c in same else c for c in remedies]
    quote = _quote(graph, span, label)
    fact = Consequence("", "duty", (), (), (), quote, (quote,), NEXT_SENTENCE, 0.8)
    return [*remedies, fact]


def _with_named(graph: ContractGraph, duty: Node, remedies: list[Consequence]) -> list[Consequence]:
    """Add the clauses that tell of a failure of this very duty.

    Contracts hold many sums, and words such as "if payment is not made" rarely say which one,
    so a clause about money unpaid is only offered to check.
    """
    out = list(remedies)
    doc = duty.spans[0].doc
    home = f"doc:{doc}"
    for data in graph.node(home).attrs.get("named_remedies", ()) if home in graph else ():
        if duty.id not in data["duties"]:
            continue
        span, trigger = Span(doc, *data["place"]), Span(doc, *data["trigger"])
        same = _same_remedy(out, span, trigger)
        rule = MAYBE_NAMES_DUTY if data["how"] == "unpaid" else NAMES_DUTY
        for i in same:
            if rule == NAMES_DUTY and not out[i].stated:
                out[i] = replace(out[i], rule=rule, certain=True)
        if not same:
            label = _innermost(graph, trigger)
            quote, why = _quote(graph, span, label), _quote(graph, trigger, label)
            score = float(data["score"])
            out.append(Consequence("", "duty", (), (), (), quote, (why,), rule, score))
    return out


def _same_remedy(known: list[Consequence], span: Span, trigger: Span) -> list[int]:
    """Return which known remedies come from the same words."""
    return [
        i for i, c in enumerate(known)
        if c.quote.span.overlaps(span)
        and (c.quote.span.overlaps(trigger) or any(q.span.overlaps(trigger) for q in c.why))
    ]  # fmt: skip


def _with_any_breach(
    graph: ContractGraph, duty: Node, remedies: list[Consequence]
) -> list[Consequence]:
    """Add the clauses that cover any breach by the party who owes this duty.

    A model is not asked about these: it reads one pair of passages at a time, and turns
    most of them down because the remedy does not name the duty.
    """
    own = duty.spans[0]
    place = duty.attrs.get("action")
    said = graph.quote(own)
    act = graph.documents[own.doc][place[0] : place[1]] if place else said
    bearers = [e.target for e in graph.out(duty.id, "bound")]
    out = list(remedies)
    home = f"doc:{own.doc}"
    for data in graph.node(home).attrs.get("remedies", ()) if home in graph else ():
        remedy = from_data(data)
        covers = remedy.covers((own.start, own.end), str(duty.attrs["kind"]), bearers, said, act)
        if covers is False:
            continue
        span = Span(own.doc, remedy.start, remedy.end)
        trigger = Span(own.doc, *remedy.trigger)
        rule = LATE_PAYMENT if remedy.late else ANY_BREACH if covers else MAYBE_ANY_BREACH
        same = _same_remedy(out, span, trigger)
        for i in same:
            if covers and not out[i].stated:
                out[i] = replace(out[i], rule=rule, certain=True, confirmed=None)
        if not same:
            label = _innermost(graph, trigger)
            scope = "duty" if remedy.late else "clause" if remedy.within else "agreement"
            out.append(
                Consequence(
                    "", scope, (), (), (),
                    _quote(graph, span, label), (_quote(graph, trigger, label),), rule,
                    0.7 if covers else 0.4, bool(covers),
                )
            )  # fmt: skip
    return out


def _innermost(graph: ContractGraph, span: Span) -> str | None:
    """Return the label of the smallest clause around a passage."""
    around = [n for n in graph.nodes("clause") if n.spans and n.spans[0].contains(span)]
    best = min(around, key=lambda n: n.spans[0].end - n.spans[0].start, default=None)
    return citation(graph, best)


def _confirmed(
    graph: ContractGraph, duty: Node, item: Consequence, confirm: Confirm
) -> Consequence:
    link = BreachLink(excerpt(graph, duty.spans[0]), excerpt(graph, item.quote.span), item.rule)
    return replace(item, confirmed=confirm(link))


def _read_by_model(
    graph: ContractGraph, duty: Node, remedies: list[Consequence], look: Look, confirm: Confirm
) -> list[Consequence]:
    """Have a model read each link the rules made, and each passage that may be a remedy.

    The rules miss most remedies, so a passage counts as one when the model says so.
    """
    out = [_confirmed(graph, duty, c, confirm) for c in remedies]
    # A model that was asked and did not say leaves a likely link in doubt.
    out = [
        replace(c, rule=MAYBE_NAMES_DUTY) if c.rule == NAMES_DUTY and c.confirmed is None else c
        for c in out
    ]
    for span, label in look.after_failure(duty, _READ):
        if any(c.quote.span.overlaps(span) for c in out):
            continue
        quote = _quote(graph, span, label)
        passage = Consequence("", "duty", (), (), (), quote, (quote,), PASSAGE, 0.5, False)
        passage = _confirmed(graph, duty, passage, confirm)
        if passage.stated:
            out.append(passage)
    return out


def _consequence(graph: ContractGraph, edge: Edge) -> Consequence:
    remedy = graph.node(edge.target)
    clause = _clause_label(graph, remedy.id)
    caps = graph.into(remedy.id, "limits")
    return Consequence(
        duty=remedy.id,
        scope=str(edge.attrs["scope"]),
        who=_names(graph, remedy.id),
        amounts=_quotes(graph, graph.out(remedy.id, "amount")),
        limits=tuple(
            _quote(graph, graph.node(e.source).spans[0], _clause_label(graph, e.source))
            for e in caps
        ),
        quote=_quote(graph, remedy.spans[0], clause),
        why=tuple(_quote(graph, s, clause) for s in edge.evidence),
        rule=edge.rule,
        confidence=edge.confidence,
        certain=bool(edge.attrs.get("certain", True)),
    )


# "We'll pay it within 14 days": what "it" is stands in the duty before.
_POINTS_AT_IT: Final = re.compile(
    r"^\W*+(?:\S+\s+){1,5}?(?:pay|send|return|deliver|keep|give|complete|do|sign|repay|provide)\s+"
    r"(?:it|them)\b|\b(?:any|some|all|part|none)\s+of\s+(?:it|them)\b",
    re.I,
)


class _Index:
    """How well each duty's words cover a topic."""

    def __init__(self, graph: ContractGraph) -> None:
        # Headings, conditions and the terms used in a list often repeat. Keep
        # the stems only for this search. ContractGraph can change between calls.
        stems = lru_cache(maxsize=128)(content)
        self.words: dict[str, dict[str, float]] = {}
        before: Node | None = None
        for duty in graph.nodes("duty"):
            text = graph.quote(duty.spans[0])
            words = dict.fromkeys(stems(text), 1.0)
            for part in graph.targets(duty.id, "if"):  # it may stand above a list of duties
                words |= dict.fromkeys(stems(part.label), 1.0)
            if before is not None and _POINTS_AT_IT.search(text):
                for word in self.words[before.id]:
                    words.setdefault(word, 0.6)
            before = duty
            clause: Node | None = graph.clause_of(duty.id)
            depth = 0
            while clause is not None and depth < 4:
                for word in stems(str(clause.attrs.get("heading", ""))):
                    words.setdefault(word, 0.7)
                clause, depth = graph.clause_of(clause.id), depth + 1
            for term in graph.targets(duty.id, "uses"):
                if not graph.out(term.id, "names"):
                    for word in stems(graph.quote(term.spans[0])[:400]):
                        words.setdefault(word, 0.6)
            self.words[duty.id] = words
        self.total = len(self.words)
        self.counts: dict[str, int] = {}
        for words in self.words.values():
            for word in words:
                self.counts[word] = self.counts.get(word, 0) + 1

    def weight(self, word: str) -> float:
        # A word that no duty uses still counts: it is what the contract may not cover.
        forms = {word, *NEAR.get(word, ())}
        seen = max((self.counts.get(f, 0) for f in forms), default=0)
        return log(1 + self.total / (seen + 0.5))

    def score(self, duty_id: str, topic: frozenset[str]) -> float:
        return self.cover(self.words[duty_id], topic)

    def cover(self, words: Mapping[str, float], topic: frozenset[str]) -> float:
        """How much of a topic some words cover."""
        got = total = 0.0
        for word in topic:
            weight = self.weight(word)
            if word == "pay" and len(topic) > 1:
                weight /= 2  # what is paid for says more than that something is paid
            total += weight
            near = max((0.75 * words.get(f, 0.0) for f in NEAR.get(word, ())), default=0.0)
            got += weight * max(words.get(word, 0.0), near)
        return got / total if total else 0.0


# -- plain questions -------------------------------------------------------------

_LIMIT: Final = re.compile(
    r"\b(?:(?:time\s+)?limits?\s+of|within|inside(?:\s+of)?|before\s+the\s+end\s+of"
    r"|(?:in\s+)?(?:not?\s+(?:more|greater|longer|later)\s+than|not\s+in\s+excess\s+of"
    r"|up\s+to|at\s+most)"
    r"|(?<!no\s)(?<!not\s)(?P<strict>(?:in\s+)?(?:under|(?:less|fewer)\s+than))"
    r"|in|(?P<by>by))\s+"
    r"(?:(?:about|around|the|a|an)\s+(?=first|next|\d|\w+\s+(?:\w+\s+)?(?:hour|day|week|month)))?"
    r"(?:(?:first|next)\s+)?",
    re.I,
)
_STRICT_AHEAD: Final = r"(?:(?:more|greater|longer|earlier|sooner)\s+than|in\s+excess\s+of)"
_AHEAD: Final = re.compile(
    r"\b(?:at\s+least|not\s+under|not?\s+(?:less|fewer|later)\s+than"
    rf"|(?<!no\s)(?<!not\s)(?P<more>{_STRICT_AHEAD}))\s+",
    re.I,
)
_ONE_UNIT: Final = re.compile(rf"({TIME_UNIT})\b", re.I)
_PRIOR: Final = r"(?:before|prior(?:\s+to)?|in\s+advance\s+of|preceding)\b"
_BEFORE_EVENT: Final = re.compile(
    rf"['\u2019]?\s+(?:(?:immediately\s+)?{_PRIOR}|(?=(?:written\s+)?notice\b))",
    re.I,
)
_NOTICE_AFTER: Final = re.compile(
    r"['\u2019]?\s+(?:prior\s+)?(?:written\s+)?notice\s+(?:immediately\s+)?(?:after|following|from)\b",
    re.I,
)
_CLEAR: Final = re.compile(r"\bclear\b", re.I)
# A time limit that is there but could not be read, or that runs the other way.
_COMPARISON: Final = (
    r"\b(?:within|between|after|over|under|up\s+to|at\s+(?:least|most)"
    rf"|(?:not?\s+)?(?:{_STRICT_AHEAD}|(?:less|fewer|later)\s+than))\s+"
)
_ODD_LIMIT: Final = re.compile(
    rf"{_COMPARISON}(?:\S+\s+){{1,7}}?(?:{TIME_UNIT})s?\b"
    r"(?!['\u2019](?!\s+(?:prior|written|notice)\b)|\s+(?:late|overdue)\b)",
    re.I,
)
_RELATIVE: Final = rf"(?:{_PRIOR}|(?:after|following|from)\b)"
_BARE_LIMIT: Final = re.compile(
    rf"(?<!\S)\S+\s+(?:\(\d+\)\s+)?(?:(?:business|calendar|clear|working)\s+)?"
    rf"(?:{TIME_UNIT})s?\s+(?:or\s+(?:more|less|fewer)\s+)?{_RELATIVE}",
    re.I,
)
# Two limits can share a unit ("at least 7 and at most 10 days") or each name one.
_SEVERAL_LIMITS: Final = re.compile(
    rf"{_COMPARISON}(?:\S+\s+){{1,4}}(?:and|or|but)\s+{_COMPARISON}"
    rf"(?:\S+\s+){{1,4}}(?:{TIME_UNIT})s?\b"
    rf"|\b(?:{TIME_UNIT})s?\s*+(?:(?:(?:{_RELATIVE}|of\b)[^.;!?]{{0,60}}?)?,?\s*"
    r"\b(?:and|or|nor|but|plus|to|through)\s+|[-\u2013\u2014]\s*)"
    rf"(?:{_RELATIVE}|on\b|(?:\S+\s+){{1,6}}?(?:{TIME_UNIT})s?\b)",
    re.I,
)
_BREACH: Final = re.compile(
    r"""\b(?:what\s+(?:happens|if|does\s+it\s+cost|can\s+\w+\s+do\s+if|is\s+the\s+penalty)
      | if\s+(?:\w+\s+){0,6}?(?:not|\w+n['\u2019]t|fails?|late
            |misse?s?|slips?|breach\w*|lapses?|leaks?)
      | (?:what|anything)\s+follows | penalt\w+ | consequences?
      | (?:is|are|we['\u2019]?re|be)\s+late
      | cost\s+(?:us|them|it|\w+)\b
      | late\b | on\s+time | on\s+the\s+hook\s+if | could\s+we\s+lose | money\s+back )""",
    re.I | re.X,
)
_FAILS_IN: Final = re.compile(
    r"^\W*what\b[^?]*?\b(?:if|when)\b[^?]*?(?:\bfail|\bnot\b|n['\u2019]t\b|\bmiss|\brefuse)[^?]*?"
    r"\b(?:within|in|before|after|by)\b",
    re.I,
)
_CAP_ASK: Final = re.compile(
    r"\b(?:(?:the\s+)?most\s+(?:\w+\s+){1,9}?(?:pay|owe|claim|cost|liable)|(?:cap|ceiling|maximum|upper\s+limit|limit)\s+on"
    r"|(?:maximum|capped)\s+(?:liability|exposure)|liability\s+(?:cap|limit)|capped)\b",
    re.I,
)
# The second half of "What must X do, and what happens if it doesn't?"
_AND_IF_NOT: Final = re.compile(
    r"(?<!\s)(?:\s*+,)?\s++and\s+(?:what|how\s+much|is\s+there|are\s+there)\b(?=[^?]*?(?:\bfail|\bnot\b"
    r"|n['\u2019]t\b|\bmiss|\blate\b|\boverdue\b|penalt|consequence|\bfollows\b))[^?]*\??\s*$",
    re.I,
)
_WHEN: Final = re.compile(
    r"^\W*(?:(?:by|until)\s+when|when|how\s+(?:soon|quickly|fast|long))\b", re.I
)
_CAN: Final = re.compile(r"^\s*(?:can|may|could|is\s+\w+\s+allowed|are\s+\w+\s+allowed)\b", re.I)
_MUST_ASK: Final = re.compile(
    r"\b(?:must|has\s+to|have\s+to|needs?\s+to|required\s+to|obliged|on\s+the\s+hook\s+to|shall|owes?)\b",
    re.I,
)
# "What must X pay" is about X, so another party's duty is no answer to it.
_MUST_DO: Final = re.compile(r"\bwhat\s+(?:must|shall)\b", re.I)
_HELPS: Final = (
    r"(?:must|shall|should|would|could|has|have|did|is|are|does|do|can|may|will|need"
    r"|(?:does|do|did|is|are|ca|wo|must|should|would|could|has|have|need)n['\u2019]t|cannot)"
)
_ACTS: Final = (
    rf"(?:{_HELPS}|needs?|fails?|owes?|gets?|goes|ships?|pays?|delivers?|misses|breach(?:es|ed)"
    r"|defaults?)"
)
_TASKS: Final = r"(?:obligations?|dut(?:y|ies)|responsibilit(?:y|ies))"
_RIGHTS: Final = r"(?:rights?|permissions?)"
_OWN: Final = rf"(?:\w+\s+)?(?:{_TASKS}|{_RIGHTS}|deadlines?)"
# The asker or the party named is on the receiving side.
_IS_OWED: Final = re.compile(
    r"\bow(?:e|es|ed)\b|\b(?:gets?|receives?|expect|claim|entitled)\b|\b(?:for|to)\s+us\b"
    r"|\bbe\s+(?:paid|given|told|sent|notified|informed|reimbursed|refunded|credited|protected"
    r"|indemnified|compensated)\b|\bprotect",
    re.I,
)
_NOT_DO: Final = re.compile(
    r"^\W*(?:what|which)\b[^?]*?\b(?:(?:must|shall|may|can|should|is|are)\s+(?:\S+\s+){0,6}?not\b"
    r"|(?:must|ca|should|is|are)n['\u2019]t\b|cannot\b|prohibited|forbidden|barred)",
    re.I,
)
_NOT_REQUIRED: Final = re.compile(
    r"^\W*(?:what|which|who)\b[^?]*?\b(?:need\s+(?:\S+\s+){0,6}?not\b"
    r"|needn['\u2019]t\b|(?:not\s+|(?:is|are|does|do)n['\u2019]t\s+(?:\S+\s+){0,6}?)"
    r"(?:(?:be\s+)?(?:required|obliged|obligated)|(?:need|have)\s+to)\b)",
    re.I,
)
_MAY_DO: Final = re.compile(
    r"^\W*(?:what|which)\s+(?:\w+\s+){0,2}?(?:(?:may|can|could)\b"
    r"|(?:is|are)\s+(?:\S+\s+){1,6}?(?:allowed|permitted|entitled|free)\b)",
    re.I,
)
_LIST: Final = re.compile(r"^\W*(?:what|which|list|show|give)\b", re.I)
_REQUIRED: Final = re.compile(
    r"^\W*(?:what|which|who)\b[^?]*?\b(?:must|shall|obliged|required|needs?\s+to)\b"
    r"|^\W*(?:what|which)\s+(?:does|do)\b[^?]*?\bhave\s+to\b",
    re.I,
)
_OBLIGATIONS: Final = re.compile(
    rf"(?<!import )(?<!export )(?<!customs )(?<!stamp )(?<!excise )\b{_TASKS}\b", re.I
)
_PERMISSIONS: Final = re.compile(r"\b(?:rights|permissions)\b", re.I)
_BANS: Final = re.compile(r"\b(?:prohibited|barred|forbidden|permitted|doing)\b", re.I)
_ALLOWED: Final = re.compile(r"\b(?:permitted|entitled|free)(?=\s+to\b)", re.I)
_ANY_BREACH: Final = frozenset(content("breach breaches breached fail fails failed default"))
_ROLE_ASKED: Final = re.compile(
    rf"\b{_HELPS}\s+(?:the|an?)\s+((?-i:[a-z])\w+(?:er|or|[^f]ee|lord|ant|ist|ian))\s+"
    r"(?!be\b|have\b|been\b|of\b)[a-z]",
    re.I,
)
_QUESTION_WORDS: Final = frozenset(
    content(
        """happen happens penalty penalties consequence cost costs late list everything anything
        something thing much many long soon fast quickly get got need needs want have give done
        say says state stated answer allowed required obliged must able ever could still actually
        deadline within inside hook question find show us our ours them today morning tomorrow year
        go goes going let know kind sort turn turns come comes put puts call called involved
        case else possible really never ever just anyone goes think look looks extra now well
        break break deal side sort works out poor back up down off this next runs run due owe owes
        pick picks isn doesn don won didn hasn haven aren wasn couldn shouldn wouldn re ve ll
        let's what's who's or less stated company firm business somebody someone people"""
    )
)
_CAPITALS: Final = re.compile(
    r"(?<![.?!]\s)(?<!^)\b[A-Z][\w&'-]*(?:\s+(?:of\s+|and\s+)?[A-Z][\w&'-]*)*"
)


def ask(
    graph: ContractGraph,
    question: str,
    *,
    asked_by: str | None = None,
    confirm: Confirm | None = None,
) -> Answer:
    """Answer a plain question. ``asked_by`` is the party id that "we" stands for.

    ``confirm`` reads each remedy that may follow from a breach. See ``by_asking``.
    """
    _check_party(graph, asked_by)
    names = _party_names(graph)
    query = _read_question(question, names, asked_by)
    stranger = _stranger(graph, read_clause(question)[1], names)
    if stranger:
        reason = f'"{stranger}" was not found in this contract. It may use another name.'
        if query.ambiguous_party:
            return Answer(query, reason=reason)
        scope = Scope(graph, query.clause, query.passages)
        return Answer(
            query,
            (),
            reason=reason,
            look_at=(places := _places(graph, query, scope)),
            closest=_closest(graph, query, places, scope),
        )
    if query.ambiguous_party:
        return find(graph, query)
    if unused := _unused_limit(_question_part(question), query):
        return Answer(
            query, (), reason=f'The time limit "{unused}" could not be used to search the contract.'
        )
    if query.caps:
        return find(graph, query)
    if (
        not query.topic
        and not (query.within or query.ahead)
        and not query.clause
        and not query.party
    ):
        return Answer(
            query, (), reason="The question names no party, time limit or topic to look for."
        )
    if (
        not query.topic
        and not (query.within or query.ahead)
        and not query.clause
        and query.kinds == ALL_KINDS
        and not _MUST_ASK.search(question)
    ):
        return Answer(query, (), reason="The question could not be matched to anything specific.")
    answer = find(graph, query, confirm=confirm)
    if answer.matches and _WHEN.search(question) and _MUST_ASK.search(question):
        dated = tuple(m for m in answer.matches if m.deadlines and BY_ITS_WORDS not in m.notes)
        answer = replace(answer, matches=dated or answer.matches)
    direct = [m for m in answer.matches if BY_ITS_WORDS not in m.notes]
    if not direct and query.party and query.topic and not _MUST_DO.search(question):
        # The party may be the other side of the duty: "What do we owe the Supplier?"
        wider = find(graph, replace(query, party=None), confirm=confirm)
        owed = tuple(
            m
            for m in wider.matches
            if _IS_OWED.search(question)
            or any(e.target == query.party for e in graph.out(m.duty, "owed_to"))
        )
        name = graph.node(query.party).label
        if owed:
            return replace(
                wider,
                matches=tuple(
                    replace(m, notes=(*m.notes, f"This binds {_and(m.who)}, not {name}."))
                    for m in owed
                ),
            )
        if any(m.who for m in wider.matches) and not answer.unnamed and not answer.matches:
            others = _and(sorted({w for m in wider.matches for w in m.who}))
            return replace(answer, reason=f"This was not found for {name}, only for {others}.")
    return answer


def _and(names: Iterable[str]) -> str:
    return " and ".join(names) or "nobody by name"


def read_question(graph: ContractGraph, question: str, *, asked_by: str | None = None) -> Query:
    """How ``ask`` understands a question."""
    return _read_question(question, _party_names(graph), asked_by)


def _read_question(question: str, names: Mapping[str, str | None], asked_by: str | None) -> Query:
    question = " ".join(question.split())
    asked = _question_part(question)
    ahead, rest = _time_ahead(asked)
    limit, strict, rest = (None, False, rest) if ahead else _time_limit(asked)
    rest = question.removesuffix(asked) + rest
    party, ambiguous = _actor(question, names)
    if (
        not party
        and not ambiguous
        and re.search(rf"\b(?:we|I)\b|\b(?:our|my)\s+{_OWN}\b", question)
    ):
        party = asked_by
    clause, rest = read_clause(rest)
    if clause:
        rest = re.sub(r"^\s*(?:under|in|from|per)\s*,?\s*(?=what|which|who)", "", rest, flags=re.I)
    breach = bool(_BREACH.search(question))
    if breach and limit and _FAILS_IN.search(question):
        limit = None  # "if it does not pay within 60 days" says what fails, not what to find
    second = _AND_IF_NOT.search(rest)
    if second and _MUST_ASK.search(rest[: second.start()]):
        breach = True
        rest = rest[: second.start()]
    caps = bool(_CAP_ASK.search(question))
    if caps:
        if not party and not ambiguous:
            party, ambiguous = _mentioned(question, names)
        return Query(party=party, ambiguous_party=ambiguous, clause=clause, caps=True)
    kinds = _MUST if limit and not _CAN.search(question) else ALL_KINDS
    if not breach or second:
        kinds, rest = _requested(rest, kinds)
    if party:
        rest = re.sub(r"\bdeadlines?\b", " ", rest, flags=re.I)
    party_words = content(" ".join(names))
    plain = re.sub(r"\b(\w+)n['\u2019]t\b|(?<=\w)['\u2019](?:s|re|ve|ll|d|m)\b", " ", rest)
    topic = content(plain, party_words | _QUESTION_WORDS | (_ANY_BREACH if breach else set()))
    return Query(
        party=party,
        ambiguous_party=ambiguous,
        kinds=kinds,
        within=limit,
        strict_within=bool(limit and strict),
        ahead=ahead,
        topic=frozenset(topic),
        clause=clause,
        consequences=breach,
    )


def _requested(rest: str, default: frozenset[str]) -> tuple[frozenset[str], str]:
    """Read a request for a list, preserving the subject of the duties.

    A yes/no question like "Can I sell?" can also be answered by a prohibition.
    "What can I do if ...?" can need the other party's duty as well as my rights.
    """
    if _NOT_REQUIRED.search(rest):
        return _NEED_NOT, re.sub(r"\bobligated\b", " ", rest, flags=re.I)
    if _NOT_DO.search(rest):
        return _MUST_NOT, _BANS.sub(" ", rest)
    if _LIST.search(rest) and _OBLIGATIONS.search(rest) and _PERMISSIONS.search(rest):
        return _MUST | _MAY, _OBLIGATIONS.sub(" ", _PERMISSIONS.sub(" ", rest))
    if _REQUIRED.search(rest) or (_LIST.search(rest) and _OBLIGATIONS.search(rest)):
        return _MUST, _OBLIGATIONS.sub(" ", rest)
    if not re.search(r"\bif\b", rest, re.I) and (
        _MAY_DO.search(rest) or (_LIST.search(rest) and _PERMISSIONS.search(rest))
    ):
        return _MAY, _ALLOWED.sub(" ", _PERMISSIONS.sub(" ", rest))
    return default, rest


def _party_names(graph: ContractGraph) -> dict[str, str | None]:
    """Each way to name a party, with its id or None for a shared name."""
    seen: dict[str, set[str]] = {}
    for party in graph.nodes("party"):
        words = re.sub(r"^the\s+", "", party.label, flags=re.I).split()
        starts = [
            " ".join(words[:n])
            for n in range(1, len(words) + 1)
            if n > 1 or words[0].lower().strip(" ,.") not in STOP
        ]
        for name in (*starts, *party.attrs.get("aliases", ())):
            key = re.sub(r"^the\s+", "", name.lower().strip(" ,."))
            seen.setdefault(key, set()).add(party.id)
    return {n: next(iter(ids)) if len(ids) == 1 else None for n, ids in seen.items() if len(n) > 1}


def _names_pattern(names: Mapping[str, str | None]) -> str:
    """Try a full name before any of its shorter forms."""
    if not names:
        return ""
    choices = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    # When the possessive in "are Halden One's duties" rules out a verb pattern,
    # do not retry it against the shorter shared name "Halden".
    return rf"(?>{choices})"


def _actor(question: str, names: Mapping[str, str | None]) -> tuple[str | None, str | None]:
    """Return the party whose duties are asked about or the name to clarify."""
    known = _names_pattern(names)
    if not known:
        return None, None
    found = [
        match
        for pattern in (
            rf"\b{_HELPS}\s+(?:the\s+)?({known})(?!['\u2019]s)\b",
            rf"\b({known})\s+(?:ever\s+|also\s+)?{_ACTS}\b",
            rf"\b({known})(?:['\u2019]s?)?\s+{_OWN}\b",
            rf"\b{_OWN}\s+of\s+(?:the\s+)?({known})\b",
        )
        if (match := re.search(pattern, question, re.I))
    ]
    if found:  # who comes first acts: "if the Buyer does not pay the Seller"
        name = min(found, key=lambda m: m.start(1))[1]
        party = names.get(name.lower())
        return party, name if party is None else None
    owed = re.search(rf"\bowed?\s+(?:to\s+)?(?:the\s+)?({known})\b", question, re.I)
    if owed and names.get(owed[1].lower()) is None:
        return None, owed[1]
    others = set(names.values()) - {None, names[owed[1].lower()]} if owed else set()
    return (others.pop() if len(others) == 1 else None), None


def _question_part(question: str) -> str:
    """Leave out an earlier sentence that gives a time as background to the question."""
    return re.split(
        r"(?<=[.!?])\s+(?=(?:what|who|which|how|when|must|can|may|do|does|is|are)\b)",
        question,
        flags=re.I,
    )[-1]


def _unused_limit(question: str, query: Query) -> str | None:
    """Return a time qualification that would otherwise be lost in a broader search."""
    if query.within or query.ahead or _FAILS_IN.search(question):
        extra = _SEVERAL_LIMITS.search(question)
        return extra[0] if extra else None
    if odd := _ODD_LIMIT.search(question):
        return odd[0]
    # "7 days before delivery" asks for a particular day. Neither a minimum
    # notice nor a maximum delay can express that requirement.
    if query.consequences and not _AND_IF_NOT.search(question):
        return None
    bare = _BARE_LIMIT.search(question)
    return bare[0] if bare else None


def _time_ahead(question: str) -> tuple[Length | None, str]:
    """Return how long before something a question asks about, and the question without it."""
    for lead in _AHEAD.finditer(question):
        found = read_length(question, at=lead.end())
        if not found:
            continue
        length, (start, end) = found
        # A later "before" in the sentence may describe a different event.
        connector = _BEFORE_EVENT.match(question, end)
        if not connector or _NOTICE_AFTER.match(question, end):
            continue
        extra = int(bool(lead["more"])) + int(bool(_CLEAR.search(question, start, end)))
        ahead = _shift_days(length, extra) if extra else length
        if ahead is None:
            return None, question
        return ahead, f"{question[: lead.start()]} {question[connector.end() :]}"
    return None, question


def _time_limit(question: str) -> tuple[Length | None, bool, str]:
    """Return the time limit, whether equality is excluded and the remaining words."""
    asks_for_duty = _MUST_ASK.search(question)
    for lead in _LIMIT.finditer(question):
        if lead["by"] and not asks_for_duty:
            # "What if we overstay by a week?" measures the delay itself.
            continue
        found = read_length(question, at=lead.end())
        if found:
            length, (start, end) = found
            if _BEFORE_EVENT.match(question, end):
                # A maximum gap before the event cannot bound a duty after it.
                return None, False, question
            strict = bool(lead["strict"])
            # Under 30 clear days excludes the 31st day after the event.
            if strict and _CLEAR.search(question, start, end):
                shifted = _shift_days(length, 1)
                if shifted is None:
                    return None, False, question
                length = shifted
            return length, strict, f"{question[: lead.start()]} {question[end:]}"
        one = _ONE_UNIT.match(question, lead.end())
        if one and lead[0].lower().split()[-1] in {"next", "first"}:
            if _BEFORE_EVENT.match(question, one.end()):
                return None, False, question
            unit, scale = UNITS[one[1].lower()]
            return (
                Length(scale, unit),
                bool(lead["strict"]),
                f"{question[: lead.start()]} {question[one.end() :]}",
            )
    return None, False, question


def _mentioned(question: str, names: Mapping[str, str | None]) -> tuple[str | None, str | None]:
    """Find the party named in a question about caps, even without a verb."""
    found = set()
    if names:
        for mention in re.finditer(rf"\b({_names_pattern(names)})\b", question, re.I):
            party = names.get(mention[1].lower())
            if party is None:
                return None, mention[1]
            found.add(party)
    return (found.pop() if len(found) == 1 else None), None


def _plain_marks(text: str) -> str:
    return text.translate({0x2019: "'", 0x2018: "'", 0x2010: "-", 0x2011: "-", 0x2013: "-"})


def _stranger(graph: ContractGraph, question: str, names: Mapping[str, str | None]) -> str | None:
    """Return a proper name in the question that appears nowhere in the contract."""
    text = _plain_marks(" ".join(" ".join(graph.documents.values()).split()).lower())
    names = {_plain_marks(n): i for n, i in names.items()}
    question = _plain_marks(question)
    for match in _CAPITALS.finditer(question):
        name = match[0].removesuffix("'s").rstrip("'-")
        lower = name.lower()
        if lower == "i" or lower.startswith("i'") or lower in names or lower in text:
            continue
        # "Client Data and Personal Data", "the Buyer's Safety Officer": each part is known.
        parts = [p for p in re.split(r"\s+and\s+|'s\s+|(?<=s)'\s+", lower) if p]
        if len(parts) > 1 and all(p in names or p in text for p in parts):
            continue
        if all(stem(w.lower()) in content(text) for w in name.split()) and " " not in name:
            continue
        return name
    role = _ROLE_ASKED.search(question)
    if role:
        said, known = stem(role[1]), content(text)
        near = set(NEAR.get(said, ())) - {said}
        named = re.search(rf"\b{re.escape(role[1])}s?\b", text, re.I)
        if (
            role[1].lower() not in names
            and said not in _QUESTION_WORDS
            and not named
            and not near & known
        ):
            return f"the {role[1]}"
    return None


# -- what a delay comes to -------------------------------------------------------


def _same_base(graph: ContractGraph, amount: Node) -> bool:
    """Check whether a single input can stand for both percentages in the printed formula."""
    rate, cap = amount.attrs.get("base"), amount.attrs.get("cap_base")
    if not rate or not cap or rate == cap:
        return True
    if not amount.spans:
        return False
    text = graph.documents[amount.spans[0].doc]

    def name(place: tuple[int, int]) -> str:
        return " ".join(text[slice(*place)].casefold().split()).removeprefix("the ")

    return name(rate) == name(cap)


def _charge(value: Decimal, periods: int, base: Decimal | None) -> Decimal:
    """Compute a product with room for every digit regardless of the caller's precision."""
    count = Decimal(periods)
    precision = len(value.as_tuple().digits) + len(count.as_tuple().digits)
    if base is not None:
        precision += len(base.as_tuple().digits)
    context = Context(prec=precision, Emax=MAX_EMAX, Emin=MIN_EMIN)
    context.traps[Inexact] = True
    total = context.multiply(value, count)
    return total if base is None else context.multiply(total, base).scaleb(-2, context)


def cost_of_delay(
    graph: ContractGraph, amount_id: str, units_late: int, base: Decimal | None = None
) -> Decimal | None:
    """Return what an amount comes to after a delay, or ``None`` if the text does not settle it.

    ``units_late`` counts the unit the contract uses ("for each day", "per week"). A
    percentage needs ``base``, the sum it is a percentage of, in the currency of
    any monetary rate or cap. Two different currencies or two different named
    bases require further information. No rounding, no compounding.
    """
    amount = graph.node(amount_id)
    attrs = amount.attrs
    if units_late < 0:
        raise ValueError("units_late must not be negative")
    try:
        value = Decimal(str(attrs["value"]))
        cap = Decimal(str(attrs["cap"])) if "cap" in attrs else None
    except (KeyError, DecimalException):
        return None
    kind, per, money = attrs.get("kind"), attrs.get("per"), attrs.get("currency")
    if (
        amount.kind != "amount"
        or not value.is_finite()
        or (cap is not None and not cap.is_finite())
    ):
        return None
    if kind not in {"fixed", "rate", "percent"} or (kind == "rate" and not per):
        return None
    if kind == "fixed" and not money:
        return None  # a sum in no known currency
    if units_late == 0:
        return Decimal(0)
    percentage = kind == "percent" or not money
    cap_unit = attrs.get("cap_unit")
    if cap is not None:
        if cap_unit not in {"currency", "percent"}:
            return None
        if money and (currency := attrs.get("cap_currency")) and currency != money:
            return None
        if percentage and cap_unit == "percent" and not _same_base(graph, amount):
            return None
    if percentage or (cap is not None and cap_unit == "percent"):
        if base is None:
            return None
        base = Decimal(base)
        if not base.is_finite():
            return None
    try:
        total = _charge(value, units_late if per else 1, base if percentage else None)
        if cap is None:
            return total
        if cap_unit == "percent":
            cap = _charge(cap, 1, base)
        return min(total, cap)
    except DecimalException:
        return None
