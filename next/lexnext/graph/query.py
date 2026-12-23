# SPDX-License-Identifier: MIT
"""Ask a contract graph for duties, with what follows if they are not performed.

``find`` takes an exact ``Query`` and returns every match: nothing about it is a
guess. ``ask`` turns a plain question into a ``Query`` first, says how it read the
question, and gives no answer when the contract does not seem to cover it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from math import log
from typing import Final, cast

from .facts import Unit
from .model import ContractGraph, Edge, Node, Span
from .timing import Length, read_length
from .topics import NEAR
from .words import content, stem

ALL_KINDS: Final = frozenset({"obligation", "prohibition", "permission", "right", "exemption"})
_MUST: Final = frozenset({"obligation"})
_TIME_LIMITS: Final = frozenset({"within", "by"})


@dataclass(frozen=True, slots=True)
class Query:
    """What to look for. Every field that is set narrows the search."""

    party: str | None = None
    """Id of the party who must, may or must not act."""
    kinds: frozenset[str] = ALL_KINDS
    within: Length | None = None
    """Only duties whose time limit is no longer than this."""
    topic: frozenset[str] = frozenset()
    """Stems of the words the duty should be about."""
    clause: str | None = None
    """Only duties in this clause, by label, and in the clauses under it."""
    caps: bool = False
    """Only limits on what a party can be made to pay."""
    consequences: bool = False
    """Also say what applies when each duty is not performed."""
    minimum_topic: float = 0.4
    """How much of the topic a duty must cover."""


@dataclass(frozen=True, slots=True)
class Quote:
    """A literal passage, and the clause that holds it."""

    text: str
    span: Span
    clause: str | None


@dataclass(frozen=True, slots=True)
class Consequence:
    """What applies when a duty is not performed."""

    duty: str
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


@dataclass(frozen=True, slots=True)
class Match:
    """One duty that answers the query."""

    duty: str
    kind: str
    who: tuple[str, ...]
    """Names of the parties bound. Empty when the contract does not say who."""
    quote: Quote
    deadlines: tuple[Quote, ...]
    amounts: tuple[Quote, ...]
    conditions: tuple[Quote, ...]
    exceptions: tuple[Quote, ...]
    gives_way_to: tuple[Quote, ...]
    """Clauses that say they come first."""
    consequences: tuple[Consequence, ...]
    confidence: float
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Answer:
    """Matches, how the question was read, and what could not be settled."""

    query: Query
    matches: tuple[Match, ...]
    unnamed: tuple[Match, ...] = ()
    """Duties that fit, but where the contract does not say who must act."""
    reason: str = ""
    """Why there is no answer."""
    check: tuple[Match, ...] = ()
    """Remedies the contract states for some failure, which could not be tied to one duty.

    Filled when consequences are asked for. A person should check whether they apply.
    """

    def __bool__(self) -> bool:
        return bool(self.matches)


# -- exact search --------------------------------------------------------------


def find(graph: ContractGraph, query: Query) -> Answer:
    """Every duty that fits the query, in the order of the contract."""
    index = _Index(graph)
    inside = _clause_family(graph, query.clause) if query.clause else None
    if query.clause and inside is None:
        return Answer(query, (), reason=f"There is no clause {query.clause} in this contract.")
    fits: list[_Fit] = []
    for duty in graph.nodes("duty"):
        if duty.attrs["kind"] not in query.kinds:
            continue
        if inside is not None:
            home = graph.clause_of(duty.id)
            if home is None or home.id not in inside:
                continue
        bound = {e.target for e in graph.out(duty.id, "bound")}
        if query.party and bound and query.party not in bound:
            continue
        if query.caps and not _is_cap(graph, duty):
            continue
        notes: tuple[str, ...] = ()
        if query.within:
            fit = _fits(graph, duty, query.within)
            if fit is None:
                continue
            notes = fit
        score = index.score(duty.id, query.topic) if query.topic else 1.0
        if score >= (query.minimum_topic if query.topic else 0):
            fits.append((score, duty, notes, bool(bound)))
    if query.topic and fits:
        best = max(f[0] for f in fits)
        fits = [f for f in fits if f[0] >= 0.8 * best]
        if query.consequences:
            fits = _causes(graph, fits, query)
    fits.sort(key=lambda f: (f[1].spans[0].doc, f[1].spans[0].start))
    named = [f for f in fits if f[3] or not query.party]
    unnamed = [f for f in fits if not f[3] and query.party]
    made = [_match(graph, d, query.consequences, n) for _, d, n, _ in named]
    loose = [_match(graph, d, query.consequences, n) for _, d, n, _ in unnamed]
    reason = "" if made else "Nothing in this contract matches."
    check = _unlinked(graph, [*made, *loose]) if query.consequences else ()
    return Answer(query, tuple(made), tuple(loose), reason, check)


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


def _causes(graph: ContractGraph, fits: list[_Fit], query: Query) -> list[_Fit]:
    """Swap a remedy for the duty whose breach triggers it.

    "What interest runs if we pay late?" matches the interest clause by its words,
    but it asks about the duty to pay.
    """
    out: dict[str, _Fit] = {}
    best = max(f[0] for f in fits)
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
        known = [c for c in causes if any(f[1].id == c.id for f in fits)]
        for cause in known or causes:
            bound = {e.target for e in graph.out(cause.id, "bound")}
            if not query.party or not bound or query.party in bound:
                out.setdefault(cause.id, (score, cause, (), bool(bound)))
        if not causes:
            out[duty.id] = (score, duty, notes, named)
    return list(out.values())


def _is_cap(graph: ContractGraph, duty: Node) -> bool:
    return duty.attrs["kind"] == "exemption" and any(
        n.attrs.get("kind") == "cap" for n in graph.targets(duty.id, "amount")
    )


def _clause_family(graph: ContractGraph, label: str) -> set[str] | None:
    wanted = re.sub(r"\s+", "", label).lower()
    found = [n.id for n in graph.nodes("clause") if re.sub(r"\s+", "", n.label).lower() == wanted]
    if not found:
        return None
    for item in found:
        found.extend(n.id for n in graph.targets(item, "contains") if n.kind == "clause")
    return set(found)


def _length(node: Node) -> Length | None:
    value, unit = node.attrs.get("value"), node.attrs.get("unit")
    return Length(float(value), cast("Unit", unit)) if value is not None and unit else None


def _fits(graph: ContractGraph, duty: Node, limit: Length) -> tuple[str, ...] | None:
    """Return notes about a fit, or ``None`` when no time limit of the duty is short enough."""
    for edge in graph.out(duty.id, "due"):
        node = graph.node(edge.target)
        relation = node.attrs.get("relation")
        length = _length(node)
        if relation not in _TIME_LIMITS or length is None:
            continue
        fit = length.fits(limit)
        if fit == "yes":
            return ()
        if fit == "depends":
            return (f"Whether {length} is within {limit} depends on the calendar.",)
    return None


def _quote(graph: ContractGraph, span: Span, clause: str | None = None) -> Quote:
    return Quote(graph.quote(span), span, clause)


def _clause_label(graph: ContractGraph, node_id: str) -> str | None:
    clause = graph.clause_of(node_id)
    return clause.label if clause else None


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


def describe(graph: ContractGraph, duty_id: str, *, consequences: bool = True) -> Match:
    """Everything the graph knows about one duty."""
    return _match(graph, graph.node(duty_id), consequences, ())


def _match(graph: ContractGraph, duty: Node, breach: bool, notes: tuple[str, ...]) -> Match:
    clause = graph.clause_of(duty.id)
    first = graph.into(clause.id, "overrides") if clause else []
    bound = graph.out(duty.id, "bound")
    due = graph.out(duty.id, "due")
    used = [e.confidence for e in due] + [max((e.confidence for e in bound), default=1.0)]
    remedies = [_consequence(graph, e) for e in graph.out(duty.id, "on_breach")] if breach else []
    order = {"duty": 0, "clause": 1, "agreement": 2}
    remedies.sort(key=lambda c: (order.get(c.scope, 3), -c.confidence))
    return Match(
        duty=duty.id,
        kind=str(duty.attrs["kind"]),
        who=_names(graph, duty.id),
        quote=_quote(graph, duty.spans[0], clause.label if clause else None),
        deadlines=_quotes(graph, due),
        amounts=_quotes(graph, graph.out(duty.id, "amount")),
        conditions=_quotes(graph, graph.out(duty.id, "if")),
        exceptions=_quotes(graph, graph.out(duty.id, "unless")),
        gives_way_to=tuple(
            _quote(graph, graph.node(e.source).spans[0], graph.node(e.source).label) for e in first
        ),
        consequences=tuple(remedies),
        confidence=round(min([duty.confidence, *used]), 3),
        notes=notes,
    )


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
    )


# "We'll pay it within 14 days": what "it" is stands in the duty before.
_POINTS_AT_IT: Final = re.compile(
    r"^\W*(?:\S+\s+){1,5}?(?:pay|send|return|deliver|keep|give|complete|do|sign|repay|provide)\s+"
    r"(?:it|them)\b|\b(?:any|some|all|part|none)\s+of\s+(?:it|them)\b",
    re.I,
)


class _Index:
    """How well each duty's words cover a topic."""

    def __init__(self, graph: ContractGraph) -> None:
        self.words: dict[str, dict[str, float]] = {}
        before: Node | None = None
        for duty in graph.nodes("duty"):
            words = dict.fromkeys(content(graph.quote(duty.spans[0])), 1.0)
            for part in graph.targets(duty.id, "if"):  # it may stand above a list of duties
                words |= dict.fromkeys(content(part.label), 1.0)
            if before is not None and _POINTS_AT_IT.search(graph.quote(duty.spans[0])):
                for word in self.words[before.id]:
                    words.setdefault(word, 0.6)
            before = duty
            clause: Node | None = graph.clause_of(duty.id)
            depth = 0
            while clause is not None and depth < 4:
                for word in content(str(clause.attrs.get("heading", ""))):
                    words.setdefault(word, 0.7)
                clause, depth = graph.clause_of(clause.id), depth + 1
            for term in graph.targets(duty.id, "uses"):
                if not graph.out(term.id, "names"):
                    for word in content(graph.quote(term.spans[0])[:400]):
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
        words = self.words[duty_id]
        got = total = 0.0
        for word in topic:
            weight = self.weight(word)
            total += weight
            near = max((0.75 * words.get(f, 0.0) for f in NEAR.get(word, ())), default=0.0)
            got += weight * max(words.get(word, 0.0), near)
        return got / total if total else 0.0


# -- plain questions -------------------------------------------------------------

_LIMIT: Final = re.compile(
    r"\b(?:(?:time\s+)?limits?\s+of|within|inside(?:\s+of)?|in\s+under|in\s+less\s+than|less\s+than|in\s+the\s+(?:first|next)"
    r"|in\s+the|in(?!\s+an?\s)|under|before\s+the\s+end\s+of)\s+(?=[\w-]+\s*(?:\w+\s+)?(?:hour|day|week|month|year))",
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
_CAP_ASK: Final = re.compile(
    r"\b(?:(?:the\s+)?most\s+(?:\w+\s+){1,9}?(?:pay|owe|claim|cost|liable)|(?:cap|ceiling|maximum|upper\s+limit|limit)\s+on"
    r"|(?:maximum|capped)\s+(?:liability|exposure)|liability\s+(?:cap|limit)|capped)\b",
    re.I,
)
# The second half of "What must X do, and what happens if it doesn't?"
_AND_IF_NOT: Final = re.compile(
    r"(?:\s*,)?\s+and\s+(?:what|how\s+much|is\s+there|are\s+there)\b(?=[^?]*?(?:\bfail|\bnot\b"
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
_ACTS: Final = (
    r"(?:must|shall|has|have|needs?|is|are|does|do|doesn['\u2019]t|can|can['\u2019]t|may|will|won['\u2019]t|fails?|owes?"
    r"|gets?|goes|ships?|pays?|delivers?|misses)"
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
_CLAUSE: Final = re.compile(
    r"\b(?:clause|section|paragraph|article)\s+(\d+(?:\.\d+)*(?:\([a-z0-9]+\))*|[IVXL]+)\b", re.I
)


def ask(graph: ContractGraph, question: str, *, asked_by: str | None = None) -> Answer:
    """Answer a plain question. ``asked_by`` is the party id that "we" stands for."""
    names = _party_names(graph)
    stranger = _stranger(graph, question, names)
    if stranger:
        query = Query()
        return Answer(query, (), reason=f"This contract does not mention {stranger}.")
    query = read_question(graph, question, asked_by=asked_by)
    if query.caps:
        return find(graph, query)
    if not query.topic and not query.within and not query.clause and not query.party:
        return Answer(
            query, (), reason="The question names no party, time limit or topic to look for."
        )
    if not query.topic and not query.within and not query.clause and not _MUST_ASK.search(question):
        return Answer(query, (), reason="The question could not be matched to anything specific.")
    answer = find(graph, query)
    if answer.matches and _WHEN.search(question) and _MUST_ASK.search(question):
        dated = tuple(m for m in answer.matches if m.deadlines)
        answer = replace(answer, matches=dated or answer.matches)
    if not answer.matches and query.party and query.topic and not _MUST_DO.search(question):
        # The party may be the other side of the duty: "What do we owe the Supplier?"
        wider = find(graph, replace(query, party=None))
        if wider.matches:
            return wider
    if not answer.matches and not answer.unnamed:
        return replace(answer, reason="Nothing in this contract seems to cover that.")
    return answer


def read_question(graph: ContractGraph, question: str, *, asked_by: str | None = None) -> Query:
    """How ``ask`` understands a question."""
    names = _party_names(graph)
    rest = question
    limit = None
    lead = _LIMIT.search(question)
    if lead and (found := read_length(question[lead.end() :])):
        limit = found[0]
        rest = question[: lead.start()] + " " + question[lead.end() + found[1][1] :]
    party = _actor(question, names) or (
        asked_by if asked_by and re.search(r"\b(?:we|I)\b", question) else None
    )
    clause = _CLAUSE.search(rest)
    if clause:
        rest = rest[: clause.start()] + rest[clause.end() :]
    breach = bool(_BREACH.search(question))
    second = _AND_IF_NOT.search(rest)
    if second and _MUST_ASK.search(rest[: second.start()]):
        breach = True
        rest = rest[: second.start()]
    caps = bool(_CAP_ASK.search(question))
    if caps:
        return Query(party=party or _mentioned(question, names), caps=True, consequences=False)
    kinds = _MUST if limit and not _CAN.search(question) else ALL_KINDS
    party_words = content(" ".join(names))
    plain = re.sub(r"\b(\w+)n['\u2019]t\b|(?<=\w)['\u2019](?:s|re|ve|ll|d|m)\b", " ", rest)
    topic = content(plain, party_words | _QUESTION_WORDS)
    return Query(
        party=party,
        kinds=kinds,
        within=limit,
        topic=frozenset(topic),
        clause=clause[1] if clause else None,
        consequences=breach,
    )


def _party_names(graph: ContractGraph) -> dict[str, str]:
    """Each way to name a party, with its id. Drops names that fit two parties."""
    seen: dict[str, set[str]] = {}
    for party in graph.nodes("party"):
        words = party.label.split()
        starts = [" ".join(words[:n]) for n in range(1, len(words) + 1)]
        for name in (*starts, *party.attrs.get("aliases", ())):
            seen.setdefault(name.lower().strip(" ,."), set()).add(party.id)
    return {n: next(iter(ids)) for n, ids in seen.items() if len(ids) == 1 and len(n) > 1}


def _actor(question: str, names: Mapping[str, str]) -> str | None:
    """Return the party whose duties are asked about, not one that is only mentioned."""
    known = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    if not known:
        return None
    for pattern in (
        rf"\b{_ACTS}\s+(?:the\s+)?({known})(?!['\u2019]s)\b",
        rf"\b({known})\s+(?:ever\s+|also\s+)?{_ACTS}\b",
    ):
        match = re.search(pattern, question, re.I)
        if match:
            return names[match[1].lower()]
    return None


def _mentioned(question: str, names: Mapping[str, str]) -> str | None:
    found = {i for n, i in names.items() if re.search(rf"\b{re.escape(n)}\b", question, re.I)}
    return found.pop() if len(found) == 1 else None


def _stranger(graph: ContractGraph, question: str, names: Mapping[str, str]) -> str | None:
    """Return a proper name in the question that appears nowhere in the contract."""
    text = " ".join(" ".join(graph.documents.values()).split()).lower()
    for match in _CAPITALS.finditer(question):
        name = match[0].removesuffix("'s").removesuffix("\u2019s")
        lower = name.lower()
        if lower == "i" or lower.startswith("i'") or lower in names or lower in text:
            continue
        if all(stem(w.lower()) in content(text) for w in name.split()) and " " not in name:
            continue
        return name
    return None


# -- what a delay comes to -------------------------------------------------------


def cost_of_delay(
    graph: ContractGraph, amount_id: str, units_late: int, base: Decimal | None = None
) -> Decimal | None:
    """Return what an amount comes to after a delay, or ``None`` if the text does not settle it.

    ``units_late`` counts the unit the contract uses ("for each day", "per week"). A
    percentage needs ``base``, the sum it is a percentage of. No rounding, no compounding.
    """
    attrs = graph.node(amount_id).attrs
    if units_late < 0:
        raise ValueError("units_late must not be negative")
    try:
        value = Decimal(str(attrs["value"]))
        cap = Decimal(str(attrs["cap"])) if "cap" in attrs else None
    except (KeyError, InvalidOperation):
        return None
    if attrs.get("kind") not in {"fixed", "rate", "percent"}:
        return None
    times = units_late if attrs.get("per") else 1
    total = value * times
    if "currency" not in attrs:
        if base is None:
            return None
        if cap is not None and attrs.get("cap_unit") == "percent":
            total = min(total, cap)
        return total * base / 100
    if cap is not None and attrs.get("cap_unit") == "currency":
        total = min(total, cap)
    elif cap is not None:
        return None if base is None else min(total, cap * base / 100)
    return total
