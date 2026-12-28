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

import json
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import date, datetime
from decimal import MAX_EMAX, MIN_EMIN, Context, Decimal, DecimalException, Inexact
from functools import lru_cache
from math import isfinite, log
from typing import Any, Final, Literal

from . import (
    access_questions,
    billing_questions,
    breach_refs,
    breach_topics,
    cap_questions,
    custody,
    deadline_questions,
    disclosure_questions,
    duty_terms,
    failure_questions,
    indemnities,
    inspection_questions,
    late_payments,
    marking_questions,
    payment_events,
    payment_guarantees,
    payment_questions,
    price_lists,
    receipt_questions,
    related,
    restrictions,
    service_terms,
    shipment_questions,
    signature_events,
    signature_questions,
    transfer_events,
    warranty_questions,
)
from .any_breach import from_data
from .confirm import BreachLink, Confirm, excerpt
from .locations import DeadlineFilter, Scope, citation, condition_reference, read_clause
from .look import Look
from .model import ContractGraph, Edge, Node, Span
from .query_state import (
    _Condition,
    _Receipt,
    _Refusal,
    _Transfer,
    checked_fields,
    plain_fields,
    unique_keys,
)
from .timing import (
    CHECK_CLOCK,
    CLOCK,
    TIME_UNIT,
    UNITS,
    Length,
    competing_time,
    last_day,
    read_cutoff,
    read_date,
    read_length,
)
from .topics import (
    FORMS,
    NEAR,
    RELATED,
    SYNONYMS,
    asks_for_reply,
    ends_contract,
    matches_command,
    matching_positions,
    mentions_act,
    subject,
    wording,
)
from .words import FAILURE, ONLY_OWED, STOP, content, find_stem, stem

ALL_KINDS: Final = frozenset({"obligation", "prohibition", "permission", "right", "exemption"})
_SPECIFIC: Final = (
    disclosure_questions.ACTIONS
    | warranty_questions.ACTIONS
    | {service_terms.COST, custody.KEEP_RELEASE}
)
_MUST: Final = frozenset({"obligation"})
_MUST_NOT: Final = frozenset({"prohibition"})
_MAY: Final = frozenset({"permission", "right"})
_NEED_NOT: Final = frozenset({"exemption"})
_TIME_LIMITS: Final = frozenset({"within", "by"})


@dataclass(frozen=True, slots=True)
class Query:
    """What to look for, including the roles and limits in a question."""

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
    """Search by a breach and look for what follows from it. See also show_remedies."""
    minimum_topic: float = 0.4
    """How much of the topic a duty must cover."""
    action_verb: str | None = field(default=None, kw_only=True)
    """A requested act, as in 'open' in 'Can the Buyer open the warehouse?'."""
    passages: tuple[Span, ...] = ()
    """Only duties stated inside one of these passages. Empty means everywhere."""
    strict_within: bool = False
    """Exclude a time limit equal to ``within``, for "under" or "less than"."""
    ambiguous_party: str | None = None
    """A name used for two parties. Do not search all parties in its place."""
    payee: str | None = None
    """Recipient id for a payment or, with caps=True, the party to whom liability is limited."""
    payee_on_duty: bool = field(default=False, kw_only=True)
    """Apply the payee filter to the original debt only and keep all its remedies."""
    calendar_problem: str | None = field(default=None, kw_only=True)
    """Why a stated date cannot be used. Preserve the rest of the question for review."""
    due_by: date | None = None
    """Only duties with a calendar deadline falling on or before this day."""
    remedy_for: str | None = field(default=None, kw_only=True)
    """Whose right or benefit is requested when asking what follows from a breach."""
    event_problem: str | None = field(default=None, kw_only=True)
    """Why a description of failure cannot be interpreted safely."""
    condition: _Condition | None = field(default=None, kw_only=True, repr=False)
    """Conditional question and caller context from read_question, for replay with find."""
    failed_verb: str | None = field(default=None, kw_only=True, repr=False)
    """Verb in an explicit failure, used to separate the breach from its remedy."""
    receipt: _Receipt | _Transfer | None = field(default=None, kw_only=True, repr=False)
    """Sender or recipient checks from read_question. Manual queries stay on the bearer."""
    show_remedies: bool = field(default=False, kw_only=True)
    """Include remedies for the obligations and bans found by the ordinary search."""
    refusal: _Refusal | None = field(default=None, kw_only=True, repr=False)
    """Name, limit or scope problem from read_question. Can include words from the question."""
    prefer_dated: bool = field(default=False, kw_only=True)
    """Prefer direct duties with deadlines if any of the results have them."""
    recipient_fallback: Literal["named", "two_party"] | None = field(default=None, kw_only=True)
    """If the party has no such duty, check who owes it to them as a second reading."""

    def __setstate__(self, state: list[object]) -> None:
        _restore(self, state)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-ready fields, including any saved parts of the question."""
        return plain_fields(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Query:
        """Read a complete query from the graph command, to_dict or dataclasses.asdict."""
        return cls(**checked_fields(cls, data))

    def to_json(self, *, indent: int | None = None) -> str:
        """Save the query, which may include sensitive wording. The graph is separate."""
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> Query:
        """Read a saved query, rejecting incomplete, repeated or unknown fields."""
        return cls.from_dict(json.loads(text, object_pairs_hook=unique_keys))

    @property
    def _direct_payment(self) -> bool:
        """Check who pays for which item in a direct question, including bans and permissions."""
        return self.action_verb == "pay" and not self.consequences

    @property
    def _any_transfer(self) -> bool:
        """Read 'What must Vega give to Rowan?' as asking what Rowan is to receive."""
        return (
            isinstance(self.receipt, _Transfer)
            and self.action_verb == "give"
            and self.topic == {"give"}
            and not self.consequences
        )

    @property
    def _recipient(self) -> str | None:
        """Return the explicit destination of an outgoing transfer."""
        return self.receipt.recipient if isinstance(self.receipt, _Transfer) else None

    @property
    def _original_debt(self) -> bool:
        """Return whether nonpayment is the failure being asked about."""
        return bool(self.payee and self.payee_on_duty and self.consequences)


@dataclass(frozen=True, slots=True)
class Quote:
    """A literal passage, and the clause that holds it."""

    text: str
    span: Span
    clause: str | None


@dataclass(frozen=True, slots=True)
class ConditionTime:
    """A time mentioned in an event, separate from the time to act."""

    kind: str
    """Condition (if), exception (unless) or a failure in an unsegmented list (failure)."""
    quote: Quote
    """The literal time phrase."""
    context: Quote
    """The surrounding condition, exception or failure, including the time phrase."""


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
    matched_action: Quote | None = None
    """Which action the match concerns when several promises share an opening.

    Read it with the whole quote, which may contain a negative or a condition.
    """
    matched_instalments: tuple[Quote, ...] = ()
    """Rows whose own payment times definitely meet the date or length filter.

    Keep the full schedule in amounts, including when no row can be singled out.
    """
    price_review: Quote | None = field(default=None, kw_only=True)
    """A fee list that needs reading as a whole before assigning any amount."""
    condition_times: tuple[ConditionTime, ...] = field(default=(), kw_only=True)
    """Times in conditions and exceptions. Only deadlines limit the requested act."""
    related: tuple[Quote, ...] = field(default=(), kw_only=True)
    """Separate provisions for context. These are not additional matches or time limits."""

    def __setstate__(self, state: list[object]) -> None:
        _restore(self, state)


def _restore(saved: Query | Match, state: list[object]) -> None:
    """Use defaults for trailing fields missing in older frozen dataclass pickles."""
    for i, item in enumerate(fields(saved)):
        value = state[i] if i < len(state) else item.default
        object.__setattr__(saved, item.name, value)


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
    Raises ``ValueError`` if a party id in the query is absent from the graph.
    """
    if query.show_remedies:
        # Asking about a failure changes the search. Asking for the remedies
        # alongside an ordinary answer must keep the original duties and order.
        answer = find(graph, replace(query, show_remedies=False), confirm=confirm)
        return _add_remedies(graph, answer, confirm)
    if query.recipient_fallback not in (None, "named", "two_party"):
        raise ValueError("recipient_fallback must be named, two_party or None")
    if query.remedy_for is not None:
        _check_party(graph, query.remedy_for)
        if not query.consequences:
            raise ValueError("remedy_for requires consequences=True")
    if isinstance(query.receipt, _Transfer):
        target = query.receipt.recipient
        if query.receipt.direction != "to" or not isinstance(target, str) or not target.strip():
            raise TypeError("receipt must be the transfer context from read_question")
        _check_party(graph, target)
        verb = query.failed_verb if query.consequences else query.action_verb
        if query.payee or query.recipient_fallback or not verb or stem(verb) not in query.topic:
            raise ValueError("A transfer requires a single act and recipient")
    elif query.receipt is not None:
        if (
            not isinstance(query.receipt, _Receipt)
            or not isinstance(query.receipt.sender, str | None)
            or not isinstance(query.receipt.search_sender, bool)
            or query.receipt.problem not in (None, "sender", "time")
        ):
            raise TypeError("receipt must be the receipt context from read_question")
        _check_party(graph, query.receipt.sender)
    if query.condition is not None:
        if not isinstance(query.condition, _Condition):
            raise TypeError("condition must be the conditional context from read_question")
        _check_party(graph, query.condition.asked_by)
    if query.refusal is not None:
        return _search(graph, query, None)
    if query.condition is not None:
        answer = _answer_question(
            graph, query, query.condition.question, graph._cached(_party_names), confirm
        )
    elif isinstance(query.receipt, _Receipt):
        answer = _receipt_answer(graph, query, query.receipt, graph._cached(_party_names))
    else:
        answer = _search(graph, query, confirm)
    if query.remedy_for and (answer.matches or answer.unnamed):
        answer = _for_party(graph, answer, query.remedy_for)
    if query.prefer_dated and answer.matches:
        dated = tuple(m for m in answer.matches if m.deadlines and BY_ITS_WORDS not in m.notes)
        if dated:
            answer = replace(answer, matches=billing_questions.common_deadline(graph, query, dated))
    if query.recipient_fallback is not None:
        return _check_beneficiary(graph, answer, confirm)
    return answer


def _other_signatory(graph: ContractGraph, party: str) -> str | None:
    """Keep a named office separate from the two sides of an agreement."""
    # An agency can itself receive payments. Keep the former requirement
    # that no such additional participant be named for this fallback.
    sides = [p for p in graph.nodes("party") if not p.attrs.get("appointment")]
    if len(sides) != 2 or any(p.attrs.get("contracting") is False for p in sides):
        return None
    first, second = sides
    if party == first.id:
        return second.id
    return first.id if party == second.id else None


def _check_beneficiary(graph: ContractGraph, answer: Answer, confirm: Confirm | None) -> Answer:
    """Keep the actor visible when the question can name a recipient instead."""
    query = answer.query
    direct = any(BY_ITS_WORDS not in m.notes for m in answer.matches)
    if not direct and query.party and query.topic:
        # Other wording can also refer to the beneficiary of the duty.
        broad = replace(query, party=None, recipient_fallback=None, prefer_dated=False)
        wider = find(graph, broad, confirm=confirm)
        other = (
            _other_signatory(graph, query.party)
            if query.recipient_fallback == "two_party"
            else None
        )
        owed = []
        for match in wider.matches:
            if query.action_verb or not match.who:
                continue
            recipients = {e.target for e in graph.out(match.duty, "owed_to")}
            if query.party in recipients or (
                not recipients
                and other
                and {e.target for e in graph.out(match.duty, "bound")} == {other}
            ):
                owed.append(match)
        name = graph.node(query.party).label
        if owed:
            return _owed_answer(answer, name, owed)
        if any(m.who for m in wider.matches) and not answer.unnamed and not answer.matches:
            others = _and(sorted({w for m in wider.matches for w in m.who}))
            return replace(answer, reason=f"This was not found for {name}, only for {others}.")
    return answer


def _search(
    graph: ContractGraph,
    query: Query,
    confirm: Confirm | None,
    applies: Callable[[Node], bool] | None = None,
    *,
    deadline: DeadlineFilter | None = None,
) -> Answer:
    """Check each requested condition before comparing the scores of competing duties."""
    _check_party(graph, query.party)
    if query.payee is not None:
        _check_party(graph, query.payee)
    if query.due_by is not None and (
        not isinstance(query.due_by, date) or isinstance(query.due_by, datetime)
    ):
        raise TypeError("due_by must be a calendar date without a time")
    if problem := query.calendar_problem or query.event_problem:
        return Answer(query, reason=problem)
    if query.refusal is not None:
        refusal = query.refusal
        if not (
            isinstance(refusal, _Refusal)
            and isinstance(refusal.reason, str)
            and isinstance(refusal.suggest, bool)
        ):
            raise TypeError("refusal must be the refusal from read_question")
        if not refusal.suggest:
            return Answer(query, reason=refusal.reason)
        scope = Scope(graph, query.clause, query.passages)
        places = _places(graph, query, scope)
        return Answer(
            query,
            reason=refusal.reason,
            look_at=places,
            closest=_closest(graph, query, places, scope),
        )
    if query.ambiguous_party and query.party is None:
        return Answer(
            query,
            reason=(
                f'"{query.ambiguous_party}" could refer to more than one party. '
                "Use a full name or a role that identifies one party."
            ),
        )
    scope = Scope(graph, query.clause, query.passages, deadline=deadline)
    if query.clause and not scope.clauses:
        return Answer(query, (), reason=f"Clause {query.clause} was not found.")
    index = graph._cached(_Index) if query.topic and not query._any_transfer else None
    fits = _select(graph, query, scope, index, applies)
    if fits and not (applies or query.consequences) and query.kinds == ALL_KINDS:
        _billing_terms(graph, query, scope, fits)
        _qualifications(graph, query, scope, fits)
    fits.sort(key=lambda f: (f[1].spans[0].doc, f[1].spans[0].start))
    named = [f for f in fits if f[3] or not query.party]
    unnamed = [f for f in fits if not f[3] and query.party]
    show = _Show(graph, query, Look(graph), confirm, scope)
    made, loose = show.matches(index, named), [show.match(f) for f in unnamed]
    check = _unlinked(graph, [*made, *loose]) if query.consequences else ()
    if query.payee and not query._original_debt:
        check = tuple(m for m in check if _pays(graph, graph.node(m.duty), query.payee))
    if query._recipient and index:
        check = tuple(
            m
            for m in check
            if any(
                _to_recipient(graph, query, text, trigger=True)
                for text in index.failures.get(m.duty, ())
            )
        )
    apart = [m.quote.span for m in check]  # these are shown by themselves
    made, loose = ([_without(m, apart) for m in ms] for ms in (made, loose))
    if made:
        return Answer(query, tuple(made), tuple(loose), check=check)
    if loose:
        return Answer(query, (), tuple(loose), "It was not found who this applies to.", check)
    places = _places(graph, query, scope, show.look)
    if applies or deadline:
        return Answer(
            query, reason="No matching duty with that condition was found.", look_at=places
        )
    return Answer(
        query, reason=NOT_FOUND, look_at=places, closest=_closest(graph, query, places, scope)
    )


type _FailedAction = (
    inspection_questions.Request
    | shipment_questions.Request
    | marking_questions.Request
    | access_questions.Request
    | signature_questions.Request
)


def _failed_action(graph: ContractGraph, query: Query) -> _FailedAction | None:
    """Restrict a clear failure to the exact act and object in the question."""
    if not (query.consequences and query.failed_verb) or query.action_verb or query.payee:
        return None
    if item := signature_questions.document(query.topic, query.failed_verb):
        names = graph._cached(_party_names)
        return signature_questions.Request(item, names, _names_pattern(names), query.party)
    return (
        inspection_questions.requested(query.failed_verb, query.topic)
        or shipment_questions.requested(query.failed_verb, query.topic)
        or marking_questions.requested(query.failed_verb, query.topic)
        or access_questions.requested(query.failed_verb, query.topic, query.kinds == _MUST_NOT)
    )


def _can_miss(graph: ContractGraph, duty: Node, query: Query) -> bool:
    """Check an explicit omission against the act required of the party.

    This applies only to candidates for the original duty. A permission
    that expressly follows the omission can still answer in its own words.
    """
    if not (query.consequences and query.failed_verb and query.kinds == ALL_KINDS):
        return True
    if duty.attrs["kind"] == "prohibition":
        return not breach_topics.forbids(
            stem(query.failed_verb), _action_text(graph, duty, query.topic)
        )
    return bool(duty.attrs["kind"] == "obligation")


def _select(
    graph: ContractGraph,
    query: Query,
    scope: Scope,
    index: _Index | None,
    applies: Callable[[Node], bool] | None,
) -> list[_Fit]:
    """Rank only the duties that meet the explicit constraints."""
    if not applies and query.action_verb and query.action_verb in _SPECIFIC:
        return _specific_fits(graph, query, scope, query.action_verb)
    fits: list[_Fit] = []
    act = _requested_act(query)
    money = act in {None, "pay"} and payment_questions.seeks_payment(query.topic)
    direct_pay = query._direct_payment
    item = receipt_questions.item(act, query.topic)
    failure = None if act or applies else _failed_action(graph, query)
    terms = failure.terms if isinstance(failure, access_questions.Request) else query.topic
    duties = index.candidates(terms) if index and query.minimum_topic > 0 else graph.nodes("duty")
    for duty in duties:
        notes = _eligible(graph, duty, query, scope)
        if notes is None or not _can_miss(graph, duty, query):
            continue
        bound = {e.target for e in graph.out(duty.id, "bound")}
        if query.party and bound and query.party not in bound:
            continue
        if applies and not applies(duty):
            continue
        if (
            act
            and not (money or item or direct_pay)
            and not _has_action(graph, duty, act, query.topic)
        ):
            continue
        other_failure = query.consequences and _other_failure(duty, query)
        if failure:
            score, caution = failure.fit(graph, duty, _action_text(graph, duty, query.topic))
            if not score:
                continue
            notes = (*notes, *caution)
        elif item or direct_pay:
            if not _transfer_matches(graph, duty, query, item, bool(bound)):
                continue
            score = 1.0
        elif index and (
            money
            or applies
            or other_failure
            or (query.consequences and duty.id in index.payment_conditions)
        ):
            # A payment in a positive condition cannot establish another
            # duty to pay. Likewise, only the commanded action can answer
            # "What must Orla sign if Pike fails to sign the lease?"
            words = _action_words(graph, duty, query.topic, payment=money)
            if money and not mentions_act(words, "pay", query.topic):
                continue
            if (
                other_failure
                and query.failed_verb
                and stem(query.failed_verb) in query.topic
                and not mentions_act(words, query.failed_verb, query.topic)
            ):
                continue
            score = index.cover(dict.fromkeys(words, 1.0), query.topic)
        else:
            score = index.score(duty.id, query.topic) if index else 1.0
        if score >= (query.minimum_topic if query.topic else 0):
            if query.failed_verb and index and _mixed_failure(graph, index, duty, query):
                continue
            fits.append((score, duty, notes, bool(bound)))
    if query.topic and fits:
        fits = _near_best(graph, query, index, fits, failure)
        if query.kinds == _MUST_NOT and not (applies or item or direct_pay or failure):
            fits = _bans_beside(graph, fits, query, scope)
    # An explicitly requested command can itself follow an earlier default.
    # A question about missing that command should keep it as the answer.
    # A deadline for paying damages is distinct from the time to perform
    # the obligation whose breach triggered the payment.
    payment_time = money and query.prefer_dated and not query.payee
    if (
        fits
        and query.consequences
        and not (failure or payment_time)
        and (query.topic or query._original_debt)
    ):
        fits = _causes(graph, fits, query, scope)
    return fits


def _requested_act(query: Query) -> str | None:
    if query._any_transfer:
        return None
    if query.action_verb:
        return query.action_verb
    if not query.consequences and billing_questions.disputes_bill(query.topic):
        return "dispute"
    return "respond" if asks_for_reply(query.topic) else None


def _billing_terms(graph: ContractGraph, query: Query, scope: Scope, fits: list[_Fit]) -> None:
    """Include a qualification only where the question leaves the kind of duty open."""
    if query.action_verb or query.payee or not billing_questions.disputes_bill(query.topic):
        return
    for score, duty, _, _ in tuple(fits):
        other = billing_questions.balance_due(graph, duty)
        if other and (notes := _eligible(graph, other, query, scope)) is not None:
            fits.append((score, other, (*notes, billing_questions.BALANCE_NOTE), True))


def _specific_fits(graph: ContractGraph, query: Query, scope: Scope, verb: str) -> list[_Fit]:
    """Filter each related duty even when a different clause establishes its relevance."""
    if verb == service_terms.COST:
        return _service_fits(graph, query, scope)
    if verb == custody.KEEP_RELEASE:
        return _custody_fits(graph, query, scope)
    fits: list[_Fit] = []
    if verb == warranty_questions.CLAIM:
        rules = warranty_questions.claims(
            graph, query.topic, query.party, graph._cached(_party_names)
        )
    elif verb in warranty_questions.ACTIONS:
        rules = warranty_questions.rules(graph, verb, query.topic, query.party)
    else:
        rules = disclosure_questions.rules(graph, verb, query.topic)
    for key, caution in rules.items():
        duty = graph.node(key)
        if (notes := _eligible(graph, duty, query, scope)) is None:
            continue
        bound = {e.target for e in graph.out(key, "bound")}
        if (
            query.party
            and verb != warranty_questions.CLAIM
            and query.party not in bound
            and (bound or verb in warranty_questions.ACTIONS)
        ):
            continue
        fits.append((1.0, duty, (*notes, *caution), bool(bound)))
    return fits


def _service_fits(graph: ContractGraph, query: Query, scope: Scope) -> list[_Fit]:
    """Find a charge or an explicit inclusion, retaining the actor in the contract."""
    fits: list[_Fit] = []
    names = graph._cached(_party_names)
    for duty in graph.nodes("duty"):
        if (notes := _eligible(graph, duty, query, scope)) is None:
            continue
        if not (role := service_terms.customer_role(graph, duty, query.topic, query.party, names)):
            continue
        if query.party:
            if role != "charged" and not any(
                e.target == query.party for e in graph.out(duty.id, role)
            ):
                continue
            if role != "bound":
                notes = (*notes, "The question names the customer. Check the supplier's terms.")
        fits.append((1.0, duty, notes, bool(graph.out(duty.id, "bound"))))
    return fits


def _custody_fits(graph: ContractGraph, query: Query, scope: Scope) -> list[_Fit]:
    """Find the custodian and the release terms without assigning either duty to a recipient."""
    storage: list[_Fit] = []
    release: list[_Fit] = []
    for duty in graph.nodes("duty"):
        if (notes := _eligible(graph, duty, query, scope)) is None:
            continue
        if not (role := custody.role(graph, duty, query.topic)):
            continue
        named = bool(graph.out(duty.id, "bound"))
        if role == "keep":
            storage.append((1.0, duty, notes, named))
        elif not query.party or any(e.target == query.party for e in graph.out(duty.id, "owed_to")):
            caution = "Check who can receive the item and on what conditions."
            release.append((1.0, duty, (*notes, caution), named))
    if query.party:
        holders = {custody.actors(graph, f[1]) for f in release if f[3]}
        storage = [f for f in storage if custody.actors(graph, f[1]) in holders]
    if storage and not release:
        warning = "This describes custody. No matching release was found."
        return [(s, d, (*n, warning), b) for s, d, n, b in storage]
    return [*storage, *release]


def _near_best(
    graph: ContractGraph,
    query: Query,
    index: _Index | None,
    fits: list[_Fit],
    failure: _FailedAction | None,
) -> list[_Fit]:
    """Keep the closest matches, preferring explicit descriptions of the failure."""
    if isinstance(failure, shipment_questions.Request) and failure.packing and failure.document:
        keep = failure.related(
            graph, [(d, _action_text(graph, d, query.topic)) for _, d, _, _ in fits]
        )
        fits = [f for f in fits if f[1].id in keep]
        if not fits:
            return []
    best = max(f[0] for f in fits)
    near = 0.5 if query.kinds == _MUST_NOT else 0.8  # a list of bans is wanted whole
    fits = [f for f in fits if f[0] >= near * best]
    if index and query.consequences and len(query.topic) > 1 and len(fits) > 1:
        # Two duties can share a heading and a defined term without
        # describing the same failure. Prefer an explicit description.
        direct = [f for f in fits if index.mentions(f[1].id, query.topic)]
        if any(f[0] == best for f in direct):
            return direct
    return fits


_PAID_TO: Final = re.compile(
    r"\b(?:(?P<pay>pay)|paid|payable|repay|repaid|refund(?:ed)?|reimburse[ds]?|compensate[ds]?|"
    r"credit(?:ed)?|(?P<remit>remit))\s+"
    r"(?:(?:(?!(?:and|or|if|when|but|to|then|shall|must)\b)"
    r"(?:[\w-]+|[$£€]?\d[\d.,]*%?)\s+){0,7}to\s+)?(?:the\s+)?$",
    re.I,
)
_REMIT: Final = re.compile(r"\bremit\s+", re.I)
_RECIPIENT: Final = re.compile(r"(?:to\s+)?(?:the\s+)?", re.I)
_FUNDS: Final = re.compile(
    r"\s*(?:(?:a|an|the|all|any|such|remaining|outstanding|net|gross|unpaid|accrued|"
    r"monthly|annual|licen[cs]e|service|purchase)\s+){0,4}"
    r"(?:fees?|payments?|funds?|balance|proceeds|price|charges?|rent|sums?|amounts?|"
    r"commissions?|royalt(?:y|ies)|premiums?|money|deposits?|tax(?:es)?|dues)\b"
    r"(?!\s+(?:returns?|instructions?|receipts?|notices?|schedules?|lists?|tables?|"
    r"statements?|invoices?|reports?|certificates?|forms?|records?|requests?|disputes?|"
    r"reminders?|information)\b)",
    re.I,
)


def _remits(graph: ContractGraph, duty: Node) -> bool:
    """Distinguish remitting funds from remitting a dispute or a document."""
    span = duty.spans[0]
    start, end = duty.attrs.get("action") or (span.start, span.end)
    text = graph.documents[span.doc]
    verb = _REMIT.search(text, start, end)
    if not verb or any(
        part.spans[0].doc == span.doc and part.spans[0].start <= verb.start() < part.spans[0].end
        for role in ("if", "unless")
        for part in graph.targets(duty.id, role)
    ):
        return False
    positions = [verb.end()]
    for edge in graph.out(duty.id, "owed_to"):
        for name in edge.evidence:
            if (
                name.doc == span.doc
                and verb.end() <= name.start < name.end <= end
                and _RECIPIENT.fullmatch(text, verb.end(), name.start)
            ):
                positions.append(name.end)
    for pos in positions:
        if _FUNDS.match(text, pos, end):
            return True
        for amount in graph.targets(duty.id, "amount"):
            quote = amount.spans[0]
            if (
                quote.doc == span.doc
                and pos <= quote.start < quote.end <= end
                and not text[pos : quote.start].strip()
            ):
                return True
    return False


_GIVE: Final = re.compile(r"\b(?:give|grant|issue|provide)\s+(?:the\s+)?$", re.I)
_PAYMENT: Final = re.compile(
    rf"\s+(?:with\s+)?(?:an?\s+|the\s+)?(?:payment{payment_questions.PAYMENT_END}|refund|rebate|compensation|"
    r"credit(?!\s+(?:report|check|rating|score|card|line|history)\b))\b",
    re.I,
)


def _has_action(graph: ContractGraph, duty: Node, verb: str, topic: frozenset[str]) -> bool:
    """Look for the act itself, excluding actors, headings and separate conditions."""
    if item := signature_questions.document(topic, verb):
        return signature_questions.command(graph, duty, _action_text(graph, duty, topic), item)
    if billing_questions.disputes_bill(topic, verb):
        return billing_questions.challenges(graph, duty, _action_text(graph, duty, topic))
    return mentions_act(_action_words(graph, duty, frozenset({stem(verb)})), verb, topic)


def _action_text(
    graph: ContractGraph,
    duty: Node,
    requested: frozenset[str],
    *,
    payment: bool = False,
    recipient: bool = False,
) -> str:
    """Read one action without its actor, triggers or exceptions."""
    quote = duty.spans[0]
    start, end = duty.attrs.get("action") or (quote.start, quote.end)
    text = graph.documents[quote.doc]
    if recipient:
        end = transfer_events.include_recipient(text, end, quote.end)
    # The bearer of “Pike shall be paid a rebate by Orla” is Orla.
    # Keep Pike and the item in view for searches from either side.
    bearer = duty.attrs.get("bearer")
    agent = (
        receipt_questions.TRANSFER_BY.search(text, start, bearer[0])
        if not payment and bearer and start < bearer[0] < end
        else None
    )
    if agent:
        start = quote.start
    if payment and quote.start < start:
        # "Invoices shall be paid" can have just "paid" as its action.
        for passive in payment_questions.PASSIVE.finditer(text, quote.start, end):
            if passive.start() < start < passive.end():
                start = passive.start()
                break
    omit = [
        (s.start, s.end)
        for kind in ("if", "unless")
        for node in graph.targets(duty.id, kind)
        for s in node.spans
        if s.doc == quote.doc
    ]
    if bearer:
        omit.append((agent.start("by"), bearer[1]) if agent else bearer)
    for edge in graph.out(duty.id, "owed_to"):
        for s in edge.evidence:
            if s.doc == quote.doc and (
                payment or not requested.isdisjoint(subject(graph.quote(s)))
            ):
                omit.append((s.start, s.end))  # "to the Seller" cannot establish a sale.
    parts = []
    for a, b in sorted(omit):
        if a < end and b > start:
            parts.append(text[start:a])
            start = max(start, b)
    parts.append(text[start:end])
    body = " ".join(parts)
    return receipt_questions.active_transfer(body, agent["object"]) if agent else body


def _action_words(
    graph: ContractGraph, duty: Node, requested: frozenset[str], *, payment: bool = False
) -> set[str]:
    body = _action_text(graph, duty, requested, payment=payment)
    words = subject(body)
    if "remit" in words and _remits(graph, duty):
        words.update(("pay", "payment"))
    elif payment and not payment_questions.pays(body):
        return set()
    if payment and not words.isdisjoint(payment_questions.BILLS):
        words.update(payment_questions.BILLS)
    return words


def _transfer_matches(
    graph: ContractGraph,
    duty: Node,
    query: Query,
    receipt: frozenset[str] | None,
    bound: bool,
) -> bool:
    """Keep the item and both parties in the same transfer, in the requested direction."""
    if receipt:
        if (
            query.party
            and not bound
            and (targets := graph.out(duty.id, "owed_to"))
            and not any(e.target == query.party for e in targets)
        ):
            return False
        body = _action_text(graph, duty, receipt)
        # A party inferred from “by Pike” or named only in a deadline
        # is not the subject of “shall be paid”.
        bearer, action = duty.attrs.get("bearer"), duty.attrs.get("action")
        named = bool(bearer and (not action or bearer[0] < action[1]))
        return receipt_questions.holder(
            body, str(duty.attrs["kind"]), receipt, passive_recipient=not bound or named
        )

    body = _action_text(graph, duty, frozenset())
    if not (payment_questions.pays(body) or _remits(graph, duty)):
        return False
    names = graph._cached(_party_names)
    return receipt_questions.payment(
        body, query.payee, query.topic - {"pay", "payment"}, names, _names_pattern(names, body)
    )


def _pays(graph: ContractGraph, duty: Node, payee: str) -> bool:
    """Check the named recipient of a payment, not a notice or a neighbouring action."""
    if duty.attrs["kind"] != "obligation":
        return False
    span = duty.spans[0]
    if action := duty.attrs.get("action"):
        span = Span(span.doc, *action)
    text = graph.documents[span.doc]
    for edge in graph.out(duty.id, "owed_to"):
        if edge.target != payee:
            continue
        for name in edge.evidence:
            if not span.contains(name):
                continue
            lead = text[max(span.start, name.start - 120) : name.start]
            paid = _PAID_TO.search(lead)
            if paid and paid["remit"] and not _remits(graph, duty):
                continue
            if paid and paid["pay"] and not payment_questions.pays(lead[paid.start() :]):
                continue
            if not (
                paid
                or payment_questions.SEND_TO.search(lead)
                or (_GIVE.search(lead) and _PAYMENT.match(text, name.end, span.end))
            ):
                continue
            if not any(
                part.spans[0].contains(name)
                for kind in ("if", "unless")
                for part in graph.targets(duty.id, kind)
            ):
                return True
    return False


def _benefits(graph: ContractGraph, key: str, party: str) -> bool:
    """Look for the holder of a right or the recipient of a duty."""
    if not key:
        return False  # unparsed text can only be offered for review
    duty = graph.node(key)
    if duty.attrs["kind"] in _MAY | _NEED_NOT:
        return any(e.target == party for e in graph.out(key, "bound"))
    if duty.attrs["kind"] != "obligation":
        return False
    span = duty.spans[0]
    if action := duty.attrs.get("action"):
        span = Span(span.doc, *action)
    return any(
        span.contains(mention)
        and not any(
            item.spans[0].contains(mention)
            for kind in ("if", "unless")
            for item in graph.targets(key, kind)
        )
        for edge in graph.out(key, "owed_to")
        if edge.target == party
        for mention in edge.evidence
    )


def _for_party(graph: ContractGraph, answer: Answer, party: str) -> Answer:
    """Require evidence for the requested party before attributing a remedy to it."""
    review: list[Quote] = []
    context: list[Match] = []

    def relevant(matches: tuple[Match, ...]) -> tuple[Match, ...]:
        kept = []
        for match in matches:
            own = []
            other = []
            for effect in match.consequences:
                supported = effect.confirmed
                if supported is None:
                    supported = not any(failure_questions.paid_charge(q.text) for q in effect.why)
                if supported and _benefits(graph, effect.duty, party):
                    own.append(effect)
                else:
                    other.append(effect.quote)
            if own or (BY_ITS_WORDS in match.notes and _benefits(graph, match.duty, party)):
                kept.append(
                    replace(match, consequences=tuple(own), look_at=(*match.look_at, *other))
                )
            else:
                context.append(replace(match, consequences=()))
                review.extend((*match.look_at, *other))
        return tuple(kept)

    matches = relevant(answer.matches)
    unnamed = relevant(answer.unnamed)
    check = tuple(m for m in answer.check if _benefits(graph, m.duty, party))
    if matches or unnamed:
        reason = "" if matches else "It was not found who this applies to."
        return replace(answer, matches=matches, unnamed=unnamed, check=check, reason=reason)
    name = graph.node(party).label
    return Answer(
        answer.query,
        reason=f"No remedy for {name} was linked to the duty. Check who is entitled to act.",
        closest=tuple(context),
        look_at=tuple(dict.fromkeys([*review, *(m.quote for m in check)])),
    )


def _paid_on_breach(graph: ContractGraph, duty: Node, query: Query) -> set[str]:
    """Only a payment tied to this failure can identify the duty by its payee."""
    return {
        link.target
        for link in graph.out(duty.id, "on_breach")
        if query.payee
        and link.attrs.get("scope") == "duty"
        and _pays(graph, graph.node(link.target), query.payee)
        and (
            not query.party or any(e.target == query.party for e in graph.out(link.target, "bound"))
        )
    }


_BARE_INVOICE: Final = re.compile(
    r"\bpay\s+(?:(?:an?|the|each|all|any|valid|undisputed)\s+){0,3}invoices?\b"
    r"(?=\s*(?:[.,;!?]|$|(?:within|by|on|no\s+later\s+than)\b))"
    r"(?![^.;!?]*\b(?:to|for|through|from|in\s+favou?r\s+of)\b)",
    re.I,
)
_CHECK_PAYEE: Final = (
    "The invoice clause does not name the payee. The other party has a remedy for "
    "nonpayment. Check who receives the money."
)


def _invoice_remedy(graph: ContractGraph, duty: Node, query: Query) -> bool:
    """Find a right triggered by an unpaid invoice without assigning a recipient to it."""
    if (
        not query._original_debt
        or not query.party
        or query.party == query.payee
        or duty.attrs["kind"] != "obligation"
        or graph.out(duty.id, "owed_to")
        or not _BARE_INVOICE.search(duty.label)
        or {e.target for e in graph.out(duty.id, "bound")} != {query.party}
        or not query.payee
        or _other_signatory(graph, query.party) != query.payee
    ):
        return False
    return any(
        link.rule == "unpaid"
        and link.attrs.get("scope") == "duty"
        and link.attrs.get("certain") is True
        and graph.node(link.target).attrs["kind"] in _MAY
        and {e.target for e in graph.out(link.target, "bound")} == {query.payee}
        for link in graph.out(duty.id, "on_breach")
    )


def _to_recipient(graph: ContractGraph, query: Query, text: str, *, trigger: bool = False) -> bool:
    """Require the requested act, item and recipient in the same command or failure."""
    if not query._recipient:
        return True
    names = graph._cached(_party_names)
    recipient = transfer_events.read(text, _names_pattern(names, text), command=not trigger)
    verb = query.failed_verb if query.consequences else query.action_verb
    if not verb or not recipient or not recipient.name:
        return False
    if names.get(recipient.name.lower()) != query._recipient:
        return False
    if query._any_transfer:
        return True
    if trigger and breach_topics.missed_act(text) != stem(verb):
        return False
    return recipient.verb == verb and mentions_act(subject(text), verb, query.topic)


def _eligible(
    graph: ContractGraph, duty: Node, query: Query, scope: Scope, *, trigger: bool = False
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
    if (
        query._recipient
        and not trigger
        and not _to_recipient(graph, query, _action_text(graph, duty, frozenset(), recipient=True))
    ):
        return None
    review: tuple[str, ...] = ()
    if query.caps and query.payee:
        if query.payee == query.party:
            return None
        cap = _cap_recipient(graph, duty, query.payee)
        if cap is None:
            return None
        review = cap
    elif query.payee and not query._direct_payment and not _pays(graph, duty, query.payee):
        if _invoice_remedy(graph, duty, query):
            review = (_CHECK_PAYEE,)
        elif (
            query._original_debt
            or not query.consequences
            or not _paid_on_breach(graph, duty, query)
        ):
            return None
    if query.ahead and not _is_ahead(graph, duty, query.ahead):
        return None
    notes = _fits(graph, duty, query.within, query.strict_within, scope) if query.within else ()
    if notes is None:
        return None
    notes = (*notes, *review)
    if query.due_by is None:
        return notes
    dates = _due_by(graph, duty, query.due_by)
    return None if dates is None else (*notes, *dates)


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
        match = _match(
            self.graph,
            duty,
            self.query.consequences,
            notes,
            self.look,
            self.confirm,
            query=self.query,
            deadline=self.scope.deadline,
        )
        if self.query.payee and not self.query._original_debt and match.consequences:
            payments = _paid_on_breach(self.graph, duty, self.query)
            linked = tuple(c for c in match.consequences if c.duty in payments)
            match = replace(match, consequences=linked)
        if extra := self._related(duty, match):
            quote = _quote(self.graph, extra.passage, _clause_label(self.graph, extra.duty))
            match = replace(
                match, related=(*match.related, quote), notes=(*match.notes, extra.note)
            )
        return match

    def _related(self, duty: Node, match: Match) -> related.Context | None:
        if self.query.action_verb == custody.KEEP_RELEASE:
            return custody.restriction(self.graph, duty, self.scope, self.query.topic)
        if (
            (self.query.within or self.query.due_by)
            and match.deadlines
            and not self.query.consequences
        ):
            return related.confirmation(self.graph, duty, self.scope, self.query.party)
        return None

    def matches(self, index: _Index | None, fits: list[_Fit]) -> list[Match]:
        """Return the matches. An event described in the words of the question goes first."""
        graph, query = self.graph, self.query
        if not query.consequences or index is None or query._original_debt:
            return [self.match(f) for f in fits]
        said = [(f[1], f[2]) for f in fits if _by_its_words(graph, index, f[1], query)]
        ids = {d.id for d, _ in said}
        made = [self.match(f) for f in fits if f[1].id not in ids]
        known = {f[1].id for f in fits} | {c.duty for m in made for c in m.consequences}
        other = _follows(graph, index, query, known, self.scope)
        own, more = (
            [_match(graph, d, False, (BY_ITS_WORDS, *notes), query=query) for d, notes in duties]
            for duties in (said, other)
        )
        return [*own, *made, *more]


BY_ITS_WORDS: Final = "Its own words describe the failure. The duty behind it was not found."


def _states_failure(text: str) -> bool:
    """Apply the graph builder's exclusions to unlinked conditions too."""
    plain = ONLY_OWED.sub(" ", late_payments.without_fee_label(text))
    return bool(FAILURE.search(plain))


def _mixed_failure(graph: ContractGraph, index: _Index, duty: Node, query: Query) -> bool:
    """Avoid making an act from the verb in a remedy and the object in its trigger."""
    if not query.consequences or not index.failures:
        return False
    act = query.failed_verb
    if not act or len(query.topic) < 2 or (verb := stem(act)) not in query.topic:
        return False

    asked = frozenset({verb})
    other = query.topic - asked

    def split(key: str) -> bool:
        if not (failed := index.failures.get(key)) or verb not in index.words[key]:
            return False
        # “If Pike fails to copy the records, Orla may retain the deposit”
        # does not say Pike was meant to retain the records.
        triggers = subject(" ".join(failed))
        if mentions_act(triggers, act, asked) or not any(
            w in triggers or not triggers.isdisjoint(RELATED.get(w, ())) for w in other
        ):
            return False
        remedy = _action_words(graph, graph.node(key), asked)
        return verb in remedy and not mentions_act(remedy, act, query.topic)

    # A partial match to “copy the records” would bring back the same
    # unrelated remedy even after discarding the direct hit to its text.
    return split(duty.id) or (
        any(
            edge.attrs.get("scope") == "duty" and split(edge.target)
            for edge in graph.out(duty.id, "on_breach")
        )
        and not _has_action(graph, duty, act, asked)
    )


def _other_failure(duty: Node, query: Query) -> bool:
    """Check who failed separately from who holds the right that follows."""
    at_fault = duty.attrs.get("at_fault")
    return bool(query.party and at_fault and query.party not in at_fault)


def _by_its_words(graph: ContractGraph, index: _Index, duty: Node, query: Query) -> bool:
    failed = index.failures.get(duty.id)
    if not failed or graph.into(duty.id, "on_breach") or _other_failure(duty, query):
        return False
    return _failure_score(graph, index, duty, query, failed) >= _SAME_FAILURE


def _failure_score(
    graph: ContractGraph, index: _Index, duty: Node, query: Query, failed: Sequence[str]
) -> float:
    """Check a trigger's own act and object before falling back on shared words."""
    if query._recipient:
        return float(any(_to_recipient(graph, query, t, trigger=True) for t in failed))
    if failure := _failed_action(graph, query):
        return float(failure.stated(graph, duty, failed))
    words = dict.fromkeys(subject(" ".join(failed)), 1.0)
    return index.cover(words, query.topic)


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
                found.append(_match(graph, duty, False, notes, query=query))
    return tuple(found[:3])


def _follows(
    graph: ContractGraph, index: _Index, query: Query, known: set[str], scope: Scope
) -> list[tuple[Node, tuple[str, ...]]]:
    """Return what follows from a failure that is described in the words of the question.

    "If the Provider does not sign, the Council may stop paying" answers a question
    about the Provider, although the right is the Council's.
    """
    scored = []
    for key, failed in index.failures.items():
        if key in known or graph.into(key, "on_breach"):
            continue
        duty = graph.node(key)
        if _other_failure(duty, query):
            continue
        score = _failure_score(graph, index, duty, query, failed)
        if score < _SAME_FAILURE:
            continue
        if query.failed_verb and _mixed_failure(graph, index, duty, query):
            continue
        if (notes := _eligible(graph, duty, query, scope, trigger=True)) is not None:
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
    if party is None or (party in graph and graph.node(party).kind == "party"):
        return
    known = [n.id for n in graph.nodes("party")]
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


def _qualifications(graph: ContractGraph, query: Query, scope: Scope, fits: list[_Fit]) -> None:
    """Keep express qualifications with a matched ban, applying the same search limits."""
    if not query.topic or query.payee or query.caps or query.receipt or query._direct_payment:
        return
    if not any(d.attrs["kind"] == "prohibition" for _, d, _, _ in fits):
        return
    related = graph._cached(restrictions.qualifications)
    if not related:
        return
    known = {d.id for _, d, _, _ in fits}
    for key in sorted(known & related.keys()):
        other, note = related[key]
        if other in known:
            continue
        duty = graph.node(other)
        if (notes := _eligible(graph, duty, query, scope)) is None:
            continue
        fits.append((query.minimum_topic, duty, (*notes, note), bool(graph.out(other, "bound"))))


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


_COMMAND_HEAD: Final = re.compile(
    r"^\W*(?:(?:shall|must|will|also|promptly|immediately|again)\s+"
    r"|(?:is|are)\s+(?:required|obliged)\s+to\s+){0,3}([^\W\d_]+)\b",
    re.I,
)


def _commands_failed_act(graph: ContractGraph, duty: Node, query: Query) -> bool:
    """Require the named act and its object in the command itself."""
    verb = query.failed_verb
    if (
        not verb
        or len(query.topic) < 2
        or stem(verb) not in query.topic
        or duty.attrs["kind"] != "obligation"
    ):
        return False
    action = _action_text(graph, duty, query.topic)
    if not (head := _COMMAND_HEAD.match(wording(action, duty=True))):
        return False
    return stem(head[1]) == stem(verb) and query.topic <= subject(action)


def _later_command(graph: ContractGraph, cause: Node, result: Node, query: Query) -> bool:
    """Keep the later obligation when the question asks about its own failure."""
    if not _commands_failed_act(graph, result, query):
        return False
    if query.party and not any(edge.target == query.party for edge in graph.out(cause.id, "bound")):
        return True
    # Both the command and the trigger can describe the same task.
    # A duty to try again still follows failure of that earlier task.
    return not _commands_failed_act(graph, cause, query) and not any(
        query.topic <= subject(trigger.label) for trigger in graph.targets(result.id, "if")
    )


def _causes(graph: ContractGraph, fits: list[_Fit], query: Query, scope: Scope) -> list[_Fit]:
    """Swap a remedy for the duty whose breach triggers it.

    "What interest runs if we pay late?" matches the interest clause by its words,
    but it asks about the duty to pay.
    """
    out: dict[str, _Fit] = {}
    best = max(f[0] for f in fits)
    if query._original_debt:
        # A default charge may itself be payable to the same lender. When
        # the underlying debt fits as well, show the charge as a consequence.
        debts = [
            f
            for f in fits
            if not any(
                edge.attrs.get("scope") == "duty" for edge in graph.into(f[1].id, "on_breach")
            )
        ]
        return debts if any(f[0] == best for f in debts) else fits
    ids = {f[1].id for f in fits}
    # A plain duty that fits best is what is asked about, so no remedy stands in for it.
    plain = any(f[0] == best and not graph.into(f[1].id, "on_breach") for f in fits)
    for score, duty, notes, named in fits:
        # In “If A misses delivery, B must return the deposit”, failure to
        # return the deposit is a breach of B's own obligation. Keep that act
        # and discard any partial hit on the duty that triggered it.
        if query.failed_verb and any(
            edge.attrs.get("scope") == "duty"
            and _later_command(graph, duty, graph.node(edge.target), query)
            for edge in graph.out(duty.id, "on_breach")
        ):
            continue
        causes = [
            graph.node(e.source)
            for e in graph.into(duty.id, "on_breach")
            if e.attrs.get("scope") == "duty"
        ]
        if query.failed_verb:
            causes = [c for c in causes if not _later_command(graph, c, duty, query)]
        if causes and plain and score < best:
            continue
        known = [c for c in causes if c.id in ids]
        replaced = False
        relevant = False
        for cause in known or causes:
            if not _can_miss(graph, cause, query):
                continue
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


def _cap_recipient(graph: ContractGraph, duty: Node, payee: str) -> tuple[str, ...] | None:
    """Use a payment link or a recipient stated in the same liability clause."""
    if {edge.target for edge in graph.out(duty.id, "bound")} == {payee}:
        return None
    links = graph.out(duty.id, "owed_to")
    if links and not any(edge.target == payee for edge in links):
        return None
    span = duty.spans[0]
    body = graph.documents[span.doc][span.start : span.end]
    names = graph._cached(_party_names)
    target, unclear = cap_questions.recipient(
        body, names, _names_pattern(names, body), statement=True
    )
    if unclear or (target and target != payee):
        return None
    if target or links:
        return ()
    if cap_questions.GENERAL.search(body):
        return ("This shared limit does not name a recipient. Check whether it applies.",)
    return None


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


_GOAL: Final = (
    r"\bwith\s+(?:an?|the)\s+(?:non[-\s]?binding\s+)?(?:goal|objective|aim|target)\s+(?:of|to)\s+"
)
_GOAL_START: Final = re.compile(_GOAL, re.I)
_GOAL_BEFORE: Final = re.compile(
    _GOAL + r"(?:(?!(?:and|or|but|if|unless|shall|must|may|will)\b)[\w'-]+\s+){0,9}$", re.I
)


def _time_context(graph: ContractGraph, duty: Node, edge: Edge) -> str | None:
    """Check the local use, since a choice or a goal may precede a stated limit."""
    node = graph.node(edge.target)
    spans = edge.evidence if edge.rule == "defined_term" else node.spans
    before, words, after = "", node.label, ""
    if spans and duty.spans and duty.spans[0].contains(spans[0]):
        place, home = spans[0], duty.spans[0]
        text = graph.documents[place.doc]
        before = text[max(home.start, place.start - 140) : place.start]
        words = text[place.start : place.end]
        after = text[place.end : min(home.end, place.end + 140)]
    if _GOAL_BEFORE.search(before) or _GOAL_START.match(words):
        limit = f"“{words}”" if len(words) <= 80 else "this time"
        return f"The contract describes {limit} as a goal. The time filter leaves it out."
    if competing_time(before, words, after):
        return "Check which deadline applies. The time filter leaves out competing limits."
    return None


def _within(
    graph: ContractGraph, duty: Node, edge: Edge, limit: Length, strict: bool
) -> tuple[str, ...] | None:
    """Return () for a definite fit, notes for a possible fit and None otherwise."""
    if edge.kind != "due" or edge.source != duty.id:
        return None
    node = graph.node(edge.target)
    if edge.attrs.get("relation") in ("after", "not_before"):
        return None  # "after the Delivery Period" does not set an upper limit
    if node.attrs.get("relation") not in _TIME_LIMITS or (length := _length(node)) is None:
        return None
    if _time_context(graph, duty, edge):
        return None
    fit = length.fits(limit, strict=strict)
    if fit == "yes":
        return ()
    if fit == "depends":
        wording = "under" if strict else "within"
        return (f"Whether {length} is {wording} {limit} depends on the calendar.",)
    return None


def _fits(
    graph: ContractGraph, duty: Node, limit: Length, strict: bool, scope: Scope
) -> tuple[str, ...] | None:
    """Prefer any definite match to the first match that depends on the calendar."""
    possible = None
    for edge in graph.out(duty.id, "due"):
        fit = _within(graph, duty, edge, limit, strict)
        if fit is None or (scope.deadline and not scope.deadline(duty, edge)):
            continue
        if fit == ():
            return ()
        if possible is None:
            possible = fit
    return possible


_DATE_OPTION: Final = re.compile(r"\b(?:earlier|later)\s+of\b|\bwhichever\b|\bor\b", re.I)
_DATE_CUE: Final = re.compile(r"\bon\s+or\s+(?:before|prior\s+to|by)\b", re.I)
_FIXED_DAY: Final = re.compile(
    r"(?:(?:on|by|before|prior\s+to|not?\s+later\s+than)\s+)?(?:the\s+)?"
    r"(?:date\s+of\s+)?(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day,?\s+)?",
    re.I,
)
_RELATIVE_DATE: Final = re.compile(
    rf"\b(?:{TIME_UNIT})s?\s+(?:(?:before|prior\s+to|after|following|from|of)\s+(?:the\s+)?)?$",
    re.I,
)
_OR_EARLIER: Final = re.compile(r"\b(?:or|(?:earlier|later)\s+of)\s+$", re.I)
_OR_LATER: Final = re.compile(r"\s*,?\s*(?:or|whichever)\b", re.I)


def _last_day(graph: ContractGraph, duty: Node, link: Edge) -> date | None:
    """Return a fixed deadline, leaving out dates that anchor a window or an alternative."""
    node = graph.node(link.target)
    raw = node.attrs.get("date")
    relation = link.attrs.get("relation", node.attrs.get("relation"))
    # A ban on paying before a named date makes it the first allowed day.
    # Older graphs can still have a "before" edge for this case.
    if relation == "before" and duty.attrs.get("kind") == "prohibition":
        return None
    # For a clock cutoff the written day can still qualify at day resolution,
    # even though "before 5pm" is not a strict limit on the day itself.
    if (
        raw is None
        and relation == "before"
        and node.attrs.get("caution") == CHECK_CLOCK
        and CLOCK.search(node.label)
        and (written := read_date(node.label))
        and not read_date(node.label[written[1][1] :])
    ):
        raw = written[0].isoformat()
    if (
        not isinstance(raw, str)
        or relation not in ("by", "on", "before")
        or node.attrs.get("value") is not None
        or node.attrs.get("unit") is not None
    ):
        return None
    try:
        day = date.fromisoformat(raw)
    except ValueError:
        return None
    label = _DATE_CUE.sub("by", node.label)
    if day.isoformat() != raw or _DATE_OPTION.search(label) or _time_context(graph, duty, link):
        return None
    clock = bool(CLOCK.search(label))
    # 'On the last day of the period beginning May 1' does not fall on May 1.
    if (
        (literal := read_date(label))
        and not clock
        and not _FIXED_DAY.fullmatch(label, 0, literal[1][0])
    ):
        return None
    # Some readers stop the deadline at the first date, before "or ...".
    span = link.evidence[0] if link.rule == "defined_term" and link.evidence else node.spans[0]
    home = duty.spans[0]
    if home.doc == span.doc and home.start <= span.start < home.end:
        text = graph.documents[home.doc]
        lead = text[max(home.start, span.start - 80) : span.start]
        if _OR_EARLIER.search(lead) or _OR_LATER.match(text, span.end, home.end):
            return None
        if relation == "before" and _RELATIVE_DATE.search(lead):
            return None
        if link.rule == "defined_term":
            clock |= bool(CLOCK.search(lead))
    return last_day(day, before=relation == "before" and not clock)


def _due_by(graph: ContractGraph, duty: Node, cutoff: date) -> tuple[str, ...] | None:
    """Require at least one qualifying date and identify it in a longer schedule."""
    links = graph.out(duty.id, "due")
    dates = [
        day.isoformat() for link in links if (day := _last_day(graph, duty, link)) and day <= cutoff
    ]
    if not dates:
        return None
    if len(links) == 1:
        return ()
    return (f"The calendar cutoff matched {_and(dict.fromkeys(dates))}.",)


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
    for edge in graph.out(duty.id, "due"):
        node = graph.node(edge.target)
        if node.attrs.get("relation") != "at_least_before" or not (length := _length(node)):
            continue
        if _time_context(graph, duty, edge):
            continue
        if length == wanted:
            return True
        if {length.unit, wanted.unit} in ({"week", "day"}, {"month", "year"}) and (
            length.fits(wanted) == wanted.fits(length) == "yes"
        ):
            return True
    return False


def _time_caution(graph: ContractGraph, duty: Node, edge: Edge) -> str | None:
    node = graph.node(edge.target)
    if node.attrs.get("value") is not None and _length(node) is None:
        return "Check the deadline. The time filter cannot resolve this interval."
    warning = node.attrs.get("caution")
    has_limit = node.attrs.get("value") is not None or node.attrs.get("date") is not None
    if has_limit and not warning:
        return _time_context(graph, duty, edge)
    return str(warning) if warning else None


def _quote(graph: ContractGraph, span: Span, clause: str | None = None) -> Quote:
    return Quote(graph.quote(span), span, clause)


def _clause_label(graph: ContractGraph, node_id: str) -> str | None:
    return citation(graph, graph.clause_of(node_id))


_PRICE_GROUPS: Final = frozenset(
    {
        "price_table",
        "rate_list",
        "fee_list",
        "instalments",
        "defined_limits",
        "single_price",
        "named_price",
    }
)


def _quotes(graph: ContractGraph, edges: list[Edge]) -> tuple[Quote, ...]:
    # A condition has no clause of its own: it sits in its duty's clause.
    out = []
    tables: set[Span] = set()
    for edge in edges:
        span = graph.node(edge.target).spans[0]
        if edge.rule in _PRICE_GROUPS and edge.evidence and edge.evidence[-1].contains(span):
            # One quotation keeps the headings and row names with their values.
            span = edge.evidence[-1]
            if span in tables:
                continue
            tables.add(span)
        label = _clause_label(graph, edge.target) or _clause_label(graph, edge.source)
        if edge.rule == "named_price" and edge.attrs.get("via") in graph:
            label = citation(graph, graph.node(edge.attrs["via"]))
        out.append(_quote(graph, span, label))
    return tuple(out)


def _condition_times(graph: ContractGraph, duty: Node) -> tuple[ConditionTime, ...]:
    times = []
    for edge in graph.out(duty.id, "condition_time"):
        span = graph.node(edge.target).spans[0]
        label = _clause_label(graph, edge.target) or _clause_label(graph, duty.id)
        context = edge.evidence[0] if edge.evidence else span
        times.append(
            ConditionTime(
                str(edge.attrs.get("kind", "if")),
                _quote(graph, span, label),
                _quote(graph, context, label),
            )
        )
    return tuple(sorted(times, key=lambda t: t.quote.span))


def _names(graph: ContractGraph, duty_id: str) -> tuple[str, ...]:
    return tuple(n.label for n in graph.targets(duty_id, "bound"))


def _role_condition(graph: ContractGraph, edge: Edge, query: Query | None) -> tuple[Quote, ...]:
    """Show the condition on a role only when the definition is in scope."""
    where = edge.attrs.get("role_condition")
    if not where or not edge.evidence:
        return ()
    place = Span(edge.evidence[0].doc, *where)
    if place not in edge.evidence:
        return ()
    clause = min(
        (c for c in graph.nodes("clause") if c.spans and c.spans[0].contains(place)),
        key=lambda c: c.spans[0].end - c.spans[0].start,
        default=None,
    )
    if query and not Scope(graph, query.clause, query.passages).includes(place, clause):
        return ()
    return (_quote(graph, place, citation(graph, clause)),)


def _matched_rows(
    graph: ContractGraph, duty: Node, query: Query, prices: list[Edge], due: list[Edge]
) -> list[Span]:
    """Single out a row only if its own deadline definitely meets the requested limit."""
    if query.ahead or not (query.within or query.due_by):
        return []
    times = []
    for link in due:
        if query.within and (
            _within(graph, duty, link, query.within, query.strict_within) != ()
            or _time_caution(graph, duty, link)
        ):
            continue
        if query.due_by and not ((day := _last_day(graph, duty, link)) and day <= query.due_by):
            continue
        # A defined date can be elsewhere. Look for the use in the row.
        if link.rule == "defined_term" and link.evidence:
            times.append(link.evidence[0])
        else:
            times.append(graph.node(link.target).spans[0])
    return price_lists.matching_rows(graph, prices, times) if times else []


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
    *,
    query: Query | None = None,
    deadline: DeadlineFilter | None = None,
) -> Match:
    clause = graph.clause_of(duty.id)
    first = graph.into(clause.id, "overrides") if clause else []
    if len(first) > 1:
        # JSON groups links by source, so incoming links can change order on reload.
        first.sort(key=lambda e: (graph.node(e.source).spans[0], e.source))
    bound = graph.out(duty.id, "bound")
    due = graph.out(duty.id, "due")
    amounts = graph.out(duty.id, "amount")
    review = duty.attrs.get("price_review")
    price_section = duty.attrs.get("price_section")
    cautions = [_time_caution(graph, duty, edge) for edge in due]
    context: tuple[Quote, ...] = ()
    if bound and (role := bound[0].attrs.get("role")):
        cautions.append(
            f"Check which party acts as “{role}” here. The role can vary by transaction."
        )
        context = _role_condition(graph, bound[0], query)
    if review:
        cautions.append(str(duty.attrs["price_note"]))
    cautions.extend(str(c) for e in amounts if (c := graph.node(e.target).attrs.get("caution")))
    notes = (*notes, *dict.fromkeys(note for note in cautions if note))
    used = [e.confidence for e in due] + [max((e.confidence for e in bound), default=1.0)]
    rows: list[Span] = []
    if group := [e for e in amounts if e.rule in _PRICE_GROUPS]:
        used.append(min(e.confidence for e in group))
        table = "Read the table headings and rows together to identify the applicable figures."
        notes = (*notes, *dict.fromkeys(str(e.attrs.get("caution", table)) for e in group))
        if query and any(e.rule == "instalments" for e in group):
            selected = [e for e in due if deadline(duty, e)] if deadline else due
            rows = _matched_rows(graph, duty, query, group, selected)
            if query.within and query.due_by and not rows:
                notes = (
                    *notes,
                    "Different instalments may meet the two time limits. Check each row.",
                )
    look = look or Look(graph)
    remedies = _remedies(graph, duty, look, confirm) if breach else ()
    lost = breach and not any(c.stated and c.scope != "agreement" for c in remedies)
    shown = [c.quote.span for c in remedies]
    places = look.after_failure(duty) if lost else []
    places = [p for p in places if not any(p[0].overlaps(s) for s in shown)]
    action = duty.attrs.get("action") if duty.attrs.get("joined") else None
    label = citation(graph, clause)
    return Match(
        duty=duty.id,
        kind=str(duty.attrs["kind"]),
        who=_names(graph, duty.id),
        quote=_quote(graph, duty.spans[0], label),
        matched_action=_quote(graph, Span(duty.spans[0].doc, *action), label) if action else None,
        deadlines=_quotes(graph, due),
        condition_times=_condition_times(graph, duty),
        related=context,
        amounts=_quotes(graph, amounts),
        price_review=_quote(
            graph,
            Span(duty.spans[0].doc, *review),
            citation(graph, graph.node(price_section))
            if price_section and price_section in graph
            else label,
        )
        if review
        else None,
        matched_instalments=tuple(_quote(graph, row, label) for row in rows),
        conditions=_quotes(graph, graph.out(duty.id, "if")),
        exceptions=_quotes(graph, graph.out(duty.id, "unless")),
        gives_way_to=tuple(
            _quote(graph, graph.node(e.source).spans[0], citation(graph, graph.node(e.source)))
            for e in first
        ),
        consequences=remedies,
        confidence=round(min([duty.confidence, *used]), 3),
        notes=notes,
        look_at=tuple(_quote(graph, span, label) for span, label in places),
    )


def _remedies(
    graph: ContractGraph, duty: Node, look: Look, confirm: Confirm | None
) -> tuple[Consequence, ...]:
    """Read duty, clause and agreement remedies in that order."""
    remedies = [_consequence(graph, e) for e in graph.out(duty.id, "on_breach")]
    remedies = _with_next_sentence(graph, duty, remedies, look)
    remedies = _with_named(graph, duty, remedies)
    if confirm:
        remedies = _read_by_model(graph, duty, remedies, look, confirm)
    remedies = _with_any_breach(graph, duty, remedies)
    order = {"duty": 0, "clause": 1, "agreement": 2}
    remedies.sort(key=lambda c: (order.get(c.scope, 3), -c.confidence))
    return tuple(remedies)


def _add_remedies(graph: ContractGraph, answer: Answer, confirm: Confirm | None) -> Answer:
    """Add evidence to the matched actions without broadening the search."""
    query = replace(answer.query, show_remedies=True)
    if query.consequences or query.caps or not (answer.matches or answer.unnamed):
        return replace(answer, query=query)
    look = Look(graph)

    def include(match: Match) -> Match:
        if match.kind not in ("obligation", "prohibition"):
            return match
        remedies = _remedies(graph, graph.node(match.duty), look, confirm)
        return replace(match, consequences=remedies)

    return replace(
        answer,
        query=query,
        matches=tuple(map(include, answer.matches)),
        unnamed=tuple(map(include, answer.unnamed)),
    )


def _with_next_sentence(
    graph: ContractGraph, duty: Node, remedies: list[Consequence], look: Look
) -> list[Consequence]:
    """Add what the next sentence says of a failure: "Failure to do so will ..."."""
    found = look.next_says(duty)
    if found is None or breach_refs.denies_remedy(graph.quote(found[0])):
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
    so a clause about money unpaid is only offered to check. A condition such as
    nonreceipt of a notice also leaves open whether a duty was actually broken.
    """
    out = list(remedies)
    doc = duty.spans[0].doc
    home = f"doc:{doc}"
    for data in graph.node(home).attrs.get("named_remedies", ()) if home in graph else ():
        if duty.id not in data["duties"]:
            continue
        span, trigger = Span(doc, *data["place"]), Span(doc, *data["trigger"])
        same = _same_remedy(out, span, trigger)
        rule = MAYBE_NAMES_DUTY if data["how"] in {"unpaid", "event"} else NAMES_DUTY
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

    These do not need a second reading. If a model already rejected this very link,
    keep that answer even when the same words also match a general rule.
    """
    own = duty.spans[0]
    place = duty.attrs.get("action")
    said = graph.quote(own)
    act = graph.documents[own.doc][place[0] : place[1]] if place else said
    bound = graph.out(duty.id, "bound")
    bearers = [e.target for e in bound]
    roles = {str(e.attrs.get("role", "")) for e in bound}
    role = next(iter(roles)) if len(roles) == 1 else ""
    out = list(remedies)
    home = f"doc:{own.doc}"
    for data in graph.node(home).attrs.get("remedies", ()) if home in graph else ():
        remedy = from_data(data)
        covers = remedy.covers(
            (own.start, own.end),
            str(duty.attrs["kind"]),
            bearers,
            graph.documents[own.doc],
            act,
            role=role,
        )
        if covers is False:
            continue
        span = Span(own.doc, remedy.start, remedy.end)
        trigger = Span(own.doc, *remedy.trigger)
        rule = (
            LATE_PAYMENT if remedy.late and covers else ANY_BREACH if covers else MAYBE_ANY_BREACH
        )
        scope = "duty" if remedy.late else "clause" if remedy.within else "agreement"
        same = _same_remedy(out, span, trigger)
        for i in same:
            item = out[i]
            if covers and not item.stated and item.confirmed is not False:
                # A shared word might have suggested a single duty. It is the
                # wider trigger that now supports the answer and sets its scope.
                why = item.why
                if not any(q.span.contains(trigger) for q in why):
                    why = (*why, _quote(graph, trigger, _innermost(graph, trigger)))
                out[i] = replace(item, rule=rule, scope=scope, certain=True, why=why)
        if not same:
            label = _innermost(graph, trigger)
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
    indemnity = indemnities.evidence(graph, edge, remedy)
    explicit = edge.rule in {
        "audit_adjustment",
        "service_credit",
        "unremitted",
        "maintained_standard",
        "defined_work",
    } and edge.attrs.get("certain")
    complete_decision = (
        edge.rule in {"filing_refusal", "grant_recovery"}
        and edge.attrs.get("certain")
        and edge.evidence
        and remedy.spans[0].contains(edge.evidence[0])
        and len(graph.out(remedy.id, "if")) == 1
        and not graph.out(remedy.id, "unless")
        and not graph.quote(remedy.spans[0]).rstrip().endswith(("(", ":", ","))
    )
    ends_with_trigger = (
        edge.rule in {"restrained_party", "caused_damage", "reconnection"}
        and edge.attrs.get("certain")
        and edge.evidence
        and not graph.out(edge.source, "unless")
        and not graph.out(edge.source, "if")
        and graph.quote(remedy.spans[0]).rstrip(" .").endswith(graph.quote(edge.evidence[0]))
    )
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
        why=tuple(
            _quote(graph, s, clause if remedy.spans[0].contains(s) else _innermost(graph, s))
            for s in indemnity or edge.evidence
        ),
        rule=NAMES_DUTY
        if indemnity
        or explicit
        or complete_decision
        or ends_with_trigger
        or duty_terms.names_duty(graph, edge, remedy)
        else edge.rule,
        confidence=edge.confidence,
        certain=bool(edge.attrs.get("certain", True)),
    )


# "We'll pay it within 14 days": what "it" is stands in the duty before.
_ACT_ON_IT: Final = re.compile(
    r"\W*+(?:\S+\s+){1,5}?(?:pay|send|return|deliver|keep|give|complete|do|sign|repay|provide)\s+"
    r"(?:it|them)\b",
    re.I,
)
_PART_OF_IT: Final = re.compile(r"\b(?:any|some|all|part|none)\s+of\s+(?:it|them)\b", re.I)


class _Index:
    """How well each duty's words cover a topic."""

    def __init__(self, graph: ContractGraph) -> None:
        # Headings, conditions and the terms used in a list often repeat.
        stems = lru_cache(maxsize=128)(subject)
        self.words: dict[str, dict[str, float]] = {}
        self.actors: dict[str, set[str]] = {}
        self.failures: dict[str, list[str]] = {}
        self.payment_conditions: set[str] = set()
        before: Node | None = None
        for duty in graph.nodes("duty"):
            # A quote can start at a shared actor and run across other
            # promises. Search this action, not every earlier one it quotes.
            span = duty.spans[0]
            joined = duty.attrs.get("joined")
            action = duty.attrs.get("action") if joined else None
            text = graph.quote(Span(span.doc, *action) if action else span)
            words = dict.fromkeys(stems(text), 1.0)
            if "remit" in words and _remits(graph, duty):
                words["pay"] = words["payment"] = 1.0
            if bearer := duty.attrs.get("bearer"):
                actor = stems(graph.quote(Span(span.doc, *bearer)))
                self.actors[duty.id] = actor
                words.update(dict.fromkeys(actor, 1.0))
            if joined:
                for timing in duty.attrs.get("timing", ()):
                    words.update(dict.fromkeys(stems(graph.quote(Span(span.doc, *timing))), 1.0))
                for part in graph.targets(duty.id, "unless"):
                    words.update(dict.fromkeys(stems(part.label), 1.0))
            for part in graph.targets(duty.id, "if"):  # it may stand above a list of duties
                words |= dict.fromkeys(stems(part.label), 1.0)
                if FAILURE.search(part.label):
                    if _states_failure(part.label):
                        self.failures.setdefault(duty.id, []).append(part.label)
                    else:
                        self.payment_conditions.add(duty.id)
            if (
                before is not None
                and not joined
                and (_ACT_ON_IT.match(text) or _PART_OF_IT.search(text))
            ):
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
        self.duties = tuple(graph.node(key) for key in self.words)
        self.by_word: dict[str, list[int]] = {}
        for i, terms in enumerate(self.words.values()):
            for word in terms:
                self.by_word.setdefault(word, []).append(i)

    def candidates(self, topic: frozenset[str]) -> Iterable[Node]:
        """Yield duties that can score above zero, in the original order."""
        return (self.duties[i] for i in matching_positions(self.by_word, topic))

    def mentions(self, key: str, topic: frozenset[str]) -> bool:
        """Check for words in the duty beyond the party and surrounding context."""
        words = self.words[key]
        actor = self.actors.get(key, set())
        return any(
            words.get(term) == 1.0 and term not in actor
            for word in topic
            for term in (word, *RELATED.get(word, ()))
        )

    def weight(self, word: str) -> float:
        # A word that no duty uses still counts: it is what the contract may not cover.
        forms = {word, *RELATED.get(word, ())}
        seen = max(len(self.by_word.get(f, ())) for f in forms)
        return log(1 + len(self.duties) / (seen + 0.5))

    def score(self, duty_id: str, topic: frozenset[str]) -> float:
        words = self.words[duty_id]
        actor = self.actors.get(duty_id)
        # Without a parties clause, "Buyer" can remain in the topic. It
        # answers "what must Buyer do?" but cannot alone answer "pay what?".
        if (
            actor
            and not actor.isdisjoint(topic)
            and (rest := topic - actor)
            and not self.cover(words, rest)
        ):
            return 0.0
        return self.cover(words, topic)

    def cover(self, words: Mapping[str, float], topic: frozenset[str]) -> float:
        """How much of a topic some words cover."""
        got = total = 0.0
        for word in topic:
            weight = self.weight(word)
            if word == "pay" and len(topic) > 1:
                weight /= 2  # what is paid for says more than that something is paid
            total += weight
            direct = words.get(word, 0.0)
            if direct < 1.0 and word in FORMS:
                for form in FORMS[word]:
                    direct = max(direct, words.get(form, 0.0))
            if direct < 0.75:
                for near in SYNONYMS.get(word, ()):
                    direct = max(direct, 0.75 * words.get(near, 0.0))
            got += weight * direct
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
            |miss(?:es)?|slips?|breach\w*|lapses?|leaks?)\b
      | (?:what|anything)\s+follows | penalt\w+ | consequences?
      | (?:is|are|we['\u2019]?re|be)\s+late\b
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
_YES_NO: Final = r"(?:can|may|could|must|shall|do|does|is|are|am)"
_ACTOR: Final = r"(?:the\s+)?(?:it|we|I)"
_ACT_PHRASE: Final = (
    r"\s+(?P<act>(?:(?:ever|also|still|legally|lawfully|immediately|knowingly|annually)\s+)?"
    r"(?!access\s+to\b)(?P<verb>[^\W\d_]+)\b)"
)
_DIRECT_ACT: Final = re.compile(
    rf"^\s*(?:(?:can|may|could|must|shall)\s+{_ACTOR}"
    rf"|(?:do|does|will)\s+{_ACTOR}(?=\s+pay\b)"
    rf"|(?:do|does)\s+{_ACTOR}\s+(?:have|need)\s+to"
    rf"|(?:is|are|am)\s+{_ACTOR}\s+(?:allowed|permitted|entitled|required|obliged|obligated)\s+to)"
    rf"{_ACT_PHRASE}",
    re.I,
)
_OPEN_REQUIREMENT: Final = re.compile(
    rf"^\s*(?:who\s+(?:must|shall)|what\s+(?:must|shall)\s+{_ACTOR}){_ACT_PHRASE}",
    re.I,
)
_OPEN_PERMISSION: Final = re.compile(
    rf"^\s*(?:who\s+(?:can|may|could)|what\s+(?:can|may|could)\s+"
    rf"(?P<holder>{_ACTOR}|you|they)){_ACT_PHRASE}",
    re.I,
)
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
    r"|defaults?|answers?|responds?|repl(?:y|ies)|(?:gives?|sends?|provides?)\s+a\s+response)"
)
_TASKS: Final = r"(?:obligations?|dut(?:y|ies)|responsibilit(?:y|ies))"
_RIGHTS: Final = r"(?:rights?|permissions?)"
_LIST_NOUN: Final = rf"(?:{_TASKS}|{_RIGHTS}|prohibitions?|exemptions?|deadlines?)"
_OWN: Final = rf"(?:\w+\s+)?{_LIST_NOUN}"
_APPLY: Final = r"(?:(?:fall|land)s?\s+(?:on|to)|appl(?:y|ies)\s+to|binds?)"
_ASSIGNED: Final = re.compile(
    rf"\b({_LIST_NOUN}|jobs?|tasks?)\s+{_APPLY}\s+(?:the\s+)?(it|me|us)\b", re.I
)
# The asker or the party named is on the receiving side.
_TO_RECIPIENT: Final = (
    r"(?:paid|given|told|sent|notified|informed|reimbursed|refunded|credited|protected|"
    r"indemnified|compensated)"
)
_IS_OWED: Final = re.compile(
    r"\bow(?:e|es|ed)\b|\b(?:gets?|receives?|expect|claim|entitled)\b|\b(?:for|to)\s+us\b"
    rf"|\bbe\s+{_TO_RECIPIENT}\b|\bprotect",
    re.I,
)
# “What if Pike is not sent the report?” can be about Orla's duty to send
# it to Pike. “What if Pike has not sent the report?” asks about Pike's.
_NOT_RECEIVED: Final = re.compile(
    r"\b(?:never|cannot|not|\w+n['\u2019]t|fail(?:s|ed)?\s+to)\s+"
    rf"(?:gets?|got|receive[ds]?|(?:be|been)\s+{_TO_RECIPIENT})\b"
    rf"|\b(?:is|are|am|was|were)(?:n['\u2019]t|\s+(?:not|never))\s+{_TO_RECIPIENT}\b",
    re.I,
)
_NEGATIVE: Final = (
    r"(?:not|never)\b(?!\s+(?:only|before|prior\s+to"
    r"|(?:more|less|later|earlier|fewer|sooner)\s+than)\b)"
)
_NOT_DO: Final = re.compile(
    r"^\W*(?:what|which|who)\b[^?]*?\b(?:(?:must|shall|may|can|should|is|are|needs?\s+to)\s+"
    rf"(?:\S+\s+){{0,6}}?{_NEGATIVE}"
    r"|(?:must|ca|should|is|are)n['\u2019]t\b|cannot\b|prohibited|forbidden|barred)",
    re.I,
)
_NOT_REQUIRED: Final = re.compile(
    rf"^\W*(?:what|which|who)\b[^?]*?\b(?:need\s+(?:(?!to\b)\S+\s+){{0,6}}?{_NEGATIVE}"
    r"|needn['\u2019]t\b|(?:(?:not|never)\s+|(?:is|are|does|do)n['\u2019]t\s+(?:\S+\s+){0,6}?)"
    r"(?:(?:be\s+)?(?:required|obliged|obligated)|(?:need|have)\s+to)\b)",
    re.I,
)
_MAY_DO: Final = re.compile(
    r"^\W*(?:what|which)\s+(?:\w+\s+){0,2}?(?:(?:may|can|could)\b"
    r"|(?:is|are)\s+(?:permitted|allowed)\s+for\b"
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
_LISTS: Final = (
    (_OBLIGATIONS, _MUST),
    (_PERMISSIONS, _MAY),
    (re.compile(r"\bprohibitions?\b", re.I), _MUST_NOT),
    (re.compile(r"\bexemptions?\b", re.I), _NEED_NOT),
)
_CATEGORY: Final = {
    "obligations": _MUST,
    "duties": _MUST,
    "prohibitions": _MUST_NOT,
    "bans": _MUST_NOT,
    "permissions": _MAY,
    "rights": _MAY,
    "exemptions": _NEED_NOT,
}
_LABEL: Final = "(?:" + "|".join(_CATEGORY) + ")"
_CATEGORY_LIST: Final = re.compile(
    rf"(?:(?:(?:list|show|give)(?: me| us)?|what are)(?: all)?(?: the)? "
    rf"(?P<items>{_LABEL}(?:(?:, |,? and ){_LABEL})*)"
    rf"|(?:what|which) (?P<single>{_LABEL}) (?:are there|apply))"
)
_ACTIVITY: Final = re.compile(
    r"(?:what is|(?:what|which) (?:activities|actions|practices) are) "
    r"(?P<status>(?:not )?(?:allowed|permitted)|banned|prohibited|forbidden)"
)
_CONTRACT_ACT: Final = re.compile(
    r"what does (?:this|the) (?:contract|agreement) (allow|permit|prohibit|forbid|ban)"
)
_AGREEMENT: Final = re.compile(
    r"^(?:under|in) (?:this|the) (?:contract|agreement),? "
    r"| (?:in|under|by|of) (?:this|the) (?:contract|agreement)$"
)


def _category_request(question: str) -> Query | None:
    """Recognise an explicit request for rules by kind without an actor or a topic.

    Check the entire request before removing any party names or dates. Neither
    “what must I do?” nor “what is prohibited on Friday?” asks for every ban.
    """
    if not _LIST.match(question) and not question.lstrip().lower().startswith(("under ", "in ")):
        return None
    clause, text = read_clause(question)
    text = " ".join(text.lower().split()).strip(" .!?")
    text = _AGREEMENT.sub("", text)
    if clause:
        text = re.sub(r"^(?:in|under) *,? *| (?:in|under)$", "", text)
    if match := _CATEGORY_LIST.fullmatch(text):
        items = match["items"] or match["single"]
        kinds = frozenset[str]().union(*(_CATEGORY[name] for name in re.findall(_LABEL, items)))
    elif match := _ACTIVITY.fullmatch(text):
        kinds = _MAY if match["status"] in ("allowed", "permitted") else _MUST_NOT
    elif match := _CONTRACT_ACT.fullmatch(text):
        kinds = _MAY if match[1] in ("allow", "permit") else _MUST_NOT
    elif text in ("what must not be done", "what must never be done"):
        kinds = _MUST_NOT
    else:
        return None
    return Query(kinds=kinds, clause=clause)


_EXEMPT: Final = re.compile(r"\bexempt(?:ed)?\s+from(?:\s+doing\b)?", re.I)
_ACTIONS: Final = re.compile(
    r"^(\W*(?:what|which))\s+actions?(?=\s+(?:is|are)\s+(?:permitted|allowed|forbidden|prohibited)\b)",
    re.I,
)
# Separate “without the Owner's approval” from the act being approved.
# Other uses of “without”, e.g. “terminate without cause”, describe the act.
_APPROVAL: Final = r"(?:permission|consent|approval|authori[sz]ation)"
_MY_APPROVAL: Final = re.compile(r"without\s+(my|our)\b", re.I)
_CONDITION: Final = re.compile(
    rf"\b(?:if|when|unless|without(?=\s+(?:[\w.'\u2019&-]+\s+){{0,8}}{_APPROVAL}\b))\b", re.I
)
_NOT_DONE: Final = re.compile(rf"\b(?:{_NEGATIVE}|fail(?:s|ed)?\b|cannot\b|\w+n['\u2019]t\b)", re.I)
_BANS: Final = re.compile(r"\b(?:prohibited|barred|forbidden|permitted|doing)\b", re.I)
_ALLOWED: Final = re.compile(r"\b(?:permitted|entitled|free)(?=\s+(?:to|for)\b)", re.I)
_ANY_BREACH: Final = frozenset(content("breach breaches breached fail fails failed default cannot"))
_FAIL: Final = frozenset(content("fail fails failed cannot"))
_ROLE_ASKED: Final = re.compile(
    rf"\b{_HELPS}\s+(?:the|an?)\s+(?!upper\s+limits?\b)"
    r"((?-i:[a-z])\w+(?:er|or|[^f]ee|lord|ant|ist|ian))\s+"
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
    show_remedies: bool = False,
) -> Answer:
    """Answer a plain question. ``asked_by`` is the party id that "we" stands for.

    ``show_remedies`` adds the remedies linked to the resulting obligations and bans.
    ``confirm`` reads each remedy that may follow from a breach. See ``by_asking``.
    """
    _check_party(graph, asked_by)
    names = graph._cached(_party_names)
    query, question = _interpret(question, names, asked_by)
    answer = _answer_question(graph, query, question, names, confirm)
    return _add_remedies(graph, answer, confirm) if show_remedies else answer


def _check_question(
    graph: ContractGraph, query: Query, question: str, names: _PartyNames
) -> tuple[Query, str, str]:
    """Keep refusals that would otherwise look like a valid, often unlimited search."""
    if (
        query.refusal
        or query.calendar_problem
        or query.event_problem
        or (not query.topic and not query.party and _category_request(question) == query)
        or (
            not query.condition
            and isinstance(query.receipt, _Receipt)
            and (query.receipt.problem or not query.party)
        )
        or (query.ambiguous_party and receipt_questions.CUE.search(question))
    ):
        return query, "", ""
    if stranger := _stranger(graph, read_clause(question)[1], names):
        reason = f'"{stranger}" was not found in this contract. It may use another name.'
        issue = _Refusal(reason, suggest=not query.ambiguous_party)
        return replace(query, refusal=issue), "", ""
    if query.ambiguous_party:
        return query, "", ""
    command, condition = _command_and_condition(" ".join(question.split()), names)
    asked = _question_part(command)
    if unused := _unused_limit(asked, query):
        reason = f'The time limit "{unused}" could not be used to search the contract.'
        return replace(query, refusal=_Refusal(reason)), "", ""
    if condition and query.within:
        # A second duration or separate if-clause must not replace the
        # starting event of the first deadline with a broader topic search.
        remaining = _time_limit(asked)[2]
        if _time_limit(remaining)[0] or deadline_questions.split(asked)[1]:
            reason = "Ask about one time limit and its starting event at a time."
            return replace(query, refusal=_Refusal(reason)), "", ""
        if (
            deadline_questions.relative(condition)
            and _NOT_DONE.search(remaining)
            and query.kinds not in (_MUST_NOT, _NEED_NOT)
        ):
            reason = "Specify whether the act is forbidden or excused."
            return replace(query, refusal=_Refusal(reason)), "", ""
    if query.caps and query.condition is None:
        return query, "", ""
    if not (
        query.topic or query.within or query.ahead or query.due_by or query.clause or query.payee
    ):
        if not query.party:
            reason = "The question names no party, time limit or topic to look for."
            return replace(query, refusal=_Refusal(reason)), "", ""
        if query.kinds == ALL_KINDS and not _MUST_ASK.search(question):
            reason = "The question could not be matched to anything specific."
            return replace(query, refusal=_Refusal(reason)), "", ""
    if not (isinstance(query.receipt, _Receipt) or query.condition):
        if _WHEN.match(question) and (
            payment_questions.seeks_payment(query.topic)
            or (_MUST_ASK.search(question) and graph._cached(_has_deadlines))
        ):
            query = replace(query, prefer_dated=True)
        if not query.receipt and query.party and query.topic and _could_receive(query, asked):
            query = replace(
                query, recipient_fallback="two_party" if _IS_OWED.search(asked) else "named"
            )
    return query, asked, condition


def _has_deadlines(graph: ContractGraph) -> bool:
    """Skip redundant time preferences in graphs with no deadlines."""
    return next(graph.nodes("deadline"), None) is not None


def _answer_question(
    graph: ContractGraph,
    query: Query,
    question: str,
    names: _PartyNames,
    confirm: Confirm | None,
) -> Answer:
    """Keep the same name and time checks when replaying a conditional question."""
    query, asked, condition = _check_question(graph, query, question, names)
    if query.calendar_problem or query.event_problem or query.refusal:
        return _search(graph, query, None)
    if (
        not query.condition
        and isinstance(query.receipt, _Receipt)
        and (query.receipt.problem or not query.party)
    ):
        return find(graph, query)
    if query.ambiguous_party or (query.caps and query.condition is None):
        return _search(graph, query, None)
    if saved := query.condition:
        if not condition:
            return Answer(query, reason="The saved condition could not be read in this contract.")
        command_query = replace(query, topic=query.topic - saved.trigger_only, condition=None)
        search = _after_event if deadline_questions.relative(condition) else _conditioned
        answer = search(graph, command_query, asked, condition, names, confirm, saved.asked_by)
        return replace(answer, query=query)
    return find(graph, query, confirm=confirm)


def _asks_who_covers(command: str) -> bool:
    """Keep clause and time filters on an explicit request for a substitute payment."""
    if not payment_guarantees.REQUEST.search(command):
        return False
    body = _time_limit(_clause_command(command)[1])[2]
    return bool(
        payment_guarantees.REQUEST.fullmatch(payment_guarantees.without_timing(body).strip(" ,;?."))
    )


def _open_permission(command: str) -> re.Match[str] | None:
    """Keep a specific requested right separate from “What can we do if ...?”."""
    act = _OPEN_PERMISSION.match(command)
    if not act or act["verb"].lower() in {"be", "do", "have", "never", "not"}:
        return None
    return act


def _command_and_condition(question: str, names: Mapping[str, str | None]) -> tuple[str, str]:
    """Keep a condition separate from an explicit request for duties.

    “What must we do if Pike fails?” asks about us. “What happens if Pike
    fails?” asks about Pike. A second question about remedies stays intact.
    """
    cut = _CONDITION.search(question)
    if (
        cut
        and cut[0].lower() == "when"
        and re.match(rf"\s+(?:{_YES_NO}|will)\b", question[cut.end() :], re.I)
        and _WHEN.match(_clause_command(question)[1])
    ):
        # “When must Orla pay if Pike accepts?” asks when, then names a condition.
        cut = _CONDITION.search(question, cut.end())
    if not cut or _AND_IF_NOT.search(question):
        command, event = deadline_questions.split(question)
        if event and not cut and _time_limit(command)[0] and not _SEVERAL_LIMITS.search(question):
            return command, event
        return question, ""
    if (known := _names_pattern(names, question)) and any(
        name.start() <= cut.start() < name.end() and name[0] != cut[0]
        for name in re.finditer(rf"(?<!\w){known}(?!\w)", question, re.I)
    ):
        return question, ""
    if question[: cut.start()].strip():
        command = question[: cut.start()]
        condition = question[cut.start() :]
    elif main := re.search(
        rf",\s*(?=(?:what|which|who|list|show|{_YES_NO})\b)",
        question,
        re.I,
    ):
        command = question[main.end() :]
        condition = question[: main.start()]
    else:
        return question, ""
    if _asks_who_covers(command):
        return command, payment_guarantees.without_timing(condition)
    if payment_questions.DEBT.search(command) or re.search(
        r"\band\s+(?:what|who|which|how)\b", command, re.I
    ):
        return question, ""
    # A request for a specific right is about the named holder, even
    # when a different party's failure would trigger that right.
    masked = re.sub(rf"(?<!\w){known}(?!\w)", "it", command, flags=re.I) if known else command
    if failure_questions.asks_about_payment(masked, condition):
        # “What follows?” requests the effect of a positive payment.
        # The word “follows” need not appear in the contract itself.
        return "What happens", condition
    masked = _clause_command(masked)[1]
    # Keep an unfamiliar subject attached to the command too. Otherwise
    # a replay could attribute its requested act to the party in the event.
    start = re.match(rf"^\s*{_YES_NO}\s+(?:the\s+)?", masked, re.I)
    if (
        _REQUIRED.search(masked)
        or _NOT_REQUIRED.search(masked)
        or _NOT_DO.search(masked)
        or _DIRECT_ACT.match(masked)
        or _open_permission(masked)
        or receipt_questions.ASKS.match(masked)
        or _open_payment(masked)
        or (
            _WHEN.match(masked)
            and re.search(
                rf"\b(?:am|is|are|must|shall)\s+{_ACTOR}\s+(?:be\s+)?(?:owed|paid)\b", masked, re.I
            )
        )
        or (start and (_CAPITALS.match(masked, start.end()) or _ROLE_ASKED.match(masked)))
        or failure_questions.asks_permission(masked, condition)
        or (
            _LIST.match(command)
            and re.search(rf"\b(?:{_LIST_NOUN}|allowed|permitted|entitled|exempt)\b", command, re.I)
        )
    ):
        return command, condition
    return question, ""


def _event_actor(condition: str, names: Mapping[str, str | None]) -> tuple[str | None, str | None]:
    if not (known := _names_pattern(names, condition)):
        return None, None
    if re.match(r"without\s+", condition, re.I):
        # Look next to the permission, so a party merely receiving notice
        # elsewhere in the exception cannot be taken for the approver.
        match = re.search(
            rf"\b{_APPROVAL}\s+(?:of|from)\s+(?:the\s+)?({known})(?!\w|['\u2019]s)",
            condition,
            re.I,
        ) or re.match(
            rf"without\s+(?:the\s+)?({known})(?:['\u2019]s|(?<=s)['\u2019])?\s+"
            rf"(?:[\w-]+\s+){{0,4}}{_APPROVAL}\b",
            condition,
            re.I,
        )
    else:
        match = re.match(
            rf"^\s*(?:(?:if|when|unless)\s+)?(?:the\s+)?({known})(?!\w|['\u2019]s)",
            condition,
            re.I,
        )
    if match:
        actor = names.get(match[1].lower())
        return actor, match[1] if actor is None else None
    return None, None


def _event_payee(
    condition: str, names: Mapping[str, str | None], asked_by: str | None = None
) -> tuple[str | None, str | None]:
    """Identify who must receive the payment in a condition, separate from the command."""
    if not (target := payment_events.recipient(condition, _names_pattern(names, condition))):
        return None, None
    word = target["name"]
    party = asked_by if word.lower() in {"us", "me"} else names.get(word.lower())
    return party, word if party is None else None


def _event_words(condition: str, names: Mapping[str, str | None]) -> set[str]:
    words = _topic(_CONDITION.sub(" ", condition, count=1), names, False) - _FAIL
    if re.search(r"\blate\b", condition, re.I):
        words.add(stem("late"))
    return words


def _event_parties(
    condition: str, names: _PartyNames, asked_by: str | None
) -> tuple[str | None, set[str]]:
    """Separate the subject of the event from any other named participants."""
    actor, _ = _event_actor(condition, names)
    others, _ = _party_mentions(condition, names)
    if actor:
        others.discard(actor)
    elif asked_by and re.match(r"(?:if|when|unless)\s+(?:I|we)\b", condition, re.I):
        actor = asked_by
    if asked_by and _MY_APPROVAL.match(condition):
        actor = asked_by
    return actor, others


def _mandatory_action(
    query: Query,
    asked: str,
    names: _PartyNames,
    condition: str,
    actor: str | None,
    words: set[str],
) -> tuple[Query, str | None]:
    """Recover a specific mandatory act even in a previously saved condition."""
    if query.action_verb or query.payee or query.receipt or not query.topic or query.kinds != _MUST:
        return query, None
    command = _clause_command(asked)[1]
    if not _REQUIRED.search(command) or not _asks_directly(command):
        return query, None
    command = _command_time(command)[3]
    if re.fullmatch(r"\s*who\s+(?:must|shall)\s+act[ ,;?.]*", command, re.I):
        # Dropping “act” leaves only the condition. “If needed” cannot
        # justify listing every positive condition in the agreement.
        if not words or (
            not actor and re.match(r"(?:if|when|unless)\s+(?:we|I|you|they|it)\b", condition, re.I)
        ):
            issue = _Refusal("Specify the event and who is involved in it.")
            return replace(query, refusal=issue), None
        return replace(query, topic=query.topic - {"act"}), None
    if not (act := _OPEN_REQUIREMENT.match(wording(_actor(command, names)[2]))):
        return query, None
    verb = act["verb"].lower()
    # Keep the existing transfer rules, including remittance and invoice settlement.
    if verb in {"pay", "remit", "get", "receive"} or stem(verb) not in query.topic:
        return query, None
    item = query.topic - {stem(verb)}
    if len(item) == 1 and re.fullmatch(
        r"\s+(?:(?:the|an?|each|any|all|its)\s+)?[\w-]+[ ,;?.]*",
        act.string[act.end() :],
        re.I,
    ):
        # Match the verb in the action itself and rank by the object alone.
        # Otherwise a rare verb can outweigh a completely different object.
        return replace(query, topic=item), verb
    return replace(query, action_verb=verb), None


def _event_kinds(condition: str) -> tuple[str, ...]:
    """Choose which links can establish this trigger or exception."""
    if condition.lower().startswith(("unless", "without")):
        return ("unless",)
    return ("if", "due") if condition.lower().startswith("when") else ("if",)


def _after_event(
    graph: ContractGraph,
    query: Query,
    asked: str,
    condition: str,
    names: _PartyNames,
    confirm: Confirm | None,
    asked_by: str | None,
) -> Answer:
    """Check both the limit and the event starting the clock on the same edge."""
    event = deadline_questions.read(condition, names, _names_pattern(names, condition), asked_by)
    if not event or not query.within:
        return Answer(query, reason="Specify one event and a time limit measured from it.")

    def matches(duty: Node, link: Edge) -> bool:
        text = deadline_questions.source(graph, duty, link)
        if not text:
            return False
        return event.accepts(deadline_questions.read(text, names, _names_pattern(names, text)))

    if isinstance(query.receipt, _Receipt):
        return _receipt_answer(graph, query, query.receipt, names, command=asked, deadline=matches)
    return _search(graph, query, confirm, deadline=matches)


def _same_limit(text: str, limit: Length, strict: bool) -> bool:
    """Require the event to give the same time window, including its end point."""
    stated, exclusive, _ = _time_limit(text)
    return bool(
        stated and strict == exclusive and limit.fits(stated) == stated.fits(limit) == "yes"
    )


def _conditioned(
    graph: ContractGraph,
    query: Query,
    asked: str,
    condition: str,
    names: _PartyNames,
    confirm: Confirm | None,
    asked_by: str | None,
) -> Answer:
    """Require evidence for the event, including its actor and polarity."""
    reference = condition_reference(condition)
    if reference is None:
        return Answer(query, reason="Ask about one clause reference in the condition at a time.")
    actor, others = _event_parties(condition, names, asked_by)
    recipient, unclear = _event_payee(condition, names, asked_by)
    if unclear:
        return Answer(query, reason=f'Identify the recipient meant by "{unclear}".')
    condition = failure_questions.condition_words(condition)
    negative = bool(_NOT_DONE.search(condition))
    payment = failure_questions.ordinary_payment(condition)
    known = _names_pattern(names, condition)
    direct = payment_events.direct(condition, known)
    signing = signature_events.event(condition, known)
    substitute = _asks_who_covers(asked)
    if substitute and not (actor and direct and negative):
        return Answer(
            query, reason="Name the original debtor and specify which payment was missed."
        )
    words = _event_words(condition, names)
    limit, strict, _ = _time_limit(condition)
    odd = _SEVERAL_LIMITS.search(condition) if limit else _ODD_LIMIT.search(condition)
    if odd:
        return Answer(query, reason=f'The time limit "{odd[0]}" in the condition was unclear.')

    kinds = _event_kinds(condition)
    query, required = _mandatory_action(query, asked, names, condition, actor, words)

    def applies(duty: Node) -> bool:
        phrases = (part for kind in kinds for part in graph.targets(duty.id, kind))
        for part in phrases:
            text = graph.quote(part.spans[0])
            if reference and condition_reference(text) != reference:
                continue
            if actor and _event_actor(text, names)[0] != actor:
                continue
            if recipient and _event_payee(text, names)[0] != recipient:
                continue
            # The named payee or approver must appear in this event,
            # even if the same act is allowed on some other condition.
            if others and not others <= _party_mentions(text, names)[0]:
                continue
            if failure_questions.problem(text):
                continue
            text = failure_questions.condition_words(text)
            if bool(_NOT_DONE.search(text)) != negative:
                continue
            if payment and not failure_questions.ordinary_payment(text):
                continue
            if direct and not payment_events.direct(text, _names_pattern(names, text)):
                continue
            if signing and (
                not signature_questions.single_condition(graph, part)
                or not signature_questions.matches(
                    signing, signature_events.event(text, _names_pattern(names, text))
                )
            ):
                continue
            if limit and not _same_limit(text, limit, strict):
                continue
            if substitute and not payment_guarantees.covers(
                graph,
                duty,
                _action_text(graph, duty, frozenset()),
                actor,
                _event_payee(text, names)[0],
                names,
                _names_pattern(names),
            ):
                continue
            actual = _event_words(text, names)
            if all(w in actual or actual.intersection(RELATED.get(w, ())) for w in words):
                return not required or matches_command(
                    _action_text(graph, duty, query.topic), required, query.topic
                )
        return False

    if isinstance(query.receipt, _Receipt) or (
        not query.receipt
        and not query.consequences
        and receipt_questions.item(query.action_verb, query.topic)
    ):
        # Older conditional queries already kept the command and the caller.
        context = query.receipt or _read_receipt(query, asked, names, asked_by)
        return _receipt_answer(graph, query, context, names, applies, command=asked)
    return _search(graph, query, confirm, applies)


def _owed_answer(answer: Answer, recipient: str, owed: Sequence[Match]) -> Answer:
    """Preserve the question but identify the actual actor on every match."""
    return replace(
        answer,
        reason="",
        closest=(),
        look_at=(),
        matches=tuple(
            replace(m, notes=(*m.notes, f"This binds {_and(m.who)}, not {recipient}."))
            for m in owed
        ),
    )


def _clause_command(question: str) -> tuple[str | None, str]:
    """Keep a leading clause citation out of the command and its subject."""
    clause, rest = read_clause(question)
    if clause:
        rest = re.sub(
            r"^\s*(?:under|in|from|per)\s*,?\s*"
            rf"(?=(?:what|which|who|when|by when|how|will|{_YES_NO})\b)",
            "",
            rest,
            flags=re.I,
        )
        rest = re.sub(r"\b(?:under|in|per)\s*(?=[?.!]|$)", "", rest, flags=re.I)
    return clause, rest


def _read_receipt(
    query: Query, asked: str, names: Mapping[str, str | None], asked_by: str | None
) -> _Receipt:
    """Resolve a source separately from the recipient and the item."""
    if _unused_limit(asked, query):
        return _Receipt(None, False, problem="time")
    clause, asked = _clause_command(asked)
    if clause:
        asked = re.sub(r"\bfrom\s*(?=[?.!,]|$)", "", asked, flags=re.I)
    command = _actor(asked, names)[2]
    search_sender = bool(receipt_questions.ASKS.match(command))
    source = re.search(r"\bfrom\s+", command, re.I)
    if not source:
        return _Receipt(None, search_sender)
    tail = command[source.end() :]
    sender = receipt_questions.sender(tail, names, _names_pattern(names, tail), asked_by)
    others, unclear = _party_mentions(tail, names)
    if not sender or unclear or others - {sender}:
        # An unresolved source must not become an unrestricted search on replay.
        return _Receipt(None, search_sender, problem="sender")
    return _Receipt(sender, search_sender)


def _receipt_answer(
    graph: ContractGraph,
    query: Query,
    context: _Receipt,
    names: _PartyNames,
    applies: Callable[[Node], bool] | None = None,
    *,
    command: str = "",
    deadline: DeadlineFilter | None = None,
) -> Answer:
    """Require the item and both parties in a request for receipt from a named sender."""
    recipient, sender = query.party, context.sender
    _check_party(graph, recipient)
    if not recipient:
        # “Who may receive ...?” asks for the holder of an express right.
        permission = _open_permission(_clause_command(command)[1])
        if not permission or permission["holder"] or not query.kinds <= _MAY:
            return Answer(query, reason="Specify who receives the item.")
    if context.problem == "time":
        return Answer(query, reason="The time limit could not be used to search the contract.")
    if context.problem == "sender" or (sender and sender == recipient):
        return Answer(query, reason="Name one sender distinct from the recipient.")
    item = receipt_questions.item(query.action_verb, query.topic)
    if not item or query.consequences or query.caps:
        return Answer(query, reason="Specify an item to receive.")

    def stated_source(duty: Node) -> bool:
        if applies and not applies(duty):
            return False
        body = _action_text(graph, duty, frozenset())
        return receipt_questions.stated_sender(body, names, _names_pattern(names, body)) == sender

    answer = _search(graph, query, None, stated_source if sender else applies, deadline=deadline)
    if answer.matches or not context.search_sender or not recipient:
        return answer
    # “Pike shall be paid a rebate” identifies the recipient even when
    # the payer is unknown. Never make Pike the payer.
    passive = tuple(
        m
        for m in answer.unnamed
        if any(e.target == recipient for e in graph.out(m.duty, "owed_to"))
    )
    if passive:
        note = "The clause names the recipient. Check who must provide the item."
        return replace(
            answer,
            reason="",
            matches=tuple(replace(m, notes=(*m.notes, note)) for m in passive),
            unnamed=tuple(m for m in answer.unnamed if m not in passive),
        )
    if "obligation" not in query.kinds:
        return answer
    other = replace(query, party=sender, action_verb=None, topic=item, kinds=_MUST, receipt=None)
    wider = _search(
        graph,
        other,
        None,
        lambda duty: (
            _sends_to(graph, duty, recipient, item, names) and (applies is None or applies(duty))
        ),
        deadline=deadline,
    )
    if wider.matches:
        return _owed_answer(answer, graph.node(recipient).label, wider.matches)
    return answer


def _sends_to(
    graph: ContractGraph, duty: Node, party: str, item: frozenset[str], names: _PartyNames
) -> bool:
    """Require an obligation to transfer this item to this recipient."""
    senders = {e.target for e in graph.out(duty.id, "bound")}
    recipients = {e.target for e in graph.out(duty.id, "owed_to")}
    if not senders or party in senders:
        return False
    body = _action_text(graph, duty, frozenset())
    known = _names_pattern(names, body)
    if not receipt_questions.sends(body, party, item, names, known):
        return False
    # “Pay Orla a fee and Pike a rebate” can have a link only for
    # Orla. Each linked party must still be named in the action.
    return (
        not recipients
        or party in recipients
        or all(
            receipt_questions.sends(body, other, frozenset(), names, known) for other in recipients
        )
    )


def _could_receive(query: Query, question: str) -> bool:
    """Keep the search on Pike when asked for Pike's own duties or rights.

    A time limit alone also selects obligations. The asker can still be on
    the receiving end in "Does Pike get a rebate within 30 days?".
    """
    if (
        query.payee
        or query.remedy_for
        or query.action_verb in _SPECIFIC
        or (query.consequences and not _NOT_RECEIVED.search(question))
        or asks_for_reply(query.topic)
        or query._direct_payment
        or payment_questions.seeks_payment(query.topic)
        or billing_questions.disputes_bill(query.topic)
    ):
        return False
    if query.kinds == ALL_KINDS:
        return not _MUST_DO.search(question)
    return (
        (query.within is not None or query.due_by is not None)
        and query.kinds == _MUST
        and not _MUST_ASK.search(question)
        and not _OBLIGATIONS.search(question)
    )


def _and(names: Iterable[str]) -> str:
    return " and ".join(names) or "nobody by name"


def read_question(
    graph: ContractGraph,
    question: str,
    *,
    asked_by: str | None = None,
    show_remedies: bool = False,
) -> Query:
    """How ``ask`` understands a question.

    ``show_remedies`` asks ``find`` to add remedies after selecting the requested duties.
    Keep ``Query.receipt`` when replaying a transfer question with ``find``.
    It records a requested sender or recipient and the direction of the search.
    """
    names = graph._cached(_party_names)
    query, question = _interpret(question, names, asked_by)
    query, _, _ = _check_question(graph, query, question, names)
    return replace(query, show_remedies=True) if show_remedies else query


def _read_question(question: str, names: Mapping[str, str | None], asked_by: str | None) -> Query:
    return _interpret(question, names, asked_by)[0]


def _interpret(
    question: str, names: Mapping[str, str | None], asked_by: str | None
) -> tuple[Query, str]:
    """Remove the cutoff before interpreting a month name as a party or a topic."""
    plain = " ".join(question.split())
    if requested := _category_request(plain):
        return requested, plain
    command, condition = _command_and_condition(plain, names)
    if condition and _asks_who_covers(command):
        command = payment_guarantees.REQUEST.sub(
            "Who must pay", payment_guarantees.without_timing(command), count=1
        )
    asked = _question_part(command)
    cutoff, remaining, problem = read_cutoff(asked)
    if condition and read_cutoff(condition) != (None, condition, None):
        problem = "A date in a condition cannot be used as a calendar cutoff."
    elif cutoff and _FAILS_IN.search(asked):
        problem = "A date in a failure condition cannot be used as a calendar cutoff."
    if cutoff:
        body = command.removesuffix(asked) + remaining
        command = re.sub(r"\bfall(?:s|ing)?\s+due\b", "due", body, flags=re.I)
        question = plain.replace(asked, remaining, 1)
    event = None
    event_problem = failure_questions.problem(plain)
    if event_problem and (known := _names_pattern(names, plain)):
        event_problem = failure_questions.problem(
            re.sub(rf"(?<!\w){known}(?!\w)", "it", plain, flags=re.I)
        )
    event_problem = event_problem or marking_questions.problem(plain)
    if not (cutoff or problem or event_problem) and (
        item := _item_request(plain, names, asked_by, condition)
    ):
        return item, plain
    if not (cutoff or problem or event_problem) and (access := access_questions.event(plain)):
        return _scenario(access, names, asked_by), plain
    if not (cutoff or problem or event_problem) and (
        disclosure := disclosure_questions.event(plain)
    ):
        return _scenario(disclosure, names, asked_by), plain
    if not (condition or cutoff or problem or event_problem) and (
        cut := failure_questions.CUE.search(command)
    ):
        event = failure_questions.focus(
            command, cut, names, _names_pattern(names, command), asked_by
        )
        if event:
            command = event.question
    omission = None if condition or cutoff or problem or event_problem else _omission(plain, names)
    query = _read_command(omission[0] if omission else command, condition, names, asked_by, cutoff)
    if omission and query.consequences and stem(omission[1]) in query.topic:
        query = replace(query, failed_verb=omission[1])
    if event_problem:
        query = replace(query, consequences=False, payee_on_duty=False, event_problem=event_problem)
    if event and event.unclear:
        query = replace(query, party=None, ambiguous_party=event.unclear)
    elif event and event.remedy_for and query.consequences:
        query = replace(query, remedy_for=event.remedy_for)
    if problem:
        query = replace(query, calendar_problem=problem, due_by=None)
    if not (query.ambiguous_party or query.consequences or query.caps) and (
        receipt_questions.item(query.action_verb, query.topic)
        or (
            not query.action_verb
            and receipt_questions.CUE.search(command)
            and (not query.party or _unused_limit(asked, query))
        )
    ):
        context = _read_receipt(query, _question_part(command), names, asked_by)
        query = replace(query, receipt=context)
    elif not (
        query.ambiguous_party
        or query.payee
        or query.caps
        or query.refusal
        or problem
        or event_problem
    ):
        query = _outgoing(query, command, names, asked_by)
    if condition and not query.caps:
        # Keep the full topic for passage search. In “what must Orla sign
        # if Pike fails to sign?”, sign is needed in both halves.
        trigger_only = frozenset(_event_words(condition, names) - query.topic)
        query = replace(
            query,
            topic=query.topic | trigger_only,
            condition=_Condition(question, trigger_only, asked_by),
        )
    return query, question


def _outgoing(
    query: Query,
    command: str,
    names: Mapping[str, str | None],
    asked_by: str | None,
) -> Query:
    """Keep the recipient of an explicit transfer, including a missed one."""
    transfer = transfer_events.read(command, _names_pattern(names, command))
    if not transfer:
        return query
    # "Give me my duties" requests a list. "What must Vega give me?"
    # names the act itself, even though "give" is normally dropped.
    if transfer.verb == "give" and not re.match(r"^give\b", command, re.I):
        query = replace(query, topic=query.topic | {"give"})
    if stem(transfer.verb) not in query.topic:
        return query
    verb = query.failed_verb if query.consequences else query.action_verb
    if verb and stem(verb) != stem(transfer.verb):
        return query
    if query.consequences and not verb and breach_topics.missed_act(command) != stem(transfer.verb):
        return query
    name = (transfer.name or "").lower()
    target = asked_by if name in {"us", "me"} else names.get(name)
    if not target:
        return replace(query, refusal=_Refusal("Identify one recipient of the transfer."))
    return replace(
        query,
        action_verb=None if query.consequences else transfer.verb,
        failed_verb=transfer.verb if query.consequences else None,
        receipt=_Transfer("to", target),
    )


def _item_request(
    question: str, names: Mapping[str, str | None], asked_by: str | None, condition: str
) -> Query | None:
    """Distinguish a reported defect from an unrelated condition on a service or release."""
    if warranty_questions.CUE.search(question):
        clause, rest = _clause_command(question)
        if repair := warranty_questions.request(rest):
            return _item_query(repair, names, asked_by, clause)
    if not condition and (service_terms.CUE.search(question) or custody.CUE.search(question)):
        clause, rest = _clause_command(question)
        if item := service_terms.request(rest) or custody.request(rest):
            return _item_query(item, names, asked_by, clause)
    return None


def _item_query(
    request: service_terms.Request | custody.Request | warranty_questions.Request,
    names: Mapping[str, str | None],
    asked_by: str | None,
    clause: str | None,
) -> Query:
    """Resolve the participant requested for the named item or service."""
    if isinstance(request, custody.Request):
        who, verb = request.recipient, custody.KEEP_RELEASE
    elif isinstance(request, warranty_questions.Request):
        who, verb = request.party, request.action
    else:
        who, verb = request.customer, service_terms.COST
    label = (who or "").lower().removeprefix("the ")
    product = isinstance(request, warranty_questions.Request)
    speaker = label in {"we", "i"} or (product and label in {"us", "me"})
    if (speaker and not asked_by and product) or (label and not speaker and label not in names):
        return Query(event_problem="Specify which party the question is about.")
    return Query(
        party=asked_by if speaker else names.get(label),
        ambiguous_party=who if label in names and not names[label] else None,
        topic=request.item,
        action_verb=verb,
        kinds=_MUST if product else ALL_KINDS,
        clause=clause,
    )


def _scenario(
    event: access_questions.Event | disclosure_questions.Event,
    names: Mapping[str, str | None],
    asked_by: str | None,
) -> Query:
    """Keep the person in the event separate from the questioner's perspective."""
    if isinstance(event, disclosure_questions.Event) and event.problem:
        return Query(event_problem=event.problem)
    actor = event.actor.lower().removeprefix("the ")
    if actor in {"i", "we", "me", "us"}:
        party = asked_by
    elif actor in names:
        party = names[actor]
    else:
        return Query(event_problem="Specify which party is involved in the event.")
    ambiguous = event.actor if actor in names and party is None else None
    if isinstance(event, disclosure_questions.Event):
        return Query(
            party=party, ambiguous_party=ambiguous, action_verb=event.verb, topic=event.topic
        )
    return Query(
        party=party,
        ambiguous_party=ambiguous,
        kinds=ALL_KINDS if event.missed else _MUST_NOT,
        consequences=True,
        failed_verb=event.verb,
        topic=event.topic,
    )


def _omission(text: str, names: Mapping[str, str | None]) -> tuple[str, str] | None:
    return (
        inspection_questions.rephrase(text, names)
        or shipment_questions.rephrase(text, names)
        or marking_questions.rephrase(text, names)
    )


def _unclear_event(
    condition: str, names: Mapping[str, str | None], asked_by: str | None
) -> str | None:
    """Return the first unresolved role or personal reference in an event."""
    unclear = _party_mentions(condition, names)[1] or _event_payee(condition, names, asked_by)[1]
    if not unclear and not asked_by and (personal := _MY_APPROVAL.match(condition)):
        return personal[1]
    return unclear


def _read_command(
    original: str,
    condition: str,
    names: Mapping[str, str | None],
    asked_by: str | None,
    cutoff: date | None,
) -> Query:
    if signature_events.several(original) or (condition and signature_events.several(condition)):
        return Query(refusal=_Refusal("Ask about signing one document at a time."))
    roles = _question_parties(original, names, asked_by, conditional=bool(condition))
    if roles.problem:
        return Query(refusal=_Refusal(roles.problem))
    party, payee, ambiguous, question = roles.party, roles.payee, roles.ambiguous, roles.rest
    if condition and (unclear_event := _unclear_event(condition, names, asked_by)):
        party, ambiguous = None, ambiguous or unclear_event
    ahead, limit, strict, rest = _command_time(question)
    clause, rest = _clause_command(rest)
    # An explicit "What penalty must X pay if ...?" already names a result.
    # Do not swap it for the cause when checking that very condition.
    breach = not condition and bool(
        _BREACH.search(failure_questions.LATE_CHARGE.sub("fee", question))
        or (payee and re.search(r"\bif\b", question, re.I))
    )
    if breach and limit and _FAILS_IN.search(question):
        limit = None  # "if it does not pay within 60 days" says what fails, not what to find
    second, split = _follow_up(rest, original, names)
    if second and split:
        breach = True
        rest = rest[: second.start()]
    if _CAP_ASK.search(question) or (payee and _CAP_ASK.search(original)):
        if ambiguous:
            return Query(ambiguous_party=ambiguous, clause=clause, caps=True, due_by=cutoff)
        cap = _read_cap(original, names, party, asked_by)
        return replace(cap, clause=clause, due_by=cutoff)
    kinds = (
        _MUST
        if (payee and not breach) or ((limit or cutoff) and not _CAN.search(question))
        else ALL_KINDS
    )
    if not breach or second:
        kinds, rest = _requested(rest, kinds, relative=deadline_questions.relative(condition))
    if party:
        rest = re.sub(r"\bdeadlines?\b", " ", rest, flags=re.I)
    payment = rest if roles.paid_item else None
    if not (payment or payee or breach):
        payment = _open_payment(rest)
    if condition and (permission := _open_permission(wording(rest))):
        if not party and permission["holder"]:
            ambiguous = ambiguous or permission["holder"]
        kinds = _MAY
        verb, topic = _direct_topic(rest, names, permission)
    elif (party or condition) and not (payee or breach or payment) and _asks_directly(rest):
        verb, topic = _direct_topic(rest, names)
    elif payment:
        verb, topic = "pay", _topic(payment, names, False)
    else:
        verb, topic = None, _topic(rest, names, breach)
    if verb == "pay" and not payee:
        payee, unclear = payment_questions.named_payee(
            payment or rest, names, _names_pattern(names, rest), asked_by
        )
        if unclear:
            party, ambiguous = None, ambiguous or unclear
        if payment and not payee and payment_questions.seeks_payment(topic):
            # Generic invoice questions also match settling bills and passive schedules.
            verb = None
        elif payment:
            kinds = _MUST
    if payee and not (party or ambiguous) and (speaker := re.search(r"\b(?:we|I)\b", rest)):
        ambiguous = speaker[0]
    if (
        breach
        and not (payee or second or ambiguous)
        and len(topic) > 1
        and not payment_questions.seeks_payment(topic)
        and not asks_for_reply(topic)
    ):
        verb = failure_questions.missed_act(wording(rest))
    verb = verb if verb and stem(verb) in topic else None
    return Query(
        party=party,
        payee=payee,
        action_verb=None if breach else verb or signature_questions.action(topic),
        failed_verb=verb if breach else None,
        payee_on_duty=bool(payee and breach and (roles.missed or second)),
        ambiguous_party=ambiguous,
        kinds=kinds,
        within=limit,
        strict_within=bool(limit and strict),
        due_by=cutoff,
        ahead=ahead,
        topic=frozenset(topic),
        clause=clause,
        consequences=breach,
    )


def _read_cap(
    question: str, names: Mapping[str, str | None], actor: str | None, asked_by: str | None
) -> Query:
    """Read the owner's limit separately from a named recipient of damages."""
    clause, command = _clause_command(question)
    # A party mentioned only in a condition need not own or receive the limit.
    command = re.split(r"\b(?:if|unless|when)\b", command, maxsplit=1, flags=re.I)[0] or command
    known = _names_pattern(names, command)
    owner = cap_questions.owner(command, known)
    payee, unclear = cap_questions.recipient(command, names, known, asked_by=asked_by)
    if unclear:
        return Query(caps=True, refusal=_Refusal("Identify a single recipient of the payment."))
    ambiguous = None
    if owner and cap_questions.SHARED.fullmatch(owner):
        party = None
    elif owner:
        party = asked_by if owner in cap_questions.SPEAKER else names.get(owner)
        ambiguous = None if party else owner
    elif actor and actor != payee:
        party = actor
    elif payee:
        mentioned, ambiguous = _party_mentions(command, names)
        mentioned.discard(payee)
        if len(mentioned) > 1:
            return Query(caps=True, refusal=_Refusal("Identify whose liability is limited."))
        party = next(iter(mentioned), None)
    else:
        party, ambiguous = _mentioned(command, names)
    if party and party == payee:
        return Query(caps=True, refusal=_Refusal("Identify two different parties to the payment."))
    return Query(caps=True, party=party, payee=payee, ambiguous_party=ambiguous, clause=clause)


def _asks_directly(rest: str) -> bool:
    """Check one action, allowing a payment or receipt to name both parties."""
    if not re.search(r"\b(?:if|when|unless|because|once|where|and|or)\b", rest, re.I):
        return True
    if receipt_questions.ASKS.match(rest) and (
        _WHEN.match(rest) or re.search(r"\bfrom\s+", rest, re.I)
    ):
        return True
    direct = _DIRECT_ACT.match(rest)
    return bool(direct and direct["verb"].lower() == "pay")


def _follow_up(
    rest: str, original: str, names: Mapping[str, str | None]
) -> tuple[re.Match[str] | None, bool]:
    """Identify a follow-up and decide whether to base the search on the first request."""
    # Before parties are masked, “if the Agent is late” still names a
    # distinct event. Only fold a reference to the payment itself.
    if (
        _WHEN.match(rest)
        and (delay := payment_questions.LATE_FOLLOW_UP.search(rest))
        and payment_questions.LATE_FOLLOW_UP.search(original)
        and payment_questions.seeks_payment(_topic(rest[: delay.start()], names, False))
    ):
        return delay, True
    second = _AND_IF_NOT.search(rest)
    return second, bool(second and _MUST_ASK.search(rest[: second.start()]))


def _open_payment(rest: str) -> str | None:
    """Read the payment in a question about who pays, when or how much."""
    if who := re.match(
        r"^who\s+(?:pays|(?:must|shall|has to|needs to|is required to)\s+pay)\s+", rest, re.I
    ):
        return f"pay {rest[who.end() :]}"
    if (item := payment_questions.ITEM_FIRST.match(rest)) and re.fullmatch(
        _ACTOR, item["actor"], re.I
    ):
        return f"pay {item['item']}"
    lead = _WHEN.match(rest) or re.match(r"^(?:who|to whom|how much)\b", rest, re.I)
    if (
        lead
        and (act := _DIRECT_ACT.match(rest[lead.end() :]))
        and act["verb"].lower() == "pay"
        and (_MUST_ASK.search(act[0]) or re.match(r"\s*(?:do|does|will)\b", act[0], re.I))
    ):
        return act.string[act.start("verb") :]
    return None


def _direct_topic(
    rest: str, names: Mapping[str, str | None], permission: re.Match[str] | None = None
) -> tuple[str | None, set[str]]:
    """Keep an explicit act in a direct question, including receipt of an item."""
    verb = None
    if act := permission or _DIRECT_ACT.match(wording(rest)):
        # “Am I required to file?” and “Is Pike permitted to file?” look
        # for the same act. A ban or exemption can also answer them.
        rest = act.string[act.start("act") :]
        verb = act["verb"].lower()
    elif receipt := receipt_questions.ASKS.match(rest):
        rest = rest[receipt.start("verb") :]
        verb = receipt["verb"].lower()
    if verb == "pay":
        rest = re.sub(r"\bdirectly\s+to\b", "to", rest, flags=re.I)
    topic = _topic(rest, names, False)
    if (
        act
        and billing_questions.disputes_bill(topic, verb)
        and (_CAN.match(act.string) or re.search(r"\b(?:allowed|permitted)\b", act[0], re.I))
    ):
        # Ask for the dispute provision, including a duty to pay the undisputed
        # part. A manual action_verb still requests only the challenge itself.
        verb = None
    if verb in {"get", "receive"} and re.search(
        r"\b(?:an?|the|our|its)\s+(?:\w+\s+){0,3}lists?\b",
        re.split(r"\bfrom\b", rest, maxsplit=1, flags=re.I)[0],
        re.I,
    ):
        topic.add("list")  # “get the list” asks for a document.
    if verb == "get" and topic and receipt_questions.GET_ITEM.match(rest):
        topic.add(verb)  # “get” is a stop word in other questions.
    return verb, topic


def _topic(rest: str, names: Mapping[str, str | None], breach: bool) -> set[str]:
    # Remove the actual mention before stemming. In "sell to the Seller" the
    # verb and the role have the same stem. Only the role should disappear.
    if known := _names_pattern(names, rest):
        rest = re.sub(rf"(?<!\w){known}(?!\w)", " ", rest, flags=re.I)
    plain = re.sub(r"\b(\w+)n['\u2019]t\b|(?<=\w)['\u2019](?:s|re|ve|ll|d|m)\b", " ", rest)
    plain = wording(plain)
    words = content(plain, _QUESTION_WORDS | (_ANY_BREACH if breach else set()))
    if words & payment_questions.BILLS and words - payment_questions.BILLS in (
        {stem("settle")},
        {stem("payable")},
    ):
        # The object can precede the verb in “Which bills must we settle?”
        # “When is the bill payable?” asks about the same act.
        words.intersection_update(payment_questions.BILLS)
        words.add("pay")
    if ends_contract(plain):
        words.add("contract")
    signature_questions.qualify(plain, words)
    if failure_questions.LATE_CHARGE.search(plain):
        words.add(stem("late"))
    # In “fails to pay the penalty”, the penalty is the object of the
    # payment. In “what penalty applies if it fails to pay?”, it is a remedy.
    if (
        breach
        and (
            payment := re.search(
                r"\bpay\s+(?:(?:an?|the|its|our|their|any|all|late|payment)\s+){0,3}"
                r"(penalt(?:y|ies)|costs?)\b",
                plain,
                re.I,
            )
        )
        and failure_questions.missed_act(plain) == "pay"
    ):
        words.add(stem(payment[1]))
    if not words and re.search(
        r"(?:^|\s)(?:gives?|given|gave)\b(?!\s+(?:to|me|us|them|you|that)\b)", plain.strip(), re.I
    ):
        # "What must I give?" is about an act. "Give me my duties" is a list,
        # and "give to the Buyer" can mean anything the Buyer is to receive.
        words.add("give")
    return words


def _requested(rest: str, default: frozenset[str], *, relative: bool) -> tuple[frozenset[str], str]:
    """Read a request for a list, preserving the subject of the duties.

    A yes/no question like "Can I sell?" can also be answered by a prohibition.
    "What can I do if ...?" can need the other party's duty as well as my rights.
    """
    rest = _ACTIONS.sub(r"\1", rest)
    # A negative in a condition belongs to the condition, not the command.
    command = re.split(r"\b(?:if|when|unless|where|because)\b", rest, maxsplit=1, flags=re.I)[0]
    if relative and _NOT_DONE.search(command):
        # “Must Pike not pay within ...?” needs the same prohibition
        # check as “What must Pike not pay within ...?”.
        command = "What " + command
    if _NOT_REQUIRED.search(command):
        return _NEED_NOT, re.sub(r"\bobligated\b", " ", rest, flags=re.I)
    if _NOT_DO.search(command):
        return _MUST_NOT, _ALLOWED.sub(" ", _BANS.sub(" ", rest))
    if _REQUIRED.search(rest):
        return _MUST, _OBLIGATIONS.sub(" ", rest)
    if not re.search(r"\bif\b", rest, re.I) and _MAY_DO.search(rest):
        return _MAY, _ALLOWED.sub(" ", _PERMISSIONS.sub(" ", rest))
    if _LIST.search(rest):
        if _EXEMPT.search(command):
            return _NEED_NOT, _EXEMPT.sub(" ", rest)
        kinds = frozenset[str]()
        for noun, requested in _LISTS:
            rest, count = noun.subn(" ", rest)
            if count:
                kinds |= requested
        if kinds:
            return kinds, rest
    return default, rest


class _PartyNames(Mapping[str, str | None]):
    """The same names, spellings and pattern for every question on one graph."""

    def __init__(self, table: dict[str, str | None]) -> None:
        self._table = table
        self.plain = frozenset(_plain_marks(key) for key in table)
        self.matcher = re.compile(_names_pattern(table), re.I)

    def __getitem__(self, key: str) -> str | None:
        return self._table[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._table)

    def __len__(self) -> int:
        return len(self._table)


def _party_names(graph: ContractGraph) -> _PartyNames:
    """Each way to name a party, with its id or None for a shared name."""
    seen: dict[str, set[str]] = {}
    for party in graph.nodes("party"):
        words = re.sub(r"^the\s+", "", party.label, flags=re.I).split()
        starts = [
            " ".join(words[:n])
            for n in range(1, len(words) + 1)
            if n > 1 or words[0].lower().strip(" ,.") not in STOP
        ]
        if party.attrs.get("appointment"):
            # “Project” alone does not identify the Project Manager.
            starts = starts[-1:]
        for name in (*starts, *party.attrs.get("aliases", ())):
            key = re.sub(r"^the\s+", "", name.lower().strip(" ,."))
            seen.setdefault(key, set()).add(party.id)
    return _PartyNames(
        {n: next(iter(ids)) if len(ids) == 1 else None for n, ids in seen.items() if len(n) > 1}
    )


def _names_pattern(names: Mapping[str, str | None], text: str | None = None) -> str:
    """Try a full name before any of its shorter forms."""
    if not names:
        return ""
    # Skip the larger grammar patterns if no name can match. Keep one set
    # of alternatives per contract, even when questions mention different parties.
    if isinstance(names, _PartyNames):
        return names.matcher.pattern if text is None or names.matcher.search(text) else ""
    choices = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    # When the possessive in "are Halden One's duties" rules out a verb pattern,
    # do not retry it against the shorter shared name "Halden".
    return rf"(?>{choices})"


def _question_parties(
    question: str,
    names: Mapping[str, str | None],
    asked_by: str | None,
    *,
    conditional: bool,
) -> payment_questions.Roles:
    """Find the payer and recipient before reading the topic and kind of duty."""
    known = _names_pattern(names, question)
    # A pronoun or a short title such as "the Bank" can still be a payee
    # even when no literal name occurs in the question.
    payment_names = known or (r"(?!)" if names else "")
    if passive := payment_questions.passive(question, names, payment_names, asked_by):
        return passive
    party, ambiguous, question = _actor(question, names, known)
    # "What must it pay X, and what happens if it doesn't?" keeps the
    # follow-up for the consequence reader, outside the recipient's name.
    second = _AND_IF_NOT.search(question)
    command = question[: second.start()] if second else question
    active = payment_questions.DIRECT.search(command)
    missed = (
        _BREACH.search(command)
        and not payment_questions.DEBT.search(command)
        and payment_questions.MISSED.search(command)
    )
    if missed:
        active = missed
    elif active:
        lead = question[: active.start()]
        # A right to pay needs the verb for the direct payment check.
        # Resolve the recipient after reading the action in that case.
        if (
            _CAN.search(lead)
            or _NOT_DONE.search(lead)
            or _BREACH.search(lead)
            or (
                conditional
                and active["act"].lower() == "pay"
                and _open_permission(_clause_command(command)[1])
            )
        ):
            active = None
    payee, unclear, rest = payment_questions.recipient(
        command, names, payment_names, asked_by, active
    )
    if unclear:
        return payment_questions.Roles(None, None, ambiguous or unclear, question)
    if (
        missed
        and party
        and party == payee
        and re.match(r"^\s*what\s+(?:can|may|could)\s+(?:the\s+)?it\s+do\s+if\b", command, re.I)
    ):
        # “What can the Seller do if the Buyer does not pay the Seller?”
        # The first party receives the money. The party in the event owes it.
        event = re.split(r"\bif\b", command, maxsplit=1, flags=re.I)[1]
        party, ambiguous = _event_actor(event, names)
        if not party and not ambiguous and re.match(r"\s*(?:I|we)\b", event, re.I):
            party = asked_by
    if _LIST.match(rest) and (assigned := _ASSIGNED.search(rest)):
        noun = assigned[1]
        if noun.lower() in {"tasks", "task", "jobs", "job"}:
            noun = "duties"
        if assigned[2].lower() in {"us", "me"} and not (party or ambiguous):
            party = asked_by
        rest = rest[: assigned.start()] + noun + rest[assigned.end() :]
    if not party and not ambiguous and re.search(rf"\b(?:we|I)\b|\b(?:our|my)\s+{_OWN}\b", rest):
        party = asked_by
    return payment_questions.Roles(
        party, payee, ambiguous, rest + (second[0] if second else ""), missed=bool(missed)
    )


def _actor(
    question: str, names: Mapping[str, str | None], known: str | None = None
) -> tuple[str | None, str | None, str]:
    """Return the actor or name to clarify, and read its whole name as one word."""
    if known is None:
        known = _names_pattern(names, question)
    if not known:
        return None, None, question
    found = [
        match
        for pattern in (
            rf"\b{_HELPS}\s+(?:the\s+)?({known})(?!['\u2019]s|\w)",
            rf"(?<!\w)({known})\s+(?:(?:ever|never|also)\s+)?{_ACTS}\b",
            rf"(?<!\w)({known})(?:['\u2019]s?)?\s+{_OWN}\b",
            rf"\b(?:{_OWN}\s+(?:of|for)|(?:{_OWN}|jobs?|tasks?)\s+{_APPLY}|required\s+of|"
            rf"(?:permitted|allowed|prohibited|forbidden)\s+for|"
            rf"be\s+(?:done|kept|bought|\w+(?:ed|en|de|ld|nt|aid))\s+by)\s+(?:the\s+)?({known})(?!\w)",
        )
        if (match := re.search(pattern, question, re.I))
    ]
    if question.lower().startswith("what happens if "):
        first = re.match(rf"what happens if (?:the )?({known})\s+", question, re.I)
        if first and failure_questions.PREDICATE.match(question, first.end()):
            found.append(first)
    if found:  # who comes first acts: "if the Buyer does not pay the Seller"
        actor = min(found, key=lambda m: m.start(1))
        name = actor[1]
        party = names.get(name.lower())
        # Neither a long name nor a word such as “Never” in it should decide
        # whether “What is ... required not to do?” asks for a ban.
        rest = f"{question[: actor.start(1)]}it{question[actor.end(1) :]}"
        return party, name if party is None else None, rest
    return None, None, question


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


def _command_time(question: str) -> tuple[Length | None, Length | None, bool, str]:
    """Remove a deadline from the actual request, leaving earlier context intact."""
    asked = _question_part(question)
    ahead, rest = _time_ahead(asked)
    limit, strict, rest = (None, False, rest) if ahead else _time_limit(asked)
    return ahead, limit, strict, question.removesuffix(asked) + rest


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


def _party_mentions(question: str, names: Mapping[str, str | None]) -> tuple[set[str], str | None]:
    """Return the parties identified by name and any role that needs clarification."""
    found: set[str] = set()
    if known := _names_pattern(names, question):
        for mention in re.finditer(rf"(?<!\w)({known})(?!\w)", question, re.I):
            party = names.get(mention[1].lower())
            if party is None:
                return found, mention[1]
            found.add(party)
    return found, None


def _mentioned(question: str, names: Mapping[str, str | None]) -> tuple[str | None, str | None]:
    """Find the party named in a question about caps, even without a verb."""
    found, unclear = _party_mentions(question, names)
    return (found.pop() if len(found) == 1 and not unclear else None), unclear


def _plain_marks(text: str) -> str:
    if text.isascii():
        return text
    return (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u2010", "-")
        .replace("\u2011", "-")
        .replace("\u2013", "-")
    )


def _plain_contract(graph: ContractGraph) -> str:
    return _plain_marks(" ".join(" ".join(graph.documents.values()).split()).lower())


def _contract_words(graph: ContractGraph) -> set[str]:
    return content(graph._cached(_plain_contract))


def _has_stem(graph: ContractGraph, text: str, root: str) -> bool:
    found = find_stem(text, root)
    return root in graph._cached(_contract_words) if found is None else found


def _stranger(graph: ContractGraph, question: str, names: _PartyNames) -> str | None:
    """Return a proper name in the question that appears nowhere in the contract."""
    text = None
    question = _plain_marks(question)
    for match in _CAPITALS.finditer(question):
        name = match[0].removesuffix("'s").rstrip("'-")
        lower = name.lower()
        if lower == "i" or lower.startswith("i'") or lower in names.plain:
            continue
        if text is None:
            text = graph._cached(_plain_contract)
        if lower in text:
            continue
        # "Client Data and Personal Data", "the Buyer's Safety Officer": each part is known.
        parts = [p for p in re.split(r"\s+and\s+|'s\s+|(?<=s)'\s+", lower) if p]
        if len(parts) > 1 and all(p in names.plain or p in text for p in parts):
            continue
        if " " not in name and all(_has_stem(graph, text, stem(w)) for w in name.split()):
            continue
        return name
    role = _ROLE_ASKED.search(question)
    if not role:
        return None
    said = stem(role[1])
    word = role[1].lower()
    if word in names.plain or said in _QUESTION_WORDS:
        return None
    if text is None:
        text = graph._cached(_plain_contract)
    # Start at the first possible literal instead of checking every position
    # in a long contract. In lowercase text, long s and dotless i can still
    # match ASCII under re.I. Use the full search for those spellings.
    start = 0
    if role[1].isascii() and "\u0131" not in text and "\u017f" not in text:
        start = text.find(word)
    if start >= 0 and re.compile(rf"\b{re.escape(role[1])}s?\b", re.I).search(text, start):
        return None
    for near in NEAR.get(said, ()):
        if near != said and _has_stem(graph, text, near):
            return None
    return f"the {role[1]}"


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
    bases require further information. A disputed or incomplete figure cannot
    settle the cost either. No rounding, no compounding.
    """
    amount = graph.node(amount_id)
    attrs = amount.attrs
    if units_late < 0:
        raise ValueError("units_late must not be negative")
    if amount.kind != "amount" or attrs.get("caution"):
        return None
    if any(edge.rule in _PRICE_GROUPS for edge in graph.into(amount_id, "amount")):
        return None  # a threshold, share or total alone cannot fix the delay charge
    context = Context()  # Parsing a malformed saved value must not set the caller's flags.
    try:
        value = Decimal(str(attrs["value"]), context=context)
        cap = Decimal(str(attrs["cap"]), context=context) if "cap" in attrs else None
    except (KeyError, DecimalException):
        return None
    kind, per, money = attrs.get("kind"), attrs.get("per"), attrs.get("currency")
    if not value.is_finite() or (cap is not None and not cap.is_finite()):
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
        try:
            base = Decimal(base, context=context)
        except (DecimalException, TypeError):
            return None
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
