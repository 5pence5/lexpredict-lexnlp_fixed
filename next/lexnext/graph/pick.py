# SPDX-License-Identifier: MIT
"""Pick the passages and facts that answer an ordinary question. No model is used.

A question is read for what it is after (:mod:`.wants`), and every sentence of the
contract is scored by the words it shares with the question, by the signs of such an
answer, and by the facts found in it. When nothing fits, nothing is returned.

Example:
    >>> from lexnext import extract
    >>> from lexnext.graph import choose_facts
    >>> text = "The Buyer shall pay each invoice within 30 days of receipt."
    >>> found = choose_facts(extract(text), "How soon must we pay a bill?")
    >>> found[0].text
    'The Buyer shall pay each invoice within 30 days of receipt.'
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import pairwise
from typing import Final, final

from lexnext import ExtractionResult
from lexnext.core.model import Extraction, Span
from lexnext.extractors.terms import Clause, analyze
from lexnext.search import ClauseSearch
from lexnext.search.pieces import cut, place
from lexnext.search.words import legal_words, terms

from . import (
    billing_questions,
    cap_questions,
    deadline_questions,
    failure_questions,
    payment_guarantees,
    receipt_questions,
    signature_questions,
    transfer_events,
    warranty_questions,
)
from .build import _timed_duties, build_graph
from .facts import Party
from .locations import Scope, citation
from .model import ContractGraph
from .payment_questions import could_name_recipient, seeks_payment
from .query import (
    _CONDITION,
    _YES_NO,
    ALL_KINDS,
    Query,
    _actor,
    _category_request,
    _clause_command,
    _command_and_condition,
    _eligible,
    _names_pattern,
    _party_names,
    _read_cap,
    _read_question,
    _time_limit,
    read_question,
)
from .query import ask as ask_graph
from .read_result import _stated_parties, facts_from_result
from .topics import FORMS, RELATED, asks_for_reply, ends_contract, mentions_act, subject, wording
from .wants import (
    BARRED,
    BREACH,
    DEFINED,
    FAILS,
    FORBIDS,
    FREE_EXIT,
    REMEDY,
    SUBJECTS,
    WANTS,
    WHERE,
    Subject,
    Want,
)
from .who import _first_parties
from .words import STOP, stem

type Fact = Extraction[object]

# How much each sign is worth. Set by hand on practice questions; none is worth much alone.
_FAILS_AT: Final = 0.12
_REMEDY_IN: Final = 0.07
_BOTH_IN: Final = 0.05
_CONSEQUENCE: Final = 0.08
_FORBIDS_IT: Final = 0.1
_DUTY_IN: Final = 0.08
_NAMED_DUTY: Final = 0.25
_OPENS: Final = 0.2
_SHARED: Final = 0.55
_SEARCHED: Final = 0.35
_SIGN: Final = 0.15
_TYPED: Final = 0.1
_TITLED: Final = 0.12
_NEAR_WORD: Final = 0.6
_IN_TITLE: Final = 0.6
_NEAR_TITLE: Final = 0.4
_OFF_SUBJECT: Final = 0.7
_WHERE_SUBJECT: Final = 1.8
_LEAST: Final = 0.55
_LEAST_BESIDE: Final = 0.34
_NEAR_BEST: Final = 0.45
_LONG: Final = 700
_HEADING: Final = 60
_BESIDE: Final = 0.25
_FITS: Final = 0.5
_EARLY: Final = frozenset({"parties", "date"})
_CAN_END: Final = re.compile(r"\b(?:notice|warning|who can|can (?:we|i|he|she|they))\b", re.I)
_LETTERS: Final = re.compile(r"[A-Za-z]{2,}")
_LONGEST_SAID: Final = 200
_TOLD: Final = (
    "party",
    "term.definition",
    "date.agreement",
    "date.effective",
    "prohibition",
    "obligation",
    "permission",
    "deadline",
    "payment.cap",
    "payment.floor",
    "money",
    "percent",
    "duration",
    "recurrence",
    "date",
)
_MEANS: Final = {"obligation": "duty of", "prohibition": "ban on", "permission": "right of"}
_BLANK: Final = re.compile(
    r"\[\s*(?:[·•●_.…\s-]*|(?:insert|date|enter|amount|number|name|address)\b[^\]]*)\]|_{3,}|…{2,}|\.{5,}",
    re.IGNORECASE,
)
_ITEM: Final = re.compile(r"\(?[a-z0-9.]{1,7}[).\s]|[•●▪*-]\s")
_CHOICE: Final = re.compile(r"\b(?:either|(?:any|one)\s+of|choose|select)\b", re.I)
_WORD: Final = re.compile(r"[A-Za-z][A-Za-z'’-]*|\d[\d,.]*")  # noqa: RUF001
_STOPS: Final = re.compile(r"(?<=[.;!?])[\"”)]*\s+(?=[\"“(\[A-Z0-9])|\n\s*\n")
_ABBREVIATED: Final = re.compile(
    r"\b(?:No|Nos|Inc|Ltd|Co|Corp|Mr|Mrs|Ms|Dr|St|v|Art|Sec|Sch|para|cl|U\.S|e\.g|i\.e|[A-Z])\.$"
)
_WEAK: Final = frozenset(
    terms(
        "no not neither within day days amount sum party parties order due return may other limit rate"  # noqa: E501
    )
)
_FILLER: Final = frozenset(
    stem(w)
    for w in (  # noqa: SIM905 - easier to read than a list
        "we us our ours they them their i me my he him his she her it its you your one ones "
        "what who whom whose when where which why how much many long soon often does do did done "
        "is are was were be been can could may might must shall should will would have has had "
        "get gets got getting give given go goes going let lets make makes made take takes need "
        "needs want wants happen happens happened thing things say says said tell tells talk "
        "agreement contract document deal party parties clause section part bit anything something "
        "someone anyone somebody else other others side sides either both each also just still "
        "ever already about under over into onto out up off down back if then than so too very "
        "any all some no not n't without before after during while until once here there this that "
        "these those allowed able supposed actually really exactly there's we've we're i'm i've "
        "it's what's who's where's he's they're don't doesn't didn't can't won't isn't aren't "
        "haven't hasn't couldn't wouldn't cover covers deal deals account set put"
    ).split()
)
_EACH: Final = re.compile(
    r"(?:(?:a|any|each|every|either|neither|no) party|(?:(?:both|all) )?parties)", re.I
)
_EXCERPT_CUE: Final = re.compile(
    r"\b(?:must|shall|may|can|could|should|cannot|require\w*|allow\w*|permit\w*|need\w*|"
    r"\w+n['\u2019]t|have\s+to|has\s+to|dut(?:y|ies)|oblig\w*|responsibilit\w*|rights?|"
    r"prohibit\w*|exempt\w*|forbidden|barred|entitled|jobs?|tasks?)\b",
    re.I,
)
_LITERAL_NAME: Final = re.compile(r"[A-Z][\w-]+(?:,? (?:[A-Z][\w-]+|plc)){0,4}")
_PAIR_START: Final = re.compile(r"(neither|either|both|each of) ", re.I)
_LONG_NAME: Final = re.compile(
    r"\b(?i:must|shall|does|may|can|most)\s+(?:(?i:the)\s+)?"
    r"([A-Z][\w&.'\u2019-]*(?:,?\s+[A-Z][\w&.'\u2019-]*){0,6},?\s+"
    r"(?i:plc|ltd|llp|llc|inc|corp|limited|incorporated|corporation|group|holdings|foundation))"
    r"\.?\s+(?=[a-z])"
)
_CAP_AMOUNT: Final = re.compile(
    r"[£€$]\s*[\d\[]|\d\s*%|\b(?:fees?|charges?|price|amounts?\s+(?:paid|payable))\b", re.I
)
_NEW_CLAUSE: Final = re.compile(r"\n[ \t]*(?:(?:section\s+)?\d+(?:\.\d+)*[.)]?|\([a-z]\))\s+", re.I)
_NO_CEILING: Final = re.compile(
    r"\b(?:not\s+(?:be\s+)?(?:limited|capped)|no\s+(?:limit|cap|liability\s+(?:is|shall|will))"
    r"|uncapped|unlimited)\b",
    re.I,
)


@dataclass(frozen=True, slots=True)
class PickedFact:
    """A passage picked for a question, and what was found in it."""

    kind: str
    """What it was picked as: a want such as "late" or "breach", or the kind of its duty."""
    start: int
    end: int
    text: str
    """The words of the contract, unchanged."""
    says: str
    """The facts in the passage in one plain line, or an empty string."""
    clause: str | None
    """The number of the clause it stands in."""
    score: float
    """For comparing picks of one question. It is not a probability."""


@dataclass(slots=True)
class _Sentence:
    span: Span
    text: str
    plain: str
    """The text with single spaces."""
    piece: int
    path: str
    clause: str | None
    words: frozenset[str]
    title: frozenset[str]
    facts: list[Fact]
    first: bool = False
    """Whether it opens a top-level clause."""
    types: frozenset[str] = frozenset()
    item: bool = False
    """A labelled duty can have just one word, as in '(b) pay'."""
    together: Span | None = None
    """A short list that opens here, or the context needed to quote a choice or condition."""


@final
class FactPicker:
    """Answers questions about one contract. Reading it is done once."""

    def __init__(self, result: ExtractionResult) -> None:
        """Take what ``extract()`` returned for the contract."""
        self._result: Final = result
        self._text: Final = result.document.text
        self._search: Final = ClauseSearch(keep=1)
        self._sentences: Final = _read(result)
        count = Counter(w for s in self._sentences for w in s.words)
        self._total: Final = len(self._sentences) or 1
        self._count: Final = count
        self._parties: Final = _stated_parties(result)
        self._names: Final = _names(self._parties)
        self._cap_names: Final = _cap_names(self._parties, result, self._names)
        self._terms: Final = _defined(result)

    def choose(self, question: str, *, most: int = 5) -> tuple[PickedFact, ...]:
        """Return the passages that answer ``question``, best first, at most ``most``.

        Empty means that nothing fits. It does not prove that the contract is silent.
        """
        if most < 1:
            raise ValueError("most must be at least 1")
        if (
            failure_questions.problem(question)
            and _read_question(question, self._names, None).event_problem
        ):
            return ()
        ask = _Question.read(question, self._names, self._terms, self._cap_names)
        if not self._sentences or ask.duty.ambiguous_party or (ask.duty.caps and ask.duty.refusal):
            return ()
        category = _category_request(question)
        if not category and not ask.terms and self._missing_name(question):
            return ()
        linked: list[tuple[float, int, str]] | None
        if category:
            linked = self._passages({m.duty for m in ask_graph(self._timeline, question).matches})
        elif warranty_questions.CUE.search(question) and warranty_questions.request(
            _clause_command(" ".join(question.split()))[1]
        ):
            # Also keep a refusal for an unknown beneficiary. Ranking on the
            # product alone could suggest an indemnity owed in the other direction.
            answer = ask_graph(self._with_remedies, question)
            linked = self._passages({m.duty for m in answer.matches})
        elif not ask.terms and deadline_questions.requested(question):
            linked = self._relative_deadline(question, ask)
        else:
            linked = self._linked(question, ask) if self._names and not ask.terms else None
        if linked is not None:
            ranked = linked
        else:
            if (
                not ask.duty.party
                and not ask.terms
                and not ask.wants
                and _EXCERPT_CUE.search(question)
            ):
                ask = self._in_excerpt(question, ask)
                if ask.eligible is not None and not ask.eligible:
                    return ()
            if _timed_request(ask.duty, ask.wants):
                if not (timed := self._in_time(ask.duty, ask.eligible)):
                    return ()
                ask = replace(ask, eligible=timed)
            ranked = self._rank(ask)
        out: list[PickedFact] = []
        best = ranked[0][0] if ranked else 0.0
        if best < _LEAST:
            return ()
        for score, index, kind in ranked:
            if score < _NEAR_BEST * best or len(out) >= most:
                break
            s = self._sentences[index]
            span = self._whole(index, any_line=kind == "parties")
            if linked is None and not ask.wants and not ask.terms:
                span = self._around(index, span)
            if any(p.start < span.end and span.start < p.end for p in out):
                continue
            out.append(
                PickedFact(
                    kind=kind,
                    start=span.start,
                    end=span.end,
                    text=self._text[span.start : span.end],
                    says=_says(self._text[span.start : span.end], self._facts(span)),
                    clause=s.clause,
                    score=round(score, 4),
                )
            )
        return tuple(out)

    @cached_property
    def _labels(self) -> dict[str, frozenset[str]] | None:
        """Index the actions that name each actor in an excerpt without a preamble."""
        found: dict[str, set[str]] = {}
        known = {*self._names, *(p.id for p in self._parties)}
        legal = sorted(_label(p.name) for p in self._parties)
        has_duties = False
        for fact in self._result:
            if fact.kind not in ALL_KINDS:
                continue
            has_duties = True
            for part in fact.parts:
                if part.role not in {"actor", "counterparty"}:
                    continue
                surface = " ".join(self._text[part.start : part.end].split())
                if (full := _label(surface)) in known:
                    continue
                who = getattr(fact.value, "actor", None)
                acts = part.role == "actor" and isinstance(who, str) and _label(who) == full
                for label in _literal_names(surface, fact):
                    if label in known:
                        continue
                    actions = found.setdefault(label, set())
                    if acts and not _shared_start(label, legal):
                        actions.add(fact.id)
        if not has_duties:
            return None
        return {label: frozenset(ids) for label, ids in found.items()}

    def _in_excerpt(self, question: str, original: _Question) -> _Question:
        """Do not invent parties or extend a duty to everyone named in an excerpt."""
        index = self._labels
        if index is None:
            return original
        phrase = " ".join(question.split())
        plain = _label(phrase)
        labels = {k: k for k in index if k in plain}
        # A name in a condition or in "Pike's employees" may have no part
        # of its own. Only use such a name in the actor position. A subject
        # like "the Software" in the rest of a question must stay a topic.
        guesses = {
            name: name
            for match in _LITERAL_NAME.finditer(phrase)
            if len(name := _label(match[0])) >= 3
            and name not in self._names
            and name not in labels
            and name not in STOP
            and stem(name) not in _FILLER
            and not _EACH.fullmatch(name)
        }
        if guesses:
            owner, _, _ = _actor(phrase, self._names | labels | guesses)
            if owner and owner in guesses:
                labels[owner] = owner
        if not labels:
            return original
        ask = _Question.read(question, self._names | labels, self._terms, self._cap_names)
        actor = ask.duty.party
        if actor in labels and ask.duty.kinds != ALL_KINDS:
            if actor in guesses and ask.words and self._subject_only(actor):
                return original
            return replace(ask, eligible=index.get(actor, frozenset()))
        return original

    def _subject_only(self, name: str) -> bool:
        """Keep "What must the Notice include?" as a question about a subject."""
        return any(
            _label(self._text[part.start : part.end]) == name
            for fact in self._result
            if fact.kind in ALL_KINDS and not getattr(fact.value, "actor", None)
            for part in fact.parts
            if part.role == "subject"
        )

    @cached_property
    def _timeline(self) -> ContractGraph:
        """Read links once for deadlines, payments and acts with specific conditions."""
        return _timed_duties(facts_from_result(self._result))

    @cached_property
    def _with_remedies(self) -> ContractGraph:
        """Read direct links from original obligations to the actions that can follow."""
        return build_graph(facts_from_result(self._result))

    def _relative_deadline(
        self, question: str, ask: _Question
    ) -> list[tuple[float, int, str]] | None:
        """Apply the clock and its event even to an excerpt without a party table."""
        if not self._names and _EXCERPT_CUE.search(question):
            ask = self._in_excerpt(question, ask)
            if ask.eligible is not None and not ask.eligible:
                return []
        answer = ask_graph(self._timeline, question)
        if answer.query.refusal or answer.query.event_problem or answer.query.calendar_problem:
            return []
        if not answer.query.condition:
            return self._linked(question, ask) if self._names else None
        return self._passages(
            {m.duty for m in answer.matches if ask.eligible is None or m.duty in ask.eligible}
        )

    def _linked(self, question: str, ask: _Question) -> list[tuple[float, int, str]] | None:
        """Use the same actor and event checks for payments, receipts and conditional acts.

        An empty list means no duty met the conditions. None leaves the
        question to ordinary passage ranking, including searches for remedies.
        """
        # An open question such as “Who must inspect if ...?” has no
        # named actor or yes/no verb but still requires the same evidence.
        conditional = ask.duty.condition is not None
        if (
            not conditional
            and _CONDITION.search(question)
            and (
                ask.duty.party
                or ask.duty.action_verb
                or payment_guarantees.REQUEST.search(question)
                or re.search(rf"(?:^|,)\s*{_YES_NO}\b", question, re.I)
            )
        ):
            # A short legal name may identify a party in the graph even
            # when the introduction does not explicitly give it as an alias.
            names = self._timeline._cached(_party_names)
            conditional = bool(_command_and_condition(question, names)[1])
        command = _clause_command(question)[1]
        addressed = transfer_events.addressed(command)
        signing = signature_questions.mentions(command)
        if (
            not conditional
            and not ask.duty.receipt
            and not ask.duty.refusal
            and not addressed
            and not signing
            and not receipt_questions.CUE.search(command)
            and (ask.wants or not seeks_payment(ask.duty.topic))
            and not billing_questions.disputes_bill(ask.duty.topic, ask.duty.action_verb)
            and not could_name_recipient(command)
        ):
            return None
        graph = self._timeline
        query = read_question(graph, question)
        if query.ambiguous_party or query.refusal:
            return []
        if query.caps:
            return None  # The timeline omits cap amounts. Check each passage instead.
        signing = signing and bool(
            signature_questions.action(query.topic)
            or (not query.consequences and query.action_verb in {"sign", "execute"})
        )
        if (query._recipient or signing) and query.consequences:
            answer = ask_graph(self._with_remedies, question)
            duties = {m.duty for m in answer.matches}
            duties.update(c.duty for m in answer.matches for c in m.consequences if c.duty)
            return self._passages(duties)
        if (
            not (
                conditional
                or (addressed and query.action_verb)
                or signing
                or query.payee
                or query.action_verb == "pay"
                or seeks_payment(query.topic)
                or billing_questions.disputes_bill(query.topic, query.action_verb)
                or query.receipt
            )
            or query.consequences
        ):
            return None
        return self._passages({m.duty for m in ask_graph(graph, question).matches})

    def _passages(self, wanted: set[str]) -> list[tuple[float, int, str]]:
        """Find the sentence that states each selected action, in source order."""
        found = []
        for i, sentence in enumerate(self._sentences):
            if not wanted:
                break
            for fact in sentence.facts:
                if fact.id not in wanted:
                    continue
                action = next((p for p in fact.parts if p.role == "action"), None)
                if action and not sentence.span.start <= action.start < sentence.span.end:
                    continue
                wanted.remove(fact.id)
                found.append((1.0, i, fact.kind))
        return found

    def _in_time(self, query: Query, local: frozenset[str] | None) -> frozenset[str]:
        graph = self._timeline
        scope = Scope(graph, query.clause, query.passages)
        return frozenset(
            duty.id
            for duty in graph.nodes("duty")
            if (
                duty.id in local
                if local is not None
                else any(e.target == query.party for e in graph.out(duty.id, "bound"))
            )
            and _eligible(graph, duty, query, scope) is not None
        )

    def _missing_name(self, question: str) -> bool:
        """Avoid answering for Pike when asked about an unmentioned Pike Holdings Ltd."""
        source = None
        for mention in _LONG_NAME.finditer(question):
            name = _label(mention[1])
            if name in self._names:
                continue
            if source is None:
                source = _label(self._text)
            if name not in source:
                return True
        return False

    def _facts(self, span: Span) -> list[Fact]:
        """The facts of a sentence and of the lines that finish it, each once."""  # noqa: D401
        found: dict[tuple[str, int, int], Fact] = {}
        for s in self._sentences:
            if s.span.end <= span.start:
                continue
            if s.span.start >= span.end:
                break
            for f in s.facts:
                # A duty that spans a list belongs to the items that its own words are in.
                action = next((p for p in f.parts if p.role == "action"), None)
                if action is None or (action.start < span.end and span.start < action.end):
                    found[f.kind, f.start, f.end] = f
        return list(found.values())

    def _whole(self, index: int, *, any_line: bool = False) -> Span:
        """The sentence with the lines that finish it, such as the items after a colon."""  # noqa: D401
        picked = self._sentences[index]
        first = picked.span
        if picked.item or picked.together:
            return picked.together or first
        end = first.end
        opened = self._text[:end].rstrip().endswith((":", "—", "–"))  # noqa: RUF001
        for s in self._sentences[index + 1 :]:
            if s.first or s.span.end - first.start > _LONG:
                break
            if (
                opened
                and not any_line
                and any(f.kind in ALL_KINDS and f.start >= s.span.start for f in s.facts)
            ):
                break  # The next numbered duty has its own opening.
            last = self._text[first.start : end].rstrip()[-1:]
            follows = s.text[:1].islower() or (opened and (any_line or _ITEM.match(s.text)))
            if not (follows if last not in ".?!" or opened else False):
                break
            end = s.span.end
        return Span(first.start, end)

    def _around(self, index: int, span: Span) -> Span:
        """Return the whole paragraph: exceptions and limits often stand beside the answer."""
        picked = self._sentences[index]
        if picked.item or picked.together:
            return span
        piece = picked.piece
        first = last = index
        while first and self._sentences[first - 1].piece == piece:
            first -= 1
        while last + 1 < len(self._sentences) and self._sentences[last + 1].piece == piece:
            last += 1
        end = max(span.end, self._sentences[last].span.end)
        return Span(self._sentences[first].span.start, end)

    # -- scoring ---------------------------------------------------------------

    def _rarity(self, word: str) -> float:
        n = self._count.get(word, 0)
        return math.log(1 + (self._total - n + 0.5) / (n + 0.5))

    def _rank(self, ask: _Question) -> list[tuple[float, int, str]]:
        spans = [s.span for s in self._sentences]
        near = self._search.scores(self._text, spans, ask.text)
        top = max(near, default=0.0) or 1.0
        shared = [self._shared(ask, s) for s in self._sentences]
        beside: dict[int, float] = {}
        for value, s in zip(shared, self._sentences, strict=True):
            beside[s.piece] = max(beside.get(s.piece, 0.0), value)
        out: list[tuple[float, int, str]] = []
        allowed = None
        if ask.duty.caps and ask.duty.clause:
            graph = self._timeline
            scope = Scope(graph, ask.duty.clause, ())
            allowed = {citation(graph, graph.node(key)) for key in scope.clauses or ()}
        for index, s in enumerate(self._sentences):
            if allowed is not None and s.clause not in allowed:
                continue
            searched = near[index] / top
            score, kind = self._score(
                ask, s, (1 - _BESIDE) * shared[index] + _BESIDE * beside[s.piece], searched
            )
            if score >= _LEAST_BESIDE:
                out.append((score, index, kind))
        return sorted(out, key=lambda x: (-x[0], x[1]))

    def _shared(self, ask: _Question, s: _Sentence) -> float:
        """How much of what the question is about the sentence speaks of, 0 to 1."""
        total = got = 0.0
        for word, near in ask.words.items():
            weight = self._rarity(word)
            total += weight
            forms = FORMS.get(word)
            if word in s.words or (forms and not forms.isdisjoint(s.words)):
                got += weight
            elif near & s.words:
                got += _NEAR_WORD * weight
            elif word in s.title or (forms and not forms.isdisjoint(s.title)):
                got += _IN_TITLE * weight
            elif near & s.title:
                got += _NEAR_TITLE * weight
        return got / total if total else 0.0

    def _score(
        self, ask: _Question, s: _Sentence, shared: float, searched: float
    ) -> tuple[float, str]:
        base = _SHARED * shared + _SEARCHED * searched
        if ask.terms:
            for fact in s.facts:
                if fact.kind == "term.definition" and _term(fact) in ask.terms:
                    at = fact.start - s.span.start
                    return 1.6 - min(at, 400) / 1000 + 0.1 * shared, "definition"
        kind = ""
        if ask.duty.party:
            kind = next(
                (
                    f.kind
                    for f in s.facts
                    if f.kind in ask.duty.kinds and _acts(f, s.span, ask, self._parties)
                ),
                "",
            )
        if ask.wants:
            fits = [(self._fit(want, s, ask.duty), want) for want in ask.wants]
            fit, want = max(fits, key=lambda x: x[0])
            if fit > 0:
                return fit + 0.4 * base + (_NAMED_DUTY if kind else 0), want.name
            return 0.0, ""
        if (
            not ask.duty.party
            and asks_for_reply(ask.words.keys())
            and not mentions_act(s.words, "respond", frozenset(ask.words))
        ):
            return 0.0, ""
        if ask.duty.action_verb:
            if not mentions_act(s.words, ask.duty.action_verb, ask.duty.topic):
                return 0.0, ""
            if kind:
                base += _NAMED_DUTY
            else:
                if not _literal_act(s, ask):
                    return 0.0, ""
                kind = "passage"
        if ask.duty.party and ask.duty.kinds != ALL_KINDS:
            if not kind:
                return 0.0, ""
            if not ask.words:
                return 1.0, kind
        if kind:
            base += _DUTY_IN * shared
        else:
            kind = _norm(s.facts)
        if ask.subjects:
            each = [self._treats(subject, s) for subject in ask.subjects]
            treats = sum(each) / len(each)
            base = base * (1 if treats else _OFF_SUBJECT) + treats * (
                _WHERE_SUBJECT if ask.where else 1
            )
        if kind and not ask.where:
            base += _DUTY_IN
        if ask.breach:
            fails, remedy = bool(FAILS.search(s.plain)), bool(REMEDY.search(s.plain))
            base += _FAILS_AT * fails + _REMEDY_IN * remedy + _BOTH_IN * (fails and remedy)
            base += _CONSEQUENCE * any(f.kind == "consequence" for f in s.facts)
        if ask.barred and FORBIDS.search(s.plain):
            base += _FORBIDS_IT
        if ask.where and s.first:
            base += _OPENS
        return base, kind or "passage"

    def _treats(self, subject: Subject, s: _Sentence) -> float:
        sign = bool(subject.signs.search(s.plain))
        typed = any(t in s.types for t in subject.types)
        titled = bool(subject.signs.search(s.path))
        return _SIGN * sign + _TYPED * typed + _TITLED * titled

    def _fit(self, want: Want, s: _Sentence, duty: Query) -> float:
        """How well a sentence shows that it holds what is wanted. 0 when it does not."""
        party = duty.party
        if want.name == "cap":
            score = self._cap(s, duty, want)
            if score is not None:
                return score
        sure = bool(want.sure.search(s.plain))
        if not sure and not want.signs.search(s.plain):
            return 0.0
        if want.name == "notice" and "contract" in duty.topic and not ends_contract(s.plain):
            return 0.0
        if want.name == "notice" and party:
            owners = [
                actor
                for fact in s.facts
                if fact.kind in ALL_KINDS
                and isinstance(actor := getattr(fact.value, "actor", None), str)
            ]
            if any(_named(actor, self._names) for actor in owners) and not any(
                _actor_matches(actor, party, self._names, self._parties) for actor in owners
            ):
                return 0.0
        kinds = {f.kind for f in s.facts} | s.types
        support = sum(k in kinds for k in want.kinds)
        score = 0.35 + 0.3 * sure + 0.1 * min(3, support)
        if want.titles.search(s.path):
            score += 0.1
        if want.wrong.search(s.plain):
            # A right to end for breach is no right to end without a reason.
            free = want.name != "notice" or FREE_EXIT.search(s.plain)
            score -= 0.25 if free else 0.45
        if want.name in _EARLY:
            score += 0.3 * max(0.0, 1 - s.span.start / max(6000, 0.2 * len(self._text)))
        return score if score >= _FITS else 0.0

    @cached_property
    def _cap_pattern(self) -> str:
        return _names_pattern(self._cap_names)

    def _cap(self, s: _Sentence, duty: Query, want: Want) -> float | None:
        """Prefer a typed liability limit for the party whose exposure was asked about."""
        party = duty.party
        body = _NEW_CLAUSE.split(s.text)[-1]
        start = s.span.end - len(body)
        if duty.payee:
            recipient, unclear = cap_questions.recipient(
                body, self._cap_names, self._cap_pattern, statement=True
            )
            if unclear or (recipient and recipient != duty.payee):
                return 0.0
            if not recipient and not cap_questions.GENERAL.search(body):
                return 0.0
        if _NO_CEILING.search(body):
            return 0.0
        score = 0.0
        for fact in s.facts:
            if (
                fact.kind != "payment.cap"
                or getattr(fact.value, "bound", None) != "at_most"
                or not start <= fact.start < fact.end <= s.span.end
            ):
                continue
            # A model can give a price increase the purpose "liability" from
            # a nearby heading. Require local evidence of whose limit or what kind.
            parts = fact.parts_of("liable") or tuple(
                p
                for p in fact.parts_of("purpose")
                if self._text[p.start : p.end].lower() in {"liable", "liability", "liabilities"}
            )
            for part in parts:
                if not start <= part.start < part.end <= fact.start:
                    continue
                if not party:
                    return 0.9
                if part.role == "liable":
                    who = re.sub(r"'s?$", "", _label(self._text[part.start : part.end]))
                else:
                    # "Supplier's liability to Buyer" can name two parties.
                    # A possessive or "liability of" identifies the owner.
                    before = _label(self._text[start : part.start]) + " "
                    names = rf"({self._cap_pattern}|{_EACH.pattern})"
                    owner = re.search(
                        rf"(?<!\w){names}'s? {cap_questions.QUALIFIERS}$", before
                    ) or re.match(
                        rf"of (?:the )?{names}(?!\w)", _label(self._text[part.end : fact.start])
                    )
                    if not owner:
                        continue
                    who = owner[1]
                if _EACH.fullmatch(who):
                    score = 0.7
                elif _actor_matches(who, party, self._cap_names, self._parties):
                    return 1.2
        if party:
            return score
        # With no typed limit, require a local amount and words that limit liability.
        plain = " ".join(body.split())
        if want.signs.search(plain) and _CAP_AMOUNT.search(plain) and not want.wrong.search(plain):
            return None
        return 0.0


def _timed_request(query: Query, wants: tuple[Want, ...]) -> bool:
    """Only filter direct lists of one actor's duties by their linked time limits."""
    return bool(
        query.party
        and query.kinds != ALL_KINDS
        and not wants
        and (query.within or query.ahead or query.due_by)
    )


@dataclass(frozen=True, slots=True)
class _Question:
    text: str
    words: dict[str, frozenset[str]]
    wants: tuple[Want, ...]
    subjects: tuple[Subject, ...]
    duty: Query
    others: frozenset[str]
    terms: frozenset[str]
    breach: bool
    barred: bool
    where: bool
    names: dict[str, str | None]
    eligible: frozenset[str] | None = None

    @classmethod
    def read(
        cls,
        text: str,
        names: dict[str, str | None],
        defined: dict[str, frozenset[str]],
        cap_names: dict[str, str | None],
    ) -> _Question:
        plain = text.replace("’", "'").replace("‘", "'")  # noqa: RUF001
        search = plain if DEFINED.search(plain) else wording(plain)
        words = {
            stem(w): RELATED.get(stem(w), frozenset()) | frozenset(legal_words(w)) - _WEAK
            for w in _words(search)
            if stem(w) not in _FILLER and len(w) > 1
        }
        wants = tuple(w for w in WANTS if w.asked.search(plain) and not w.unless.search(plain))
        names_asked = {w.name for w in wants}
        if "term" in names_asked and not _CAN_END.search(plain):
            wants = tuple(w for w in wants if w.name != "notice")
        found: set[str] = set()
        if DEFINED.search(plain) and "parties" not in names_asked:
            asked = frozenset(words)
            fits = {n: t for n, t in defined.items() if t and t <= asked}
            quoted = {q.lower() for q in re.findall(r"[\"“']([^\"”']{2,60})[\"”']", text)}
            exact = {n for n in fits if n.lower() in quoted}
            longest = max((len(t) for t in fits.values()), default=0)
            found = exact or {n for n, t in fits.items() if len(t) == longest}
        breach = bool(BREACH.search(plain))
        duty = Query()
        others = frozenset[str]()
        if names and not (found or "parties" in names_asked):
            duty = _read_question(plain, names, None)
            if duty.party and not (wants or duty.action_verb) and asks_for_reply(duty.topic):
                # Keep the party who owes the reply, including in “what if”
                # questions where a passage repeating the order is insufficient.
                duty = replace(duty, action_verb="respond", consequences=False)
            if duty.action_verb and names_asked == {"notice"}:
                # “Can the Buyer cancel orders?” asks about the act itself.
                # A notice period for ending the contract cannot answer it.
                wants = ()
            if "cap" in names_asked:
                duty = _read_cap(plain, cap_names, duty.party, None)
            if not (duty.caps or duty._recipient or duty.refusal) and (
                duty.consequences
                or duty.payee
                or ((duty.clause or duty.ahead or duty.due_by) and not _timed_request(duty, wants))
                or duty.calendar_problem
            ):
                # Preserve the original search when an answer can span several
                # clauses or needs links beyond the action in this passage.
                # Keep incomplete dates too. Otherwise "by 2028" lists every duty.
                duty = Query(ambiguous_party=duty.ambiguous_party, condition=duty.condition)
            elif duty.party and (duty.kinds != ALL_KINDS or duty.action_verb) and not wants:
                # The actor, kind and deadline are checked on the same action.
                # Ranking on the legal name alone just picks the introduction.
                words = {w: words.get(w, RELATED.get(w, frozenset())) for w in sorted(duty.topic)}
                search = " ".join(w for w in _words(search) if stem(w) in words)
                others = _named(plain, names) - {duty.party}
                breach = False  # "What can the Buyer do?" also starts "What can".
        return cls(
            text=search,
            words=words,
            wants=() if found else wants,
            subjects=tuple(s for s in SUBJECTS if s.asked.search(plain)),
            duty=duty,
            others=others,
            terms=frozenset(found),
            breach=breach,
            barred=bool(BARRED.search(plain)),
            where=bool(WHERE.search(plain)),
            names=names,
        )


def choose_facts(
    result: ExtractionResult, question: str, *, most: int = 5
) -> tuple[PickedFact, ...]:
    """Pick the passages of a contract that answer one question, best first.

    ``result`` is what ``extract()`` returned. For several questions about the same
    contract, make one :class:`FactPicker` and call its ``choose``.
    """
    return FactPicker(result).choose(question, most=most)


def _words(text: str) -> list[str]:
    plain = (w.strip("'").lower().removesuffix("'s") for w in _WORD.findall(text))
    words = [w for w in plain if w not in STOP]
    if ends_contract(text):
        words.append("contract")
    return words


def _stems(text: str) -> list[str]:
    return [stem(w) for w in _words(text)]


def _read(result: ExtractionResult) -> list[_Sentence]:
    text = result.document.text
    analysis = analyze(result.document)
    positions = [clause.start for clause in analysis.clauses]
    siblings = {b.start for a, b in pairwise(analysis.clauses) if a.parent == b.parent}
    duties = [f for f in result if f.kind in ALL_KINDS]
    openings = sorted(f.start for f in duties)
    spans = _separate(cut(text, analysis), text, openings, analysis.clauses, positions)
    entries = _entries(text, duties, openings)
    marks = {span.start: span for span, _ in entries.values()}
    if entries:
        spans = _separate_items(text, spans, marks)
    pieces = place(text, analysis, spans)
    labels = {clause.id: clause.full for clause in analysis.clauses}
    opens = {
        p.span.start
        for p, q in zip(pieces, (None, *pieces), strict=False)
        if q is None or p.top != q.top
    }
    tops = {clause.start for clause in analysis.clauses if clause.parent is None}
    out: list[_Sentence] = []
    for number, piece in enumerate(pieces):
        title = frozenset((*_stems(wording(piece.path)), *terms(piece.path)))
        item = piece.span == marks.get(piece.span.start)
        for span in (piece.span,) if item else _split(text, piece.span, siblings):
            words = text[span.start : span.end]
            if not item and len(_LETTERS.findall(words)) < 2:  # page numbers and empty lines
                continue
            at = Span(span.start, span.start + 1) if item else span
            out.append(
                _Sentence(
                    span=span,
                    text=words,
                    plain=" ".join(words.split()),
                    piece=number,
                    path=piece.path,
                    clause=_citation(analysis.clauses, positions, at)
                    or labels.get(piece.clause or ""),
                    words=frozenset((*_stems(wording(words, duty=True)), *terms(words))),
                    title=title,
                    facts=[],
                    first=span.start in opens or span.start in tops,
                    item=item,
                )
            )
    starts = [s.span.start for s in out]
    types: dict[int, set[str]] = {}
    lists: dict[tuple[int, int], list[tuple[int, Fact]]] = {}
    for fact in result.extractions:
        family = fact.kind.split(".")[0]
        if family in {"finding", "mention"} or fact.kind in {"term.use", "clause.numbered"}:
            continue
        if entry := entries.get(fact.id):
            span, trigger = entry
            index = bisect_left(starts, span.start)
            if index < len(out) and out[index].span == span:
                # A duty starts at the shared subject, but only its opening
                # line and its own item can answer a question about the act.
                out[index].facts.append(fact)
                head = bisect_right(starts, trigger) - 1
                if 0 <= head < index and trigger < out[head].span.end:
                    lists.setdefault((head, trigger), []).append((index, fact))
                continue
        index = max(0, bisect_right(starts, fact.start) - 1)
        while index < len(out) and out[index].span.start < fact.end:
            if out[index].span.end > fact.start:
                if family == "clause":
                    types.setdefault(index, set()).add(fact.kind)
                else:
                    out[index].facts.append(fact)
            index += 1
    for index, kinds in types.items():
        out[index].types = frozenset(kinds)
    for (head, _), group in lists.items():
        _complete_list(text, out, head, group)
    return out


def _entries(
    text: str, duties: Sequence[Fact], openings: Sequence[int]
) -> dict[str, tuple[Span, int]]:
    """Locate a list item's own label separately from its shared trigger."""
    out: dict[str, tuple[int, int]] = {}
    ends: dict[int, int] = {}
    actions: dict[int, int] = {}
    for fact in duties:
        label = getattr(fact.value, "label", None)
        if not isinstance(label, str) or not label:
            continue
        action = next((p for p in fact.parts if p.role == "action"), None)
        trigger = next((p for p in fact.parts if p.role == "trigger"), None)
        if not action or not trigger:
            continue
        marker = label + "." if label.isdecimal() else label
        start = text.rfind(marker, max(fact.start, action.start - _LONG), action.start)
        if start < 1 or (not text[start - 1].isspace() and text[start - 1] not in ":;"):
            continue
        end = fact.end
        if not start < action.start < action.end <= end <= len(text):
            continue
        if end < len(text) and text[end] in ".,;!?":
            end += 1
        out[fact.id] = start, trigger.start
        actions[start] = max(action.end, actions.get(start, 0))
        ends[start] = max(end, ends.get(start, 0))  # "(a) to sign and to file" has two verbs.
    for start, following in pairwise(sorted(ends)):
        if actions[start] <= following < ends[start]:
            # "(a) copy or (b) sell without consent" shares a final exception.
            # Only the action belongs at the earlier label.
            ends[start] = actions[start]
    # Keep the ordinary passage boundaries for a nested duty with its own
    # subject. An older extraction may even include the next numbered clause.
    for start, end in list(ends.items()):
        i = bisect_right(openings, start)
        if end - start > _LONG or (i < len(openings) and openings[i] < end):
            del ends[start]
    return {
        key: (Span(start, ends[start]), trigger)
        for key, (start, trigger) in out.items()
        if start in ends
    }


def _separate_items(text: str, spans: list[Span], marks: dict[int, Span]) -> list[Span]:
    """Keep numbered actions apart even when search groups them as short lines."""
    pending = iter(sorted(marks))
    mark = next(pending, None)
    out: list[Span] = []

    def rest(a: int, b: int) -> None:
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            out.append(Span(a, b))

    covered = 0
    for span in spans:
        if covered <= span.start and (mark is None or mark >= span.end):
            out.append(span)
            continue
        start = max(covered, span.start)
        while mark is not None and mark < span.end:
            item = marks[mark]
            mark = next(pending, None)
            if item.start < start or (mark is not None and mark < item.end):
                continue
            rest(start, item.start)
            out.append(item)
            start = covered = item.end
        rest(start, span.end)
    return out


def _complete_list(
    text: str, sentences: list[_Sentence], head: int, group: list[tuple[int, Fact]]
) -> None:
    """Give the opening line a whole short list, but never a different actor or kind."""
    lead = sentences[head]
    last = max(i for i, _ in group)
    end = sentences[last].span.end
    if not lead.text.endswith(":") or end - lead.span.start > _LONG:
        return
    if len({(f.kind, getattr(f.value, "actor", None)) for _, f in group}) != 1:
        return
    if {i for i, _ in group} != set(range(head + 1, last + 1)):
        return
    members = {f.id for _, f in group}
    if any(
        f.kind in ALL_KINDS and f.id not in members
        for s in sentences[head : last + 1]
        for f in s.facts
    ):
        return  # another actor or trigger inside an item
    choice = bool(_CHOICE.search(lead.plain))
    for i in range(head + 1, last + 1):
        gap = text[sentences[i - 1].span.end : sentences[i].span.start].strip()
        if gap.lower() not in ("", "and", "or"):
            return
        choice |= gap.lower() == "or"
    lead.facts.extend(f for _, f in group)
    lead.together = Span(lead.span.start, end)
    if (choice and group[0][1].kind == "obligation") or any(
        p.role in {"condition", "exception", "timing"} and not sentences[i].span.contains(p.span)
        for i, f in group
        for p in f.parts
    ):
        for i, _ in group:
            sentences[i].together = lead.together


def _separate(
    spans: list[Span],
    text: str,
    duties: Sequence[int],
    clauses: Sequence[Clause],
    positions: Sequence[int],
) -> list[Span]:
    """Separate short independent provisions joined for word search."""
    # Search groups a label or heading with what follows it. A whole duty
    # such as "1.1 Orla shall sign." can be just as short as a heading.
    if not duties or len(clauses) < 2:
        return spans
    out = []
    for span in spans:
        start = span.start
        first = max(1, bisect_right(positions, start))
        for i in range(first, bisect_left(positions, span.end)):
            left, right = clauses[i - 1], clauses[i]
            if left.start < start or left.end > right.start:
                continue
            # A duty with its own opening in the next provision starts a
            # new passage. Items sharing an earlier trigger stay together.
            act = bisect_left(duties, right.start)
            if (
                act < len(duties)
                and duties[act] < min(span.end, right.end)
                and not text[left.end : right.start].strip()
            ):
                out.append(Span(start, left.end))
                start = right.start
        out.append(span if start == span.start else Span(start, span.end))
    return out


def _citation(clauses: Sequence[Clause], positions: Sequence[int], span: Span) -> str | None:
    """Cite the numbered provision even when its heading shares the search passage."""
    after = bisect_right(positions, span.start)
    here = clauses[after - 1] if after and span.start < clauses[after - 1].end else None
    # A heading can precede a chain of labels, as in "1. Title 1.1 (a)".
    # Once inside it, follow children only. Stop at a neighbouring provision.
    while after < len(clauses) and positions[after] < min(span.end, span.start + _HEADING):
        child = clauses[after]
        if here and here.start >= span.start and child.parent != here.id:
            break
        here = child
        after += 1
    return here.full if here else None


def _split(text: str, span: Span, siblings: set[int]) -> Iterable[Span]:
    start = span.start
    for match in _STOPS.finditer(text, span.start, span.end):
        closed = "\n" in match[0] and (text[match.start() - 1] in ".;" or match.end() in siblings)
        if match.start() - start < (8 if closed else 30) or _ABBREVIATED.search(
            text, start, match.start()
        ):
            continue
        yield Span(start, match.start())
        start = match.end()
    if start < span.end:
        yield Span(start, span.end)


def _label(name: str) -> str:
    return " ".join(name.lower().replace("\u2019", "'").split()).removeprefix("the ")


def _names(parties: tuple[Party, ...]) -> dict[str, str | None]:
    """Index every declared party name or role by party id. Mark shared names."""
    names: dict[str, str | None] = {}
    for party in parties:
        for way in (party.name, *party.aliases):
            if not isinstance(way, str) or len(key := _label(way)) < 3:
                continue
            if names.setdefault(key, party.id) != party.id:
                names[key] = None
    return names


def _cap_names(
    parties: tuple[Party, ...], result: ExtractionResult, names: dict[str, str | None]
) -> dict[str, str | None]:
    """Only trust an observed short form that starts a unique legal name."""
    out = names.copy()
    legal = sorted(_label(p.name) for p in parties)
    for party in parties:
        source = result.get(party.id)
        if not source:
            continue
        for short in getattr(source.value, "short_names", ()):
            key = _label(short)
            if len(key) < 4 or key in STOP or not _label(party.name).startswith(f"{key} "):
                continue
            shared = _shared_start(key, legal)
            out[key] = None if shared or out.get(key, party.id) != party.id else party.id
    return out


def _shared_start(key: str, legal: Sequence[str]) -> bool:
    """Check for two registered names beginning with the same words."""
    second = bisect_right(legal, f"{key} ") + 1
    return second < len(legal) and legal[second].startswith(f"{key} ")


def _literal_names(surface: str, fact: Fact) -> tuple[str, ...]:
    """Read an exact title, splitting a pair only with explicit distribution."""
    names = [surface]
    if start := _PAIR_START.match(surface):
        join = {"neither": "nor", "either": "or"}.get(start[1].lower(), "and")
        names = re.split(rf" {join} ", surface[start.end() :], flags=re.I)
        if len(names) != 2:
            return ()
    elif " and " in surface.lower():
        trigger = next((p for p in fact.parts if p.role == "trigger"), None)
        if not trigger or not re.match(r"\s+each\b", fact.text[trigger.end - fact.start :], re.I):
            return ()
        names = re.split(" and ", surface, flags=re.I)
        if len(names) != 2:
            return ()
    for name in names:
        label = _label(name)
        if (
            label in STOP
            or len(label) < 3
            or _EACH.fullmatch(label)
            or not _LITERAL_NAME.fullmatch(re.sub(r"^the ", "", name, flags=re.I))
        ):
            return ()
    return tuple(map(_label, names))


def _named(text: str, names: dict[str, str | None]) -> frozenset[str]:
    """Recognise whole names, including when an alias occurs inside a longer name."""
    pattern = rf"(?<!\w){_names_pattern(names)}(?!\w)"
    return frozenset(
        owner for m in re.finditer(pattern, _label(text)) if (owner := names.get(m[0]))
    )


def _defined(result: ExtractionResult) -> dict[str, frozenset[str]]:
    return {
        _term(f): frozenset(_stems(_term(f)))
        for f in result.extractions
        if f.kind == "term.definition"
    }


def _term(fact: Fact) -> str:
    return str(getattr(fact.value, "normalized", None) or fact.text)


def _norm(facts: Sequence[Fact]) -> str:
    for kind in ("prohibition", "obligation", "permission", "exemption", "consequence"):
        if any(f.kind == kind for f in facts):
            return kind
    return ""


def _actor_matches(
    who: str, actor: str, names: dict[str, str | None], parties: tuple[Party, ...]
) -> bool:
    label = _label(who)
    if label in names:
        return names[label] == actor
    if _EACH.fullmatch(label):
        return True
    if actor in _first_parties(who, parties):
        return True
    # "Either the Buyer or the Supplier". Never split a registered full name.
    pair = re.split(r" (?:or|and|nor) ", re.sub(r"^(?:either|neither|both) ", "", label))
    ids = {names.get(_label(n)) for n in pair}
    return len(pair) == 2 and None not in ids and actor in ids


def _opens_list(fact: Fact, span: Span, ask: _Question) -> bool:
    """Check whether the question concerns the opening words of a numbered list."""
    if ask.wants or ask.duty.kinds == ALL_KINDS:
        return False
    if not getattr(fact.value, "label", None) or ask.others or _timed_request(ask.duty, ask.wants):
        return False
    trigger = next((p for p in fact.parts if p.role == "trigger"), None)
    if not trigger or not span.start <= trigger.start < trigger.end <= span.end:
        return False
    lead = fact.text[trigger.end - fact.start : span.end - fact.start].rstrip()
    if not lead.endswith(":"):
        return False
    return ask.words.keys() <= {stem(w) for w in _words(lead)}


def _literal_act(sentence: _Sentence, ask: _Question) -> bool:
    """Offer the original passage when the reader missed the act or its subject."""
    duty = ask.duty
    if not duty.action_verb or not duty.party or duty._recipient:
        return False
    # A role such as Seller cannot stand in for "sell". Require the whole
    # topic here, without synonyms, or the name alone could decide the result.
    if not duty.topic <= subject(sentence.text):
        return False
    verb = stem(duty.action_verb)
    if not any(stem(w) == verb for w in _words(wording(sentence.text)) if w not in ask.names):
        return False
    named = _named(sentence.text, ask.names)
    if (
        named
        and duty.party not in named
        and re.search(r"\b(?:shall|must|may|can|will)\b", sentence.plain, re.I)
    ):
        return False
    for fact in sentence.facts:
        if fact.kind not in ALL_KINDS:
            continue
        who = getattr(fact.value, "actor", None)
        actors = _named(who, ask.names) if isinstance(who, str) else frozenset()
        if actors and duty.party not in actors and not named:
            return False
        for part in fact.parts:
            if part.role not in {"action", "condition", "exception"} or not (
                fact.start <= part.start < part.end <= fact.end
            ):
                continue
            body = fact.text[part.start - fact.start : part.end - fact.start]
            if part.role != "action" and duty.topic <= set(_stems(wording(body))):
                return False
            # The party can also be the recipient of the other side's act.
            if (
                actors
                and duty.party not in actors
                and part.role == "action"
                and _stems(wording(body))[:1] == [verb]
            ):
                return False
    return True


def _acts(
    fact: Fact,
    span: Span,
    ask: _Question,
    parties: tuple[Party, ...],
) -> bool:
    """Require the actor of this action, not a recipient or a neighbouring list item."""
    names = ask.names
    who = getattr(fact.value, "actor", None)
    duty = ask.duty
    if not duty.party:
        return False
    if ask.eligible is not None:
        if fact.id not in ask.eligible:
            return False
    elif not isinstance(who, str) or not _actor_matches(who, duty.party, names, parties):
        return False
    action = next((p for p in fact.parts if p.role == "action"), None)
    if action and (action.end <= span.start or span.end <= action.start):
        return _opens_list(fact, span, ask)
    if action and duty.action_verb and not ask.wants:
        act = fact.text[action.start - fact.start : action.end - fact.start]
        if duty._recipient:
            # Excerpts can lack a party list and use literal actor names.
            # Require this recipient in the same action as the sender.
            sent = transfer_events.read(act, _names_pattern(names), command=True)
            if not sent or not sent.name or names.get(_label(sent.name)) != duty._recipient:
                return False
        if not mentions_act(
            {stem(w) for w in _words(wording(act, duty=True)) if w not in names},
            duty.action_verb,
            duty.topic,
        ):
            return False
    if ask.others or (action and ask.words and duty.kinds != ALL_KINDS and not ask.wants):
        # "Seller" and "sell" have the same stem. A party's title cannot
        # establish that a sale is required. Check the words of this act.
        body = " ".join(
            fact.text[p.start - fact.start : p.end - fact.start]
            for p in fact.parts
            if p.role in {"action", "condition", "exception", "timing", "counterparty"}
            and fact.start <= p.start < p.end <= fact.end
        )
        if ask.others and not ask.others <= _named(f"{who or ''} {body}", names):
            return False
        words = {stem(w) for w in _words(wording(body)) if w not in names}
        if ask.words and not any(w in words or near & words for w, near in ask.words.items()):
            return False
    if ask.eligible is not None or duty.within is None:
        return True
    # A list can carry several separate time limits, all in the same sentence.
    # Check this duty's timing, never a duration in an adjacent item or condition.
    for part in fact.parts:
        if part.role == "timing" and fact.start <= part.start < part.end <= fact.end:
            limit, _, _ = _time_limit(fact.text[part.start - fact.start : part.end - fact.start])
            if limit and limit.fits(duty.within, strict=duty.strict_within) != "no":
                return True
    return False


def _says(text: str, facts: Iterable[Fact]) -> str:
    """What the facts in a passage mean, in one short line."""  # noqa: D401
    lines: dict[str, None] = {}
    if _BLANK.search(text):
        lines["left blank in this contract"] = None
    order = {kind: number for number, kind in enumerate(_TOLD)}
    told = (f for f in facts if f.kind in order)
    for fact in sorted(told, key=lambda f: (order[f.kind], f.start)):
        line = _tell(fact)
        if fact.kind == "duration" and any(line in known for known in lines):
            continue  # part of a time limit already told
        if line and sum(map(len, lines)) + len(line) <= _LONGEST_SAID:
            lines[line] = None
    return "; ".join(lines)


def _tell(fact: Fact) -> str:
    value = fact.value
    words = " ".join(fact.text.split())
    match fact.kind:
        case "party":
            name, role = getattr(value, "name", None), getattr(value, "role", None)
            called = [a for a in (role, *getattr(value, "aliases", ())) if a and a != name]
            known = str(name) if name else "name left blank"
            return f"party: {known}" + (f", called {_quoted(called[:3])}" if called else "")
        case "obligation" | "prohibition" | "permission":
            who = getattr(value, "actor", None)
            return f"{_MEANS[fact.kind]} {who}" if who else ""
        case "term.definition":
            return f"defines {_quoted([_term(fact)])}"
        case "date.agreement" | "date.effective":
            what = "date of the contract" if fact.kind == "date.agreement" else "start date"
            return f"{what}: {_iso(value) or words}"
        case "date":
            return f"date: {_iso(value) or words}"
        case "payment.cap" | "payment.floor":
            return f"{'at most' if fact.kind == 'payment.cap' else 'at least'} {words}"
        case "deadline":
            return f"time limit: {words}"
        case _:
            return words


def _iso(value: object) -> str:
    year, month, day = (getattr(value, part, None) for part in ("year", "month", "day"))
    if not (isinstance(year, int) and isinstance(month, int) and isinstance(day, int)):
        return ""
    return f"{year:04}-{month:02}-{day:02}"


def _quoted(names: Iterable[str]) -> str:
    return " and ".join(f'"{name}"' for name in dict.fromkeys(names))
