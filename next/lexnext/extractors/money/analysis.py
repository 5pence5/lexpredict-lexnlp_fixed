# ruff: noqa: RUF001 - contracts use curly quotes and long dashes, so the word lists do too
"""Put it together: every amount in a document, with its formula, purpose and limits."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import localcontext

from .expr import (
    CONTEXT,
    Const,
    Expr,
    Fx,
    Input,
    Mul,
    Quantity,
    Var,
    evaluate,
    normal_name,
    to_text,
    variables,
)
from .formulas import Formula, FormulaReader
from .meaning import Cue, MeaningReader
from .named import LiabilityReader, note_places, statutory_interest
from .noise import is_printed_matter
from .phrases import ADVERBS, MONEY_WORDS
from .purpose import Amount
from .read import Mention, Reader
from .schedule import PaymentSchedule, ScheduleReader
from .worded import worded_payments
from .words import word_set

__all__ = ["FoundSchedule", "FoundTerm", "MoneyAnalysis", "MoneyTerm", "analyse"]


@dataclass(frozen=True, slots=True)
class MoneyTerm:
    """What one amount in a contract means.

    ``formula`` is a single :class:`Const` for a plain figure. ``bound`` says how it limits:
    ``at_most`` is a cap, ``at_least`` a floor, ``more_than`` and ``less_than`` are triggers, and
    ``range_low`` and ``range_high`` are the two ends of a range such as "$5 to $10".
    ``purpose`` says what it is for, or ``other`` when the text around it does not tell.
    """

    formula: Expr
    bound: str = "exact"
    purpose: str = "other"
    defined_as: str | None = None
    """The name the document gives this amount, such as "Purchase Price"."""
    issues: tuple[str, ...] = ()

    @property
    def inputs(self) -> tuple[Var, ...]:
        """Return what has to be supplied before the formula can be worked out."""
        return variables(self.formula)

    @property
    def is_cap(self) -> bool:
        """Whether this is the most that can be due."""
        return self.bound == "at_most"

    @property
    def is_floor(self) -> bool:
        """Whether this is the least that can be due."""
        return self.bound == "at_least"

    def evaluate(
        self,
        inputs: Mapping[str, Input] | None = None,
        *,
        fx: Fx | None = None,
        definitions: Mapping[str, Expr] | None = None,
    ) -> Quantity:
        """Work the amount out. See :func:`lexnext.extractors.money.expr.evaluate`."""
        return evaluate(self.formula, inputs, fx=fx, definitions=definitions)

    def __str__(self) -> str:
        sign = {"at_most": "≤ ", "at_least": "≥ ", "more_than": "> ", "less_than": "< "}
        sign |= {"range_low": "from ", "range_high": "up to "}
        sign["not_a_limit"] = "not limited to "
        return f"{self.purpose}: {sign.get(self.bound, '')}{to_text(self.formula)}"


@dataclass(frozen=True, slots=True)
class FoundTerm:
    """A term, where it is, and the words that decided its meaning."""

    start: int
    end: int
    term: MoneyTerm
    mentions: tuple[Mention, ...]
    bound_words: tuple[int, int] | None = None
    purpose_words: tuple[int, int] | None = None
    name_words: tuple[int, int] | None = None
    is_trigger: bool = False
    """The amount sets something off, as in "if 10% or more are returned". It limits no payment."""
    purpose_probability: float = 1.0
    """How sure the model is of the purpose, from 0 to 1. Not yet checked against real outcomes."""
    liable: tuple[int, int] | None = None
    """Where the text says whose liability a cap limits: "the Supplier's"."""
    scope: tuple[int, int] | None = None
    """What a cap covers, when a list gives a cap for each kind of loss."""
    is_paid: bool = False
    """The text says that a percentage is paid, although not what it is for."""
    is_note: bool = False
    """The amount stands in a note to the drafter or an example, not in the terms themselves."""


@dataclass(frozen=True, slots=True)
class FoundSchedule:
    """A payment schedule and where it is."""

    start: int
    end: int
    schedule: PaymentSchedule


@dataclass(frozen=True, slots=True)
class MoneyAnalysis:
    """Everything about money in one document."""

    text: str
    mentions: tuple[Mention, ...]
    terms: tuple[FoundTerm, ...]
    schedules: tuple[FoundSchedule, ...]

    @property
    def definitions(self) -> dict[str, Expr]:
        """Amounts the document names. A name given to two different amounts is left out."""
        named: dict[str, tuple[str, Expr]] = {}
        clashes: set[str] = set()
        for found in self.terms:
            name = found.term.defined_as
            if name is None:
                continue
            key = normal_name(name)
            if key in named and named[key][1] != found.term.formula:
                clashes.add(key)
            named.setdefault(key, (name, found.term.formula))
        return {name: expr for key, (name, expr) in named.items() if key not in clashes}

    def evaluate(
        self,
        term: MoneyTerm | FoundTerm,
        inputs: Mapping[str, Input] | None = None,
        *,
        fx: Fx | None = None,
    ) -> Quantity:
        """Work a term out, filling in amounts that the document itself defines."""
        inner = term.term if isinstance(term, FoundTerm) else term
        return inner.evaluate(inputs, fx=fx, definitions=self.definitions)


type PurposeReader = Callable[[str, Sequence[tuple[int, int]]], Sequence[tuple[str, float]]]
"""Takes a text and the places of amounts, and gives a purpose and its probability for each."""

_QUOTES = frozenset({'"', "“", "”", "‘", "’", "'"})


def analyse(
    text: str,
    *,
    dollar: str = "USD",
    dollar_basis: str = "assumed",
    purposes: PurposeReader | None = None,
) -> MoneyAnalysis:
    """Read one document. ``dollar`` is what a bare "$" means unless the text says otherwise,
    and ``dollar_basis`` is what the finds then give as ``currency_basis``.

    ``purposes`` says what amounts are for in place of the built-in model, for example a
    :class:`~lexnext.extractors.money.encoder.PurposeEncoder`.
    """
    with localcontext(CONTEXT):
        return _analyse(Reader(text, dollar=dollar, dollar_basis=dollar_basis), purposes)


def amounts(
    text: str, *, dollar: str = "USD", dollar_basis: str = "assumed"
) -> tuple[Mention, ...]:
    """Return only the quantities, as in :attr:`MoneyAnalysis.mentions`, without what they mean."""
    with localcontext(CONTEXT):
        reader = Reader(text, dollar=dollar, dollar_basis=dollar_basis)
        mentions = tuple(reader.mentions())
        if any(reader.low(m.last) in _RATE_WORDS for m in mentions):
            return _with_rates(FormulaReader(reader, mentions), mentions)
        return mentions


_RATE_WORDS = ADVERBS | {"per", "a", "an", "each", "every", "/", "."}


def _with_rates(grammar: FormulaReader, mentions: tuple[Mention, ...]) -> tuple[Mention, ...]:
    """Say what each figure is per, as in "£500 per month"."""
    found: list[Mention] = []
    for m in mentions:
        last, per = grammar.period_at(m.last) if m.form != "ratio" else (m.last, None)
        end = grammar.tokens[last - 1].end
        found.append(replace(m, per=per, rate_end=end) if per else m)
    return tuple(found)


_UNPAID = frozenset({"ownership", "performance", "other"})
# A share of time, work or people is nothing that anyone pays.
_TIME_AND_PEOPLE = word_set(
    "term period time day days hour hours week weeks month months year years duration workload "
    "schedule lifetime shift shifts employees workers workforce staff personnel students pupils "
    "passengers residents households distance length area"
)


def _base_words(expr: Expr) -> list[str]:
    """Return the words of what a percentage is taken of."""
    base = expr.items[1] if isinstance(expr, Mul) and len(expr.items) == 2 else None
    return normal_name(base.text or base.name).split() if isinstance(base, Var) else []


def _of_time(expr: Expr) -> bool:
    """Tell "25% of the fixed term" from a share of money."""
    base = expr.items[1] if isinstance(expr, Mul) and len(expr.items) == 2 else None
    if (
        not isinstance(base, Var)
        or not isinstance(expr, Mul)
        or not isinstance(expr.items[0], Const)
    ):
        return False
    words = normal_name(base.name).split()
    return bool(words) and words[-1] in _TIME_AND_PEOPLE and not MONEY_WORDS & set(words)


_BY_WORDS = 0.8  # a guess: payments given only in words are too few to measure this well
_BY_WORDING = frozenset({"penalty", "grant", "contribution", "refund", "security"})
_BY_RULE = 0.95  # how sure a purpose is when the wording of a liability cap decides it


def _analyse(reader: Reader, purposes: PurposeReader | None) -> MoneyAnalysis:
    text = reader.text
    mentions = tuple(reader.mentions())
    grammar = FormulaReader(reader, mentions)
    formulas = grammar.formulas()
    meaning = MeaningReader(reader, mentions)
    terms: list[FoundTerm] = []
    used: set[int] = set()
    firsts = [m.first for m in mentions]
    for formula in formulas:
        begin, end = bisect_left(firsts, formula.first), bisect_left(firsts, formula.last)
        members = mentions[begin:end]
        used.update(m.first for m in members)
        terms.append(_term(reader, meaning, formula, members))
    for m in mentions:
        if m.first not in used:
            terms.append(_term(reader, meaning, _plain(reader, grammar, m), (m,)))
    terms = [t for t in terms if not is_printed_matter(text, t.start, t.end)]
    if purposes:
        _ask(text, purposes, terms)
    _add_caps(reader, LiabilityReader(reader, mentions, grammar, formulas), terms)
    for first, last, rate in statutory_interest(reader):
        start, end = reader.tokens[first].start, reader.tokens[last - 1].end
        term = MoneyTerm(rate, "exact", "late_charge")
        terms.append(FoundTerm(start, end, term, (), purpose_probability=_BY_RULE))
    terms.extend(_worded(text, terms))
    terms.sort(key=lambda t: t.start)
    _mark_notes(note_places(reader), terms)
    schedules = tuple(
        FoundSchedule(reader.tokens[f.first].start, reader.tokens[f.last - 1].end, f.schedule)
        for f in ScheduleReader(reader, mentions, grammar, formulas).schedules()
    )
    return MoneyAnalysis(text, _with_rates(grammar, mentions), tuple(terms), schedules)


def _worded(text: str, terms: list[FoundTerm]) -> list[FoundTerm]:
    """Return the payments given only in words, where nothing else was read."""
    known = sorted((t.start, t.end) for t in terms)
    added: list[FoundTerm] = []
    for start, end, purpose, var in worded_payments(text):
        k = bisect_left(known, (end, 0))
        if any(last > start for _, last in known[max(0, k - 3) : k]):
            continue
        term = MoneyTerm(var, "exact", purpose)
        added.append(FoundTerm(start, end, term, (), purpose_probability=_BY_WORDS))
    return added


def _ask(text: str, purposes: PurposeReader, terms: list[FoundTerm]) -> None:
    """Replace what the built-in model says about each amount."""
    asked = [k for k, term in enumerate(terms) if term.mentions]
    places = [(terms[k].mentions[0].start, terms[k].mentions[0].end) for k in asked]
    for k, (label, probability) in zip(asked, purposes(text, places), strict=True):
        old = terms[k]
        if old.term.purpose in _BY_WORDING or (
            old.term.purpose == "other" and _of_time(old.term.formula)
        ):
            continue  # the words beside the amount settle it
        terms[k] = replace(
            old,
            term=replace(old.term, purpose=label),
            purpose_words=old.purpose_words if label == old.term.purpose else None,
            purpose_probability=probability,
        )


def _add_caps(reader: Reader, caps: LiabilityReader, terms: list[FoundTerm]) -> None:
    """Mark the amounts that cap a liability, and add the caps that have no figure."""
    tokens = reader.tokens
    at = {term.start: n for n, term in enumerate(terms)}
    for cap in caps.caps():
        start, end = tokens[cap.first].start, tokens[cap.last - 1].end
        words = (tokens[cap.words[0]].start, tokens[cap.words[1] - 1].end)
        liable = (tokens[cap.party[0]].start, tokens[cap.party[1] - 1].end) if cap.party else None
        issues = ("part_not_read",) if cap.is_draft else ()
        if cap.expr is not None:
            term = MoneyTerm(cap.expr, "at_most", "liability", issues=issues)
            found = FoundTerm(start, end, term, (), words, purpose_probability=_BY_RULE)
            terms.append(replace(found, liable=liable))
        elif start in at:
            old = terms[at[start]]
            terms[at[start]] = replace(
                old,
                term=replace(
                    old.term,
                    bound="at_most",
                    purpose="liability",
                    issues=tuple(dict.fromkeys((*old.term.issues, *issues))),
                ),
                bound_words=words,
                purpose_words=None if old.term.purpose != "liability" else old.purpose_words,
                purpose_probability=max(old.purpose_probability, _BY_RULE)
                if old.term.purpose == "liability"
                else _BY_RULE,
                liable=liable,
                scope=(tokens[cap.scope[0]].start, tokens[cap.scope[1] - 1].end)
                if cap.scope
                else None,
            )


def _mark_notes(places: list[tuple[int, int]], terms: list[FoundTerm]) -> None:
    for start, end in places:
        k = bisect_left(terms, start, key=lambda t: t.start)
        while k < len(terms) and terms[k].start < end:
            terms[k] = replace(terms[k], is_note=True)
            k += 1


def _plain(reader: Reader, grammar: FormulaReader, m: Mention) -> Formula:
    """Return a figure on its own, with its "per annum" or "per share"."""
    if m.quantity is None:
        return Formula(m.start, m.end, grammar.blank(m), m.first, m.last)
    last, per = grammar.period_at(m.last)
    expr: Expr = Const(replace(m.quantity, per=per) if per else m.quantity)
    return Formula(m.start, reader.tokens[last - 1].end, expr, m.first, last)


def _term(
    reader: Reader, meaning: MeaningReader, formula: Formula, members: tuple[Mention, ...]
) -> FoundTerm:
    bound = meaning.bound(formula.first, formula.last)
    lead = members[0] if members else None
    if len(members) == 1 and lead and bound.last == 0 and lead.first - formula.first <= 1:
        bound = meaning.bound(lead.first, lead.last)
    if lead and lead.range_end and len(members) == 1:
        bound = Cue(
            "range_low" if lead.range_end == "low" else "range_high", bound.first, bound.last
        )
    form = lead.form if lead else "money"
    first, last = (lead.first, lead.last) if lead else (formula.first, formula.first + 1)
    value = lead.quantity.value if lead and lead.quantity else None
    purpose = meaning.purpose(Amount(first, last, formula.last, form, value))
    is_rate = form in {"percent", "bps"} and any(v.hint == "rate" for v in variables(formula.expr))
    if purpose.label == "price" and is_rate:
        purpose = replace(purpose, label="interest")  # "4% a month or the highest lawful rate"
    is_measure = False
    if form == "percent":
        is_measure = _of_time(formula.expr) or meaning.around.is_measure(
            first, last, _base_words(formula.expr)
        )
        kept = {"performance", "financial_test", "other"}
        if "class" in _base_words(formula.expr):
            kept.add("ownership")  # "more than five percent of the class"
        if is_measure and purpose.label not in kept:
            purpose = Cue("other", probability=_BY_RULE)  # "if 25% of the term has passed"
    is_band = bound.label != "exact" and meaning.around.is_band(first, last)
    is_trigger = is_band or meaning.is_trigger(first) or meaning.around.qualifies(first, last)
    priced = {"value", "price", "fee", "fees"} & set(_base_words(formula.expr)[-1:])
    is_paid = (
        form == "percent"
        and not is_measure
        and purpose.label != "ownership"
        and (bool(priced) or meaning.around.is_paid(first, formula.last))
    )
    if is_paid and purpose.label == "performance":
        purpose = Cue("other", probability=_BY_RULE)
    if is_band:
        purpose = Cue("other", probability=_BY_RULE)  # the row says what is due, not its label
    elif is_trigger and bound.label != "exact":
        purpose = meaning.purpose_of_condition(first, purpose)
    name = _defined_after(reader, formula.last) or _defined_before(reader, formula.first)
    tokens = reader.tokens

    def place(first: int, last: int) -> tuple[int, int] | None:
        return (tokens[first].start, tokens[last - 1].end) if last > first else None

    issues = tuple(dict.fromkeys((*formula.issues, *(i for m in members for i in m.issues))))
    label = " ".join(reader.text[slice(*(place(*name) or (0, 0)))].split()) if name else None
    return FoundTerm(
        formula.start,
        formula.end,
        MoneyTerm(formula.expr, bound.label, purpose.label, label, issues),
        members,
        place(bound.first, bound.last),
        place(purpose.first, purpose.last),
        place(*name) if name else None,
        is_trigger,
        purpose.probability,
        is_paid=is_paid,
    )


def _defined_after(reader: Reader, i: int) -> tuple[int, int] | None:
    """Return the name in ``$5,000,000 (the "Purchase Price")``."""
    low, tokens = reader.low, reader.tokens
    while low(i) not in {"(", "", ";", "."} and tokens[i].kind == "word" and i + 1 < len(tokens):
        if low(i) not in {
            "per",
            "month",
            "annum",
            "year",
            "in",
            "the",
            "aggregate",
            "each",
            "cash",
        }:
            return None
        i += 1
    if low(i) != "(":
        return None
    for j in range(i + 1, min(i + 9, len(tokens))):
        if low(j) in _QUOTES:
            end = _closing_quote(reader, j)
            return (j + 1, end) if end else None
        if low(j) == ")":
            return None
    return None


def _closing_quote(reader: Reader, i: int) -> int | None:
    for j in range(i + 1, min(i + 10, len(reader.tokens))):
        if reader.low(j) in _QUOTES:
            return j if j > i + 1 else None
        if reader.low(j) in {")", ";"}:
            return None
    return None


_MEANING_VERBS = word_set("means mean equals is be")
_LEAD_INS = word_set(
    "means mean equals is be shall will an a the amount equal to of : , sum aggregate "
    "lesser greater any"
)


def _defined_before(reader: Reader, first: int) -> tuple[int, int] | None:
    """Return the name in ``"Cap" means $5,000,000``."""
    low = reader.low
    k, verb = first - 1, False
    while k > 0 and first - k < 14 and low(k) in _LEAD_INS:
        verb = verb or low(k) in _MEANING_VERBS
        k -= 1
    if not verb or low(k) not in _QUOTES:
        return None
    for j in range(k - 1, max(-1, k - 10), -1):
        if low(j) in _QUOTES:
            return (j + 1, k) if k > j + 1 else None
    return None
