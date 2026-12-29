# SPDX-License-Identifier: MIT
"""The graph's input, read from hand-built extraction results.

No extractor is needed: the values below only copy the field names that the
extractors use, which is all the reader goes by.
"""

from dataclasses import dataclass
from decimal import Decimal

import pytest

import lexnext
from lexnext import DateValue, DurationValue, Extraction, ExtractionResult, MoneyValue, PercentValue
from lexnext.core.model import Part, Provenance, Relation
from lexnext.graph import build_graph, facts_from_result


@dataclass(frozen=True)
class DeadlineRule:
    relation: str
    limit: str = "max"
    offset: DurationValue | None = None
    role: str = "performance"


@dataclass(frozen=True)
class Record:
    name: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Clause:
    label: str


@dataclass(frozen=True)
class Named:
    normalized: str


@dataclass(frozen=True)
class Quantity:
    value: Decimal
    currency: str | None = None
    per: str | None = None
    form: str = "money"


@dataclass(frozen=True)
class Const:
    quantity: Quantity


@dataclass(frozen=True)
class Var:
    name: str
    start: int = 0
    end: int = 0
    counts: str | None = None


@dataclass(frozen=True)
class Mul:
    items: tuple[object, ...]


@dataclass(frozen=True)
class Min:
    items: tuple[object, ...]


@dataclass(frozen=True)
class Max:
    items: tuple[object, ...]


@dataclass(frozen=True)
class MoneyTerm:
    formula: object
    bound: str = "exact"


@dataclass(frozen=True)
class EventTime:
    relation: str


MADE = Provenance("test", "1", "rule", "en", "text")


class Builder:
    """Collects extractions by quoting the text."""

    def __init__(self, text):
        self.text, self.found, self.relations = text, [], []

    def at(self, quote, after=0):
        start = self.text.index(quote, after)
        return start, start + len(quote)

    def add(self, kind, quote, value=None, **parts):
        start, end = self.at(quote)
        places = tuple(
            Part(role, *self.at(q, start if q in self.text[start:] else 0))
            for role, qs in parts.items()
            for q in _tuple(qs)
        )
        item = Extraction(
            id=f"e{len(self.found)}", kind=kind, start=start, end=end, text=quote, value=value,
            alternatives=(), locale="en", confidence=0.9, raw_score=None, evidence=(),
            parts=places, attributes=(), provenance=MADE,
        )  # fmt: skip
        self.found.append(item)
        return item.id

    def link(self, kind, source, target):
        self.relations.append(
            Relation(
                id=f"r{len(self.relations)}", kind=kind, source_id=source, target_id=target,
                target_type="extraction", confidence=None, raw_score=None, evidence=(),
                provenance=MADE,
            )
        )  # fmt: skip

    def facts(self):
        found = tuple(sorted(self.found, key=lambda e: (e.start, e.end)))
        result = ExtractionResult(lexnext.Document(self.text), found, tuple(self.relations))
        return facts_from_result(result)


def _tuple(value):
    return value if isinstance(value, tuple) else (value,)


def days(n, unit="day", *, business=False):
    return DurationValue(Decimal(n), unit, business)


def percent(value, per=None):
    return Const(Quantity(Decimal(value) / 100, None, per, "percent"))


def pounds(value):
    return Const(Quantity(Decimal(value), "GBP"))


def only(items):
    (item,) = items
    return item


def test_nothing_extracted_gives_empty_facts():
    facts = Builder("Heads of terms\n\nNothing here.").facts()
    assert facts.title == "Heads of terms"
    assert list(facts.all()) == []


@pytest.mark.parametrize(
    ("words", "rule", "relation", "value", "unit"),
    [
        ("30 days after receipt", DeadlineRule("after", "max", days(30)), "within", 30, "day"),
        ("five Business Days after receipt", DeadlineRule("after", "max", days(5, business=True)),
         "within", 5, "business_day"),
        ("30 days after receipt", DeadlineRule("after", "min", days(30)), "after", 30, "day"),
        ("six years after receipt", DeadlineRule("after", "exact", days(6, "year"), "survival"),
         "during", 6, "year"),
        ("90 days before receipt", DeadlineRule("before", "min", days(90)),
         "at_least_before", 90, "day"),
        ("one quarter before receipt", DeadlineRule("before", "max", days(1, "quarter")),
         "before", 3, "month"),
        ("60 days' notice", DeadlineRule("notice", "exact", days(60), "notice"),
         "at_least_before", 60, "day"),
        ("promptly after receipt", DeadlineRule("after", "prompt"), "within", None, None),
    ],
)  # fmt: skip
def test_a_typed_limit_keeps_its_direction(words, rule, relation, value, unit):
    b = Builder(f"The Buyer shall act {words}.")
    parts = {"trigger": "receipt"} if "receipt" in words else {}
    b.add("deadline", words, rule, **parts)
    limit = only(b.facts().deadlines)
    assert (limit.relation, limit.value, limit.unit) == (relation, value, unit)
    assert (limit.trigger is None) == ("receipt" not in words)


def test_a_fixed_date_comes_from_the_date_it_names():
    b = Builder("The Buyer shall pay by 1 May 2026.")
    b.add("deadline", "by 1", DeadlineRule("by"), trigger="1")
    b.add("date", "1 May 2026", DateValue(2026, 5, 1))
    limit = only(b.facts().deadlines)
    assert (limit.relation, limit.date) == ("by", "2026-05-01")
    assert b.text[limit.start : limit.end] == "by 1 May 2026"


def test_a_date_without_a_day_is_not_a_date():
    b = Builder("The Buyer shall pay by May 2026.")
    b.add("obligation", "The Buyer shall pay by May 2026", action="pay by May 2026")
    b.add("date", "May 2026", DateValue(2026, 5, None))
    assert only(b.facts().deadlines).date is None


def test_a_period_that_only_measures_is_no_deadline():
    b = Builder("Liability is limited to the Fees paid in the 12 months before the claim.")
    b.add(
        "deadline",
        "12 months before the claim",
        DeadlineRule("before", "exact", days(12), "lookback"),
    )
    b.add("duration", "12 months", days(12, "month"))
    assert b.facts().deadlines == ()


def right_to_end(words):
    b = Builder(f"The Buyer may terminate for any breach {words}.")
    b.add(
        "permission", b.text[:-1],
        actor="The Buyer", action=f"terminate for any breach {words}", timing="30 days of notice",
    )  # fmt: skip
    b.add("deadline", "30 days of notice", DeadlineRule("after", "max", days(30), "cure"))
    return b


def test_a_cure_period_is_a_condition_and_not_when_the_right_is_due():
    b = right_to_end("not cured within 30 days of notice")
    facts = b.facts()
    condition = only(only(facts.norms).conditions)
    assert b.text[slice(*condition)] == "not cured within 30 days of notice"
    graph = build_graph(facts)
    assert list(graph.edges("due")) == []
    assert len(list(graph.edges("if"))) == 1


def test_a_duty_to_cure_has_a_deadline():
    b = Builder("The Seller shall cure the breach within 30 days of notice.")
    b.add("obligation", b.text[:-1], actor="The Seller", action="cure the breach")
    b.add("deadline", "30 days of notice", DeadlineRule("after", "max", days(30), "cure"))
    assert len(list(build_graph(b.facts()).edges("due"))) == 1


def test_timing_words_that_set_no_limit_are_left_out():
    b = Builder("The Seller shall report at any time. The Seller shall call immediately.")
    b.add(
        "obligation", "The Seller shall report at any time", action="report", timing="at any time"
    )
    b.add("obligation", "The Seller shall call immediately", action="call", timing="immediately")
    limit = only(b.facts().deadlines)
    assert b.text[limit.start : limit.end] == "immediately"


def test_lengths_are_read_from_the_words_when_no_extractor_did():
    b = Builder("The Seller shall reply within 10 days.")
    b.add("obligation", b.text[:-1], action="reply", timing="within 10 days")
    limit = only(b.facts().deadlines)
    assert (limit.relation, limit.value, limit.unit, limit.rule) == (
        "within", 10, "day", "graph.timing",
    )  # fmt: skip


def test_a_defined_date_becomes_the_timing_of_a_duty():
    b = Builder('"Start Date" means 1 May 2026. The Seller shall work from the Start Date.')
    b.add(
        "term.definition",
        "Start Date",
        Named("Start Date"),
        meaning='"Start Date" means 1 May 2026',
    )
    b.add("date", "1 May 2026", DateValue(2026, 5, 1))
    use = b.add("term.use", "the Start Date")
    b.link("term.refers_to", use, "e0")
    duty = b.add(
        "obligation", "The Seller shall work from the Start Date", action="work from the Start Date"
    )
    graph = build_graph(b.facts())
    due = only(graph.edges("due"))
    assert due.source == duty
    assert graph.node(due.target).attrs["date"] == "2026-05-01"


def money(term, words="the sum", kind="payment.term"):
    b = Builder("The Buyer shall pay the sum of the Price or the like, up to 5% or GBP 100.")
    b.add(kind, words, term)
    return b


def test_a_late_rate_keeps_its_unit_base_and_cap():
    words = "0.5% of the Price for each week late, up to 5% of the Price"
    b = Builder(f"The Seller shall credit {words}.")
    base = Var("Price", *b.at("the Price"))
    rate = Mul((percent("0.5"), base, Var("weeks", counts="week")))
    b.add("payment.term", words, MoneyTerm(Min((rate, Mul((percent("5"), base))))))
    b.add("percent", "0.5%", PercentValue(Decimal("0.5")))
    amount = only(b.facts().amounts)
    assert (amount.kind, amount.value, amount.per) == ("rate", "0.5", "week")
    assert (amount.cap, amount.cap_unit) == ("5", "percent")
    assert b.text[slice(*amount.base)] == "the Price"


def test_a_cap_stated_after_the_rate_joins_it():
    b = Builder("The Buyer shall pay 1.5% per month on that sum, up to a maximum of GBP 100.")
    b.add("payment.term", "1.5% per month", MoneyTerm(percent("1.5", "month")))
    b.add("payment.cap", "GBP 100", MoneyTerm(pounds(100), "at_most"))
    amount = only(b.facts().amounts)
    assert (amount.kind, amount.per, amount.cap, amount.cap_unit) == (
        "rate", "month", "100", "currency",
    )  # fmt: skip


@pytest.mark.parametrize(
    ("kind", "term", "expected"),
    [
        ("payment.term", MoneyTerm(pounds(100)), ("fixed", "100", "GBP")),
        ("payment.cap", MoneyTerm(pounds(100), "at_most"), ("cap", "100", "GBP")),
        ("payment.floor", MoneyTerm(pounds(100), "at_least"), ("floor", "100", "GBP")),
        ("measure.term", MoneyTerm(percent(20)), ("percent", "20", None)),
        ("payment.term", MoneyTerm(Var("Fees")), ("formula", None, None)),
        ("payment.term", MoneyTerm(pounds(100), "more_than"), ("fixed", "100", "GBP")),
    ],
)
def test_kinds_of_amount(kind, term, expected):
    amount = only(money(term, kind=kind).facts().amounts)
    assert (amount.kind, amount.value, amount.currency) == expected


def test_the_greater_of_two_sums_is_two_caps():
    b = Builder("Liability is limited to the greater of GBP 100 and 150% of the Fees.")
    fees = Mul((percent(150), Var("Fees", *b.at("the Fees"))))
    b.add(
        "payment.cap", "the greater of GBP 100 and 150% of the Fees",
        MoneyTerm(Max((pounds(100), fees)), "at_most"),
    )  # fmt: skip
    b.add("money", "GBP 100", MoneyValue(Decimal(100), "GBP"))
    b.add("percent", "150%", PercentValue(Decimal(150)))
    amounts = b.facts().amounts
    assert [(a.kind, a.value, b.text[a.start : a.end]) for a in amounts] == [
        ("cap", "100", "GBP 100"),
        ("cap", "150", "150%"),
    ]


def test_bare_figures_are_used_when_no_term_explains_them():
    b = Builder("The Buyer shall pay GBP 250 for each day of delay and up to 5% more.")
    b.add("money", "GBP 250", MoneyValue(Decimal("250.00"), "GBP"))
    b.add("percent", "5%", PercentValue(Decimal(5)))
    assert [(a.kind, a.value, a.per) for a in b.facts().amounts] == [
        ("rate", "250", "day"),
        ("cap", "5", None),
    ]


def test_a_pronoun_that_stands_for_one_party_is_a_mention():
    b = Builder("Acme Ltd sells. Bolt Ltd buys. It shall pay. They shall talk.")
    acme = b.add("party", "Acme Ltd", Record("Acme Ltd"))
    bolt = b.add("party", "Bolt Ltd", Record("Bolt Ltd"))
    one, both = b.add("mention.reference", "It"), b.add("mention.reference", "They")
    b.link("mention.refers_to", one, bolt)
    for party in (acme, bolt):
        b.link("mention.refers_to", both, party)
    b.add("obligation", "It shall pay", actor="It", action="pay")
    b.add("obligation", "They shall talk", actor="They", action="talk")
    parties = {p.name: p.mentions for p in b.facts().parties}
    assert parties == {"Acme Ltd": (), "Bolt Ltd": (b.at("It"),)}


def test_a_labelled_name_that_is_bound_is_a_party():
    b = Builder(
        'Penn Trust ("the Trust") wants tools. "User" means a member of staff. '
        "The Trust shall pay. The User shall log in."
    )
    b.add("term.definition", "Trust", Named("Trust"), meaning='Penn Trust ("the Trust")')
    b.add("term.definition", "User", Named("User"), meaning='"User" means a member of staff')
    b.add("obligation", "The Trust shall pay", actor="The Trust", action="pay")
    b.add("obligation", "The User shall log in", actor="The User", action="log in")
    party = only(b.facts().parties)
    assert (party.name, party.aliases) == ("Penn Trust", ("Trust",))


def test_the_dates_of_the_opening_words_are_not_what_a_party_label_means():
    b = Builder('This deed is dated 1 May 2026 between Acme Ltd ("Seller"). Seller shall work.')
    b.add("party", "Acme Ltd", Record("Acme Ltd", ("Seller",)))
    b.add("term.definition", "Seller", Named("Seller"), meaning=b.text[:63])
    term = only(b.facts().terms)
    assert b.text[term.start : term.end] == "Seller"


def test_with_the_real_extractors():
    for name in ("deadlines", "money", "obligations", "parties", "terms"):
        pytest.importorskip(f"lexnext.extractors.{name}")
    text = """SUPPLY AGREEMENT

This Agreement is made between Aldgate Ltd (the "Supplier") and Barbican Ltd (the "Buyer").

1. The Supplier shall deliver the Goods within ten (10) days after receipt of an order.
2. If the Supplier does not deliver the Goods on time, the Supplier shall pay the
Buyer 0.5% of the Price for each week of delay, up to 5% of the Price.
3. The Supplier's total liability shall not exceed GBP 100,000.
"""
    facts = facts_from_result(lexnext.extract(lexnext.Document(text), locale="en"))
    graph = build_graph(facts)
    deliver, pay = (
        next(n for n in facts.norms if verb in text[slice(*n.action)])
        for verb in ("deliver", "pay")
    )
    due = graph.node(only(graph.out(deliver.id, "due")).target)
    assert (due.attrs["value"], due.attrs["unit"], due.attrs["relation"]) == (10, "day", "within")
    assert {e.target for e in graph.out(deliver.id, "on_breach")} == {pay.id}
    rate = graph.node(only(graph.out(pay.id, "amount")).target)
    assert (rate.attrs["value"], rate.attrs["per"], rate.attrs["cap"]) == ("0.5", "week", "5")
    assert [a.kind for a in facts.amounts] == ["rate", "cap"]


@pytest.mark.parametrize(
    ("each", "kind", "per"),
    [("week", "rate", "week"), ("business day", "rate", "business_day"),
     ("quarter", "rate", None), ("minute", "rate", None), (None, "fixed", None)],
)  # fmt: skip
def test_a_rate_is_never_given_the_wrong_unit(each, kind, per):
    amount = only(money(MoneyTerm(Const(Quantity(Decimal(50), "GBP", each)))).facts().amounts)
    assert (amount.kind, amount.value, amount.per) == (kind, "50", per)


def test_a_time_set_by_an_event_alone_is_a_deadline():
    b = Builder("The Seller shall insure the goods until the Closing. Rain falls during the Term.")
    b.add("obligation", "The Seller shall insure the goods until the Closing", action="insure")
    b.add("period.event", "until the Closing", EventTime("until"), trigger="the Closing")
    b.add("period.event", "during the Term", EventTime("during"), trigger="the Term")
    facts = b.facts()
    assert [(d.relation, facts.text[slice(*d.trigger)]) for d in facts.deadlines] == [
        ("during", "the Closing")
    ]


@pytest.mark.parametrize(
    ("named", "kept"), [("the Lease Commencement Date", True), ("the Lease", False)]
)
def test_a_term_inside_a_longer_name_does_not_hide_a_deadline(named, kept):
    meaning = '"Lease" means the lease made on 1 May 2026'
    b = Builder(f"{meaning}. The Buyer shall pay by {named}.")
    term = b.add("term.definition", "Lease", Named("Lease"), meaning=meaning)
    b.add("date", "1 May 2026", DateValue(2026, 5, 1))
    b.link("term.refers_to", b.add("term.use", "the Lease"), term)
    b.add("deadline", f"by {named}", DeadlineRule("by", "max", None), trigger=named)
    b.add("obligation", f"The Buyer shall pay by {named}", action="pay")
    assert (f"by {named}" in [b.text[d.start : d.end] for d in b.facts().deadlines]) is kept


def test_an_event_just_before_a_duty_is_kept():
    b = Builder("Until the Closing, the Seller shall insure the goods.")
    b.add("obligation", "the Seller shall insure the goods", action="insure the goods")
    b.add("period.event", "Until the Closing", EventTime("until"), trigger="the Closing")
    assert only(b.facts().deadlines).relation == "during"


def test_two_duties_may_give_the_same_date_in_longer_and_shorter_words():
    b = Builder("The Buyer shall pay by 1 May 2026 at noon.")
    b.add("obligation", "The Buyer shall pay by 1 May 2026", timing="by 1 May 2026")
    b.add("obligation", "shall pay by 1 May 2026 at noon", timing="by 1 May 2026 at noon")
    b.add("date", "1 May 2026", DateValue(2026, 5, 1))
    assert {d.date for d in b.facts().deadlines} == {"2026-05-01"}


def test_a_custom_result_keeps_its_choice_of_date_even_out_of_reading_order():
    timing = "within 5 days, by 1 May 2026 or 2 May 2026"
    b = Builder(f"The Buyer shall pay {timing}.")
    b.add("obligation", b.text, timing=timing)
    b.add("duration", "5 days", days(5))
    b.add("date.alternative", "2 May 2026", DateValue(2026, 5, 2))
    b.add("date", "1 May 2026", DateValue(2026, 5, 1))
    supplied = ExtractionResult(lexnext.Document(b.text), tuple(b.found), ())
    assert only(facts_from_result(supplied).deadlines).date == "2026-05-02"
    assert only(b.facts().deadlines).date == "2026-05-01"


def test_a_nested_duty_does_not_hide_a_date_in_the_outer_duty():
    b = Builder("The Buyer shall, if the Seller must act, pay by 1 May 2026.")
    b.add("obligation", b.text, action="pay")
    b.add("obligation", "the Seller must act", action="act")
    b.add("date", "1 May 2026", DateValue(2026, 5, 1))
    deadline = only(b.facts().deadlines)
    assert b.text[deadline.start : deadline.end] == "by 1 May 2026"
    assert deadline.date == "2026-05-01"


@pytest.mark.parametrize(
    ("intro", "kept"),
    [
        ('2. Each of the following is an "Event of Default":', False),
        ("2. The occurrence of any of the following shall constitute a default:", False),
        ("2. The Maker shall do all of the following:", True),
        ("2. If there is a default, the Maker shall do the following without delay:", True),
        ("2. The Holder may end this Note on any of the following events of default:", False),
    ],
)
def test_an_event_of_default_is_no_duty(intro, kept):
    b = Builder(f"{intro} (a) the Maker shall apply for a trustee; (b) the Maker shall call.")
    whole = b.add("clause.numbered", b.text, Clause("2"))
    item = b.add("clause.numbered", "(a) the Maker shall apply for a trustee;", Clause("2(a)"))
    b.link("clause.part_of", item, whole)
    b.add("obligation", "the Maker shall apply for a trustee", action="apply for a trustee")
    assert bool(b.facts().norms) is kept


def test_two_limits_may_start_at_the_same_word():
    text = (
        "DEED\n\nThis Lease is made between Oak Ltd (the “Landlord”) and Elm Ltd (the "
        "“Tenant”).\n\n"
        "1. In the event the Shed is destroyed, Landlord may, at its option:\n"
        "     (a) Repair the Shed to its state prior to the damage\nor destruction, or\n"
        "     (b) Terminate this Lease, in the event that (i) the Shed is damaged to\nthe extent "
        "of half of its price, exclusive of floors and (ii) the builder estimates that the repair "
        "shall require more than ninety (90) days following the date of such damage.\n"
    )
    facts = facts_from_result(lexnext.extract(lexnext.Document(text), locale="en"))
    starts = [d.start for d in facts.deadlines]
    assert len(starts) > len(set(starts))  # else the text no longer shows the fault
