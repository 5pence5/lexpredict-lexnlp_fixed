"""The plug-in through the engine, and input made to break it."""

from __future__ import annotations

import pytest

from lexnext import Annotation, Document, Registry
from lexnext.extractors.money import MoneyTerm, analyse, from_dict, to_dict
from lexnext.extractors.money.plugin import MoneyExtractor, register
from lexnext.testing import check_extractor, check_hostile, check_scaling, engine_for
from tests.clock import least_seconds

SAMPLES = [
    'The Buyer shall pay $5,000,000 (the "Price"). Liability is capped at 10% of the Price.',
    "Royalty is 5% of Net Sales up to $1,000,000 and 3% of Net Sales thereafter.",
    "Pay €10.000 on signing, €[***] on delivery and €5.000 on acceptance.",
    "The Leverage Ratio shall not exceed 3.50 to 1.00. At least 75% of the voting shares.",
]


def _values(registry: Registry) -> None:
    register(registry)


def test_the_core_checks_pass() -> None:
    check_extractor(MoneyExtractor(), SAMPLES, "en", setup=_values)
    check_scaling(MoneyExtractor(), SAMPLES[0], setup=_values)
    check_hostile(MoneyExtractor(), setup=_values)


def test_kinds_and_links() -> None:
    engine = engine_for(MoneyExtractor(), _values)
    result = engine.extract(SAMPLES[0], locale="en")
    kinds = [e.kind for e in result]
    assert kinds.count("money") == 1  # the term about it has a kind of its own
    assert {"percent", "payment.term", "payment.cap"} <= set(kinds)
    assert [r.kind for r in result.relations] == ["payment.based_on"]
    cap = next(e for e in result if e.kind == "payment.cap")
    assert isinstance(cap.value, MoneyTerm)
    assert cap.value.is_cap


def test_positions_inside_values_still_point_to_their_words_after_a_page_gap() -> None:
    engine = engine_for(MoneyExtractor(), _values)
    text = "Introduction.\n[…]\n" + SAMPLES[0]
    text += " Pay $5,000 at Closing, $3,000 on 1 May 2027 and $2,000 on 1 June 2027."
    start = text.index("[")
    doc = Document(text, annotations=(Annotation("reading.gap", start, start + 3),))
    result = engine.extract(doc, locale="en")
    (cap,) = result.of_kind("payment.cap")
    (schedule,) = result.of_kind("payment.schedule")
    assert isinstance(cap.value, MoneyTerm)
    assert [text[v.start : v.end] for v in cap.value.inputs] == ["the Price"]
    assert [(p.start, p.end) for p in schedule.value.payments] == [
        (p.start, p.end) for p in schedule.parts
    ]
    # Purpose scores depend on the available context. Ids use absolute positions.
    section = engine.extract(text[start + 3 :], locale="en")
    assert [e.attributes for e in result] == [e.attributes for e in section]
    whole = engine.extract(text, locale="en")
    assert [e.id for e in result] == [e.id for e in whole]
    assert result.relations == whole.relations


def test_shares_of_votes_are_not_payments() -> None:
    engine = engine_for(MoneyExtractor(), _values)
    kinds = {e.kind for e in engine.extract(SAMPLES[3], locale="en")}
    assert "measure.term" in kinds
    assert "payment.floor" not in kinds


@pytest.mark.parametrize(
    "text",
    [
        "the sum of " * 400 + "$5",
        "the greater of " * 400 + "$5 and 3",
        "$5 plus " * 1500 + "$5",
        "5% of " * 1500 + "X",
        "half of " * 2000,
        "(" * 5000 + "$5",
        "not less than $1 and " * 1500,
        "000 " * 8000,
        "two hundred thousand million " * 800,
        "5% of Net Sales up to $1, " * 1000,
        "$" + "9" * 50_000,
        "the amount by which " * 800,
        "10 / ² ½ € ) (",
        "",
    ],
    ids=lambda text: repr(text[:20]),
)
def test_hostile_text(text: str) -> None:
    for found in analyse(text).terms:
        assert text[found.start : found.end].strip() == text[found.start : found.end]
        assert from_dict(to_dict(found.term.formula)) == found.term.formula
    assert least_seconds(lambda: analyse(text), 5) < 5


def test_terms_never_overlap() -> None:
    found = analyse(" ".join(SAMPLES) + " $5lateat x $5 month, or $6 if greater, less 5%.")
    for a, b in zip(found.terms, found.terms[1:], strict=False):
        assert a.end <= b.start


def test_a_trigger_is_not_reported_as_a_floor() -> None:
    engine = engine_for(MoneyExtractor(), _values)
    trigger = "The Distributor shall notify the Licensor if $10 or more is unpaid."
    floor = "Licensee shall pay at least $10 per month."
    assert "payment.floor" not in {e.kind for e in engine.extract(trigger, locale="en")}
    assert "payment.floor" in {e.kind for e in engine.extract(floor, locale="en")}


def test_table_figures_and_liability_caps_can_be_told_apart() -> None:
    text = "The Supplier's liability shall not exceed the Fees.\n"
    text += "Payment ($)\nFirst year\t1,000\nSecond year\t2,000\n"
    items = list(engine_for(MoneyExtractor(), _values).extract(text, locale="en"))
    assert {i.provenance.rule_id for i in items if i.kind == "money"} == {"table"}
    (cap,) = (i for i in items if i.kind == "payment.cap")
    assert [text[p.start : p.end] for p in cap.parts if p.role == "liable"] == ["The Supplier's"]


def test_a_cap_in_a_note_is_not_a_cap_of_the_contract() -> None:
    text = "[Note: liability shall not exceed £5 in most contracts.]"
    items = list(engine_for(MoneyExtractor(), _values).extract(text, locale="en"))
    assert [i.kind for i in items if i.kind.startswith("payment")] == ["payment.term"]


@pytest.mark.parametrize(
    ("locale", "text", "rule"),
    [
        ("en", "The fee is $500.", "assumed"),
        ("en-GB", "The fee is $500.", "assumed"),
        ("en-AU", "The fee is $500.", "country"),
        ("en", "The fee is $500. The laws of New Zealand apply.", "law"),
        ("en-AU", "The fee is US$500.", "money"),
        ("en-AU", "The fee is $500. All sums are in Canadian dollars.", "money"),
    ],
)
def test_the_rule_says_what_the_currency_rests_on(locale: str, text: str, rule: str) -> None:
    engine = engine_for(MoneyExtractor(), _values)
    [found] = engine.extract(text, locale=locale, kinds={"money"})
    assert found.provenance.rule_id == rule


@pytest.mark.parametrize(
    ("text", "per", "rate"),
    [
        ("The fee is £70/hr.", "hour", "£70/hr"),
        ("The rent is $500 per month.", "month", "$500 per month"),
        ("Interest runs at 5% per annum.", "year", "5% per annum"),
        ("Power costs 6.39 mills per kilowatt-hour.", "kilowatt-hour", None),
        ("Sugar costs EUR 52,37 per 100 kilograms.", "100 kilogram", None),
        ("Access costs £170 per 24 hour period.", "24 hour", "£170 per 24 hour period"),
    ],
)
def test_a_rate_says_what_it_is_per(text: str, per: str, rate: str | None) -> None:
    engine = engine_for(MoneyExtractor(), _values)
    # Asking for amounts alone takes a shorter way, which must give the same answer.
    (alone,) = engine.extract(text, locale="en", kinds={"money", "percent"})
    (among,) = (e for e in engine.extract(text, locale="en") if e.kind in {"money", "percent"})
    assert dict(alone.attributes)["per"] == per
    assert dict(alone.attributes) == dict(among.attributes)
    assert alone.parts == among.parts
    (part,) = alone.parts
    assert part.role == "rate"
    assert rate is None or text[part.start : part.end] == rate


def test_a_single_sum_has_no_rate() -> None:
    engine = engine_for(MoneyExtractor(), _values)
    (found,) = engine.extract("The price is $500.", locale="en", kinds={"money"})
    assert "per" not in dict(found.attributes)
    assert not found.parts
