"""Payment amounts, units and evidence in invented schedules."""

from __future__ import annotations

from decimal import Inexact, localcontext

import pytest

from lexnext.extractors.money import PaymentSchedule, analyse, evaluate, money, percent
from lexnext.extractors.money.expr import Const, Var
from lexnext.extractors.money.plugin import MoneyExtractor, register
from lexnext.testing import engine_for


@pytest.mark.parametrize(
    ("line", "unit", "frequency", "remaining"),
    [
        ("two monthly instalments of £5 per month", "month", "month", None),
        ("two instalments of £5 monthly", "month", "month", None),
        ("two instalments of £5 each month", "month", "month", None),
        ("two instalments of £5 per quarter", "quarter", "quarter", None),
        ("two monthly instalments of £5 per share each", "share", "month", "share"),
        ("two monthly instalments of £5 per hour", "hour", "month", "hour"),
        ("two instalments of £5/hour", "hour", None, "hour"),
        ("two instalments of £5 hourly", "hour", None, "hour"),
        ("two instalments of £5 per hour, payable monthly", "hour", "month", "hour"),
        ("two instalments of £5 per user each month", "user", "month", "user"),
        ("two instalments of £5 per user per month", "user per month", "month", "user"),
        ("two annual instalments of £5 per year per user", "year per user", "year", "user"),
    ],
)
def test_payment_period_and_price_unit(
    line: str, unit: str, frequency: str | None, remaining: str | None
) -> None:
    text = f"Pay in {line}."
    (found,) = analyse(text).schedules
    (payment,) = found.schedule.payments
    assert text[found.start : found.end] == text[payment.start : payment.end] == line
    assert payment.frequency == frequency
    assert payment.count == 2
    assert payment.amount == Const(money(5, "GBP", unit))
    assert found.schedule.total() == money(10, "GBP", remaining)
    assert not found.schedule.issues


@pytest.mark.parametrize(
    ("stated", "each", "issue"),
    [
        ("$500", "$250 per share", "units_differ"),
        ("$500 per share", "$250", "units_differ"),
        ("$500 per share", "$100 per hour", "units_differ"),
        ("$500 per share", "€250 per share", "currencies_differ"),
        ("$500", "€250", "currencies_differ"),
    ],
)
def test_only_like_amounts_are_compared(stated: str, each: str, issue: str) -> None:
    (found,) = analyse(f"Pay {stated} in two monthly installments of {each} each.").schedules
    assert found.schedule.issues == (issue,)
    assert found.schedule.total() is None


@pytest.mark.parametrize(("amount", "issues"), [("33.33", ()), ("33.35", ("total_differs",))])
def test_rounding_is_checked_in_the_same_unit(amount: str, issues: tuple[str, ...]) -> None:
    text = f"Pay $100 per share in three monthly installments of $ {amount} per share."
    with localcontext() as context:
        context.prec = 2
        context.traps[Inexact] = True
        (found,) = analyse(text).schedules
        assert found.schedule.issues == issues
        assert found.schedule.stated_total == money(100, "USD", "share")
        expected = "99.99" if not issues else "100.05"
        assert found.schedule.total() == money(expected, "USD", "share")


def test_dividing_the_stated_amount_keeps_its_unit() -> None:
    (found,) = analyse("Pay $500 per share in two equal monthly instalments.").schedules
    assert found.schedule.stated_total == money(500, "USD", "share")
    (payment,) = found.schedule.payments
    assert payment.amount is not None
    assert evaluate(payment.amount) == money(250, "USD", "share")


def test_a_year_of_monthly_charges_is_not_assumed() -> None:
    (found,) = analyse("Pay in two annual instalments of £50 per month.").schedules
    (payment,) = found.schedule.payments
    assert payment.frequency == "year"
    assert payment.amount == Const(money(50, "GBP", "month"))
    assert found.schedule.issues == ("units_differ",)
    assert found.schedule.total() is None


@pytest.mark.parametrize(
    ("text", "issue"),
    [
        ("Upon signing: $25 per share; upon delivery: $25 per hour.", "units_differ"),
        ("Pay $25 on signing and $25 per share on delivery.", "units_differ"),
        ("Pay $25 on signing and €25 on delivery.", "currencies_differ"),
    ],
)
def test_mixed_payments_have_no_total(text: str, issue: str) -> None:
    (found,) = analyse(text).schedules
    assert found.schedule.issues == (issue,)
    assert found.schedule.total() is None
    assert found.end == len(text) - 1


@pytest.mark.parametrize("unit", ["", " per share"])
@pytest.mark.parametrize("joiner", ["; ", " and ", ", and "])
def test_redacted_price_after_an_event_keeps_its_own_span(unit: str, joiner: str) -> None:
    line = f"Upon signing: USD [**]{unit}"
    text = f"{line}{joiner}upon delivery: USD 25{unit}."
    (found,) = analyse(text).schedules
    first, second = found.schedule.payments
    assert (first.due, second.due) == ("Upon signing", "upon delivery")
    assert text[first.start : first.end] == line
    assert isinstance(first.amount, Var)
    assert text[first.amount.start : first.amount.end] == first.amount.text == "USD [**]"
    assert found.schedule.total() is None


def test_percentages_must_be_shares() -> None:
    assert not analyse("Pay 30% per month on signing and 70% per month on delivery.").schedules
    text = "Pay 30% on signing, 5% per annum on arrears and 70% on delivery."
    assert not analyse(text).schedules
    (found,) = analyse("Pay 30% on signing and 70% on delivery.").schedules
    assert found.schedule.total() == percent(100)


def test_rates_and_due_dates_survive_extraction_and_encoding() -> None:
    engine = engine_for(MoneyExtractor(), register)
    lines = ["$400 per share on signing", "-$25 per share upon completion"]
    text = f"Pay {lines[0]} and {lines[1]}."
    result = engine.extract(text, locale="en", kinds={"money", "payment.schedule"})
    (item,) = result.of_kind("payment.schedule")
    assert [text[p.start : p.end] for p in item.parts_of("payment")] == lines
    charges = result.of_kind("money")
    assert [c.text for c in charges] == ["$400", "-$25"]
    for c in charges:
        (rate,) = c.parts_of("rate")
        assert c.attribute("per") == "share"
        assert text[rate.start : rate.end] == f"{c.text} per share"
    schedule = result.codec.decode(result.codec.encode(item.value))
    assert isinstance(schedule, PaymentSchedule)
    assert schedule == item.value
    assert [p.due for p in schedule.payments] == ["on signing", "upon completion"]
    assert schedule.total() == money(375, "USD", "share")
