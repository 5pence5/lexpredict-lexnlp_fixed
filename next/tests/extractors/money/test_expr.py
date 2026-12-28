# ruff: noqa: RUF001 - formulas are shown with real multiplication and minus signs
"""The calculator: exact, and it refuses what does not add up."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from lexnext.extractors.money import (
    CurrencyMismatchError,
    FormulaError,
    MissingInputError,
    Quantity,
    UnitMismatchError,
    evaluate,
    from_dict,
    money,
    percent,
    to_dict,
    to_text,
    variables,
)
from lexnext.extractors.money.expr import (
    Add,
    Avg,
    Bracket,
    Const,
    Div,
    Expr,
    Max,
    Min,
    Mul,
    Sub,
    Tiered,
    Var,
    shifted,
    swap,
    walk,
)


def usd(amount: int | str, per: str | None = None) -> Const:
    return Const(money(amount, "USD", per))


def rate(value: int | str, per: str | None = None) -> Const:
    return Const(percent(value, per))


FEES = Var("Fees")
SALES = Var("Net Sales")
TIERS = Tiered(
    SALES,
    (
        Bracket(rate(5), Quantity(Decimal(0)), money(1000, "USD")),
        Bracket(rate(3), money(1000, "USD"), None),
    ),
)


def test_shifting_a_formula_keeps_each_mention_of_the_same_name() -> None:
    first, second = Var("Fees", "Fees", 0, 4), Var("Fees", "Fees", 10, 14)
    formula = Div(
        Max((first, usd(5))),
        Tiered(SALES, (Bracket(second, money(0, "USD"), None),)),
    )
    moved = shifted(formula, 12)
    assert [(v.start, v.end) for v in walk(moved) if isinstance(v, Var)] == [
        (12, 16),
        (0, 0),  # the base had no position
        (22, 26),
    ]


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (Max((usd(500), Mul((rate(10), FEES)))), 800),
        (Min((usd(500), Mul((rate(10), FEES)))), 500),
        (Add((usd(1), usd(2), usd(3))), 6),
        (Sub(FEES, usd(1000)), 7000),
        (Avg((usd(3), usd(6))), Decimal("4.5")),
        (Div(FEES, Const(Quantity(Decimal(4)))), 2000),
        (Sub(FEES, rate(10)), 7200),
        (Add((FEES, rate(5), rate(5))), 8800),
        (Mul((Const(Quantity(Decimal(2), form="multiple")), FEES)), 16000),
    ],
)
def test_arithmetic(expr: Expr, expected: Decimal | int) -> None:
    result = evaluate(expr, {"fees": money(8000, "USD")})
    assert (result.value, result.currency) == (expected, "USD")


def test_tiers_apply_slice_by_slice_or_to_the_whole() -> None:
    sales = {"net sales": money(3000, "USD")}
    assert evaluate(TIERS, sales).value == 110
    whole = Tiered(TIERS.base, TIERS.brackets, marginal=False)
    assert evaluate(whole, sales).value == 90


def test_tiers_refuse_values_they_do_not_cover() -> None:
    closed = Tiered(SALES, TIERS.brackets[:1])
    with pytest.raises(FormulaError):
        evaluate(closed, {"net sales": money(3000, "USD")})
    with pytest.raises(FormulaError):
        evaluate(TIERS, {"net sales": money(-1, "USD")})


def test_missing_inputs_are_named_all_at_once() -> None:
    with pytest.raises(MissingInputError) as caught:
        evaluate(Add((FEES, SALES)), {})
    assert set(caught.value.names) == {"Fees", "Net Sales"}


def test_currencies_never_mix_without_a_rate() -> None:
    mixed = Add((usd(1), Const(money(1, "EUR"))))
    with pytest.raises(CurrencyMismatchError):
        evaluate(mixed)
    assert evaluate(mixed, fx=lambda _amount, _to: Decimal(2)).value in {3, Decimal("1.5")}


@pytest.mark.parametrize(
    "expr",
    [
        Max((rate(5), usd(100))),
        Min((usd(500, "day"), usd(10_000))),
        Add((usd(500, "month"), usd(10))),
    ],
)
def test_unlike_things_are_refused(expr: Expr) -> None:
    with pytest.raises(UnitMismatchError):
        evaluate(expr)


def test_a_bare_number_is_not_accepted_as_a_rate() -> None:
    expr = Add((Var("SOFR", hint="rate"), rate(2)))
    with pytest.raises(UnitMismatchError):
        evaluate(expr, {"SOFR": 5})
    assert evaluate(expr, {"SOFR": percent(5)}).percent == 7


def test_floats_are_refused() -> None:
    with pytest.raises(TypeError):
        money(0.1, "USD")  # type: ignore[arg-type]


def test_definitions_fill_inputs_and_loops_are_caught() -> None:
    assert evaluate(Mul((rate(50), FEES)), definitions={"Fees": usd(10)}).value == 5
    with pytest.raises(FormulaError):
        evaluate(FEES, definitions={"Fees": Add((SALES, usd(1))), "Net Sales": FEES})


@pytest.mark.parametrize("expr", [TIERS, Max((usd(5, "share"), Div(FEES, SALES))), Avg((FEES,))])
def test_formulas_survive_json(expr: Expr) -> None:
    assert from_dict(json.loads(json.dumps(to_dict(expr)))) == expr


def test_swap_and_variables() -> None:
    expr = Max((Mul((rate(1), FEES)), Sub(SALES, FEES)))
    assert [v.name for v in variables(expr)] == ["Fees", "Net Sales"]
    assert variables(swap(expr, FEES, usd(1))) == (SALES,)
    assert swap(TIERS, SALES, FEES) == Tiered(FEES, TIERS.brackets)


def test_text_reads_well() -> None:
    assert to_text(Max((usd("2.5"), Mul((rate("12.5"), FEES))))) == "max(USD 2.50, 12.5% × [Fees])"
