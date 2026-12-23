from __future__ import annotations

import pickle
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Literal

import pytest

from lexnext import (
    DateValue,
    DuplicateIdError,
    DurationValue,
    IdentifierValue,
    MoneyValue,
    NumberValue,
    PercentValue,
    RangeValue,
    ReferenceValue,
    Registry,
    TextValue,
)
from lexnext.core.values import ValueCodec


class Colour(Enum):
    RED = "red"


@dataclass(frozen=True, slots=True)
class Inner:
    names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Rich:
    colour: Colour
    inner: Inner
    money: MoneyValue | None
    either: NumberValue | PercentValue
    many: tuple[Inner, ...]
    mode: Literal["a", "b"]
    exact: Decimal
    pair: tuple[int, str]
    flag: bool = False


VALUES = [
    NumberValue(Decimal("1000.00")),
    NumberValue(7),  # type: ignore[arg-type]
    MoneyValue(Decimal("0.10"), "GBP"),
    MoneyValue(Decimal(5)),
    PercentValue(Decimal("5.5")),
    DateValue(2024, 2, 29),
    DateValue(month=2, day=29),
    DateValue(day=31),
    DurationValue(Decimal(30), "day", business=True),
    TextValue("acme"),
    RangeValue(DateValue(2020), None, high_inclusive=False),
    RangeValue(MoneyValue(Decimal(1), "USD"), MoneyValue(Decimal(2), "USD")),
    IdentifierValue("gb.vat", "123", True, "gb", {"b": "2", "a": "1"}),  # type: ignore[arg-type]
    ReferenceValue(
        "eu", work_id="celex:32016R0679", pinpoint=(("article", "6"), ("point", "f")), form="short"
    ),
]


@pytest.mark.parametrize("value", VALUES, ids=lambda v: type(v).__name__)
def test_json_round_trip(value):
    codec = ValueCodec()
    data = codec.encode(value)
    again = codec.decode(data)
    assert again == value
    assert type(again) is type(value)
    assert codec.encode(again) == data


def test_decimals_keep_their_digits():
    assert ValueCodec().encode(NumberValue(Decimal("1000.00")))["amount"] == "1000.00"
    assert PercentValue(Decimal("5.5")).fraction == Decimal("0.055")


def test_custom_value_with_every_supported_field():
    registry = Registry()
    registry.add_value("test.rich", Rich)
    value = Rich(
        Colour.RED,
        Inner(("a", "b")),
        MoneyValue(Decimal(1), "EUR"),
        PercentValue(Decimal(2)),
        (Inner(()), Inner(("c",))),
        "b",
        Decimal("1.50"),
        (1, "x"),
        flag=True,
    )
    assert registry.codec.decode(registry.codec.encode(value)) == value
    assert pickle.loads(pickle.dumps(registry.codec)).encode(value) == registry.codec.encode(value)


@pytest.mark.parametrize("bad", [1.5, float("nan"), True, "1", None])
def test_only_exact_numbers(bad):
    for make in (NumberValue, MoneyValue, PercentValue, lambda v: DurationValue(v, "day")):
        with pytest.raises(TypeError):
            make(bad)


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", "sNaN"])
def test_only_finite_numbers(bad):
    with pytest.raises(ValueError, match="finite"):
        NumberValue(Decimal(bad))


@pytest.mark.parametrize(
    "make",
    [
        DateValue,
        lambda: DateValue(2023, 2, 29),
        lambda: DateValue(month=2, day=30),
        lambda: DateValue(month=13),
        lambda: DateValue(0),
        lambda: DateValue(day=32),
        lambda: MoneyValue(Decimal(1), "usd"),
        lambda: DurationValue(Decimal(1), "fortnight"),
        lambda: RangeValue(None, None),
        lambda: RangeValue(DateValue(2020), NumberValue(Decimal(1))),
    ],
)
def test_impossible_values_raise(make):
    with pytest.raises(ValueError, match=r"."):
        make()


def test_registering_value_types():
    registry = Registry()
    with pytest.raises(ValueError, match="dot"):
        registry.add_value("rich", Rich)
    registry.add_value("test.rich", Rich)
    with pytest.raises(DuplicateIdError):
        registry.add_value("test.rich", Inner)

    @dataclass
    class Mutable:
        x: int

    with pytest.raises(TypeError, match="frozen"):
        registry.add_value("test.mutable", Mutable)


@pytest.mark.parametrize(
    "data", [{"type": "nope"}, {"amount": "1"}, "x", {"type": "number", "amount": 1}]
)
def test_bad_json_raises(data):
    with pytest.raises(ValueError, match=r"."):
        ValueCodec().decode(data)
