# SPDX-License-Identifier: MIT
"""Numbers in review cards and flat exports must survive a valid draft."""

from __future__ import annotations

from decimal import FloatOperation, Inexact, localcontext

import pytest

from .. import export, quick, records, store


def _labels(value: object, kind: str = "fixed") -> dict:
    row = {"id": "a1", "kind": kind, "at": "1|fee", "value": value}
    if kind == "fixed":
        row["currency"] = "GBP"
    layers, errors = records.build({"amounts": [row]}, "fee")
    assert not errors
    source = dict(split="dev", group="demo", jurisdiction="uk", type="licence", page="sample", licence="sample")
    return store.prepare("demo", source, layers, source_text="fee", guide="1.7")


def _amount(value: object, kind: str = "fixed") -> dict:
    (span,) = export.flat(_labels(value, kind), "fee")["spans"]
    return span


@pytest.mark.parametrize("value", ["1e20000", "1e-20000", "NaN", "Infinity", "1_000"])
def test_a_direct_export_cannot_expand_or_coerce_invalid_amounts(value: str) -> None:
    data = _labels(1)
    data["amounts"][0]["value"] = value
    assert any("plain number" in problem for problem in records.check(data, "fee"))
    with pytest.raises(ValueError, match="plain number"):
        export.flat(data, "fee")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, "0"),
        (0.0, "0"),
        (0.1, "0.1"),
        ("+000.1000", "0.1"),
        ("-.50", "-0.5"),
        ("4000.000", "4000"),
        ("123456789123456789123456789.75", "123456789123456789123456789.75"),
    ],
)
def test_plain_amounts_keep_all_significant_digits(value: object, expected: str) -> None:
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.traps[Inexact] = True
        ctx.traps[FloatOperation] = True
        span = _amount(value)
    assert span["value"] == f"GBP {expected}"
    assert span["type"] == "money" and "ignore" not in span


@pytest.mark.parametrize("kind", ["fixed", "percent", "cap"])
def test_numeric_and_quoted_zeros_agree_and_remain_distinct_from_a_blank(kind: str) -> None:
    zero, blank = _amount(0, kind), _amount(None, kind)
    assert zero == _amount("0", kind)
    assert "value" in zero and "ignore" not in zero
    assert "value" not in blank and blank["ignore"] is True


@pytest.mark.parametrize("value", [0, 1, "1", 2, None])
def test_duration_cards_do_not_mistake_zero_for_an_unstated_value(value: object) -> None:
    row = {"id": "t1", "kind": "duration", "unit": "day", "value": value, "at": "1|term"}
    layers, errors = records.build({"times": [row]}, "term")
    assert not errors
    claim, _ = quick.Plain(layers).claim("times", layers["times"][0])
    if value is None:
        assert "no exact value" in claim
    else:
        assert claim.endswith(f"{value} day" if str(value) == "1" else f"{value} days")
