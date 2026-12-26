# SPDX-License-Identifier: MIT
"""Malformed drafts and imports should identify the field that needs attention."""

from __future__ import annotations

import copy
from decimal import Inexact, InvalidOperation, localcontext

import pytest

from .. import records
from .test_dataset import DRAFT, TEXT


@pytest.mark.parametrize(
    ("layer", "changes", "message"),
    [
        ("norms", {"id": "  "}, "id"),
        ("norms", {"trigger": {"start": 4}}, "trigger"),
        ("norms", {"type": None}, "type"),
        ("norms", {"type": []}, "type"),
        ("norms", {"action": None}, "action"),
        ("norms", {"action": ""}, "action"),
        ("norms", {"bearers": [[]]}, "bearers"),
        ("norms", {"bearers": [{}]}, "bearers"),
        ("norms", {"bearers": [""]}, "bearers"),
        ("norms", {"note": []}, "note"),
        ("norms", {"checked": {"by": "Sam"}}, "checked"),
        ("clauses", {"parent": {}}, "parent"),
        ("clauses", {"label": " "}, "label"),
        ("clauses", {"at": []}, "at"),
        ("parties", {"name": []}, "name"),
        ("parties", {"aliases": [""]}, "aliases"),
        ("parties", {"aliases": "Buyer"}, "aliases"),
        ("parties", {"not_in": [False]}, "not_in"),
        ("consequences", {"scope": {}}, "scope"),
        ("times", {"kind": "date", "value": "2023-02-29"}, "date"),
        ("times", {"kind": "date", "value": "2024-04-31"}, "date"),
        ("times", {"kind": "date", "value": "20240101"}, "date"),
        ("times", {"kind": "date", "value": "0000-01-01"}, "date"),
    ],
)
def test_no_malformed_record_escapes_or_crashes_the_checker(layer: str, changes: dict, message: str) -> None:
    draft = copy.deepcopy(DRAFT)
    draft[layer][0].update(changes)
    _, errors = records.build(draft, TEXT)
    assert any(layer in error and message in error for error in errors), errors


@pytest.mark.parametrize("value", ["NaN", "-Infinity", "1E+4", "1_000", True, {}, [], "£2", "1,000", float("inf")])
def test_amounts_are_plain_numbers_regardless_of_decimal_settings(value: object) -> None:
    row = {"id": "a1", "kind": "fixed", "value": value, "currency": "GBP", "at": "1|GBP 12"}
    with localcontext() as context:
        context.clear_flags()
        context.traps[InvalidOperation] = False
        context.traps[Inexact] = True
        _, errors = records.build({"amounts": [row]}, "GBP 12")
        assert any("amounts a1" in error and "number" in error for error in errors), errors
        assert not any(context.flags.values())


@pytest.mark.parametrize("value", ["0", 0, 22, "0.7", "-22.35", "7" * 100, None])
def test_zero_large_numbers_and_an_omitted_value_still_work(value: object) -> None:
    row = {"id": "a1", "kind": "fixed", "value": value, "currency": "EUR", "at": "1|EUR"}
    out, errors = records.build({"amounts": [row]}, "EUR")
    assert not errors
    assert out["amounts"][0].get("value") == value


@pytest.mark.parametrize("code", ["ZZ", "usd", 1, [], {}])
def test_currency_is_checked_even_on_a_blank(code: object) -> None:
    row = {"id": "a1", "kind": "fixed", "currency": code, "at": "1|$___"}
    _, errors = records.build({"amounts": [row]}, "$___")
    assert any("currency" in error for error in errors)


@pytest.mark.parametrize("draft", [[], True, None, "partial", {"parties": None}, {"times": {}}, {"norms": ""}])
def test_malformed_draft_containers_still_return_the_counts(draft: object) -> None:
    layers, errors = records.build(draft, TEXT)
    assert set(layers) == set(records.LAYERS)
    assert errors


@pytest.mark.parametrize("edge", ["start", "end", "quote"])
@pytest.mark.parametrize("value", [False, [], None, 1.5, {"nested": True}])
def test_all_quoted_edges_are_typed_and_checked(edge: str, value: object) -> None:
    layers, _ = records.build(copy.deepcopy(DRAFT), TEXT)
    labels = dict(layers, id="sample", sha256=records.digest(TEXT), labelled_by="ai")
    for span in (labels["norms"][0]["action"], labels["parties"][0]["mentions"][0]):
        span[edge] = value
    errors = records.check(labels, TEXT)
    assert any("norms n1 action" in p for p in errors)
    assert any("parties p1 mentions" in p for p in errors)


@pytest.mark.parametrize(
    "data",
    [
        None,
        True,
        [],
        1,
        {},
        {"times": 2},
        {"parties": [None]},
        {"norms": ["one"]},
        {"clauses": {"label": None}},
        {"labelled_by": {}},
        {"review": "Sam"},
    ],
)
def test_malformed_finished_files_give_errors(data: object) -> None:
    assert records.check(data, TEXT)


def test_a_span_without_a_start_and_a_missing_quote_are_both_reported() -> None:
    layers, _ = records.build(copy.deepcopy(DRAFT), TEXT)
    labels = dict(layers, id="sample", sha256=records.digest(TEXT), labelled_by="ai")
    del labels["norms"][0]["action"]["start"]
    del labels["conditions"][0]["at"]["quote"]
    errors = records.check(labels, TEXT)
    assert len(errors) == 2
    assert any("action" in p for p in errors)
    assert any("conditions" in p for p in errors)


def test_oversized_reference_reports_a_quote_problem() -> None:
    draft = {"times": [{"id": "t1", "at": "9" * 5000 + "|a", "kind": "date"}]}
    _, errors = records.build(draft, TEXT)
    assert any("times t1 at" in error for error in errors)


def test_an_interrupted_draft_cannot_replace_an_entire_contract_with_empty_layers() -> None:
    assert records.build({}, TEXT)[1]
    assert records.build({"notes": "not finished"}, TEXT)[1]
    assert not records.build({"norms": []}, TEXT)[1]


@pytest.mark.parametrize(
    "changes",
    [{"id": []}, {"format": "99"}, {"review": []}, {"review": {"by": [None]}}, {"review": {"by": "Sam"}}],
)
def test_file_metadata_is_checked_separately_from_the_records(changes: dict) -> None:
    layers, _ = records.build(copy.deepcopy(DRAFT), TEXT)
    labels = dict(layers, id="sample", sha256=records.digest(TEXT), labelled_by="ai")
    assert not records.check(labels, TEXT)
    labels.update(changes)
    assert records.check(labels, TEXT)


def test_a_checked_record_needs_the_reviewer_and_calendar_date() -> None:
    layers, _ = records.build(copy.deepcopy(DRAFT), TEXT)
    labels = dict(layers, id="sample", sha256=records.digest(TEXT), labelled_by="ai")
    labels["norms"][0]["checked"] = {"by": "Sam", "on": "2025-02-29"}
    assert any("norms n1: checked" in error for error in records.check(labels, TEXT))
