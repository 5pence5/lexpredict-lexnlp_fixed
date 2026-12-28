# SPDX-License-Identifier: MIT
"""Defined limits on the amount taken and on the amount that must remain."""

import re
from dataclasses import replace

import pytest

from lexnext.graph import (
    Amount,
    Facts,
    Term,
    build_graph,
)

from .helpers import at, norm

_NAME = "Available Fraction"
_LIMITS = (
    "Available Fraction means at least 4% of the fund, "
    "provided that at least 15% must remain on deposit."
)
_ACT = "withdraw the Available Fraction of the fund"


def _facts(action=_ACT, definition=_LIMITS, kind="permission"):
    intro = "🍃 " + definition + "\r\n\r\n"
    sentence = "Orla may " + action
    text = intro + sentence + "."
    duty = norm(text, "n", sentence, kind=kind, bearer="Orla", action=action)
    start, end = at(text, definition)
    where = at(text, _NAME, len(intro))
    term = Term(id="d", term=_NAME, uses=(where,), start=start, end=end, confidence=0.62)
    figures = tuple(
        Amount(id=str(i), kind="percent", start=m.start(), end=m.end(), value=m[1])
        for i, m in enumerate(re.finditer(r"(\d+)%", text))
    )
    return Facts(doc="f", text=text, norms=(duty,), terms=(term,), amounts=figures)


@pytest.mark.parametrize(
    "action",
    [
        "report the Available Fraction of the fund",
        "give notice of the Available Fraction",
        "withdraw a part of the Available Fraction",
        "withdraw the Available Fraction plus 3% of the deposit",
        "withdraw the Available Fraction or a fixed sum",
        "withdraw the Available Fraction and pay a fee",
    ],
)
def test_references_and_separate_prices_do_not_inherit_the_limits(action):
    assert not any(
        e.rule == "defined_limits" for e in build_graph(_facts(action)).out("n", "amount")
    )


def test_contradictory_percentage_bases_are_not_merged():
    facts = _facts(
        "withdraw the Available Fraction of net revenue",
        _LIMITS.replace("the fund", "gross revenue"),
    )
    assert not build_graph(facts).out("n", "amount")


@pytest.mark.parametrize("kind", ["exemption", "prohibition"])
def test_no_pricing_on_an_exemption_or_a_ban(kind):
    assert not build_graph(_facts(kind=kind)).out("n", "amount")


@pytest.mark.parametrize(
    "meaning",
    [
        "the amount stated in a notice. For example, at least 5% but at most 30%.",
        "an estimated minimum of 4% and a maximum of 19%.",
        "a share of 15% plus a tax of 5%.",
        "the difference between 10% and 15%.",
        "no more than 20% in year one, with a 1% administration fee.",
    ],
)
def test_both_limits_must_be_supported_by_the_definition(meaning):
    facts = _facts(definition=_NAME + " means " + meaning)
    assert not build_graph(facts).out("n", "amount")


def test_another_possible_meaning_blocks_the_link():
    facts = _facts()
    duplicate = replace(facts.terms[0], id="other")
    graph = build_graph(replace(facts, terms=(*facts.terms, duplicate)))
    assert not graph.out("n", "amount")


def test_an_additional_amount_stated_in_the_action_is_not_hidden():
    facts = _facts(action=_ACT + " for £50")
    start, end = at(facts.text, "£50")
    cost = Amount(id="fee", start=start, end=end, kind="fixed", value="50", currency="GBP")
    graph = build_graph(replace(facts, amounts=(*facts.amounts, cost)))
    assert [e.target for e in graph.out("n", "amount")] == ["fee"]


@pytest.mark.parametrize("scope", ["conditions", "exceptions", "timing"])
def test_a_use_inside_a_qualifier_does_not_supply_the_price(scope):
    facts = _facts()
    duty = replace(facts.norms[0], **{scope: facts.terms[0].uses})
    assert not build_graph(replace(facts, norms=(duty,))).out("n", "amount")
