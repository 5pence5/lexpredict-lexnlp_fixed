# SPDX-License-Identifier: MIT
"""Defined limits on the amount taken and on the amount that must remain."""

import re
from dataclasses import replace

import pytest

from lexnext import extract
from lexnext.graph import (
    Amount,
    ContractGraph,
    Facts,
    Term,
    build_graph,
    cost_of_delay,
    describe,
    facts_from_result,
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


@pytest.mark.parametrize("verb", ["redeem", "withdraw", "transfer", "pay", "repay"])
def test_percentage_limits_are_quoted_in_their_definition(verb):
    facts = _facts(action=_ACT.replace("withdraw", verb))
    built = build_graph(facts)
    for graph in (built, ContractGraph.from_json(built.to_json())):
        links = graph.out("n", "amount")
        assert {e.target for e in links} == {"0", "1"}
        for edge in links:
            assert edge.rule == "defined_limits"
            assert edge.attrs["via"] == "d"
            assert edge.confidence <= facts.terms[0].confidence
            assert [graph.quote(s) for s in edge.evidence] == [
                _NAME,
                {"0": "4%", "1": "15%"}[edge.target],
                _LIMITS,
            ]
            assert cost_of_delay(graph, edge.target, 2) is None
        answer = describe(graph, "n")
        (quote,) = answer.amounts
        assert quote.text == graph.quote(quote.span) == _LIMITS
        assert "remaining balance" in " ".join(answer.notes)
        assert answer.confidence <= facts.terms[0].confidence


def test_defined_limits_replace_only_a_placeholder_that_repeats_the_term():
    text = (
        "Available Proportion means the percentage named in a notice, "
        "being at least 12% of the fund, but the Remaining Proportion must never "
        "be less than 5%.\n\n"
        "The Client may redeem the Available Proportion of the fund at any time before closing."
    )
    facts = facts_from_result(extract(text, locale="en"))
    (duty,) = [n for n in facts.norms if n.action and text[slice(*n.action)].startswith("redeem")]
    graph = build_graph(facts)
    answer = describe(graph, duty.id)
    (quote,) = answer.amounts
    assert quote.text == text.split("\n", maxsplit=1)[0]
    assert graph.quote(quote.span) == quote.text
    assert {graph.node(e.target).attrs["value"] for e in graph.out(duty.id, "amount")} == {
        "12",
        "5",
    }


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


def test_a_warning_about_an_unclear_formula_is_not_lost():
    facts = _facts()
    start, end = facts.terms[0].uses[0]
    amount = Amount(id="x", kind="formula", start=start, end=end, caution="Missing rate.")
    graph = build_graph(replace(facts, amounts=(*facts.amounts, amount)))
    assert [e.target for e in graph.out("n", "amount")] == ["x"]
    assert "Missing rate." in describe(graph, "n").notes
