# SPDX-License-Identifier: MIT
"""Indemnities must cover the particular promise, with a complete grant of relief."""

from dataclasses import replace

import pytest

from lexnext.graph import describe

from .helpers import at
from .test_duty_terms import saved
from .test_graph_links import contract, duty

LEAD = "Pike covenants with Orla:"
FAILURE = "any breach or non-observance of the covenants contained in this clause"
RESULT = f"keep Orla fully indemnified in respect of {FAILURE}"


def ship(
    *,
    shared=True,
    intro=LEAD,
    result=RESULT,
    modal="shall",
    condition="",
    tail="",
    promisor="Pike",
    cleaner="Pike",
    source="inspect the hull",
):
    opening = f"4 Covenants by Pike. {intro}" if shared else "4 Covenants."
    acts = []
    clauses = []
    items = []
    for number, (name, person, action) in enumerate(
        [
            ("inspect", "Pike", source),
            ("clean", cleaner, "clean the deck"),
            ("loss", promisor, result),
        ],
        start=1,
    ):
        indemnity = name == "loss"
        verb = modal if indemnity else "must"
        phrase = action if shared else f"{person} {verb} {action}"
        item = f"4.{number} {'To ' if shared else ''}{phrase}{tail if indemnity else ''}."
        clauses.append((f"4.{number}", item, "c4"))
        acts.append(duty(name, phrase, None if shared else person, action=action))
        items.append(item)
    section = " ".join([opening, *items])
    facts = contract(
        f"3 Pike must paint the shed. {section}",
        [duty("shed", "Pike must paint the shed", "Pike"), *acts],
        clauses=[("4", section), *clauses],
    )
    if shared:
        who = at(facts.text, "Pike", facts.text.index(intro))
        norms = [replace(n, bearer=who) if n.id != "shed" else n for n in facts.norms]
        facts = replace(facts, norms=tuple(norms))
    if condition:
        norms = [
            replace(n, conditions=(at(facts.text, condition),)) if n.id == "loss" else n
            for n in facts.norms
        ]
        facts = replace(facts, norms=tuple(norms))
    return facts


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("result", [RESULT, f"indemnify Orla for {FAILURE}"])
def test_the_indemnity_quotes_the_shared_undertaking_when_needed(shared, result):
    facts = ship(shared=shared, result=result)
    graph = saved(facts)
    for source in ("inspect", "clean"):
        (item,) = describe(graph, source).consequences
        assert item.stated
        assert item.certain
        assert item.rule == "names_duty"
        assert item.scope == "clause"
        assert item.who == ("Pike Ltd",)
        assert item.quote.text == (result if shared else f"Pike shall {result}")
        assert item.quote.clause == "4.3"
        expected = [FAILURE, "this clause", LEAD] if shared else [FAILURE, "this clause"]
        assert [q.text for q in item.why] == expected
        assert [(q.span.start, q.span.end) for q in item.why] == [
            at(facts.text, s) for s in expected
        ]
        if shared:
            assert item.why[-1].clause == "4"
        for answer in (None, False):
            checked = describe(graph, source, confirm=lambda _, value=answer: value)
            assert not any(c.stated for c in checked.consequences)
    assert not any(c.stated for c in describe(graph, "shed").consequences)


@pytest.mark.parametrize(
    "change",
    [
        {"intro": "Pike may covenant with Orla:"},
        {"intro": "If approval is given, Pike covenants with Orla:"},
        {"intro": "Pike covenants with Lark:"},
        {"result": f"not indemnify Orla against {FAILURE}"},
        {"result": RESULT.replace("any breach", "any material breach")},
        {"result": RESULT.replace("the covenants", "the payment covenants")},
        {"tail": " unless a surveyor waives the requirement"},
        {"tail": ", subject to court approval"},
        {"condition": "paint the shed"},
        {"shared": False, "modal": "may not"},
        {"shared": False, "promisor": "Orla"},
    ],
)
def test_incomplete_conditional_or_different_promises_remain_unconfirmed(change):
    graph = saved(ship(**change))
    for source in ("inspect", "clean", "shed"):
        assert not any(c.stated for c in describe(graph, source).consequences)


def test_a_condition_in_a_specific_item_does_not_extend_to_the_whole_list():
    graph = saved(ship(source="inspect the hull only if the ship is dry"))
    assert not any(c.stated for c in describe(graph, "inspect").consequences)
    assert any(c.stated for c in describe(graph, "clean").consequences)


@pytest.mark.parametrize("tagged", [True, False])
def test_the_indemnified_party_is_not_the_named_defaulter(tagged):
    facts = ship(shared=False, cleaner="Orla")
    if not tagged:
        facts = replace(facts, norms=facts.norms[:-1])
    graph = saved(facts)
    assert not any(c.stated for c in describe(graph, "clean").consequences)
    assert any(c.stated for c in describe(graph, "inspect").consequences) == tagged


@pytest.mark.parametrize("qualified", ["inspect", "loss"])
def test_even_a_detached_exception_is_respected(qualified):
    facts = ship()
    exception = at(facts.text, "paint the shed")
    norms = tuple(
        replace(n, exceptions=(exception,)) if n.id == qualified else n for n in facts.norms
    )
    graph = saved(replace(facts, norms=norms))
    assert not any(c.stated for c in describe(graph, "inspect").consequences)
    assert any(c.stated for c in describe(graph, "clean").consequences) == (qualified == "inspect")
