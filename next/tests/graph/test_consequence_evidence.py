# SPDX-License-Identifier: MIT
"""What evidence a consequence can rely on when several rules find it."""

import pytest

from lexnext.graph import Query, describe, find, to_markdown

from .test_duty_terms import BREAKS, DATE, DEFINED, LATE, charges, protected, saved
from .test_graph_links import contract, duty


@pytest.mark.parametrize(
    ("make", "duty_id", "trigger", "use", "definition", "ref", "clauses"),
    [
        (charges, "invoice", LATE, "Due Date", DATE, "clause 2", ["5", "5", "4", "4"]),
        (
            protected,
            "sign",
            BREAKS,
            "Covered Duties",
            DEFINED,
            "clauses 2 to 3",
            ["6", "6", "5", "5"],
        ),
    ],
)
def test_a_definition_and_its_citation_belong_to_the_clause_that_prints_them(
    make, duty_id, trigger, use, definition, ref, clauses
):
    facts = make()
    graph = saved(facts)
    (item,) = describe(graph, duty_id).consequences
    assert item.quote.clause == clauses[0]
    assert [q.clause for q in item.why] == clauses
    assert [q.text for q in item.why] == [trigger, use, definition, ref]
    for q, where in zip(item.why, (trigger, trigger, definition, definition), strict=True):
        assert q.span.start == facts.text.index(q.text, facts.text.index(where))
        assert facts.text[q.span.start : q.span.end] == q.text


def overlapping(condition):
    promise = "Pike must comply with safety terms"
    consequence = f"{condition}, Orla may suspend service"
    text = f"1 {promise}. {consequence}."
    return saved(
        contract(
            text,
            [
                duty("comply", promise, "Pike"),
                duty("stop", consequence, "Orla", kind="right", conditions=[condition]),
            ],
            clauses=[("1", text)],
        )
    )


GENERAL = "If it appears that Pike has not complied with the terms of this Agreement"
SECTION = "If Pike breaches this Section 1"


@pytest.mark.parametrize(("condition", "scope"), [(GENERAL, "agreement"), (SECTION, "clause")])
def test_a_broad_remedy_cannot_become_specific_from_a_shared_word(condition, scope):
    graph = overlapping(condition)
    (item,) = describe(graph, "comply").consequences
    assert item.duty == "stop"
    assert item.stated
    assert item.rule == "any_breach"
    assert item.scope == scope
    assert item.why[0].text == condition


@pytest.mark.parametrize("condition", [GENERAL, SECTION])
def test_a_rejected_pair_is_not_reinstated_by_a_broader_rule(condition):
    graph = overlapping(condition)
    seen = []

    def reject(pair):
        seen.append(pair)
        return False

    answer = find(graph, Query(kinds=frozenset({"obligation"}), consequences=True), confirm=reject)
    (item,) = answer.matches[0].consequences
    assert len(seen) == 1
    assert seen[0].remedy.quote == item.quote.text
    assert item.confirmed is False
    assert not item.stated
    assert "no consequence was confirmed" in to_markdown(answer)
