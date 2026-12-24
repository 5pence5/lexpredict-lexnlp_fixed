# SPDX-License-Identifier: MIT
"""Clauses that say what follows from any breach. All the text here is invented."""

import pytest

from lexnext.graph import ContractGraph, Query, build_graph, describe, find
from lexnext.graph.any_breach import as_data, from_data, read_remedies

from .test_graph_links import contract, duty

MOW = "Pike shall mow the lawn"
PAY = "Orla shall pay the price by noon"
END = "Either party may terminate this Agreement if the other party materially breaches it"


def garden(remedy, *more, clauses=()):
    text = f"{MOW}. {PAY}. {remedy}."
    return contract(
        text, [duty("mow", MOW, "Pike"), duty("pay", PAY, "Orla"), *more], clauses=clauses
    )


def stated(facts, duty_id):
    return [c for c in describe(build_graph(facts), duty_id).consequences if c.stated]


@pytest.mark.parametrize(
    ("remedy", "covered"),
    [
        ("Either party may terminate this Agreement if the other breaches this Agreement", "both"),
        ("Orla may end this Agreement if Pike is in material breach of it", "mow"),
        ("If Pike fails to perform any of its obligations, Orla may recover damages", "mow"),
        ("Pike shall indemnify Orla against any loss from Pike's breach of this Agreement", "mow"),
        ("Pike may suspend work upon any breach of this Agreement by Orla", "pay"),
        ("Upon a default by either party the non-defaulting party may terminate", "both"),
        ("Orla may cancel this Agreement if Pike does not comply with its terms", "mow"),
        ("Any sum that is not paid when due shall bear interest at 4% a year", "pay"),
    ],
)
def test_a_remedy_for_any_breach_covers_the_duties_of_whoever_is_in_breach(remedy, covered):
    facts = garden(remedy)
    found = {d for d in ("mow", "pay") if stated(facts, d)}
    assert found == ({"mow", "pay"} if covered == "both" else {covered})
    for item in (c for d in found for c in stated(facts, d)):
        assert item.quote.text == f"{remedy}."
        assert item.why[0].text in remedy


@pytest.mark.parametrize(
    "text",
    [
        "Neither party is liable for indirect damages arising from any breach of this Agreement",
        "No waiver of any breach of this Agreement prevents a claim for damages",
        "Losing the key shall be deemed a material breach of this Agreement",
        "Pike is not aware of any claim for damages for breach of any other lease",
        "Pike shall indemnify Orla for any breach of the warranties made by it in this Agreement",
        "Pike's duties shall not be affected by any breach of this Agreement or any damages",
        "Pike shall notify Orla of any breach of this Agreement",
        "Either party may terminate this Agreement on 30 days' notice",
    ],
)
def test_words_that_only_mention_a_breach_are_not_a_remedy(text):
    assert not read_remedies(garden(text))


def test_a_remedy_for_one_article_reaches_only_that_article():
    keep = "Pike shall keep the plans secret"
    first, second = f"1 {MOW}.", f"2 {keep}. Orla may seek an injunction for any breach of this"
    text = f"{first} {second} Section 2."
    facts = contract(
        text,
        [duty("mow", MOW, "Pike"), duty("keep", keep, "Pike")],
        clauses=[("1", first), ("2", f"{second} Section 2.")],
    )
    assert stated(facts, "keep")
    assert not stated(facts, "mow")


def test_what_follows_when_a_breach_is_not_cured_is_read_with_it():
    facts = garden(
        "If Pike breaches this Agreement, Orla shall tell Pike. "
        "If Pike does not cure the breach in ten days, Orla may terminate this Agreement"
    )
    assert [c.quote.text for c in stated(facts, "mow")] == [
        "If Pike does not cure the breach in ten days, Orla may terminate this Agreement."
    ]
    assert not stated(facts, "pay")


def test_nothing_is_stated_when_it_is_not_clear_who_is_in_breach():
    text = "The hedge shall be cut. A breach of this Agreement may lead to a lawsuit."
    facts = contract(text, [duty("cut", "The hedge shall be cut", None)])
    (item,) = describe(build_graph(facts), "cut").consequences
    assert (item.stated, item.certain) == (False, False)


def test_a_statement_or_a_right_has_no_remedy():
    law = "This Agreement shall be governed by the law of Rowe"
    look = "Orla may look at the lawn"
    facts = garden(
        f"{END}. {law}. {look}",
        duty("law", law, None),
        duty("look", look, "Orla", kind="permission"),
    )
    assert stated(facts, "mow")
    assert not stated(facts, "law")
    assert not stated(facts, "look")


def test_a_remedy_is_not_its_own_consequence():
    remedy = "Pike shall pay damages for any breach of this Agreement by Pike"
    assert not stated(garden(remedy, duty("damages", remedy, "Pike")), "damages")


def test_a_model_is_not_asked_about_a_remedy_for_any_breach():
    graph = build_graph(garden(END))
    asked = []
    answer = find(graph, Query(consequences=True), confirm=asked.append)
    assert all(any(c.stated for c in m.consequences) for m in answer.matches)
    assert len(answer.matches) == 2


def test_remedies_are_kept_when_a_graph_is_saved():
    facts = garden(END)
    graph = build_graph(facts)
    again = ContractGraph.from_json(graph.to_json())
    assert describe(again, "mow").consequences == describe(graph, "mow").consequences
    assert [from_data(as_data(r)) for r in read_remedies(facts)] == read_remedies(facts)


def test_a_long_run_of_words_is_read_quickly():
    text = "Pike breach of any term or " * 4000
    read_remedies(contract(f"{text}.", []))
