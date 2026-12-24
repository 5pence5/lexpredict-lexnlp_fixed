# SPDX-License-Identifier: MIT
"""Remedies written for one particular duty. All the text here is invented."""

import pytest

from lexnext.graph import ContractGraph, build_graph, describe

from .test_graph_links import contract, duty

MOW = "Pike shall mow the lawn every week"
KEY = "Pike shall return the brass key to Orla by Friday"
PAY = "Orla shall pay Pike a monthly fee"
SHED = "Orla shall not paint the shed"


def garden(remedy):
    text = f"{MOW}. {KEY}. {PAY}. {SHED}. {remedy}."
    return contract(
        text,
        [
            duty("mow", MOW, "Pike"),
            duty("key", KEY, "Pike"),
            duty("pay", PAY, "Orla"),
            duty("shed", SHED, "Orla", kind="prohibition"),
        ],
    )


def stated(remedy):
    graph = build_graph(garden(remedy))
    return {
        name
        for name in ("mow", "key", "pay", "shed")
        for c in describe(graph, name).consequences
        if c.stated and c.quote.text == f"{remedy}."
    }


@pytest.mark.parametrize(
    ("remedy", "failed"),
    [
        ("If Pike does not return the key, Orla may charge Pike for a new lock", "key"),
        ("If Pike fails to mow the lawn, Orla may hire a gardener at Pike's expense", "mow"),
        ("If the brass key is not returned, Orla may keep the deposit", "key"),
        ("Orla may keep the deposit if the brass key has not been returned", "key"),
        ("Failure to return the key shall entitle Orla to damages", "key"),
    ],
)
def test_a_named_failure_leads_to_the_duty_that_was_not_done(remedy, failed):
    assert stated(remedy) == {failed}


@pytest.mark.parametrize(
    "remedy",
    [
        "If Pike does not enjoy the garden, Orla may invite someone else",
        "Pike shall not be liable if Pike fails to mow the lawn because of rain",
        "Orla's failure to enforce the return of the key is not a waiver",
        "If Orla fails to return the key, Pike may recover damages",
    ],
)
def test_other_failures_are_not_linked(remedy):
    assert stated(remedy) == set()


def test_the_answer_shows_the_words_that_name_the_failure():
    remedy = "If Pike does not return the key, Orla may charge Pike for a new lock"
    (found,) = describe(build_graph(garden(remedy)), "key").consequences
    assert found.rule == "names_duty"
    assert "return the key" in found.why[0].text


def test_named_remedies_survive_saving():
    remedy = "If Pike does not return the key, Orla may charge Pike for a new lock"
    graph = build_graph(garden(remedy))
    again = ContractGraph.from_dict(graph.to_dict())
    assert describe(again, "key").consequences == describe(graph, "key").consequences


def test_a_clause_about_an_unpaid_sum_is_only_offered_to_check():
    remedy = "If Orla fails to pay the monthly fee, Pike may suspend the work"
    graph = build_graph(garden(remedy))
    found = [c for c in describe(graph, "pay").consequences if c.quote.text == f"{remedy}."]
    assert [(c.rule, c.stated) for c in found] == [("maybe_names_duty", False)]
