# SPDX-License-Identifier: MIT
"""Cheap checks on sentence text must keep the full patterns' matches and offsets."""

import pytest

from lexnext.graph.any_breach import read_remedies, sentences
from lexnext.graph.one_duty import _Reader, read_named
from lexnext.graph.who import Parties

from .test_graph_links import contract, duty
from .test_one_duty import garden


@pytest.mark.parametrize(
    ("said", "kind"),
    [
        ("Otherwise, Orla may terminate", "same"),
        ("Or else Orla may terminate", "same"),
        ("If not, Orla may terminate", "same"),
        ("Any such assignment in violation of the lease", "same"),
        ("Interest on non-payment", "unpaid"),
        ("The rent is in arrears", "unpaid"),
        ("A late monthly fee", "unpaid"),
        ("Pike underpaid", "unpaid"),
        ("If Pike omits to supply records", "not_done"),
        ("If supply falls below fifty cartons", "not_done"),
        ("If no\u00a0report is filed", "not_done"),
        ("Unauthorised use of the copy", "banned"),
        ("Transfer other than as provided above", "banned"),
        ("Disclosure without written consent", "banned"),
        ("Prohibited possession of the key", "banned"),
        ("Assignment not allowed", "banned"),
        ("If Pike deviates from clause 3", "broken"),
        ("If the filing is contrary to clause 3", "broken"),
        ("If Pike is in default under clause 3", "broken"),
        ("If Pike is in noncompliance with clause 3", "broken"),
        ("Disregard of clause 3", "broken"),
    ],
)
def test_each_kind_of_failure_keeps_its_less_common_wordings(said, kind):
    assert kind in {m.how for m in _Reader.failures(said.upper())}


@pytest.mark.parametrize(
    "verb", ["fa\u0130ls to", "fa\u0131ls to", "refu\u017fes to", "doesn\u2019t", "doesn't"]
)
def test_named_failure_keeps_the_original_offsets_and_the_full_contraction(verb):
    trigger = f"{verb} return the key"
    facts = garden(f"If Pike {trigger}, Orla may charge Pike for a replacement")
    parties = Parties(facts)
    (found,) = read_named(facts, parties, {})
    assert [found] == read_named(facts, parties, {}, parts=sentences(facts.text))
    assert found.duties == ("key",)
    expected = f"Pike {trigger}" if verb.startswith("does") else trigger
    assert facts.text[slice(*found.trigger)].strip() == expected


@pytest.mark.parametrize(
    "trigger",
    [
        "brea\u212as this Agreement",
        "fa\u0130ls to perform its obligations",
        "fa\u0131ls to perform any of these obligations",
        "refu\u017fes to perform this Agreement",
    ],
)
def test_contract_wide_breaches_accept_all_case_equivalents(trigger):
    facts = garden(f"If Pike {trigger}, Orla may cancel the order")
    (found,) = read_remedies(facts)
    assert [found] == read_remedies(facts, parts=sentences(facts.text))
    assert facts.text[slice(*found.trigger)] == trigger


@pytest.mark.parametrize(
    "charge", ["a late fee", "a service charge", "a surcharge", "intere\u017ft"]
)
def test_interest_and_fees_do_not_require_a_breach_keyword(charge):
    facts = garden(f"Any overdue sum shall bear {charge}")
    (found,) = read_remedies(facts)
    assert found.late
    assert facts.text[slice(*found.trigger)] == "overdue sum"


@pytest.mark.parametrize("lead", ["any of the following", "any of the events", "any of the below"])
def test_the_sentence_opening_a_list_may_have_no_breach_word(lead):
    main = "Pike must deliver the keys"
    clause = f"2 Orla may suspend supply on {lead}. Pike breaches this Agreement."
    facts = contract(f"1 {main}. {clause}", [duty("key", main, "Pike")], clauses=[("2", clause)])
    (found,) = read_remedies(facts)
    assert found.who == ("p",)
    assert facts.text[slice(*found.trigger)] == "breaches this Agreement"
