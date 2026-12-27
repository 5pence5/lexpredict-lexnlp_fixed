# SPDX-License-Identifier: MIT
"""Cheap checks on sentence text must keep the full patterns' matches and offsets."""

import pytest

from lexnext.graph import (
    breach_refs,
    breach_reviews,
    late_payments,
    remittances,
    service_levels,
    unmet,
)
from lexnext.graph.any_breach import folded, read_remedies, sentences
from lexnext.graph.one_duty import _event, _Reader, _special_cases, read_named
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
        ("Pike fails to rem\u0130t the rent", "unpaid"),
        ("Delay in ma\u212aing deposits", "unpaid"),
        ("No consideration has been received", "unpaid"),
        ("Past-due instalments", "unpaid"),
        ("Late dues of €75 shall bear interest", "unpaid"),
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


@pytest.mark.parametrize(
    "said",
    [
        "If no written not\u0131ce of damage is received, Orla may reject the claim.",
        "If faults remain uncured, Orla may suspend service.",
        "If the deficiency remains uncorrected, Orla may withhold payment.",
        "If the insurance lap\u017fes, Orla may cancel this policy.",
        "If monthly uptime falls below 99.9%, Orla may deduct a service credit of 5% of the fee.",
        "If shipment of goods is late, Pike must pay $15.",
        "For each day of delay in delivering the parts, Pike shall pay $30.",
        "In the event of late shipment of parts, Orla may recover liquidated damages.",
    ],
)
def test_adverse_events_keep_their_triggers(said):
    direct = service_levels.credit(said) or unmet.read(said) or unmet.charge(said)
    assert direct is not None
    assert _event(said, folded(said)) == direct


@pytest.mark.parametrize(
    "said",
    [
        "Restrain Pike from v\u0131olating this restriction",
        "Late amounts are assessed a processing fee",
        "Those sums have not been rem\u0130tted",
        "Orla is not satisfied that Pike has supplied the birds",
        "If Orla finds that Pike's network is not maintained at the agreed standard of safety",
    ],
)
def test_special_rules_reserve_the_same_text_for_review(said):
    reserved = [
        *(m.span() for m in breach_refs.RESTRAINT.finditer(said)),
        *(m.span() for m in late_payments.SERVICE_CHARGE.finditer(said)),
        *(m.span() for m in remittances.UNREMITTED.finditer(said)),
        *breach_reviews.statements(said),
    ]
    assert reserved
    assert list(_special_cases(said, folded(said))) == reserved


@pytest.mark.parametrize(
    "said",
    [
        "No party may suspend payments",
        "Orla shall never be liable",
        "Orla has no liab\u0130lity",
        "In no event is Orla re\u017fponsible",
        "It shall not pay liquidated damages",
        "Neither party shall bear any liability",
        "It isn\u2019t responsible for those claims",
        "Pike cannot\u00a0terminate the lease",
    ],
)
def test_explicit_denials_apply_only_within_the_limb(said):
    other = "Orla may seek damages"
    joined = f"{said}; {other}"
    assert breach_refs.denies_remedy(joined, 0)
    assert not breach_refs.denies_remedy(joined, joined.index(other))
