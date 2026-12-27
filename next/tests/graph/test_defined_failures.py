# SPDX-License-Identifier: MIT
"""Link a defined failure back to the duty, keeping the source and the use."""

import re
from dataclasses import replace

import pytest

from lexnext.graph import ContractGraph, Reference, Term, build_graph

from .test_graph_links import contract, duty

PAYMENT = "Pike must make the monthly payments"
REPORT = "Pike must deliver the meter readings"
OTHER = "Orla shall pay the filing fee"
SECTION = f"2 {PAYMENT}. {REPORT}. {OTHER}."
DEFAULT = "If Pike fails to make a payment under clause 2, that is a Payment Default"
NONDELIVERY = "A Supply Failure means Pike fails to deliver the meter readings under clause 2"


def defined(remedy, *, condition=None, definitions=(("Payment Default", DEFAULT),)):
    meanings = ". ".join(quote for _, quote in definitions)
    text = f"{SECTION} The rules are in clause 2. {meanings}. {remedy}."
    facts = contract(
        text,
        [
            duty("monthly", PAYMENT, "Pike", action="make the monthly payments"),
            duty("report", REPORT, "Pike", action="deliver the meter readings"),
            duty("fee", OTHER, "Orla", action="pay the filing fee"),
            duty(
                "result", remedy, "Orla", kind="right", conditions=[condition] if condition else []
            ),
        ],
        clauses=[("2", SECTION)],
    )
    # A defined name can occur more than once, even in a single condition.
    terms = []
    for i, (term, quote) in enumerate(definitions):
        start = facts.text.index(quote)
        end = start + len(quote)
        terms.append(
            Term(
                id=f"t{i}",
                term=term,
                start=start,
                end=end,
                uses=tuple(m.span() for m in re.compile(re.escape(term)).finditer(facts.text, end)),
            )
        )
    refs = tuple(
        Reference(id=f"r{i}", start=m.start(), end=m.end(), targets=("c2",))
        for i, m in enumerate(re.finditer("clause 2", facts.text))
    )
    return replace(facts, terms=tuple(terms), references=refs)


def events(facts):
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    return {
        e.source: (e.attrs["certain"], tuple(graph.quote(s) for s in e.evidence))
        for e in graph.into("result", "on_breach")
        if e.rule == "defined_failure"
    }


@pytest.mark.parametrize(
    "condition",
    [
        "Upon a Payment Default",
        "If a Payment Default occurs",
        "If a Payment Default has not been cured",
        "Following any Payment Default",
        "If Pike fails to cure the Payment Default within five days",
    ],
)
def test_a_named_payment_failure_excludes_unrelated_acts_and_the_other_payer(condition):
    facts = defined(f"{condition}, Orla may terminate the lease", condition=condition)
    assert events(facts) == {"monthly": (True, (DEFAULT, "clause 2", condition))}


def test_a_nonpayment_event_can_name_an_act_in_a_mixed_clause():
    trigger = "If a Supply Failure occurs"
    facts = defined(
        f"{trigger}, Orla may suspend supply",
        condition=trigger,
        definitions=(("Supply Failure", NONDELIVERY),),
    )
    assert events(facts) == {"report": (True, (NONDELIVERY, "clause 2", trigger))}


def test_an_uncured_failure_retains_each_definition_and_the_final_trigger():
    later = "If Pike fails to cure the Payment Default in ten days, an Unremedied Default occurs"
    trigger = "In the event of an Unremedied Default"
    facts = defined(
        f"{trigger}, Orla may accelerate the debt",
        condition=trigger,
        definitions=(("Payment Default", DEFAULT), ("Unremedied Default", later)),
    )
    assert events(facts) == {"monthly": (True, (DEFAULT, "clause 2", later, trigger))}


@pytest.mark.parametrize(
    ("remedy", "invocation"),
    [
        (
            "Orla may issue a written notice of Payment Default",
            "issue a written notice of Payment Default",
        ),
        ("Orla may recover losses by reason of Payment Default", "by reason of Payment Default"),
    ],
)
def test_the_party_giving_notice_is_not_the_one_that_defaulted(remedy, invocation):
    assert events(defined(remedy)) == {"monthly": (True, (DEFAULT, "clause 2", invocation))}


@pytest.mark.parametrize(
    "condition",
    [
        "If no Payment Default has occurred",
        "If a Payment Default has not occurred",
        "If a Payment Default has been cured",
        "Except upon a Payment Default",
        "If Orla fails to cure the Payment Default",
        "Upon receipt of a notice of Payment Default",
        "Unless there is a Payment Default",
        "If the Payment Default interest rate changes",
    ],
)
def test_a_mention_or_a_different_default_is_not_enough(condition):
    facts = defined(f"{condition}, Orla may close the account", condition=condition)
    assert not events(facts)
    assert not any(e.attrs["certain"] for e in build_graph(facts).edges("on_breach"))


def test_an_unrelated_definition_does_not_reuse_an_earlier_reference():
    definition = "Payment Default means that Pike fails to pay the warehouse owner"
    trigger = "Upon a Payment Default"
    facts = defined(
        f"{trigger}, Orla may suspend supply",
        condition=trigger,
        definitions=(("Payment Default", definition),),
    )
    assert not events(facts)


def test_two_possible_events_do_not_silently_select_the_first_one():
    trigger = "Upon a Payment Default or a Supply Failure"
    facts = defined(
        f"{trigger}, Orla may suspend supply",
        condition=trigger,
        definitions=(("Payment Default", DEFAULT), ("Supply Failure", NONDELIVERY)),
    )
    assert not events(facts)


@pytest.mark.parametrize(
    ("term", "source", "definition"),
    [("Payment Default", "monthly", DEFAULT), ("Supply Failure", "report", NONDELIVERY)],
)
def test_only_the_default_invoked_is_traced_back_through_the_chain(term, source, definition):
    later = f"If Pike fails to cure the {term}, an Unremedied Default occurs"
    trigger = "Upon an Unremedied Default"
    facts = defined(
        f"{trigger}, Orla may suspend supply",
        condition=trigger,
        definitions=(
            ("Payment Default", DEFAULT),
            ("Supply Failure", NONDELIVERY),
            ("Unremedied Default", later),
        ),
    )
    assert events(facts) == {source: (True, (definition, "clause 2", later, trigger))}


@pytest.mark.parametrize(
    "lead",
    [
        "Upon a Payment Default by Orla",
        "If Orla fails to cure a Payment Default",
        "Unless Pike fails to cure the Payment Default",
        "If a Payment Default has never occurred",
        "If a Payment Default by Pike has been cured",
        "If a Payment Default is found not to exist",
    ],
)
def test_a_different_party_or_an_exclusion_cannot_activate_an_unmarked_condition(lead):
    assert not events(defined(f"{lead}, Orla may withdraw"))


@pytest.mark.parametrize(
    "lead",
    [
        "Upon a Payment Default by Pike",
        "If Pike fails to cure a Payment Default",
        "If a Payment Default remains uncured",
    ],
)
def test_without_a_separate_condition_keep_the_actor_and_uncured_event_in_the_evidence(lead):
    assert events(defined(f"{lead}, Orla may withdraw")) == {
        "monthly": (True, (DEFAULT, "clause 2", lead))
    }


def test_the_original_words_can_start_before_the_term_when_a_number_breaks_a_line():
    later = (
        "If a Payment Default remains uncured after seven\n\n(7) days, an Unremedied Default occurs"
    )
    trigger = "Upon an Unremedied Default"
    facts = defined(
        f"{trigger}, Orla may suspend deliveries",
        condition=trigger,
        definitions=(("Payment Default", DEFAULT), ("Unremedied Default", later)),
    )
    first, second = facts.terms
    facts = replace(facts, terms=(first, replace(second, start=facts.text.index("(7)"))))
    assert events(facts) == {"monthly": (True, (DEFAULT, "clause 2", later, trigger))}


def test_one_partys_failure_to_cure_anothers_default_is_not_the_original_breach():
    later = "If Orla fails to cure the Payment Default in ten days, an Unremedied Default occurs"
    trigger = "Upon an Unremedied Default"
    facts = defined(
        f"{trigger}, Orla may suspend deliveries",
        condition=trigger,
        definitions=(("Payment Default", DEFAULT), ("Unremedied Default", later)),
    )
    assert not events(facts)


def test_a_named_default_under_an_external_agreement_cannot_trigger_local_payments():
    meaning = (
        "Pike is in default under the Barn Lease if it fails to make a payment "
        "under clause 2 (Lease Default)"
    )
    trigger = "Upon a Lease Default"
    facts = defined(
        f"{trigger}, Orla may suspend supply",
        condition=trigger,
        definitions=(("Lease Default", meaning),),
    )
    assert not events(facts)
