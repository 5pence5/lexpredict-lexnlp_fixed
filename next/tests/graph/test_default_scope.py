# SPDX-License-Identifier: MIT
"""A definition of default does not by itself grant a remedy."""

import pytest

from lexnext.graph import describe

from .test_duty_terms import saved
from .test_graph_links import contract, duty

RENT = "Pike shall pay rent"
TAXES = "Pike shall pay taxes"
KEY = "Pike shall return the key"
FIX = "Orla shall fix the door"
MISSED = "Pike does not make a payment when due under this Note"
WIDE = "Pike fails to pay, perform or otherwise comply with any provision of this Agreement"
NARROW = "Pike fails to pay rent"


def garden(sentence, *items):
    facts = contract(
        f"{RENT}. {TAXES}. {KEY}. {FIX}. {sentence}.",
        [
            duty("rent", RENT, "Pike", action="pay rent"),
            duty("tax", TAXES, "Pike", action="pay taxes"),
            duty("key", KEY, "Pike", action="return the key"),
            duty("fix", FIX, "Orla", action="fix the door"),
            *items,
        ],
    )
    return saved(facts)


@pytest.mark.parametrize(
    ("description", "condition"),
    [
        (f"Pike is in default under this Note if {MISSED}", f"if {MISSED}"),
        (f"Pike shall be in default if {NARROW}", f"if {NARROW}"),
        (f"Pike is in default under this Agreement if (a) {WIDE}", WIDE),
        (f"Payment terms: Default: Pike is in default under this Note if {MISSED}", f"if {MISSED}"),
    ],
)
@pytest.mark.parametrize("tagged", [True, False])
def test_the_defining_sentence_is_neither_a_remedy_nor_a_statement_about_one(
    description, condition, tagged
):
    item = duty("event", description, None, conditions=[condition], action=description)
    graph = garden(description, *([item] if tagged else []))
    assert not list(graph.edges("on_breach"))
    for source in ("rent", "tax", "key", "fix"):
        assert not any(c.stated for c in describe(graph, source).consequences)


def test_a_list_item_that_only_identifies_default_is_not_a_payment_remedy():
    sentence = (
        f"Pike is in default under this Agreement if: (a) {WIDE}; or (b) Pike becomes insolvent"
    )
    graph = garden(sentence, duty("event", WIDE, "Pike", action=WIDE))
    assert not list(graph.edges("on_breach"))
    for source in ("rent", "tax", "key", "fix"):
        assert not any(c.stated for c in describe(graph, source).consequences)


@pytest.mark.parametrize(
    "failure",
    [
        WIDE,
        WIDE.replace("pay, perform or otherwise", "pay or"),
        WIDE.replace("pay, perform or otherwise comply with", "pay, perform, or observe"),
    ],
)
def test_a_general_default_with_a_grant_covers_the_defaulting_partys_other_promises(failure):
    event = f"If {failure}"
    sentence = f"{event}, Orla may terminate the lease"
    graph = garden(
        sentence,
        duty(
            "end", sentence, "Orla", kind="right", action="terminate the lease", conditions=[event]
        ),
    )
    links = graph.into("end", "on_breach")
    assert {e.source for e in links} == {"rent", "tax", "key"}
    for edge in links:
        assert edge.attrs["scope"] == "agreement"
        assert [graph.quote(s) for s in edge.evidence] == [event]
        (consequence,) = describe(graph, edge.source).consequences
        assert consequence.stated
        assert consequence.scope == "agreement"
        assert consequence.rule == "any_breach"
        assert event in consequence.quote.text
    assert not any(c.stated for c in describe(graph, "fix").consequences)


def test_a_default_and_an_independent_grant_in_the_same_sentence_still_have_effect():
    event = "if Pike fails to return the key"
    sentence = f"Pike is in default {event}, in which case Orla may terminate the lease"
    graph = garden(
        sentence,
        duty(
            "end", sentence, "Orla", kind="right", action="terminate the lease", conditions=[event]
        ),
    )
    assert any(c.stated and c.duty == "end" for c in describe(graph, "key").consequences)
    assert not any(c.stated for c in describe(graph, "rent").consequences)


@pytest.mark.parametrize(
    "failure",
    [
        NARROW,
        WIDE.replace("any provision", "any payment provision"),
        WIDE.replace("this Agreement", "the separate mortgage"),
    ],
)
def test_a_specific_or_external_trigger_cannot_cover_the_whole_agreement(failure):
    event = f"If {failure}"
    sentence = f"{event}, Orla may terminate the lease"
    graph = garden(sentence, duty("end", sentence, "Orla", kind="right", conditions=[event]))
    assert not any(c.stated for c in describe(graph, "key").consequences)


def test_a_condition_within_a_separately_granted_act_is_not_an_isolated_definition():
    event = f"if {WIDE}"
    action = f"collect the equipment {event}"
    sentence = f"Orla may {action}"
    graph = garden(
        sentence, duty("take", sentence, "Orla", kind="right", action=action, conditions=[event])
    )
    assert {e.source for e in graph.into("take", "on_breach")} == {"key", "rent", "tax"}


def test_a_denied_grant_does_not_revive_as_a_general_agreement_remedy():
    event = f"If {WIDE}"
    sentence = f"{event}, Orla may not terminate"
    graph = garden(sentence, duty("end", sentence, "Orla", kind="right", conditions=[event]))
    assert not list(graph.edges("on_breach"))
    for source in ("rent", "tax", "key", "fix"):
        assert not any(c.stated for c in describe(graph, source).consequences)
