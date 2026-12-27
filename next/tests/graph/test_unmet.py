# SPDX-License-Identifier: MIT
"""A condition can identify a relevant promise without proving a breach."""

import pytest

from lexnext.graph import describe

from .test_duty_terms import saved
from .test_graph_links import contract, duty


def terms(actions, trigger, *, tagged=True, reverse=False, grant="Orla may terminate this lease"):
    items = [duty(f"d{i}", f"Pike must {act}", "Pike", action=act) for i, act in enumerate(actions)]
    claim = f"{grant} {trigger}" if reverse else f"{trigger}, {grant}"
    text = ". ".join([*(item[1] for item in items), claim]) + "."
    if tagged:
        items.append(duty("end", claim, "Orla", kind="right", conditions=[trigger]))
    return saved(contract(text, items))


@pytest.mark.parametrize(
    ("act", "other", "trigger", "rule"),
    [
        (
            "notify Orla in writing of any damage within five days",
            "repair the damage after written notice",
            "If no written notice of damage is received within five days",
            "missing_notice",
        ),
        (
            "give Orla a written notice of the delay",
            "inform Orla in writing of defects",
            "In the absence of timely notice of delay",
            "missing_notice",
        ),
        (
            "serve notice of a claim to Orla",
            "settle the claim",
            "If notice of a claim has not been received",
            "missing_notice",
        ),
        (
            "cure any defect within ten days after notice",
            "report a defect",
            "If the defect remains uncured for ten days after notice",
            "uncured_defect",
        ),
        (
            "rectify any roofing defects",
            "rectify any wiring defects",
            "Where the roofing defects remain unremedied",
            "uncured_defect",
        ),
        (
            "correct each deficiency",
            "give written notice of deficiencies",
            "If a deficiency is not corrected within seven days",
            "uncured_defect",
        ),
        (
            "maintain fire insurance throughout the lease",
            "maintain accident insurance",
            "If fire insurance lapses",
            "lapsed_cover",
        ),
        (
            "keep in force all business interruption coverage",
            "supply proof of business interruption coverage",
            "If the business interruption coverage has lapsed",
            "lapsed_cover",
        ),
    ],
)
@pytest.mark.parametrize("tagged", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
def test_only_the_promise_to_prevent_the_event_is_offered_for_review(
    act, other, trigger, rule, tagged, reverse
):
    graph = terms([act, other], trigger, tagged=tagged, reverse=reverse)
    (result,) = describe(graph, "d0").consequences
    assert not result.stated
    assert trigger in {q.text for q in result.why}
    assert not describe(graph, "d1").consequences
    if tagged:
        (link,) = graph.into("end", "on_breach")
        assert (link.source, link.rule, link.attrs["certain"]) == ("d0", rule, False)


@pytest.mark.parametrize(
    ("act", "trigger"),
    [
        ("repair damage after written notice", "If no written notice of damage is received"),
        ("give notice of damage", "If no written notice of damage is received"),
        ("notify Quinn of damage", "In the absence of notice of damage"),
        ("give notice of damage to Quinn", "If no notice of damage is given"),
        ("give notice of damage", "If written notice of damage is received"),
        ("give notice of the defect", "If the defect is not cured after notice"),
        ("report a defect", "If a defect remains uncured"),
        ("attempt to remedy a defect", "If the defect remains uncured"),
        ("maintain fire insurance", "If the agreement lapses"),
        ("maintain the building", "If the fire insurance lapses"),
        ("obtain fire insurance", "If the fire insurance lapses"),
        ("maintain fire insurance", "If accident insurance lapses"),
    ],
)
@pytest.mark.parametrize("tagged", [True, False])
def test_no_missed_promise_is_inferred_from_a_shared_noun(act, trigger, tagged):
    graph = terms([act], trigger, tagged=tagged)
    assert not describe(graph, "d0").consequences


@pytest.mark.parametrize("tagged", [True, False])
def test_an_ambiguous_notice_cannot_select_the_nearest_one(tagged):
    graph = terms(
        ["notify Orla of damage within a week", "give notice of damage within a day"],
        "If no notice of damage is received",
        tagged=tagged,
    )
    assert not describe(graph, "d0").consequences
    assert not describe(graph, "d1").consequences


@pytest.mark.parametrize(
    "trigger",
    [
        "If no written notice of damage is received by Quinn",
        "If written notice of damage is not received by Quinn",
        "If no written notice of damage is received and the review is complete",
        "If no written notice of damage is received without payment",
    ],
)
@pytest.mark.parametrize("tagged", [True, False])
def test_unresolved_receipt_conditions_do_not_imply_a_failure_to_repair(trigger, tagged):
    graph = terms(["repair damage after written notice"], trigger, tagged=tagged)
    assert not describe(graph, "d0").consequences


@pytest.mark.parametrize("tagged", [True, False])
def test_a_denial_is_not_a_right_to_terminate(tagged):
    graph = terms(
        ["maintain fire insurance"],
        "If the fire insurance lapses",
        tagged=tagged,
        grant="Orla may not terminate this lease",
    )
    assert not describe(graph, "d0").consequences
