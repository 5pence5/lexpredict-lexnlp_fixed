# SPDX-License-Identifier: MIT
"""Delay charges link to performance, not incidental references to a product."""

import pytest

from lexnext.graph import describe

from .test_duty_terms import saved
from .test_graph_links import contract, duty


def order(trigger, *, action="deliver the lamps", grant=None, actor="Pike", mode="tagged"):
    jobs = [
        duty("job", f"Pike must {action} by 5 June", "Pike", action=action),
        duty(
            "other",
            "Pike must deliver a manual for the lamps",
            "Pike",
            action="deliver a manual for the lamps",
        ),
        duty(
            "inspect",
            "Orla must inspect the lamps on delivery",
            "Orla",
            action="inspect the lamps on delivery",
        ),
    ]
    award = grant or "Pike must pay Orla £80 in liquidated damages"
    result = f"{trigger}, {award}"
    text = ". ".join([*(item[1] for item in jobs), result]) + "."
    if mode != "absent":
        jobs.append(
            duty(
                "award",
                result,
                actor,
                kind="right" if " may " in award else "obligation",
                conditions=[trigger] if mode == "tagged" else [],
            )
        )
    return saved(contract(text, jobs))


@pytest.mark.parametrize("mode", ["tagged", "unsplit", "absent"])
@pytest.mark.parametrize(
    ("action", "event"),
    [
        ("deliver the lamps", "For each day of delay in delivering the lamps"),
        ("deliver the lamps", "For every working day of delay in delivery of the lamps"),
        ("return the keys", "For each week of delay in returning the keys"),
        ("submit the accounts", "For each day of delay in submitting the accounts"),
        ("supply the batteries", "For each hour of delay in supplying the batteries"),
        ("ship the kits", "In the event of late shipment of the kits"),
        ("deliver the lamps", "If delivery of the lamps is delayed"),
        ("deliver the lamps", "For every day that delivery of the lamps is late"),
        ("deliver the lamps", "If the lamps are delivered late"),
        ("deliver the lamps", "If the lamps are not delivered by the deadline"),
    ],
)
def test_a_rate_per_day_of_delay_keeps_the_full_trigger(action, event, mode):
    graph = order(event, action=action, mode=mode)
    (result,) = describe(graph, "job").consequences
    assert not result.stated
    assert event in {q.text for q in result.why}
    assert not describe(graph, "other").consequences
    assert not describe(graph, "inspect").consequences
    if mode != "absent":
        (link,) = graph.into("award", "on_breach")
        assert (link.source, link.rule, link.attrs["certain"]) == ("job", "delay_charge", False)


@pytest.mark.parametrize(
    ("award", "actor"),
    [
        ("liquidated damages of £80 shall be payable to Orla", None),
        ("Orla may deduct £80 in liquidated damages", "Orla"),
    ],
)
def test_the_claimant_is_distinct_from_the_party_performing_the_work(award, actor):
    graph = order("For each day of delay in delivering the lamps", grant=award, actor=actor)
    (link,) = graph.into("award", "on_breach")
    assert (link.source, link.rule, link.attrs["certain"]) == ("job", "delay_award", False)
    assert not describe(graph, "inspect").consequences


@pytest.mark.parametrize(
    ("action", "award", "actor"),
    [
        ("return the lamps", "Pike must pay Orla £80", "Pike"),
        ("deliver the cases for the lamps", "Pike shall pay £80", "Pike"),
        ("deliver the lamps", "Orla must pay Pike £80", "Orla"),
        ("deliver the lamps", "Pike shall not pay any liquidated damages", "Pike"),
        ("deliver the lamps", "no liquidated damages shall be payable", None),
        ("deliver the lamps", "liquidated damages shall not exceed £80", None),
    ],
)
def test_a_similar_object_a_different_debtor_a_denial_or_a_cap_is_not_a_charge(
    action, award, actor
):
    graph = order("If delivery of the lamps is delayed", action=action, grant=award, actor=actor)
    assert not list(graph.edges("on_breach"))
    for name in ("job", "other", "inspect"):
        assert not describe(graph, name).consequences
