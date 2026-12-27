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


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("tagged", [True, False])
@pytest.mark.parametrize(
    ("trigger", "expected"),
    [
        ("If Pike fails to deliver 40 lamps by 1 June 2028", "first"),
        ("If Pike fails to deliver 60 lamps by June 15, 2028", "second"),
        ("If 40 lamps are not delivered by 2028-06-01", "first"),
        ("If the lamps are not delivered before 16 June 2028", "second"),
        ("For each day of delay in delivering 60 lamps", "second"),
        ("If Pike fails to deliver 40 lamps on time", "first"),
        ("If Pike fails to deliver 60 lamps by 1 June 2028", None),
        ("If Pike fails to deliver 80 lamps", None),
        ("If Pike fails to deliver the lamps by 1 June 2027", None),
        ("If Pike fails to deliver 40 lamps by 01/06/2028", None),
        ("If Pike fails to deliver 40 lamps by 31 June 2028", None),
        ("If Orla fails to deliver 40 lamps by 1 June 2028", None),
        ("If the lamps are delivered late", None),
    ],
)
def test_a_charge_identifies_one_batch_by_all_the_details_given(trigger, expected, tagged, split):
    items = []
    for name, count, day in [("first", 40, 1), ("second", 60, 15)]:
        act = f"deliver {count} lamps"
        deadline = f"by {day} June 2028"
        clause = f"Pike shall {act} {deadline}"
        items.append(
            duty(
                name,
                clause,
                "Pike",
                action=act if split else f"{act} {deadline}",
                timing=[deadline] if split else [],
            )
        )
    charge = f"{trigger}, Pike shall pay Orla £80 as liquidated damages"
    text = ". ".join([*(item[1] for item in items), charge]) + "."
    if tagged:
        items.append(duty("charge", charge, "Pike", kind="obligation", conditions=[trigger]))
    graph = saved(contract(text, items))
    for name in ("first", "second"):
        hits = describe(graph, name).consequences
        if name != expected:
            assert not hits
        else:
            (hit,) = hits
            assert not hit.stated
            assert trigger in {q.text for q in hit.why}
    if tagged:
        assert {e.source for e in graph.into("charge", "on_breach")} == (
            {expected} if expected else set()
        )
