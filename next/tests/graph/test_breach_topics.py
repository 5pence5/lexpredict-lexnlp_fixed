# SPDX-License-Identifier: MIT
"""Sharing both the actor and the subject does not identify the failed act."""

import pytest

from lexnext.graph import describe

from .test_duty_terms import saved
from .test_graph_links import contract, duty

NOTICE = "provide Orla with a Notice of Default"
APPROVE = "approve the plan"
CONFIRM = "confirm in writing that the plan is complete"
REPORT = "report a problem with the equipment"
SEND = "transmit the proposed amendment"
ACCEPT = "accept the proposed amendment"


def claimed(act, event):
    obligation = f"Pike shall {act}"
    remedy = f"{event}, Orla may terminate the lease"
    return saved(
        contract(
            f"{obligation}. {remedy}.",
            [
                duty("act", obligation, "Pike", action=act),
                duty(
                    "end",
                    remedy,
                    "Orla",
                    kind="right",
                    action="terminate the lease",
                    conditions=[event],
                ),
            ],
        )
    )


@pytest.mark.parametrize(
    ("act", "event"),
    [
        (NOTICE, "If Pike has provided Orla with a Notice of Default"),
        (NOTICE, "If Pike gives Orla two Notices of Default"),
        ("notify Orla of a violation", "If Pike notifies Orla of a purported violation"),
        (CONFIRM, "If Pike is not satisfied that the plan is complete"),
        (CONFIRM, "If Pike confirms in writing that the plan is not complete"),
        (APPROVE, "If Pike confirms the plan is not approved"),
        (APPROVE, "If the amended plan is not approved by Pike"),
        (APPROVE, "If the revised plan is not approved by Pike"),
        (APPROVE, "If Pike does not approve the resubmitted plan"),
        (SEND, "If Pike does not accept the proposed amendment"),
        (REPORT, "If the problem reported by Pike is not due to the equipment"),
        (REPORT, "If the problem reported by Pike was not caused by the equipment"),
        ("issue a refund of the overpayment", "Where the overpayment is due to a Default of Pike"),
        ("consider a proposal", "In the event the Act is repealed, or if Pike is otherwise"),
    ],
)
def test_a_report_a_discretionary_decision_and_a_different_outcome_need_review(act, event):
    graph = claimed(act, event)
    assert not any(e.attrs["certain"] for e in graph.into("end", "on_breach"))
    assert not any(c.stated for c in describe(graph, "act").consequences)


@pytest.mark.parametrize(
    ("act", "event"),
    [
        (NOTICE, "If Pike fails to provide Orla with a Notice of Default"),
        (NOTICE, "If Pike has not provided Orla with a Notice of Default"),
        (NOTICE, "If Pike fails to promptly provide Orla with a Notice of Default"),
        (NOTICE, "If Pike hasn't yet provided Orla with a Notice of Default"),
        (NOTICE, "If Pike gives Orla a late Notice of Default"),
        (NOTICE, "If Pike provides Orla with a defective Notice of Default"),
        ("notify Orla of a violation", "If Pike has not notified Orla of a violation"),
        (CONFIRM, "If Pike fails to confirm in writing that the plan is complete"),
        (APPROVE, "If Pike does not approve the plan"),
        (APPROVE, "If the plan is not approved by Pike"),
        ("approve the revised plan", "If the revised plan is not approved by Pike"),
        (ACCEPT, "If Pike does not accept the proposed amendment"),
        (SEND, "If Pike does not transmit the proposed amendment"),
        (REPORT, "If Pike does not report a problem with the equipment"),
        ("file a report", "If Pike fails to file a report"),
        ("deliver the monthly reports", "If Pike fails to deliver the monthly reports"),
        ("issue a refund of the overpayment", "If Pike fails to issue a refund of the overpayment"),
    ],
)
def test_an_explicit_failure_of_that_same_act_remains_direct(act, event):
    graph = claimed(act, event)
    (edge,) = graph.into("end", "on_breach")
    assert edge.attrs["certain"]
    assert [graph.quote(s) for s in edge.evidence] == [event]
    assert edge.source == "act"


@pytest.mark.parametrize(
    "event",
    [
        "If Pike inspects a broken door",
        "If Pike finds a broken door",
        "If Pike observes broken doors",
        "If Pike uses the broken door",
    ],
)
def test_a_broken_item_does_not_indicate_failure_to_inspect(event):
    assert not claimed("inspect the broken door", event).into("end", "on_breach")


@pytest.mark.parametrize(
    "event",
    [
        "If Pike fails to inspect the broken door",
        "If Pike has broken the agreement",
    ],
)
def test_damage_wording_preserves_a_separate_failure_and_its_quote(event):
    graph = claimed("inspect the broken door", event)
    (edge,) = graph.into("end", "on_breach")
    assert edge.attrs["certain"]
    assert graph.quote(edge.evidence[0]) == event


def test_issuing_a_prohibited_notice_can_itself_be_a_breach():
    ban = f"Pike shall not {NOTICE}"
    event = "If Pike has provided Orla with a Notice of Default"
    result = f"{event}, Orla may terminate the lease"
    facts = contract(
        f"{ban}. {result}.",
        [
            duty("ban", ban, "Pike", kind="prohibition", action=NOTICE),
            duty("end", result, "Orla", kind="right", conditions=[event]),
        ],
    )
    (edge,) = saved(facts).into("end", "on_breach")
    assert edge.source == "ban"
    assert edge.attrs["certain"]


@pytest.mark.parametrize(
    ("promised", "nearby", "event"),
    [
        ("inspect the pipes", "test the pipes after inspection", "If the pipes are not inspected"),
        ("test the pipes", "inspect the pipes before testing", "If the pipes have not been tested"),
        (
            "review the records",
            "audit the records after review",
            "If Pike fails to review the records",
        ),
    ],
)
@pytest.mark.parametrize("tagged", [True, False])
def test_the_named_act_takes_precedence_over_another_that_mentions_it(
    promised, nearby, event, tagged
):
    result = f"{event}, Orla may terminate the lease"
    jobs = [
        duty("job", f"Pike shall {promised}", "Pike", action=promised),
        duty("other", f"Pike must {nearby}", "Pike", action=nearby),
    ]
    text = f"{jobs[0][1]}. {jobs[1][1]}. {result}."
    if tagged:
        jobs.append(duty("end", result, "Orla", kind="right", conditions=[event]))
    graph = saved(contract(text, jobs))
    assert any(c.stated for c in describe(graph, "job").consequences)
    assert not describe(graph, "other").consequences
    if tagged:
        (link,) = graph.into("end", "on_breach")
        assert link.source == "job"


def test_giving_notice_of_a_defect_is_distinct_from_curing_it():
    repair = "Pike shall cure any defect within ten days after written notice"
    notify = "Orla shall give written notice of any defect"
    event = "if the defect is not cured within ten days after written notice"
    result = f"Orla may terminate the lease {event}"
    graph = saved(
        contract(
            f"{repair}. {notify}. {result}.",
            [
                duty("repair", repair, "Pike"),
                duty("notify", notify, "Orla"),
                duty("end", result, "Orla", kind="right", conditions=[event]),
            ],
        )
    )
    (link,) = graph.into("end", "on_breach")
    assert link.source == "repair"
    assert [graph.quote(s) for s in link.evidence] == [event, repair]
    assert not link.attrs["certain"]
    assert not describe(graph, "notify").consequences
