# SPDX-License-Identifier: MIT
"""An invoice may have several duties and options attached to it."""

import pytest

from lexnext.graph import breach_reports, describe

from .test_duty_terms import saved
from .test_graph_links import contract, duty


def invoice(omission, command="", *, tagged=True):
    payment = "pay Orla the invoice"
    activity = "alter the invoice"
    option = "dispute the invoice"
    event = f"If Pike {omission}"
    result = f"{event}, Orla may refuse the shipment"
    norms = [
        duty("pay", f"Pike shall {payment}", "Pike", action=payment),
        duty("ban", f"Pike must not {activity}", "Pike", kind="prohibition", action=activity),
        duty("option", f"Pike may {option}", "Pike", kind="permission", action=option),
        duty("other", "Orla must approve the invoice", "Orla", action="approve the invoice"),
    ]
    if command:
        norms.append(duty("act", f"Pike must {command}", "Pike", action=command))
    text = ". ".join([*(n[1] for n in norms), result]) + "."
    if tagged:
        norms.append(duty("stop", result, "Orla", kind="permission", conditions=[event]))
    return saved(contract(text, norms))


@pytest.mark.parametrize("tagged", [False, True])
@pytest.mark.parametrize(
    "omission",
    [
        "fails to issue the invoice",
        "fails to approve the invoice",
        "fails to send the invoice to Orla",
        "fails to submit the invoice",
        "does not dispute the invoice",
        "does not check the invoice",
        "does not record the invoice",
        "fails to return the invoice",
        "fails to file the invoice",
        "fails to reject the invoice",
        "fails to alter the invoice",
        "has not sent the invoice",
        "has not yet filed the invoice",
        "has not submitted the invoice",
        "has not verified the invoice",
        "has not delivered the invoice",
        "has not retained the invoice",
    ],
)
def test_an_omitted_step_is_not_a_payment_default_or_a_breach_of_the_ban(omission, tagged):
    graph = invoice(omission, tagged=tagged)
    assert not list(graph.edges("on_breach"))
    for name in ("pay", "ban", "option", "other"):
        assert not describe(graph, name).consequences


@pytest.mark.parametrize(
    ("omission", "command"),
    [
        ("fails to approve the invoice", "approve the invoice"),
        ("fails to submit the invoice", "submit the invoice"),
        ("does not send the invoice to Orla", "send the invoice to Orla"),
        ("does not check the invoice", "check the invoice"),
        ("fails to file the invoice", "file the invoice"),
        ("fails to contest the invoice", "dispute the invoice"),
        ("has not verified the invoice", "review the invoice"),
        ("has not yet filed the invoice", "file the invoice"),
        ("has not submitted the invoice", "submit the invoice"),
    ],
)
def test_the_same_actor_is_bound_to_perform_the_missed_step(omission, command):
    graph = invoice(omission, command)
    (edge,) = graph.into("stop", "on_breach")
    assert edge.source == "act"
    assert graph.quote(edge.evidence[0]) == f"If Pike {omission}"


def test_the_payment_obligation_still_carries_its_own_remedy():
    graph = invoice("fails to pay Orla the invoice", "approve the invoice")
    (edge,) = graph.into("stop", "on_breach")
    assert edge.source == "pay"


@pytest.mark.parametrize("tagged", [False, True])
@pytest.mark.parametrize(
    "report",
    [
        "reports that Orla has failed to approve the invoice",
        "claims that Orla failed to pay the invoice",
        "states that Orla has not approved the invoice",
        "alleges that Orla did not pay the invoice",
        "has stated that Orla failed to approve the invoice",
        "notified Orla that Pike failed to pay the invoice",
        "claims that \u201cOrla failed to approve the invoice\u201d",
        'states "Orla has not approved the invoice"',
        "reports that Orla refused to settle the invoice",
        "reports Orla failed to deliver the invoice",
        "claims that Orla has not filed the invoice",
    ],
)
def test_a_report_is_the_trigger_even_if_both_parties_handle_the_invoice(report, tagged):
    graph = invoice(report, "approve the invoice", tagged=tagged)
    assert not list(graph.edges("on_breach"))
    for name in ("pay", "act", "other"):
        assert not describe(graph, name).consequences


@pytest.mark.parametrize(
    "event",
    [
        "reports a delay and fails to pay the invoice",
        "states that rates changed and fails to pay the invoice",
    ],
)
def test_a_report_does_not_hide_the_reporters_own_default(event):
    graph = invoice(event, "approve the invoice")
    (edge,) = graph.into("stop", "on_breach")
    assert edge.source == "pay"


def test_failing_to_report_the_incident_is_a_distinct_omission():
    action = "report that Orla failed to approve the invoice"
    graph = invoice("fails to " + action, action)
    (edge,) = graph.into("stop", "on_breach")
    assert edge.source == "act"
    assert not describe(graph, "other").consequences


@pytest.mark.parametrize("link", ["from", "by", "to"])
def test_the_reports_themselves_may_fail_to_record_the_invoice(link):
    text = f"If monthly reports {link} Pike fail to record the invoice"
    start = text.index("fail")
    assert not breach_reports.reported_invoice(text, (0, len(text)), (start, len(text)))
