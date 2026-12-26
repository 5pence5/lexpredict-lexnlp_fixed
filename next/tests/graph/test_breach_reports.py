# SPDX-License-Identifier: MIT
"""Reports about a breach and actual failures to report have different scopes."""

import pytest

from lexnext.graph import build_graph, describe

from .test_any_breach import garden
from .test_duty_terms import saved
from .test_graph_links import duty

REPORT = "report any breach of this Agreement"
TELL = "notify Orla of any breach of this Agreement"
NOTICE = "give Orla written notice of any breach of this Agreement"


@pytest.mark.parametrize(
    "text",
    [
        "Pike must report any breach of this Agreement",
        "Pike is responsible for reporting any data breaches to the security officer",
        "Reporting any breach within the organisation to its officers",
        "Any breach under relevant data protection legislation will be reported within 72 hours",
        "Any breach of this Agreement must be reported to Orla",
        "Any reportable breaches to the authorities",
        "Pike may provide Orla with written notice of the existence of an alleged material breach",
        "Pike shall submit a report of any breach of this Agreement",
    ],
)
def test_reporting_an_incident_is_a_duty_in_its_own_right(text):
    facts = garden(text, duty("notify", text, "Pike" if "Pike" in text else None))
    graph = saved(facts)
    assert not graph.into("notify", "on_breach")
    assert not graph.node("notify").attrs.get("unlinked")
    for source in ("mow", "pay"):
        assert not any(c.stated for c in describe(graph, source).consequences)


def notified(event, *, action=REPORT, holder="Pike", tagged=True, judge=None):
    responsibility = f"Pike shall {action}"
    grant = f"{event}, {holder} may recover damages"
    norms = [duty("report", responsibility, "Pike", action=action)]
    if tagged:
        norms.append(
            duty(
                "recover",
                grant,
                holder,
                kind="right",
                action="recover damages",
                conditions=[event],
            )
        )
    facts = garden(f"{responsibility}. {grant}", *norms)
    return build_graph(facts, judge=judge) if judge else saved(facts)


@pytest.mark.parametrize(
    "event",
    [
        "If Pike reports any breach of this Agreement",
        "If Pike reports to Orla any breach of this Agreement",
        "If Pike notifies Orla of a material breach",
        "If Pike is notified of any breach of this Agreement",
        "If Pike receives notice of a material breach",
        "If Pike reports a suspected breach of this Agreement by Orla",
        "If Pike notifies Orla of an alleged material breach by Orla",
        "If Pike reports a breach of this Agreement by a subcontractor of Orla",
        "If Pike commits any data breach",
        "Upon any security breach by Pike",
        "Following any reportable breach by either party",
    ],
)
def test_the_reporter_or_victim_is_not_the_defaulter(event):
    calls = []
    graph = notified(event, judge=lambda *args: calls.append(args) or [])
    assert not calls
    assert not list(graph.edges("on_breach"))
    for source in ("mow", "pay", "report"):
        assert not any(c.stated for c in describe(graph, source).consequences)


@pytest.mark.parametrize("tagged", [True, False])
@pytest.mark.parametrize(
    "event",
    [
        "If Pike receives notice of any breach of this Agreement by Orla",
        "If Pike reports a material breach by Orla",
        "If Pike reports that Orla has breached this Agreement",
    ],
)
def test_the_party_explicitly_in_breach_can_differ_from_the_reporter(event, tagged):
    graph = notified(event, tagged=tagged)
    if tagged:
        (edge,) = graph.into("recover", "on_breach")
        assert edge.source == "pay"
        assert edge.attrs == {"certain": True, "scope": "agreement"}
        assert graph.quote(edge.evidence[0]) == event
        assert edge.evidence[0].start == graph.documents["d"].index(event)
    for source in ("mow", "report"):
        assert not any(c.stated for c in describe(graph, source).consequences)
    (claim,) = describe(graph, "pay").consequences
    assert claim.scope == "agreement"
    assert claim.stated
    assert event in claim.quote.text
    if tagged:
        refused = describe(graph, "pay", confirm=lambda _: False)
        assert not any(c.stated for c in refused.consequences)


@pytest.mark.parametrize(
    ("action", "event"),
    [
        (REPORT, f"If Pike fails to {REPORT}"),
        (REPORT, "If Pike has not reported any breach of this Agreement"),
        (TELL, f"If Pike fails to {TELL}"),
        (NOTICE, f"If Pike fails to {NOTICE}"),
        (NOTICE, "If Pike gives Orla late written notice of any breach of this Agreement"),
        ("report any data breaches", "If Pike fails to report any data breaches"),
        (
            "submit a report of any breach of this Agreement",
            "If Pike fails to submit a report of any breach of this Agreement",
        ),
    ],
)
def test_a_missed_reporting_duty_reaches_only_the_report(action, event):
    graph = notified(event, action=action, holder="Orla")
    (edge,) = graph.into("recover", "on_breach")
    assert edge.source == "report"
    assert edge.attrs == {"certain": True, "scope": "duty"}
    assert graph.quote(edge.evidence[0]) == event
    for source in ("mow", "pay"):
        assert not any(c.stated for c in describe(graph, source).consequences)


def test_reporting_duty_remains_covered_by_a_real_blanket_remedy():
    graph = notified("If Pike breaches this Agreement", holder="Orla")
    assert {e.source for e in graph.into("recover", "on_breach")} == {"mow", "report"}
    for source in ("mow", "report"):
        assert any(c.stated for c in describe(graph, source).consequences)
