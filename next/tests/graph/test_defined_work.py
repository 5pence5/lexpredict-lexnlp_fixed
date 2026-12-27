# SPDX-License-Identifier: MIT
"""A refund for failing to provide a defined service belongs to the performance obligation."""

from dataclasses import replace

import pytest

from lexnext.graph import Term, describe

from .helpers import at
from .test_duty_terms import saved
from .test_graph_links import contract, duty

SERVICE = "Repair Services"
APPOINTMENT = "provide equipment checks and maintenance visits"
PERIOD = "for any period over three weeks during which"
MISSED = f"Pike fails to provide the {SERVICE}"


def jobs(
    *,
    event=MISSED,
    action=APPOINTMENT,
    clause=None,
    period=False,
    release=False,
    split=False,
    modal="shall",
    outcome="must",
    bearer="Pike",
    report="report on the cost of the Repair Services",
):
    label = f'(collectively, the "{SERVICE}")'
    undertaking = f"Pike {modal} {action} {label}"
    reports = f"Pike must {report}"
    terms = "Additional Repairs means replacements of parts"
    charge = "Orla must pay for the Repair Services"
    condition = f"{PERIOD if period else 'If'} {event}"
    result = f"{bearer} {outcome} refund the weekly fee"
    effect = f"{result} {condition}" if period else f"{condition}, {result}"
    facts = contract(
        f"{terms}. {undertaking}. {reports}. {charge}. {effect}.",
        [
            duty(
                "work",
                undertaking,
                "Pike",
                action=clause or (action if split else f"{action} {label}"),
                kind="permission" if modal == "may" else "obligation",
            ),
            duty("report", reports, "Pike", action=report),
            duty("charge", charge, "Orla", action="pay for the Repair Services"),
            duty(
                "refund",
                effect,
                bearer,
                action="refund the weekly fee",
                conditions=[] if release else [condition],
            ),
        ],
    )
    start, end = at(facts.text, label if split else undertaking)
    if split:
        start = at(facts.text, action)[0]
        end -= 1
    defined = Term(
        id="t",
        term=SERVICE,
        start=start,
        end=end,
        uses=tuple(
            at(facts.text, SERVICE, at(facts.text, phrase)[0])
            for phrase in (reports, charge, effect)
        ),
    )
    names = [defined]
    if "Additional Repairs" in condition:
        a, b = at(facts.text, terms)
        names.append(
            Term(
                id="repairs",
                term="Additional Repairs",
                start=a,
                end=b,
                uses=(at(facts.text, "Additional Repairs", at(facts.text, effect)[0]),),
            )
        )
    return saved(replace(facts, terms=tuple(names)))


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize(
    ("event", "period", "release"),
    [
        (MISSED, False, False),
        ("Pike does not provide the Repair Services", False, False),
        (MISSED, True, False),
        (MISSED, True, True),
        (
            "Pike fails to or is unable for any reason to provide the Repair Services or "
            "Additional Repairs called for under this Agreement",
            True,
            True,
        ),
    ],
)
def test_the_refund_preserves_duration_and_names_only_the_promised_work(
    event, period, release, split
):
    graph = jobs(event=event, period=period, release=release, split=split)
    (edge,) = graph.into("refund", "on_breach")
    assert edge.source == "work"
    assert edge.attrs["certain"]
    (answer,) = describe(graph, "work").consequences
    assert answer.stated
    assert answer.why[0].text == f"{PERIOD if period else 'If'} {event}"
    assert answer.why[1].text == SERVICE
    assert answer.why[2].text.startswith("Pike shall provide equipment checks")
    assert not describe(graph, "report").consequences
    assert not describe(graph, "charge").consequences


@pytest.mark.parametrize(
    "changes",
    [
        {"event": "Orla fails to provide the Repair Services"},
        {"event": "Pike provides the Repair Services"},
        {"event": "Pike fails to provide the Repair Services under another agreement"},
        {"event": "Pike fails to provide the Repair Services and the initial training"},
        {"event": "Pike fails to provide a cost estimate for the Repair Services"},
        {"event": "Pike fails to provide the Repair Services except on weekends"},
        {"action": "provide a report on the equipment checks and maintenance visits"},
        {"action": "use reasonable efforts to provide equipment checks"},
        {
            "action": "provide a receipt and separately offer maintenance visits",
            "clause": "provide a receipt",
        },
        {"action": "value the equipment checks"},
        {"modal": "may"},
        {"outcome": "must not"},
        {"bearer": "Orla"},
    ],
)
def test_a_mention_does_not_establish_the_refund_condition(changes):
    graph = jobs(**changes)
    assert not graph.into("refund", "on_breach")
    for key in ("report", "charge", "work"):
        assert not any(c.stated for c in describe(graph, key).consequences)


def test_a_default_on_a_report_about_the_work_requires_a_separate_reporting_duty():
    report = "provide a cost estimate for the Repair Services"
    graph = jobs(event=f"Pike fails to {report}", report=report)
    (edge,) = graph.into("refund", "on_breach")
    assert edge.source == "report"
    assert edge.attrs["certain"]
    assert not describe(graph, "work").consequences
