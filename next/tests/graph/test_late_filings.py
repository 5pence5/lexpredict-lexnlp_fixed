# SPDX-License-Identifier: MIT
"""Late forms and reports require a matching document and a time requirement."""

from dataclasses import replace

import pytest

from lexnext.graph import describe

from .helpers import at
from .test_duty_terms import saved
from .test_graph_links import contract, duty

REPORT = "provide monthly reports identifying the work completed according to Exhibit F"
FAULT = "Failure to submit the required reports in a timely fashion"
LOSS = "suspension or termination of the lease"
BAR = "ineligibility for future leases"
DEADLINE = "no later than the date provided in the Contract"
LATE = "Failure to submit a claim form, on time"
DENIAL = "non-payment of grant"


def reporting(*, action=REPORT, fault=FAULT, result=LOSS, gap=". ", prefix="", long=False):
    promise = f"Pike shall {action}"
    first = f"{fault} may result in {result}"
    second = f"{first} or may result in {BAR}"
    facts = contract(
        f"{promise}{gap}{prefix}{second}.",
        [
            duty("file", promise, "Pike", action=action),
            duty("end", first, None, kind="right", action=result, conditions=[fault]),
            duty("bar", second, None, kind="right", action=BAR, conditions=[fault]),
        ],
    )
    if long:
        file, end, bar = facts.norms
        file = replace(file, end=end.end, action=(file.action[0], end.end))
        return replace(facts, norms=(file, end, bar))
    return facts


@pytest.mark.parametrize(
    ("gap", "long"),
    [(". ", False), (" ", False), (" ", True)],
)
def test_separate_outcomes_keep_the_same_failure_without_absorbing_it_into_the_report(gap, long):
    facts = reporting(gap=gap, long=long)
    graph = saved(facts)
    edges = graph.out("file", "on_breach")
    assert {e.target for e in edges} == {"end", "bar"}
    for edge in edges:
        assert edge.rule == "late_filing"
        assert edge.attrs == {"scope": "duty", "certain": True}
        assert [graph.quote(s) for s in edge.evidence] == [FAULT, "provide monthly reports"]
        assert edge.evidence[0].start == facts.text.index(FAULT)
        assert edge.evidence[1].start == facts.text.index(REPORT)


@pytest.mark.parametrize(
    "change",
    [
        {"action": "provide reports"},
        {"action": "review monthly reports"},
        {"action": "provide monthly invoices"},
        {"action": "report compliance with the monthly deadline"},
        {"gap": ". The office closes at noon. "},
        {"prefix": "Unless the parties waive this term, "},
        {"result": "no suspension or termination of the lease"},
        {"result": LOSS + " unless otherwise agreed"},
        {"fault": "Failure to review the required reports on time"},
    ],
)
def test_a_coincidental_topic_or_incomplete_grant_is_insufficient(change):
    graph = saved(reporting(**change))
    assert not any(e.rule == "late_filing" for e in graph.out("file", "on_breach"))


def claims(*, deadline=DEADLINE, duplicate=False, kind="exemption"):
    submission = f"The claim must be submitted {deadline}"
    first = f"1 {submission}."
    charge = f"{LATE} will result in {DENIAL}"
    last = f"3 {charge}."
    evidence = "The receipts must be submitted to support the claim"
    untimed = "Claims must be submitted using the online form"
    second = f"2 {evidence}. {untimed}."
    norms = [
        duty("claim", submission, None, action="be submitted"),
        duty("proof", evidence, None, action="be submitted"),
        duty("site", untimed, None, action="be submitted using the online form"),
        duty("loss", charge, None, kind=kind, action=DENIAL if kind == "exemption" else charge),
    ]
    if duplicate:
        action = f"file a claim {DEADLINE}"
        other = f"Orla must {action}"
        second += f" {other}."
        norms.append(duty("second", other, "Orla", action=action))
    return contract(
        f"{first} {second} {last}", norms, clauses=[("1", first), ("2", second), ("3", last)]
    )


@pytest.mark.parametrize("kind", ["exemption", "obligation"])
def test_a_contract_wide_deadline_identifies_the_claim_not_its_enclosures(kind):
    facts = claims(kind=kind)
    graph = saved(facts)
    (edge,) = graph.into("loss", "on_breach")
    assert edge.source == "claim"
    assert edge.rule == "late_filing"
    assert [(s.start, s.end) for s in edge.evidence] == [
        at(facts.text, LATE),
        at(facts.text, f"The claim must be submitted {DEADLINE}"),
    ]
    assert not any(c.stated for c in describe(graph, "claim").consequences)


@pytest.mark.parametrize("change", [{"duplicate": True}, {"deadline": "within seven days"}])
def test_an_unnamed_form_cannot_choose_between_deadlines_or_adopt_a_remote_local_one(change):
    assert not saved(claims(**change)).into("loss", "on_breach")
