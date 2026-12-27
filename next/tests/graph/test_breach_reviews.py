# SPDX-License-Identifier: MIT
"""The evidence a reviewer considers and the performance being reviewed can differ."""

import pytest

from lexnext.graph import describe

from .test_duty_terms import saved
from .test_graph_links import contract, duty

INSPECT = "inspect the pumps"
REPORT = "submit the pump report"
REVIEW = "If after considering the report under clause 3, Orla is not satisfied that"
ACT = "Pike has inspected the pumps"
CITE = "as required by clause 2"


def decision(
    *,
    act=ACT,
    reviewer=REVIEW,
    citation=CITE,
    target="c2",
    extra="",
    kind="obligation",
    limit=False,
):
    modal = {"obligation": "must", "right": "may", "prohibition": "must not"}[kind]
    promise = f"Pike {modal} {INSPECT}"
    report = f"Pike must {REPORT}"
    first = f"2 {promise}." + (f" {extra}." if extra else "")
    second = f"3 {report}."
    trigger = f"{reviewer} {act} {citation}".strip()
    action = "charge a penalty" if limit else "provide reasons"
    effect = f"{trigger}, Orla shall {'not ' if limit else ''}{action}"
    third = f"4 {effect}."
    items = [
        duty("check", promise, "Pike", kind=kind, action=INSPECT),
        duty("report", report, "Pike", action=REPORT),
        duty(
            "decision",
            effect,
            "Orla",
            kind="prohibition" if limit else "obligation",
            action=action,
            conditions=[trigger],
        ),
    ]
    if extra:
        items.append(duty("another", extra, extra.split()[0], action=INSPECT))
    refs = [("clause 3", "c3")] if "clause 3" in reviewer else []
    if "clause 2" in citation and target:
        refs.append(("clause 2", target))
    return saved(
        contract(
            f"{first} {second} {third}",
            items,
            clauses=[("2", first), ("3", second), ("4", third)],
            refs=refs,
        )
    )


@pytest.mark.parametrize(
    "citation",
    [CITE, "in accordance with clause 2", "under clause 2", "pursuant to clause 2"],
)
def test_assessment_concerns_the_cited_act_not_the_report_or_reviewer(citation):
    graph = decision(citation=citation, extra="Orla must inspect the pumps")
    (edge,) = graph.into("decision", "on_breach")
    assert edge.source == "check"
    assert edge.attrs["certain"]
    assert [graph.quote(s) for s in edge.evidence] == [
        f"{REVIEW} {ACT} {citation}",
        "clause 2",
        INSPECT,
    ]
    (answer,) = describe(graph, "check").consequences
    assert not answer.stated


def test_a_repeated_action_without_a_citation_is_only_a_suggestion():
    graph = decision(reviewer="If Orla is still not satisfied that", citation="")
    (edge,) = graph.into("decision", "on_breach")
    assert edge.source == "check"
    assert not edge.attrs["certain"]
    assert not any(c.stated for c in describe(graph, "check").consequences)


@pytest.mark.parametrize(
    "changes",
    [
        {"act": "Pike has inspected the turbines"},
        {"act": "Pike has bought the pumps"},
        {"act": "Orla has inspected the pumps"},
        {"act": "a contractor has inspected the pumps"},
        {"act": "Pike has not inspected the pumps"},
        {"act": "Pike has inspected 12 pumps"},
        {"act": "Pike has inspected the pumps or installed the controls"},
        {"act": "Pike has inspected the pumps", "citation": "under another contract"},
        {"kind": "right"},
        {"limit": True},
        {"kind": "prohibition"},
        {"extra": "Pike must inspect the pumps each month"},
        {"target": None},
        {"target": "c3"},
    ],
)
def test_assessment_does_not_identify_a_unique_performance(changes):
    graph = decision(**changes)
    assert not graph.into("decision", "on_breach")
    assert not any(c.stated for c in describe(graph, "check").consequences)


def finding(subject):
    promise = "Pike shall inspect the pumps"
    condition = "If Orla is not satisfied that Pike has inspected the pumps"
    referral = f"{condition}, the issue shall be referred to an engineer"
    result = f"If the engineer determines that {subject} under clause 4"
    remedy = f"{result}, Orla may suspend operations"
    return saved(
        contract(
            f"1 {promise}. 4 {referral}. 5 {remedy}.",
            [
                duty("pumps", promise, "Pike", action=INSPECT),
                duty(
                    "refer",
                    referral,
                    "the issue",
                    action="be referred to an engineer",
                    conditions=[condition],
                ),
                duty(
                    "stop",
                    remedy,
                    "Orla",
                    kind="permission",
                    action="suspend operations",
                    conditions=[result],
                ),
            ],
            clauses=[("1", promise), ("4", referral), ("5", remedy)],
            refs=[("clause 4", "c4")],
        )
    )


def test_referral_is_evidence_for_a_follow_up_decision_about_the_same_actor_and_act():
    graph = finding("Pike has not inspected the pumps")
    (edge,) = graph.into("stop", "on_breach")
    assert edge.source == "pumps"
    assert not edge.attrs["certain"]
    assert [graph.quote(s) for s in edge.evidence][1:] == [
        "clause 4",
        "be referred to an engineer",
        "If Orla is not satisfied that Pike has inspected the pumps",
        INSPECT,
    ]
    assert not any(c.stated for c in describe(graph, "refer").consequences)


@pytest.mark.parametrize(
    "different",
    [
        "Orla has not inspected the pumps",
        "Pike has not inspected the tanks",
        "Pike has not repaired the pumps",
    ],
)
def test_referral_does_not_establish_a_different_failure(different):
    graph = finding(different)
    assert not graph.into("stop", "on_breach")
    assert not any(c.stated for c in describe(graph, "pumps").consequences)
    assert not any(c.stated for c in describe(graph, "refer").consequences)


@pytest.mark.parametrize(
    "subject", ["the issue has not been referred", "Pike has not referred the issue"]
)
def test_a_failure_to_refer_is_still_a_failure_of_the_procedure(subject):
    graph = finding(subject)
    (edge,) = graph.into("stop", "on_breach")
    assert edge.source == "refer"
    assert edge.attrs["certain"]
