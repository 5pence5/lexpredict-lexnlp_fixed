# SPDX-License-Identifier: MIT
"""A decision on an application may depend on a named document reaching its recipient."""

from dataclasses import replace

import pytest

from lexnext.graph import describe

from .helpers import at
from .test_duty_terms import saved
from .test_graph_links import contract, duty

SEND = "send Orla a Site Inspection Report"
FAILURE = "Pike fails to submit a Site Inspection Report"
DECISION = "grant an application"
SECOND = "the request is incomplete"
EXCEPTION = "unless the omission is minor"


def application(
    *,
    promise=SEND,
    missing=FAILURE,
    action=DECISION,
    modal="will not",
    owner="Pike",
    other="submit an Expense Report to Orla",
    detached=False,
    first=False,
    exception=False,
    clipped=False,
):
    decision = f"Orla {modal} {action}"
    condition = f"If {missing}" if first else f"where {missing}"
    outcome = f"{condition}, {decision}" if first else f"{decision} {condition}"
    quote = outcome
    conditions = [condition]
    if detached:
        quote = f"{decision} where"
        outcome = f"{quote}:\n(a) {missing}; or\n(b) {SECOND}"
        conditions = [missing, SECOND]
    if exception:
        outcome += f", {EXCEPTION}"
        if not detached:
            quote = outcome
    if clipped:
        quote = f"{outcome} ("
        outcome += " (an electronic copy is acceptable)"
    filing = f"{owner} shall {promise}"
    expenses = f"Pike must {other}"
    review = "Pike must review the Site Inspection Report"
    kind = "prohibition" if "not" in modal else "permission"
    facts = contract(
        f"{filing}. {expenses}. {review}. {outcome}.",
        [
            duty("send", filing, owner, action=promise),
            duty("other", expenses, "Pike", action=other),
            duty("review", review, "Pike", action="review the Site Inspection Report"),
            duty(
                "decision",
                quote,
                "Orla",
                kind="exemption" if detached else kind,
                action=action,
                conditions=conditions,
                exceptions=[EXCEPTION] if exception else [],
            ),
        ],
    )
    if first:
        holder = at(facts.text, "Orla", at(facts.text, decision)[0])
        facts = replace(
            facts,
            norms=(*facts.norms[:-1], replace(facts.norms[-1], bearer=holder)),
        )
    return saved(facts)


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"first": True},
        {"action": "reject the request", "modal": "may"},
        {"missing": "Pike does not provide a Site Inspection Report"},
        {"missing": "Pike has failed to deliver the Site Inspection Report to Orla"},
        {"promise": "provide Orla with the Site Inspection Report"},
        {"promise": "file a Site Inspection Report with Orla"},
        {"promise": "submit to Orla a Site Inspection Report detailing the inspection"},
        {"promise": "deliver a Site Inspection Report to Orla"},
        {"promise": SEND + " by Friday", "missing": FAILURE + " by Friday"},
    ],
)
def test_the_filer_is_bound_to_send_the_named_report_to_the_decision_maker(changes):
    graph = application(**changes)
    (edge,) = graph.into("decision", "on_breach")
    assert edge.source == "send"
    assert edge.attrs == {"scope": "duty", "certain": True}
    (answer,) = describe(graph, "send").consequences
    assert answer.stated
    assert answer.why[0].text in answer.quote.text
    assert answer.why[1].text == f"Pike shall {changes.get('promise', SEND)}"
    for key in ("other", "review"):
        assert not describe(graph, key).consequences


@pytest.mark.parametrize("changes", [{"detached": True, "exception": True}, {"clipped": True}])
def test_a_detached_or_clipped_list_item_needs_the_evidence_beside_the_decision(changes):
    graph = application(**changes)
    (edge,) = graph.into("decision", "on_breach")
    assert edge.source == "send"
    assert edge.attrs["certain"]
    (answer,) = describe(graph, "send").consequences
    assert not answer.stated
    assert FAILURE in answer.why[0].text


@pytest.mark.parametrize(
    "changes",
    [
        {"missing": FAILURE.replace("Pike", "Orla")},
        {"missing": FAILURE.replace("Pike", "an employee")},
        {"missing": FAILURE.replace("fails", "has not failed")},
        {"missing": FAILURE.replace("Site", "Fire")},
        {"missing": FAILURE + " to a third party"},
        {"missing": FAILURE + " by Friday", "promise": SEND + " by Monday"},
        {"owner": "Orla"},
        {"promise": "send Pike a Site Inspection Report"},
        {"promise": "deliver a Site Inspection Report to an inspector"},
        {"promise": "send Orla a draft Site Inspection Report"},
        {"promise": "send Orla a copy of the Site Inspection Report"},
        {"promise": "send Orla a summary of the Site Inspection Report"},
        {"promise": SEND + " for another project"},
        {"other": "deliver a Site Inspection Report to Orla"},
        {"exception": True},
        {"action": "reject an application"},
        {"modal": "may not"},
        {"modal": "will"},
    ],
)
def test_the_title_alone_cannot_establish_a_refusal(changes):
    graph = application(**changes)
    assert not graph.into("decision", "on_breach")
    for key in ("send", "other", "review"):
        assert not any(c.stated for c in describe(graph, key).consequences)
