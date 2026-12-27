# SPDX-License-Identifier: MIT
"""Costs incurred by proceeding without the immediately required notice."""

from dataclasses import replace

import pytest

from lexnext.graph import Facts, describe

from .helpers import at, norm, party
from .test_duty_terms import saved


def gate(
    *,
    report="notify Orla in writing",
    sender="Pike",
    command="shall promptly",
    observed="a broken lock",
    gap=". ",
    activity="proceeds despite the broken lock",
    omission="without giving such notice to Orla",
    charge="bear all resulting costs",
    held="it",
    kind="obligation",
    ambiguous=False,
):
    notice = f"If {sender} finds {observed}" if observed else ""
    tell = f"{notice}, it {command} {report}" if notice else f"{sender} {command} {report}"
    event = f"If Pike {activity} {omission}"
    costs = f"{event}, {held} shall {charge}"
    text = f"Pike, Orla and Tamar agree. {tell}{gap}{costs}."
    alias = ["Surveyor"] if ambiguous else []
    result = norm(text, "charge", costs, kind=kind, action=charge, conditions=[event])
    start = at(text, f"{held} shall", result.start)[0]
    return saved(
        Facts(
            doc="gate",
            text=text,
            parties=(
                party(text, "p", "Pike"),
                party(text, "o", "Orla", *alias),
                party(text, "t", "Tamar", *alias),
            ),
            norms=(
                norm(
                    text,
                    "tell",
                    tell,
                    bearer="it" if notice else sender,
                    action=report,
                    conditions=[notice] if notice else [],
                ),
                replace(result, bearer=(start, start + len(held))),
            ),
        )
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"observed": "", "held": "Pike", "activity": "continues"},
        {
            "gap": ", and repairs shall be completed in daylight. ",
            "report": "give written notice to the Surveyor",
            "omission": "without first giving that written notice to the Surveyor",
            "charge": "bear all costs arising therefrom",
        },
        {
            "observed": "broken locks or hinges",
            "activity": "performs work despite those broken locks or hinges",
        },
    ],
)
def test_trigger_and_original_notice_remain_available_for_review(kwargs):
    graph = gate(**kwargs)
    (edge,) = graph.into("charge", "on_breach")
    assert edge.source == "tell"
    assert edge.rule == "omitted_notice"
    assert edge.attrs["certain"]
    event, notice, *_ = (graph.quote(span) for span in edge.evidence)
    assert "without" in event
    assert "notice to" in event
    assert "notify" in notice or "give written notice" in notice
    (consequence,) = describe(graph, "tell").consequences
    assert not consequence.stated
    assert len(graph.out("tell", "bound")) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sender": "Tamar"},
        {"held": "Tamar"},
        {"omission": "without giving such notice to Tamar"},
        {"omission": "without giving notice to Orla"},
        {"omission": "without giving such notice to Orla or Tamar"},
        {"omission": "after giving such notice to Orla"},
        {"omission": "without receiving such notice from Orla"},
        {"report": "notify Orla", "omission": "without giving such written notice to Orla"},
        {"command": "may"},
        {"charge": "pay the agreed price"},
        {"kind": "permission"},
        {"observed": "a broken seal"},
        {"activity": "proceeds despite the broken lock or begins another project"},
        {"activity": "allows Tamar to proceed despite the broken lock"},
        {"activity": "proceeds despite the broken lock unless excused"},
        {"gap": ". Pike shall issue a second notice to Orla. "},
        {"gap": ", and Pike shall notify Tamar. "},
        {"gap": ".\n\n"},
        {
            "report": "notify Surveyor in writing",
            "omission": "without giving such notice to Surveyor",
            "ambiguous": True,
        },
    ],
)
def test_a_different_notice_or_unrelated_result_is_not_the_consequence(kwargs):
    assert not gate(**kwargs).into("charge", "on_breach")
