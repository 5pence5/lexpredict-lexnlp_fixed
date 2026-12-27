# SPDX-License-Identifier: MIT
"""Failure to obtain an outcome can leave the duty to try intact."""

import pytest

from lexnext.graph import describe

from .test_duty_terms import saved
from .test_graph_links import contract, duty

COMPLETION = "complete the transfer"
TRY = f"use reasonable endeavours to {COMPLETION}"
RESULT = f"If Pike fails to {COMPLETION}"
TRANSFER = "If the transfer has not been completed"


def deal(act, condition, *, referenced=False):
    promise = f"Pike shall {act}"
    provision = f"3 {promise}."
    claim = f"{condition}, Orla may terminate"
    return saved(
        contract(
            f"{provision} 4 {claim}.",
            [
                duty("deal", promise, "Pike", action=act),
                duty(
                    "end", claim, "Orla", kind="right", action="terminate", conditions=[condition]
                ),
            ],
            clauses=[("3", provision), ("4", f"4 {claim}.")] if referenced else [],
            refs=[("clause 3", "c3")] if referenced else [],
        )
    )


@pytest.mark.parametrize(
    "act",
    [
        TRY,
        f"use all commercially reasonable efforts to {COMPLETION}",
        f"make its best efforts to {COMPLETION}",
        f"endeavor to {COMPLETION}",
        f"have used reasonable efforts to {COMPLETION}",
        f"exercise commercially reasonable efforts to {COMPLETION}",
        f"take all reasonable steps to {COMPLETION}",
        f"undertake all reasonable efforts to {COMPLETION}",
    ],
)
@pytest.mark.parametrize("condition", [RESULT, TRANSFER])
def test_a_failed_transaction_does_not_establish_a_failure_to_try(act, condition):
    graph = deal(act, condition)
    assert not any(e.attrs["certain"] for e in graph.edges("on_breach"))
    assert not any(c.stated for c in describe(graph, "deal").consequences)


@pytest.mark.parametrize(
    "condition",
    [
        f"If Pike has used reasonable endeavours to {COMPLETION} but has been unable to do so",
        f"If Pike fails to {COMPLETION} despite its reasonable endeavours",
        "If despite Pike's best efforts the transfer has not been completed",
    ],
)
def test_expressly_performed_efforts_are_not_a_breach(condition):
    graph = deal(TRY, condition)
    assert not any(e.attrs["certain"] for e in graph.edges("on_breach"))
    assert not any(c.stated for c in describe(graph, "deal").consequences)


@pytest.mark.parametrize(
    ("act", "condition"),
    [
        (COMPLETION, RESULT),
        (TRY, f"If Pike fails to {TRY}"),
        (TRY, f"If Pike does not {TRY}"),
        (TRY, "Failure to do so"),
    ],
)
def test_an_explicit_failure_to_do_the_act_still_supports_the_remedy(act, condition):
    graph = deal(act, condition)
    assert any(c.stated for c in describe(graph, "deal").consequences)


def test_a_clause_number_does_not_change_the_promised_standard():
    graph = deal(TRY, RESULT + " under clause 3", referenced=True)
    assert not any(e.attrs["certain"] for e in graph.edges("on_breach"))
    assert not any(c.stated for c in describe(graph, "deal").consequences)
    same = deal(TRY, "If Pike breaches clause 3", referenced=True)
    (link,) = same.into("end", "on_breach")
    assert link.source == "deal"
    assert link.attrs["certain"]


def test_reporting_anothers_efforts_is_a_different_act_from_making_them():
    act = "confirm in writing that Orla has used reasonable efforts to complete the transfer"
    graph = deal(act, f"If Pike fails to {act}")
    (link,) = graph.into("end", "on_breach")
    assert link.source == "deal"
    assert link.attrs["certain"]


@pytest.mark.parametrize("act", ["have used best efforts", "have taken reasonable steps"])
def test_failed_to_have_taken_steps_does_not_mean_the_steps_were_taken(act):
    graph = deal(f"{act} to {COMPLETION}", f"If Pike fails to {act} to {COMPLETION}")
    (link,) = graph.into("end", "on_breach")
    assert link.attrs["certain"]
