# SPDX-License-Identifier: MIT
"""A reporting duty or a different performance goal cannot justify a service credit."""

from dataclasses import replace

import pytest

from lexnext.graph import Term, describe

from .helpers import at
from .test_duty_terms import saved
from .test_graph_links import contract, duty

PROMISE = "maintain monthly uptime of at least 99.9%"
MISS = "If monthly uptime falls below 99.9%"
CLAIM = "Orla may deduct a service credit of 5% of the monthly fee"


def agreement(
    promise=PROMISE,
    failure=MISS,
    credit=CLAIM,
    *,
    mode="whole",
    short=None,
    extra=None,
    actor="Pike",
    holder=None,
):
    jobs = [
        duty("promise", f"{actor} shall {promise}", actor, action=short or promise),
        duty(
            "report",
            "Pike must file a monthly uptime report",
            "Pike",
            action="file a monthly uptime report",
        ),
        duty("check", "Orla must verify monthly uptime", "Orla", action="verify monthly uptime"),
    ]
    if extra:
        jobs.append(duty("other", f"Pike shall {extra}", "Pike", action=extra))
    remedy = f"{failure}, {credit}"
    text = ". ".join([*(j[1] for j in jobs), remedy]) + "."
    if mode != "absent":
        jobs.append(
            duty(
                "award",
                credit if mode == "detached" else remedy,
                holder or ("Orla" if "Orla" in credit else "Pike" if "Pike" in credit else None),
                kind="permission" if " may " in credit else "obligation",
                conditions=[failure] if mode == "whole" else [],
            )
        )
    return contract(text, jobs)


def only_promise(facts, event, *, stated=False):
    graph = saved(facts)
    (answer,) = describe(graph, "promise").consequences
    assert answer.stated is stated
    assert event in {q.text for q in answer.why}
    for other in ("report", "check", "other"):
        if other in graph:
            assert not describe(graph, other).consequences
    if "award" in graph:
        (link,) = graph.into("award", "on_breach")
        assert link.rule == "service_credit"
        assert link.source == "promise"
        assert link.attrs["certain"] is stated
        assert graph.quote(link.evidence[0]) == event
        assert graph.quote(link.evidence[1]) == graph.quote(graph.node("promise").spans[0])


@pytest.mark.parametrize("mode", ["whole", "unsplit", "detached", "absent"])
@pytest.mark.parametrize(
    ("promise", "event", "award"),
    [
        (PROMISE, MISS, CLAIM),
        (
            "achieve at least 99.90 per cent monthly uptime",
            "If monthly uptime is below 99.9%",
            "Pike must issue a service credit",
        ),
        (
            "maintain monthly uptime of no less than 99.9%",
            "If monthly uptime drops below 99.90% for two consecutive months",
            CLAIM,
        ),
        (
            "meet the Response Time Service Level",
            "If the Response Time Service Level is not met",
            CLAIM,
        ),
        (
            "maintain system availability of 99.95%",
            "For each percentage point by which system availability falls below 99.95%",
            "Orla may recover 2% in service credits",
        ),
    ],
)
def test_the_exact_goal_is_distinct_from_record_keeping_and_a_nearby_level(
    promise, event, award, mode
):
    facts = agreement(promise, event, award, mode=mode, extra="maintain monthly uptime of 99.99%")
    only_promise(facts, event)


@pytest.mark.parametrize(
    ("promise", "event", "stated"),
    [
        (PROMISE, "If Pike fails to maintain monthly uptime of 99.90%", True),
        (PROMISE, "Where Pike does not achieve at least 99.9% monthly uptime", True),
        (
            "meet the Response Time Service Level",
            "If Pike fails to achieve the Response Time Service Level",
            True,
        ),
        (
            "meet the Response Time Service Level",
            "If Pike fails to achieve the Response Time Service Level in two consecutive months",
            False,
        ),
    ],
)
def test_a_named_unqualified_failure_can_be_stated_with_the_full_evidence(promise, event, stated):
    only_promise(
        agreement(promise, event, extra="report the Response Time Service Level"),
        event,
        stated=stated,
    )


def test_a_rate_outside_the_supplied_action_is_still_part_of_the_promise():
    facts = agreement(short="maintain monthly uptime")
    only_promise(facts, MISS)


@pytest.mark.parametrize("mode", ["whole", "absent"])
@pytest.mark.parametrize(
    "changes",
    [
        {"promise": "maintain monthly uptime of at most 99.9%"},
        {"promise": "use reasonable endeavours to maintain monthly uptime of 99.9%"},
        {"promise": "monitor monthly uptime of 99.9%"},
        {"promise": "maintain quarterly uptime of 99.9%"},
        {"promise": "maintain monthly availability of 99.9%"},
        {"promise": "maintain monthly uptime of 99.99%", "short": "maintain monthly uptime"},
        {"failure": "If monthly uptime falls below 99.8%"},
        {"failure": "If monthly uptime falls below 99.91% during any of the preceding quarters"},
        {"failure": "If the monthly response rate falls below 99.9%"},
        {"failure": "If Orla fails to maintain monthly uptime of 99.9%"},
        {"failure": "If an operator fails to maintain monthly uptime of 99.9%"},
        {
            "failure": "If Pike fails to meet the Availability Service Level",
            "promise": "meet the Response Time Service Level",
        },
        {"credit": "Orla must issue service credits"},
        {"credit": "Pike may claim a service credit"},
        {"credit": "the service credit shall not exceed £150"},
        {"credit": "no service credits shall accrue"},
        {"credit": "Orla may not claim a service credit"},
        {"credit": "Pike must provide a service credit calculation"},
        {"credit": "Orla may request a service credit report"},
        {"credit": "Orla may deduct a service credit unless there is scheduled maintenance"},
        {"extra": "achieve 99.90% monthly uptime"},
    ],
)
def test_a_mismatched_or_ambiguous_promise_does_not_fall_back_to_shared_words(changes, mode):
    graph = saved(agreement(mode=mode, **changes))
    assert not list(graph.edges("on_breach"))
    for name in ("promise", "report", "check", "other"):
        if name in graph:
            assert not describe(graph, name).consequences


def test_a_disconnected_definition_cannot_be_bypassed_by_literal_word_matching():
    obligation = "meet the Response Time Service Level"
    trigger = "If Pike fails to meet the Response Time Service Level"
    facts = agreement(obligation, trigger)
    definition = "Response Time Service Level means the time specified in the Order."
    text = facts.text + " " + definition
    start, end = at(text, definition)
    term = Term(id="goal", start=start, end=end, term="Response Time Service Level", uses=())
    graph = saved(replace(facts, text=text, terms=(term,)))
    assert not any(c.stated for c in describe(graph, "promise").consequences)


def test_a_stated_cap_leaves_a_real_grant_for_review():
    trigger = "If Pike fails to achieve monthly uptime of 99.9%"
    facts = agreement(
        failure=trigger, credit="Orla may claim service credits subject to the annual cap"
    )
    only_promise(facts, trigger)


def test_a_rate_spelled_out_beyond_the_action_is_checked_too():
    facts = agreement(
        promise="maintain monthly uptime of 99.90 per cent", short="maintain monthly uptime"
    )
    only_promise(facts, MISS)


def test_a_conflicting_holder_in_supplied_facts_cannot_support_a_grant():
    facts = agreement(
        failure="If Pike fails to achieve monthly uptime of 99.9%",
        credit="Pike shall issue a service credit to Orla",
        holder="Orla",
    )
    graph = saved(facts)
    assert not graph.into("award", "on_breach")
    assert not describe(graph, "promise").consequences
