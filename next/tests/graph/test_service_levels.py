# SPDX-License-Identifier: MIT
"""Who promised to meet a named service level, and what happens if they miss it?"""

import re
from dataclasses import replace

import pytest

from lexnext.graph import Term, describe

from .helpers import at
from .test_duty_terms import saved
from .test_graph_links import contract, duty

DEFINITION = "Service Level means the response time for one request"
PERFORM = "provide the services to meet or exceed the Service Level"
FAIL = "If the level of performance of Pike:\n1.1 is likely to or fails to meet any Service Level"
ALSO = "is likely to cause or causes a Critical Service Failure to occur"
EXTRA = "if a Critical Service Failure has occurred"
INFORM = "notify Orla"


def schedule(
    *,
    action=PERFORM,
    failure=FAIL,
    also=ALSO,
    prefix="",
    tagged=True,
    response=INFORM,
    extra=False,
    speaker="Pike",
    ambiguous=False,
    other=False,
    gate=False,
    denial=False,
    exception=False,
    connected=True,
):
    act = f"{speaker} shall {action}"
    report = "Pike shall report all failures to meet the Service Level"
    force = "shall not" if denial else "shall"
    trigger = f"{failure}; or\n1.2 {also}" if also else failure
    notice = f"Pike {force} {response}"
    pay = "Orla may deduct service credits"
    more = f" and {EXTRA}, {pay}" if gate else ""
    lines = [DEFINITION, act, report]
    items = [
        duty("perform", act, speaker, action=action),
        duty("report", report, "Pike", action="report all failures to meet the Service Level"),
    ]
    if extra:
        second = "Pike shall maintain the Service Level for repairs"
        lines.append(second)
        items.append(
            duty("repairs", second, "Pike", action="maintain the Service Level for repairs")
        )
    if other:
        third = "Orla shall achieve the Service Level for inspections"
        lines.append(third)
        items.append(
            duty("check", third, "Orla", action="achieve the Service Level for inspections")
        )
    result = f"{trigger}, {prefix}{notice}"
    lines.append(result + more)
    conditions = [failure, also] if also else [failure]
    items.append(
        duty(
            "tell",
            result if tagged else notice,
            "Pike",
            action=response,
            conditions=conditions if tagged else [],
        )
    )
    if gate:
        items.append(duty("cut", pay, "Orla", action="deduct service credits", kind="right"))
    facts = contract(".\n".join(lines) + ".", items)
    text = facts.text
    start, end = at(text, DEFINITION)
    uses = tuple(m.span() for m in re.finditer("Service Level", text) if m.start() > end)
    term = Term(id="term", term="Service Level", start=start, end=end, uses=uses)
    if not connected:
        term = replace(term, uses=uses[:-1])
    terms = (term, replace(term, id="other")) if ambiguous else (term,)
    norms = list(facts.norms)
    if gate:
        causes = tuple(at(text, c) for c in [*conditions, EXTRA])
        norms[-1] = replace(norms[-1], conditions=causes)
    if exception:
        norms[-1] = replace(norms[-1], exceptions=(at(text, "response time"),))
    return saved(replace(facts, terms=terms, norms=tuple(norms)))


@pytest.mark.parametrize("tagged", [True, False])
def test_only_the_party_promising_performance_owes_the_missed_level(tagged):
    graph = schedule(tagged=tagged, other=True)
    text = graph.documents["d"]
    (edge,) = [e for e in graph.into("tell", "on_breach") if e.attrs["certain"]]
    assert edge.rule == "service_level"
    assert edge.source == "perform"
    assert edge.attrs == {"certain": True, "scope": "duty"}
    assert [graph.quote(s) for s in edge.evidence] == [FAIL, "Service Level", DEFINITION, ALSO]
    assert edge.evidence[0].start == text.index(FAIL)
    assert edge.evidence[1].start == text.index("Service Level", text.index(PERFORM))
    for source in ("perform", "report", "check"):
        assert not any(c.stated for c in describe(graph, source).consequences)


def test_any_additional_condition_on_the_credit_travels_with_that_remedy():
    graph = schedule(gate=True)
    found = {e.target: e for e in graph.out("perform", "on_breach") if e.attrs["certain"]}
    assert set(found) == {"tell", "cut"}
    assert graph.quote(found["tell"].evidence[-1]) == ALSO
    assert [graph.quote(s) for s in found["cut"].evidence[-2:]] == [ALSO, EXTRA]
    assert not any(c.stated for c in describe(graph, "perform").consequences)


@pytest.mark.parametrize(
    "failure",
    [
        "When Pike fails to meet the Service Level",
        "If Pike does not meet the Service Level",
        "Where Pike fails to achieve the Service Level",
    ],
)
def test_a_single_condition_can_name_one_level_without_a_list(failure):
    graph = schedule(action="meet the Service Level", failure=failure, also="")
    assert any(e.rule == "service_level" for e in graph.into("tell", "on_breach"))


@pytest.mark.parametrize(
    "change",
    [
        {"speaker": "Orla"},
        {"failure": FAIL.replace("Pike", "the Customer")},
        {"failure": FAIL.replace("Pike", "an employee of Pike")},
        {"failure": FAIL.replace("Pike", "Pike or Orla")},
        {"failure": "If a Critical Service Failure has occurred", "also": ""},
        {"action": "monitor the Service Level"},
        {"action": "report on efforts to meet the Service Level"},
        {"action": "use reasonable endeavours to meet the Service Level"},
        {"extra": True},
        {"ambiguous": True},
        {"denial": True},
        {"exception": True},
        {"connected": False},
        {"tagged": False, "prefix": "the parties will confer. "},
        {"response": "assess whether the Service Level remains appropriate"},
    ],
)
def test_a_reference_alone_cannot_identify_a_single_unconditional_promise(change):
    graph = schedule(**change)
    assert not any(e.attrs["certain"] for e in graph.into("tell", "on_breach"))
