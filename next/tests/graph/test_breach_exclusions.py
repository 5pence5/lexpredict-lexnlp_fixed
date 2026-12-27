# SPDX-License-Identifier: MIT
"""A named exception must stay out of both graph links and stated remedies."""

from dataclasses import replace

import pytest

from lexnext.graph import ContractGraph, Reference, build_graph, describe

from .test_graph_links import contract, duty

RENT = "Pike shall pay the rent"
REPORT = "Pike must file the report"
KEY = "Pike must return the key"


def excepted(lead, exception, *, separate=False, missing=False):
    first, second = f"1.1 {RENT}.", f"1.2 {REPORT}."
    third = f"1.3 {KEY}."
    section = f"1 Duties. {first} {second} {third}"
    condition = f"If Pike {lead}"
    trigger = f"{condition} {exception}"
    remedy = f"{trigger}, Orla may suspend service"
    details = (
        {"conditions": [condition], "exceptions": [exception]}
        if separate
        else {"conditions": [trigger]}
    )
    facts = contract(
        f"{section} 2 {remedy}.",
        [
            duty("rent", RENT, "Pike"),
            duty("report", REPORT, "Pike"),
            duty("key", KEY, "Pike"),
            duty("suspend", remedy, "Orla", kind="right", action="suspend service", **details),
        ],
        clauses=[
            ("1", section),
            ("1.1", first, "c1"),
            ("1.2", second, "c1"),
            ("1.3", third, "c1"),
            ("2", f"2 {remedy}."),
        ],
        refs=[("clause 1", "c1")] if "clause 1" in lead else [],
    )
    if missing:
        return facts
    start = facts.text.index("clause", facts.text.index(exception))
    stop = facts.text.index(", Orla")
    targets = tuple("c" + text for text in ("1.1", "1.2", "1.3") if text in exception)
    ref = Reference(id="omitted", start=start, end=stop, targets=targets)
    return replace(facts, references=(*facts.references, ref))


def sources(facts):
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    direct = {e.source for e in graph.into("suspend", "on_breach")}
    stated = {
        name
        for name in ("rent", "report", "key")
        if any(c.stated for c in describe(graph, name).consequences)
    }
    return direct, stated


@pytest.mark.parametrize(
    "lead",
    [
        "breaches this Agreement",
        "is in violation of any provision of this Agreement",
        "breaches any of its duties",
        "breaches clause 1",
    ],
)
@pytest.mark.parametrize(
    "exception",
    [
        "except clause 1.2",
        "other than clause 1.2",
        "other than a breach of clause 1.2",
        "excluding the requirements in clause 1.2",
        "except for the duties imposed by clause 1.2",
    ],
)
def test_an_exception_leaves_only_the_other_duties_covered(lead, exception):
    assert sources(excepted(lead, exception)) == ({"rent", "key"}, {"rent", "key"})


def test_an_extracted_exception_can_stand_beside_the_condition():
    facts = excepted("breaches this Agreement", "except for clause 1.2", separate=True)
    assert sources(facts) == ({"rent", "key"}, {"rent", "key"})


def test_an_exception_can_remove_two_sibling_clauses():
    facts = excepted("breaches clause 1", "except clauses 1.1 and 1.2")
    assert sources(facts) == ({"key"}, {"key"})


def test_a_range_cannot_be_reduced_to_the_endpoints():
    facts = excepted("breaches this Agreement", "except clauses 1.1 through 1.3")
    assert sources(facts) == (set(), set())


def test_an_exception_alone_describes_no_failure():
    facts = excepted("terminates the licence", "other than for a breach of clause 1.2")
    assert sources(facts) == (set(), set())


def test_excluded_duties_are_never_offered_to_a_judge():
    facts = excepted("neglects the property", "except clause 1.2")
    offered = []

    def judge(passage, candidates):
        offered.extend(c.duty for c in candidates)
        return []

    build_graph(facts, judge=judge)
    assert offered == ["rent", "key"]


def test_a_missing_exception_target_does_not_expand_the_remedy():
    facts = excepted("breaches this Agreement", "except clause 1.2", missing=True)
    assert sources(facts) == (set(), set())


def test_a_partly_resolved_list_does_not_cover_the_missing_exception():
    facts = excepted("breaches this Agreement", "except clauses 1.1 and 1.2")
    (ref,) = facts.references
    partial = replace(ref, targets=("c1.1",))
    assert sources(replace(facts, references=(partial,))) == (set(), set())


def test_a_late_payment_remedy_may_exclude_a_particular_payment():
    deposit = "Pike shall pay the deposit"
    remedy = "Any overdue sum excluding the obligations in clause 1 shall bear interest"
    facts = contract(
        f"1 {RENT}. 2 {deposit}. 3 {remedy}.",
        [duty("rent", RENT, "Pike"), duty("deposit", deposit, "Pike")],
        clauses=[("1", f"1 {RENT}."), ("2", f"2 {deposit}.")],
        refs=[("clause 1", "c1")],
    )
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    assert not describe(graph, "rent").consequences
    assert any(c.stated for c in describe(graph, "deposit").consequences)
