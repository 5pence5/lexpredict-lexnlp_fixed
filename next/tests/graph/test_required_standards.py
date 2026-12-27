# SPDX-License-Identifier: MIT
"""A failure to meet these requirements has a local, demonstrable scope."""

from dataclasses import replace

import pytest

from lexnext.graph import describe

from .helpers import at
from .test_duty_terms import saved
from .test_graph_links import contract, duty

FIRST = "Pike must meet the documentation requirements"
SECOND = "Pike must comply with the notification requirements"
CAUSE = "Failure to meet these requirements"
CONSEQUENCE = "may result in removal from the program"


def grouped(
    *,
    first=FIRST,
    second=SECOND,
    cause=CAUSE,
    consequence=CONSEQUENCE,
    gap="",
    separated=False,
    tagged=True,
    exception=False,
):
    terms = f"{first}, and {second}"
    result = f"{cause} {consequence}"
    full = f"{terms}. {gap}{result}."
    clauses = [("1", terms), ("2", result)] if separated else [("1", full)]
    clauses.append(("3", "Pike must meet the audit requirements"))
    facts = contract(
        f"{full} Pike must meet the audit requirements.",
        [
            duty("papers", first, "Pike", action=first.split("must ")[1]),
            duty("notice", second, second.split()[0], action=second.split("must ")[1]),
            duty(
                "audit",
                "Pike must meet the audit requirements",
                "Pike",
                action="meet the audit requirements",
            ),
            duty("out", result, None, kind="right", conditions=[cause], action=consequence)
            if tagged
            else duty("out", result, None, action=result),
        ],
        clauses=clauses,
    )
    if exception:
        item = replace(facts.norms[-1], exceptions=(at(facts.text, "audit requirements"),))
        facts = replace(facts, norms=(*facts.norms[:-1], item))
    return saved(facts)


@pytest.mark.parametrize("tagged", [True, False])
def test_both_requirements_in_the_preceding_sentence_have_the_same_consequence(tagged):
    graph = grouped(tagged=tagged)
    found = graph.into("out", "on_breach")
    assert {link.source for link in found} == {"papers", "notice"}
    for link in found:
        assert link.rule == "these_requirements"
        assert link.attrs == {"scope": "duty", "certain": True}
        assert [graph.quote(s) for s in link.evidence] == [CAUSE, f"{FIRST}, and {SECOND}"]
        assert link.evidence[0].start == graph.documents["d"].index(CAUSE)
        assert link.evidence[1].start == graph.documents["d"].index(FIRST)
        (claim,) = describe(graph, link.source).consequences
        assert claim.stated
        assert claim.duty == "out"
        assert claim.why[0].text == CAUSE
        denied = describe(graph, link.source, confirm=lambda _: False)
        assert not any(c.stated for c in denied.consequences)
    assert not any(c.stated for c in describe(graph, "audit").consequences)


@pytest.mark.parametrize(
    "change",
    [
        {"gap": "Orla will review the permit. "},
        {"separated": True},
        {"second": SECOND.replace("Pike", "Orla")},
        {"consequence": "may not result in removal from the program"},
        {"consequence": "will result in no penalty"},
        {"consequence": "may result in not imposing a penalty"},
        {"consequence": "will lead to waiver of the penalty"},
        {"consequence": "will result in relief from any penalty"},
        {"consequence": "will lead to a reduction in damages"},
        {"exception": True},
        {"consequence": "may result in a change in the weather"},
        {"cause": "Failure to meet these requirements under the prior contract"},
    ],
)
def test_limit_the_scope_to_an_unqualified_consequence_for_one_set_of_requirements(change):
    graph = grouped(**change)
    assert not any(e.attrs["certain"] for e in graph.into("out", "on_breach"))
    for source in ("papers", "notice", "audit"):
        assert not any(c.stated for c in describe(graph, source).consequences)


@pytest.mark.parametrize(
    "second",
    [
        "Pike must submit a report about those requirements",
        "Pike must meet Orla to discuss the reporting requirements",
    ],
)
def test_a_discussion_or_report_is_distinct_from_a_duty_to_meet_the_requirements(second):
    graph = grouped(second=second)
    assert not any(e.attrs["certain"] for e in graph.out("notice", "on_breach"))
    assert not any(c.stated for c in describe(graph, "notice").consequences)


def test_the_next_independent_grant_keeps_its_own_trigger():
    ship = "Pike must deliver the goods"
    out = f"{CAUSE} {CONSEQUENCE}"
    late = "if Pike fails to deliver the goods"
    end = f"{late}, Orla may terminate"
    facts = contract(
        f"{ship}. {FIRST}. {out}; {end}.",
        [
            duty("ship", ship, "Pike", action="deliver the goods"),
            duty("papers", FIRST, "Pike", action="meet the documentation requirements"),
            duty("out", out, None, kind="right", action=CONSEQUENCE, conditions=[CAUSE]),
            duty("end", end, "Orla", kind="right", action="terminate", conditions=[late]),
        ],
    )
    graph = saved(facts)
    for source, remedy, cause in (("papers", out, CAUSE), ("ship", end, late)):
        (claim,) = describe(graph, source).consequences
        assert claim.stated
        assert claim.why[0].text == cause
        assert claim.quote.text == remedy


LEAD = "In addition to the standards set out below, "
QUALITY = "Pike must be in accordance with the quality standards"
SCHEDULE = "The applicable time standards are:"


def deadlines(*, lead=LEAD, intro=SCHEDULE, labels=("1", "2"), nested=False, other_party=False):
    quality = f"{lead}{QUALITY}"
    event = f"Repeated {CAUSE.lower()}"
    result = f"{event} {CONSEQUENCE}"
    listed = [f"{labels[0]}. Review within 5 days.", f"{labels[1]}. Reply within 3 days."]
    other = "Pike shall supply the price list within 20 days"
    section = f"8. Processing. {quality}. {result}. {intro} {' '.join(listed)} {other}."
    facts = contract(
        f"{section} 9. Orla must approve applications within 2 days.",
        [
            duty("quality", quality, "Pike", action="be in accordance with the quality standards"),
            duty("out", result, None, kind="right", action=CONSEQUENCE, conditions=[event]),
            duty("review", listed[0], None, action="Review", timing=["within 5 days"]),
            duty("reply", listed[1], None, action="Reply", timing=["within 3 days"]),
            duty("price", other, "Pike", action="supply the price list", timing=["within 20 days"]),
            duty(
                "approval",
                "Orla must approve applications within 2 days",
                "Orla",
                action="approve applications",
                timing=["within 2 days"],
            ),
        ],
        clauses=[
            ("8", section),
            ("8.1", listed[0], "c8"),
            ("8.2", f"{listed[1]} {other}.", "c8.1" if nested else "c8"),
            ("9", "9. Orla must approve applications within 2 days."),
        ],
    )
    if other_party:
        actor = at(facts.text, "Orla")
        facts = replace(
            facts,
            norms=tuple(replace(n, bearer=actor) if n.id == "reply" else n for n in facts.norms),
        )
    return saved(facts)


def test_signposted_timed_children_belong_to_the_same_standard():
    graph = deadlines()
    links = graph.into("out", "on_breach")
    assert {e.source for e in links} == {"quality", "review", "reply"}
    for link in links:
        assert link.attrs == {"certain": True, "scope": "clause"}
        words = [graph.quote(s) for s in link.evidence]
        assert words[:2] == [f"Repeated {CAUSE.lower()}", LEAD + QUALITY]
        if link.source != "quality":
            assert words[2:] == [SCHEDULE]
            assert link.evidence[2].start == graph.documents["d"].index(SCHEDULE)
            assert not any(c.stated for c in describe(graph, link.source).consequences)


@pytest.mark.parametrize(
    "change",
    [
        {"lead": ""},
        {"intro": "Applicable rates are:"},
        {"labels": ("1", "3")},
        {"nested": True},
        {"other_party": True},
    ],
)
def test_next_list_needs_an_explicit_reference_and_consecutive_siblings(change):
    graph = deadlines(**change)
    assert not any(
        e.attrs["certain"] and e.source != "quality" for e in graph.into("out", "on_breach")
    )
