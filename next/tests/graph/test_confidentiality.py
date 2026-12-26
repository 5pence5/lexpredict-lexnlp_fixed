# SPDX-License-Identifier: MIT
"""Injunctions and the costs of an award under a confidentiality clause."""

from dataclasses import replace

import pytest

from lexnext.graph import describe

from .helpers import at
from .test_duty_terms import saved
from .test_graph_links import contract, duty

ACT = "unauthorised disclosure of confidential information"
GRANT = "the foregoing restrictions may be enforced by temporary and permanent injunctive relief"
AWARD = "any award of injunctive relief shall include recovery of associated costs and expenses"


def secrecy(
    *,
    event=ACT,
    grant=GRANT,
    award=AWARD,
    lead="In the event of ",
    join=", ",
    gap=". In addition, ",
    title="Confidentiality",
    printed=None,
    tag=True,
    kind="right",
):
    outside = "7 Pike shall maintain in confidence all files."
    other = "8.1 Records. Pike must maintain in confidence all staff records."
    duties = [
        ("patient", "Orla", "shall", "maintain the confidentiality of patient information"),
        ("guard", "Pike", "must", "keep confidential information confidential"),
        ("ban", "Orla", "shall not", "disclose confidential information to competitors"),
        ("use", "Pike", "shall not", "use confidential information to compete"),
        (
            "care",
            "Pike",
            "must",
            "take reasonable care to prevent disclosure of confidential information",
        ),
        (
            "reveal",
            "Orla",
            "must",
            "take reasonable care to ensure that confidential information is disclosed",
        ),
        ("report", "Pike", "shall", "report whether patient records are maintained in confidence"),
        ("press", "Orla", "shall not", "publish any press announcement"),
    ]
    rules = "8.2 "
    norms = [
        duty("outside", outside, "Pike", action="maintain in confidence all files"),
        duty("records", other, "Pike", action="maintain in confidence all staff records"),
    ]
    for name, who, modal, action in duties:
        sentence = f"{who} {modal} {action}"
        rules += sentence + ". "
        typ = "prohibition" if modal.endswith("not") else "obligation"
        norms.append(duty(name, sentence, who, action=action, kind=typ))
    enforcement = f"{lead}{event}{join}{grant}"
    relief = f"8.3 {enforcement}{gap}{award}."
    if tag:
        norms.append(duty("grant", enforcement, None, kind=kind, action=grant))
    later = "8.4 Orla must maintain in confidence all drawings."
    norms += [
        duty("award", award, None, action=award),
        duty("later", later, "Orla", action="maintain in confidence all drawings"),
    ]
    whole = f"8 {printed or title} {other} {rules}{relief} {later}"
    facts = contract(
        f"{outside} {whole}",
        norms,
        clauses=[
            ("7", outside),
            ("8", whole),
            ("8.1", other, "c8"),
            ("8.2", rules, "c8"),
            ("8.3", relief, "c8"),
            ("8.4", later, "c8"),
        ],
    )
    titles = {"c8": title, "c8.1": "Records"}
    return replace(
        facts, clauses=tuple(replace(c, heading=titles.get(c.id, "")) for c in facts.clauses)
    )


def test_only_prior_restrictions_in_the_same_group_reach_the_grant_and_costs():
    facts = secrecy()
    graph = saved(facts)
    for result, rule, passages in [
        ("grant", "injunction", [ACT, "Confidentiality", GRANT]),
        ("award", "award_costs", [ACT, "Confidentiality", GRANT, AWARD]),
    ]:
        found = graph.into(result, "on_breach")
        assert {e.source for e in found} == {"patient", "guard", "ban", "care"}
        for edge in found:
            assert edge.attrs == {"scope": "clause", "certain": True}
            assert edge.rule == rule
            assert [graph.quote(s) for s in edge.evidence] == passages
            assert [(s.start, s.end) for s in edge.evidence] == [
                at(facts.text, p) for p in passages
            ]
    for norm in facts.norms:
        assert not any(c.stated for c in describe(graph, norm.id).consequences)


def test_a_use_only_grant_leaves_disclosure_only_duties_out():
    graph = saved(secrecy(event="unauthorized use of confidential information"))
    for result in ("grant", "award"):
        assert {e.source for e in graph.into(result, "on_breach")} == {"patient", "guard", "use"}


@pytest.mark.parametrize("tag", [True, False])
def test_the_printed_grant_survives_even_if_only_the_award_is_tagged(tag):
    event = (
        "actual or threatened unauthorized use, commercialization, or "
        "disclosure of such confidential information"
    )
    grant = "the preceding obligations can be enforced through an injunction without posting a bond"
    award = "each award of injunctive relief must cover related costs (including legal fees)"
    graph = saved(
        secrecy(
            event=event,
            grant=grant,
            award=award,
            tag=tag,
            title="Non-disclosure",
            lead="Damages may be inadequate to redress the ",
            join=" and ",
        )
    )
    costs = graph.into("award", "on_breach")
    assert {e.source for e in costs} == {"patient", "guard", "care", "use", "ban"}
    assert [graph.quote(s) for s in costs[0].evidence] == [event, "Non-disclosure", grant, award]
    assert {e.target for e in graph.out("guard", "on_breach")} == (
        {"grant", "award"} if tag else {"award"}
    )


@pytest.mark.parametrize(
    "change",
    [
        {"title": "Records"},
        {"printed": "Insurance"},
        {"printed": "General Confidentiality"},
        {"event": "disclosure of confidential information"},
        {"event": "unauthorized disclosure of bank records"},
        {"event": ACT + " by Pike"},
        {"lead": "Unless there is a waiver, in the event of "},
        {"grant": GRANT.replace("may be", "may not be")},
        {"grant": GRANT + " if a bond is posted"},
        {"grant": GRANT.replace("foregoing", "following")},
        {"kind": "exemption"},
    ],
)
def test_without_a_clear_local_grant_neither_result_is_established(change):
    graph = saved(secrecy(**change))
    assert not graph.into("grant", "on_breach")
    assert not graph.into("award", "on_breach")


@pytest.mark.parametrize("qualified", ["grant", "award"])
def test_an_exception_to_the_grant_also_breaks_the_chain_to_costs(qualified):
    facts = secrecy()
    exception = at(facts.text, "all staff records")
    norms = tuple(
        replace(n, exceptions=(exception,)) if n.id == qualified else n for n in facts.norms
    )
    graph = saved(replace(facts, norms=norms))
    assert bool(graph.into("grant", "on_breach")) == (qualified == "award")
    assert not graph.into("award", "on_breach")


@pytest.mark.parametrize(
    "change",
    [
        {"gap": ". The parties may also seek arbitration. "},
        {"award": AWARD.replace("shall", "may")},
        {"award": AWARD.replace("shall", "shall not")},
        {"award": AWARD + " unless otherwise agreed"},
    ],
)
def test_award_costs_need_a_direct_and_mandatory_follow_up(change):
    graph = saved(secrecy(**change))
    assert graph.into("grant", "on_breach")
    assert not graph.into("award", "on_breach")
