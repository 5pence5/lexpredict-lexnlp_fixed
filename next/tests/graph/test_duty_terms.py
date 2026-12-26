# SPDX-License-Identifier: MIT
"""Read duties that are named by a definition and an explicit clause reference."""

from dataclasses import replace

import pytest

from lexnext.graph import ContractGraph, Reference, Term, build_graph, describe

from .test_graph_links import contract, duty

DATE = "Due Date means the date by which Pike must pay the invoice under clause 2"
LATE = "If Pike fails to make any payment by the Due Date"


def charges(*, date=DATE, condition=LATE, extra=False, resolved=True):
    first = "1 Pike shall pay the service invoice."
    second = "2 Pike must pay the invoice. Pike shall pay rent. Orla shall pay the filing invoice."
    third = "3 Pike must pay a deposit."
    claim = f"{condition}, Orla may claim interest"
    items = [
        duty(
            "service",
            "Pike shall pay the service invoice",
            "Pike",
            action="pay the service invoice",
        ),
        duty("invoice", "Pike must pay the invoice", "Pike", action="pay the invoice"),
        duty("rent", "Pike shall pay rent", "Pike", action="pay rent"),
        duty(
            "filing", "Orla shall pay the filing invoice", "Orla", action="pay the filing invoice"
        ),
        duty("deposit", "Pike must pay a deposit", "Pike", action="pay a deposit"),
        duty("claim", claim, "Orla", kind="right", action="claim interest", conditions=[condition]),
    ]
    if extra:
        second += " Pike shall pay each repair invoice."
        items.append(
            duty(
                "repair",
                "Pike shall pay each repair invoice",
                "Pike",
                action="pay each repair invoice",
            )
        )
    refs = [(f"clause {i}", f"c{i}") for i in (1, 2, 3) if f"clause {i}" in date]
    facts = contract(
        f"{first} {second} {third} 4 {date}. 5 {claim}.",
        items,
        clauses=[
            ("1", first),
            ("2", second),
            ("3", third),
            ("4", f"4 {date}."),
            ("5", f"5 {claim}."),
        ],
        terms=[("Due Date", date)],
        refs=refs,
    )
    if resolved:
        return facts
    return replace(facts, references=tuple(replace(r, targets=()) for r in facts.references))


def saved(facts):
    return ContractGraph.from_json(build_graph(facts).to_json())


def test_a_named_payment_date_points_to_its_own_invoice_and_debtor():
    facts = charges()
    graph = saved(facts)
    (edge,) = graph.into("claim", "on_breach")
    assert edge.source == "invoice"
    assert edge.rule == "defined_payment_date"
    assert edge.attrs == {"scope": "duty", "certain": True}
    assert [graph.quote(s) for s in edge.evidence] == [LATE, "Due Date", DATE, "clause 2"]
    assert edge.evidence[1].start == facts.text.index("Due Date", facts.text.index(LATE))
    assert edge.evidence[2].start == facts.text.index(DATE)
    for other in ("service", "rent", "filing", "deposit"):
        assert not any(c.stated for c in describe(graph, other).consequences)


@pytest.mark.parametrize(
    "details",
    [
        {"resolved": False},
        {"extra": True},
        {"date": DATE + " or clause 3"},
        {"date": DATE.replace("pay the invoice", "deliver a copy of the invoice")},
        {"date": DATE.replace("Pike", "Orla")},
        {"date": DATE.replace("invoice", "deposit")},
        {"date": DATE.replace("under", "other than under")},
        {"date": DATE.replace("under", "and issue notice under")},
        {"date": DATE.replace("under", "without delay. See")},
        {"condition": LATE.replace("Pike", "Orla")},
        {"condition": LATE.replace("any payment", "the rent payment")},
        {"condition": LATE.replace("make any payment", "pay rent")},
    ],
)
def test_an_uncertain_or_conflicting_definition_never_applies_to_all_payments(details):
    facts = charges(**details)
    graph = saved(facts)
    assert not any(e.attrs["certain"] for e in graph.into("claim", "on_breach"))
    for item in facts.norms:
        assert not any(c.stated for c in describe(graph, item.id).consequences)


def test_an_unresolved_second_reference_is_not_a_single_payment_clause():
    facts = charges(date=DATE + " or clause 3")
    partial = replace(facts, references=facts.references[:1])
    assert not any(e.attrs["certain"] for e in saved(partial).into("claim", "on_breach"))


def test_a_due_date_on_the_remedy_does_not_change_an_independent_failure():
    act = "Pike must return the keys"
    failure = "If Pike fails to return the keys"
    text = f"2 {act}. {DATE}. {failure}, Orla may recover costs by the Due Date."
    facts = contract(
        text,
        [duty("keys", act, "Pike", action="return the keys")],
        clauses=[("2", f"2 {act}.")],
        terms=[("Due Date", DATE)],
        refs=[("clause 2", "c2")],
    )
    assert any(c.stated for c in describe(saved(facts), "keys").consequences)


def test_due_date_without_a_cited_definition_remains_an_ordinary_time_limit():
    facts = charges(date="Due Date means the last day of each month")
    graph = saved(facts)
    assert {e.source for e in graph.into("claim", "on_breach")} == {
        "service",
        "invoice",
        "rent",
        "deposit",
    }


DEFINED = "Covered Duties means the obligations set out in clauses 2 to 3"
BREAKS = "If Pike breaches any of the Covered Duties"


def protected(
    *,
    definition=DEFINED,
    condition=BREAKS,
    action="suspend service",
    targets=("c2", "c3"),
    detached=False,
):
    clauses = [
        "Pike shall deliver the key",
        "Pike shall sign the log. Orla shall check the log. Pike may inspect the log",
        "Pike shall not destroy the records",
        "Pike must close the gate",
        definition,
    ]
    remedy = (
        f"{condition}, Orla may {action}"
        if not detached
        else f"{condition} will entitle Orla to {action}"
    )
    text = " ".join(f"{i} {clause}." for i, clause in enumerate([*clauses, remedy], 1))
    facts = contract(
        text,
        [
            duty("key", clauses[0], "Pike"),
            duty("sign", "Pike shall sign the log", "Pike"),
            duty("check", "Orla shall check the log", "Orla"),
            duty("inspect", "Pike may inspect the log", "Pike", kind="permission"),
            duty("destroy", clauses[2], "Pike", kind="prohibition"),
            duty("close", clauses[3], "Pike"),
            duty(
                "result",
                remedy,
                "Orla",
                action=action,
                kind="right",
                conditions=[] if detached else [condition],
            ),
        ],
        clauses=[(str(i), f"{i} {clause}.") for i, clause in enumerate([*clauses, remedy], 1)],
        terms=[("Covered Duties", definition)],
    )
    first = facts.text.index("clauses 2")
    last = facts.text.index("3", first) + 1
    ref = Reference(id="r", start=first, end=last, targets=targets)
    return replace(facts, references=(ref,))


@pytest.mark.parametrize(
    "definition",
    [
        DEFINED,
        "the obligations and acknowledgements set out in clauses 2 to 3 "
        "(inclusive) (Covered Duties)",
        "Covered Duties means all duties under clauses 2 to 3",
        "Covered Duties means the obligations under clauses 2 and 3",
        "Covered Duties means the covenants under clauses 2 through 3",
        "Orla may enter if it complies with the duties set out in clauses 2 to 3 (Covered Duties)",
    ],
)
def test_a_named_group_covers_its_listed_obligations_and_only_the_named_party(definition):
    facts = protected(definition=definition)
    graph = saved(facts)
    links = graph.into("result", "on_breach")
    assert {e.source for e in links} == {"sign", "destroy"}
    for edge in links:
        assert edge.rule == "defined_duties"
        assert edge.attrs == {"scope": "clause", "certain": True}
        assert [graph.quote(s) for s in edge.evidence] == [
            BREAKS,
            "Covered Duties",
            definition,
            definition[definition.index("clauses") : definition.index("3") + 1],
        ]
        assert edge.evidence[1].start == facts.text.index(
            "Covered Duties", facts.text.index(BREAKS)
        )
    for other in ("key", "check", "inspect", "close"):
        assert not any(c.stated for c in describe(graph, other).consequences)


def test_a_named_group_can_supply_its_own_condition_without_a_modal_lead():
    trigger = "Any breach of the Covered Duties"
    graph = saved(protected(condition=trigger, detached=True))
    links = graph.into("result", "on_breach")
    assert {e.source for e in links} == {"sign", "destroy"}
    assert all(graph.quote(e.evidence[0]) == trigger for e in links)


def test_a_named_group_keeps_a_party_stated_after_it():
    condition = "In case of a breach of the Covered Duties by Orla"
    graph = saved(protected(condition=condition))
    (link,) = graph.into("result", "on_breach")
    assert link.source == "check"
    assert graph.quote(link.evidence[0]) == condition


def test_a_named_group_loses_a_clause_specifically_excepted_by_the_trigger():
    condition = f"{BREAKS} except clause 3"
    facts = protected(condition=condition)
    start = facts.text.index("clause 3", facts.text.index(condition))
    other = Reference(id="excluded", start=start, end=start + len("clause 3"), targets=("c3",))
    graph = saved(replace(facts, references=(*facts.references, other)))
    (link,) = graph.into("result", "on_breach")
    assert link.source == "sign"
    assert not any(c.stated for c in describe(graph, "destroy").consequences)


@pytest.mark.parametrize(
    "changes",
    [
        {"targets": ()},
        {"targets": ("c2",)},
        {"targets": ("c2", "c3", "c4")},
        {"targets": ("c2", "c4")},
        {"definition": DEFINED.replace("2 to 3", "2 to 39999999")},
        {"definition": DEFINED.replace("the obligations", "the reporting obligations")},
        {"definition": DEFINED + " relating to invoices"},
        {"definition": DEFINED + " other than the duties concerning records"},
        {"condition": "If Pike is not in breach of the Covered Duties"},
        {"condition": "If Pike has not breached the Covered Duties"},
        {"condition": "If Pike breaches the Covered Duties as to reporting"},
        {"condition": "If Pike breaches the Covered Duties under clause 2"},
        {"action": "give Pike an opportunity to cure the breach"},
    ],
)
def test_qualified_unknown_or_denied_sets_cannot_become_blanket_remedies(changes):
    facts = protected(**changes)
    graph = saved(facts)
    assert not any(e.attrs["certain"] for e in graph.into("result", "on_breach"))
    for n in facts.norms:
        assert not any(c.stated for c in describe(graph, n.id).consequences)


def test_two_different_named_sets_do_not_silently_select_the_first():
    condition = f"{BREAKS} or the Listed Duties"
    facts = protected(condition=condition)
    definition = "Listed Duties means the obligations under clause 1"
    text = f"{facts.text} {definition}."
    start = facts.text.index("Listed Duties")
    other = Term(
        id="extra",
        term="Listed Duties",
        start=text.index(definition),
        end=len(text) - 1,
        uses=((start, start + len("Listed Duties")),),
    )
    ref = Reference(
        id="extra-ref", start=text.index("clause 1"), end=len(text) - 1, targets=("c1",)
    )
    graph = saved(
        replace(facts, text=text, references=(*facts.references, ref), terms=(*facts.terms, other))
    )
    assert not any(e.attrs["certain"] for e in graph.into("result", "on_breach"))
