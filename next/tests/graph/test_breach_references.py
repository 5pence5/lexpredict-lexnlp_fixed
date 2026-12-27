# SPDX-License-Identifier: MIT
"""A failure of a whole clause, of one duty in it, or of neither."""

import pytest

from lexnext.graph import ContractGraph, build_graph, describe

from .test_graph_links import contract, duty


def direct(facts):
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    return {
        (e.source, e.target): (
            e.attrs["certain"],
            e.attrs["scope"],
            tuple(graph.quote(span) for span in e.evidence),
        )
        for e in graph.edges("on_breach")
        if e.attrs["scope"] != "agreement"
    }


@pytest.mark.parametrize("ref", ["this clause", "clause", None])
def test_local_noncompliance_has_priority_over_a_broader_parent_reference(ref):
    first = "4.1 Pike must clean the deck."
    condition = "If Pike does not comply with this clause"
    remedy = f"{condition}, Orla may inspect the ship"
    second = f"4.2 Pike shall file a report. Pike must attach the log. {remedy}."
    section = f"4 Records. {first} {second}"
    facts = contract(
        section,
        [
            duty("clean", "Pike must clean the deck", "Pike"),
            duty("report", "Pike shall file a report", "Pike"),
            duty("log", "Pike must attach the log", "Pike"),
            duty("inspect", remedy, "Orla", kind="right", conditions=[condition]),
        ],
        clauses=[("4", section), ("4.1", first, "c4"), ("4.2", second, "c4")],
        refs=[(ref, "c4")] if ref else [],
    )
    expected = (True, "clause", (condition, "this clause"))
    assert direct(facts) == {("report", "inspect"): expected, ("log", "inspect"): expected}


@pytest.mark.parametrize("ref", ["this clause", "clause", None])
def test_indemnity_for_the_covenants_in_this_clause_includes_the_indemnifiers_duties(ref):
    first, second = "4.1 Pike must inspect the hull.", "4.2 Pike must replace the sails."
    failure = "any breach or non-observance of the covenants contained in this clause"
    remedy = f"Pike shall indemnify Orla for {failure}"
    section = f"4 Covenants. {first} {second} 4.3 {remedy}."
    facts = contract(
        f"1 Pike must insure the warehouse. {section}",
        [
            duty("warehouse", "Pike must insure the warehouse", "Pike"),
            duty("inspect", "Pike must inspect the hull", "Pike"),
            duty("replace", "Pike must replace the sails", "Pike"),
            duty("pay", remedy, "Pike"),
        ],
        clauses=[
            ("4", section),
            ("4.1", first, "c4"),
            ("4.2", second, "c4"),
            ("4.3", f"4.3 {remedy}.", "c4"),
        ],
        refs=[(ref, "c4.3")] if ref else [],
    )
    expected = (True, "clause", (failure, "this clause"))
    assert direct(facts) == {("inspect", "pay"): expected, ("replace", "pay"): expected}


@pytest.mark.parametrize(
    "condition",
    [
        "If Pike fails to perform the obligations arising under the terms of clause 3",
        "If Pike breaches any of the covenants contained in clause 3",
        "If Pike fails to comply with clause 3",
        "If clause 3 is breached by Pike",
    ],
)
def test_a_whole_clause_does_not_narrow_to_a_duty_that_repeats_the_trigger(condition):
    section = (
        "3 Pike must perform the covenants arising under the terms of the policy. "
        "Pike must file the report. Orla shall retain copies. Pike may enter the premises."
    )
    remedy = f"{condition}, Orla may suspend the licence"
    facts = contract(
        f"{section} 4 {remedy}.",
        [
            duty("perform", section[2 : section.index(".")], "Pike"),
            duty("file", "Pike must file the report", "Pike"),
            duty("retain", "Orla shall retain copies", "Orla"),
            duty("enter", "Pike may enter the premises", "Pike", kind="permission"),
            duty("suspend", remedy, "Orla", kind="right", conditions=[condition]),
        ],
        clauses=[("3", section), ("4", f"4 {remedy}.")],
        refs=[("clause 3", "c3")],
    )
    expected = (True, "clause", (condition, "clause 3"))
    assert direct(facts) == {("perform", "suspend"): expected, ("file", "suspend"): expected}


@pytest.mark.parametrize(
    ("condition", "certain"),
    [
        ("If Pike fails to pay the rent due under clause 3", True),
        ("If Pike fails to pay the rent specified in clause 3", False),
    ],
)
def test_a_named_payment_in_a_clause_is_still_one_duty(condition, certain):
    section = "3 Pike shall pay the rent. Pike must return the keys."
    remedy = f"{condition}, Orla may take the deposit"
    facts = contract(
        f"{section} 4 {remedy}.",
        [
            duty("rent", "Pike shall pay the rent", "Pike", action="pay the rent"),
            duty("keys", "Pike must return the keys", "Pike"),
            duty("deposit", remedy, "Orla", kind="right", conditions=[condition]),
        ],
        clauses=[("3", section), ("4", f"4 {remedy}.")],
        refs=[("clause 3", "c3")],
    )
    assert direct(facts) == {("rent", "deposit"): (certain, "duty", (condition, "clause 3"))}


def test_a_chance_to_fix_a_breach_of_a_named_clause_is_not_a_penalty():
    section = "3 Pike must return the keys."
    failure = "If Pike breaches clause 3"
    remedy = f"{failure}, Pike has an opportunity to cure the breach"
    facts = contract(
        f"{section} 4 {remedy}.",
        [
            duty("keys", "Pike must return the keys", "Pike"),
            duty("cure", remedy, "Pike", kind="right", conditions=[failure]),
        ],
        clauses=[("3", section), ("4", f"4 {remedy}.")],
        refs=[("clause 3", "c3")],
    )
    assert not direct(facts)


@pytest.mark.parametrize(
    "condition",
    [
        "If Pike breaches the inspection obligations in clause 3",
        "If Pike fails to comply with clause 3 as to inspection",
    ],
)
def test_a_qualification_before_or_after_the_reference_limits_its_scope(condition):
    section = "3 Pike must conduct an inspection. Pike shall replace the keys."
    remedy = f"{condition}, Orla may withhold payment"
    facts = contract(
        f"{section} 4 {remedy}.",
        [
            duty("inspect", "Pike must conduct an inspection", "Pike"),
            duty("keys", "Pike shall replace the keys", "Pike"),
            duty("withhold", remedy, "Orla", kind="right", conditions=[condition]),
        ],
        clauses=[("3", section), ("4", f"4 {remedy}.")],
        refs=[("clause 3", "c3")],
    )
    assert direct(facts) == {("inspect", "withhold"): (True, "duty", (condition, "clause 3"))}


@pytest.mark.parametrize(
    "condition",
    ["If Pike is not in breach of clause 3", "If Pike has never violated clause 3"],
)
def test_a_denied_breach_of_a_clause_is_not_an_event(condition):
    section = "3 Pike must return the keys."
    remedy = f"{condition}, Orla shall refund the deposit"
    facts = contract(
        f"{section} 4 {remedy}.",
        [
            duty("keys", "Pike must return the keys", "Pike"),
            duty("refund", remedy, "Orla", conditions=[condition]),
        ],
        clauses=[("3", section), ("4", f"4 {remedy}.")],
        refs=[("clause 3", "c3")],
    )
    assert not list(build_graph(facts).edges("on_breach"))


def test_a_named_sum_excludes_other_sums_in_the_cited_clause():
    rent = "Pike shall pay rent"
    deposit = "Pike shall pay a deposit"
    section = f"3 {rent}. {deposit}."
    failure = "If Pike fails to pay the rent under clause 3"
    remedy = f"{failure}, Orla may change the locks"
    facts = contract(
        f"{section} 4 {remedy}.",
        [
            duty("rent", rent, "Pike", action="pay rent"),
            duty("deposit", deposit, "Pike", action="pay a deposit"),
            duty("locks", remedy, "Orla", kind="right", conditions=[failure]),
        ],
        clauses=[("3", section), ("4", f"4 {remedy}.")],
        refs=[("clause 3", "c3")],
    )
    assert direct(facts) == {("rent", "locks"): (True, "duty", (failure, "clause 3"))}


@pytest.mark.parametrize(
    "subject", ["foregoing representations or warranties", "preceding covenants"]
)
def test_breach_of_earlier_promises_cannot_apply_to_every_duty(subject):
    remedy = f"Pike shall indemnify Orla for any breach of the {subject}"
    facts = contract(
        f"Orla shall inspect the site. {remedy}. Pike must supply the records.",
        [
            duty("site", "Orla shall inspect the site", "Orla"),
            duty("cover", remedy, "Pike"),
            duty("records", "Pike must supply the records", "Pike"),
        ],
    )
    assert not any(e.attrs["scope"] == "agreement" for e in build_graph(facts).edges("on_breach"))


def joined_rules(target, *, tagged=True, excepted=False):
    a = "(a) insure the vessel"
    b = "(b) obtain a permit"
    shared = f"Pike shall {a} and {b}"
    section = f"3 {shared}."
    condition = f"If Pike breaches clause {target}"
    refs = [(f"clause {target}", f"c{target}")]
    if excepted:
        condition += " except clause 3(a)"
        refs.append(("clause 3(a)", "c3(a)"))
    remedy = f"{condition}, Orla may terminate this Agreement"
    duties = [
        duty("cover", shared, "Pike", action="insure the vessel"),
        duty("permit", shared, "Pike", action="obtain a permit"),
    ]
    if tagged:
        duties.append(duty("end", remedy, "Orla", kind="right", conditions=[condition]))
    return contract(
        f"{section} 4 {remedy}.",
        duties,
        clauses=[("3", section), ("3(a)", a, "c3"), ("3(b)", b, "c3"), ("4", f"4 {remedy}.")],
        refs=refs,
    )


@pytest.mark.parametrize("tagged", [True, False])
@pytest.mark.parametrize(
    ("target", "expected"), [("3(a)", {"cover"}), ("3(b)", {"permit"}), ("3", {"cover", "permit"})]
)
def test_a_cited_list_item_follows_its_own_action_even_with_a_shared_quotation(
    target, expected, tagged
):
    facts = joined_rules(target, tagged=tagged)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    if tagged:
        edges = graph.into("end", "on_breach")
        assert {e.source for e in edges} == expected
        assert all(e.attrs["certain"] for e in edges)
        assert all(graph.quote(e.evidence[1]) == f"clause {target}" for e in edges)
    assert {
        d for d in ("cover", "permit") if any(c.stated for c in describe(graph, d).consequences)
    } == expected
    for d in ("cover", "permit"):
        assert describe(graph, d).quote.text.startswith("Pike shall")


@pytest.mark.parametrize("tagged", [True, False])
def test_an_excepted_list_item_remains_excluded_even_with_a_shared_quotation(tagged):
    facts = joined_rules("3", tagged=tagged, excepted=True)
    graph = build_graph(facts)
    if tagged:
        assert [e.source for e in graph.into("end", "on_breach")] == ["permit"]
    assert not describe(graph, "cover").consequences
    assert any(c.stated for c in describe(graph, "permit").consequences)


def restraint(
    *,
    phrase="seek an injunction to restrain Pike from violating this covenant",
    modal="may",
    reference=None,
    extra="",
    separated=False,
):
    handoff = "Orla must supply the customer list"
    forbidden = "Pike must not solicit the listed customers"
    grant = f"Orla {modal} {phrase}"
    first = f"2 {handoff}. {forbidden}."
    second = f"{extra + '. ' if extra else ''}{grant}."
    clauses = [("2", first), ("3", second)] if separated else [("2", f"{first} {second}")]
    norms = [
        duty("list", handoff, "Orla"),
        duty("ban", forbidden, "Pike", kind="prohibition"),
        duty("stop", grant, "Orla", kind="permission", action=phrase),
    ]
    if extra:
        kind = "prohibition" if "not" in extra else "obligation"
        norms.append(duty("other", extra, "Pike", kind=kind))
    return contract(
        f"{first} {second}",
        norms,
        clauses=clauses,
        refs=[("this covenant", reference)] if reference else [],
    )


@pytest.mark.parametrize("reference", [None, "c2"])
@pytest.mark.parametrize(
    ("grant", "event"),
    [
        ("seek an injunction to ", "restrain Pike from violating this covenant"),
        ("apply for an injunction ", "enjoining Pike from breaching this covenant"),
        (
            "obtain injunctive relief for the purpose of ",
            "preventing Pike from violating this covenant",
        ),
    ],
)
def test_restraint_names_the_party_to_the_restriction(grant, event, reference):
    facts = restraint(phrase=grant + event, reference=reference)
    assert direct(facts) == {
        ("ban", "stop"): (True, "duty", (event, "Pike must not solicit the listed customers"))
    }
    (answer,) = describe(build_graph(facts), "ban").consequences
    assert answer.stated
    assert answer.quote.text == f"Orla may {grant}{event}"


@pytest.mark.parametrize(
    "changes",
    [
        {"phrase": "seek an injunction to restrain Orla from violating this covenant"},
        {"phrase": "seek an injunction to restrain a vendor from violating this covenant"},
        {"phrase": "discuss restraining Pike from violating this covenant"},
        {
            "phrase": "seek injunctive relief to restrain Pike from violating this covenant",
            "modal": "shall not",
        },
        {"extra": "Pike shall not copy the list"},
        {"extra": "Pike shall return the list"},
        {"separated": True},
    ],
)
def test_restraint_does_not_expand_to_all_covenants_or_earlier_sections(changes):
    facts = restraint(reference="c2", **changes)
    assert direct(facts) == {}
    graph = build_graph(facts)
    for item in facts.norms:
        assert not any(c.stated for c in describe(graph, item.id).consequences)


def test_incomplete_grant_is_available_for_review_only():
    facts = restraint(phrase="seek an injunction to restrain Pike from violating this covenant (")
    (suggestion,) = describe(build_graph(facts), "ban").consequences
    assert suggestion.duty == "stop"
    assert not suggestion.stated
