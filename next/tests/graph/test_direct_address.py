# SPDX-License-Identifier: MIT
"""Direct instructions supported by two statements naming the same reader."""

import re
from dataclasses import replace

import pytest

from lexnext.graph import ContractGraph, Facts, Query, Term, build_graph, find
from lexnext.graph.who import Parties

from .helpers import at, clause, norm, party

_INTRO = "Mica Stone and Fox Cove agree."
_ASSIGN = "It is your responsibility as the original Installer to store the keys."
_REFERENCE = "We may recover the keys from you as the original Installer."
_ORDER = "You must record their return."


def _order(
    words=_ORDER,
    bearer="You",
    *,
    kind="obligation",
    prefix=_INTRO,
    assignment=_ASSIGN,
    reference=_REFERENCE,
):
    text = " ".join((prefix, assignment, reference, words))
    installer = party(text, "m", "Mica Stone", "Installer")
    customer = party(text, "f", "Fox Cove", "Owner")
    return Facts(
        doc="keys",
        text=text,
        parties=(
            replace(installer, mentions=tuple(m.span() for m in re.finditer("Installer", text))),
            replace(customer, mentions=tuple(m.span() for m in re.finditer("Owner", text))),
        ),
        norms=(norm(text, "order", words, kind=kind, bearer=bearer),),
    )


@pytest.mark.parametrize(
    ("words", "bearer", "kind"),
    [
        (_ORDER, "You", "obligation"),
        ("On request, you shall report losses.", "you", "obligation"),
        ("However you must send us copies.", "However you", "obligation"),
        ("You will be required to sign.", "You", "obligation"),
        ("You are expected to return all keys.", "You", "obligation"),
        ("You cannot sell the keys.", "You", "prohibition"),
        ("You may not cut copies.", "You", "prohibition"),
    ],
)
def test_direct_instruction_quotes_the_bearer_and_both_identifying_statements(words, bearer, kind):
    facts = _order(words, bearer, kind=kind)
    graph = ContractGraph.from_json(build_graph(facts).to_json())
    (edge,) = graph.out("order", "bound")
    assert (edge.target, edge.rule) == ("m", "addressed")
    assert [graph.quote(s) for s in edge.evidence] == [
        bearer,
        "It is your responsibility as the original Installer",
        "you as the original Installer",
    ]
    assert [m.duty for m in find(graph, Query(party="m")).matches] == ["order"]
    assert not find(graph, Query(party="f"))
    assert Parties(facts).lookup("you") is None
    assert not Parties(facts).resolve(facts.norms[0].bearer, ()).parties


def test_the_declaration_overrides_a_previous_actor_and_keeps_its_own_evidence():
    first = "Fox Cove must send the keys."
    facts = _order(prefix=f"{_INTRO} {first}")
    text = facts.text
    graph = build_graph(
        replace(
            facts,
            norms=(
                norm(text, "send", first, bearer="Fox Cove"),
                norm(text, "store", _ASSIGN, bearer="It", action="store the keys"),
                *facts.norms,
            ),
        )
    )
    (edge,) = graph.out("store", "bound")
    assert (edge.target, edge.rule) == ("m", "responsibility")
    assert [graph.quote(s) for s in edge.evidence] == [
        "It is your responsibility as the original Installer"
    ]


def test_scope_starts_at_the_party_introduction_and_ends_at_the_first_attachment():
    early = "You must register."
    body = "You shall apply."
    words = "Appendix A. You must keep copies."
    facts = _order(words, prefix=f"{early} {_INTRO} {body}")
    text = facts.text
    graph = build_graph(
        replace(
            facts,
            clauses=(clause(text, "Appendix A", words),),
            norms=(
                norm(text, "early", early, bearer="You"),
                norm(text, "body", body, bearer="You"),
                *facts.norms,
            ),
        )
    )
    assert [(e.source, e.target) for e in graph.edges("bound")] == [("body", "m")]


@pytest.mark.parametrize(
    ("assignment", "reference"),
    [
        ("", _REFERENCE),
        (_ASSIGN, ""),
        (_ASSIGN, _ASSIGN),
        (_ASSIGN, "We may charge you as the original Owner."),
        (_ASSIGN, "We may charge you as the Installer."),
        (_ASSIGN, "We may charge you as the original Installer's agent."),
        (_ASSIGN, "We may charge you as the original Installer or Owner."),
        (_ASSIGN, f"{_REFERENCE} We also address you as the Auditor."),
        (_ASSIGN, f"{_REFERENCE} The word “you” means the Owner."),
        (_ASSIGN, f"She said “{_REFERENCE}”"),
        (f"If {_ASSIGN}", _REFERENCE),
        (f"He wrote “{_ASSIGN}”", _REFERENCE),
        ("It might be your responsibility as the original Installer to sign.", _REFERENCE),
    ],
)
def test_competing_or_incomplete_identifications_leave_the_reader_unresolved(assignment, reference):
    facts = _order(assignment=assignment, reference=reference)
    assert not build_graph(facts).out("order", "bound")


@pytest.mark.parametrize(
    ("words", "bearer", "kind"),
    [
        ("You may be required to pay.", "You", "right"),
        ("You must be notified.", "You", "right"),
        ("You must not be evicted.", "You", "prohibition"),
        ("Your agent must return the keys.", "Your agent", "obligation"),
        ("You and a witness must attend.", "You", "obligation"),
        ("She said “You must sign.”", "You", "obligation"),
        ("Her note says:\nYou must sign.", "You", "obligation"),
        ("Holly, you must sign.", "you", "obligation"),
        ("A note asks whether you must sign.", "you", "obligation"),
        ("The clerk informed you. She must sign.", "you", "obligation"),
    ],
)
def test_a_bare_pronoun_does_not_assign_other_peoples_duties(words, bearer, kind):
    assert not build_graph(_order(words, bearer, kind=kind)).out("order", "bound")


def test_both_mentions_must_be_tagged_to_a_unique_name():
    facts = _order()
    installer, customer = facts.parties
    for pair in (
        (replace(installer, mentions=installer.mentions[:1]), customer),
        (installer, replace(customer, aliases=("Installer",))),
        (installer, replace(customer, mentions=installer.mentions)),
    ):
        assert not build_graph(replace(facts, parties=pair)).out("order", "bound")


def test_an_explicit_alias_or_definition_has_priority():
    facts = _order()
    installer, customer = facts.parties
    party_alias = replace(customer, aliases=("you",))
    (edge,) = build_graph(replace(facts, parties=(installer, party_alias))).out("order", "bound")
    assert (edge.target, edge.rule) == ("f", "named")

    a, b = at(facts.text, _REFERENCE)
    term = Term(id="reader", term="You", start=a, end=b)
    assert not build_graph(replace(facts, terms=(term,))).out("order", "bound")


def test_a_role_identified_only_in_an_attachment_is_not_a_reader_of_the_contract():
    body = "You shall file a report."
    facts = _order(prefix=f"{_INTRO} {body}")
    text = facts.text
    attachment = clause(text, "Exhibit B", _REFERENCE)
    order = norm(text, "file", body, bearer="You")
    assert not build_graph(replace(facts, clauses=(attachment,), norms=(order,))).out(
        "file", "bound"
    )
