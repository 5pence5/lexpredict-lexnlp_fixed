# SPDX-License-Identifier: MIT
from dataclasses import replace

import pytest

from lexnext.graph import Facts, Term, ask, build_graph
from lexnext.graph.who import Parties

from .helpers import at, norm, party


@pytest.mark.parametrize("name", ["The Buyer", "THE BUYER", "The   Buyer"])
def test_a_party_with_an_initial_article_can_be_named_with_or_without_it(name):
    text = f"{name} and Orla agree. Buyer means {name}. The Buyer shall pay Orla."
    start, end = at(text, f"Buyer means {name}")
    facts = Facts(
        doc="deal",
        text=text,
        parties=(party(text, "b", name), party(text, "o", "Orla")),
        norms=(norm(text, "pay", "The Buyer shall pay Orla", bearer="The Buyer"),),
        terms=(Term(id="term", start=start, end=end, term="Buyer"),),
    )
    graph = build_graph(facts)
    assert [m.duty for m in ask(graph, "What must the Buyer do?").matches] == ["pay"]
    assert [e.target for e in graph.out("term", "names")] == ["b"]
    assert Parties(facts).lookup("the Buyer") == "b"


def test_dropping_an_article_cannot_give_a_shared_role_to_one_party():
    text = "Pike and Orla agree. The Supplier shall deliver the goods. Orla shall pack them."
    facts = Facts(
        doc="deal",
        text=text,
        parties=(party(text, "p", "Pike", "The Supplier"), party(text, "o", "Orla", "Supplier")),
        norms=(
            norm(text, "deliver", "The Supplier shall deliver the goods", bearer="The Supplier"),
            norm(text, "pack", "Orla shall pack them", bearer="Orla"),
        ),
    )
    graph = build_graph(facts)
    assert not graph.out("deliver", "bound")
    assert [e.target for e in graph.out("pack", "bound")] == ["o"]
    assert Parties(facts).lookup("Supplier") is None
    assert ask(graph, "What must the Supplier do?").query.ambiguous_party == "Supplier"


def _declarations(*sentences, alias="Operator", other="Orla Works", owner="Pike Tools, Inc."):
    duty = f"{alias} shall deliver the goods."
    text = f"{owner} and {other} agree. {' '.join(sentences)} {duty}"
    terms = []
    for i, sentence in enumerate(sentences):
        start, end = at(text, sentence)
        terms.append(Term(id=f"t{i}", start=start, end=end, term=alias))
    return Facts(
        doc="supply",
        text=text,
        parties=(party(text, "p", owner), party(text, "o", other)),
        terms=tuple(terms),
        norms=(norm(text, "deliver", duty, bearer=alias),),
    )


@pytest.mark.parametrize(
    "declaration",
    [
        'Pike Tools Inc., hereinafter referred to as "Operator"',
        "PIKE, TOOLS INC. (hereafter called \u2018the Operator\u2019)",
        "Pike Tools, Inc., hereinafter known as the “Operator”",
        "The Pike Tools, Inc. (hereinafter\n\n\u2018Operator\u2019).",
    ],
)
def test_a_quoted_declaration_can_give_a_party_another_name(declaration):
    facts = _declarations(declaration)
    graph = build_graph(facts)
    assert facts.parties[0].aliases == ()
    assert graph.node("p").attrs["aliases"] == ("Operator",)
    (edge,) = graph.out("t0", "names")
    assert edge.target == "p"
    assert graph.quote(edge.evidence[0]) == declaration
    assert [e.target for e in graph.out("deliver", "bound")] == ["p"]
    assert [m.duty for m in ask(graph, "What must the Operator do?").matches] == ["deliver"]


@pytest.mark.parametrize(
    "declaration",
    [
        'Pike Tools, hereinafter called "Operator"',
        'Pike Tools Holdings, Inc., hereinafter called "Operator"',
        'Pike Tools Inc. and Orla Works, hereinafter called "Operator"',
        'Pike Tools Inc. agrees. Orla Works, hereinafter called "Operator"',
        'Pike Tools Inc., as reported by Orla Works, hereinafter called "Operator"',
        'Pike Tools Inc., hereinafter called "Another Company"',
        'Pike Tools Inc., hereinafter called "Operator" only for this appendix',
        'Pike Tools Inc., hereinafter called "Operator',
        'Pike Tools Inc., hereinafter called "Operator”',
        'Pike Tools Inc. (hereinafter called "Operator"',
        'Pike Tools Inc., hereinafter called "Operator")',
    ],
)
def test_a_partial_or_malformed_declaration_cannot_name_an_actor(declaration):
    graph = build_graph(_declarations(declaration))
    assert not graph.out("t0", "names")
    assert not graph.out("deliver", "bound")


@pytest.mark.parametrize("alias", ["Ltd", "Agreement", "AB", "The Parties"])
def test_short_or_generic_labels_are_not_added_to_a_party(alias):
    facts = _declarations(f'Pike Tools Inc., hereinafter called "{alias}"', alias=alias)
    assert Parties(facts).lookup(alias) is None


def test_a_generic_owner_or_colliding_full_name_cannot_support_a_new_name():
    sentence = 'Pike Tools Inc., hereinafter called "Operator"'
    for facts in (
        _declarations(sentence, other="Pike Tools Inc."),
        _declarations('Buyer, hereinafter called "Operator"', owner="Buyer"),
        _declarations(sentence, "Operator means whoever runs the equipment."),
    ):
        graph = build_graph(facts)
        assert not graph.out("t0", "names")
        assert not graph.out("deliver", "bound")


def test_different_owners_of_the_same_declared_role_require_clarification():
    graph = build_graph(
        _declarations(
            'Pike Tools Inc., hereinafter called "Operator"',
            'Orla Works, hereinafter called "the Operator"',
        )
    )
    assert not graph.out("deliver", "bound")
    assert not tuple(graph.edges("names"))
    answer = ask(graph, "What must the Operator do?")
    assert answer.query.ambiguous_party == "Operator"
    assert not answer.matches


def test_a_declaration_cannot_take_a_role_already_given_to_another_party():
    facts = _declarations('Pike Tools Inc., hereinafter called "Operator"')
    pike, orla = facts.parties
    graph = build_graph(replace(facts, parties=(pike, replace(orla, aliases=("Operator",)))))
    assert not graph.out("t0", "names")
    assert not graph.out("deliver", "bound")
    assert ask(graph, "What must the Operator do?").query.ambiguous_party == "Operator"


@pytest.mark.parametrize(
    ("subject", "bearer"),
    [("Tenant(s)", "Tenant"), ("Pike, Inc.", "Pike"), ("Pike Works Ltd", "Pike Works")],
)
def test_a_bearer_can_end_at_a_shorter_unambiguous_name(subject, bearer):
    duty = f"The {subject} must maintain the premises."
    text = f"{subject} and Orla agree. {duty}"
    facts = Facts(
        doc="lease",
        text=text,
        parties=(party(text, "p", subject, bearer), party(text, "o", "Orla")),
        norms=(norm(text, "maintain", duty, bearer=f"The {bearer}"),),
    )
    assert [e.target for e in build_graph(facts).out("maintain", "bound")] == ["p"]


@pytest.mark.parametrize("alias", [(), ("Tenant",)])
def test_a_bearer_cut_between_two_different_names_is_left_unassigned(alias):
    duty = "The Tenant(s) must sign."
    text = f"Orla and Pike agree. {duty}"
    graph = build_graph(
        Facts(
            doc="lease",
            text=text,
            parties=(
                party(text, "p", "Pike", "Tenant(s)", *alias),
                party(text, "o", "Orla", "Tenant"),
            ),
            norms=(norm(text, "sign", duty, bearer="The Tenant"),),
        )
    )
    assert not graph.out("sign", "bound")


@pytest.mark.parametrize(
    ("predicate", "expected"),
    [
        ("cannot be evicted", []),
        ("must not be charged a fee by Pike", ["p"]),
        ("may not be unfairly dismissed by Pike", ["p"]),
        ("shall not be entitled to a rebate", ["o"]),
        ("may not be permitted to sublet", ["o"]),
        ("must not charge a fee", ["o"]),
    ],
)
def test_the_person_protected_by_a_ban_is_not_the_one_who_must_observe_it(predicate, expected):
    duty = f"The Tenant(s) {predicate}."
    text = f"Orla and Pike agree. {duty}"
    graph = build_graph(
        Facts(
            doc="lease",
            text=text,
            parties=(party(text, "o", "Orla", "Tenant", "Tenant(s)"), party(text, "p", "Pike")),
            norms=(norm(text, "n", duty, bearer="The Tenant", kind="prohibition"),),
        )
    )
    assert [e.target for e in graph.out("n", "bound")] == expected


def test_one_passive_ban_cannot_change_the_actor_of_a_second_action():
    text = "Orla cannot be evicted by Pike and must not sublet the premises."
    graph = build_graph(
        Facts(
            doc="lease",
            text=text,
            parties=(party(text, "o", "Orla"), party(text, "p", "Pike")),
            norms=tuple(
                norm(text, key, text, bearer="Orla", action=action, kind="prohibition")
                for key, action in (("ban", "be evicted by Pike"), ("let", "sublet the premises"))
            ),
        )
    )
    assert [e.target for e in graph.out("ban", "bound")] == ["p"]
    assert [e.target for e in graph.out("let", "bound")] == ["o"]


@pytest.mark.parametrize("other", ["Supplier", "The Supplier"])
def test_two_parties_claiming_the_same_mention_cannot_be_settled_by_order(other):
    text = "Orla and Pike agree. The Supplier must sign."
    parties = tuple(
        replace(party(text, key, name, "Supplier"), mentions=(at(text, mention),))
        for key, name, mention in (("o", "Orla", "Supplier"), ("p", "Pike", other))
    )
    facts = Facts(
        doc="deal",
        text=text,
        parties=parties,
        norms=(norm(text, "sign", "The Supplier must sign", bearer="The Supplier"),),
    )
    for order in (parties, parties[::-1]):
        graph = build_graph(replace(facts, parties=order))
        assert not graph.out("sign", "bound")


def test_a_shared_recipient_does_not_hide_the_subject_of_a_condition():
    condition = "If either party notifies the Supplier"
    text = f"Orla and Pike agree. {condition}, it must pay."
    facts = Facts(
        doc="deal",
        text=text,
        parties=(party(text, "o", "Orla", "Supplier"), party(text, "p", "Pike", "Supplier")),
    )
    assert Parties(facts).subject(at(text, condition)).parties == ("o", "p")


def test_a_party_named_by_its_role_is_not_every_party():
    condition = "If the Receiving Party fails to give notice"
    text = f"Orla and Pike agree. {condition}, it must pay."
    facts = Facts(
        doc="deal",
        text=text,
        parties=(party(text, "o", "Orla", "The Receiving Party"), party(text, "p", "Pike")),
        norms=(norm(text, "pay", "it must pay", bearer="it"),),
    )
    assert [e.target for e in build_graph(facts).out("pay", "bound")] == ["o"]


@pytest.mark.parametrize(
    ("lead", "bearer"),
    [
        ("The Supplier agrees that", "it"),
        ("If the Supplier fails to notify the Buyer,", "it"),
        ("If the Supplier refuses,", "the other party"),
    ],
)
def test_a_shared_name_blocks_looking_further_back_for_a_pronoun(lead, bearer):
    text = f"Orla and Pike agree. The Buyer shall pay. {lead} {bearer} shall deliver."
    facts = Facts(
        doc="deal",
        text=text,
        parties=(
            party(text, "o", "Orla", "The Supplier"),
            party(text, "p", "Pike", "Supplier"),
            party(text, "b", "Buyer"),
        ),
        norms=(
            norm(text, "pay", "The Buyer shall pay", bearer="The Buyer"),
            norm(text, "deliver", f"{bearer} shall deliver", bearer=bearer),
        ),
    )
    graph = build_graph(facts)
    assert [e.target for e in graph.out("pay", "bound")] == ["b"]
    assert not graph.out("deliver", "bound")


@pytest.mark.parametrize("actor", ["The Buyer Data", "The Buyer's employees"])
def test_an_article_does_not_turn_a_partys_property_or_staff_into_the_party(actor):
    text = f"Orla agrees. {actor} must stay here."
    facts = Facts(
        doc="deal",
        text=text,
        parties=(party(text, "o", "Orla", "The Buyer"),),
        norms=(norm(text, "stay", f"{actor} must stay here", bearer=actor),),
    )
    assert not build_graph(facts).out("stay", "bound")


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("we/us/our", "you/your"),
        ("We / Us / Our", "You / Your"),
        ("we, us and our", "you or your"),
    ],
)
def test_pronouns_listed_together_as_a_party_alias(first, second):
    text = (
        f"Between Pike ({first}) and Orla ({second}). "
        "We shall inspect the work. Then you shall pay us. Your team shall assist."
    )
    facts = Facts(
        doc="deal",
        text=text,
        parties=(party(text, "p", "Pike", first), party(text, "o", "Orla", second)),
        norms=(
            norm(text, "see", "We shall inspect the work", bearer="We"),
            norm(text, "pay", "you shall pay us", bearer="you", counterparties=("us",)),
            norm(text, "help", "Your team shall assist", bearer="Your team"),
        ),
    )
    graph = build_graph(facts)
    assert {(e.source, e.target) for e in graph.edges("bound")} == {("see", "p"), ("pay", "o")}
    assert [e.target for e in graph.out("pay", "owed_to")] == ["p"]
    assert [m.duty for m in ask(graph, "What must Orla do?").matches] == ["pay"]


def test_a_role_and_its_pronouns_in_the_same_introduction():
    text = (
        "This agreement is between you (Customer or you) and Pike Limited of Bristol "
        "(Provider, us or we). You shall pay us. We must provide support."
    )
    facts = Facts(
        doc="deal",
        text=text,
        parties=(
            party(text, "c", "Customer"),
            replace(party(text, "p", "Pike Limited", "Provider"), mentions=(at(text, "Provider"),)),
        ),
        norms=(
            norm(text, "pay", "You shall pay us", bearer="You", counterparties=("us",)),
            norm(text, "help", "We must provide support", bearer="We"),
        ),
    )
    graph = build_graph(facts)
    assert {(e.source, e.target) for e in graph.edges("bound")} == {("pay", "c"), ("help", "p")}
    assert [e.target for e in graph.out("pay", "owed_to")] == ["p"]


@pytest.mark.parametrize("alias", ["We/you", "us/Acme", "Provider/Supplier", "you and us"])
def test_mixed_names_are_not_pronoun_declarations(alias):
    text = f"Pike ({alias}). We must agree. You must agree. The Supplier must agree."
    facts = Facts(doc="deal", text=text, parties=(party(text, "p", "Pike", alias),))
    for phrase in ("We must", "You must", "The Supplier"):
        assert not Parties(facts).resolve(at(text, phrase)).parties


@pytest.mark.parametrize("lead", ["Pike supplies a dinner. ", ""])
def test_a_choice_is_not_a_party_declaration(lead):
    text = f"{lead}Either recipient (Pike or you) may attend. You must pay."
    again = text.index("Pike or")
    pike = replace(party(text, "p", "Pike"), mentions=((again, again + 4),))
    facts = Facts(doc="deal", text=text, parties=(pike,))
    assert not Parties(facts).resolve(at(text, "You must")).parties


def test_disputed_pronouns_stay_unknown():
    text = "Pike (we/us) and Orla (we, us and our) agree. We must pay."
    facts = Facts(
        doc="deal",
        text=text,
        parties=(party(text, "p", "Pike", "we/us"), party(text, "o", "Orla", "we, us and our")),
    )
    assert not Parties(facts).resolve(at(text, "We must")).parties


def test_we_both_names_the_two_sides_and_ignores_other_people():
    text = "Pike (we/us) and Orla (you/your) engage Halden. We both agree to apply US law."
    facts = Facts(
        doc="deal",
        text=text,
        parties=(
            party(text, "p", "Pike", "we/us"),
            party(text, "o", "Orla", "you/your"),
            party(text, "h", "Halden"),
        ),
    )
    people = Parties(facts)
    assert people.resolve(at(text, "We both")).parties == ("p", "o")
    assert not people.resolve(at(text, "US law")).parties
