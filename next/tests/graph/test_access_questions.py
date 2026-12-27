# SPDX-License-Identifier: MIT
"""Sharing a login is distinct from withholding it and from another person's use."""

from dataclasses import replace

import pytest

from lexnext.graph import Facts, Query, Reference, Term, ask, build_graph, find, read_question

from .helpers import at, clause, norm, party

_DEFINITION = '"Authorized User" means a member of staff issued a login.'
_ALLOW = "permit anyone other than an Authorized User to access the platform"


def licence(action=_ALLOW, *, definition=_DEFINITION, beside="modify the software", shared=False):
    first = f"(i) {beside}; or"
    second = f"(ii) {action}."
    section = f"2. Irwell must not\n{first}\n{second}"
    trigger = "If Irwell breaches Section 2"
    remedy = f"{trigger}, Narra may suspend access."
    text = f"""Agreement between Irwell and Narra.
1. {definition}
{section}
3. Irwell must deactivate logins promptly.
4. Narra must not share a login with any other person.
5. {remedy}"""
    start, end = at(text, definition)
    term = Term(
        id="t",
        term="Authorized User",
        start=start,
        end=end,
        uses=(at(text, "Authorized User", end),) if "Authorized User" in action else (),
    )
    start, end = at(text, "Section 2")
    actor = at(text, "Irwell", text.index(section))
    return build_graph(
        Facts(
            doc="licence",
            text=text,
            parties=(
                party(text, "i", "Irwell", "Customer"),
                party(text, "n", "Narra", "Customer" if shared else "Supplier"),
            ),
            clauses=(
                clause(text, "2", section),
                clause(text, "2(i)", first, parent="c2"),
                clause(text, "2(ii)", second, parent="c2"),
                clause(text, "5", remedy),
            ),
            terms=(term,),
            references=(Reference(id="ref", start=start, end=end, targets=("c2",)),),
            norms=(
                replace(
                    norm(text, "beside", first, action=beside, kind="prohibition"), bearer=actor
                ),
                replace(norm(text, "ban", second, action=action, kind="prohibition"), bearer=actor),
                norm(text, "stop", "Irwell must deactivate logins promptly", bearer="Irwell"),
                norm(
                    text,
                    "other",
                    "Narra must not share a login with any other person",
                    bearer="Narra",
                    action="share a login with any other person",
                    kind="prohibition",
                ),
                norm(
                    text,
                    "suspend",
                    remedy,
                    bearer="Narra",
                    action="suspend access",
                    kind="permission",
                    conditions=(trigger,),
                ),
            ),
        )
    )


@pytest.mark.parametrize(
    "question",
    [
        "Our team shared a password with a third party. Could we lose access?",
        "One of our staff gave their login to an external contractor. What happens?",
        "What happens if the Customer shares a login with an outsider?",
        "What if we give a third party our login details?",
        "What if we let an outside consultant use our login?",
        "Could we lose our license for sharing a password with an external auditor?",
        "Can we lose the licence if we share a login with an unauthorized person?",
        "If Irwell lends a login to someone outside the company, what happens?",
    ],
)
def test_relevant_access_control_requires_checking_authorisation_and_actual_use(question):
    graph = licence()
    answer = ask(graph, question, asked_by="i")
    assert answer.query == read_question(graph, question, asked_by="i")
    assert answer.query.party == "i"
    assert answer.query.kinds == {"prohibition"}
    assert answer.query.consequences
    assert [m.duty for m in answer.matches] == ["ban"]
    match = answer.matches[0]
    assert any("authorised and actually used" in n for n in match.notes)
    assert [c.duty for c in match.consequences] == ["suspend"]
    assert find(graph, Query.from_json(answer.query.to_json())) == answer


@pytest.mark.parametrize(
    ("object_name", "definition", "fits"),
    [
        ("software", _DEFINITION, True),
        ("online service", _DEFINITION, True),
        ("equipment", _DEFINITION, False),
        ("warehouse", _DEFINITION, False),
        ("software", '"Authorized User" means a member of staff.', False),
        ("software", '"Authorized User" means a person not issued a login.', False),
        ("software", '"Authorized User" means a person who has never been given a login.', False),
    ],
)
def test_use_it_needs_a_digital_object_and_a_credential_definition(object_name, definition, fits):
    graph = licence(
        "let anyone who is not an Authorized User use it",
        beside=f"copy the {object_name}",
        definition=definition,
    )
    answer = ask(graph, "We lent our login to an outsider. Could we lose access?", asked_by="i")
    assert [m.duty for m in answer.matches] == (["ban"] if fits else [])


@pytest.mark.parametrize(
    "question",
    [
        "What happens if we share our login?",
        "What happens if we give a login to an approved employee?",
        "What if we share a login with an authorized user?",
        "What if the Customer shares a login with the Supplier?",
        "What if we share a password with a colleague?",
        "What if we share login history with an outside reviewer?",
        "What if we share our password expiry reports with an outsider?",
        "What happens if we fail to share a password with an outsider?",
        "What happens if Narra shares a password with an outsider?",
        "What if a stranger shares a login with an outsider?",
    ],
)
def test_do_not_infer_unauthorised_access(question):
    graph = licence()
    answer = ask(graph, question, asked_by="i")
    assert "ban" not in {m.duty for m in answer.matches + answer.unnamed}


@pytest.mark.parametrize(
    ("action", "fits"),
    [
        ("share a password or login with anyone else", True),
        ("disclose login details to third parties", True),
        ("share credentials with an external researcher", True),
        ("share credentials with an external auditor", False),
        ("share an account", False),
        ("share a password", False),
        ("share login records with third parties", False),
        ("share a login history report", False),
        ("allow unauthorized users to access the platform logs", False),
        ("permit anyone other than an Authorized User to access the warehouse", False),
    ],
)
def test_match_the_credential_and_class_of_recipient(action, fits):
    graph = licence(action)
    answer = ask(graph, "What if we share a login with an outside researcher?", asked_by="i")
    assert [m.duty for m in answer.matches] == (["ban"] if fits else [])


def test_an_ambiguous_actor_never_searches_all_parties():
    graph = licence(shared=True)
    answer = ask(graph, "What if the Customer shares a login with an outsider?", asked_by="i")
    assert answer.query.ambiguous_party == "the Customer"
    assert not answer.matches + answer.unnamed


def test_withholding_a_password_is_the_opposite_of_sharing_it():
    rule = "share a password with someone else"
    duty = f"Birch must {rule}."
    ban = f"Wren must not {rule}."
    text = duty + " " + ban
    graph = build_graph(
        Facts(
            doc="passwords",
            text=text,
            parties=(party(text, "b", "Birch"), party(text, "w", "Wren")),
            norms=(
                norm(text, "give", duty, bearer="Birch", action=rule),
                norm(text, "keep", ban, bearer="Wren", action=rule, kind="prohibition"),
            ),
        )
    )
    for event in ("never shared", "failed to share", "did not share", "forgot to share"):
        question = f"What happens if we {event} a password with a third party?"
        assert [m.duty for m in ask(graph, question).matches] == ["give"]
    assert [m.duty for m in ask(graph, "What if we share a password?").matches] == ["keep"]


@pytest.mark.parametrize(
    ("item", "wanted"), [("password", ["stop"]), ("password reset notice", []), ("login", [])]
)
def test_unlinked_failures_must_describe_the_same_transfer(item, wanted):
    trigger = f"If Birch fails to share a {item} with a third party"
    text = f"{trigger}, Wren may suspend access."
    graph = build_graph(
        Facts(
            doc="access",
            text=text,
            parties=(party(text, "b", "Birch"), party(text, "w", "Wren")),
            norms=(
                norm(
                    text,
                    "stop",
                    text,
                    kind="permission",
                    bearer="Wren",
                    conditions=(trigger,),
                    action="suspend access",
                ),
            ),
        )
    )
    answer = ask(graph, "What if Birch fails to share a password with an outsider?")
    assert [m.duty for m in answer.matches] == wanted
    assert not ask(graph, "What if Birch shares a password with an outsider?").matches
