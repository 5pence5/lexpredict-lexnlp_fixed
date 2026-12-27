# SPDX-License-Identifier: MIT
import pytest

from lexnext.graph import Facts, ask, build_graph, find, read_question
from lexnext.graph.words import content

from .helpers import norm, party


@pytest.fixture(scope="module")
def graph():
    rows = [
        ("pay", "obligation", "Orla shall pay the fee."),
        ("keep", "obligation", "Orla shall keep insurance."),
        ("help", "permission", "Orla may help with testing."),
        ("see", "right", "Orla is entitled to inspect the site."),
        ("sell", "prohibition", "Orla shall not sell the goods."),
        ("sign", "exemption", "Orla need not sign the report."),
        ("pack", "obligation", "Pike shall pack the goods."),
    ]
    text = " ".join(row[2] for row in rows)
    return build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=(party(text, "o", "Orla"), party(text, "p", "Pike")),
            norms=tuple(
                norm(text, key, quote, kind=kind, bearer=quote.split()[0])
                for key, kind, quote in rows
            ),
        )
    )


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        ("What must Orla do?", {"pay", "keep"}),
        ("What are the obligations of Orla?", {"pay", "keep"}),
        ("Which duties fall on Orla?", {"pay", "keep"}),
        ("Which responsibilities apply to me?", {"pay", "keep"}),
        ("Which tasks fall to us?", {"pay", "keep"}),
        ("Which obligations bind Pike?", {"pack"}),
        ("Which jobs land on Pike?", {"pack"}),
        ("What insurance duties apply to Orla?", {"keep"}),
        ("What is required of Orla?", {"pay", "keep"}),
        ("What must be done by Orla?", {"pay", "keep"}),
        ("What are Orla's insurance duties?", {"keep"}),
        ("Who must pay the fee?", {"pay"}),
        ("What are my responsibilities?", {"pay", "keep"}),
        ("What are Orla's rights?", {"help", "see"}),
        ("What permissions apply to Orla?", {"help", "see"}),
        ("Which actions are permitted for Orla?", {"help", "see"}),
        ("What may Orla do?", {"help", "see"}),
        ("What is permitted for Orla?", {"help", "see"}),
        ("What is Orla entitled to do?", {"help", "see"}),
        ("What are our rights and obligations?", {"pay", "keep", "help", "see"}),
        ("What is Orla barred from doing?", {"sell"}),
        ("What are Orla's prohibitions?", {"sell"}),
        ("Which prohibitions apply to Orla?", {"sell"}),
        ("Which actions are forbidden for Orla?", {"sell"}),
        ("What is Orla required not to do?", {"sell"}),
        ("What is Orla not permitted to do?", {"sell"}),
        ("What is Orla never permitted to do?", {"sell"}),
        ("What must Orla never do?", {"sell"}),
        ("What is prohibited for Orla?", {"sell"}),
        ("What must never be done by Orla?", {"sell"}),
        ("What is Orla never allowed to do?", {"sell"}),
        ("What is Orla never entitled to do?", {"sell"}),
        ("What is Orla required never to do?", {"sell"}),
        ("What may Orla never do?", {"sell"}),
        ("Who is never permitted to sell the goods?", {"sell"}),
        ("Can Orla sell the goods?", {"sell"}),
        ("What is Orla not required to do?", {"sign"}),
        ("What is Orla exempt from doing?", {"sign"}),
        ("What is Orla exempt from signing?", {"sign"}),
        ("What are Orla's exemptions?", {"sign"}),
        ("List Orla's prohibitions and exemptions.", {"sell", "sign"}),
        ("What is Orla never required to do?", {"sign"}),
        ("What is not required of Orla?", {"sign"}),
        ("What is Orla never obligated to do?", {"sign"}),
        ("What does Orla never have to do?", {"sign"}),
        ("What does Orla never need to do?", {"sign"}),
        ("What need Orla never do?", {"sign"}),
        ("What doesn't Orla have to do?", {"sign"}),
        ("What is Orla not obliged to do?", {"sign"}),
        ("What need Orla not do?", {"sign"}),
        ("What are Pike's obligations?", {"pack"}),
    ],
)
def test_which_duties_are_requested_without_a_time_limit(graph, question, wanted):
    answer = ask(graph, question, asked_by="o")
    assert {m.duty for m in answer.matches} == wanted


def test_ordinary_subjects_survive(graph):
    assert "duti" in read_question(graph, "Who pays the import duties?").topic
    query = read_question(graph, "What must Orla do to obtain permission?")
    assert query.kinds == {"obligation"}
    assert content("permission") <= query.topic
    query = read_question(graph, "What must Orla report to obtain an exemption?")
    assert query.kinds == {"obligation"}
    assert query.topic == content("report obtain exemption")
    assert read_question(graph, "Which tasks must Orla report?").topic == content("tasks report")
    assert read_question(graph, "Which legal actions are forbidden for Orla?").topic == content(
        "legal actions"
    )


@pytest.mark.parametrize(
    "question",
    [
        "What is Pike never entitled to sell?",
        "What is Pike entitled to inspect?",
        "What is Pike not permitted to sell?",
        "What is Pike never required to sign?",
    ],
)
def test_asking_about_a_specific_party_never_returns_the_others_rights_or_bans(graph, question):
    answer = ask(graph, question)
    assert answer.query.party == "p"
    assert not answer.matches


def test_a_named_recipient_rules_out_other_parties():
    rebate = "Orla shall pay Pike a rebate."
    text = f"Halden agrees. {rebate}"
    graph = build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=(
                party(text, "o", "Orla"),
                party(text, "p", "Pike"),
                party(text, "h", "Halden"),
            ),
            norms=(norm(text, "pay", rebate, bearer="Orla", counterparties=("Pike",)),),
        )
    )
    assert not ask(graph, "Does Halden get a rebate?")
    question = "Does Pike get a rebate?"
    answer = ask(graph, question)
    assert answer.query == read_question(graph, question)
    assert [m.duty for m in answer.matches] == ["pay"]
    assert answer.matches[0].who == ("Orla",)


def test_a_party_name_does_not_remove_actions_or_part_of_a_topic():
    sale = "The Buyer shall sell the goods."
    pack = "The Buyer shall pack the tools."
    see = "The Seller shall inspect the goods."
    text = f"Pike Tools Ltd is the Buyer. {sale} {pack} {see}"
    graph = build_graph(
        Facts(
            doc="terms",
            text=text,
            parties=(party(text, "b", "Pike Tools Ltd", "Buyer"), party(text, "s", "Seller")),
            norms=(
                norm(text, "sale", sale, bearer="The Buyer"),
                norm(text, "pack", pack, bearer="The Buyer"),
                norm(text, "see", see, bearer="The Seller"),
            ),
        )
    )
    for question in (
        "What must the Buyer sell?",
        "What must Pike Tools Ltd sell to the Seller?",
        "What must the buyer sell to the seller?",
    ):
        answer = ask(graph, question)
        assert answer.query.party == "b"
        assert answer.query.topic == {"sell"}
        assert [m.duty for m in answer.matches] == ["sale"]
    answer = ask(graph, "What must Pike do with the tools?")
    assert answer.query.topic == content("tools")
    assert [m.duty for m in answer.matches] == ["pack"]
    assert not read_question(graph, "What must the Seller do?").topic


@pytest.mark.parametrize(
    ("name", "question", "expected"),
    [
        ("The Institute of Art and Design in West Orla", "What is {} required not to do?", "ban"),
        ("The Institute of Art and Design in West Orla", "What is {} permitted to do?", "may"),
        ("The Institute of Art and Design in West Orla", "What must {} never do?", "ban"),
        ("Never Late Ltd", "What must {} do?", "must"),
        ("Never Late Ltd", "What is {} never allowed to do?", "ban"),
        ("[Name of buyer]", "What is required of {}?", "must"),
        ("(Name of seller)", "What are {}'s obligations?", "must"),
    ],
)
def test_a_party_name_is_one_subject_whatever_its_length_or_punctuation(name, question, expected):
    duty = "Orla shall inspect the goods."
    ban = "Orla must not sell the goods."
    right = "Orla may keep the goods."
    text = f"{name} is called Orla. {duty} {ban} {right}"
    graph = build_graph(
        Facts(
            doc="sale",
            text=text,
            parties=(party(text, "o", name, "Orla"),),
            norms=(
                norm(text, "must", duty, bearer="Orla"),
                norm(text, "ban", ban, bearer="Orla", kind="prohibition"),
                norm(text, "may", right, bearer="Orla", kind="permission"),
            ),
        )
    )
    answer = ask(graph, question.format(name))
    assert answer.query.party == "o"
    assert not answer.query.consequences
    assert not answer.query.topic
    assert [m.duty for m in answer.matches] == [expected]


@pytest.mark.parametrize(
    "tail",
    [
        "when Pike never pays",
        "unless Pike is never required to deliver",
        "when Pike is not allowed to sell",
        "not later than 1 May",
        "not more than twice a year",
        "not only for the goods but also for the services",
    ],
)
def test_a_negative_outside_the_command_does_not_turn_it_into_a_ban(graph, tail):
    query = read_question(graph, f"What must Orla do {tail}?")
    assert query.kinds == {"obligation"}
    assert query.party == "o"


def test_the_question_keeps_both_the_ban_and_the_time_limit(graph):
    query = read_question(graph, "What must Orla never do not later than 30 days?")
    assert query.kinds == {"prohibition"}
    assert query.within is not None
    assert query.within.value == 30
    assert not query.topic
    direct = read_question(graph, "What must Orla do not later than 30 days?")
    assert direct.kinds == {"obligation"}
    assert direct.within == query.within


@pytest.fixture(scope="module")
def shared_name():
    rent = "Halden One shall pay the rent."
    grounds = "Halden Two shall maintain the grounds."
    text = f"{rent} {grounds}"
    return build_graph(
        Facts(
            doc="lease",
            text=text,
            parties=(
                party(text, "a", "Halden One", "Company", "Tenant"),
                party(text, "b", "Halden Two", "Company", "Owner"),
            ),
            norms=(
                norm(text, "rent", rent, bearer="Halden One"),
                norm(text, "grounds", grounds, bearer="Halden Two"),
            ),
        )
    )


@pytest.mark.parametrize(
    ("question", "name"),
    [
        ("What must Halden pay?", "Halden"),
        ("What must the Company do about the grounds?", "Company"),
        ("What are Halden's duties?", "Halden"),
        ("What are the obligations of the Company?", "Company"),
        ("What is not required of the Company?", "Company"),
        ("What is forbidden for Halden?", "Halden"),
        ("What duties fall to the Company?", "Company"),
        ("Which exemptions apply to Halden?", "Halden"),
        ("What must be done by Halden?", "Halden"),
        ("What must Halden do within 30 days?", "Halden"),
        ("What is the liability cap for Halden?", "Halden"),
        ("What do we owe the Company?", "Company"),
    ],
)
def test_a_shared_name_never_becomes_a_search_across_parties(shared_name, question, name):
    query = read_question(shared_name, question, asked_by="a")
    assert query.party is None
    assert query.ambiguous_party == name
    answer = ask(shared_name, question, asked_by="a")
    assert answer == find(shared_name, query)
    assert "more than one party" in answer.reason
    assert not answer.matches
    assert not answer.unnamed
    assert not answer.closest


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        ("What are Halden One's obligations?", "rent"),
        ("What must Halden Two do?", "grounds"),
        ("What must the Tenant do?", "rent"),
        ("What must the Owner do?", "grounds"),
        ("What is required of the Tenant?", "rent"),
        ("What are the duties for Halden Two?", "grounds"),
        ("Who must maintain the grounds?", "grounds"),
    ],
)
def test_a_full_name_or_role_still_works(shared_name, question, wanted):
    assert [m.duty for m in ask(shared_name, question).matches] == [wanted]


def test_a_longer_name_takes_precedence_for_caps_too(shared_name):
    query = read_question(shared_name, "What is the liability cap for Halden One?")
    assert query.party == "a"
    assert query.caps
    assert query.ambiguous_party is None


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        ("What is prohibited?", {"sell"}),
        ("What does the agreement prohibit?", {"sell"}),
        ("What actions are forbidden?", {"sell"}),
        ("Which activities are not allowed?", {"sell"}),
        ("What practices are banned?", {"sell"}),
        ("What must never be done?", {"sell"}),
        ("LIST ALL THE BANS!", {"sell"}),
        ("What is permitted under this contract?", {"see", "help"}),
        ("Under this agreement, what is allowed?", {"see", "help"}),
        ("What does this contract permit?", {"see", "help"}),
        ("What rights apply?", {"see", "help"}),
        ("What obligations are there?", {"pay", "keep", "pack"}),
        ("List all the duties.", {"pay", "keep", "pack"}),
        ("What are the exemptions?", {"sign"}),
        ("Show me all the prohibitions and exemptions.", {"sell", "sign"}),
        ("List the rights, prohibitions, and exemptions.", {"help", "see", "sell", "sign"}),
    ],
)
def test_explicit_lists_work_across_the_contract(graph, question, wanted):
    answer = ask(graph, question)
    assert {m.duty for m in answer.matches} == wanted
    assert not answer.query.topic
    assert find(graph, read_question(graph, question)) == answer


@pytest.mark.parametrize(
    "question",
    [
        "What is not prohibited?",
        "What must I do?",
        "What are our rights?",
        "Show me everything.",
        "What can we do?",
        "What is required?",
        "Who is there?",
        "What is prohibited under clause 98?",
    ],
)
def test_unresolved_or_empty_requests_do_not_expand_to_all_parties(graph, question):
    assert not ask(graph, question)


def test_a_specific_caller_or_subject_still_limits_a_list(graph):
    mine = ask(graph, "What are our obligations?", asked_by="p")
    assert [m.duty for m in mine.matches] == ["pack"]
    quote = ask(graph, "Which obligations require insurance?")
    assert [m.duty for m in quote.matches] == ["keep"]
