# SPDX-License-Identifier: MIT
"""A change to a graph must take effect even after several different questions."""

import copy
import pickle
from concurrent.futures import ThreadPoolExecutor

import pytest

from lexnext.graph import (
    ContractGraph,
    Edge,
    Node,
    Query,
    Span,
    ask,
    find,
    read_question,
)
from lexnext.graph.words import content


@pytest.fixture
def graph():
    text = "Orla must post the letter. Pike must review the invoice."
    g = ContractGraph({"d": text})
    g.add_node(Node("o", "party", "Orla"))
    g.add_node(Node("p", "party", "Pike"))
    g.add_node(Node("c", "clause", "1", (Span("d", 0, len(text)),)))
    for key, party, statement in (
        ("post", "o", "Orla must post the letter"),
        ("review", "p", "Pike must review the invoice"),
    ):
        start = text.index(statement)
        where = Span("d", start, start + len(statement))
        g.add_node(Node(key, "duty", statement, (where,), attrs={"kind": "obligation"}))
        g.add_edge(Edge("c", key, "contains", "test"))
        g.add_edge(Edge(key, party, "bound", "test"))
    return g


def hits(graph, topic):
    query = Query(topic=frozenset(content(topic)))
    return [m.duty for m in find(graph, query).matches]


def test_an_extra_clause_and_changed_heading_take_effect(graph):
    assert not hits(graph, "disposal")
    graph.mark("c", heading="Disposal")
    assert hits(graph, "disposal") == ["post", "review"]
    graph.mark("c", heading="Privacy")
    assert not hits(graph, "disposal")
    assert hits(graph, "privacy") == ["post", "review"]
    graph.add_document("extra", "The Buyer must file the notice.")
    graph.add_node(
        Node("new", "duty", "file", (Span("extra", 0, 30),), attrs={"kind": "obligation"})
    )
    assert hits(graph, "file") == ["new"]


def test_each_edge_change_invalidates_search(graph):
    graph.add_node(Node("a", "condition", "If the car is red", graph.node("post").spans))
    assert not hits(graph, "car")
    graph.add_edge(Edge("post", "a", "if", "test"))
    assert hits(graph, "car") == ["post"]
    graph.drop_edges("post", "if")
    assert not hits(graph, "car")


def test_direct_document_replacement_changes_topics_and_suggestions(graph):
    assert hits(graph, "letter") == ["post"]
    assert ask(graph, "What must Orla post?").matches
    q = Query(kinds=frozenset({"prohibition"}), topic=frozenset(content("letter")))
    assert find(graph, q).look_at
    graph.documents["d"] = graph.documents["d"].replace("letter", "parcel").replace("Orla", "Tess")
    assert not find(graph, q).look_at
    assert hits(graph, "parcel") == ["post"]
    assert ask(graph, "What must Tess post?").matches
    assert not hits(graph, "letter")


def test_party_names_are_fresh(graph):
    name = "What must the Supplier do?"
    assert read_question(graph, name).party is None
    graph.mark("p", aliases=["Supplier"])
    assert read_question(graph, name).party == "p"
    graph.mark("o", aliases=["Supplier"])
    assert read_question(graph, name).ambiguous_party == "Supplier"


@pytest.mark.parametrize("name", ["Jeanne-Françoise", "Søren", "Arden & Sons", "Acme (RI)"])
def test_only_the_whole_literal_party_name_is_used(graph, name):
    graph.mark("p", aliases=[name])
    assert read_question(graph, f"What must {name.upper()} do?").party == "p"
    assert read_question(graph, f"What must {name}ford do?").party is None


def test_a_case_insensitive_match_can_require_clarification(graph):
    graph.mark("p", aliases=["\u017fmith"])  # Long s matches s with re.I.
    assert read_question(graph, "What must Smith do?").ambiguous_party == "Smith"


def test_different_named_questions_share_a_pattern_but_unrelated_questions_skip_it(graph):
    from lexnext.graph.query import _names_pattern, _party_names

    names = graph._cached(_party_names)
    first = _names_pattern(names, "What must Orla pay?")
    assert first
    assert _names_pattern(names, "What must Pike pay?") == first
    assert not _names_pattern(names, "Who must pay?")


def test_unmentioned_names_do_not_require_stemming_the_whole_document(graph, monkeypatch):
    from lexnext.graph import query

    def unexpected(_graph):
        pytest.fail("the missing stem already rules out this party")

    monkeypatch.setattr(query, "_contract_words", unexpected)
    assert "Supplier" in ask(graph, "What must the Supplier do?").reason
    assert "landlord" in ask(graph, "What does the landlord owe?").reason


def test_generic_and_recognised_names_need_no_extra_copy_of_the_contract(graph, monkeypatch):
    from lexnext.graph import query

    def unexpected(_graph):
        pytest.fail("a known party does not need a full-text name check")

    monkeypatch.setattr(query, "_plain_contract", unexpected)
    ask(graph, "Who must pay?")
    ask(graph, "What must Orla do?")


@pytest.mark.parametrize(
    ("role", "text", "missing"),
    [
        ("director", "The indirectors receive a fee.", True),
        ("holder", "The name is holder_1.", True),
        ("director", "The directorship is vacant. Our directors meet weekly.", False),
        ("supplier", "The \u017fuppl\u0131ers deliver all orders.", False),
        ("insurer", "The in\u017furer receives a premium.", False),
        ("trustee", "The TRU\u017fTEES shall meet annually.", False),
    ],
)
def test_a_role_in_the_text_needs_a_whole_word(role, text, missing):
    graph = ContractGraph({"d": text})
    answer = ask(graph, f"What must the {role} do?")
    assert ("another name" in answer.reason) is missing


@pytest.mark.parametrize("word", ["Keep", "Notices", "Notify", "Sender", "Owners"])
def test_related_spellings_are_not_reported_as_missing_names(word):
    graph = ContractGraph({"d": "An owner kept the books and sent a notice."})
    assert "another name" not in ask(graph, f"What must {word} do?").reason
    assert "another name" not in ask(graph, "What must the landlord pay?").reason


def test_indexes_are_reused_without_saving_questions_or_changing_copies(graph, monkeypatch):
    before = graph.to_json()
    binary = pickle.dumps(graph)
    quotes = []
    quote = graph.quote

    def record(span):
        quotes.append(span)
        return quote(span)

    with monkeypatch.context() as patch:
        patch.setattr(graph, "quote", record)
        assert hits(graph, "letter") == ["post"]
        quotes.clear()
        assert hits(graph, "review") == ["review"]
        assert graph.node("post").spans[0] not in quotes
        assert not hits(graph, "unseen")
    assert graph.to_json() == before
    assert pickle.dumps(graph) == binary
    for twin in (copy.deepcopy(graph), pickle.loads(binary), ContractGraph.from_json(before)):
        assert hits(twin, "letter") == ["post"]
        twin.mark("c", heading="Performance")
        assert hits(twin, "performance")
        assert not hits(graph, "performance")


def test_parallel_first_reads_agree_with_independent_graphs(graph):
    questions = [
        "Who must post the letter?",
        "What must Pike do?",
        "Who may pay?",
        "Who must audit?",
    ]
    expected = [ask(ContractGraph.from_json(graph.to_json()), q) for q in questions]
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(lambda q: ask(graph, q), questions * 8)) == expected * 8


def test_candidates_include_related_words_and_respect_a_zero_threshold(graph):
    # "Bill" only appears as the related term "invoice".
    assert hits(graph, "bill") == ["review"]
    assert not hits(graph, "unseen")
    query = Query(topic=frozenset({"unseen"}), minimum_topic=0)
    assert [m.duty for m in find(graph, query).matches] == ["post", "review"]


@pytest.mark.parametrize("question", ["bill", "post invoice", "post", "review", "share", "unknown"])
def test_considering_all_duties_produces_the_same_answer(graph, question, monkeypatch):
    from lexnext.graph.query import _Index

    query = Query(topic=frozenset(content(question)))
    actual = find(graph, query)
    monkeypatch.setattr(_Index, "candidates", lambda self, topic: graph.nodes("duty"))
    assert actual == find(graph, query)


def test_compounds_and_contractions_keep_their_words():
    assert content("Orla's work-order") == content("Orla\u2019s work-order")
    assert content("work-order") == {"work-ord", "work", "order"}
    assert content("won't pay") == {"pay"}


@pytest.mark.parametrize(
    ("text", "roots"),
    [
        ("Paid, kept, sent and given.", "pay keep send give leave repay"),
        ("The sub-owner\u2019s co-owners re-signed.", "owner co-own co re re-sign sign"),
        ("A rental quote is no rent.", "rent rental quot rentab"),
        ("Owners of Oakshire or homeowners?", "owner owe own homeowner or"),
        ("Won\u2019t, CAN'T, shan't or I\u2019LL.", "won can sha i ll"),
        ("My client's reply hasn't come.", "client reply re hasn"),
        ("Διανομή. XİŞ. 20foo-bar_23", "διανομή xi iş foo bar foo-bar"),
    ],
)
def test_checking_a_single_stem_has_the_same_boundaries_as_the_full_index(text, roots):
    from lexnext.graph.words import find_stem

    text = text.lower()
    words = content(text)
    for root in roots.split():
        assert find_stem(text, root) is (root in words)


def test_a_rare_prefix_checks_the_complete_word_without_indexing_the_document(monkeypatch):
    from lexnext.graph import query

    graph = ContractGraph({"d": "The homeowner kept a list. The co-owner signed it."})

    def unexpected(_graph):
        pytest.fail("the matching fragments suffice")

    monkeypatch.setattr(query, "_contract_words", unexpected)
    assert "another name" not in ask(graph, "What must Owners do?").reason
    assert "another name" not in ask(graph, "What must Keep do?").reason
    graph.documents["d"] = "The homeowner signed the list."
    assert "another name" in ask(graph, "What must Owners do?").reason


@pytest.mark.parametrize("prefix", ["The homeowner signed. " * 120, "homeowner" * 1000 + " "])
def test_common_or_unbroken_prefixes_use_the_full_index_and_follow_text_changes(prefix):
    graph = ContractGraph({"d": prefix})
    assert "another name" in ask(graph, "What must Owners do?").reason
    graph.documents["d"] += "The owner accepted."
    assert "another name" not in ask(graph, "What must Owners do?").reason


@pytest.mark.parametrize("quote", ["'", "\u2019"])
@pytest.mark.parametrize("upper", [True, False])
def test_suffixes_keep_word_boundaries_and_standalone_fragments(quote, upper):
    text = "co-owner's, I\u2019ll, they'll, you've, we\u2019re, I'd, I'm. 're state-of-the-art's."
    text = text.replace("'", quote).replace("\u2019", quote)
    if upper:
        text = text.upper()
    assert content(text) == content("co-owner re state-of-the-art")
    assert content(text + " WON'T shan\u2019t") == content(text)
