"""Clauses and sentences from plain text and from documents with structure."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lexnext import Candidate, Document, Engine, ExtractorSpec, Registry
from lexnext.core.document import Block, Label
from lexnext.structure import outline, segments, sentences
from lexnext.structure.plugin import register

CONTRACT = """SERVICES AGREEMENT

1. Definitions
1.1 In this Agreement, "Fees" means the sums in Schedule 1.

2. Services
2.1 The Supplier shall:
(a) deliver the Services;
(b) keep records of
    all work done; and
(c) report to the Buyer.
2.2 Section 2.1 survives termination. Acme Inc. may waive it.

SCHEDULE 1
The Fees are £5,000.
"""


def shown(document: Document, spans) -> list[str]:
    return [" ".join(document.text[s.start : s.end].split()) for s in spans]


def test_outline_of_plain_text():
    document = Document(CONTRACT)
    result = outline(document)
    assert result.text == document.text
    labels = [b.label.full for b in result.blocks if b.label]
    assert labels == ["1", "1.1", "2", "2.1", "2.1(a)", "2.1(b)", "2.1(c)", "2.2", "Schedule 1"]
    place = CONTRACT.index("all work")
    trail = []
    block = result.block_at(place)
    while block is not None:
        trail.append(block.kind if block.label is None else block.label.full)
        block = result.block(block.parent) if block.parent else None
    assert trail == ["paragraph", "2.1(b)", "2.1", "2"]
    titles = [CONTRACT[b.start : b.end] for b in result.blocks_of("heading")]
    assert titles[:2] == ["Definitions", "Services"]


def test_outline_is_worked_out_once():
    document = Document(CONTRACT)
    assert outline(document) is outline(document)


def test_text_without_numbers_is_left_alone():
    document = Document("The Supplier shall pay within 5 days.")
    assert outline(document) is document


def test_a_readers_clauses_are_used_as_they_are():
    text = "1.\tThe Supplier shall pay."
    document = Document(text, blocks=[Block("p1", "clause", 0, len(text), label=Label("1.", "1"))])
    assert outline(document) is document
    assert shown(document, sentences(document)) == ["The Supplier shall pay."]


def test_a_readers_paragraphs_go_inside_the_clauses():
    first, second = "1. Fees. The Fees are due.", "2. Term. The term is a year."
    text = f"{first}\n{second}\n"
    start = len(first) + 1
    document = Document(
        text,
        blocks=[
            Block("a", "paragraph", 0, len(first)),
            Block("b", "paragraph", start, start + len(second)),
        ],
    )
    result = outline(document)
    assert [b.id for b in result.blocks_of("paragraph")] == ["a", "b"]
    parent = result.block("b").parent
    assert parent is not None
    assert result.block(parent).label.full == "2"


def test_numbers_in_tables_are_not_clauses():
    table = "1. Apples\n2. Pears\n3. Plums\n"
    text = table + "The parties agree."
    document = Document(text, blocks=[Block("t", "table", 0, len(table))])
    assert not outline(document).blocks_of("clause")


def test_a_list_stays_with_its_introduction():
    document = Document(CONTRACT)
    assert (
        "The Supplier shall: (a) deliver the Services; (b) keep records of all work done; and"
        " (c) report to the Buyer."
    ) in shown(document, sentences(document))
    pieces = shown(document, segments(document))
    for piece in ("The Supplier shall:", "deliver the Services;", "report to the Buyer."):
        assert piece in pieces


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Acme Inc. shall pay. It may appeal.", ["Acme Inc. shall pay.", "It may appeal."]),
        ("See No. 5 of Dr. Smith. Then go.", ["See No. 5 of Dr. Smith.", "Then go."]),
        ("Paid to J. Smith at 5 p.m. The end.", ["Paid to J. Smith at 5 p.m.", "The end."]),
        ("The U.S. Government paid. We agreed.", ["The U.S. Government paid.", "We agreed."]),
        ('He said "Stop." Then he left.', ['He said "Stop."', "Then he left."]),
        ("It costs 3.50 now. Pay it.", ["It costs 3.50 now.", "Pay it."]),
        ("Is it due? Yes! Pay.", ["Is it due?", "Yes!", "Pay."]),
        ("Paid by the\n\n- 12 -\n\nBuyer today.", ["Paid by the - 12 - Buyer today."]),
        ("FIRST TITLE\n\nThe Buyer pays.", ["FIRST TITLE", "The Buyer pays."]),
        ("We sell:\n• apples;\n• pears.\nWe buy.", ["We sell: • apples; • pears.", "We buy."]),
        ("", []),
        (" \n\n ", []),
    ],
)
def test_sentences(text, expected):
    document = Document(text)
    assert shown(document, sentences(document)) == expected


def test_wrapped_lines_are_one_sentence():
    text = (
        "The Supplier shall deliver the goods to the place named by the\n"
        "Buyer, and shall not leave them with anyone else unless the\n"
        "Buyer agrees in writing.\n"
        "Signed by both\n"
        "The Buyer accepts this.\n"
    )
    document = Document(text)
    assert len(sentences(document)) == 3


@given(st.lists(st.sampled_from([*CONTRACT.split(" "), "\n", "\n\n", ". ", "(a) ", "• "])))
@settings(max_examples=150, deadline=None)
def test_layers_are_in_order_and_inside_the_text(words):
    document = Document(" ".join(words))
    for spans in (sentences(document), segments(document)):
        last = 0
        for span in spans:
            assert last <= span.start < span.end <= len(document.text)
            piece = document.text[span.start : span.end]
            assert piece == piece.strip()
            last = span.end
    outline(document)


class Reads:
    """Reports every sentence, in a view with other spacing."""

    spec = ExtractorSpec(
        id="test.reads",
        version="1",
        kinds=frozenset({"sentence"}),
        locales=frozenset({"en"}),
        view="whitespace",
        layers=frozenset({"sentences"}),
    )

    def extract(self, view, context):
        for span in context.layer("sentences"):
            yield Candidate(kind="sentence", start=span.start, end=span.end)


def test_extractors_get_the_layer_in_their_own_view():
    registry = Registry()
    register(registry)
    registry.add(Reads())
    text = "The  Buyer\n   pays.   The Supplier\ndelivers."
    result = Engine(registry).extract(text, locale="en-GB")
    assert [e.text for e in result] == ["The  Buyer\n   pays.", "The Supplier\ndelivers."]


def test_long_text_takes_time_in_proportion():
    import time

    def seconds(times):
        document = Document(CONTRACT * times)
        start = time.perf_counter()
        sentences(document)
        return time.perf_counter() - start

    seconds(5)
    assert min(seconds(400) for _ in range(2)) < 8 * min(seconds(100) for _ in range(3))
