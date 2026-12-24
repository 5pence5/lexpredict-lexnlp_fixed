"""Tests for contract words in Markdown."""

import re

import pytest

from lexnext import Document, extract
from lexnext.compare import compare
from lexnext.compare.report import to_markdown as compared
from lexnext.graph import ask, build_graph, facts_from_result, to_markdown, to_mermaid
from lexnext.markdown import plain, plain_lines

TRICK = "[Sign here](http://x.test/) ![a](http://x.test/p) <img src=x onerror=alert(1)> `b` *c*"
LIVE = re.compile(r"(?<!\\)\]\(|<|(?<!\\)[`*]")


@pytest.mark.parametrize("write", [plain, plain_lines])
def test_nothing_in_a_text_works_as_markup(write):
    assert not LIVE.search(write(TRICK))
    assert not LIVE.search(write("\\" + TRICK + "\\\\[x](y)"))
    assert write("&lt;b&gt; R&D") == "\\&lt;b\\&gt; R&D"
    assert write("The fee is $5,000 (five) - 10% net.") == "The fee is $5,000 (five) - 10% net."


def test_one_line_stays_one_line():
    assert plain(" a\r\n\n# b\tc ") == "a \\# b c"


def test_no_line_starts_a_heading_a_list_or_code():
    text = "# a\r\n- b\r+ c\n1. d\n    e\n~~~\nf\n===\n---\n> g\n2024 h"
    assert plain_lines(text).split("\n") == [
        *("\\# a", "\\- b", "\\+ c", "1\\. d", "   e", "\\~\\~\\~", "f"),
        *("\\===", "\\---", "\\> g", "2024 h"),
    ]


def test_an_answer_from_the_graph_shows_a_trick_as_words():
    text = (
        'This Agreement is between Alder Ltd (the "Supplier") and Birch Ltd (the "Buyer").\n'
        f"1. The Supplier shall deliver the goods {TRICK} within 10 days.\n"
    )
    graph = build_graph(facts_from_result(extract(Document(text), locale="en")))
    said = to_markdown(ask(graph, "What must the Supplier deliver?"))
    assert "Sign here" in said
    assert not LIVE.search(re.sub(r"(?m)^( *- )\*\*(.*?)\*\*", r"\1\2", said))
    assert "<" not in to_mermaid(graph)


def test_a_comparison_shows_a_trick_as_words():
    old = "1. Fee. The Buyer shall pay $5 to the Seller."
    said = compared(compare(old, old.replace("$5", f"$9 {TRICK}")))
    assert not LIVE.search(re.sub(r"(?m)^- \*\*(.*?)\*\*", r"- \1", said))
