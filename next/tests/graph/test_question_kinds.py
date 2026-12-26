# SPDX-License-Identifier: MIT
import pytest

from lexnext.graph import Facts, ask, build_graph, read_question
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
        ("What are Orla's insurance duties?", {"keep"}),
        ("Who must pay the fee?", {"pay"}),
        ("What are my responsibilities?", {"pay", "keep"}),
        ("What are Orla's rights?", {"help", "see"}),
        ("What may Orla do?", {"help", "see"}),
        ("What is Orla entitled to do?", {"help", "see"}),
        ("What are our rights and obligations?", {"pay", "keep", "help", "see"}),
        ("What is Orla barred from doing?", {"sell"}),
        ("What is Orla required not to do?", {"sell"}),
        ("What is Orla not permitted to do?", {"sell"}),
        ("Can Orla sell the goods?", {"sell"}),
        ("What is Orla not required to do?", {"sign"}),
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
