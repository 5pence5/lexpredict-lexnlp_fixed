"""Which clause a paragraph sits in when the numbers were typed by hand and nothing is indented."""

# ruff: noqa: RUF001

from __future__ import annotations

import pytest

from lexnext import Document
from lexnext.readers.word import read_docx
from tests.readers.word.build import docx, para, run


def nest(*lines: str) -> str:
    """Return ``number<parent`` for each clause and attachment, with ``-`` for the top.

    A line that begins with ``*`` is bold.
    """
    body = [para(run(t[1:], "<w:b/>")) if t.startswith("*") else para(t) for t in lines]
    return shape(read_docx(docx(*body)))


def shape(document: Document) -> str:
    by_id = {block.id: block for block in document.blocks}
    out = []
    for block in document.blocks:
        if block.label is None:
            continue
        above = by_id[block.parent] if block.parent else None
        out.append(f"{block.label.text}<{above.label.text if above and above.label else '-'}")
    return "  ".join(out)


def home(document: Document, words: str) -> str:
    """Return the number of the clause that holds these words."""
    at = document.text.index(words)
    held = [b for b in document.blocks if b.label and b.start <= at < b.end]
    return held[-1].label.text if held and held[-1].label else "-"


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        # What follows shows that 1. and 2. are parts of b., and not a new count.
        (
            ["1.\tScope", "a.\tFirst", "b.\tSecond", "1.\tOne", "2.\tTwo", "c.\tThird", "2.\tFees"],
            "1.<-  a.<1.  b.<1.  1.<b.  2.<b.  c.<1.  2.<-",
        ),
        (["1.\tScope", "(h)\tEight", "(i)\tNine", "(j)\tTen"], "1.<-  (h)<1.  (i)<1.  (j)<1."),
        (
            ["1.\tScope", "(h)\tEight", "(i)\tone", "(ii)\ttwo", "(i)\tNine", "(j)\tTen"],
            "1.<-  (h)<1.  (i)<(h)  (ii)<(h)  (i)<1.  (j)<1.",
        ),
        # A slip in the punctuation does not begin a new level.
        (["1.\tScope", "a)\tOne", "b)\tTwo", "(c)\tThree"], "1.<-  a)<1.  b)<1.  (c)<1."),
        (["*Art. 5 Price", "5.1\tOne", "*6. Payment"], "Art. 5<-  5.1<Art. 5  6.<-"),
        # Small lists between 2.4.1 and 2.4.2 do not hold 2.4.2.
        (
            ["2.4\tA", "2.4.1\tB", "1.\tone", "2.\ttwo", "2.4.2\tC"],
            "2.4<-  2.4.1<2.4  1.<2.4.1  2.<2.4.1  2.4.2<2.4",
        ),
        # A title never belongs to a party or a recital.
        (["1.\tAcme Ltd; and", "2.\tBeta Ltd", "*1.\tDefinitions"], "1.<-  2.<-  1.<-"),
        (["A.\tThe parties met.", "B.\tThey agreed.", "*1.\tDefinitions"], "A.<-  B.<-  1.<-"),
        # Chapters hold articles.
        (
            ["*I. SCOPE", "Article 1. One", "Article 2. Two", "*II. PRICE", "Article 3. Three"],
            "I.<-  Article 1.<I.  Article 2.<I.  II.<-  Article 3.<II.",
        ),
    ],
)
def test_tree_from_numbers_alone(lines: list[str], expected: str) -> None:
    assert nest(*lines) == expected


def test_two_numbers_in_one_paragraph_are_two_clauses() -> None:
    data = docx(*(para(t) for t in ["25.\t(1)\tPay.", "(a)\tnow;", "(2)\tPay more.", "26.\tEnd"]))
    document = read_docx(data)
    assert shape(document) == "25.<-  (1)<25.  (a)<(1)  (2)<25.  26.<-"
    assert document.text.startswith("25.\t(1)\tPay.\n")
    fulls = [b.label.full for b in document.blocks if b.label]
    assert fulls[:4] == ["25", "25(1)", "25(1)(a)", "25(2)"]


def test_a_reference_after_a_number_is_not_a_second_number() -> None:
    assert nest("5.\t(1) is replaced by the following.", "6.\tEnd") == "5.<-  6.<-"


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (["(a) One", "(b)Two", "(c)Three"], "(a)<-  (b)<-  (c)<-"),
        (["*2. Term", "*3 Price", "3.1 One"], "2.<-  3<-  3.1<3"),
        (["17.1- One", "17.2- Two"], "17.1<-  17.2<-"),
        (["7 days is enough.", "e.g.this one"], ""),
        (["3 Years later the parties met", "Then they left"], ""),
        (["г. Москва", "Договор"], ""),
    ],
)
def test_untidy_numbers_need_a_neighbour(lines: list[str], expected: str) -> None:
    assert nest(*lines) == expected


def test_a_confirmed_parent_can_prove_the_next_clause_but_only_nearby() -> None:
    lines = ["1 First", "1.1 The terms are binding."]
    assert nest(*lines, "2 Second", "3 Third") == "1<-  1.1<1  2<-  3<-"
    assert nest(*lines, *(["Ordinary text."] * 41), "2 Second") == "1<-  1.1<1"


def test_a_subclause_must_be_one_of_the_next_three_paragraphs_to_prove_a_number() -> None:
    assert nest("1 First", "x", "x", "1.1 Terms") == "1<-  1.1<1"
    assert nest("1 First", "x", "x", "x", "1.1 Terms") == "1.1<-"


@pytest.mark.parametrize(
    ("line", "label", "value"),
    [
        ("CLÁUSULA DÉCIMA PRIMEIRA – DO PREÇO", "CLÁUSULA DÉCIMA PRIMEIRA", (11,)),
        ("Subcláusula Segunda. O prazo", "Subcláusula Segunda.", (2,)),
        ("Art. 3º - Preço", "Art. 3º", (3,)),
        ("Article Two: Price", "Article Two", (2,)),
        ("Чл.2.Цена", "Чл.2.", (2,)),
        ("Статья 4. Цена", "Статья 4.", (4,)),
        ("PART II—PRICE", "PART II", (2,)),
    ],
)
def test_words_before_numbers(line: str, label: str, value: tuple[int, ...]) -> None:
    clause = next(b for b in read_docx(docx(para(line))).blocks if b.label)
    assert clause.label is not None
    assert (clause.label.text, clause.label.value) == (label, value)


def test_a_wrapped_reference_is_not_a_clause() -> None:
    first = "“Event of Default” means the occurrence of any of the events that are listed in"
    assert nest("1.\tTerms", f"(a)\t{first}", "Section 22.", "(b)\tMore") == "1.<-  (a)<1.  (b)<1."


def test_text_goes_where_its_words_belong() -> None:
    lines = [
        "1.\tAcme Ltd; and", "2.\tBeta Ltd", "together the “Parties”.", "*1.\tDefault",
        "A party is in default if it:", "(a)\tdoes not pay; or", "(b)\tis insolvent,",
        "in each case for ten days.", "2.\tNOT USED", "*3.\tEnd", "(a)\tOne", "SIGNATURES",
    ]  # fmt: skip
    body = [para(run(t[1:], "<w:b/>")) if t.startswith("*") else para(t) for t in lines]
    document = read_docx(docx(*body))
    assert home(document, "together") == "-"
    assert home(document, "in each case") == "1."
    assert home(document, "NOT USED") == "2."
    assert home(document, "SIGNATURES") == "-"


def test_a_higher_title_ends_an_annex() -> None:
    def title(text: str, level: int) -> str:
        return para(text, extra=f'<w:outlineLvl w:val="{level}"/>')

    document = read_docx(docx(title("Annex 1", 2), para("List"), title("Second Agreement", 1)))
    assert home(document, "List") == "Annex 1"
    assert home(document, "Second Agreement") == "-"
