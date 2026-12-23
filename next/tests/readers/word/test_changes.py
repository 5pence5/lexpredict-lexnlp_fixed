"""Tracked changes, headers and joined lines: faults that two separate checkers found."""

from __future__ import annotations

import pytest

from lexnext import Document
from lexnext.readers.word import read_docx
from lexnext.readers.word.view import Revisions
from tests.readers.word.build import SPACES, deleted, docx, inserted, para, run, table

ANN = 'w:id="1" w:author="Ann" w:date="2026-01-02T03:04:05Z"'
BOB = 'w:id="2" w:author="Bob" w:date="2026-02-02T03:04:05Z"'
HIDDEN = "<w:vanish/><w:specVanish/>"


def box(*content: str) -> str:
    """A run that holds a text box."""
    return (
        '<w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing><wps:txbx><w:txbxContent>'
        f"{''.join(content)}</w:txbxContent></wps:txbx></w:drawing></mc:Choice>"
        "</mc:AlternateContent></w:r>"
    )


def changes(document: Document) -> list[tuple[str, object, str | None, object]]:
    """Return kind, author, words and part of each change."""
    out = []
    for found in document.annotations:
        if found.kind.startswith("revision."):
            more = dict(found.attributes)
            words = found.text or document.text[found.start : found.end]
            out.append((found.kind[9:], more["author"], words, more.get("part")))
    return out


def with_header(content: str, *sections: str, pages: str = "default") -> bytes:
    """A file with one header, and ``sections`` as the properties of its last section."""
    use = f'<w:headerReference w:type="{pages}" r:id="r0"/>{"".join(sections)}'
    header = f"<w:hdr {SPACES}>{content}</w:hdr>"
    body = para("Body") + f"<w:sectPr>{use}</w:sectPr>"
    return docx(body, parts={"h.xml": ("header", header)})


@pytest.mark.parametrize(
    ("view", "text", "at"), [("final", "One\nTwo\n", 3), ("original", "OneTwo\n", 3)]
)
def test_a_new_paragraph_mark_has_an_author(view: Revisions, text: str, at: int) -> None:
    document = read_docx(docx(para("One", mark=f"<w:ins {ANN}/>"), para("Two")), revisions=view)
    assert document.text == text
    assert changes(document) == [("insert", "Ann", "\n", "paragraph")]
    assert document.annotations[0].start == at


def test_words_that_one_party_put_in_and_the_other_took_out_keep_both() -> None:
    gone = '<w:r><w:delText xml:space="preserve">twice </w:delText></w:r>'
    data = docx(para(run("Pay ") + f"<w:ins {ANN}><w:del {BOB}>{gone}</w:del></w:ins>" + run("x")))
    for view in ("final", "original"):
        document = read_docx(data, revisions=view)
        assert document.text == "Pay x\n"
        assert changes(document) == [
            ("insert", "Ann", "twice ", None),
            ("delete", "Bob", "twice ", None),
        ]


def test_changes_inside_a_row_that_is_not_shown_are_kept() -> None:
    gone = f"<w:del {BOB}><w:r><w:delText>gone</w:delText></w:r></w:del>"
    cell = para(f"<w:ins {ANN}>{run('kept ')}</w:ins>{gone}")
    row = f"<w:tr><w:trPr><w:ins {ANN}/></w:trPr><w:tc>{cell}</w:tc></w:tr>"
    document = read_docx(docx(para("A"), f"<w:tbl>{row}</w:tbl>"), revisions="original")
    assert document.text == "A\n"
    assert changes(document) == [
        ("insert", "Ann", "kept gone", "row"),
        ("delete", "Bob", "gone", None),
    ]


def test_a_deleted_cell_is_remembered_in_its_place() -> None:
    middle = f"<w:tc><w:tcPr><w:cellDel {ANN}/></w:tcPr>{para('two')}</w:tc>"
    row = f"<w:tr><w:tc>{para('one')}</w:tc>{middle}<w:tc>{para('three')}</w:tc></w:tr>"
    document = read_docx(docx(f"<w:tbl>{row}</w:tbl>"))
    assert document.text == "one\tthree\n"
    assert changes(document) == [("delete", "Ann", "two", "cell")]
    assert document.annotations[0].start == 3


def test_a_deleted_table_is_remembered_between_the_lines_it_parted() -> None:
    row = f"<w:tr><w:trPr><w:del {ANN}/></w:trPr><w:tc>{para('cell')}</w:tc></w:tr>"
    first = para("Before", mark=f"<w:del {ANN}/>")
    document = read_docx(docx(first, f"<w:tbl>{row}</w:tbl>", para("After")))
    assert document.text == "BeforeAfter\n"
    assert [(a.text, a.start) for a in document.annotations] == [("\n", 6), ("cell", 6)]


def test_rows_are_counted_as_shown() -> None:
    lines = table(["a"], ["b"], ["c"]).split("<w:tr>")
    lines[2] = f"<w:trPr><w:del {ANN}/></w:trPr>{lines[2]}"
    document = read_docx(docx("<w:tr>".join(lines)))
    cells = [dict(b.attributes)["row"] for b in document.blocks if b.kind == "table.cell"]
    assert (document.text, cells) == ("a\nc\n", [0, 1])


def test_an_inserted_text_box_is_marked() -> None:
    document = read_docx(docx(para(run("A") + f"<w:ins {ANN}>{box(para('BOX'))}</w:ins>")))
    assert document.text == "A\nBOX\n"
    assert changes(document) == [("insert", "Ann", "BOX", "textbox")]


def test_a_tracked_space_at_the_end_is_remembered() -> None:
    document = read_docx(docx(para(run("word") + inserted(run(" ")))))
    assert document.text == "word\n"
    assert changes(document) == [("insert", "Ann", " ", None)]


def test_a_header_whose_text_is_in_a_box_is_read() -> None:
    document = read_docx(with_header(para(box(para("OFFICIAL")))))
    assert document.text == "Body\nOFFICIAL\n"
    assert [b.kind for b in document.blocks][1:3] == ["header", "textbox"]


def test_a_header_that_was_deleted_leaves_its_changes() -> None:
    document = read_docx(with_header(para(deleted("Draft 3"))))
    assert document.text == "Body\n"
    assert changes(document) == [("delete", "Ann", "Draft 3", "header")]


@pytest.mark.parametrize(
    ("extra", "printed"),
    [
        ("", False),
        ("<w:titlePg/>", True),
        ("<w:sectPrChange><w:sectPr><w:titlePg/></w:sectPr></w:sectPrChange>", False),
    ],
)
def test_a_first_page_header_counts_only_when_word_prints_it(extra: str, printed: bool) -> None:
    data = with_header(para("Old name"), extra, pages="first")
    document = read_docx(data)
    assert ("Old name" in document.text) is printed
    hidden = [(a.text, dict(a.attributes)) for a in document.annotations if a.kind == "hidden"]
    assert hidden == ([] if printed else [("Old name", {"part": "header"})])
    assert ("Old name" in read_docx(data, revisions="original").text) is bool(extra)


@pytest.mark.parametrize(
    ("second", "text"),
    [(". The rest", "Head. The rest\n"), (" the rest", "Head the rest\n"), ("Rest", "Head Rest\n")],
)
def test_paragraphs_on_one_line_get_a_space_only_where_one_belongs(second: str, text: str) -> None:
    document = read_docx(docx(para("Head", mark=HIDDEN), para(second)))
    assert document.text == text


def test_an_empty_paragraph_ends_a_joined_line() -> None:
    document = read_docx(docx(para("Head.", mark=HIDDEN), para(), para("Next.")))
    assert document.text == "Head.\nNext.\n"


def test_content_that_word_does_not_know_gives_way_to_its_fallback() -> None:
    parts = (
        f'<mc:Choice Requires="zz">{run("new")}</mc:Choice><mc:Fallback>{run("old")}</mc:Fallback>'
    )
    body = para(f"<mc:AlternateContent>{parts}</mc:AlternateContent>")
    assert read_docx(docx(body)).text == "old\n"


# Contracts that the comparison with the PDF reader showed


def test_a_contents_page_typed_by_hand_is_no_list_of_clauses() -> None:
    lines = ["CONTENTS", "1.  \tScope 4", "2.  \tRent 9", "Schedule 1 - Fees 12"]
    lines += ["1            SCOPE", "1.1\tThe Tenant pays.", "2             RENT"]
    document = read_docx(docx(*map(para, lines)))
    assert [b.kind for b in document.blocks][1:4] == ["contents"] * 3
    assert [b.label.full for b in document.blocks if b.label] == ["1", "1.1", "2"]


def test_numbers_with_a_letter_in_them() -> None:
    lines = ["2.\tSTAFF", "2.A\tHire.", "2.A.1\tAt once.", "a)\tnow", "2.B\tTrain."]
    document = read_docx(docx(*map(para, lines)))
    full = [b.label.full for b in document.blocks if b.label]
    assert full == ["2", "2.A", "2.A.1", "2.A.1a)", "2.B"]
