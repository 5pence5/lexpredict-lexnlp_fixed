"""Defects that two independent reviews found, each with the file that showed it."""

# ruff: noqa: RUF001

from __future__ import annotations

import io
import zipfile

import pytest

from lexnext import Document
from lexnext.readers.word import WordReadError, read_docx
from lexnext.readers.word.labels import read_attachment, read_typed
from tests.readers.word.build import (
    LEGAL,
    SPACES,
    WHO,
    abstract,
    deleted,
    docx,
    field,
    inserted,
    lvl,
    num,
    para,
    run,
    table,
)

GONE = f"<w:del {WHO}/>"
NEW = f"<w:ins {WHO}/>"


def char(kind: str) -> str:
    """A begin, separate or end mark of a field."""
    return f'<w:r><w:fldChar w:fldCharType="{kind}"/></w:r>'


def code(text: str) -> str:
    """The code of a field."""
    return f'<w:r><w:instrText xml:space="preserve">{text}</w:instrText></w:r>'


def tree(document: Document) -> list[str]:
    """Return each clause and attachment with the full number of its parent."""
    by_id = {b.id: b for b in document.blocks}
    out = []
    for block in document.blocks:
        if block.kind not in {"clause", "attachment"} or block.label is None:
            continue
        above = by_id[block.parent] if block.parent else None
        while above is not None and above.label is None:
            above = by_id[above.parent] if above.parent else None
        prefix = f"{above.label.full} > " if above is not None and above.label else ""
        out.append(prefix + str(block.label.full))
    return out


def removed(document: Document) -> list[str | None]:
    """Return the text of deletions that are not in the text."""
    return [a.text for a in document.annotations if a.kind == "revision.delete"]


# Nothing that was deleted is forgotten


def test_deleted_blocks_are_remembered() -> None:
    old = para(deleted("Old"), mark=GONE)
    row = f"<w:tr><w:trPr>{GONE}</w:trPr><w:tc>{para(deleted('Old'))}</w:tc></w:tr>"
    lost = f"<w:tc><w:tcPr><w:cellDel {WHO}/></w:tcPr>{old}</w:tc>"
    cell = f"<w:tr><w:tc>{para('Kept')}</w:tc>{lost}</w:tr>"
    for body, text in (
        ([para("A"), old, table(["x"])], "A\nx\n"),
        ([para("A"), old], "A\n"),
        ([para("A"), f"<w:tbl>{row}</w:tbl>", para("B")], "A\nB\n"),
        ([f"<w:tbl>{cell}</w:tbl>"], "Kept\n"),
    ):
        document = read_docx(docx(*body))
        assert document.text == text
        assert [text for text in removed(document) if text != "\n"] == ["Old"]
        assert dict(document.metadata)["tracked_changes"] is True


def test_inserted_blocks_are_remembered_in_the_original() -> None:
    new = para(inserted(run("New")), mark=NEW)
    row = f"<w:tr><w:trPr>{NEW}</w:trPr><w:tc>{para(inserted(run('Row')))}</w:tc></w:tr>"
    document = read_docx(docx(para("A"), f"<w:tbl>{row}</w:tbl>", new), revisions="original")
    assert document.text == "A\n"
    assert [a.text for a in document.annotations] == ["Row", "New", "\n"]


def test_comment_and_note_on_deleted_text_are_kept() -> None:
    comment = f'<w:comment w:id="1" w:author="Ann">{para("Why?")}</w:comment>'
    note = f'<w:footnote w:id="2">{para("Net of tax.")}</w:footnote>'
    gone = (
        f'<w:del {WHO}><w:commentRangeStart w:id="1"/><w:r><w:delText>fee</w:delText></w:r>'
        '<w:commentRangeEnd w:id="1"/><w:r><w:commentReference w:id="1"/></w:r>'
        '<w:r><w:footnoteReference w:id="2"/></w:r></w:del>'
    )
    document = read_docx(
        docx(
            para(run("The ") + gone + run("price")),
            parts={
                "comments.xml": ("comments", f"<w:comments {SPACES}>{comment}</w:comments>"),
                "footnotes.xml": ("footnotes", f"<w:footnotes {SPACES}>{note}</w:footnotes>"),
            },
        )
    )
    assert document.text == "The price\n"
    assert [a.text for a in document.annotations if a.kind == "comment"] == ["Why?"]
    assert removed(document) == ["fee", "Net of tax."]


def test_text_under_a_merged_cell_is_remembered() -> None:
    top = f'<w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr>{para("Top")}</w:tc>'
    under = f"<w:tc><w:tcPr><w:vMerge/></w:tcPr>{para('Under')}</w:tc>"
    document = read_docx(docx(f"<w:tbl><w:tr>{top}</w:tr><w:tr>{under}</w:tr></w:tbl>"))
    assert [a.text for a in document.annotations if a.kind == "hidden"] == ["Under"]


def test_number_before_the_changes_follows_its_paragraph() -> None:
    data = docx(
        para("One ", num=1, level=0, mark=GONE), para("two", num=1, level=0),
        para("Three", num=1, level=0), numbering=LEGAL,
    )  # fmt: skip
    document = read_docx(data)
    assert document.text == "1.\tOne two\n2.\tThree\n"
    before = [dict(b.attributes).get("label_before") for b in document.blocks if b.label]
    assert before == [None, "3."]
    both = read_docx(data, revisions="all").blocks[0]
    assert dict(both.attributes)["label_before"] == "1."


def test_last_mark_decides_what_joined_paragraphs_become() -> None:
    """A comparison made by Word prints 1. here, across a deleted table."""
    row = f"<w:tr><w:trPr>{GONE}</w:trPr><w:tc>{para(deleted('Old'))}</w:tc></w:tr>"
    data = docx(
        para(inserted(run("Definitions")), mark=GONE), f"<w:tbl>{row}</w:tbl>",
        para(num=1, level=0, mark=NEW), numbering=LEGAL,
    )  # fmt: skip
    assert read_docx(data).text == "1.\tDefinitions\n"


# Clauses


def test_clauses_of_a_second_list_stand_beside_the_first() -> None:
    numbering = (
        abstract(0, lvl(0, "%1", left=720))
        + abstract(1, lvl(0, "%1.", left=720), lvl(1, "%1.%2", left=720))
        + num(1, 0) + num(2, 1)
    )  # fmt: skip
    uses = [("Definitions", 1, 0), ("a", 2, 1), ("Two", 2, 0), ("Three", 2, 0)]
    data = docx(*(para(t, num=n, level=i) for t, n, i in uses), numbering=numbering)
    assert tree(read_docx(data)) == ["1", "1 > 1.1", "2", "3"]


@pytest.mark.parametrize("title", ["Background", "WHEREAS:", "Recitals"])
def test_parties_recitals_and_clauses_stand_apart(title: str) -> None:
    lines = [
        "(1) ACME LTD of London; and", "(2) BUYER LTD of Leeds.", title,
        "(A) The Seller makes goods.", "(B) The Buyer buys them.",
        "1. The Seller shall sell.", "(a) at once; or", "2. The Buyer shall pay.",
    ]  # fmt: skip
    expected = ["(1)", "(2)", "(A)", "(B)", "1", "1 > 1(a)", "2"]
    assert tree(read_docx(docx(*map(para, lines)))) == expected
    del lines[2]
    assert tree(read_docx(docx(*map(para, lines)))) == expected


def test_clause_whose_number_is_missing_does_not_join_the_one_before() -> None:
    lines = ["12. Law", "12.1 English law.", "GENERAL PROVISIONS", "13.1 No waiver."]
    assert tree(read_docx(docx(*map(para, lines)))) == ["12", "12 > 12.1", "13.1"]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("2.1.3. The Supplier shall pay.", (2, 1, 3)),
        ("5. Hours of Work", (5,)),
        ("7. March payments", (7,)),
        ("4.2 Days and hours", (4, 2)),
        ("(i)\tJunior to payment of debts", (1,)),
        ("Article 5: Payment", (5,)),
        ("31.12.99 was a Friday", None),
        ("01.02.24 is the date", None),
        ("5. March 2024", None),
        ("3.5 million pounds", None),
        ("PARTY", None),
        ("PARTY: ABC", None),
        ("ARTICLES", None),
        ("ARTİCLE 1", (1,)),
        ("CLAUſE 1", (1,)),
        ("Section 1.1 Scope of the Agreement", None),
        ("1 Definitions", None),
    ],
)
def test_typed_numbers(text: str, value: tuple[int, ...] | None) -> None:
    found = read_typed(text)
    assert (found.readings[0].value if found else None) == value


def test_typed_numbers_of_titles() -> None:
    division = read_typed("Section 1.1 Scope of the Agreement", strong=True)
    heading = read_typed("1 Definitions", heading=True)
    assert division is not None and heading is not None  # noqa: PT018
    assert division.readings[0].value == (1, 1)
    assert heading.readings[0].value == (1,)


@pytest.mark.parametrize(
    ("text", "value", "end"),
    [
        ("SCHEDULES", None, 0), ("EXHIBITS", None, 0), ("SCHEDULE OF WORKS", (), 8),
        ("SCHEDULE A", (1,), 10), ("Exhibit No. 4", (4,), 13), ("FİRST SCHEDULE", (1,), 14),
        ("Annex IV", (4,), 8), ("Schedule" + " " * 50_000 + "!x", (), 8),
    ],
)  # fmt: skip
def test_attachments(text: str, value: tuple[int, ...] | None, end: int) -> None:
    found = read_attachment(text)
    assert (found.value if found else None) == value
    assert (found.end if found else 0) == end


def test_page_number_is_not_a_clause() -> None:
    footer = f"<w:ftr {SPACES}>{para(field('PAGE', '2'))}</w:ftr>"
    use = '<w:sectPr><w:footerReference r:id="r0"/></w:sectPr>'
    document = read_docx(docx(para("Body"), use, parts={"f.xml": ("footer", footer)}))
    assert [b.kind for b in document.blocks] == ["paragraph", "footer", "paragraph"]


def test_single_level_list_puts_everything_on_that_level() -> None:
    """A recipe printed by Word on the Mac counted on through paragraphs of level 1."""
    numbering = abstract(0, lvl(0, "%1."), extra='<w:multiLevelType w:val="singleLevel"/>')
    uses = [para("Text", num=1, level=i) for i in (0, 1, 0)]
    document = read_docx(docx(*uses, numbering=numbering + num(1, 0)))
    assert [b.label.text for b in document.blocks if b.label] == ["1.", "2.", "3."]


# Fields, bookmarks and notes


def test_field_without_an_end_hides_nothing() -> None:
    document = read_docx(docx(para("One"), para(char("begin") + code("PAGE")), para("Rest")))
    assert document.text == "One\nRest\n"
    assert [i.code for i in document.issues] == ["word.unclosed_field"]


def test_end_mark_inside_a_simple_field() -> None:
    simple = f'<w:fldSimple w:instr="PAGE">{char("end")}{run("4")}</w:fldSimple>'
    assert read_docx(docx(para(simple + run(" pages")))).text == "4 pages\n"


def test_clause_that_carries_the_end_of_the_contents() -> None:
    contents = char("begin") + code("TOC") + char("separate") + run("1. Term 3")
    document = read_docx(
        docx(
            para(contents), para(char("end") + run("Term"), num=1, level=0),
            para("Law", num=1, level=0), numbering=LEGAL,
        )
    )  # fmt: skip
    assert document.text == "1. Term 3\n1.\tTerm\n2.\tLaw\n"


def test_bookmarks_and_comments_between_paragraphs() -> None:
    comments = f'<w:comments {SPACES}><w:comment w:id="1">{para("Why?")}</w:comment></w:comments>'
    document = read_docx(
        docx(
            '<w:bookmarkStart w:id="1" w:name="_Ref1"/><w:commentRangeStart w:id="1"/>',
            para("One", num=1, level=0),
            table(["x"]),
            '<w:bookmarkEnd w:id="1"/><w:commentRangeEnd w:id="1"/>',
            para(field("REF _Ref1 \\r", "1")),
            numbering=LEGAL,
            parts={"comments.xml": ("comments", comments)},
        )
    )
    (comment,) = [a for a in document.annotations if a.kind == "comment"]
    assert document.text[comment.start : comment.end] == "One\nx"
    (reference,) = [a for a in document.annotations if a.kind == "ref"]
    assert dict(reference.attributes)["target"] == document.blocks[0].id
    assert not document.issues


def test_reference_to_2_does_not_fit_clause_12() -> None:
    clauses = [para("Text", num=1, level=0) for _ in range(11)]
    mark = '<w:bookmarkStart w:id="1" w:name="_Ref1"/><w:bookmarkEnd w:id="1"/>'
    document = read_docx(
        docx(
            *clauses, para(mark + run("Law"), num=1, level=0), para(field("REF _Ref1 \\r", "2")),
            numbering=LEGAL,
        )
    )  # fmt: skip
    (reference,) = [a for a in document.annotations if a.kind == "ref"]
    assert dict(reference.attributes)["stale"] is True


def test_control_around_a_table() -> None:
    control = (
        '<w:sdt><w:sdtPr><w:alias w:val="Fees"/></w:sdtPr><w:sdtContent>'
        f"{table(['a', 'b'])}</w:sdtContent></w:sdt>"
    )
    document = read_docx(docx(control))
    (found,) = document.annotations
    assert document.text[found.start : found.end] == "a\tb"


def notes_file(rule: str, settings: str = "") -> bytes:
    """Three notes, the last in a second section."""
    notes = "".join(f'<w:footnote w:id="{i}">{para("Note")}</w:footnote>' for i in range(3))
    calls = [f'<w:r><w:footnoteReference w:id="{i}"/></w:r>' for i in range(3)]
    section = f"<w:sectPr><w:footnotePr>{rule}</w:footnotePr></w:sectPr>"
    return docx(
        para(run("A") + calls[0] + calls[1], extra=section), para(run("B") + calls[2]), section,
        parts={
            "footnotes.xml": ("footnotes", f"<w:footnotes {SPACES}>{notes}</w:footnotes>"),
            "settings.xml": ("settings", f"<w:settings {SPACES}>{settings}</w:settings>"),
        },
    )  # fmt: skip


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        ("", ["1", "2", "3"]),
        ('<w:numStart w:val="5"/>', ["5", "6", "7"]),
        ('<w:numRestart w:val="eachSect"/>', ["1", "2", "1"]),
        ('<w:numFmt w:val="lowerLetter"/>', ["a", "b", "c"]),
    ],
)
def test_numbers_of_notes(rule: str, expected: list[str]) -> None:
    document = read_docx(notes_file(rule))
    assert [b.label.text for b in document.blocks if b.label] == expected


def test_note_called_twice_is_written_once() -> None:
    call = '<w:r><w:footnoteReference w:id="2"/></w:r>'
    notes = f'<w:footnotes {SPACES}><w:footnote w:id="2">{para("Note")}</w:footnote></w:footnotes>'
    document = read_docx(
        docx(para(run("A") + call + run("B") + call), parts={"n.xml": ("footnotes", notes)})
    )
    assert document.text == "AB\n1\tNote\n"
    assert [(a.start, a.text) for a in document.annotations] == [(1, "1"), (2, "1")]


# Damage and attacks


def test_hidden_mark_before_a_typed_number() -> None:
    document = read_docx(docx(para("Intro", mark="<w:vanish/>"), para("1. Text")))
    assert document.text == "Intro 1. Text\n"


def test_text_box_after_a_clause_stays_inside_it() -> None:
    box = f"<w:r><w:pict><w:txbxContent>{para('Box')}</w:txbxContent></w:pict></w:r>"
    document = read_docx(
        docx(para("One", num=1, level=0), para(box), para("More", extra='<w:ind w:left="720"/>'),
             numbering=LEGAL)
    )  # fmt: skip
    (found,) = [b for b in document.blocks if b.kind == "textbox"]
    assert found.parent == document.blocks[0].id


def test_only_the_packing_that_word_uses() -> None:
    for method in (zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", method) as archive:
            archive.writestr("word/document.xml", "<a/>")
        with pytest.raises(WordReadError) as caught:
            read_docx(stream.getvalue())
        assert caught.value.code == "word.unreadable_zip"


def test_zip_with_its_start_cut_off() -> None:
    with pytest.raises(WordReadError):
        read_docx(docx(para("Text"))[10:])


def test_deep_choices_inside_a_run() -> None:
    deep = "<mc:AlternateContent><mc:Choice>" * 5000 + "</mc:Choice></mc:AlternateContent>" * 5000
    assert read_docx(docx(para(f"<w:r>{deep}</w:r>"), para("After"))).text == "After\n"


def test_large_files_stay_quick() -> None:
    """Each of these once took time in proportion to the square of its size."""
    size = 4000
    chain = "".join(
        f'<w:style w:type="paragraph" w:styleId="s{i}"><w:basedOn w:val="s{i - 1}"/></w:style>'
        for i in range(size)
    )
    for body, options in (
        ([para(deleted("x"), mark=GONE) for _ in range(size)], {}),
        ([para("x", style=f"s{i}") for i in range(size)], {"styles": chain}),
        ([para(deleted("x") * size)], {}),
        ([para(run("x", "<w:vanish/>") * size)], {}),
        ([para((char("begin") + char("separate")) * size), *[para("x")] * size], {}),
        ([para(field("REF a", "x" * 100) * size)], {}),
        ([para("(b) x", extra=f'<w:ind w:left="{i * 200}"/>') for i in range(size)], {}),
        (
            [para("x", num=1, level=0) for _ in range(size)],
            {"numbering": abstract(0, lvl(0, "%1" * size)) + num(1, 0)},
        ),
    ):
        assert len(read_docx(docx(*body, **options)).text) < 300 * size
