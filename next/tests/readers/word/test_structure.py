"""The text, the tree and the annotations that a Word file becomes."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from lexnext import Annotation, Block, Document
from lexnext.readers.word import read_docx
from tests.readers.word.build import (
    LEGAL,
    SPACES,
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

NESTED = docx(
    para("Term", num=1, level=0),
    para("The term is one year.", num=1, level=1),
    para("It ends if:", num=1, level=1),
    para("a party gives notice; or", num=1, level=2),
    para("a party is insolvent.", num=1, level=2),
    para("In either case fees stay due.", extra='<w:ind w:left="1440"/>'),
    para("Law", num=1, level=0),
    numbering=LEGAL,
)


def show(document: Document) -> list[str]:
    """Draw the tree, one block a line."""
    depth: dict[str | None, int] = {None: -1}
    out = []
    for block in document.blocks:
        depth[block.id] = depth[block.parent] + 1
        label = f" {block.label.full}" if block.label else ""
        out.append(f"{'  ' * depth[block.id]}{block.kind}{label}")
    return out


def notes(document: Document, kind: str) -> list[Annotation]:
    """Return the annotations of one kind."""
    return [a for a in document.annotations if a.kind == kind]


def only(document: Document, kind: str) -> Block:
    """Return the one block of a kind."""
    (found,) = [b for b in document.blocks if b.kind == kind]
    return found


def words(document: Document, block: Block | Annotation) -> str:
    """Return the text of a block or annotation."""
    return document.text[block.start : block.end]


def test_clauses_hold_what_is_under_them() -> None:
    document = read_docx(NESTED)
    assert document.text == (
        "1.\tTerm\n1.1\tThe term is one year.\n1.2\tIt ends if:\n(a)\ta party gives notice; or\n"
        "(b)\ta party is insolvent.\nIn either case fees stay due.\n2.\tLaw\n"
    )
    assert show(document) == [
        "clause 1", "  heading",
        "  clause 1.1", "    paragraph",
        "  clause 1.2", "    paragraph",
        "    clause 1.2(a)", "      paragraph",
        "    clause 1.2(b)", "      paragraph",
        "    paragraph",
        "clause 2", "  paragraph",
    ]  # fmt: skip
    label = next(b.label for b in document.blocks if b.label and b.label.text == "(b)")
    assert label is not None
    assert (label.value, label.origin) == ((1, 2, 2), "automatic")


def test_typed_numbers_give_the_same_tree() -> None:
    document = read_docx(
        docx(
            para("2.1 The Buyer shall pay:"), para("(a) at once; or"), para("(b) later."),
            para("2.2 Risk passes on delivery."),
        )
    )  # fmt: skip
    clauses = [b.label for b in document.blocks if b.label]
    assert [c.full for c in clauses] == ["2.1", "2.1(a)", "2.1(b)", "2.2"]
    assert {c.origin for c in clauses} == {"typed"}


def test_schedule_holds_its_own_clauses() -> None:
    document = read_docx(
        docx(
            para("Payment is due on delivery.", num=1, level=0),
            para("SCHEDULE 1", extra='<w:jc w:val="center"/>'),
            para("1. The goods are listed here."),
        numbering=LEGAL)
    )  # fmt: skip
    schedule = only(document, "attachment")
    assert schedule.label is not None
    assert (schedule.label.text, schedule.label.full) == ("SCHEDULE 1", "Schedule 1")
    assert schedule.parent is None
    assert show(document)[2:] == [
        "attachment Schedule 1", "  heading", "  clause 1", "    paragraph",
    ]  # fmt: skip


def test_bullets_are_not_clauses() -> None:
    data = docx(
        para("Point", num=1, level=0), numbering=abstract(0, lvl(0, "•", "bullet")) + num(1, 0)
    )
    (block,) = read_docx(data).blocks
    assert (block.kind, dict(block.attributes)["bullet"]) == ("paragraph", "•")


def test_heading_and_body_on_one_line() -> None:
    """A style separator joins two paragraphs that keep their own styles."""
    styles = (
        '<w:style w:type="paragraph" w:styleId="H"><w:name w:val="heading 2"/><w:pPr>'
        '<w:outlineLvl w:val="1"/></w:pPr></w:style>'
    )
    document = read_docx(
        docx(
            para("Term.", style="H", num=1, level=0, mark="<w:vanish/><w:specVanish/>"),
            para("It is one year."),
            numbering=LEGAL,
            styles=styles,
        )
    )
    assert document.text == "1.\tTerm. It is one year.\n"
    assert show(document) == ["clause 1", "  heading", "  paragraph"]


def test_table() -> None:
    wide = '<w:tcPr><w:gridSpan w:val="2"/></w:tcPr>'
    tall = '<w:tcPr><w:vMerge w:val="restart"/></w:tcPr>'
    data = docx(
        "<w:tbl><w:tr><w:trPr><w:tblHeader/></w:trPr>"
        f"<w:tc>{wide}{para('Fees')}</w:tc></w:tr>"
        f"<w:tr><w:tc>{tall}{para('Year')}</w:tc><w:tc>{para('1')}</w:tc></w:tr>"
        f"<w:tr><w:tc><w:tcPr><w:vMerge/></w:tcPr>{para()}</w:tc><w:tc>{para('2')}</w:tc></w:tr>"
        "</w:tbl>"
    )
    document = read_docx(data)
    cells = [b for b in document.blocks if b.kind == "table.cell"]
    assert document.text == "Fees\nYear\t1\n\t2\n"
    assert [(words(document, c), dict(c.attributes)) for c in cells] == [
        ("Fees", {"row": 0, "column": 0, "columns": 2}),
        ("Year", {"row": 1, "column": 0, "rows": 2}),
        ("1", {"row": 1, "column": 1}),
        ("2", {"row": 2, "column": 1}),
    ]
    rows = [b for b in document.blocks if b.kind == "table.row"]
    assert [dict(r.attributes).get("header") for r in rows] == [True, None, None]
    assert not [b for b in document.blocks if b.kind == "clause"]


def test_contract_laid_out_as_a_table_has_clauses() -> None:
    document = read_docx(
        docx(
            table(
                ["1.1", "The Supplier shall deliver the Goods to the Buyer on the due date."],
                ["1.2", "The Buyer shall pay the Price within thirty days of the invoice."],
            )
        )
    )
    clauses = [b for b in document.blocks if b.kind == "clause"]
    assert [c.label.full for c in clauses if c.label] == ["1.1", "1.2"]
    assert words(document, clauses[0]).endswith("on the due date.")


def test_notes_follow_the_body() -> None:
    def part(kind: str, text: str) -> tuple[str, str]:
        xml = f'<w:{kind}s {SPACES}><w:{kind} w:id="2">{para(text)}</w:{kind}></w:{kind}s>'
        return kind + "s", xml

    def mark(kind: str) -> str:
        return f'<w:r><w:{kind}Reference w:id="2"/></w:r>'

    document = read_docx(
        docx(
            para(run("Fees") + mark("footnote") + run(" are due") + mark("endnote")),
            parts={
                "footnotes.xml": part("footnote", "Net of tax."),
                "endnotes.xml": part("endnote", "In full."),
            },
        )
    )
    assert document.text == "Fees are due\n1\tNet of tax.\ni\tIn full.\n"
    (call,) = notes(document, "footnote.ref")
    assert (call.start, call.text) == (4, "1")
    assert dict(call.attributes)["target"] == only(document, "footnote").id


def test_headers_come_once_and_last() -> None:
    use = '<w:headerReference w:type="default" r:id="r0"/>'
    document = read_docx(
        docx(
            para("One", extra=f"<w:sectPr>{use}</w:sectPr>"),
            para("Two"),
            f"<w:sectPr>{use}</w:sectPr>",
            parts={"h.xml": ("header", f"<w:hdr {SPACES}>{para('Draft 3')}</w:hdr>")},
        )
    )  # fmt: skip
    assert document.text == "One\nTwo\nDraft 3\n"
    assert dict(only(document, "header").attributes) == {"section": 1, "pages": "default"}


def test_comments_with_replies() -> None:
    comments = (
        f"<w:comments {SPACES}>"
        '<w:comment w:id="1" w:author="Ann"><w:p w14:paraId="A1"><w:r><w:t>Why?</w:t></w:r></w:p>'
        '</w:comment><w:comment w:id="2" w:author="Bo"><w:p w14:paraId="A2"><w:r><w:t>Law.</w:t>'
        "</w:r></w:p></w:comment></w:comments>"
    )
    extended = (
        f'<w15:commentsEx {SPACES}><w15:commentEx w15:paraId="A1" w15:done="1"/>'
        '<w15:commentEx w15:paraId="A2" w15:paraIdParent="A1" w15:done="0"/></w15:commentsEx>'
    )
    document = read_docx(
        docx(
            para(
                run("The ") + '<w:commentRangeStart w:id="1"/>' + run("fee")
                + '<w:commentRangeEnd w:id="1"/><w:r><w:commentReference w:id="1"/></w:r>'
                + run(" is due")
            ),
            parts={
                "comments.xml": ("comments", comments),
                "commentsExtended.xml": ("commentsExtended", extended),
            },
        )
    )  # fmt: skip
    first, reply = notes(document, "comment")
    assert words(document, first) == words(document, reply) == "fee"
    assert (first.text, reply.text) == ("Why?", "Law.")
    assert dict(first.attributes)["resolved"] is True
    assert dict(reply.attributes)["reply_to"] == "1"


def test_three_views_of_tracked_changes() -> None:
    data = docx(para(run("Pay ") + deleted("ten") + inserted(run("twelve")) + run(" pounds")))
    final, original, both = (read_docx(data, revisions=v) for v in ("final", "original", "all"))
    assert (final.text, original.text) == ("Pay twelve pounds\n", "Pay ten pounds\n")
    assert both.text == "Pay tentwelve pounds\n"
    (gone,) = notes(final, "revision.delete")
    (new,) = notes(final, "revision.insert")
    assert (gone.start, gone.end, gone.text) == (4, 4, "ten")
    assert (words(final, new), dict(new.attributes)["author"]) == ("twelve", "Ann")
    assert dict(final.metadata)["tracked_changes"] is True


def test_deleted_paragraph_mark_joins_two_paragraphs() -> None:
    data = docx(para("One ", mark='<w:del w:id="1" w:author="Ann"/>'), para("two"))
    assert read_docx(data).text == "One two\n"
    assert read_docx(data, revisions="original").text == "One\ntwo\n"


def test_controls_and_links() -> None:
    def control(properties: str, content: str) -> str:
        return (
            f"<w:sdt><w:sdtPr>{properties}</w:sdtPr><w:sdtContent>{content}</w:sdtContent></w:sdt>"
        )

    document = read_docx(
        docx(
            control('<w:alias w:val="Party"/>', para("Acme Ltd")),
            para(run("On ") + control("<w:showingPlcHdr/>", run("[date]"))),
            para(field('HYPERLINK "https://example.com/"', "site")),
        )
    )
    (party,), (date,), (link,) = (notes(document, k) for k in ("control", "placeholder", "link"))
    assert (words(document, party), dict(party.attributes)["name"]) == ("Acme Ltd", "Party")
    assert words(document, date) == "[date]"
    assert dict(link.attributes)["address"] == "https://example.com/"


def test_contents_are_not_clauses() -> None:
    document = read_docx(docx(para(field("TOC \\o", "1. Term 3")), para("1. Term")))
    assert document.blocks[0].kind == "contents"
    assert len([b for b in document.blocks if b.kind == "clause"]) == 1


def test_headings_that_borrow_a_contents_style_are_clauses() -> None:
    style = '<w:style w:type="paragraph" w:styleId="T"><w:name w:val="{}"/></w:style>'
    data = [para("Scope", style="T", num=1, level=0), para("It covers all.", num=1, level=1)]
    for name in ("TOC 2-2", "toc 2"):
        document = read_docx(docx(*data, numbering=LEGAL, styles=style.format(name)))
        assert show(document)[0] == "clause 1"
    entry = docx(para("Scope 4", style="T"), styles=style.format("toc 2"))
    assert [b.kind for b in read_docx(entry).blocks] == ["contents"]


def test_special_characters() -> None:
    inner = "<w:tab/><w:br/><w:noBreakHyphen/><w:softHyphen/>"
    symbol = '<w:sym w:font="Symbol" w:char="F0B7"/>'
    assert read_docx(docx(para(run("a") + f"<w:r>{inner}{symbol}</w:r>"))).text == "a\t\n-•\n"


def test_origins_lead_back_to_the_file() -> None:
    document = read_docx(
        docx(para("Zero"), para(run("One ") + run("two"), num=1, level=0), numbering=LEGAL)
    )
    found = {document.text[o.start : o.end]: o for o in document.origins}
    assert found["two"].locator == "docx:word/document.xml#p=1;r=2"
    assert dict(found["two"].attributes) == {"offset": 0}
    assert "generated" in dict(found["1."].attributes)


@pytest.mark.parametrize("view", ["final", "original", "all"])
def test_document_is_the_same_each_time_and_well_formed(view: str) -> None:
    first, second = (read_docx(NESTED, revisions=view) for _ in "12")  # type: ignore[arg-type]
    assert first == second
    by_id = {b.id: b for b in first.blocks}
    for block in first.blocks:
        if block.parent is not None:
            parent = by_id[block.parent]
            assert parent.start <= block.start <= block.end <= parent.end


def test_sources(tmp_path: Path) -> None:
    path = tmp_path / "contract.docx"
    path.write_bytes(NESTED)
    expected = read_docx(NESTED)
    assert read_docx(path) == read_docx(str(path)) == read_docx(io.BytesIO(NESTED)) == expected
    with pytest.raises(TypeError, match="binary"):
        read_docx(io.StringIO("text"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="revisions"):
        read_docx(NESTED, revisions="latest")  # type: ignore[arg-type]


def test_words_struck_out_and_underlined_twice():
    body = (
        run("Pay ")
        + run("ten", "<w:strike/>")
        + run("twelve", '<w:u w:val="double"/>')
        + run(" dollars in ")
        + run("May", "<w:dstrike/>")
        + run("June", '<w:u w:val="single"/>')
        + run(", not later", '<w:strike w:val="0"/>')
    )
    document = read_docx(docx(para(body)))
    assert document.text.strip() == "Pay tentwelve dollars in MayJune, not later"
    marks = [
        (a.kind.removeprefix("emphasis."), document.text[a.start : a.end])
        for a in document.annotations
    ]
    assert sorted(marks) == [
        ("double_underline", "twelve"),
        ("strike", "May"),
        ("strike", "ten"),
        ("underline", "June"),
        ("underline", "twelve"),
    ]
    assert [i.code for i in document.issues] == ["word.struck_text"]


def test_two_strikes_from_a_style_and_the_words_cancel():
    styles = (
        '<w:style w:type="paragraph" w:styleId="Old"><w:rPr><w:strike/></w:rPr></w:style>'
        '<w:style w:type="character" w:styleId="Gone"><w:rPr><w:strike/></w:rPr></w:style>'
    )
    text = para(run("one ") + run("two", '<w:rStyle w:val="Gone"/>'), style="Old")
    document = read_docx(docx(text, styles=styles))
    assert [
        document.text[a.start : a.end] for a in document.annotations if a.kind == "emphasis.strike"
    ] == ["one "]
