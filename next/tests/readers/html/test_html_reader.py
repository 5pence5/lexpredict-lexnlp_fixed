# SPDX-License-Identifier: MIT

"""The web page reader, on pages written for these tests."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from lexnext import Document
from lexnext.files import open_document
from lexnext.readers.html import HtmlReadError, read_html, reader
from tests.clock import least_seconds


def read(page: str) -> Document:
    return read_html(page.encode())


def marked(document: Document, kind: str) -> list[str]:
    return [document.text[a.start : a.end] for a in document.annotations if a.kind == kind]


def codes(document: Document) -> list[str]:
    return [issue.code for issue in document.issues]


def test_paragraphs_and_headings() -> None:
    d = read(
        "<title>Deed &amp; more</title><h2>1. Rent</h2><p>Pay\n  on <b>time</b>.<p>Next<br>line"
    )
    assert d.text == "1. Rent\n\nPay on time.\n\nNext\nline"
    assert [(b.kind, d.text[b.start : b.end]) for b in d.blocks] == [
        ("heading", "1. Rent"),
        ("paragraph", "Pay on time."),
        ("paragraph", "Next\nline"),
    ]
    assert dict(d.metadata) == {"title": "Deed & more"}
    assert marked(d, "emphasis.bold") == ["time"]


@pytest.mark.parametrize(
    "words",
    [
        "<strike>ten</strike>",
        "<s>ten</s>",
        "<del>ten</del>",
        '<span style="text-decoration:line-through">ten</span>',
        '<font style="TEXT-DECORATION: line-through">ten</font>',
    ],
)
def test_struck_words_stay_in_the_text_with_a_mark(words: str) -> None:
    d = read(f"<p>Pay {words} dollars.</p>")
    assert d.text == "Pay ten dollars."
    assert marked(d, "emphasis.strike") == ["ten"]
    assert codes(d) == ["html.struck_text"]


@pytest.mark.parametrize(
    "words",
    [
        '<u style="border-bottom:1pt double">ten</u>',
        '<span style="text-decoration: underline double">ten</span>',
        '<span style="border-bottom: 3px double #0000ff">ten</span>',
    ],
)
def test_words_underlined_twice(words: str) -> None:
    d = read(f"<p>Pay {words} dollars.</p>")
    assert marked(d, "emphasis.double_underline") == ["ten"]


def test_a_mark_ends_with_its_element() -> None:
    d = read("<p><u>one</u> two <u>three</p><p>four</u> five</p>")
    assert marked(d, "emphasis.underline") == ["one", "three", "four"]


@pytest.mark.parametrize(
    ("tag", "style", "expected"),
    [
        ("del", "text-decoration: underline", ["underline"]),
        ("ins", "text-decoration-line: line-through", ["strike"]),
        ("s", "text-decoration-style: double", ["strike"]),
        ("u", "text-decoration-style: double", ["double_underline", "underline"]),
        ("s", "text-decoration: line-through; text-decoration-line: none", []),
        ("s", "text-decoration-line: underline; text-decoration: none", []),
        ("span", "text-decoration:line-through !important; text-decoration:none", ["strike"]),
        ("span", "text-decoration:none! important; text-decoration-line:line-through", []),
        (
            "span",
            "text-decoration:none!important; text-decoration:line-through!important",
            ["strike"],
        ),
        ("span", "text-decoration:line-through/* formerly deleted; still struck */", ["strike"]),
        ("span", "color:red; content:';text-decoration:line-through;'", []),
        ("span", "background:url(data:,;text-decoration:line-through;)", []),
        ("span", "font-weight:bold!important; font-weight:normal", ["bold"]),
        ("em", "font-style:normal! IMPORTANT; font-style:italic", []),
    ],
)
def test_inline_style_can_replace_the_marks_of_a_tag(
    tag: str, style: str, expected: list[str]
) -> None:
    d = read(f'<p>Pay <{tag} style="{style}">ten</{tag}> dollars.</p>')
    assert d.text == "Pay ten dollars."
    assert [a.kind for a in d.annotations] == [f"emphasis.{kind}" for kind in expected]
    assert all(d.text[a.start : a.end] == "ten" for a in d.annotations)
    assert ("html.struck_text" in codes(d)) == ("strike" in expected)


def test_a_child_does_not_undo_the_line_through_its_parent() -> None:
    d = read('<del>pay <span style="text-decoration:none">ten</span> dollars</del>')
    assert marked(d, "emphasis.strike") == ["pay ten dollars"]


@pytest.mark.parametrize(
    ("style", "amount"),
    [
        ("display:none ! important", "$100"),
        ("display:none/**/", "$100"),
        ("display:none!important; display:inline", "$100"),
        ("display:none; display:invalid", "$100"),
        ("visibility:hidden!important; visibility:visible", "$100"),
        ("display:inline !important; display:none", "$15000"),
        ("display:none!important; display:inline !important", "$15000"),
    ],
)
def test_hidden_digits_obey_style_priority(style: str, amount: str) -> None:
    d = read(f'<p>Pay $1<span style="{style}">50</span>00.</p>')
    assert d.text == f"Pay {amount}."
    assert ("html.hidden_text" in codes(d)) == (amount == "$100")


@pytest.mark.parametrize(
    "hidden",
    [
        "<section hidden>50</section>",
        "<div style='display: none'><b style='visibility:visible'>50</b></div>",
        "<table hidden><tr><td>50</td></tr></table>",
        "<article style='visibility: hidden'>50</article>",
        "<br hidden>",
        "<hr style='display:none'>",
    ],
)
def test_hidden_layout_does_not_split_an_amount(hidden: str) -> None:
    d = read(f"<div>Pay $1{hidden}00.</div>")
    assert d.text == "Pay $100."
    assert [b.kind for b in d.blocks] == ["paragraph"]
    assert codes(d) == ["html.hidden_text"]


def test_a_visible_child_can_override_visibility_but_not_display_none() -> None:
    child = '<b style="visibility:visible">not </b>'
    outer = f'<div style="visibility:hidden">draft {child} terms</div>'
    omitted = f'<div style="display:none">{child}</div>'
    d = read(f"<div>The Buyer shall {outer}{omitted}pay.</div>")
    assert d.text == "The Buyer shall not pay."
    assert marked(d, "emphasis.bold") == ["not"]


def test_an_inline_display_can_override_the_hidden_attribute() -> None:
    d = read('<p>The Buyer shall <span hidden style="display:inline">not </span>pay.</p>')
    assert d.text == "The Buyer shall not pay."


def test_a_format_that_continues_after_a_paragraph_keeps_its_own_visibility() -> None:
    d = read("<p>Pay <b hidden>ten</p><p>million</b> dollars.</p>")
    assert d.text.split() == ["Pay", "dollars."]
    d = read("<p hidden>Pay <b>ten</p><p>million</b> dollars.</p>")
    assert d.text.split() == ["million", "dollars."]


def test_tables_have_rows_and_cells() -> None:
    d = read(
        "<table><tr><td>Rent</td><td>$</td><td>100</td></tr>"
        "<tr><td>Fee</td><td>$</td><td>20</td></tr></table><p>After</p>"
    )
    assert d.text == "Rent\t$100\nFee\t$20\n\nAfter"
    kinds = [b.kind for b in d.blocks]
    assert kinds.count("table") == 1
    assert kinds.count("table.row") == 2


def test_a_table_that_only_sets_out_a_clause_is_running_text() -> None:
    d = read("<table><tr><td>(a)</td><td><p>The Tenant shall pay.</p></td></tr></table>")
    assert d.text == "(a)\tThe Tenant shall pay."
    assert [b.kind for b in d.blocks] == ["paragraph"]


def test_list_numbers_are_written_out() -> None:
    d = read("<ol type=a><li>one<li>two</ol><ol start=4><li>four</ol>")
    words = d.text.split()
    assert [w for w in words if w in {"one", "two", "four"}] == ["one", "two", "four"]
    assert [w.strip("().") for w in words[::2]] == ["a", "b", "4"]


@pytest.mark.parametrize(
    ("settings", "labels"),
    [
        ("reversed", ["4.", "8.", "7.", "6."]),
        ("reversed start=0", ["0.", "8.", "7.", "6."]),
        ("reversed start=12 type=A", ["L.", "H.", "G.", "F."]),
        ("reversed start=invalid type=i", ["iv.", "viii.", "vii.", "vi."]),
        ("start=-1", ["-1.", "8.", "9.", "10."]),
    ],
)
def test_a_list_can_count_down_and_restart(settings: str, labels: list[str]) -> None:
    d = read(f"<ol {settings}><li>Price<li value=8>Freight<li>Delivery<li>Term</ol>")
    assert d.text.split()[::2] == labels


def test_reversed_lists_count_their_own_items_that_take_up_space() -> None:
    d = read(
        "<ol reversed><li>Goods<ol reversed type=A><li>Price<li>Freight</ol>"
        "<li hidden>Excluded<li style='visibility:hidden'>Invisible"
        "<li style='list-style:none'>Delivery<li>Term"
    )
    assert d.text.split() == [
        "4.",
        "Goods",
        "B.",
        "Price",
        "A.",
        "Freight",
        "Delivery",
        "1.",
        "Term",
    ]


def test_a_reversed_list_keeps_marks_with_their_words() -> None:
    d = read("<ol reversed><li><del>Old</del>New<li>End</ol>")
    assert d.text == "2.\tOldNew\n\n1.\tEnd"
    assert marked(d, "emphasis.strike") == ["Old"]


@pytest.mark.parametrize(
    "page",
    [
        '<p><font style="padding-right:41px">6.6</font><u>Primary</u> bank</p>',
        '<p><font>6.6</font><font style="padding-left:27pt">Primary</font> bank</p>',
        '<p>6.6<font style="margin-left:108pt;"></font>Primary bank</p>',
        '<p><font style="display:inline-block;width:36pt">6.6</font><u>Primary</u> bank</p>',
    ],
)
def test_room_between_words_is_a_space(page: str) -> None:
    assert read(page).text == "6.6 Primary bank"


def test_a_little_room_inside_a_word_is_no_space() -> None:
    assert read('<p>P<font style="margin-left:1px">rimary</font></p>').text == "Primary"


def test_hidden_words_and_programs_are_left_out() -> None:
    d = read(
        "<style>p{}</style><script>if (a<b) { pay() }</script>"
        '<p>Seen<span style="display:none"> unseen</span></p><!-- note -->'
    )
    assert d.text == "Seen"
    assert codes(d) == ["html.hidden_text"]


def test_nothing_is_fetched(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise AssertionError("the reader opened a connection")

    monkeypatch.setattr("socket.socket.connect", refuse)
    d = read('<img src="http://example.com/x.png"><link href="http://example.com/a.css"><p>Text')
    assert d.text == "Text"


@pytest.mark.parametrize(
    ("page", "text", "problems"),
    [
        ("<p>“é”".encode(), "“é”", []),
        ("<p>“é”".encode("utf-16"), "“é”", []),
        ("<p>“é”".encode("cp1252"), "“é”", ["html.guessed_encoding"]),
        (b"<meta charset=iso-8859-1><p>\x93\xe9\x94", "“é”", []),
        (b"<meta charset=no-such-thing><p>plain", "plain", []),
        (b"<meta charset=utf-7><p>+ADw-", "+ADw-", []),
        (b"<p>&#147;x&#148;&nbsp;y", "“x” y", []),
    ],
)
def test_encodings(page: bytes, text: str, problems: list[str]) -> None:
    d = read_html(page)
    assert d.text == text
    assert codes(d) == problems


def test_the_wrapper_of_an_edgar_file_is_left_out() -> None:
    d = read("<DOCUMENT>\n<TYPE>EX-10.1\n<TEXT>\n<html><p>Lease</html>\n</TEXT>\n</DOCUMENT>")
    assert d.text == "Lease"


def test_a_filing_in_plain_text_keeps_its_lines() -> None:
    d = read(
        "<DOCUMENT>\n<TEXT>\n<PAGE>\n   1.  Rent\n\nPay A &amp; B\n$5.\n\n<TABLE>\n<CAPTION>\n"
        " Year\n<S>      <C>\n 2001     $5\n</TABLE>\n</TEXT>"
    )
    assert "   1.  Rent\n\nPay A & B\n$5." in f"\n{d.text}"
    assert " 2001     $5" in d.text
    assert "<" not in d.text
    assert "Pay A & B\n$5." in [d.text[b.start : b.end] for b in d.blocks]
    assert not d.annotations


def test_unwrapped_edgar_columns_are_not_deletions() -> None:
    d = read("<TABLE>\n<CAPTION>Price\n<S>      <C>\n 2001     $5\n</TABLE>")
    assert "2001     $5" in d.text
    assert "<" not in d.text
    assert not d.annotations


@pytest.mark.parametrize("tag", ["section", "article", "header", "mark", "sub", "sup", "code"])
def test_a_fragment_can_hide_words_without_a_body_or_paragraph(tag: str) -> None:
    d = read(f"<{tag} hidden>Pay $1,000.</{tag}>Pay $50.")
    assert d.text == "Pay $50."
    assert codes(d) == ["html.hidden_text"]


@pytest.mark.parametrize("tag", ["template", "noscript", "object", "iframe"])
def test_a_fragment_can_start_with_something_that_is_left_out(tag: str) -> None:
    assert read(f"<{tag}>Superseded terms</{tag}>New terms").text == "New terms"


def test_a_comment_is_not_part_of_the_text_even_on_its_own() -> None:
    assert read("Pay <!--draft: $100,000-->$50.").text == "Pay $50."


def test_sources(tmp_path: Path) -> None:
    file = tmp_path / "lease.HTM"
    file.write_bytes(b"<p>Lease")
    assert read_html(file).source_id == "lease.HTM"
    assert read_html(io.BytesIO(b"<p>Lease")).text == "Lease"
    assert open_document(file).text == "Lease"


def test_what_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(HtmlReadError) as error:
        read_html(b"PK\x03\x04\0\0\0\0")
    assert error.value.code == "html.not_text"
    assert codes(read_html(b"")) == ["html.no_text"]
    monkeypatch.setattr(reader, "MAX_BYTES", 10)
    with pytest.raises(HtmlReadError) as error:
        read_html(b"<p>" + b"x" * 10)
    assert error.value.code == "html.too_large"


def test_deep_nesting_keeps_the_words() -> None:
    d = read("<div>" * 50_000 + "deep" + "</div>" * 50_000 + "<p>after")
    assert d.text.split() == ["deep", "after"]
    assert "html.too_deep" in codes(d)


@pytest.mark.parametrize(
    "piece",
    ["<", "<!--", "<a ", '<a b="', "&", "&#", "</", "<![CDATA[", "<b>", "<p>", "<table>", "<td>",
     "<ol><li>", "</p>", "<b><p>", "<i><b></i>", "<table><tr><td>", "<script>", "<?", "<!DOCTYPE ",
     '<div style="a:b;', " ", "\xa0", "\n", "<span><u>x</span>", "<u>a<s>b</u>c</s>",
     "<meta charset=x>"],
)  # fmt: skip
def test_time_grows_with_the_size_only(piece: str) -> None:
    def seconds(size: int) -> float:
        page = (piece * (size // len(piece))).encode()
        return least_seconds(lambda: read_html(page))

    seconds(20_000)
    assert seconds(400_000) < 8 * seconds(100_000) + 0.5


def test_a_table_beside_other_text_keeps_its_rows() -> None:
    table = "<table><tr><td>Rate</td><td>5%</td></tr><tr><td>Fee</td><td>2%</td></tr></table>"
    document = read(f"<table><tr><td>{table}</td><td>Beside it</td></tr></table>")
    assert document.text == "Rate\t5%\nFee\t2%\n\nBeside it"
    assert len(document.blocks_of("table.row")) == 2
