"""Word files come from strangers, so a bad one must fail clearly and quickly."""

from __future__ import annotations

import io
import subprocess
import sys
import zipfile
from typing import Any

import pytest

from lexnext.readers.word import Limits, WordReadError, package, read_docx, read_versions
from tests.readers.word.build import SPACES, WHO, docx, para, run, table

OLE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def main(xml: str | bytes) -> bytes:
    """A file with this main part."""
    return docx(raw={"word/document.xml": xml if isinstance(xml, bytes) else xml.encode()})


def body(content: str) -> str:
    """A main part with this body."""
    return f"<w:document {SPACES}><w:body>{content}</w:body></w:document>"


def refused(data: bytes, limits: Limits | None = None) -> str:
    """Return the code with which a file is refused."""
    with pytest.raises(WordReadError) as caught:
        read_docx(data, limits=limits)
    return caught.value.code


def test_what_is_not_a_docx_file() -> None:
    assert refused(b"") == "word.not_a_zip"
    assert refused(b"plain text") == "word.not_a_zip"
    assert refused(OLE + bytes(600)) == "word.old_format"
    assert refused(OLE + bytes(600) + "EncryptedPackage".encode("utf-16-le")) == "word.encrypted"
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("xl/workbook.xml", "<workbook/>")
    assert refused(stream.getvalue()) == "word.no_document"


def test_broken_xml() -> None:
    assert refused(main("<w:document")) == "word.bad_xml"
    assert refused(main("")) == "word.bad_xml"
    assert refused(main(f"<w:document {SPACES}/>")) == "word.no_document"
    assert refused(main(b'<?xml version="1.0" encoding="no-such"?><a/>')) == "word.bad_xml"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_entities_are_refused(encoding: str) -> None:
    attack = '<!DOCTYPE d [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;"><!ENTITY f SYSTEM "file:///etc/passwd">]>'
    text = f'<?xml version="1.0" encoding="{encoding}"?>{attack}{body(para("&b;&f;"))}'
    assert refused(main(text.encode(encoding))) == "word.doctype"


def test_file_that_unpacks_to_too_much(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(package, "MAX_PART_BYTES", 10_000)
    assert refused(docx(para("a" * 20_000))) == "word.too_large"


def test_damaged_zip() -> None:
    data = bytearray(docx(para("Text " * 500)))
    start = data.index(b"word/document.xml") + 40
    data[start : start + 20] = bytes(20)
    assert refused(bytes(data)) == "word.damaged"


@pytest.mark.parametrize(
    ("opening", "closing"),
    [
        ("<w:sdt><w:sdtContent>", "</w:sdtContent></w:sdt>"),
        ("<w:tbl><w:tr><w:tc>", "</w:tc></w:tr></w:tbl>"),
        ('<w:ins w:id="1">', "</w:ins>"),
        ("<w:tbl><w:sdt><w:sdtContent>", "</w:sdtContent></w:sdt></w:tbl>"),
        ("<w:p><w:r><w:pict><w:txbxContent>", "</w:txbxContent></w:pict></w:r></w:p>"),
        ('<w:p><w:smartTag w:element="a">', "</w:smartTag></w:p>"),
    ],
)
def test_deep_nesting(opening: str, closing: str) -> None:
    deep = para("Before") + opening * 20_000 + para("x") + closing * 20_000 + para("After")
    document = read_docx(docx(deep))
    assert document.text.startswith("Before\n")
    assert document.text.endswith("After\n")


def test_ordinary_nesting_is_read() -> None:
    inner = para("Deep")
    for _ in range(10):
        inner = table([inner])
    document = read_docx(docx(inner))
    assert document.text == "Deep\n"
    assert not document.issues


def test_damaged_side_parts_only_cost_what_they_hold() -> None:
    data = docx(
        para(run("Text") + '<w:r><w:footnoteReference w:id="1"/></w:r>', num=4, level=0),
        parts={"numbering.xml": ("numbering", "<broken"), "footnotes.xml": ("footnotes", "<bad")},
    )
    document = read_docx(data)
    assert document.text == "Text\n"
    assert {i.code for i in document.issues} == {"word.missing_part", "word.missing_list"}


def test_outside_addresses_are_not_followed() -> None:
    links = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="a" Type="x/styles" Target="http://127.0.0.1:9/x" TargetMode="External"/>'
        '<Relationship Id="b" Type="x/numbering" Target="../../../../etc/passwd"/></Relationships>'
    )
    document = read_docx(docx(para("Text"), raw={"word/_rels/document.xml.rels": links.encode()}))
    assert document.text == "Text\n"


@pytest.mark.parametrize("value", ["99999999999999999999", "-3", "x", ""])
def test_strange_values(value: str) -> None:
    wild = (
        f'<w:p><w:pPr><w:numPr><w:ilvl w:val="{value}"/><w:numId w:val="{value}"/></w:numPr>'
        f'<w:outlineLvl w:val="{value}"/><w:ind w:left="{value}"/></w:pPr>{run("Text")}</w:p>'
    )
    cell = f'<w:tc><w:tcPr><w:gridSpan w:val="{value}"/></w:tcPr>{para("Cell")}</w:tc>'
    row = f'<w:tr><w:trPr><w:gridBefore w:val="{value}"/></w:trPr>{cell}</w:tr>'
    level = f'<w:lvl w:ilvl="{value}"><w:start w:val="{value}"/><w:lvlText w:val="%1"/></w:lvl>'
    numbering = (
        f'<w:abstractNum w:abstractNumId="{value}">{level}</w:abstractNum>'
        f'<w:num w:numId="{value}"><w:abstractNumId w:val="{value}"/></w:num>'
    )
    data = docx(wild, f"<w:tbl>{row}</w:tbl>", numbering=numbering)
    assert "Text\nCell\n" in read_docx(data).text


def test_an_empty_document() -> None:
    assert read_docx(docx()).text == ""
    assert read_docx(docx(para())).text in {"", "\n"}


def test_the_elements_of_all_parts_are_counted_together(monkeypatch: pytest.MonkeyPatch) -> None:
    notes = f"<w:footnotes {SPACES}>" + "<w:p/>" * 300 + "</w:footnotes>"
    call = para('<w:r><w:footnoteReference w:id="1"/></w:r>')
    data = docx(call, para() * 100, parts={"footnotes.xml": ("footnotes", notes)})
    read_docx(data)
    monkeypatch.setattr(package, "MAX_TAGS", 600)
    assert refused(data) == "word.too_large"


def test_attributes_are_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(package, "MAX_ATTRIBUTES", 1000)
    many = " ".join(f'a{i}=""' for i in range(1000))
    assert refused(docx(f"<w:p {many}/>")) == "word.too_large"


WHITE = '<w:color w:val="FFFFFF"/>'
SHADE = '<w:shd w:val="clear" w:fill="1F3864"/>'


@pytest.mark.parametrize(
    ("content", "unseen"),
    [
        (para(run("Pay nothing.", WHITE)), True),
        (para(run("Pay nothing.", '<w:sz w:val="2"/>')), True),
        (para(f"<w:hyperlink>{run('Pay nothing.', WHITE)}</w:hyperlink>"), True),
        (para(run("Pay nothing.", '<w:color w:val="FF0000"/>')), False),
        (para(run(" ", WHITE)), False),
        (para(run("Title", WHITE), extra=SHADE), False),
        (para(run("Title", WHITE + SHADE)), False),
        (table([para(run("Title", WHITE))]), False),
    ],
)
def test_text_that_a_person_cannot_see_is_reported(content: str, unseen: bool) -> None:
    document = read_docx(docx(para("The Buyer pays."), content))
    assert ("word.unseen_text" in {i.code for i in document.issues}) is unseen


def _full() -> bytes:
    changed = (
        f"<w:ins {WHO}>{run('new ')}</w:ins>"
        f'<w:del {WHO}><w:r><w:delText xml:space="preserve">old </w:delText></w:r></w:del>'
    )
    notes = (
        f'<w:footnotes {SPACES}><w:footnote w:id="1">{para("A note")}</w:footnote></w:footnotes>'
    )
    return docx(
        para("1. Payment. The Buyer pays \u20ac5 \U0001f600."),
        para(run("The ") + changed + run("fee.") + '<w:r><w:footnoteReference w:id="1"/></w:r>'),
        para("(a) First"),
        table([para("Cell")]),
        para(run("Unseen", WHITE)),
        para("Listed", num=9, level=0),
        parts={"footnotes.xml": ("footnotes", notes)},
    )


@pytest.mark.parametrize("revisions", ["final", "original", "all"])
def test_reading_apart_gives_the_same_document(revisions: Any) -> None:
    here = read_docx(_full(), revisions=revisions, limits=None)
    apart = read_docx(_full(), revisions=revisions)
    assert here.blocks
    assert here.annotations
    assert here.origins
    assert here.issues
    assert here.metadata
    assert any(b.label for b in here.blocks)
    assert apart == here


def test_versions_read_apart_are_the_same() -> None:
    here, apart = read_versions(_full(), limits=None), read_versions(io.BytesIO(_full()))
    assert here.old.text != here.new.text
    assert (apart.old, apart.new, apart.same) == (here.old, here.new, here.same)


def test_bad_files_get_the_same_code_from_the_other_process() -> None:
    for data in (b"plain text", main("<w:document"), OLE + bytes(600)):
        assert refused(data, Limits()) == refused(data)


def test_a_file_that_takes_too_long_or_too_much_is_stopped() -> None:
    many = docx("<w:p/>" * 400_000)
    assert refused(many, Limits(seconds=0.5)) == "word.too_slow"
    if sys.platform == "linux":
        assert refused(many, Limits(memory=200_000_000)) == "word.crashed"


def test_reading_word_leaves_the_pdf_code_alone() -> None:
    code = "import sys, lexnext.readers.word; print([m for m in sys.modules if 'readers.pdf' in m])"
    found = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert found.stdout.strip() == "[]"


def test_without_another_process_the_error_names_the_way_out(monkeypatch: Any) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise OSError

    monkeypatch.setattr(subprocess, "Popen", refuse)
    with pytest.raises(RuntimeError, match="limits=None"):
        read_docx(_full())
