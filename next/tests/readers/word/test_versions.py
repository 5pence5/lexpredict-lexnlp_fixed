"""A redlined contract as two versions, with who changed what."""

from __future__ import annotations

import io
import zipfile

import pytest

from lexnext import Span
from lexnext.graph.marked import without_struck
from lexnext.readers.word import Same, WordReadError, package, read_docx, read_versions
from tests.readers.word.build import LEGAL, SPACES, docx, para, run

ANN = 'w:id="1" w:author="Ann" w:date="2026-01-02T03:04:05Z"'
BOB = 'w:id="2" w:author="Bob" w:date="2026-02-02T03:04:05Z"'


def gone(text: str, who: str = ANN) -> str:
    return f'<w:del {who}><w:r><w:delText xml:space="preserve">{text}</w:delText></w:r></w:del>'


def new(text: str, who: str = ANN) -> str:
    return f"<w:ins {who}>{run(text)}</w:ins>"


def span(text: str, words: str) -> Span:
    start = text.index(words)
    return Span(start, start + len(words))


def test_two_versions_and_the_author_of_each_difference() -> None:
    data = docx(
        para(new("Scope."), num=1, level=0, mark=f"<w:ins {ANN}/>"),
        para(run("Pay in ") + gone("30") + new("60") + run(" days.") + new(" Interest is 4%.", BOB),
             num=1, level=0),
        numbering=LEGAL,
    )  # fmt: skip
    versions = read_versions(data)
    old, new_ = versions.old.text, versions.new.text
    assert old == "1.\tPay in 30 days.\n"
    assert new_ == "1.\tScope.\n2.\tPay in 60 days. Interest is 4%.\n"

    def who(*places: Span | None) -> list[tuple[str, object]]:
        found = versions.changes(places[0], places[1])
        return [(a.kind, dict(a.attributes)["author"]) for a in found]

    assert who(span(old, "30"), span(new_, "60")) == [
        ("revision.delete", "Ann"),
        ("revision.insert", "Ann"),
    ]
    assert who(None, span(new_, "Interest is 4%")) == [("revision.insert", "Bob")]
    assert who(span(old, "ays"), span(new_, "ays")) == []
    assert [old[s.old : s.old + s.length] for s in versions.same] == ["Pay in ", " days."]


def test_what_is_the_same_goes_on_over_lines_that_did_not_change() -> None:
    versions = read_versions(io.BytesIO(docx(para("One"), para("Two"), para(new("Three")))))
    assert versions.same == (Same(0, 0, 7),)


def test_a_note_that_was_added_has_an_author() -> None:
    note = f'<w:footnote w:id="2">{para("Net of tax.")}</w:footnote>'
    call = f'<w:ins {BOB}><w:r><w:footnoteReference w:id="2"/></w:r></w:ins>'
    parts = {"footnotes.xml": ("footnotes", f"<w:footnotes {SPACES}>{note}</w:footnotes>")}
    versions = read_versions(docx(para(run("The fee") + call), parts=parts))
    assert versions.old.text == "The fee\n"
    where = span(versions.new.text, "Net of tax.")
    assert [dict(a.attributes)["author"] for a in versions.changes(None, where)] == ["Bob"]


def changed(text: str, old: str, now: str, who: str = BOB) -> str:
    before = f"<w:rPrChange {who}><w:rPr>{old}</w:rPr></w:rPrChange>"
    return run(text, now + before)


@pytest.mark.parametrize("property_", ["vanish", "strike", "dstrike"])
@pytest.mark.parametrize("added", [True, False])
def test_a_formatting_change_can_reverse_an_obligation(property_: str, added: bool) -> None:
    prop = f"<w:{property_}/>"
    edit = changed("not ", "" if added else prop, prop if added else "")
    data = docx(para(run("The Buyer shall ") + edit + run("pay $50.")))
    versions = read_versions(data, limits=None)
    for d, on in ((versions.old, not added), (versions.new, added)):
        assert ("not" in d.text) == (not on or property_ != "vanish")
        assert ("not" in without_struck(d)[0].text) != on
        (change,) = (a for a in d.annotations if a.kind == "revision.format")
        assert (change.text or d.text[change.start : change.end]) == "not "
        assert dict(change.attributes)["author"] == "Bob"
        assert dict(change.attributes)["date"] == "2026-02-02T03:04:05Z"
    old, final = versions.old, versions.new
    (made,) = versions.changes(old.blocks[0], final.blocks[0])
    assert made.kind == "revision.format"
    assert read_docx(data, revisions="all", limits=None).text == final.text
    for same in versions.same:
        assert (
            old.text[same.old : same.old + same.length]
            == final.text[same.new : same.new + same.length]
        )


def test_the_before_view_uses_the_old_character_style_for_notes_too() -> None:
    styles = (
        '<w:style w:type="character" w:styleId="Added">'
        '<w:rPr><w:u w:val="double"/></w:rPr></w:style>'
    )
    note = para(changed("Net of tax.", '<w:rStyle w:val="Added"/>', "<w:b/>"))
    notes = f'<w:footnotes {SPACES}><w:footnote w:id="2">{note}</w:footnote></w:footnotes>'
    call = '<w:r><w:footnoteReference w:id="2"/></w:r>'
    data = docx(para(run("The fee") + call), styles=styles, parts={"f.xml": ("footnotes", notes)})
    versions = read_versions(data)
    for d, mark in ((versions.old, "double_underline"), (versions.new, "bold")):
        (a,) = (a for a in d.annotations if a.kind == f"emphasis.{mark}")
        assert d.text[a.start : a.end] == "Net of tax."
    (change,) = versions.changes(span(versions.old.text, "tax"), span(versions.new.text, "tax"))
    assert change.kind == "revision.format"


def test_the_paragraph_style_before_an_edit_also_controls_run_visibility() -> None:
    styles = '<w:style w:type="paragraph" w:styleId="Draft"><w:rPr><w:vanish/></w:rPr></w:style>'
    old = f'<w:pPrChange {ANN}><w:pPr><w:pStyle w:val="Draft"/></w:pPr></w:pPrChange>'
    data = docx(para("Draft rate 20%.", extra=old), para("Terms"), styles=styles)
    versions = read_versions(data, limits=None)
    assert "Draft rate" not in versions.old.text
    assert "Draft rate" in versions.new.text


def test_hidden_insertions_by_two_authors_keep_both_names() -> None:
    one = f"<w:ins {ANN}>{run('rate', '<w:vanish/>')}</w:ins>"
    two = f"<w:ins {BOB}>{run(' 20%', '<w:vanish/>')}</w:ins>"
    data = docx(para(run("Draft: ") + one + two + run("end")))
    d = read_docx(data, limits=None)
    assert d.text == "Draft: end\n"
    notes = [a for a in d.annotations if a.kind == "revision.insert"]
    assert [(a.start, a.end, a.text, dict(a.attributes)["author"]) for a in notes] == [
        (7, 7, "rate", "Ann"),
        (7, 7, " 20%", "Bob"),
    ]


@pytest.mark.parametrize("added", [True, False])
@pytest.mark.parametrize("property_", ['<w:color w:val="FFFFFF"/>', '<w:sz w:val="2"/>'])
def test_unseen_text_warnings_follow_the_chosen_version(property_: str, added: bool) -> None:
    edit = changed("not ", "" if added else property_, property_ if added else "")
    data = docx(para(run("The Buyer shall ") + edit + run("pay $50.")))
    versions = read_versions(data, limits=None)
    assert any(i.code == "word.unseen_text" for i in versions.old.issues) != added
    assert any(i.code == "word.unseen_text" for i in versions.new.issues) == added
    assert versions.changes(versions.old.blocks[0], versions.new.blocks[0]) == ()


def test_a_deleted_white_word_only_affects_the_version_where_it_appears() -> None:
    word = '<w:rPr><w:color w:val="FFFFFF"/></w:rPr><w:delText>not </w:delText>'
    old = f"<w:del {ANN}><w:r>{word}</w:r></w:del>"
    versions = read_versions(docx(para(run("The Buyer shall ") + old + run(" pay."))), limits=None)
    assert any(i.code == "word.unseen_text" for i in versions.old.issues)
    assert not any(i.code == "word.unseen_text" for i in versions.new.issues)


def test_both_views_have_the_same_numbers_and_warnings_as_separate_reads() -> None:
    data = docx(
        para(new("Added"), num=1, level=0, mark=f"<w:ins {ANN}/>"),
        para(run("Old") + gone(" payment") + new(" fee"), num=1, level=0),
        '<w:altChunk r:id="r1"/>',
        numbering=LEGAL,
    )
    versions = read_versions(data, limits=None)
    for d, view in ((versions.old, "original"), (versions.new, "final")):
        assert d == read_docx(data, revisions=view, limits=None)
        assert any(i.code == "word.embedded_document" for i in d.issues)
    assert versions.old.text.startswith("1.\tOld payment")
    assert versions.new.text.startswith("1.\tAdded\n2.\tOld fee")


def test_a_shared_body_counts_once_against_each_views_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = docx(para(new("Added") + gone("Old"), num=1, level=0), numbering=LEGAL)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        size = sum(info.file_size for info in archive.infolist())
    monkeypatch.setattr(package, "MAX_TOTAL_BYTES", size)
    assert read_versions(data, limits=None).new.text == "1.\tAdded\n"
    monkeypatch.setattr(package, "MAX_TOTAL_BYTES", size - 1)
    with pytest.raises(WordReadError) as err:
        read_versions(data, limits=None)
    assert err.value.code == "word.too_large"
