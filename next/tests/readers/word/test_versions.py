"""A redlined contract as two versions, with who changed what."""

from __future__ import annotations

import io

from lexnext import Span
from lexnext.readers.word import Same, read_versions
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
