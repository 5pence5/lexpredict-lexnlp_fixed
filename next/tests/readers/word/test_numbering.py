"""Numbers must be the ones Word prints. NUMBERING.md gives the evidence for each rule."""

from __future__ import annotations

import pytest

from lexnext.readers.word import read_docx
from lexnext.readers.word.numformat import format_number, is_supported
from tests.readers.word.build import (
    LEGAL,
    WHO,
    abstract,
    bookmark,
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

THREE = abstract(0, lvl(0, "%1."), lvl(1, "%1.%2."), lvl(2, "%1.%2.%3."))


def labels(data: bytes, **options: str) -> list[str]:
    """Return the printed numbers in reading order."""
    document = read_docx(data, **options)  # type: ignore[arg-type]
    return [b.label.text for b in document.blocks if b.label and b.kind != "footnote"]


def levels(numbering: str, *uses: tuple[int, int]) -> list[str]:
    """Return the numbers of paragraphs given as (list, level)."""
    return labels(docx(*(para("Text", num=n, level=i) for n, i in uses), numbering=numbering))


def test_plain_outline() -> None:
    got = levels(LEGAL, (1, 0), (1, 1), (1, 2), (1, 2), (1, 3), (1, 1), (1, 2), (1, 0), (1, 1))
    assert got == ["1.", "1.1", "(a)", "(b)", "(i)", "1.2", "(a)", "2.", "2.1"]


def test_lists_on_one_definition_share_their_counter() -> None:
    assert levels(THREE + num(1, 0) + num(2, 0), (1, 0), (1, 0), (2, 0), (1, 0)) == [
        "1.", "2.", "3.", "4.",
    ]  # fmt: skip


def test_start_override_acts_once_and_moves_the_shared_counter() -> None:
    got = levels(THREE + num(5, 0) + num(6, 0, l0=1), (5, 0), (5, 0), (6, 0), (5, 0), (6, 0))
    assert got == ["1.", "2.", "1.", "2.", "3."]


def test_start_override_of_a_higher_level_is_spent_when_the_list_is_first_met() -> None:
    """Word printed 16 and 12.2 here, where counting each level's override gives 1 and 12.1."""
    got = levels(THREE + num(1, 0) + num(2, 0, l0=1, l1=1, l2=1), (1, 0), (1, 1), (2, 2), (2, 1))
    assert got == ["1.", "1.1.", "1.1.1.", "1.2."]


def test_start_override_of_a_deeper_level_does_not_interrupt_a_running_level() -> None:
    """From an NIH licence: Word printed (b), not a second (a)."""
    numbering = abstract(0, lvl(0, "%1.", "upperRoman"), lvl(1, "(%2)", "lowerLetter"))
    got = levels(numbering + num(1, 0) + num(2, 0, l0=1, l1=1), (2, 0), (2, 0), (1, 1), (2, 1))
    assert got == ["I.", "II.", "(a)", "(b)"]


def test_start_override_of_a_deeper_level_waits_for_its_first_paragraph() -> None:
    assert levels(THREE + num(3, 0, l1=5), (3, 0), (3, 1), (3, 1)) == ["1.", "1.5.", "1.6."]


def test_skipped_level_shows_its_start_and_uses_it_up() -> None:
    got = levels(THREE + num(1, 0), (1, 0), (1, 2), (1, 1))
    assert got == ["1.", "1.1.1.", "1.2."]


def test_missing_start_means_zero() -> None:
    assert levels(abstract(0, lvl(0, "%1.", start=None)) + num(1, 0), (1, 0), (1, 0)) == [
        "0.",
        "1.",
    ]


def test_level_restart() -> None:
    never = abstract(
        0, lvl(0, "%1."), lvl(1, "%1.%2."), lvl(2, "%1.%2.%3.", extra='<w:lvlRestart w:val="0"/>')
    )
    uses = [(1, i) for i in (0, 1, 2, 2, 1, 2, 0, 2)]
    assert levels(never + num(1, 0), *uses) == [
        "1.", "1.1.", "1.1.1.", "1.1.2.", "1.2.", "1.2.3.", "2.", "2.1.4.",
    ]  # fmt: skip
    first = never.replace('lvlRestart w:val="0"', 'lvlRestart w:val="1"')
    assert levels(first + num(1, 0), *uses)[-3:] == ["1.2.3.", "2.", "2.1.1."]


def test_override_level_changes_the_look_but_not_the_count() -> None:
    other = lvl(0, "%1)", start=7)
    numbering = abstract(0, lvl(0, "%1.")) + num(1, 0)
    numbering += (
        '<w:num w:numId="2"><w:abstractNumId w:val="0"/>'
        f'<w:lvlOverride w:ilvl="0">{other}</w:lvlOverride></w:num>'
    )
    assert levels(numbering, (1, 0), (1, 0), (2, 0)) == ["1.", "2.", "3)"]


def test_legal_numbering_makes_every_number_decimal() -> None:
    numbering = abstract(
        0, lvl(0, "%1.", "upperRoman"), lvl(1, "%1.%2", "lowerLetter", extra="<w:isLgl/>")
    )
    assert levels(numbering + num(1, 0), (1, 0), (1, 0), (1, 1)) == ["I.", "II.", "2.1"]


def test_a_level_that_asks_for_a_deeper_number_prints_nothing() -> None:
    assert levels(abstract(0, lvl(0, "%1.%2")) + num(1, 0), (1, 0)) == []


def test_custom_format_is_read_from_the_newer_form() -> None:
    level = (
        '<w:lvl w:ilvl="0"><w:start w:val="1"/><mc:AlternateContent><mc:Choice Requires="w14">'
        '<w:numFmt w:val="custom" w:format="001, 002, 003, ..."/></mc:Choice><mc:Fallback>'
        '<w:numFmt w:val="decimal"/></mc:Fallback></mc:AlternateContent>'
        '<w:lvlText w:val="[%1]"/></w:lvl>'
    )
    assert levels(abstract(0, level) + num(1, 0), (1, 0)) == ["[001]"]


def test_numbers_from_styles() -> None:
    styles = (
        '<w:style w:type="paragraph" w:styleId="H1"><w:name w:val="heading 1"/><w:pPr><w:numPr>'
        '<w:numId w:val="1"/></w:numPr><w:outlineLvl w:val="0"/></w:pPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="H2"><w:name w:val="heading 2"/>'
        '<w:basedOn w:val="H1"/><w:pPr><w:numPr><w:ilvl w:val="1"/></w:numPr></w:pPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Off"><w:basedOn w:val="H1"/><w:pPr><w:numPr>'
        '<w:numId w:val="0"/></w:numPr></w:pPr></w:style>'
    )
    data = docx(
        para("One", style="H1"),
        para("Sub", style="H2"),
        para("None", style="Off"),
        para("None", style="H1", num=0),
        para("Deeper", style="H1", level=2),
        para("Two", style="H1"),
        numbering=LEGAL,
        styles=styles,
    )
    assert labels(data) == ["1.", "1.1", "(a)", "2."]


def test_styles_that_go_in_circles_are_survived() -> None:
    styles = "".join(
        f'<w:style w:type="paragraph" w:styleId="{a}"><w:basedOn w:val="{b}"/></w:style>'
        for a, b in (("A", "B"), ("B", "A"))
    )
    assert read_docx(docx(para("Text", style="A"), styles=styles)).text == "Text\n"


def test_numbering_style_link() -> None:
    numbering = (
        abstract(0, lvl(0, "%1)"), extra='<w:styleLink w:val="L"/>')
        + abstract(1, extra='<w:numStyleLink w:val="L"/>')
        + num(1, 0)
        + num(2, 1)
    )
    styles = (
        '<w:style w:type="numbering" w:styleId="L"><w:pPr><w:numPr><w:numId w:val="1"/></w:numPr>'
        "</w:pPr></w:style>"
    )
    data = docx(
        *(para("T", num=n, level=0) for n in (2, 2, 1, 2)), numbering=numbering, styles=styles
    )
    assert labels(data) == ["1)", "2)", "1)", "3)"]


def test_section_break_takes_no_number_but_an_empty_paragraph_does() -> None:
    data = docx(
        para("One", num=1, level=0),
        para(num=1, level=0, extra="<w:sectPr/>"),
        para("Two", num=1, level=0),
        para(num=1, level=0),
        para("Four", num=1, level=0),
        numbering=LEGAL,
    )
    assert labels(data) == ["1.", "2.", "3.", "4."]
    assert "2.\tTwo" in read_docx(data).text


def test_hidden_paragraph_uses_up_a_number() -> None:
    hidden = para(run("x", "<w:vanish/>"), num=1, level=0, mark="<w:vanish/>")
    data = docx(para("A", num=1, level=0), hidden, para("B", num=1, level=0), numbering=LEGAL)
    document = read_docx(data)
    assert labels(data) == ["1.", "3."]
    assert [a.text for a in document.annotations if a.kind == "hidden"] == ["x"]


def test_cells_continue_the_list_of_the_body() -> None:
    data = docx(
        para("A", num=1, level=0),
        table([para("B", num=1, level=0), para("C", num=1, level=0)]),
        para("D", num=1, level=0),
        numbering=LEGAL,
    )
    assert labels(data) == ["1.", "2.", "3.", "4."]


def test_text_box_counts_alone_and_is_read_once() -> None:
    inner = f"<w:txbxContent>{para('Boxed', num=1, level=0)}</w:txbxContent>"
    box = (
        '<w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing>'
        f"<wps:txbx>{inner}</wps:txbx></w:drawing></mc:Choice>"
        f"<mc:Fallback><w:pict>{inner}</w:pict></mc:Fallback></mc:AlternateContent></w:r>"
    )
    data = docx(
        para("A", num=1, level=0), para(run("B") + box, num=1, level=0), para("C", num=1, level=0),
        numbering=LEGAL,
    )  # fmt: skip
    assert read_docx(data).text == "1.\tA\n2.\tB\n1.\tBoxed\n3.\tC\n"


def test_tracked_changes_renumber() -> None:
    gone = para(deleted("Old"), num=1, level=0, mark=f"<w:del {WHO}/>")
    new = para(inserted(run("New")), num=1, level=0, mark=f"<w:ins {WHO}/>")
    data = docx(
        para("A", num=1, level=0), gone, para("B", num=1, level=0), new, para("C", num=1, level=0),
        numbering=LEGAL,
    )  # fmt: skip
    assert read_docx(data).text == "1.\tA\n2.\tB\n3.\tNew\n4.\tC\n"
    assert read_docx(data, revisions="original").text == "1.\tA\n2.\tOld\n3.\tB\n4.\tC\n"
    before = [dict(b.attributes).get("label_before") for b in read_docx(data).blocks if b.label]
    assert before == [None, "3.", None, None]


def test_number_fields_that_word_does_not_store() -> None:
    data = docx(
        para(run("Annex ") + field("LISTNUM NumberDefault \\l 4") + run(" and ")
             + field("LISTNUM NumberDefault \\l 4")),
        para(field("AUTONUM") + run(" First")),
        para(field("AUTONUM") + run(" Second")),
    )  # fmt: skip
    assert read_docx(data).text == "Annex (1) and (2)\n1.\tFirst\n2.\tSecond\n"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("lowerLetter", ["a", "z", "aa", "bb"]),
        ("upperRoman", ["I", "XXVI", "XXVII", "XXVIII"]),
        ("decimalZero", ["01", "26", "27", "28"]),
        ("ordinal", ["1st", "26th", "27th", "28th"]),
        ("ordinalText", ["First", "Twenty-Sixth", "Twenty-Seventh", "Twenty-Eighth"]),
        ("numberInDash", ["- 1 -", "- 26 -", "- 27 -", "- 28 -"]),
        ("chicago", ["*", "†††††††", "‡‡‡‡‡‡‡", "§§§§§§§"]),
        ("chineseCountingThousand", ["一", "二十六", "二十七", "二十八"]),
        ("hebrew1", ["א", "כו", "כז", "כח"]),
        ("none", ["", "", "", ""]),
    ],
)
def test_formats(name: str, expected: list[str]) -> None:
    assert [format_number(n, name) for n in (1, 26, 27, 28)] == expected


def test_format_edges() -> None:
    assert format_number(112, "ordinal") == "112th"
    assert format_number(112, "ordinalText") == "One Hundred Twelfth"
    assert format_number(105, "chineseCountingThousand") == "一百零五"
    assert format_number(1, "ordinal", "fr-FR") == "1er"
    assert format_number(3, "ordinalText", "de-DE") == "3"
    assert not is_supported("ordinalText", "de-DE")
    assert len(format_number(2_000_000_000, "lowerLetter")) <= 64
    assert len(format_number(2_000_000_000, "upperRoman")) < 100


def test_cross_reference_to_a_moved_clause_is_marked_stale() -> None:
    data = docx(
        para("One", num=1, level=0),
        para(bookmark("_Ref1") + run("Two"), num=1, level=0),
        para(field("REF _Ref1 \\r \\h", "2") + run(" and ") + field("REF _Ref1 \\w", "7")),
        numbering=LEGAL,
    )  # fmt: skip
    document = read_docx(data)
    found = [dict(a.attributes) for a in document.annotations if a.kind == "ref"]
    assert [f["stale"] for f in found] == [False, True]
    target = document.block(str(found[0]["target"]))
    assert target.label is not None
    assert target.label.text == "2."
    assert [i.code for i in document.issues] == ["word.stale_references"]
