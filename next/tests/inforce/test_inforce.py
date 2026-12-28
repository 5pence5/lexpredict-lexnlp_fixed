# SPDX-License-Identifier: MIT
"""A made-up contract with two amendments, read and shown for different dates."""

from __future__ import annotations

import datetime
import io
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pytest

from lexnext.core.document import Document
from lexnext.inforce import (
    History,
    Version,
    clause_to_markdown,
    mark,
    read_history,
    to_docx,
    to_html,
    to_markdown,
)
from lexnext.inforce.__main__ import main

CONTRACT = """SUPPLY AGREEMENT

This Supply Agreement (the "Agreement") is made on 10 January 2022 between Northmill Bakery LLC \
(the "Buyer") and Hartley Flour Inc. (the "Supplier").

1. Definitions

"Crate" means a crate of 20 kilograms of flour.

"Working Day" means any day other than a Saturday or Sunday.

2. Price

2.1 The Buyer shall pay $50 for each Crate.

2.2 The Buyer shall pay each invoice within 30 days of receiving it.

3. Delivery

3.1 The Supplier shall deliver 100 Crates each week.

3.2 The Supplier shall:

(a) give notice of each delivery;

(b) insure the Crates until delivery; and

(c) collect empty Crates.

4. Term

This Agreement ends on 31 December 2024. Either party may end it on 90 days' notice.
"""
FIRST = """FIRST AMENDMENT TO SUPPLY AGREEMENT

This First Amendment is made as of March 1, 2023 between Northmill Bakery LLC and Hartley Flour \
Inc. and amends the Supply Agreement dated January 10, 2022 (the "Agreement").

1. Section 2.1 of the Agreement is hereby amended by deleting "$50" and inserting "$54" in its \
place.

2. The following definition is hereby added to Section 1 in alphabetical order:

"Pallet" means 40 Crates on a wooden base.

3. The delivery volumes in Section 3.1 are to be adjusted to reflect the Buyer's seasonal needs.
"""
SECOND = """SECOND AMENDMENT TO SUPPLY AGREEMENT

This Second Amendment is made as of November 15, 2024 between Northmill Bakery LLC and Hartley \
Flour Inc. and amends the Supply Agreement dated January 10, 2022 (the "Agreement").

1. Section 4 of the Agreement is hereby deleted in its entirety and replaced with the following:

"4. Term

This Agreement ends on 31 December 2027. Either party may end it on 60 days' notice."

2. Section 2.1 of the Agreement is hereby amended by replacing "$54" with "$57".

3. Section 3.2(c) of the Agreement is hereby deleted.
"""


@pytest.fixture(scope="module")
def history() -> History:
    return read_history(CONTRACT, [FIRST, SECOND])


def check(version: Version, texts: dict[str, str]) -> None:
    """Every word comes from a document, and the marked text is the same wording."""
    for s in version.to_dict()["sources"]:
        size = s["end"] - s["start"]
        at = s["document_start"]
        assert texts[s["document"]][at : at + size] == version.text[s["start"] : s["end"]]
    marked = mark(version)
    assert "".join(r.text for r, _ in marked.runs if r.kind != "removed") == version.text
    rejected = "".join(r.text for r, _ in marked.runs if r.kind != "added")
    assert rejected == texts[version.contract]
    shown = [p.number for _, points in marked.runs for p in points]
    assert sorted(shown) == [p.number for p in version.unclear if p.at]


# ---------------------------------------------------------------- dates and wording


def test_the_wording_changes_on_the_dates_of_the_amendments(history: History) -> None:
    assert history.dates == (datetime.date(2023, 3, 1), datetime.date(2024, 11, 15))
    assert history.undated == ()
    before = history.on("2023-02-28")
    assert before.text == CONTRACT
    assert not before.changes
    assert not before.unclear
    assert len(before.later) == 6
    between = history.on(datetime.date(2023, 3, 1))
    assert between.clause("2.1") == "2.1 The Buyer shall pay $54 for each Crate."
    assert "31 December 2024" in between.text
    now = history.on()
    assert now.date is None
    assert now.clause("2.1") == "2.1 The Buyer shall pay $57 for each Crate."
    assert "31 December 2027" in now.text
    assert "collect empty" not in now.text
    assert now.clause("3.2(c)") is None
    for version in (before, between, now):
        check(
            version,
            {"contract": CONTRACT, "amendment 1": FIRST, "amendment 2": SECOND},
        )


def test_each_change_names_the_amendment_and_its_words(history: History) -> None:
    price = next(c for c in history.on().changes if c.after == "$57")
    assert price.amendment == "amendment 2"
    assert price.effective == "2024-11-15"
    assert price.action == "Words replaced"
    assert price.clause == "2.1"
    assert price.before == "$54"
    assert SECOND[price.instruction.start : price.instruction.end] == price.instruction.text
    assert price.at is not None
    assert history.on().text[slice(*price.at)] == "$57"
    (quote,) = price.sources
    assert (quote.document, SECOND[quote.start : quote.end]) == ("amendment 2", "$57")
    assert history.on().source(*price.at) == [("amendment 2", quote.start, quote.end)]


def test_words_that_a_later_change_removed_have_no_place(history: History) -> None:
    first = next(c for c in history.on().changes if c.after == "$54")
    assert first.at is None


def test_an_unclear_instruction_is_listed_and_the_clause_stays(history: History) -> None:
    version = history.on()
    (point,) = version.unclear
    assert point.amendment == "amendment 1"
    assert point.clause == "3.1"
    assert "seasonal needs" in point.instruction.text
    assert point.at is not None
    assert version.text[slice(*point.at)].startswith("3.1 The Supplier shall deliver 100")
    assert version.doubts("3.1") == (point,)
    assert version.doubts("3") == (point,)
    assert version.doubts("2.1") == ()
    assert version.doubts("99") == ()


def test_one_clause_over_time(history: History) -> None:
    versions = history.clause("2.1")
    assert [v.since for v in versions] == [None, "2023-03-01", "2024-11-15"]
    assert [re.findall(r"\$\d+", v.text or "") for v in versions] == [["$50"], ["$54"], ["$57"]]
    assert [len(v.changes) for v in versions] == [0, 1, 1]
    gone = history.clause("3.2(c)")
    assert [v.text is None for v in gone] == [False, True]
    doubtful = history.clause("3.1")
    assert [len(v.doubts) for v in doubtful] == [0, 1]
    shown = clause_to_markdown("2.1", versions)
    assert "## As signed" in shown
    assert "## From 15 November 2024" in shown
    assert "There is no such clause." in clause_to_markdown("3.2(c)", gone)


def test_a_deletion_belongs_to_the_old_clause_and_its_parents(history: History) -> None:
    for label in ("3", "3.2", "3.2(c)"):
        (removed,) = history.clause(label)[-1].changes
        assert (removed.clause, removed.action) == ("3.2(c)", "Clause deleted")
    assert "Clause deleted" in clause_to_markdown("3.2(c)", history.clause("3.2(c)"))
    assert len(history.clause("3.2(b)")) == 1
    (following,) = history.clause("4")[-1].changes
    assert (following.clause, following.action) == ("4", "Clause replaced")
    assert "Clause deleted" not in clause_to_markdown("4", history.clause("4"))
    assert history.clause("3.2(c)(ii)")[0].text is None


def test_deleting_a_parent_records_the_change_for_its_children() -> None:
    drop = SECOND.replace("Section 3.2(c)", "Section 3.2")
    history = read_history(CONTRACT, [FIRST, drop])
    for label in ("3.2(a)", "3.2(b)", "3.2(c)"):
        before, after = history.clause(label)
        assert before.text
        assert after.text is None
        (deleted,) = after.changes
        assert deleted.clause == "3.2"


def test_two_copies_of_one_source_range_have_independent_histories() -> None:
    first = FIRST.partition("1. Section")[0] + (
        '1. All references to "Buyer" in the Agreement are replaced with "Customer".'
    )
    second = SECOND.partition("1. Section")[0] + "1. Section 2.1 is hereby deleted."
    history = read_history(CONTRACT, [first, second])
    assert len(history.clause("2.1")) == 3
    signed, renamed = history.clause("2.2")
    assert "Buyer" in (signed.text or "")
    assert "Customer" in (renamed.text or "")
    assert [c.clause for c in renamed.changes] == ["2.2"]


@pytest.mark.parametrize("final", ["$57", "$50"])
def test_same_day_edits_include_superseded_instructions_even_on_reversal(final: str) -> None:
    amend = SECOND.replace("$57", final)
    history = read_history(CONTRACT, [FIRST, amend], dates={"amendment 2": "2023-03-01"})
    signed, after = history.clause("2.1")
    assert [(c.before, c.after) for c in after.changes] == [("$50", "$54"), ("$54", final)]
    assert (signed.text == after.text) == (final == "$50")
    assert history.clause("2.1", through="2023-02-28") == (signed,)
    assert history.clause("2.1", through="2023-03-01") == (signed, after)


# ------------------------------------------------------------- dates and warnings


def undated(text: str) -> str:
    return re.sub(r" as of \w+ \d+, \d{4}", "", text)


def test_an_amendment_without_a_date_is_left_out_on_any_date_and_said_so() -> None:
    history = read_history(CONTRACT, [undated(FIRST)])
    assert history.undated == ("amendment 1",)
    assert any("No date was found" in w and "amendment 1" in w for w in history.warnings)
    assert history.on("2030-01-01").text == CONTRACT
    assert "$54" in history.on().text


def test_a_date_that_is_given_goes_first() -> None:
    history = read_history(CONTRACT, [FIRST], dates={"amendment 1": "2023-06-01"})
    assert history.dates == (datetime.date(2023, 6, 1),)
    assert "$50" in history.on("2023-05-31").text
    assert "$54" in history.on("2023-06-01").text
    with pytest.raises(ValueError, match="no amendment is named 'other'"):
        read_history(CONTRACT, [FIRST], dates={"other": "2023-06-01"})


def test_a_missing_amendment_is_noticed() -> None:
    history = read_history(CONTRACT, [SECOND])
    assert any("no amendment number 1" in w for w in history.warnings)
    assert not read_history(CONTRACT, [FIRST, SECOND]).warnings


def test_an_amendment_can_start_on_the_first_representable_day() -> None:
    dates = {"amendment 1": datetime.date.min, "amendment 2": datetime.date.max}
    history = read_history(CONTRACT, [FIRST, SECOND], dates=dates)
    assert [v.since for v in history.clause("2.1")] == [None, "0001-01-01", "9999-12-31"]


def test_a_datetime_gives_its_calendar_day() -> None:
    zone = datetime.timezone(datetime.timedelta(hours=5))
    when = datetime.datetime(2025, 1, 2, 0, 15, tzinfo=zone)
    history = read_history(CONTRACT, [FIRST], dates={"amendment 1": when})
    assert history.dates == (datetime.date(2025, 1, 2),)
    assert not history.on("2025-01-01").changes
    version = history.on(when)
    assert version.to_dict()["date"] == "2025-01-02"
    assert version.changes[0].effective == "2025-01-02"


def test_a_change_waits_for_both_its_own_day_and_the_amendment() -> None:
    delayed = FIRST.replace("in its place.", "in its place effective 1 January 2025.")
    history = read_history(CONTRACT, [delayed])
    assert history.dates == (datetime.date(2023, 3, 1), datetime.date(2025, 1, 1))
    (future,) = history.on("2024-12-31").later
    assert future.effective == "2025-01-01"
    price = history.clause("2.1")[-1]
    assert price.since == price.changes[0].effective == "2025-01-01"
    override = read_history(CONTRACT, [delayed], dates={"amendment 1": "2026-01-01"})
    assert override.dates == (datetime.date(2026, 1, 1),)
    price = override.clause("2.1")[-1]
    assert price.since == price.changes[0].effective == "2026-01-01"
    unknown = read_history(CONTRACT, [undated(delayed)])
    assert not unknown.dates
    assert not unknown.on("2026-01-01").changes
    assert unknown.on().changes[0].effective is None


def test_an_impossible_instruction_date_does_not_apply_the_change_immediately() -> None:
    amendment = SECOND.replace("hereby deleted.", "hereby deleted effective 31 February 2026.")
    version = read_history(CONTRACT, [FIRST, amendment]).on()
    assert version.clause("3.2(c)") == "(c) collect empty Crates."
    (point,) = version.doubts("3.2(c)")
    assert "calendar date" in point.reason


def test_missing_numbers_are_written_as_ranges() -> None:
    text = SECOND.replace("SECOND", "SIXTH").replace("Second", "Sixth")
    (said,) = read_history(CONTRACT, [FIRST, text]).warnings
    assert "no amendment number 2 to 5 here" in said


def test_an_amendment_to_another_contract_is_noticed() -> None:
    history = read_history(CONTRACT, [FIRST.replace("January 10, 2022", "June 4, 2015")])
    assert any("a contract dated 2015-06-04" in w for w in history.warnings)


def test_conditions_are_noticed() -> None:
    text = (
        FIRST + "\n4. This First Amendment shall become effective upon receipt of all consents.\n"
    )
    history = read_history(CONTRACT, [text])
    assert any("conditions" in w for w in history.warnings)


def test_a_document_that_changes_nothing_is_noticed() -> None:
    history = read_history(CONTRACT, ["LETTER\n\nThank you for the flour.\n"])
    assert any("No instruction" in w for w in history.warnings)
    assert history.on().text == CONTRACT


def test_two_amendments_with_one_name_stay_apart(tmp_path: Path) -> None:
    for folder, text in (("a", FIRST), ("b", SECOND)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "amendment.txt").write_text(text, encoding="utf-8")
    history = read_history(
        CONTRACT, [tmp_path / "a" / "amendment.txt", tmp_path / "b" / "amendment.txt"]
    )
    assert {c.amendment for c in history.on().changes} == {"amendment.txt", "amendment.txt (2)"}


def test_a_change_to_another_document_is_kept_apart() -> None:
    text = FIRST + '\n4. Section 2 of the Security Agreement is amended by deleting "$50".\n'
    version = read_history(CONTRACT, [text]).on()
    assert [p.clause for p in version.other_documents] == ["2"]
    assert all("Security" not in p.instruction.text for p in version.unclear)


@pytest.mark.parametrize("alias", ["Buyer", "Supplier", "Agreement"])
def test_a_party_or_title_alias_is_not_a_definition_to_remove(alias: str) -> None:
    change = FIRST.partition("1. Section")[0] + f'1. The definition of "{alias}" is deleted.'
    version = read_history(CONTRACT, [change]).on()
    assert version.text == CONTRACT
    (point,) = version.unclear
    assert point.term == alias
    assert point.at is None


def test_a_replaced_name_is_no_longer_an_editable_definition() -> None:
    rename = FIRST.partition("1. Section")[0] + (
        '1. Section 1 is amended by replacing the word "Crate" with "Bag".'
    )
    remove = SECOND.partition("1. Section")[0] + '1. The definition of "Crate" is deleted.'
    version = read_history(CONTRACT, [rename, remove]).on()
    assert '"Bag" means a crate of 20 kilograms of flour.' in version.text
    (point,) = version.unclear
    assert point.term == "Crate"


def test_an_unquoted_mortgage_definition_ends_at_the_next_entry() -> None:
    mortgage = Path(__file__).parents[2] / "dataset" / "texts" / "uk-equity-loan-mortgage.txt"
    change = (
        "AMENDMENT\n\nThis amendment is made on 20 June 2026.\n\n"
        '1. The definition of "Bankrupt" is hereby deleted.\n'
    )
    history = read_history(mortgage, [change])
    before = history.base.text
    start = before.index("Bankrupt means")
    end = before.index(";\n\nDefault Interest Rate means", start) + 1
    version = history.on()
    (deleted,) = version.changes
    assert deleted.before == before[start:end]
    assert version.text == before[:start] + before[end:]
    assert len(version.consolidated.clauses) == len(history.base.clauses)
    assert version.consolidated.find(None, "Bankrupt") is None
    assert history.on("2025-01-01").consolidated.find(None, "Bankrupt") == (start, end)


def test_approval_is_not_implied_by_reaching_the_amendment_date() -> None:
    change = 'AMENDMENT\n\n1. The definition of "Crate" is hereby deleted upon approval.'
    history = read_history(CONTRACT, [change], dates={"amendment 1": "2024-01-01"})
    assert len(history.on("2023-12-31").later) == 1
    for version in (history.on("2025-02-01"), history.on()):
        assert version.text == CONTRACT
        (point,) = version.unclear
        assert point in version.doubts("1")
        assert point.at is not None
        assert version.text[slice(*point.at)] == '"Crate" means a crate of 20 kilograms of flour.'
        assert "conditional" in point.reason


def test_an_id_with_a_suffix_is_still_a_distinct_source() -> None:
    contract = Document(CONTRACT, source_id="changes (2)")
    amendments = [Document(text, source_id="changes") for text in (FIRST, SECOND)]
    history = read_history(contract, amendments, dates={"changes (3)": "2025-01-01"})
    assert "$54" in history.on("2024-12-31").text
    version = history.on("2025-01-01")
    assert "$57" in version.text
    check(version, {"changes (2)": CONTRACT, "changes": FIRST, "changes (3)": SECOND})


# ------------------------------------------------------------------------- output


def test_markdown(history: History) -> None:
    shown = to_markdown(history.on("2024-11-15"))
    assert shown.startswith("# Wording in force on 15 November 2024\n")
    assert "## To settle by a person" in shown
    assert "> **May not be current:** amendment 1." in shown
    assert "$57 for each Crate" in shown
    assert "for each Crate" not in to_markdown(history.on(), text=False)


HOSTILE = '<script>alert("x")</script><img src=x onerror=alert(1)>'


def test_text_from_a_document_never_becomes_markup() -> None:
    contract = CONTRACT.replace("each Crate.", f"each Crate {HOSTILE}.")
    amendment = FIRST.replace("seasonal needs", f"seasonal needs {HOSTILE}")
    amendment = amendment.replace("wooden base", f"wooden base {HOSTILE}")
    history = read_history(contract, [amendment])
    page = to_html(history.on(), history)
    assert "<script" not in page
    assert "<img" not in page
    assert page.count("&lt;script&gt;") >= 3
    shown = to_markdown(history.on())
    assert not re.search(r"(?<!\\)<(?:script|img)", shown)


def test_the_page_marks_changes_and_links_them(history: History) -> None:
    page = to_html(history.on(), history)
    assert "<del" in page
    assert "<ins" in page
    ids = set(re.findall(r' id="([^"]+)"', page))
    assert set(re.findall(r'href="#([^"]+)"', page)) <= ids
    assert len(ids) == len(re.findall(r' id="', page))
    assert "1 March 2023" in page


def test_the_page_only_links_to_visible_edits() -> None:
    history = read_history(CONTRACT, [FIRST, SECOND.replace("$57", "$50")])
    for version in (history.on("2023-01-01"), history.on()):
        page = to_html(version, history)
        ids = re.findall(r' id="([^"]+)"', page)
        assert set(re.findall(r'href="#([^"]+)"', page)) <= set(ids)
        assert len(ids) == len(set(ids))
        assert "$54" not in "".join(r.text for r, _ in mark(version).runs)


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _wording(body: ElementTree.Element, *, accept: bool) -> str:
    """Apply Word's insertions or deletions to both text runs and paragraph marks."""
    skip = "del" if accept else "ins"
    paragraphs = list(body.iter(f"{W}p"))[3:]  # title, summary, blank line
    parts = []
    for number, p in enumerate(paragraphs):
        for child in p:
            if child.tag in {f"{W}pPr", f"{W}{skip}"}:
                continue
            for node in child.iter():
                if node.tag in {f"{W}t", f"{W}delText"}:
                    parts.append(node.text or "")
                elif node.tag == f"{W}tab":
                    parts.append("\t")
        omission = p.find(f"{W}pPr/{W}rPr/{W}{skip}")
        if number + 1 < len(paragraphs) and omission is None:
            parts.append("\n")
    return "".join(parts)


def test_word_file_has_tracked_changes_and_comments(history: History) -> None:
    version = history.on()
    data = to_docx(version)
    assert data == to_docx(version)
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        body = ElementTree.fromstring(package.read("word/document.xml"))
        comments = ElementTree.fromstring(package.read("word/comments.xml"))
    assert _wording(body, accept=True) == version.text
    assert _wording(body, accept=False) == CONTRACT
    authors = {e.get(f"{W}author") for tag in ("ins", "del") for e in body.iter(f"{W}{tag}")}
    assert authors == {"amendment 1", "amendment 2"}
    removed = "".join(t.text or "" for t in body.iter(f"{W}delText"))
    assert "$50" in removed
    assert "$54" not in removed
    assert "Either party may end it" not in removed  # only the notice period changed
    assert "(c) collect empty Crates." in removed
    (comment,) = comments
    assert "seasonal needs" in "".join(comment.itertext())


def test_rejecting_an_edit_of_an_edit_restores_the_signed_clause() -> None:
    more = SECOND.partition("1. Section")[0] + (
        '1. Section 2.1 of the Agreement is amended by replacing "$54 for each" with "$60 per".'
    )
    contract = CONTRACT.replace("2. Price", "2.\tPrice").replace("\n", "\r\n")
    version = read_history(contract, [FIRST, more]).on()
    assert "$60 per Crate" in version.text
    with zipfile.ZipFile(io.BytesIO(to_docx(version))) as package:
        body = ElementTree.fromstring(package.read("word/document.xml"))
    assert _wording(body, accept=False) == contract.replace("\r\n", "\n")
    assert _wording(body, accept=True) == version.text.replace("\r\n", "\n")


def test_word_file_with_odd_characters_is_still_xml() -> None:
    contract = CONTRACT.replace("each Crate.", "each\x0b Crate\x00 & <b>\ttab.")
    data = to_docx(read_history(contract, [FIRST]).on())
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        ElementTree.fromstring(package.read("word/document.xml"))


# ------------------------------------------------------------------- command line


@pytest.fixture
def files(tmp_path: Path) -> list[str]:
    out = []
    for name, text in (("c.txt", CONTRACT), ("a1.txt", FIRST), ("a2.txt", SECOND)):
        (tmp_path / name).write_text(text, encoding="utf-8", newline="")
        out.append(str(tmp_path / name))
    return out


@pytest.mark.parametrize("index", [0, 1, 2])
def test_output_cannot_replace_a_signed_document(files: list[str], index: int) -> None:
    before = Path(files[index]).read_bytes()
    assert main([*files, "--format", "docx", "-o", files[index]]) == 2
    assert Path(files[index]).read_bytes() == before


def test_command_line(files: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*files, "--on", "2023-02-01", "--format", "text"]) == 0
    assert capsys.readouterr().out == CONTRACT
    assert main([*files, "--format", "text"]) == 1  # something is left to settle
    said = capsys.readouterr()
    assert "$57" in said.out
    assert "Not carried out: a1.txt" in said.err
    assert main([*files, "--clause", "2.1"]) == 0
    assert "From 1 March 2023" in capsys.readouterr().out
    assert main([files[0], files[1], "--date", "a1.txt=2030-01-01", "--on", "2029-01-01"]) == 0
    assert "Changes that take effect later" in capsys.readouterr().out


def test_line_endings_of_the_contract_are_kept(files: list[str], tmp_path: Path) -> None:
    contract = CONTRACT.replace("\n", "\r\n")
    Path(files[0]).write_text(contract, encoding="utf-8", newline="")
    target = tmp_path / "now.txt"
    assert main([*files, "--on", "2023-02-01", "-o", str(target)]) == 0
    assert target.read_bytes().decode() == contract


def test_clause_history_respects_the_cutoff_and_reports_deletions(
    files: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    args = [*files, "--clause", "3.2(c)", "--format", "json"]
    assert main([*args, "--on", "2024-11-14"]) == 0
    (signed,) = json.loads(capsys.readouterr().out)
    assert signed["text"] == "(c) collect empty Crates."
    assert main([*args, "--on", "2024-11-15"]) == 0
    signed, gone = json.loads(capsys.readouterr().out)
    assert gone["text"] is None
    (deleted,) = gone["changes"]
    assert deleted["action"] == "Clause deleted"
    assert deleted["instruction"]["document"] == "a2.txt"


def test_an_undated_amendment_is_explained_for_a_single_clause(
    files: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    Path(files[1]).write_text(undated(FIRST), encoding="utf-8")
    assert main([*files[:2], "--clause", "2.1"]) == 0
    shown = capsys.readouterr()
    assert "No date was found" in shown.err
    assert "$54" not in shown.out


def test_two_different_dates_for_one_amendment_are_an_error(files: list[str]) -> None:
    args = [*files, "--date", "a1.txt=2025-01-01", "--date", "a1.txt=2026-01-01"]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("name", ["x.html", "x.json", "x.docx", "x.md", "x.txt"])
def test_the_ending_of_the_file_sets_the_format(
    files: list[str], tmp_path: Path, name: str
) -> None:
    target = tmp_path / name
    assert main([*files, "-o", str(target)]) == 1
    data = target.read_bytes()
    starts = {".html": b"<!DOCTYPE", ".docx": b"PK", ".md": b"# Wording", ".txt": b"SUPPLY"}
    if name == "x.json":
        assert json.loads(data)["schema"] == "in-force/1"
    else:
        assert data.startswith(starts[target.suffix])


def test_failures_have_their_own_exit_status(
    files: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([files[0], str(tmp_path / "none.txt")]) == 2
    assert capsys.readouterr().err
    assert main([*files, "--date", "a9.txt=2030-01-01"]) == 2
    for wrong in (["--on", "soon"], ["--format", "docx"], ["--clause", "1", "--format", "html"]):
        with pytest.raises(SystemExit) as stop:
            main([*files, *wrong])
        assert stop.value.code == 2
