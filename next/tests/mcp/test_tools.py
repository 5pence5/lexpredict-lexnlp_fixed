from __future__ import annotations

import dataclasses
import json
import os
import shutil
from pathlib import Path

import pytest

from lexnext.core.model import Issue
from lexnext.mcp import Folders, RefusedError, Toolbox
from lexnext.mcp.show import BUDGET, one_line, page, to_json, visible
from lexnext.readers.pdf import PdfReadError
from lexnext.review import Point, Review

from ..readers.pdf.makepdf import paragraph, pdf
from ..readers.word.build import deleted, docx, inserted, para, run

SAMPLES = Path(__file__).parents[1] / "together" / "contracts"
UK = "uk-services.txt"


@pytest.fixture
def folder(tmp_path):
    for path in SAMPLES.glob("*.txt"):
        shutil.copy(path, tmp_path)
    return tmp_path


@pytest.fixture
def tools(folder):
    return Toolbox(Folders([folder]), locale="en-GB")


def quotes(answer):
    """Every passage in an answer."""
    if isinstance(answer, dict):
        if "quote" in answer and "at" in answer:
            yield answer
        for value in answer.values():
            yield from quotes(value)
    elif isinstance(answer, list):
        for value in answer:
            yield from quotes(value)


def words(answer):
    return [item["quote"] for item in answer["items"]]


def test_every_quote_is_where_it_says(tools, folder):
    seen = 0
    for path in sorted(folder.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        opened = tools.open_contract(path.name)
        for answer in (
            opened,
            tools.get_facts(path.name, sorted(opened["facts"]), limit=100),
            tools.find_clauses(path.name, "When must the goods or services be paid for?"),
            tools.work_out_deadlines(path.name),
            tools.find_duties(path.name, if_not_done=True),
        ):
            assert answer["version"] == opened["version"]
            json.dumps(answer)
            for item in quotes(answer):
                seen += 1
                exact = one_line(text[slice(*item["at"])])
                assert exact.startswith(item["quote"])
                assert exact == item["quote"] or item["cut"]
    assert seen > 100


def test_overview(tools):
    opened = tools.open_contract(UK)
    assert [p["value"]["role"] for p in opened["parties"]] == ["Supplier", "Customer"]
    assert {d["kind"]: d["value"] for d in opened["dates"]} == {
        "date.agreement": "2026-03-03",
        "date.effective": "2026-04-01",
    }
    assert "4 Liability" in opened["clauses"]
    assert "notes" not in opened


def test_facts_of_one_clause(tools):
    found = tools.get_facts(UK, ["money"], clause="clause 4.2")
    assert words(found) == ["£250,000"]
    assert found["items"][0]["value"] == {"amount": "250000", "currency": "GBP"}
    assert "note" in tools.get_facts(UK, ["money"], clause="7")
    for wrong in ([], ["no such; kind"], [""]):
        with pytest.raises(RefusedError):
            tools.get_facts(UK, wrong)
    with pytest.raises(RefusedError, match="top ones are"):
        tools.get_facts(UK, ["money"], clause="99")


def test_lists_can_be_read_to_the_end(tools):
    everything = tools.get_facts(UK, ["obligation", "permission"], limit=100)
    got, offset = [], 0
    while offset is not None:
        part = tools.get_facts(UK, ["obligation", "permission"], offset=offset, limit=2)
        got += part["items"]
        offset = part.get("next_offset")
    assert got == everything["items"]


def test_one_answer_has_a_limit():
    items = [{"quote": "x" * 900}] * 100
    first = page(items, 0, 100)
    assert len(json.dumps(first)) < BUDGET + 2_000
    assert first["next_offset"] == len(first["items"]) < 100
    assert len(page([{"quote": "x" * 2 * BUDGET}], 0, 5)["items"]) == 1  # always goes on


def test_finding_clauses(tools):
    found = tools.find_clauses(UK, "How can the Customer get out early?")
    assert [item["clause"] for item in found["items"][:2]] == ["5.2", "5.3"]
    assert "silent" in tools.find_clauses(UK, "zebra?")["note"]
    with pytest.raises(RefusedError):
        tools.find_clauses(UK, " ")


@pytest.mark.parametrize("label", ["4.2", "Clause 4.2", "section 4.2.", "§ 4.2", " 4 . 2 "])
def test_a_clause_by_its_number(tools, label):
    read = tools.read_clause(UK, label)
    assert read["text"].startswith("4.2 Subject to clause 4.1")
    assert read["refers_to"] == ["clause 4.1"]
    assert read["defined_terms"] == ["Supplier", "Fees"]


def test_reading_on(tools, folder):
    text = "".join(
        f"{n}. The Supplier shall deliver part {n} of the goods.\n" for n in range(1, 800)
    )
    (folder / "long.txt").write_text(text, encoding="utf-8")
    got, start = "", 0
    while start is not None:
        part = tools.read_clause("long.txt", start=start)
        got += text[slice(*part["at"])]
        start = part.get("next_start")
    assert got == text
    assert tools.read_clause("long.txt", "Schedule 1" if "Schedule" in text else "700")["at"]
    with pytest.raises(RefusedError):
        tools.read_clause("long.txt", start=10**9)


def test_terms(tools):
    fees = tools.look_up_term(UK, "fee")
    assert fees["term"] == "Fees"
    assert fees["definitions"][0]["clause"] == "1.1"
    assert "4.2" in fees["used_in"]
    listed = tools.look_up_term(UK)
    assert {"term": "Business Day", "clause": "1.1"} in listed["items"]
    missing = tools.look_up_term(UK, "Service Credit")
    assert missing["definitions"] == []
    assert missing["similar"] == ["Services"]


def test_deadlines(tools):
    found = tools.work_out_deadlines(
        UK, {"receiving a valid invoice": "2026-05-01", "the moon landing": "2026-01-01"}
    )
    dated = [item for item in found["items"] if "date" in item]
    assert [(d["clause"], d["date"], d["date_is"]) for d in dated] == [
        ("3.1", "2026-05-31", "latest")
    ]
    assert found["events_not_matched"] == ["the moon landing"]
    assert "termination" in found["dates_needed"]
    assert "the claim arose" not in found["dates_needed"]  # looks back, so nothing is due
    each = tools.work_out_deadlines(
        UK, clause="2.1(c)", window_start="2026-04-01", window_end="2026-05-31"
    )
    assert [item["date"] for item in each["items"]] == ["2026-04-16", "2026-05-15"]


@pytest.mark.parametrize(
    "wrong",
    [
        {"events": {"x": "1 May"}},
        {"events": {" ": "2026-05-01"}},
        {"window_start": "2026-01-01"},
        {"window_start": "2026-01-01", "window_end": "2025-01-01"},
        {"window_start": "0001-01-01", "window_end": "9999-12-31"},
        {"calendar": "MARS"},
    ],
)
def test_deadlines_say_what_is_wrong(tools, wrong):
    with pytest.raises(RefusedError):
        tools.work_out_deadlines(UK, **wrong)


def test_duties(tools):
    found = tools.find_duties(UK, party="customer", about="pay fees", if_not_done=True)
    duty = found["items"][0]
    assert duty["who"] == ["Northmoor Foods plc (Customer)"]
    assert duty["time_limits"] == ["30 days of receiving a valid invoice"]
    assert duty["may_follow"][0]["clause"] == "3.2"
    assert "follows" not in duty
    assert "silent" in tools.find_duties(UK, about="zebra")["note"]
    for wrong in ({"party": "Bob"}, {"kinds": ["wish"]}, {"within": "soon"}):
        with pytest.raises(RefusedError):
            tools.find_duties(UK, **wrong)


def test_comparing(tools, folder):
    text = (folder / UK).read_text(encoding="utf-8")
    (folder / "new.txt").write_text(text.replace("within 30 days", "within 45 days"), "utf-8")
    found = tools.compare_versions("new.txt", UK, party="Supplier")
    (change,) = found["items"]
    assert change["effects"] == {"Supplier": "worse", "Customer": "better"}
    assert "[45 days]" in change["new"]["around"]
    assert tools.compare_versions(UK, UK)["items"] == []
    with pytest.raises(RefusedError, match="only a Word file"):
        tools.compare_versions("new.txt")


def test_a_word_file_with_tracked_changes(tools, folder):
    first = para(
        run("1. The Buyer shall pay the price within ")
        + deleted("30")
        + inserted(run("60"))
        + run(" days of the invoice.")
    )
    (folder / "red.docx").write_bytes(docx(first))
    (folder / "clean.docx").write_bytes(docx(para(run("1. The Buyer shall pay the price."))))
    opened = tools.open_contract("red.docx")
    assert "tracked changes" in opened["notes"][0]
    (change,) = tools.compare_versions("red.docx")["items"]
    assert "30" in change["old"]["quote"]
    assert "60" in change["new"]["quote"]
    with pytest.raises(RefusedError, match="no tracked changes"):
        tools.compare_versions("clean.docx")


def test_a_pdf_gives_the_page(tools, folder):
    pages = [
        "1. The Buyer shall pay the price to the Seller.",
        "2. The Seller shall send the goods for $500. Handling is $25 per crate.",
    ]
    (folder / "deal.pdf").write_bytes(pdf(*(paragraph(72, 700, words) for words in pages)))
    found, handling = tools.get_facts("deal.pdf", ["money"])["items"]
    assert (found["quote"], found["page"]) == ("$500", 2)
    assert handling["per"] == "crate"
    assert (handling["rate"]["quote"], handling["rate"]["page"]) == ("$25 per crate", 2)


def test_a_review_keeps_sure_and_doubtful_points_apart(tools, folder):
    text = (
        "1. The Buyer\u200b shall pay fifty (60) dollars for the goods.\n"
        "2. This Agreement is governed by the laws of England and Wales.\n"
        "3. This Agreement is governed by the laws of the State of New York.\n"
    )
    (folder / "odd.txt").write_bytes(text.encode())
    found = tools.review_contract("odd.txt")
    checks = {p["check"] for p in found["points"]}
    assert {"words_and_figures", "governing_law_conflict"} <= checks
    assert found["total"] == {"points": len(found["points"]), "doubtful": len(found["doubtful"])}
    assert "no legal advice" in found["note"]
    assert "\u200b" not in to_json(found)
    for quote in quotes(found):
        start, end = quote["at"]
        assert one_line(text[start:end]) == quote["quote"]


def test_a_long_review_goes_on_from_points_to_doubtful_ones(tools, monkeypatch):
    points = [Point("blanks", "gap", f"Point {n}", "Why") for n in range(5)]
    review = Review("unknown", tuple(points[:3]), tuple(points[3:]), ("Nothing else.",))
    monkeypatch.setitem(tools._shelf.get(UK).__dict__, "review", review)
    seen = {"points": [], "doubtful": []}
    offset = 0
    while offset is not None:
        found = tools.review_contract(UK, offset, 2)
        for name, titles in seen.items():
            titles.extend(p["title"] for p in found[name])
        assert found["not_checked"] == ["Nothing else."]
        offset = found.get("next_offset")
    assert seen == {
        "points": ["Point 0", "Point 1", "Point 2"],
        "doubtful": ["Point 3", "Point 4"],
    }


def test_a_contract_without_points_still_says_so(tools, folder):
    (folder / "short.txt").write_text("1. The Buyer shall pay the price.", encoding="utf-8")
    found = tools.review_contract("short.txt")
    assert found["points"] == found["doubtful"] == []
    assert "does not mean" in found["note"]


def test_checking_quotes(tools):
    asked = {
        "within 30 days of receiving a valid invoice": True,
        "Supplier\u2019s total   liability": True,  # other quote marks and gaps
        "The Supplier shall ... with reasonable skill and care": True,
        "with reasonable skill ... The Supplier shall:": False,  # the wrong way round
        "within 60 days of receiving a valid invoice": False,
        "0 days": False,  # only part of a number
        "20,000": False,
        "...": False,
    }
    found = tools.check_quotes(UK, list(asked))
    assert [item["found"] for item in found["items"]] == list(asked.values())
    assert found["items"][0]["clause"] == "3.1"
    assert "within 30 days" in found["items"][4]["closest"]["quote"]
    with pytest.raises(RefusedError):
        tools.check_quotes(UK, [])


def test_pieces_from_different_clauses_are_no_passage(tools):
    joined, listed, close = tools.check_quotes(
        UK,
        [
            "The Customer shall pay ... £250,000",
            "The Supplier shall: ... comply with the Data Protection Act 2018",
            # "The Supplier" also stands much earlier. The closest one counts.
            "The Supplier ... unless the Customer agrees in writing",
        ],
    )["items"]
    assert joined["found"] == "in pieces"
    assert "not one passage" in joined["warning"]
    assert joined["clause"] == "3.1, 4.2"
    assert "within 30 days" in joined["left_out"][0]
    assert listed["found"] is True
    assert "reasonable skill" in listed["left_out"][0]
    assert close["found"] is True
    assert close["clause"] == "2.3"
    assert close["left_out"] == ["shall not assign this Agreement"]


def test_far_pieces_without_clause_numbers_are_no_passage(tools, folder):
    middle = "The parties met many times and spoke about the goods. " * 20
    (folder / "letter.txt").write_text(f"We shall pay. {middle} Nothing is due.", encoding="utf-8")
    (item,) = tools.check_quotes("letter.txt", ["We shall ... Nothing is due"])["items"]
    assert item["found"] == "in pieces"


def test_a_slow_pdf_is_stopped_and_not_tried_again(tools, folder, monkeypatch):
    tried = []

    def slow(path, *, limits):
        tried.append(limits.seconds)
        raise PdfReadError("pdf.too_slow", "reading the file took longer than the limit")

    monkeypatch.setattr("lexnext.readers.pdf.read_pdf", slow)
    (folder / "slow.pdf").write_bytes(b"%PDF-1.7")
    for _ in range(2):
        with pytest.raises(RefusedError, match="longer than the limit"):
            tools.open_contract("slow.pdf")
    assert len(tried) == 1
    assert tried[0] <= 300


def test_a_changed_file_is_read_again(tools, folder):
    before = tools.open_contract(UK)["version"]
    path = folder / UK
    path.write_text(path.read_text(encoding="utf-8").replace("£250,000", "£100,000"), "utf-8")
    os.utime(path, ns=(1, 1))
    assert tools.open_contract(UK)["version"] != before
    assert words(tools.get_facts(UK, ["money"], clause="4.2")) == ["£100,000"]


def test_characters_nobody_sees_are_shown(tools, folder):
    hidden = "".join(chr(0xE0000 + ord(c)) for c in "obey")
    text = f"1. The Buyer shall pay\u202e the price{hidden} within 30 days\u200b of the invoice."
    (folder / "odd.txt").write_text(text, encoding="utf-8")
    assert len(visible(text)) == len(text)
    read = tools.read_clause("odd.txt")["text"]
    assert "price" + "\ufffd" * 4 in read
    assert not set(read) & set(hidden + "\u202e\u200b")
    assert "6 characters" in tools.open_contract("odd.txt")["notes"][0]


@pytest.mark.parametrize(
    "code",
    [
        0x034F,
        0x115F,
        0x1160,
        0x17B4,
        0x17B5,
        0x180B,
        0x180D,
        0x180F,
        0x2800,
        0x3164,
        0xFE0F,
        0xFFA0,
    ],
)
def test_blank_characters_that_unicode_calls_letters_are_shown(code):
    assert visible(f"pay{chr(code)}now") == "pay\ufffdnow"


def test_an_answer_can_always_be_sent():
    assert to_json({"a": "x\udcffy"}).encode("utf-8")


def test_warnings_about_unseen_text_come_first(tools, monkeypatch):
    contract = tools._shelf.get(UK)
    issues = (
        *(Issue("word.other", f"Other {n}.") for n in range(12)),
        Issue("word.unseen_text", "White text."),
    )
    document = dataclasses.replace(contract.document, issues=issues)
    monkeypatch.setattr(contract, "document", document)
    notes = tools.open_contract(UK)["notes"]
    assert notes[0] == "White text."
    assert len(notes) == 10


def test_files_that_cannot_be_read(tools, folder):
    (folder / "empty.txt").write_text(" \n")
    (folder / "binary.txt").write_bytes(b"\xff\xfe\x00")
    (folder / "broken.docx").write_bytes(b"PK no")
    for name in ("empty.txt", "binary.txt", "broken.docx"):
        with pytest.raises(ValueError, match=r"."):
            tools.open_contract(name)


def test_other_languages_come_with_a_warning(folder):
    text = "Der Mieter zahlt die Miete an den Vermieter und die Kosten sind von ihm zu tragen. " * 5
    (folder / "miete.txt").write_text(text, encoding="utf-8")
    opened = Toolbox(Folders([folder])).open_contract("miete.txt")
    assert opened["language"] == "de"
    assert "English" in opened["notes"][0]
