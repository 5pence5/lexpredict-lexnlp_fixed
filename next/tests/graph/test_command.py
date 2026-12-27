# SPDX-License-Identifier: MIT
"""Drive the command through the same public reader and graph as a local installation."""

from __future__ import annotations

import io
import json
import sys
from dataclasses import replace

import pytest

from lexnext import Document
from lexnext.graph import Consequence
from lexnext.graph import __main__ as command
from lexnext.graph.model import Span
from lexnext.graph.query import Quote


@pytest.fixture
def run(monkeypatch, capsys):
    def execute(*args, stdin="", status=0):
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
        if status == 2:
            with pytest.raises(SystemExit) as exc:
                command.main(args)
            assert exc.value.code == 2
        else:
            assert command.main(args) == status
        out, err = capsys.readouterr()
        assert "Traceback" not in err
        if status:
            assert not out
        return out, err

    return execute


def test_demo_reports_both_directions_and_an_empty_result(run):
    lines, err = run("--demo", "--json")
    assert not err
    charge, refund, empty = map(json.loads, lines.splitlines())
    for row, who, amount, deadline in (
        (charge, "Orla Limited", "$500", "14 days"),
        (refund, "Pike Limited", "$25", "7 days"),
    ):
        (match,) = row["answer"]["matches"]
        assert match["who"] == [who]
        assert match["amounts"][0]["text"] == amount
        assert match["deadlines"][0]["text"] == deadline
        assert row["text_sha256"] == Document(command._EXAMPLE).sha256
        assert row["issues"] == []
        assert row["caution"]
    assert not empty["answer"]["matches"]
    assert empty["answer"]["reason"]


def test_one_read_for_multiple_piped_questions_and_exact_original_offsets(
    run, tmp_path, monkeypatch
):
    path = tmp_path / "fees.txt"
    text = command._EXAMPLE.replace("\n", "\r\n").replace("$500", "£500")
    path.write_bytes(text.encode("cp1252"))
    calls = []
    extract = command.extract

    def counted(document, **kwargs):
        calls.append(document.text)
        return extract(document, **kwargs)

    monkeypatch.setattr(command, "extract", counted)
    lines, err = run(
        str(path), "--json", "--encoding", "cp1252", stdin="\n".join(command._QUESTIONS)
    )
    assert calls == [text]
    assert not err
    rows = [json.loads(s) for s in lines.splitlines()]
    assert [row["question"] for row in rows] == list(command._QUESTIONS)
    for row in rows[:2]:
        (match,) = row["answer"]["matches"]
        for quote in [match["quote"], *match["amounts"], *match["deadlines"]]:
            span = quote["span"]
            assert text[span["start"] : span["end"]] == quote["text"]
    assert rows[0]["answer"]["matches"][0]["amounts"][0]["text"] == "£500"
    assert list(tmp_path.iterdir()) == [path]


def test_use_a_party_from_the_same_document_and_serialize_dates(run):
    options, _ = run("--demo", "--json", "--parties")
    names = json.loads(options)["parties"]
    (buyer,) = [key for key, name in names.items() if name == "Orla Limited"]
    lines, _ = run(
        "--demo",
        "--json",
        "--as-party",
        buyer,
        "-q",
        "What must we pay?",
        "-q",
        "What must the Buyer do by 3 May 2030?",
    )
    first, second = map(json.loads, lines.splitlines())
    assert first["answer"]["query"]["party"] == buyer
    assert first["answer"]["matches"]
    assert second["answer"]["query"]["due_by"] == "2030-05-03"
    assert "Unrecognised party" in run("--demo", "--as-party", "unknown", status=2)[1]


def test_json_distinguishes_suggestions_from_stated_consequences():
    quote = Quote("Check this", Span("demo", 0, 10), None)
    possible = Consequence("x", "duty", (), (), (), quote, (), "passage", 0.5)
    confirmed = replace(possible, confirmed=True)
    rows = json.loads(json.dumps([possible, confirmed], default=command._encode))
    assert [c["stated"] for c in rows] == [False, True]


def test_terminal_text_strips_control_characters_and_keeps_warnings_separate(run):
    out, err = run("--demo", "-q", "What must the Buyer do?\x1b[2J\u202e")
    assert "What must the Buyer do?" in out
    assert "\x1b" not in out
    assert "\u202e" not in out
    assert command._CAUTION in err
    assert command._CAUTION not in out


@pytest.mark.parametrize("args", [("--demo", "--parties", "-q", "Who?"), ("--demo", "-q", " ")])
def test_reject_invalid_question_options_before_reading(run, args):
    run(*args, status=2)


def test_unreadable_files_empty_requests_and_blank_contracts_are_distinct(run, tmp_path):
    path = tmp_path / "contract.txt"
    assert "Could not process" in run(str(path), "--json", status=1)[1]
    path.write_bytes(b"\xff\x01")
    assert "encoding" in run(str(path), "-q", "Who must pay?", status=1)[1]
    path.write_bytes(b"\r\n ")
    assert "No readable text" in run(str(path), "-q", "Who must pay?", status=2)[1]
    path.write_text(command._EXAMPLE, encoding="utf-8")
    assert "Supply a question" in run(str(path), stdin=" \n", status=2)[1]


def test_reader_issues_can_be_checked_in_json_and_do_not_duplicate(run, monkeypatch):
    from lexnext.core.model import Issue

    issue = Issue("unreadable", "An embedded object was skipped.")
    doc = Document(command._EXAMPLE, issues=(issue,))
    monkeypatch.setattr(command, "open_document", lambda *a, **kw: doc)
    text, err = run("example.docx", "--json", "-q", "Who must refund the Buyer?")
    assert err.count(issue.message) == 1
    assert [r["code"] for r in json.loads(text)["issues"]] == [issue.code]


def test_a_blank_line_finishes_an_interactive_session(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    stream = Terminal("Who must pay the Seller?\n\nDo not read this line.\n")
    monkeypatch.setattr(sys, "stdin", stream)
    assert list(command._questions()) == ["Who must pay the Seller?"]
    assert stream.readline() == "Do not read this line.\n"


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_optional_remedies_keep_the_literal_words_and_the_normal_search(run, tmp_path, newline):
    path = tmp_path / "delivery.txt"
    contract = (
        'Agreement between Orla Limited (the "Buyer") and Pike Limited (the "Supplier").\n\n'
        "1. The Supplier shall deliver the goods within 30 days.\n"
        "2. If the Supplier fails to deliver the goods in time, the Supplier shall pay £500.\n"
    )
    contract = contract.replace("\n", newline)
    path.write_bytes(contract.encode("utf-8"))
    args = (str(path), "--json", "-q", "What must the Supplier do within 30 days?")
    plain, _ = run(*args)
    extra, _ = run(*args, "--show-remedies")
    answer = json.loads(extra)["answer"]
    assert answer["query"]["show_remedies"]
    assert not answer["query"]["consequences"]
    (match,) = answer["matches"]
    (original,) = json.loads(plain)["answer"]["matches"]
    assert dict(match, consequences=[]) == original
    (remedy,) = match["consequences"]
    assert remedy["stated"]
    assert remedy["quote"]["clause"] == "2"
    assert remedy["amounts"][0]["text"] == "£500"
    for quote in [remedy["quote"], *remedy["amounts"], *remedy["why"]]:
        span = quote["span"]
        assert contract[span["start"] : span["end"]] == quote["text"]
    _, error = run(str(path), "--show-remedies", "--parties", status=2)
    assert "--parties" in error
