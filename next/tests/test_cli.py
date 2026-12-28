from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from lexnext.cli import _flat, _safe_cell, main

from .core.fakes import engine, finder
from .readers.pdf.makepdf import paragraph, pdf


@pytest.fixture
def cli(monkeypatch, tmp_path, capsys):
    """Runs the command in one process with a fake extractor."""
    fake = engine(finder("t.ref", r"\S*REF\S*", locale="en"))
    monkeypatch.setattr("lexnext.core.api._default", fake)
    monkeypatch.chdir(tmp_path)

    def run(*arguments):
        status = main([*arguments])
        shown = capsys.readouterr()
        return status, shown.out, shown.err

    return run


ENGLISH = "This is the text of the contract.\nIt refers to REF-1 in it.\n"


def test_table(cli, tmp_path):
    (tmp_path / "a.txt").write_text(ENGLISH)
    status, out, err = cli("a.txt")
    assert (status, err) == (0, "")
    assert out.split() == ["2:14", "ref", "REF-1", "REF-1"]


def test_folder_with_problems(cli, tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "a.txt").write_text(ENGLISH)
    (folder / "b.txt").write_bytes(b"\xff\xfe\x00bad")
    (folder / "c.txt").write_text("12345")
    (folder / "~$d.txt").write_text(ENGLISH)
    (folder / "e.xyz").write_text(ENGLISH)
    status, out, err = cli("in", "missing.txt", "--format", "jsonl", "-w", "1")
    assert status == 1
    assert [json.loads(line)["document"]["source_id"] for line in out.splitlines()] == [
        str(Path("in/a.txt")),
        str(Path("in/c.txt")),
    ]
    for expected in ("b.txt: b.txt is not UTF-8", "c.txt: the text does not settle", "missing.txt"):
        assert expected in err


def test_json_and_output_file(cli, tmp_path):
    (tmp_path / "a.txt").write_text(ENGLISH)
    _, out, _ = cli("a.txt", "-f", "json")
    assert json.loads(out)["extractions"][0]["text"] == "REF-1"
    (tmp_path / "in").mkdir()
    assert json.loads(cli("in", "-f", "json", "-w", "1")[1]) == []
    (tmp_path / "in" / "x.txt").write_text(ENGLISH)
    (tmp_path / "in" / "y.txt").write_text(ENGLISH)
    assert cli("in", "-f", "json", "-w", "1", "-o", "out.json")[:2] == (0, "")
    assert len(json.loads((tmp_path / "out.json").read_text())) == 2


@pytest.mark.parametrize("given", ["terms.txt", ".", "link.txt"])
def test_the_report_cannot_replace_one_of_the_inputs(cli, tmp_path, given):
    source = tmp_path / "terms.txt"
    source.write_text(ENGLISH)
    if given == "link.txt":
        (tmp_path / given).hardlink_to(source)
    status, out, err = cli(given, "-o", "terms.txt", "-w", "1")
    assert status == 2
    assert out == ""
    assert "input" in err
    assert source.read_text() == ENGLISH


@pytest.mark.parametrize("failure", [KeyboardInterrupt, OSError])
def test_an_interrupted_export_keeps_the_previous_result(cli, tmp_path, monkeypatch, failure):
    source = tmp_path / "terms.txt"
    source.write_text(ENGLISH)
    report = tmp_path / "report.json"
    report.write_text("previous report")

    def fail(self, result):
        self.out.write("unfinished report")
        raise failure()

    monkeypatch.setattr("lexnext.cli._Writer.add", fail)
    status, _, _ = cli("terms.txt", "-o", "report.json")
    assert status == (130 if failure is KeyboardInterrupt else 2)
    assert report.read_text() == "previous report"
    assert set(tmp_path.iterdir()) == {source, report}


def test_a_failure_to_open_any_input_does_not_erase_a_report(cli, tmp_path):
    report = tmp_path / "report.json"
    report.write_text("previous report")
    assert cli("missing.txt", "-o", "report.json")[0] == 1
    assert report.read_text() == "previous report"
    # A partial run still delivers all the documents it could read.
    (tmp_path / "ok.txt").write_text(ENGLISH)
    assert cli("missing.txt", "ok.txt", "-o", "report.json", "-w", "1")[0] == 1
    assert [d["document"]["source_id"] for d in json.loads(report.read_text())] == ["ok.txt"]


def test_a_report_created_inside_the_input_folder_is_not_itself_an_input(cli, tmp_path):
    (tmp_path / "terms.txt").write_text(ENGLISH)
    assert cli(".", "-o", "report.txt", "-w", "1")[0] == 0
    data = (tmp_path / "report.txt").read_text()
    assert "terms.txt" in data
    assert "report.txt" not in data


def test_csv_cannot_run_formulas(cli, tmp_path):
    (tmp_path / "a.txt").write_text(ENGLISH + "=REF()", newline="\n")
    rows = list(csv.DictReader(io.StringIO(cli("a.txt", "-f", "csv")[1])))
    assert [row["text"] for row in rows] == ["REF-1", "'=REF()"]
    assert rows[0]["start"] == str(ENGLISH.index("REF"))


@pytest.mark.parametrize("before", ["a;", "a; ", 'a;"', "a\t", "a\n", "a|", " ", "\u200b", ""])
@pytest.mark.parametrize("split", ";\t|,")
def test_a_formula_in_the_middle_of_a_cell_stays_text(before, split):
    out = io.StringIO()
    csv.writer(out).writerow(["x", _safe_cell(f"{before}=1+1"), "y"])
    cells = [c for row in csv.reader(io.StringIO(out.getvalue()), delimiter=split) for c in row]
    assert not any(c.strip(' "\u200b').startswith("=") for c in cells)


def test_a_document_cannot_steer_the_terminal(cli, tmp_path):
    (tmp_path / "a.txt").write_text("this is the \x1b[31mREF of it")
    assert "\x1b" not in cli("a.txt")[1]


def test_wrong_arguments(cli, tmp_path):
    (tmp_path / "a.txt").write_text(ENGLISH)
    assert cli("a.txt", "--workers", "0")[0] == 2
    assert cli("a.txt", "-k", "rfe")[0] == 2
    assert "did you mean ref" in cli("a.txt", "-k", "rfe")[2]
    assert cli("a.txt", "-l", "not a locale")[0] == 2
    with pytest.raises(SystemExit) as caught:
        cli()
    assert caught.value.code == 2


def test_list(cli):
    assert cli("--list")[1].split() == ["ref", "en"]


def test_as_a_module(tmp_path):
    done = subprocess.run(
        [sys.executable, "-m", "lexnext", "-", "--format", "json"],
        input=ENGLISH.encode(),
        capture_output=True,
        check=False,
    )
    assert json.loads(done.stdout)["locale"] == "en"
    assert done.returncode == 0


@pytest.mark.parametrize("codec", ["nonsense", "base64"])
@pytest.mark.parametrize("source", ["-", "terms.txt"])
def test_invalid_text_encodings_give_a_read_error(cli, tmp_path, monkeypatch, source, codec):
    (tmp_path / "terms.txt").write_text(ENGLISH)
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(ENGLISH.encode())))
    status, shown, error = cli(source, "--encoding", codec)
    assert (status, shown) == (1, "")
    assert codec in error


def test_standard_input_uses_the_same_text_checks_and_positions_as_a_file(cli, monkeypatch):
    def read(data):
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data)))
        return cli("-", "--encoding", "UTF8", "-f", "json")

    status, out, _ = read(ENGLISH.encode("utf-8-sig"))
    assert status == 0
    assert json.loads(out)["extractions"][0]["start"] == ENGLISH.index("REF")
    assert "binary file" in read(b"this is REF\x00")[2]
    assert "try the encoding 'utf-16'" in read(ENGLISH.encode("utf-16"))[2]


def test_diagnostics_show_an_unusual_path_on_one_line(cli):
    status, _, err = cli("missing\n\x1b[31mcontract.txt")
    assert status == 1
    assert "\x1b" not in err
    assert len(err.splitlines()) == 1


def test_many_sub_kinds_take_one_entry(monkeypatch, capsys):
    names = [f"clause.type{number}" for number in range(20)]
    fake = engine(*(finder(f"t.{name}", "x", kind=name, locale="en") for name in names))
    monkeypatch.setattr("lexnext.core.api._default", fake)
    assert main(["--list"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("clause.<type>")
    assert "type19" in out
    assert len(out.splitlines()) < 5


def test_summary(cli, tmp_path, monkeypatch):
    monkeypatch.setattr("lexnext.core.api._default", None)
    (tmp_path / "a.txt").write_text("The Buyer shall pay the Supplier £500.", encoding="utf-8")
    status, out, err = cli("a.txt", "-f", "summary", "-l", "en-GB")
    assert (status, err) == (0, "")
    assert "Must\n  The Buyer shall pay the Supplier £500" in out


def test_a_missing_pdf_package_stops_only_that_file(cli, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    (tmp_path / "a.pdf").write_bytes(b"%PDF-")
    (tmp_path / "b.txt").write_text(ENGLISH)
    status, out, err = cli("a.pdf", "b.txt", "-w", "1")
    assert status == 1
    assert "REF-1" in out
    assert 'pip install "pypdfium2' in err


def test_text_in_an_older_encoding(cli, tmp_path):
    (tmp_path / "a.txt").write_bytes((ENGLISH + "It is “£5”.").encode("cp1252"))
    assert "try the encoding 'cp1252'" in cli("a.txt")[2]
    assert cli("a.txt", "--encoding", "cp1252")[0] == 0
    (tmp_path / "b.txt").write_text(ENGLISH, encoding="utf-16")
    assert "try the encoding 'utf-16'" in cli("b.txt")[2]
    assert "REF-1" in cli("b.txt", "--encoding", "utf-16")[1]
    assert "unknown encoding" in cli("b.txt", "--encoding", "nonsense")[2]


def test_old_word_files_get_advice(cli, tmp_path):
    (tmp_path / "a.doc").write_bytes(b"old")
    assert "save it as .docx" in cli("a.doc")[2]


def test_the_name_of_the_output_says_its_format(cli, tmp_path):
    (tmp_path / "a.txt").write_text(ENGLISH)
    cli("a.txt", "-o", "out.csv")
    assert (tmp_path / "out.csv").read_text(encoding="utf-8-sig").startswith("file,line")
    with pytest.raises(SystemExit):
        cli("a.txt", "-f", "summary", "-k", "ref")


def test_nothing_to_read(cli, tmp_path):
    (tmp_path / "in").mkdir()
    status, _, err = cli("in", "-w", "1")
    assert status == 1
    assert "no files to read" in err
    (tmp_path / "a.txt").write_text("\n")
    for more in ([], ["-l", "en"]):
        status, _, err = cli("a.txt", *more)
        assert status == 1
        assert "there is no text in it" in err


def test_a_csv_file_opens_in_excel(cli, tmp_path):
    (tmp_path / "a.txt").write_text(ENGLISH + "£REF", encoding="utf-8")
    cli("a.txt", "-f", "csv", "-o", "out.csv")
    data = (tmp_path / "out.csv").read_bytes()
    assert data.startswith(b"\xef\xbb\xbf")
    assert "£REF" in data.decode("utf-8-sig")
    assert not cli("a.txt", "-f", "csv")[1].startswith("\ufeff")


def test_a_zero_is_still_a_value_in_the_table_and_csv() -> None:
    assert _flat({"type": "duration", "amount": 0, "unit": "days"}) == "amount=0 unit=days"
    assert _flat({"amount": 0.0, "estimated": False}) == "0.0"


def test_a_file_in_another_language_does_not_stop_the_folder(cli, tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "a.txt").write_text("Le prix de la vente est et le lieu est sur le plan.")
    (folder / "b.txt").write_text(ENGLISH)
    status, out, err = cli("in", "-k", "ref", "-w", "1")
    assert status == 1
    assert "REF-1" in out
    assert "a.txt: kind 'ref' is not available for locale 'fr'" in err


def test_a_pdf_in_a_folder(cli, tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    page = paragraph(72, 72, "This is the text of the contract.", "It refers to REF-1 in it.")
    (folder / "a.pdf").write_bytes(pdf(page))
    (folder / "b.pdf").write_bytes(b"no pdf")
    status, out, err = cli("in", "--format", "jsonl", "-w", "1")
    assert status == 1
    found = json.loads(out)
    assert found["document"]["source_id"] == str(Path("in/a.pdf"))
    assert [e["text"] for e in found["extractions"]] == ["REF-1"]
    assert "b.pdf: the file is damaged or is not a PDF" in err
