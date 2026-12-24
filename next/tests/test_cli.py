from __future__ import annotations

import csv
import io
import json
import subprocess
import sys

import pytest

from lexnext.cli import _safe_cell, main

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
        "in/a.txt",
        "in/c.txt",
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


def test_csv_cannot_run_formulas(cli, tmp_path):
    (tmp_path / "a.txt").write_text(ENGLISH + "=REF()")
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
    assert cli("a.txt", "-k", "rfe")[0] == 2
    assert "did you mean ref" in cli("a.txt", "-k", "rfe")[2]
    assert cli("a.txt", "-l", "not a locale")[0] == 2
    with pytest.raises(SystemExit) as caught:
        cli()
    assert caught.value.code == 2


def test_list(cli):
    assert cli("--list")[1].split() == ["ref", "en", "t.ref"]


def test_as_a_module(tmp_path):
    done = subprocess.run(
        [sys.executable, "-m", "lexnext", "-", "--format", "json"],
        input=ENGLISH.encode(),
        capture_output=True,
        check=False,
    )
    assert json.loads(done.stdout)["locale"] == "en"
    assert done.returncode == 0


def test_a_pdf_in_a_folder(cli, tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    page = paragraph(72, 72, "This is the text of the contract.", "It refers to REF-1 in it.")
    (folder / "a.pdf").write_bytes(pdf(page))
    (folder / "b.pdf").write_bytes(b"no pdf")
    status, out, err = cli("in", "--format", "jsonl", "-w", "1")
    assert status == 1
    found = json.loads(out)
    assert found["document"]["source_id"] == "in/a.pdf"
    assert [e["text"] for e in found["extractions"]] == ["REF-1"]
    assert "b.pdf: the file is damaged or is not a PDF" in err
