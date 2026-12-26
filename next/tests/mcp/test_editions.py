"""The file read, the edition shown and the quotes returned must agree."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from lexnext import Document
from lexnext.mcp import Folders, RefusedError, Toolbox
from lexnext.mcp.contracts import Shelf
from lexnext.readers.pdf import PdfReadError

from ..readers.word.build import deleted, docx, inserted, para, run


def same_timestamp(file: Path, data: bytes, *, replace: bool = False) -> None:
    before = file.stat()
    assert before.st_size == len(data)
    if replace:
        other = file.with_suffix(".new")
        other.write_bytes(data)
        other.replace(file)
    else:
        file.write_bytes(data)
    os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))


@pytest.mark.parametrize("replace", [True, False])
def test_same_size_and_timestamp_do_not_mean_same_contents(tmp_path: Path, replace: bool) -> None:
    file = tmp_path / "agreement.txt"
    file.write_bytes(b"\xef\xbb\xbf1. Price\r\nPay $500.\r\n")
    tools = Toolbox(Folders([tmp_path]))
    before = tools.read_clause(file.name)
    assert "$500" in before["text"]
    same_timestamp(file, file.read_bytes().replace(b"500", b"900"), replace=replace)
    after = tools.read_clause(file.name)
    assert "$900" in after["text"]
    assert before["version"] != after["version"]
    result = tools.check_quotes(file.name, ["Pay $900."])
    assert result["version"] == after["version"]
    assert result["items"][0]["at"] == [10, 19]  # no BOM, CRLF still occupies two positions


def test_touching_an_unchanged_file_keeps_the_analysis(tmp_path: Path) -> None:
    file = tmp_path / "terms.txt"
    file.write_bytes(b"The price is USD 500.")
    shelf = Shelf(Folders([tmp_path]))
    before = shelf.get(file.name)
    os.utime(file, ns=(1, 1))
    assert shelf.get(file.name) is before


def test_a_corrected_pdf_can_be_reopened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = tmp_path / "agreement.pdf"
    file.write_bytes(b"%PDF-old")
    seen = []

    def read(data, *, limits):
        seen.append(data)
        if data.endswith(b"old"):
            raise PdfReadError("pdf.too_slow", "reading the file took longer than the limit")
        return Document("Terms.")

    monkeypatch.setattr("lexnext.readers.pdf.read_pdf", read)
    shelf = Shelf(Folders([tmp_path]))
    for _ in range(2):
        with pytest.raises(RefusedError, match="longer than the limit"):
            shelf.get(file.name)
    same_timestamp(file, b"%PDF-new")
    assert shelf.get(file.name).text == "Terms."
    assert seen == [b"%PDF-old", b"%PDF-new"]


@pytest.mark.parametrize("suffix", [".html", ".HTM"])
def test_web_contracts_use_the_html_reader(tmp_path: Path, suffix: str) -> None:
    file = tmp_path / ("contract" + suffix)
    file.write_bytes(b"<p>Pay <b>$500</b>.</p><script>Pay $100.</script>")
    tools = Toolbox(Folders([tmp_path]))
    assert tools.list_contracts()["items"][0]["contract"] == file.name
    assert tools.read_clause(file.name)["text"] == "Pay $500."
    before = tools.open_contract(file.name)
    same_timestamp(file, file.read_bytes().replace(b"<b>", b"<i>").replace(b"</b>", b"</i>"))
    after = tools.open_contract(file.name)
    assert before["version"] != after["version"]


def test_tracked_after_view_matches_the_open_file_version(tmp_path: Path) -> None:
    file = tmp_path / "terms.docx"
    file.write_bytes(docx(para(run("Pay ") + deleted("$50") + inserted(run("$60")) + run("."))))
    tools = Toolbox(Folders([tmp_path]))
    comparison = tools.compare_versions(file.name)
    assert comparison["new_version"] == tools.open_contract(file.name)["version"]
    assert comparison["old_version"] != comparison["new_version"]


def test_reuse_only_the_same_ordered_editions(tmp_path: Path) -> None:
    old = tmp_path / "old.txt"
    new = tmp_path / "new.txt"
    old.write_bytes(b"Buyer shall pay $500.")
    new.write_bytes(b"Buyer shall pay $600.")
    shelf = Shelf(Folders([tmp_path]))
    before = shelf.compare(old.name, new.name)
    assert shelf.compare(old.name, new.name) is before
    same_timestamp(new, b"Buyer shall pay $900.")
    after = shelf.compare(old.name, new.name)
    assert after is not before
    assert "$900" in after[1].text
    reversed_pair = shelf.compare(new.name, old.name)
    assert reversed_pair[:2] == after[1::-1]
    # Only the most recent comparison is kept, even if the files are still open.
    assert shelf.compare(old.name, new.name) is not after
    same_timestamp(old, b"Buyer shall pay $300.")
    assert "$300" in shelf.compare(old.name, new.name)[0].text
    new.unlink()
    with pytest.raises(RefusedError):
        shelf.compare(old.name, new.name)


def test_recheck_the_file_before_reusing_a_word_comparison(tmp_path: Path) -> None:
    file = tmp_path / "terms.docx"
    shelf = Shelf(Folders([tmp_path]))

    def edition(amount):
        return docx(para(run("Pay ") + deleted("$50") + inserted(run(amount)) + run(".")))

    file.write_bytes(edition("$60"))
    before = shelf.redline(file.name)
    assert shelf.redline(file.name) is before
    file.write_bytes(edition("$90"))
    after = shelf.redline(file.name)
    assert after[0].text == before[0].text
    assert "$90" in after[1].text
    assert after[1].version != before[1].version
    file.write_bytes(docx(para(run("Pay $90."))))
    with pytest.raises(RefusedError, match="no tracked changes"):
        shelf.redline(file.name)


def test_size_limit_precedes_reading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = tmp_path / "large.txt"
    file.write_bytes(b"A" * 21)
    monkeypatch.setattr("lexnext.mcp.folders.MOST_BYTES", 20)
    with pytest.raises(RefusedError, match="larger"):
        Shelf(Folders([tmp_path])).get(file.name)
