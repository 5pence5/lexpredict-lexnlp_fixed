"""The check that a download of the title list is complete."""

from pathlib import Path

from lexnext.packs.uk.titles import TITLES
from lexnext.packs.uk.tools.build_titles import gaps


def test_incomplete_downloads_are_noticed(tmp_path: Path) -> None:
    head = "ID,TITLE,YEAR,NUMBER,UPDATED\n"
    (tmp_path / "ssi-y1999-0001.csv").write_text(head + "a,b,c,d,e\n" * 300)
    (tmp_path / "ssi-y2001-0001.csv").write_text(head + "a,b,c,d,e\n" * 12)
    found = gaps(tmp_path)
    assert "ssi 2000: missing" in found
    assert any(line.startswith("ssi-y1999: page 1 is full") for line in found)
    assert not any("2001" in line for line in found if line.startswith("ssi"))


def test_scottish_instruments_are_there() -> None:
    assert TITLES.get().by_title("public contracts scotland regulations 2015") == ("ssi/2015/446",)
