"""Tests for the table of titles."""

from __future__ import annotations

import gzip
from importlib.resources import files

from lexnext.packs.uk.titles import TITLES, TitleTable, _normalise_fast, normalise_title, pack_index


def test_the_fast_way_gives_the_same_titles() -> None:
    table = TITLES.get()
    titles = [work.title for path in list(table.paths())[::7] if (work := table.get(path))]
    assert len(titles) > 10_000
    assert all(_normalise_fast(t) == normalise_title(t) for t in titles if t)


def test_well_known_instruments_are_in_the_table() -> None:
    table = TITLES.get()
    for title, path in {
        "Environmental Information Regulations 2004": "uksi/2004/3391",
        "Town and Country Planning (Use Classes) Order 1987": "uksi/1987/764",
        "Management of Health and Safety at Work Regulations 1999": "uksi/1999/3242",
        "Unfair Terms in Consumer Contracts Regulations 1999": "uksi/1999/2083",
        "Agency Workers Regulations 2010": "uksi/2010/93",
    }.items():
        assert table.by_title(normalise_title(title)) == (path,)


def test_the_index_belongs_to_the_titles() -> None:
    """Run ``build_titles.py`` again when this fails: the two files must be made together."""
    data = files("lexnext.packs.uk") / "data"
    lines = gzip.decompress((data / "titles.tsv.gz").read_bytes()).decode().splitlines()
    index = gzip.decompress((data / "titles.index.gz").read_bytes())
    assert pack_index(lines) == index


def test_names_with_the_same_checksum_are_told_apart() -> None:
    # "plumless" and "buckeroo" have the same CRC-32.
    lines = ["uksi/2001/1\t\t\tPlumless 2001", "uksi/2001/2\t\t\tBuckeroo 2001"]
    table = TitleTable(lines, pack_index(lines))
    assert table.by_title("plumless 2001") == ("uksi/2001/1",)
    assert table.by_title("buckeroo 2001") == ("uksi/2001/2",)
    assert table.by_title("buckeroo 2002") == ()
