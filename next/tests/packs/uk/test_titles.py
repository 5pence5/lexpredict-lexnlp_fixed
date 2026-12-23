"""Tests for the table of titles."""

from __future__ import annotations

from lexnext.packs.uk.titles import TITLES, _normalise_fast, normalise_title


def test_the_fast_way_gives_the_same_titles() -> None:
    table = TITLES.get()
    titles = [work.title for path in list(table._works)[::7] if (work := table.get(path))]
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
