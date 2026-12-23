"""Offline tests of the EU tables."""

from __future__ import annotations

import tomllib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from lexnext.packs.eu import eu_tables as eu

PACK = Path(eu.__file__).resolve().parent


@pytest.mark.parametrize(
    ("celex", "expected"),
    [
        ("32016R0679", True),
        ("31995L0046", True),
        ("32002F0584", True),
        ("32009D0002(01)", True),
        ("32026D01793", True),  # five digits: published in the C series
        ("31962D0101", True),  # filed as 31962D0101P0164
        ("32016R0680", False),  # 2016/680 is a directive
        ("32016L0679", False),
        ("31850R0001", False),
        ("32026R9999", None),  # the year of the snapshot is still open
        ("32031R0001", None),
        ("62012CJ0131", None),
        ("32016R0679R(02)", None),
        ("02016R0679-20160504", None),
        ("nonsense", None),
        ("", None),
    ],
)
def test_act_exists(celex: str, expected: bool | None) -> None:
    assert eu.act_exists(celex) is expected


def test_act_info() -> None:
    info = eu.act_info("32016R0679")
    assert info is not None
    assert (info.type, info.year, info.number, info.form) == ("R", 2016, 679, "REG")
    assert info.date == "2016-04-27"
    assert info.in_force is True
    repealed = eu.act_info("31995L0046")
    assert repealed is not None
    assert repealed.in_force is False
    assert eu.act_info("32016R0680") is None


@pytest.mark.parametrize(
    ("celex", "path"),
    [
        ("32016R0679", "reg/2016/679/oj"),
        ("32014L0069", "dir_del/2014/69/oj"),
        ("32011L0042", "dir_impl/2011/42/oj"),
        ("32017R0654", "reg_del/2017/654/oj"),
        ("32019R0893", "reg_impl/2019/893/oj"),
        ("32016D1040", "dec_impl/2016/1040/oj"),
        ("32008F0919", "dec_framw/2008/919/oj"),
        ("32010D0089", "dec/2010/89(1)/oj"),  # two decisions shared the number
        ("32026D01793", "C/2026/1793/oj"),
    ],
)
def test_eli(celex: str, path: str) -> None:
    assert eu.eli_for(celex) == "http://data.europa.eu/eli/" + path


def test_no_eli() -> None:
    assert eu.eli_for("32012D0501(01)") is None
    assert eu.eli_for("62012CJ0131") is None


def test_eurlex_url() -> None:
    assert (
        eu.eurlex_url("32016R0679", "de")
        == "https://eur-lex.europa.eu/legal-content/DE/TXT/?uri=CELEX:32016R0679"
    )
    assert eu.eurlex_url("12016M/TXT").endswith("CELEX:12016M/TXT")
    with pytest.raises(ValueError, match="language"):
        eu.eurlex_url("32016R0679", "xx")
    with pytest.raises(ValueError, match="CELEX"):
        eu.eurlex_url("32016R0679&x=1", "en")


def test_case_by_number() -> None:
    records = eu.cases_by_number("C-131/12")
    judgment = records[0]
    assert (judgment.kind, judgment.celex) == ("judgment", "62012CJ0131")
    assert (judgment.ecli, judgment.date) == ("ECLI:EU:C:2014:317", "2014-05-13")
    assert judgment.name is not None
    assert "Google" in judgment.name
    assert any(r.kind == "ag_opinion" for r in records)
    assert eu.case_url(judgment, "fr").endswith("/FR/TXT/?uri=CELEX:62012CJ0131")


@pytest.mark.parametrize(
    ("written", "celex"),
    [
        ("C\u2011131/12", "62012CJ0131"),
        ("c-131/12 ", "62012CJ0131"),
        ("C-131/2012", "62012CJ0131"),
        ("26/62", "61962CJ0026"),
        ("26-62", "61962CJ0026"),
        ("C-26/62", "61962CJ0026"),
        ("120/78", "61978CJ0120"),
        ("T-201/04", "62004TJ0201"),
        ("C-415/93", "61993CJ0415"),
        ("C-311/18", "62018CJ0311"),
        ("C-402/05 P", "62005CJ0402"),
        ("C-619/18 R", "62018CJ0619"),
        ("Opinion 2/13", "62013CV0002"),
        ("Avis 2/13", "62013CV0002"),
        ("F-20/12", "62012FJ0020"),
    ],
)
def test_ways_to_write_a_number(written: str, celex: str) -> None:
    assert eu.cases_by_number(written)[0].celex == celex


def test_joined_cases_are_found_under_each_number() -> None:
    first, second = eu.cases_by_number("C-293/12")[0], eu.cases_by_number("C-594/12")[0]
    assert first is second
    assert first.number == "C-293/12"
    assert first.joined == ("C-594/12",)


@pytest.mark.parametrize(
    "text", ["", "131/12", "C-9999/12", "X-1/99", "C-131/12; DROP", "1" * 100_000, "٣/٦٢"]
)
def test_unknown_numbers(text: str) -> None:
    assert eu.cases_by_number(text) == ()


def test_case_by_ecli() -> None:
    record = eu.case_by_ecli("ECLI:EU:C:2014:317")
    assert record is not None
    assert record.celex == "62012CJ0131"
    assert eu.case_by_ecli("eu:c:2014:317") is record
    assert eu.case_by_ecli("ECLI:EU:C:2014:99999") is None


def test_every_decision_is_well_formed() -> None:
    seen = {r.celex: r for records in eu._cases().by_number.values() for r in records}
    assert len(seen) > 40_000
    for record in seen.values():
        assert record.name is None or (
            record.name == record.name.strip() and "\n" not in record.name
        )
        assert record.date is None or "1953" < record.date[:4] <= eu.snapshot_date()[:4]
    assert sum(r.ecli is not None for r in seen.values()) > 0.99 * len(seen)
    assert sum(r.name is not None for r in seen.values()) > 0.95 * len(seen)


def test_threads() -> None:
    with ThreadPoolExecutor(8) as pool:
        assert set(pool.map(lambda _: eu.cases_by_number("C-131/12")[0].ecli, range(32))) == {
            "ECLI:EU:C:2014:317"
        }


# ------------------------------------------------------------------ eu_names.toml


def test_names_file_shape() -> None:
    acts = tomllib.loads((PACK / "data" / "eu_names.toml").read_text(encoding="utf-8"))["act"]
    assert len(acts) >= 250
    assert len({act["celex"] for act in acts}) == len(acts)
    for act in acts:
        assert set(act) == {"celex", "title", "en", "de", "fr", "es", "pt"}
        assert act["title"]
        assert eu.act_exists(act["celex"]) is (True if act["celex"].startswith("3") else None)


def test_a_name_shared_by_two_acts_is_marked() -> None:
    owners: dict[str, set[str]] = defaultdict(set)
    marks: dict[str, set[bool]] = defaultdict(set)
    for name in eu.act_names():
        assert name.name == name.name.strip()
        owners[name.name.casefold()].add(name.celex)
        marks[name.name.casefold()].add(name.ambiguous)
    assert [n for n, celexes in owners.items() if len(celexes) > 1 and marks[n] != {True}] == []


@pytest.mark.parametrize(
    ("language", "name", "celex", "ambiguous"),
    [
        ("en", "GDPR", "32016R0679", False),
        ("de", "DSGVO", "32016R0679", False),
        ("de", "DS-GVO", "32016R0679", False),
        ("pt", "RGPD", "32016R0679", False),
        ("de", "Rom-I-Verordnung", "32008R0593", False),
        ("de", "Brüssel-Ia-VO", "32012R1215", False),
        ("fr", "Bruxelles I bis", "32012R1215", False),
        ("de", "AEUV", "12016E/TXT", False),
        ("fr", "TFUE", "12016E/TXT", False),
        ("es", "CDFUE", "12016P/TXT", False),
        ("de", "EGV", "12002E/TXT", False),
        ("en", "MAR", "32014R0596", True),
    ],
)
def test_names(language: str, name: str, celex: str, ambiguous: bool) -> None:
    found = [n for n in eu.act_names() if (n.language, n.name) == (language, name)]
    assert [(n.celex, n.ambiguous) for n in found] == [(celex, ambiguous)]
