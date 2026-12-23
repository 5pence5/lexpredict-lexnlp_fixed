from __future__ import annotations

import pytest

from lexnext import extract
from lexnext.packs.uk.cases import UKCases
from lexnext.testing import check_extractor, check_hostile, check_scaling


def found(text: str) -> list[tuple[str, str | None]]:
    return [(e.text, e.value.work_id) for e in extract(text, locale="en", kinds=["citation.case"])]


@pytest.mark.parametrize(
    ("text", "work"),
    [
        ("[2020] UKSC 5", "ukncn:uksc/2020/5"),
        ("[2019]\nEWCA  Civ\u00a038", "ukncn:ewca/civ/2019/38"),
        ("[2022] EWHC 1244 (Ch)", "ukncn:ewhc/2022/1244"),
        ("[2022] EWHC 1244", "ukncn:ewhc/2022/1244"),
        ("[2026] EWHC 3001 (BP)", "ukncn:ewhc/2026/3001"),
        ("[2015] CSIH 91", "ukncn:csih/2015/91"),
        ("[2025] SAC (Crim) 8", "ukncn:sac/crim/2025/8"),
        ("[2020] SC EDIN 5", "ukncn:sc/edin/2020/5"),
        ("[2016] NICA 39", "ukncn:nica/2016/39"),
        ("[2024] UKUT 12 (AAC)", "ukncn:ukut/aac/2024/12"),
        ("[2024] UKFTT 123 (TC)", "ukncn:ukftt/tc/2024/123"),
        ("[2023] EAT 7", "ukncn:eat/2023/7"),
        ("[1932] AC 562", "ukrep:ac/1932/562"),
        ("[1932] A.C. 562", "ukrep:ac/1932/562"),
        ("[1990] 2 A.C. 605", "ukrep:ac/1990/2/605"),
        ("[2005] 1 W.L.R. 1", "ukrep:wlr/2005/1/1"),
        ("[2001] 1 All ER (Comm) 193", "ukrep:all-er-comm/2001/1/193"),
        ("(1854) 9 Exch 341", "ukrep:exch/9/341"),
        ("(1868) LR 3 HL 330", "ukrep:lr-hl/3/330"),
        ("(1988) 10 Cr.App.R.(S.) 5", "ukrep:cr-app-r-s/1988/10/5"),
        ("1932 SC (HL) 31", "ukrep:sc/1932/hl/31"),
        ("1996 S.L.T. 669", "ukrep:slt/1996/669"),
        ("[1998] 1 Lloyd\u2019s Rep 337", "ukrep:lloyds-rep/1998/1/337"),
    ],
)
def test_one_citation(text: str, work: str) -> None:
    assert found(f"See {text}.") == [(text, work)]


@pytest.mark.parametrize(
    "text",
    [
        "410 U.S. 113 (1973)",
        "[2019] HCA 12",
        "(2019) 12 March 5",
        "[2020] 5 apples 7",
        "in 2006 SC decided 12 cases",
    ],
)
def test_not_a_uk_citation(text: str) -> None:
    assert found(text) == []


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("In Donoghue v Stevenson [1932] AC 562 it was", "Donoghue v Stevenson"),
        ("He relied on Re Duomatic Ltd [1969] 2 Ch 365.", "Re Duomatic Ltd"),
        ("R (on the application of Miller) v The Prime Minister [2019] UKSC 41",
         "R (on the application of Miller) v The Prime Minister"),
        ("The rule was clear. Hadley v Baxendale (1854) 9 Exch 341", "Hadley v Baxendale"),
        ("After S Franses Ltd v Cavendish Hotel (London) Ltd [2018] UKSC 62",
         "S Franses Ltd v Cavendish Hotel (London) Ltd"),
        ("section 29 of the Scotland Act 1998 and AXA General Insurance Ltd v Lord Advocate "
         "[2011] UKSC 46", "AXA General Insurance Ltd v Lord Advocate"),
        ("MWB Ltd v Rock Advertising Ltd [2018] UKSC 24", "MWB Ltd v Rock Advertising Ltd"),
    ],
)  # fmt: skip
def test_case_name(text: str, name: str) -> None:
    (only,) = extract(text, locale="en", kinds=["citation.case"])
    assert only.value.title == name


def test_parallel_citations_share_a_name_and_link() -> None:
    text = "Hadley v Baxendale (1854) 9 Exch 341, 156 ER 145; [1843] All ER Rep 461"
    result = extract(text, locale="en", kinds=["citation.case"])
    assert [e.value.title for e in result] == ["Hadley v Baxendale"] * 3
    assert {(r.kind, r.target_id) for r in result.relations} == {
        ("citation.parallel", result[0].id)
    }
    assert len(result.relations) == 2


@pytest.mark.parametrize(
    ("text", "pinpoint"),
    [
        ("[2020] UKSC 5 at [30]", ("paragraph", "30")),
        ("[2020] UKSC 5, para 30", ("paragraph", "30")),
        ("[2020] UKSC 5 at paras 10-13", ("paragraph", "10")),
        ("[1932] AC 562 at 580", ("page", "580")),
        ("[1932] AC 562, 580.", ("page", "580")),
    ],
)
def test_pinpoint(text: str, pinpoint: tuple[str, str]) -> None:
    (only,) = extract(text, locale="en", kinds=["citation.case"])
    assert only.value.pinpoint == (pinpoint,)


def test_the_next_citation_is_not_a_pinpoint() -> None:
    result = extract("[2018] UKSC 24, [2019] A.C. 119", locale="en", kinds=["citation.case"])
    assert [e.value.pinpoint for e in result] == [(), ()]


def test_link() -> None:
    (only,) = extract("[2022] EWHC 1244 (Ch) at [30]", locale="en", kinds=["citation.case"])
    assert only.value.url == "https://caselaw.nationalarchives.gov.uk/ewhc/ch/2022/1244#para_30"


def test_no_link_when_the_division_is_missing() -> None:
    (only,) = extract("[2022] EWHC 1244", locale="en", kinds=["citation.case"])
    assert only.value.url is None


SAMPLES = [
    "Hadley v Baxendale (1854) 9 Exch 341, 156 ER 145; Smith v Jones [2020] UKSC 5 at [30], [31]",
    "1932 SC (HL) 31, [1932] A.C. 562, 580; (1868) LR 3 HL 330",
    "",
]


def test_contract() -> None:
    check_extractor(UKCases(), SAMPLES, "en")
    check_scaling(UKCases(), SAMPLES[0] + " " + SAMPLES[1] + "\n")
    check_hostile(UKCases())
