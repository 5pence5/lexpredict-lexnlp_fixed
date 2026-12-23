# ruff: noqa: E501
"""Tests for court rules, Practice Directions and the rule books of regulators."""

from __future__ import annotations

import time

import pytest

from .only import extract


def ids(text: str) -> list[str | None]:
    found = extract(text, locale="en", kinds=["citation.rule"])
    return [item.value.id or item.value.status for item in found]


CPR = "ukleg:uksi/1998/3132"
RSC = "ukleg:uksi/1965/1776"

CASES = [
    ("CPR 3.4(2)(a), 3.9 and 24.2", [f"{CPR}/rule/3.4/2/a", f"{CPR}/rule/3.9", f"{CPR}/rule/24.2"]),
    ("under CPR r. 31.16(3)", [f"{CPR}/rule/31.16/3"]),
    ("a CPR Part 36 offer", [f"{CPR}/part/36"]),
    ("RSC Ord. 14, r. 4 was the old rule", [f"{RSC}/order/14/rule/4"]),
    (
        "Order 14, rule 1 of the Rules of the Court of Judicature (Northern Ireland) 1980. "
        "See Order 18 Rule 19(1)(a).",
        ["ukleg:nisr/1980/346/order/14/rule/1", "ukleg:nisr/1980/346/order/18/rule/19/1/a"],
    ),
    ("RCS r. 58.4", ["ukleg:uksi/1994/1443/rule/58.4"]),
    ("in terms of OCR 33.7(1)(h)", ["ukleg:uksi/1993/1956/rule/33.7/1/h"]),
    ("CrimPR 21.6(1)", ["ukleg:uksi/2025/909/rule/21.6/1"]),
    (
        "the Criminal Procedure Rules 2020 apply: CrimPR 21.6(1)",
        ["ukleg:uksi/2020/759", "ukleg:uksi/2020/759/rule/21.6/1"],
    ),
    (
        "rule 15(2A) of the Tribunal Procedure (Upper Tribunal) Rules 2008; see also rule 34.",
        ["ukleg:uksi/2008/2698/rule/15/2A", "ukleg:uksi/2008/2698/rule/34"],
    ),
    # Practice Directions
    (
        "the CPR, r. 1.1, and paragraph 7.4 of Practice Direction 16",
        [f"{CPR}/rule/1.1", "ukpd:cpr/16#paragraph_7.4"],
    ),
    ("CPR PD 51U, para 6.4", ["ukpd:cpr/51u#paragraph_6.4"]),
    (
        "FPR PD12J, in particular paragraphs 16 to 20",
        ["ukpd:fpr/12j", "ukpd:fpr/12j#paragraph_16", "ukpd:fpr/12j#paragraph_20"],
    ),
    ("In the Family Court. PD 27A applies.", ["ukpd:fpr/27a"]),
    (
        "the Pre-Action Protocol for Personal Injury Claims requires",
        ["ukpd:protocol/personal-injury-claims"],
    ),
    ("the Practice Direction on Pre-Action Conduct", ["ukpd:cpr/pre-action-conduct"]),
    # Regulators
    ("the FCA rules at COBS 4.2.1R(1) and 4.2.4G", ["ukfca:cobs/4.2.1/1", "ukfca:cobs/4.2.4"]),
    ("the FCA: SYSC 8, chapter 1 of DISP", ["ukfca:sysc/8", "ukfca:disp/1"]),
    ("MCOB 13.3.2AR(6)", ["ukfca:mcob/13.3.2A/6"]),
    (
        "the FCA alleges breach of Principles 6 and 9",
        ["ukfca:prin/2.1.1/principle-6", "ukfca:prin/2.1.1/principle-9"],
    ),
    ("the PRA: Outsourcing Part, rule 2.1", ["ukpra:outsourcing/2.1"]),
    (
        'the City Code on Takeovers and Mergers (the "Code"). Rule 2.6(a) of the Code. Rule 2.8 applies.',
        ["uktakeover:code", "uktakeover:2.6/a", "uktakeover:2.8"],
    ),
    # Not rules
    ("Drawing CPR-31 rev B. Part 36 (flange) is on back order. Rule 5 on the wall chart.", []),
    ("LR 9.2 and FIT 2 and MAR 1.4 in the parts list", []),
    ("Fed. R. Civ. P. 12(b)(6) and Rule 10b-5", []),
    ("Rule 2.7 of the Code of Conduct", []),
    ("PD 2510 and PD 12 are paint colours", []),
    ("our CPR training covers chapter 3", []),
]


@pytest.mark.parametrize(("text", "expected"), CASES)
def test_rules(text: str, expected: list[str]) -> None:
    assert ids(text) == expected


def test_handbook_link_and_status() -> None:
    (rule,) = extract("COBS 9A.2.1R", locale="en", kinds=["citation.rule"])
    assert rule.value.url == "https://handbook.fca.org.uk/handbook/cobs9a/cobs9as2"
    assert dict(rule.value.fields) == {"status": "R"}


@pytest.mark.parametrize(
    "piece",
    [
        "COBS 4.2.1R, ",
        "PD 7A para 1, ",
        "Rule 2.7 of the ",
        "Takeover Code ",
        "CPR 3.4, ",
        "| 1 | ",
    ],
)
def test_repeats_stay_fast(piece: str) -> None:
    start = time.perf_counter()
    extract(piece * 5000, locale="en")
    assert time.perf_counter() - start < 10
