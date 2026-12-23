"""
Regression tests for wrong and missed results that turned up in 1,300 public contracts.
The sentences are invented; only their shape is taken from the contracts.
"""

import time

import pytest
import regex as re

from lexnlp.extract.en import distances
from lexnlp.extract.en.acts import get_act_list
from lexnlp.extract.en.copyright import get_copyright_annotations, get_copyright_list
from lexnlp.extract.en.distances import get_distance_annotations, get_distance_list
from lexnlp.extract.en.ratios import get_ratio_list
from lexnlp.extract.en.regulations import get_regulation_list
from lexnlp.extract.en.trademarks import get_trademark_annotations, get_trademark_list


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("© Example Knowledge Limited 2002", [("©", "2002", "Example Knowledge Limited")]),
        ("©1997 - Example Estate Association. All rights reserved.", [("©", "1997", "Example Estate Association")]),
        ("©Copyright 1997 By Example Estate Association", [("Copyright", "1997", "Example Estate Association")]),
        ("Copyright ©1992 by Example Dealers, Inc.", [("©", "1992", "Example Dealers, Inc")]),
        ("© 2007-2008 Smith & Jones® All Rights Reserved.", [("©", "2007-2008", "Smith & Jones®")]),
        ("Copyright 1987, © 1997 by The Example Institute", [("Copyright", "1987, © 1997", "Example Institute")]),
        ("(c) 2005 Example Holdings Inc. All rights reserved.", [("(c)", "2005", "Example Holdings Inc")]),
        # the word is not a notice
        ("the Copyright Act of 1976 and the Copyright Office", []),
        ("any patent or copyright by the Software", []),
        # the third item of a list is not a notice
        ("(a) Salary. (b) Benefits. (c) Bonus. The Company pays", []),
        ("(a) Salary. (b) Benefits. (c) 2005 Bonus. The Company pays", []),
    ],
)
def test_copyright_notices(text, expected):
    assert get_copyright_list(text) == expected


def test_copyright_position_is_the_notice():
    text = "Page 3 of 5.  © 2002 Example Knowledge Limited.  Confidential"
    (annotation,) = get_copyright_annotations(text)
    assert text[slice(*annotation.coords)] == "© 2002 Example Knowledge Limited"
    assert annotation.year_start == 2002


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("EVEN™ Hotels and LUXA™ Hotels & Resorts, Hotel Blue®.", ["EVEN™", "LUXA™", "Hotel Blue®"]),
        ("the Example Classification Standard (EXCS®) was developed", ["EXCS®"]),
        ("an Event of Default. ISDA®", ["ISDA®"]),
        ("our SmartVest ® System", ["SmartVest ®"]),
        ("the Company's Bank of Example(SM) app and the VantageSM card", ["Bank of Example (SM)", "VantageSM"]),
        ("iPhone® and go!go!™ devices", ["iPhone®", "go!go!™"]),
        ("as required by Section 15(R)(III)", []),
        ("on 2™ September, Loi n® 16", []),
        ("P = 80 % x FBTS x TM/Kcal", []),
    ],
)
def test_trademarks(text, expected):
    assert get_trademark_list(text) == expected
    for annotation in get_trademark_annotations(text):
        written = text[slice(*annotation.coords)]
        assert "".join(written.split()) == "".join(annotation.trademark.split())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("within 500 feet of the Premises", [(500, "foot", "500 feet")]),
        ("a 10-foot easement", [(10, "foot", "10-foot")]),
        ("six (6) feet, three (3) inches", [(6, "foot", "six (6) feet"), (3, "inch", "three (3) inches")]),
        ("1,000 linear feet of pipe", [(1000, "foot", "1,000 linear feet")]),
        ("less than fifty (50) metres from any building", [(50, "meter", "fifty (50) metres")]),
        ("5 nautical miles", [(5, "nautical mile", "5 nautical miles")]),
        ("100 yards or 90 mm", [(100, "yard", "100 yards"), (90, "millimeter", "90 mm")]),
        # areas, volumes and speeds are not distances
        ("100 square feet, 80 cubic meters, 50 ft², 744 km? de superficie", []),
        ("60 miles per hour or 120 km/h", []),
    ],
)
def test_distances(text, expected):
    assert get_distance_list(text, return_sources=True) == expected
    assert [text[slice(*a.coords)].lower() for a in get_distance_annotations(text)] == [e[2] for e in expected]


def test_units_can_be_added(monkeypatch):
    monkeypatch.setitem(distances.DISTANCE_TOKEN_MAP, "furlongs", "furlong")
    pattern = distances.DISTANCE_PTN.replace("(?P<unit>", "(?P<unit>furlongs|")
    monkeypatch.setattr(distances, "DISTANCE_PTN_RE", re.compile(pattern, re.IGNORECASE | re.VERBOSE))
    assert get_distance_list("3 furlongs or 5 miles") == [(3, "furlong"), (5, "mile")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("not less than 2.97:1.00", ["2.97:1.00"]),
        ("greater than 4.00 to 1.00", ["4.00 to 1.00"]),
        ("a two-for-one stock split", ["two-for-one"]),
        ("a 1-for-4 reverse stock split", ["1-for-4"]),
        ("maps at a scale of 1:50,000", ["1:50,000"]),
        ("an exchange ratio of 3 to 2", ["3 to 2"]),
        # ranges, titles, references and docket numbers are not ratios
        ("Months 25 to 36 and [60 to 64 4.0%]", []),
        ("Amendment No. 1 to Third Amended and Restated Loan Agreement", []),
        ("sections one to four", []),
        ("Petroleum Act, Cap. 65:05", []),
        ("No.1:07-cv-00169", []),
        ("ISO 14001:2004", []),
        ("$1.20 for thirty (30) consecutive days after the split", []),
        ("valid for one year", []),
    ],
)
def test_ratios(text, expected):
    assert [ratio[3] for ratio in get_ratio_list(text, return_sources=True)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "under the Example Workers Protection Act of 1974 and the Securities Exchange Act of 1934",
            [("Example Workers Protection Act", "", 1974), ("Securities Exchange Act", "", 1934)],
        ),
        ("Section 409A of the Internal Revenue Code of 1986", [("Internal Revenue Code", "409A", 1986)]),
        ("Internal Revenue Code Section 409A", [("Internal Revenue Code", "409A", None)]),
        ("the Delaware General Corporation Law", [("Delaware General Corporation Law", "", None)]),
        ("THE SECURITIES ACT OF 1933", [("SECURITIES ACT", "", 1933)]),
        ("fiduciary standards under Section 404 of ERISA", [("ERISA", "404", None)]),
        ("the French Social Security Code", [("French Social Security Code", "", None)]),
        ("Section L. 225-197-1 of the French Commercial Code", [("French Commercial Code", "L. 225-197-1", None)]),
        ("registered under the SECURITIES act", [("SECURITIES act", "", None)]),
        # a defined term made of a statute's initials
        ("any ERISA Affiliate", []),
        # neither a deed nor a verb is a statute
        ("as a Voluntary Act and Deed", []),
        ("the Agent may elect to Act on it", []),
    ],
)
def test_acts(text, expected):
    assert [(act["act_name"], act["section"], act["year"]) for act in get_act_list(text)] == [
        (name, section, str(year) if year else "") for name, section, year in expected
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "17 C.F.R. §§ 240.10b-5 and 240.14a-8",
            [
                ("Code of Federal Regulations", "17 CFR §§ 240.10b-5"),
                ("Code of Federal Regulations", "17 CFR §§ 240.14a-8"),
            ],
        ),
        ("Section 362 of Title 11 of the United States Code", [("United States Code", "11 USC § 362")]),
        ("Pub. L. No. 107-204", [("Public Law", "Public Law No. 107-204")]),
        ("Treas. Reg. § 1.409A-1(b)(4)", [("Treasury Regulations", "Treas. Reg. § 1.409A-1(b)(4)")]),
        (
            "Section 1.409A-3(i)(5)(v) of the Treasury Regulations",
            [("Treasury Regulations", "Treas. Reg. § 1.409A-3(i)(5)(v)")],
        ),
        ("Exchange Act Rule 0-11", [("Securities and Exchange Commission", "Rule 0-11")]),
        ("Rule 144A", [("Securities and Exchange Commission", "Rule 144A")]),
        (
            "Rule 12(b)(6) of the Federal Rules of Civil Procedure",
            [("Federal Rules of Civil Procedure", "Rule 12(b)(6)")],
        ),
        ("Regulation (EU) 2016/679", [("European Union", "Regulation (EU) 2016/679")]),
        ("Cal. Civ. Code § 1542", [("Cal. Civ. Code", "Cal. Civ. Code § 1542")]),
        # a rule of the parties' own
        ("Rule 4.2 of the Plan", []),
    ],
)
def test_regulations(text, expected):
    assert get_regulation_list(text) == expected


@pytest.mark.parametrize(
    ("find", "text"),
    [
        (get_act_list, "Ab " * 5000),
        (get_act_list, "Section 1, " * 3000),
        (get_regulation_list, "1, " * 8000),
        (get_regulation_list, "Cal. A " * 3000),
        (get_copyright_list, "© A " * 4000),
        (get_trademark_list, "A " * 20000 + "®"),
        (get_distance_list, "twenty five " * 2000),
        (get_ratio_list, "twenty five " * 2000),
    ],
)
def test_long_repetitive_text_is_fast(find, text):
    # the time must grow with the length of the text, not with its square
    start = time.perf_counter()
    find(text)
    assert time.perf_counter() - start < 10


@pytest.mark.parametrize("space", [" ", "\n", "\t", "\xa0", " \n"])
def test_acts_long_runs_of_space_take_linear_time(space):
    started = time.perf_counter()
    assert get_act_list(space * 20_000) == []
    assert time.perf_counter() - started < 2
