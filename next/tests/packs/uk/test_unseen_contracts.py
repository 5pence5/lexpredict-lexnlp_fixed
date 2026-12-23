# ruff: noqa: E501
"""Patterns that went wrong on contracts nobody had tuned on. All examples are invented."""

from pathlib import Path

import pytest

from lexnext.packs.uk.tools.build_titles import gaps

from .only import extract

ENGLISH = "This Agreement is governed by the laws of England and Wales. "
SCOTTISH = "This Agreement is governed by the laws of Scotland. "


def ids(text: str) -> dict[str, object]:
    found = {}
    for item in extract(text, locale="en"):
        if item.kind.startswith("citation"):
            found[" ".join(item.text.split())] = item.value.id or item.value.candidates
    return found


def test_land_registry_labels_are_not_title_numbers() -> None:
    text = "LR2. Title number(s)\nLR2.1 Landlord's title number(s)\nTGL12345"
    assert [i.text for i in extract(text, locale="en", kinds=["identifier"])] == ["TGL12345"]


def test_scottish_regulations_of_the_same_name() -> None:
    ours, theirs = "ukleg:ssi/2004/520", "ukleg:uksi/2004/3391"
    name = "Environmental Information Regulations"
    assert ids(f"{SCOTTISH}Under FOISA and the {name}.")[name] == ours
    assert ids(f"{SCOTTISH}Under FOISA and the EIRs.")["EIRs"] == ours
    assert ids(f"{ENGLISH}Under FOIA and the {name}.")[name] == theirs
    assert ids(f"{SCOTTISH}Under the {name}.")[name] == (theirs, ours)


@pytest.mark.parametrize(
    "definition",
    [
        "Act\nthe Electricity Act 1989\n",
        "Act    the Electricity Act 1989\n",
        "Act: the Electricity Act 1989\n",
        '"Act"\nthe Electricity Act 1989;\n',
        "the Electricity Act 1989 (hereinafter referred to as the Act). ",
    ],
)
def test_the_act_is_the_one_defined(definition: str) -> None:
    text = f"{ENGLISH}\n{definition}The Utilities Act 2000 changed it. Sections 60 to 63 of the Act apply."
    assert ids(text)["63 of the Act"] == "ukleg:ukpga/1989/29/section/63"


def test_uk_gdpr_in_the_plural() -> None:
    text = f"{ENGLISH}The UK General Data Protection Regulations apply."
    assert list(ids(text).values()) == ["ukleg:eur/2016/679"]
    assert not ids(f"{ENGLISH}The General Data Protection Regulations apply.")


@pytest.mark.parametrize(
    "words", ["sub-sections (2) to (5) inclusive of", "Sub-Sections (2) to (5) of the said"]
)
def test_subsections_before_their_section(words: str) -> None:
    text = f"The Local Government etc. (Scotland) Act 1994 (the 1994 Act). See {words} Section 59 of the 1994 Act."
    found = [v for k, v in ids(text).items() if "ections (2)" in k or "(5)" in k]
    assert found == [f"ukleg:ukpga/1994/39/section/59/{n}" for n in (2, 5)]


def test_one_name_for_several_acts() -> None:
    both = ("ukleg:ukpga/1993/43", "ukleg:ukpga/2005/14")
    text = '"Railways Acts" means the Railways Act 1993 and the Railways Act 2005. The Railways Acts apply.'
    assert ids(text)["Railways Acts"] == both


def test_three_acts_with_one_name_by_law() -> None:
    text = "An offence under the Prevention of Corruption Acts 1889 to 1916. The 1889 to 1916 Acts apply."
    found = ids(text)
    assert [len(v) for v in found.values()] == [3, 3]


def test_letters_that_fit_two_acts() -> None:
    assert len(ids(f"{ENGLISH}See the EA 1989.")["EA 1989"]) == 2


@pytest.mark.parametrize("name", ["FoI(S)A", "FOI(S)A", "FoISA"])
def test_spellings_of_foisa(name: str) -> None:
    assert ids(f"{SCOTTISH}Comply with {name}.") == {name: "ukleg:asp/2002/13"}


@pytest.mark.parametrize("name", ["FoI(A)", "FoIA", "FOI(A)"])
def test_spellings_of_foia(name: str) -> None:
    assert ids(f"{ENGLISH}Comply with {name}.") == {name: "ukleg:ukpga/2000/36"}


def test_rules_as_they_stood_at_the_date_of_the_document() -> None:
    old, new = f"{ENGLISH}Dated 4 May 2016. ", f"{ENGLISH}Dated 4 May 2026. "
    rules = "the Criminal Procedure Rules"
    assert list(ids(old + rules).values()) == ["ukleg:uksi/2015/1490"]
    assert len(ids(f"{ENGLISH}Dated 4 May 2020. {rules}")["Criminal Procedure Rules"]) == 2
    assert list(ids(new + rules).values()) == ["ukleg:uksi/2025/909"]
    assert list(ids(f"{old}the Listing Rules").values()) == ["ukfca:lr"]
    assert list(ids(f"{new}the Listing Rules").values()) == ["ukfca:uklr"]


def test_incomplete_downloads_are_noticed(tmp_path: Path) -> None:
    head = "ID,TITLE,YEAR,NUMBER,UPDATED\n"
    (tmp_path / "ssi-y1999-0001.csv").write_text(head + "a,b,c,d,e\n" * 300)
    (tmp_path / "ssi-y2001-0001.csv").write_text(head + "a,b,c,d,e\n" * 12)
    found = gaps(tmp_path)
    assert "ssi 2000: missing" in found
    assert any(line.startswith("ssi-y1999: page 1 is full") for line in found)
    assert not any("2001" in line for line in found if line.startswith("ssi"))
