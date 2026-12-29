# ruff: noqa: E501
"""Which dates say when somebody signed. All texts are invented."""

import pytest

import lexnext

BODY = "The parties agree to share the hall and to keep it clean at all times. " * 40
SIGNED = "Signed: J. Smith\nName: Jo Smith\n"


def signed(text: str, locale: str = "en-GB") -> list[str]:
    result = lexnext.extract(text, locale=locale, kinds={"date.signature"})
    return [" ".join(e.text.split()) for e in result.of_kind("date.signature")]


@pytest.mark.parametrize(
    ("ending", "expected"),
    [
        (f"{SIGNED}Date: 5 May 2030\n", ["5 May 2030"]),
        ("By: /s/ Jo Roe By: /s/ Al Poe Date: 1/26/2020 Date: 1/27/2020", ["1/26/2020", "1/27/2020"]),
        ("/s/ Jo Roe    /s/ Al Poe\nSignature    Signature\n\n7/14/11     7/18/11\n", ["7/14/11", "7/18/11"]),
        ("By: ______________\n\n5 May 2030\nDate\n", ["5 May 2030"]),
        ("Alder Ltd    Birch Ltd\n____________    ____________\n5 May 2030 6 May 2030\n\nDate Date\n", ["5 May 2030", "6 May 2030"]),
        ("AGREED:\nDate:\n\nDate:\n\n9/16/2026\n\n9/17/2026\n\nBy:\n/s/ Jo Roe\n", ["9/16/2026", "9/17/2026"]),
        ("IN WITNESS WHEREOF, the parties have set their hands this 14th day of April 2021.\n", ["14th day of April 2021"]),
        ("Done at St. Alban, in duplicate, this third day of May 2021.\n", ["third day of May 2021"]),
        ("Done at Havana, this twenty ninth day of April 2016, in English.\n", ["twenty ninth day of April 2016"]),
        ("Signed in London on 28 November 2018 and Madrid on 29 November 2018.\n", ["28 November 2018", "29 November 2018"]),
        ("Digitally signed by JO ROE\n\nDate: 2024.12.16 07:14:31 -05'00'\n", ["2024.12.16"]),
        ("Signature\nJo Roe\nDate 25 / 05 / 2023\n", ["25 / 05 / 2023"]),
        ("On the 20th day of December, 2007, before me personally came Jo Roe.\n", ["20th day of December, 2007"]),
        ("Dated: July 25, 1996.\n\nHarbour Commission.\n\nJo Roe,\n\nChair.\n", ["July 25, 1996"]),
        ("Hamburg, 19 November 2012\n\n/s/ Jo Roe   /s/ Al Poe\n", ["19 November 2012"]),
        ("Signed ~this 14/th/ day of\n        --------\nMarch, 1997.\n\nBy: /s/ Jo Roe\n", ["14/th/ day of -------- March, 1997"]),
        ("Jo Roe\n\nMinister for Harbours\n\n14 August 1996\n\nSCHEDULE 1\n", ["14 August 1996"]),
    ],
)  # fmt: skip
def test_dates_of_signatures(ending: str, expected: list[str]) -> None:
    assert signed(f"{BODY}\n\n{ending}") == expected


@pytest.mark.parametrize(
    "ending",
    [
        "IN WITNESS WHEREOF, the parties have executed this Agreement as of 14 April 2021.\n",
        f"{SIGNED}My Commission Expires 1 November 2030\n",
        f"{SIGNED}Expiry Date: 5 May 2030\n",
        "SIGNED for Alder Ltd by its attorney Jo Roe under Power of Attorney dated 7 October 1983 in the presence of\n",
        "By: ____________\nTitle: Chair\nDoc Rev 7/15/98\n",
        "Name: Jo Roe\nTitle: Chair\nDate ____________\n\n7 February 2001\n",
        "NAME J. Roe   A. Poe   B. Coe\nDATE   05/15/17   05/16/17   05/18/17\n",
        "The first payment is due on 5 May 2030.\n",
        "“Agreed Minutes” means the minutes entitled “Agreed Minutes”, signed in Paris on 5 May 2030;\n",
        "By: ____________\nJo Roe, Trustee U/A/T of Jo Roe, Jr.; dated 2/9/67\n",
        f"{SIGNED}Date: ____________\n",
    ],
)
def test_other_dates(ending: str) -> None:
    assert signed(f"{BODY}\n\n{ending}") == []


def test_the_cover_is_no_signature() -> None:
    assert signed(f"Dated 10 June 2009\n\nALDER LTD\n\nand\n\nBIRCH LTD\n\n{BODY}") == []


def test_the_day_can_also_be_the_date_of_the_contract() -> None:
    text = f"{BODY}\n\n{SIGNED}Date: 3 May 2030\n\nSigned: A. Bond\nDate: 5 May 2030\n"
    result = lexnext.extract(text, locale="en-GB", kinds={"date"})
    assert [(e.kind, e.text) for e in result.of_kind("date")] == [
        ("date.signature", "3 May 2030"),
        ("date.agreement", "5 May 2030"),
        ("date.signature", "5 May 2030"),
    ]


@pytest.mark.parametrize("filler", ["_", "-", " ", "\n", "_ ", "-\n", "A ", "Date: ", "[", "St. "])
def test_long_runs_take_little_time(filler: str) -> None:
    from tests.clock import least_seconds

    text = f"{SIGNED}{filler * 3000}5 May 2030{filler * 3000}5 May 2030{filler * 200}"
    assert least_seconds(lambda: signed(text)) < 2


@pytest.mark.parametrize(
    ("opening", "expected"),
    [
        ("5 May 2030\n\nMs Jo Roe\n1 Mill Lane\nAlder\n\nDear Ms Roe:\n\n", ["5 May 2030"]),
        ("5 May 2030\n\nAlder Ltd\n\nLadies and Gentlemen:\n\n", ["5 May 2030"]),
        ("This Lease (this “Lease”) is executed by Alder Ltd and Birch Ltd on 5 May 2030.\n\n", ["5 May 2030"]),
        ("HALL LEASE\n\n5 May 2030\n\n", []),
        ("This Lease is made as of 5 May 2030 between Alder Ltd and Birch Ltd.\n\n", []),
    ],
)  # fmt: skip
def test_first_pages(opening: str, expected: list[str]) -> None:
    assert signed(opening + BODY) == expected


def people(ending: str) -> list[object]:
    text = f"{BODY}\n\n{ending}"
    result = lexnext.extract(text, locale="en-GB", kinds={"date.signature"})
    found = result.of_kind("date.signature")
    for item in found:
        for part in item.parts:
            assert " ".join(text[part.start : part.end].split()) == dict(item.attributes)["signer"]
    return [dict(item.attributes).get("signer") for item in found]


@pytest.mark.parametrize(
    ("ending", "expected"),
    [
        ("Name: Jo Roe\nTitle: Chair\nDate: 5 May 2030\n\nName: Al Poe\nDate: 6 May 2030\n", ["Jo Roe", "Al Poe"]),
        ("By: /s/ Jo Roe By: /s/ Al Poe Date: 1/26/2020 Date: 1/27/2020", ["Jo Roe", "Al Poe"]),
        ("/s/ Jo Roe /s/ Al Poe Name: Jo Roe Name: Al Poe Date: 1/26/2020 Date: 1/27/2020", ["Jo Roe", "Al Poe"]),
        ("Date: 5 May 2030\n/s/ Jo Roe\n\nDate: 6 May 2030\n/s/ Al Poe\n", ["Jo Roe", "Al Poe"]),
        ("Digitally signed by JO ROE\nDate: 2024.12.16 07:14:31\n", ["JO ROE"]),
        # Nobody is named where the page leaves a doubt
        ("Name: Jo Roe\nName: Al Poe\nDate: 5 May 2030\n", [None]),
        ("/s/ Jo Roe\nName: Al Poe\nDate: 5 May 2030\n", [None]),
        ("Signature: ____________\nDate: 5 May 2030\n", [None]),
        ("IN WITNESS WHEREOF, the parties signed this 5th day of May 2030.\nName: Jo Roe\n", [None]),
    ],
)  # fmt: skip
def test_who_signed(ending: str, expected: list[object]) -> None:
    assert people(ending) == expected
