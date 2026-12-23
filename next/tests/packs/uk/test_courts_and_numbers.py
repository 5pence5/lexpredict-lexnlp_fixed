from __future__ import annotations

import pytest

from lexnext import extract
from lexnext.packs.uk.companies import company_types
from lexnext.packs.uk.courts import UKCourts
from lexnext.packs.uk.numbers import UKNumbers
from lexnext.testing import check_extractor, check_hostile, check_scaling


def courts(text: str) -> list[tuple[str, str | None]]:
    return [(e.text, e.value.id) for e in extract(text, locale="en", kinds=["citation.court"])]


def numbers(text: str) -> list[tuple[str, str, bool | None]]:
    return [
        (e.value.scheme, e.value.value, e.value.valid)
        for e in extract(text, locale="en", kinds=["identifier"])
    ]


def test_courts() -> None:
    assert courts("The courts of England and Wales have jurisdiction.") == [
        ("courts of England and Wales", "ukcourts:gb-eaw")
    ]
    assert courts("an appeal to the Outer House")[0][0] == "Outer House"
    assert courts("heard at Inverness Sheriff Court")[0][0] == "Inverness Sheriff Court"


def test_a_shared_name_needs_a_sign_of_the_uk() -> None:
    assert courts("The High Court ruled against the Delaware company.") == []
    assert courts("The High Court of Ireland, unlike one in England, agreed.") == []
    assert len(courts("The High Court has power under section 994 of the Companies Act 2006.")) == 1


def test_a_court_inside_an_act_is_not_a_court() -> None:
    assert courts("the Employment Tribunals Act 1996") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "(registered in England and Wales with number 07416225)",
            ("gb.company", "07416225", None),
        ),
        ("Registered in England & Wales No. 5927461.", ("gb.company", "05927461", None)),
        ("company number SC 002180", ("gb.company", "SC002180", None)),
        ("VAT Reg. No. 731 5520 05", ("gb.vat", "GB731552005", True)),
        ("VAT number GB 123 4567 89", ("gb.vat", "GB123456789", False)),
        ("registered charity number SC049913", ("gb.charity", "SC049913", None)),
        ("IBAN GB29 NWBK 6016 1331 9268 19", ("gb.iban", "GB29NWBK60161331926819", True)),
        ("sort code 20-00-00", ("gb.sort_code", "20-00-00", None)),
        ("London SW1Y 4PD", ("gb.postcode", "SW1Y 4PD", None)),
        ("title number TGL482913", ("gb.title_number", "TGL482913", None)),
    ],
)
def test_one_number(text: str, expected: tuple[str, str, bool | None]) -> None:
    assert numbers(text) == [expected]


def test_a_company_number_says_what_the_entity_is() -> None:
    (only,) = extract("company number OC301234", locale="en", kinds=["identifier"])
    assert only.kind == "identifier.company"
    fields = dict(only.value.fields)
    assert "Limited liability partnership" in fields["entity"]
    assert fields["url"].endswith("/company/OC301234")


@pytest.mark.parametrize(
    "text",
    [
        "Our VAT invoice no. 731552005 is due",
        "Purchase order number 12345678",
        "Telephone 020 7946 0958",
        "Delaware file number 1234567",
    ],
)
def test_other_numbers(text: str) -> None:
    assert numbers(text) == []


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("Acme Ltd.", "private-limited-shares"),
        ("BP p.l.c.", "public-limited"),
        ("Cwmni Da Cyfyngedig", "private-limited-shares"),
        ("Smith & Co LLP", "limited-liability-partnership"),
        ("Helping Hands CIC", "community-interest-company"),
        ("Acme Inc", None),
    ],
)
def test_company_types(name: str, kind: str | None) -> None:
    result = company_types(name)
    assert (result[0].id if result else None) == kind


SAMPLES = [
    "The High Court of Justice, Inverness Sheriff Court and the courts of Scotland. £5",
    "Registered in England No. 5927461. VAT 731 5520 05, IBAN GB29NWBK60161331926819, SW1Y 4PD",
    "",
]


@pytest.mark.parametrize("extractor", [UKCourts(), UKNumbers()])
def test_contract(extractor: UKCourts | UKNumbers) -> None:
    check_extractor(extractor, SAMPLES, "en")
    check_scaling(extractor, SAMPLES[0] + " " + SAMPLES[1] + "\n")
    check_hostile(extractor)
