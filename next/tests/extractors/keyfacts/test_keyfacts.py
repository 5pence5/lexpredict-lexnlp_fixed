# SPDX-License-Identifier: MIT
# contracts use curly quotes
"""What the key facts extractor reads from contracts. All of the text is invented."""

from decimal import Decimal
from typing import Any

import pytest

from lexnext import DateValue, DurationValue, Extraction, Registry, extract
from lexnext.core.api import load_plugins
from lexnext.extractors.keyfacts import EndValue, KeyFactsExtractor, LawValue, RenewalValue
from lexnext.testing import check_extractor, check_fragments, check_hostile, check_scaling

CONTRACT = """EXHIBIT 10.4

ALDER SOFTWARE SUPPLY AGREEMENT

This Software Supply Agreement (this "Agreement") is entered into as of March 1, 2020 (the
"Effective Date") between Alder Limited and Birch Inc.

8. TERM

8.1 The initial term of this Agreement shall commence on the Effective Date and continue for a
period of three (3) years, unless sooner terminated under Section 9.

8.2 Thereafter this Agreement shall automatically renew for successive one (1) year periods unless
either party gives written notice of non-renewal at least ninety (90) days before the end of the
then-current term.

12. This Agreement is governed by the laws of the State of New York, without regard to the conflict
of laws rules of Delaware.
"""
KINDS = {
    "contract.title",
    "contract.law",
    "contract.end",
    "contract.renewal",
    "contract.renewal_notice",
}


def years(count: int) -> DurationValue:
    return DurationValue(Decimal(count), "year")


def days(count: int) -> DurationValue:
    return DurationValue(Decimal(count), "day")


def find(text: str, kind: str) -> list[Extraction[Any]]:
    return list(extract(text, locale="en", kinds={kind}).of_kind(kind))


def one(text: str, kind: str) -> Extraction[Any]:
    (only,) = find(text, kind)
    return only


def test_whole_contract() -> None:
    found = {e.kind: e for e in extract(CONTRACT, locale="en", kinds=KINDS)}
    assert found.keys() == KINDS
    assert found["contract.title"].text == "SOFTWARE SUPPLY AGREEMENT"
    assert found["contract.law"].value == LawValue("New York", "US-NY")
    end = found["contract.end"]
    assert end.value == EndValue("date", DateValue(2023, 2, 28), years(3), DateValue(2020, 3, 1))
    assert end.attribute("worked_out") is True
    assert "anniversary" in str(end.attribute("doubt"))
    assert end.text.startswith("The initial term") or end.text.startswith("8.1")
    assert found["contract.renewal"].value == RenewalValue("automatic", years(1), repeats=True)
    notice = found["contract.renewal_notice"]
    assert notice.value == days(90)
    assert notice.attribute("last_day") == "2022-11-30"


@pytest.mark.parametrize(
    ("text", "title"),
    [
        ("MASTER SERVICES AGREEMENT\n\nThis Agreement is made today.", "MASTER SERVICES AGREEMENT"),
        ("Distribution Agreement\n\nThis Agreement is made today.", "Distribution Agreement"),
        ("AMENDMENT NO. 2\n\nThis Amendment is made today.", "AMENDMENT NO. 2"),
        (
            "Alder and Birch met.\n\nThis Joint Venture Agreement (the “JVA”) is made today.",
            "Joint Venture Agreement",
        ),
    ],
)
def test_title(text: str, title: str) -> None:
    assert one(text, "contract.title").text == title


def test_no_title() -> None:
    assert find("The goods are delivered. The agreement is signed later.", "contract.title") == []


@pytest.mark.parametrize(
    ("text", "law"),
    [
        (
            "This Agreement shall be construed in accordance with English law.",
            LawValue("English", "GB-ENG"),
        ),
        ("This Agreement is governed by the laws of [●].", LawValue(None)),
        (
            "This Agreement is governed by the laws of the Republic of Freedonia.",
            LawValue("Freedonia"),
        ),
    ],
)
def test_law(text: str, law: LawValue) -> None:
    assert one(text, "contract.law").value == law


def test_law_of_a_company_is_not_the_contracts() -> None:
    text = "The parties agree that Alder is a corporation organized under the laws of Nevada."
    assert find(text, "contract.law") == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "This Agreement shall remain in force until December 31, 2024.",
            EndValue("date", DateValue(2024, 12, 31)),
        ),
        ("Expiration Date: 31 May 2021", EndValue("date", DateValue(2021, 5, 31))),
        (
            "This Agreement shall continue in effect until terminated by either party.",
            EndValue("open"),
        ),
        (
            "The term of this Agreement shall be five (5) years from the opening of the Site.",
            EndValue("length", length=years(5)),
        ),
        (
            "This Agreement shall commence on May 1, 2020 and end on the second "
            "(2nd) anniversary of that date.",
            EndValue("length", length=years(2)),
        ),
        ("This Agreement shall expire upon completion of the Project.", EndValue("event")),
    ],
)
def test_end(text: str, value: EndValue) -> None:
    assert one(text, "contract.end").value == value


@pytest.mark.parametrize(
    "text",
    [
        "The duties in Section 5 survive for two (2) years after the expiration of this Agreement.",
        "The insurance policy shall remain in force until December 31, 2024.",
        "This Agreement shall terminate if the closing has not taken place by May 1, 2024.",
        "Invoices are payable within thirty (30) days during the term of this Agreement.",
    ],
)
def test_not_the_end(text: str) -> None:
    assert find(text, "contract.end") == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (
            "Alder may, at its option, renew this Agreement for one more term of two (2) years.",
            ("optional", years(2)),
        ),
        (
            "This Agreement may be extended by mutual written agreement of the parties.",
            ("agreed", None),
        ),
        ("The Term may be extended with the unanimous consent of all members.", ("agreed", None)),
        ("This Agreement shall not be renewed.", ("none", None)),
    ],
)
def test_renewal(text: str, value: tuple[str, DurationValue | None]) -> None:
    found = one(text, "contract.renewal").value
    assert isinstance(found, RenewalValue)
    assert (found.how, found.length) == value


def test_other_things_that_renew() -> None:
    text = "Alder shall renew the insurance policy required by this Agreement each year."
    assert find(text, "contract.renewal") == []


def test_notice_to_end_at_any_time_is_not_a_renewal_notice() -> None:
    text = (
        "This Agreement renews automatically for one (1) year terms, but either party may "
        "terminate it for any reason upon thirty (30) days' notice."
    )
    assert find(text, "contract.renewal")
    assert find(text, "contract.renewal_notice") == []


def test_only_what_is_asked_for() -> None:
    assert {e.kind for e in extract(CONTRACT, locale="en", kinds={"contract.law"})} == {
        "contract.law"
    }


def _needs(registry: Registry) -> None:
    load_plugins(registry, skip={"extractors.keyfacts"})
    registry.add_value("keyfacts.law", LawValue)
    registry.add_value("keyfacts.end", EndValue)
    registry.add_value("keyfacts.renewal", RenewalValue)


def test_plugin_rules() -> None:
    check_extractor(KeyFactsExtractor(), [CONTRACT, ""], "en", setup=_needs)
    check_fragments(KeyFactsExtractor(), [CONTRACT], locale="en", setup=_needs, cuts=60)


def test_speed() -> None:
    check_scaling(KeyFactsExtractor(), CONTRACT, locale="en", setup=_needs)
    check_hostile(
        KeyFactsExtractor(),
        locale="en",
        setup=_needs,
        extra=[
            "this agreement ",
            "the initial term ",
            "unless subject to ",
            "renew successive ",
            "the laws of the State of ",
            "AGREEMENT AND ",
            "until the end of the ",
            "effective upon the ",
            "S-K",
        ],
        samples=["This Agreement shall remain in force for one year", "governed by the laws of"],
    )
