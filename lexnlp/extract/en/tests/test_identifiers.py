"""Tests for identifiers and personal data in English text.

All numbers are published examples or made up.
"""

import json
import os
import time

import pytest

from lexnlp.extract.common.annotations.identifier_annotation import IdentifierAnnotation
from lexnlp.extract.common.base_path import lexnlp_test_path
from lexnlp.extract.en.cusip import get_cusip_list
from lexnlp.extract.en.identifiers import (
    get_identifier_annotation_list,
    get_identifier_annotations,
    get_identifier_list,
    redact_identifiers,
)
from lexnlp.extract.en.pii import get_pii_annotation_list, get_pii_list, get_ssn_list, get_us_phone_list


def find(text: str, *args, **kwargs) -> list[tuple[str, str]]:
    found = get_identifier_annotation_list(text, *args, **kwargs)
    assert [text[slice(*a.coords)] for a in found] == [a.text for a in found]
    return [(a.identifier_type, a.value) for a in found]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The SSN of John Q. Smith is 123-45-6789.", ("ssn", "123-45-6789")),
        ("ITIN: 955-52-4321", ("itin", "955-52-4321")),
        ("ITIN: 912 70 1234", ("itin", "912-70-1234")),
        ("Employer Identification No. 123456789", ("ein", "12-3456789")),
        ("Vermont  03-0212345\n(State)  (I.R.S. Employer\nIdentification No.)", ("ein", "03-0212345")),
        ("ABA No. 021000021", ("routing_number", "021000021")),
        ("Bank Account No. 0012 3456 7890", ("bank_account", "001234567890")),
        ("IBAN GB82 WEST 1234\n5698 7654 32", ("iban", "GB82WEST12345698765432")),
        ("SWIFT code: DEUTDEFF500", ("bic", "DEUTDEFF500")),
        ("Visa 4111-1111-1111-1111", ("payment_card", "4111111111111111")),
        ("U.S. Passport No. A12345678", ("passport", "A12345678")),
        ("Date of Birth: 03/04/1962", ("date_of_birth", "1962-03-04")),
        ("DOB: 13/02/1980", ("date_of_birth", "1980-02-13")),
        ("born in Akron on May 3rd, 1971", ("date_of_birth", "1971-05-03")),
        ("to Jane.Roe@Example.com.", ("email", "Jane.Roe@example.com")),
        ("Tel. (212) 555-0134 ext. 45", ("phone", "+12125550134;ext=45")),
        ("SC 29401 843-555-0160 fax", ("phone", "+18435550160")),
        ("Mary Doe (212-555-0134)", ("phone", "+12125550134")),
        ("London +44 (0)20 7946 0958", ("phone", "+442079460958")),
        ("CUSIP G0177J108", ("cusip", "G0177J108")),
        ("CUSIP No. 037833 10 0", ("cusip", "037833100")),
        ("PPN 39298#QT5", ("cusip", "39298#QT5")),
        ("ISIN: US0378331005", ("isin", "US0378331005")),
        ("SEDOL: B0YBKJ7", ("sedol", "B0YBKJ7")),
        ("LEI: HWUP KR0M POU8 FGXB T394", ("lei", "HWUPKR0MPOU8FGXBT394")),
        ("FIGI: BBG000BLNNH6", ("figi", "BBG000BLNNH6")),
        ("U.S. Patent No. 10,123,456 B2", ("us_patent", "US10123456B2")),
        ("Design Patent No. D618,677", ("us_patent", "USD618677")),
        ("Application No. 62/345,678", ("us_patent_application", "62/345678")),
        ("US 2005/0123456 A1", ("us_patent_publication", "US20050123456A1")),
        ("Trademark Serial No. 50000123", ("us_trademark_serial", "50/000123")),
        ("Reg. No. 1,234,567 for the mark ACME", ("us_trademark_registration", "1234567")),
        ("Copyright Reg. No. TXu 1-234-567", ("us_copyright_registration", "TXU001234567")),
        ("SSN: xxx-xx-1234", ("partial_ssn", "***-**-1234")),
        ("SSN ending in 1234", ("partial_ssn", "***-**-1234")),
        ("Account No. ****4321", ("partial_account", "****4321")),
    ],
)
def test_types(text, expected):
    assert find(text) == [expected]


@pytest.mark.parametrize(
    "text",
    [
        "Order No. 401-33-9876",
        "Invoice 401339876",
        "The Company issued 401339876 shares.",
        "CUSIP numbers shall be given for 594918104 Bonds",
        "037833100",
        "The passport requirements of 2008 apply to 123456789.",
        "The SWIFT TRANSFER rules apply.",
        "taken into account 12345 items",
        "Key BBG000BLNNH7 is void",
        "EIN: 1234567890",
        "EIN 401 33 9876",
        "CUSIP 0378 33 105",
        "CUSIP 0378/33100",
        "IBAN is new, 12345",
        "Card No. 12",
        "IBAN GB82-WEST-1234-5698-7654-33",
        "Account code GB82 is new",
        "DOB: 01/02/2999",
        "Publication No. 12345",
        "Patent No. D12345678",
        "Copyright Reg. No. TXu0001234567",
        "xxxx-1234",
        "Rate   CUSIP   Due\n\n\nA   037833100",
        "born from a merger; on March 4, 1962 it closed",
        "DOB: 02/30/1980",
        "compressor Serial No. 88123456",
        "Registration No. 333-123456",
        "European Patent No. 1234567",
        "Philadelphia, PA 19103-1234",
        "213 555 0134 200 14",
        "2001 2002 2003 2004",
        "total of 6,259,615 shares, 12-31-2003, Section 10.12.345, $123,456,789.00",
    ],
)
def test_other_numbers(text):
    assert find(text) == []


@pytest.mark.parametrize(
    ("label", "kind", "wrong"),
    [
        ("CUSIP", "cusip", "037833101"),
        ("ISIN", "isin", "US0378331006"),
        ("ABA", "routing_number", "021000022"),
        ("SEDOL", "sedol", "B0YBKJ8"),
        ("LEI", "lei", "HWUPKR0MPOU8FGXBT395"),
        ("FIGI", "figi", "BBG000B9XRY5"),
        ("IBAN", "iban", "DE89370400440532013001"),
        ("Credit card", "payment_card", "4111111111111112"),
    ],
)
def test_failed_check_digit_needs_a_label(label, kind, wrong):
    (found,) = get_identifier_annotation_list(f"{label}: {wrong}")
    assert (found.identifier_type, found.check, found.confidence) == (kind, "failed", "low")
    assert find(f"part {wrong} is new") == []
    assert find(f"we saw {wrong} there") == []


def test_isin_with_a_wrong_cusip_inside():
    # The ISIN digit is right, the ninth character of the CUSIP is not.
    (found,) = get_identifier_annotation_list("ISIN US0378331013")
    assert (found.check, found.reason) == (
        "failed",
        "labelled 'ISIN'; the check digit of the CUSIP inside does not match",
    )


def test_label_decides_between_nine_digit_types():
    # 122000030 is a routing number, and could be an SSN and an EIN.
    for label, kind in (("SSN", "ssn"), ("EIN", "ein"), ("Routing No.", "routing_number")):
        assert [k for k, _ in find(f"{label}: 122000030")] == [kind]
    (tin,) = get_identifier_annotation_list("SSN or EIN: 123456789")
    assert (tin.identifier_type, tin.confidence) == ("tin", "low")
    assert find("TIN: 12-3456789") == [("ein", "12-3456789")]
    assert find("the number 122000030") == []


def test_itin_groups():
    valid = {*range(50, 66), *range(70, 89), *range(90, 93), *range(94, 100)}
    found = {g for g in range(100) if find(f"it is 900-{g:02d}-1234") == [("itin", f"900-{g:02d}-1234")]}
    assert found == valid


def test_values_that_contradict_their_label():
    def describe(text):
        (found,) = get_identifier_annotation_list(text)
        return found.identifier_type, found.value, found.check, found.confidence

    assert describe("SSN: 912-70-1234") == ("itin", "912-70-1234", "none", "medium")
    assert describe("ABA 500000005") == ("routing_number", "500000005", "passed", "low")
    assert describe("Phone: 200-300-4000") == ("phone", "+12003004000", "none", "low")
    assert describe("Card: 9999 9999 9999 9995") == ("payment_card", "9999999999999995", "passed", "low")


def test_masked_card_without_a_label():
    assert find("paid with xxxx-xxxx-xxxx-1111") == [("partial_account", "****1111")]


def test_unassigned_ssn_is_reported_only_with_a_label():
    (found,) = get_identifier_annotation_list("SSN: 666-12-3456")
    assert (found.check, found.confidence) == ("none", "low")
    assert find("it is 666-12-3456") == []


@pytest.mark.parametrize("dash", ["-", "\u2010", "\u2011", "\u2013", "-\n", "\u2013\n  "])
def test_dashes_and_line_breaks(dash):
    assert find(f"SSN 401{dash}33{dash}9876") == [("ssn", "401-33-9876")]
    assert find(f"paid by 401{dash}33{dash}9876 on") == [("ssn", "401-33-9876")]


def test_lists_and_tables():
    assert find("U.S. Patent Nos. 7,123,456; 7,234,567 and 5,000,000 shares") == [
        ("us_patent", "US7123456"),
        ("us_patent", "US7234567"),
    ]
    text = "Bonds   CUSIP   ISIN\nA   037833100   US0378331005\nB   594918104   100000000"
    assert find(text) == [("cusip", "037833100"), ("isin", "US0378331005"), ("cusip", "594918104")]


def test_two_labels_before_two_values():
    assert find("routing number and account number are 021000021 and 1234567890") == [
        ("routing_number", "021000021"),
        ("bank_account", "1234567890"),
    ]


def test_annotation():
    text = "Notes, CUSIP No. 037833100."
    (ant,) = get_identifier_annotation_list(text)
    assert isinstance(ant, IdentifierAnnotation)
    assert ant.get_cite() == "/en/identifier/cusip/037833100"
    assert ant.to_dictionary()["tags"]["Extracted Entity Check"] == "passed"
    assert get_identifier_list(text) == [
        {
            "location_start": 17,
            "location_end": 26,
            "type": "cusip",
            "text": "037833100",
            "value": "037833100",
            "check": "passed",
            "context": "CUSIP No.",
            "confidence": "high",
            "reason": "labelled 'CUSIP No.', check digit passed",
        }
    ]


def test_filters():
    text = "SSN 401-33-9876, CUSIP 037833101"
    assert find(text, types=["ssn"]) == [("ssn", "401-33-9876")]
    assert find(text, min_confidence="medium") == [("ssn", "401-33-9876")]
    with pytest.raises(ValueError, match="nonsense"):
        find(text, types=["nonsense"])


def test_redaction():
    text = "Jane Roe (SSN 401-33-9876, jane@example.com), CUSIP 037833100"
    redacted, positions = redact_identifiers(text)
    assert redacted == "Jane Roe (SSN [SSN], [EMAIL]), CUSIP 037833100"
    assert [
        (r.identifier_type, text[r.start : r.end], redacted[r.redacted_start : r.redacted_end]) for r in positions
    ] == [
        ("ssn", "401-33-9876", "[SSN]"),
        ("email", "jane@example.com", "[EMAIL]"),
    ]
    assert redact_identifiers(text, types=None)[0].endswith("CUSIP [CUSIP]")
    assert redact_identifiers("") == ("", [])


def test_get_pii_extended():
    text = "SSN 401-33-9876, DOB 03/04/1962, 212-555-0134, a@example.com, EIN 12-3456789"
    assert get_pii_list(text) == [("ssn", "401-33-9876"), ("us_phone", "(212) 555-0134")]
    assert get_pii_list(text, extended=True) == [
        ("ssn", "401-33-9876"),
        ("us_phone", "(212) 555-0134"),
        ("date_of_birth", "1962-03-04"),
        ("email", "a@example.com"),
    ]
    assert get_pii_list(text, return_sources=True, extended=True)[2] == ("date_of_birth", "1962-03-04", "03/04/1962")
    assert [a.record_type for a in get_pii_annotation_list(text, extended=True)] == [
        "ssn",
        "phone",
        "identifier",
        "identifier",
    ]


def test_older_functions():
    assert [c["text"] for c in get_cusip_list("G0177J108 and Y2573F102, not I0177J106 or G0177J109")] == [
        "G0177J108",
        "Y2573F102",
    ]
    assert get_ssn_list("401\u201133\u20119876") == ["401-33-9876"]
    assert get_us_phone_list("Mary Doe (212-555-0134)") == ["(212) 555-0134"]
    assert get_us_phone_list("212\u2011555\u20110134") == ["(212) 555-0134"]


@pytest.mark.parametrize(
    "unit",
    [
        "1",
        "1 ",
        ".",
        "-",
        " ",
        "\n",
        "1-",
        "1.",
        "a.",
        "x",
        "*",
        "(",
        "+1 ",
        "SSN ",
        "SSN,",
        "GB82 ",
        "4111 ",
        "account no. ",
    ]
    + ["CUSIP\t\t", "born in a ", "SSN 123-45-6789, ", "\u2013", "\t"],
)
def test_time_grows_with_length(unit):
    def seconds(length: int) -> float:
        text = (unit * length)[:length]
        times = []
        for _ in range(3):
            start = time.perf_counter()
            get_identifier_annotation_list(text)
            times.append(time.perf_counter() - start)
        return min(times)

    # Eight times the text takes eight times as long, or 64 times if the time is quadratic.
    assert seconds(80_000) < 24 * max(seconds(10_000), 0.002)


def test_probe():
    """
    The probe was written before the extractor. It guards against regressions, and says little about real contracts.
    """
    path = os.path.join(lexnlp_test_path, "lexnlp/extract/en/identifiers/probe.jsonl")
    wrong = []
    with open(path, encoding="utf-8") as probe:
        for line in probe:
            case = json.loads(line)
            found = [
                [a.identifier_type, *a.coords, "failed" if a.check == "failed" else ""]
                for a in get_identifier_annotation_list(case["text"])
            ]
            if found != case["expected"]:
                wrong.append((case["text"], found))
    assert wrong == []


def test_lines_of_contents_and_identity_cards_are_not_codes():
    assert get_identifier_list("INDEMNIFICATION30\n\n36.\n\nMISCELLANEOUS PROVISIONS30\n") == []
    assert get_identifier_list("(PRC ID Card No.: 150103600421102)") == []
    assert get_identifier_list("4111\n1111\n1111\n1111") == []
    assert get_identifier_list("in this lease;\n\n253\n254 1968, No. 15]") == []


def _find(text):
    return [(ant.identifier_type, ant.value) for ant in get_identifier_annotations(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Written like the cases that were missed in real contracts, with invented numbers.
        ("The dial-in number for the call is 212/555-0142, conference ID 1234567.", [("phone", "+12125550142")]),
        ("Principal Amount: $ CUSIP No. 037833100Maturity Date: May 1, 2030", [("cusip", "037833100")]),
        ("(Zip Code) 212-736-5000 (Registrant's Telephone Number)", [("phone", "+12127365000")]),
        ("1-9999 (Commission File Number) 62-1234567 (I.R.S. Employer Identification No.)", [("ein", "62-1234567")]),
        ("ABOVE PERSON (ENTITIES ONLY) Example Ltd. IRS # 981234567", [("ein", "98-1234567")]),
        ("*U.S. Patent No s. 6,123,456; 7,123,457;.8,123,458", ["us_patent"] * 3),
        ("designs claimed in the following patents: D701,234; D701,235", ["us_patent"] * 2),
        ("Swift Code: BOFAUS3N", [("bic", "BOFAUS3N")]),
        ("ABA Number of Bank: 021000021", [("routing_number", "021000021")]),
        ("ABA #:\n21000021\n", [("routing_number", "021000021")]),
        ("ABA: 021000021\nDDA: 123456789012", [("routing_number", "021000021"), ("bank_account", "123456789012")]),
        ("Bank of Examples\nAccount No. : xxxxxxx – x1234", [("partial_account", "****1234")]),
        ("US. Patent Application No. 20060123456", [("us_patent_publication", "US20060123456")]),
        (
            "Trademark Serial No. Registered No.\nACME 9/13/2011 85123456 \n4123456 ACME TOO 9/13/2011 85123457 4123457",
            ["us_trademark_serial", "us_trademark_registration"] * 2,
        ),
        ("U.S. Application No. 77/123,456\n\nSO ACME—Registration No. 3123456", None),
        ("Patent Number\n\nDescription\n\n5,123,456\n\nTool Carousel\n\n09/30/97", [("us_patent", "US5123456")]),
        ("Trademark\nU.S. Reg. No.\nACME\n3,123,456\n4/17/2007", [("us_trademark_registration", "3123456")]),
    ],
)
def test_forms_from_real_contracts(text, expected):
    found = _find(text)
    if expected is None:
        assert [kind for kind, _ in found] == ["us_trademark_serial", "us_trademark_registration"]
    elif isinstance(expected[0], str):
        assert [kind for kind, _ in found] == expected
    else:
        assert found == expected


@pytest.mark.parametrize(
    "text",
    [
        "Account Name: Example Group\nBank of Examples\nAccount Address: 3200 N. Example Road",
        # amounts in a table are not patents, and a table of patents holds no marks
        "Net sales\n5,123,456\n6,123,456",
        "Trademark\nReg. No.\nACME\n\nPatents and applications\n6,123,456\n",
        "Order 85123456 4123456",
    ],
)
def test_similar_numbers_are_left_out(text):
    assert _find(text) == []


def test_rows_of_numbers_take_linear_time():
    started = time.perf_counter()
    list(get_identifier_annotations("85123456 4123456 item\n" * 4000))
    assert time.perf_counter() - started < 10
