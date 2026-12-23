# ruff: noqa: E501
"""Validate and normalise United Kingdom identifiers.

Every public function takes one raw candidate string and returns ``None`` when the shape is wrong, or
``(normalised, valid)``. ``valid`` is ``True`` or ``False`` for a scheme whose check digit can be computed from a
citable description, and ``None`` when there is no check digit or its algorithm is not published. ``True`` means the
characters are consistent with each other. It never means that the number was issued.

The functions are pure. They do not search text, open files or use the network. Spaces (including non-breaking
spaces), hyphens and dashes are ignored where people commonly write them, and letters may be in either case.
"""

import re
from calendar import monthrange

type Result = tuple[str, bool | None] | None

__all__ = [
    "accounts_office_reference",
    "bank_account_number",
    "charity_number_england_wales",
    "charity_number_northern_ireland",
    "charity_number_scotland",
    "chi_number",
    "company_number",
    "driving_licence_number",
    "duns_number",
    "eori_number",
    "fca_firm_reference_number",
    "hc_number",
    "iban",
    "ico_registration_number",
    "isin",
    "land_registry_title_number",
    "lei",
    "national_insurance_number",
    "nhs_number",
    "patent_number",
    "paye_reference",
    "postcode",
    "scottish_title_number",
    "sedol",
    "sic_code",
    "sort_code",
    "sra_number",
    "trade_mark_number",
    "unique_pupil_number",
    "unique_taxpayer_reference",
    "uprn",
    "vat_number",
]

_SEPARATORS = re.compile(r"[\s\u2010-\u2015\u2212-]+")

# Keep in step with data/company_prefixes.json (a test compares them). Sources are listed in that file's notes and in
# https://assets.publishing.service.gov.uk/media/5d08c0f340f0b6094a379078/uniformResourceIdentifiersCustomerGuide.pdf
_COMPANY_PREFIXES = frozenset(
    {
        "AC",
        "BR",
        "CE",
        "CS",
        "EN",
        "ES",
        "FC",
        "FE",
        "GE",
        "GN",
        "GS",
        "IC",
        "IP",
        "LP",
        "NA",
        "NC",
        "NF",
        "NI",
        "NL",
        "NO",
        "NP",
        "NR",
        "NV",
        "NZ",
        "OC",
        "OE",
        "PC",
        "R0",
        "RC",
        "RS",
        "SA",
        "SC",
        "SE",
        "SF",
        "SG",
        "SI",
        "SL",
        "SO",
        "SP",
        "SR",
        "SZ",
        "ZC",
    }
)
# Prefixes seen on the register with trailing letters: https://chguide.co.uk/general/company-number
_COMPANY_SUFFIXED = frozenset({"IP", "NI", "NO", "NP", "OC", "RS", "SL", "SO", "SP"})


def _compact(raw: str) -> str:
    """Drop spaces and dashes and upper-case, or return an empty string if anything non-ASCII is left."""
    text = _SEPARATORS.sub("", raw)
    return text.upper() if text.isascii() else ""


def _digits(raw: str, low: int, high: int) -> str | None:
    """Return the compacted value if it is ``low`` to ``high`` ASCII digits and not all zeros."""
    text = _compact(raw)
    return text if re.fullmatch(rf"[0-9]{{{low},{high}}}", text) and text.strip("0") else None


def _weighted(digits: str, weights: range | tuple[int, ...]) -> int:
    return sum(int(digit) * weight for digit, weight in zip(digits, weights, strict=True))


def _letters_to_numbers(text: str) -> str:
    """Replace A to Z with 10 to 35, as ISO 6166, ISO 13616 and ISO 17442 all do."""
    return "".join(str(int(char, 36)) for char in text)


def _luhn(digits: str) -> bool:
    """Apply the Luhn (modulus 10, double-add-double) test to a number that includes its check digit."""
    # Source: https://en.wikipedia.org/wiki/Luhn_algorithm (describes ISO/IEC 7812-1, Annex B).
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char) * (1 + index % 2)
        total += value - 9 if value > 9 else value
    return total % 10 == 0


def _mod11_ten_digits(digits: str) -> bool:
    """Apply the modulus 11 test that NHS, H&C and (historically) CHI numbers share."""
    # Source: https://v3.datadictionary.nhs.uk/data_dictionary/attributes/n/nhs/nhs_number_de.asp@shownav=0.html
    # Weights 10 to 2; 11 minus the remainder is the check digit; 11 becomes 0; 10 means the number is not used.
    return (11 - _weighted(digits[:9], range(10, 1, -1)) % 11) % 11 == int(digits[9])


def _day_exists(day: int, month: int) -> bool:
    """Say whether a day and month can occur in some year (29 February can)."""
    return 1 <= month <= 12 and 1 <= day <= monthrange(2000, month)[1]


def company_number(raw: str) -> Result:
    """Normalise a UK company registration number to its full eight characters, for example ``SC 1234``.

    Accepts one to eight digits (England and Wales), a known two-character prefix and up to six digits, and the
    letter-suffixed numbers of mutual societies. There is no check digit.
    """
    # Format (eight characters, zero padded, upper case, stated by Companies House staff):
    # https://forum.companieshouse.gov.uk/t/company-registrationnumber-format/1883
    text = _compact(raw)
    if re.fullmatch(r"[0-9]{1,8}", text):
        return (text.zfill(8), None) if text.strip("0") else None
    # An old Northern Ireland number is R0 and six digits, and is often quoted without its zeros.
    if match := re.fullmatch(r"R([0-9]{1,7})", text):
        number = match[1].zfill(7)
        return ("R" + number, None) if number[0] == "0" and number.strip("0") else None
    if match := re.fullmatch(r"([A-Z]{2})([0-9]{1,6})", text):
        prefix, number = match.groups()
        return (
            (prefix + number.zfill(6), None)
            if prefix in _COMPANY_PREFIXES and number.strip("0")
            else None
        )
    # Letter suffixes only occur in numbers that already fill all eight characters.
    if match := re.fullmatch(r"([A-Z]{2})[0-9]{3,5}[A-Z]{1,3}", text):
        return (text, None) if len(text) == 8 and match[1] in _COMPANY_SUFFIXED else None
    return (text, None) if re.fullmatch(r"[0-9]{7}[CR]", text) else None


def vat_number(raw: str) -> Result:
    """Check a UK VAT registration number and return it with its ``GB`` or ``XI`` prefix.

    Accepts nine digits, twelve digits (the last three name a branch), and ``GD`` or ``HA`` with three digits. A number
    without a country prefix is given ``GB``. ``valid`` is ``None`` for ``GD`` and ``HA`` numbers, which have no check
    digits, and for the 888 8 government series, whose check method HMRC does not state.
    """
    match = re.fullmatch(r"(GB|XI)?((?:GD|HA)[0-9]{3}|[0-9]{9}(?:[0-9]{3})?)", _compact(raw))
    if not match:
        return None
    body = match[2]
    normalised = (match[1] or "GB") + body
    # GD numbers and the nine-digit 888 8 series:
    # https://www.gov.uk/hmrc-internal-manuals/vat-government-and-public-bodies/vatgpb9400
    if body[0] in "GH" or body.startswith("8888"):
        return normalised, None
    if not body[:9].strip("0"):
        return normalised, False
    # Modulus 97, weights 8 to 2, last two digits are the check:
    # https://www.taxationweb.co.uk/tax-articles/vat-a-excise-duties/vat-points-of-practice.html
    # Newer numbers add 55 before dividing: https://freevatcalculator.co.uk/uk-vat-number-checker/
    total = _weighted(body[:7], range(8, 1, -1)) + int(body[7:9])
    return normalised, total % 97 == 0 or (total + 55) % 97 == 0


def unique_taxpayer_reference(raw: str) -> Result:
    """Check a ten-digit Unique Taxpayer Reference, dropping the ``K`` that Self Assessment payments add.

    ``valid`` is ``None`` when the remainder is 0 or 1, because published descriptions disagree about those cases.
    """
    # The K suffix: https://www.gov.uk/pay-self-assessment-tax-bill/bank-details
    text = _digits(_compact(raw).removesuffix("K"), 10, 10)
    if text is None:
        return None
    # Modulus 11, first digit is the check, worked example 3282497350:
    # https://help.sbc.sage.com/en-gb/control-centre-dt/D/CCentreUnique_Taxpayer_Reference.html
    remainder = _weighted(text[1:], (6, 7, 8, 9, 10, 5, 4, 3, 2)) % 11
    return text, None if remainder < 2 else 11 - remainder == int(text[0])


def national_insurance_number(raw: str) -> Result:
    """Check the shape and prefix of a National Insurance number. There is no check digit."""
    # Prefix and suffix rules:
    # https://www.gov.uk/hmrc-internal-manuals/national-insurance-manual/nim39110
    text = _compact(raw)
    if not re.fullmatch(r"[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z][0-9]{6}[A-D]", text):
        return None
    return None if text[:2] in {"BG", "GB", "KN", "NK", "NT", "TN", "ZZ"} else (text, None)


def paye_reference(raw: str) -> Result:
    """Normalise an employer PAYE reference such as ``123/A246``. There is no published check digit."""
    # Office number 001 to 999 and a reference of at most ten characters (validation rules 1 and 2):
    # https://assets.publishing.service.gov.uk/media/5a7595b0ed915d506ee7ff3c/MIG_for_RTI_NVREQ_Version_1_v4.2.pdf
    match = re.fullmatch(r"([0-9]{3})/([A-Z0-9]{1,10})", _compact(raw))
    return (match[0], None) if match and match[1] != "000" else None


def accounts_office_reference(raw: str) -> Result:
    """Normalise a 13-character Accounts Office reference such as ``123PA00045678``.

    The fifth character is a check letter, but its algorithm is not published, so ``valid`` is ``None``.
    """
    # Format (validation rule 3):
    # https://assets.publishing.service.gov.uk/media/5a7595b0ed915d506ee7ff3c/MIG_for_RTI_NVREQ_Version_1_v4.2.pdf
    text = _compact(raw)
    return (
        (text, None)
        if re.fullmatch(r"[0-9]{3}P[A-Z][0-9]{7}[0-9X]", text) and text[:3] != "000"
        else None
    )


def nhs_number(raw: str) -> Result:
    """Check a ten-digit NHS number (England, Wales and the Isle of Man)."""
    text = _digits(raw, 10, 10)
    return (text, _mod11_ten_digits(text)) if text else None


def chi_number(raw: str) -> Result:
    """Check a Scottish Community Health Index number, whose first six digits are a date of birth (DDMMYY)."""
    text = _digits(raw, 10, 10)
    if text is None or not _day_exists(int(text[:2]), int(text[2:4])):
        return None
    # Modulus 11, or modulus 10 (Luhn) for some numbers issued from August 2026:
    # https://code.publichealthscotland.scot/phsmethods/articles/chi-operations.html
    return text, _mod11_ten_digits(text) or _luhn(text)


def hc_number(raw: str) -> Result:
    """Check a Northern Ireland Health and Care number, which starts with 32 to 39."""
    # Range: https://closer.ac.uk/wp-content/uploads/2026/01/CLOSER-resource-NHS-Numbers-and-their-management-systems.pdf
    # Same modulus 11 as the NHS number: https://www.datadictionary.wales.nhs.uk/worddocuments/nhsnumber.htm
    text = _digits(raw, 10, 10)
    return (text, _mod11_ten_digits(text)) if text and "32" <= text[:2] <= "39" else None


def charity_number_england_wales(raw: str) -> Result:
    """Normalise a six or seven digit charity number, keeping a linked-charity suffix such as ``-1``."""
    # Examples of both lengths:
    # https://www.gov.uk/government/publications/register-of-merged-charities/mergers-registered-during-2021
    match = re.fullmatch(r"([1-9][0-9]{5,6})(?:[-/]([0-9]{1,3}))?", raw.strip())
    if not match:
        return None
    return match[1] + (f"-{int(match[2])}" if match[2] and int(match[2]) else ""), None


def charity_number_scotland(raw: str) -> Result:
    """Normalise a Scottish charity number (``SC0`` and five digits). It can look like a Scottish company number."""
    # Examples: https://gist.github.com/drkane/22d62e07346084fafdcc7d9f5e1cd661
    text = _compact(raw)
    return (text, None) if re.fullmatch(r"SC0[0-9]{5}", text) and text[2:].strip("0") else None


def charity_number_northern_ireland(raw: str) -> Result:
    """Normalise a Northern Ireland charity number to ``NIC`` and six digits. The ``NIC`` must be present."""
    # Example: https://findthatcharity.uk/charity/NIC100012
    text = _compact(raw)
    return (text, None) if re.fullmatch(r"NIC1[0-9]{5}", text) else None


def fca_firm_reference_number(raw: str) -> Result:
    """Normalise a six or seven digit Financial Services Register firm reference number."""
    # https://www.fca.org.uk/news/news-stories/changes-fca-firm-reference-numbers-frns-and-product-reference-numbers-prns
    text = _digits(raw, 6, 7)
    return (text, None) if text else None


def ico_registration_number(raw: str) -> Result:
    """Normalise a data protection register reference: ``Z`` and seven digits, or ``ZA``, ``ZB``... and six."""
    # Examples: https://ico.org.uk/ESDWebPages/Entry/Z9517374 and https://ico.org.uk/ESDWebPages/Entry/ZA570518
    text = _compact(raw)
    return (text, None) if re.fullmatch(r"Z[A-Z0-9][0-9]{6}", text) else None


def sic_code(raw: str) -> Result:
    """Normalise a five-digit UK SIC 2007 code, also accepting the ``62.01/2`` style.

    The division must exist, but the full code is not looked up. There is no check digit.
    """
    # Codes and divisions: https://resources.companieshouse.gov.uk/sic/
    match = re.fullmatch(r"([0-9]{2})(?:([0-9]{3})|\.([0-9]{2})/([0-9]))", raw.strip())
    if not match or match[1] in {
        "00",
        "04",
        "34",
        "40",
        "44",
        "48",
        "54",
        "57",
        "67",
        "76",
        "83",
        "89",
    }:
        return None
    return "".join(part for part in match.groups() if part), None


def sedol(raw: str) -> Result:
    """Check a seven-character SEDOL: all digits (issued before 2004) or a consonant first."""
    text = _compact(raw)
    if (
        not re.fullmatch(r"(?:[0-9]{6}|[B-DF-HJ-NP-TV-Z][0-9B-DF-HJ-NP-TV-Z]{5})[0-9]", text)
        or text == "0000000"
    ):
        return None
    # Sections 8.2 and 8.3 (weights 1, 3, 1, 7, 3, 9, 1; sum must be a multiple of ten):
    # https://www.lseg.com/content/dam/lseg/en_us/documents/sedol/sedol-masterfile-service-and-technical-guide-v8.8.pdf
    values = (int(char, 36) for char in text)
    return text, sum(
        value * weight for value, weight in zip(values, (1, 3, 1, 7, 3, 9, 1), strict=True)
    ) % 10 == 0


def isin(raw: str) -> Result:
    """Check a twelve-character ISIN with the ``GB`` country code."""
    text = _compact(raw)
    if not re.fullmatch(r"GB[A-Z0-9]{9}[0-9]", text):
        return None
    # Modulus 10 double-add-double over letters expanded to 10 to 35:
    # https://commons.apache.org/validator/apidocs/org/apache/commons/validator/routines/checkdigit/ISINCheckDigit.html
    return text, _luhn(_letters_to_numbers(text))


def lei(raw: str) -> Result:
    """Check a twenty-character Legal Entity Identifier. LEIs are global, so this is not limited to UK entities."""
    text = _compact(raw)
    if not re.fullmatch(r"[A-Z0-9]{18}[0-9]{2}", text) or not text.strip("0"):
        return None
    # ISO 17442 clause 5.2 (ISO/IEC 7064 MOD 97-10; remainder 1 is valid):
    # https://cdn.standards.iteh.ai/samples/59771/b4526b6c9dc04897b014c659ed70ad27/ISO-17442-2012.pdf
    # MOD 97-10 only generates 02 to 98, so 00, 01 and 99 are aliases that are never issued: https://docs.rs/lei
    return text, "02" <= text[18:] <= "98" and int(_letters_to_numbers(text)) % 97 == 1


def iban(raw: str) -> Result:
    """Check a UK IBAN: ``GB``, two check digits, four bank letters, sort code and account number (22 characters)."""
    text = _compact(raw)
    if not re.fullmatch(r"GB[0-9]{2}[A-Z]{4}[0-9]{14}", text):
        return None
    # Structure and MOD 97: https://www.iban.com/country/united-kingdom
    # Move the first four characters to the end, expand letters, remainder must be 1: https://rosettacode.org/wiki/IBAN
    return text, "02" <= text[2:4] <= "98" and int(
        _letters_to_numbers(text[4:] + text[:4])
    ) % 97 == 1


def sort_code(raw: str) -> Result:
    """Normalise a bank sort code to ``NN-NN-NN``. It has no check digit of its own."""
    text = _digits(raw, 6, 6)
    return (f"{text[:2]}-{text[2:4]}-{text[4:]}", None) if text else None


def bank_account_number(raw: str) -> Result:
    """Normalise a UK bank account number to eight digits, padding six and seven digit numbers.

    Most banks use a modulus check, but it needs the sort code and Vocalink's licensed table, so ``valid`` is ``None``.
    """
    # Padding of short numbers, and the weight table that would be needed:
    # https://www.vocalink.com/media/irllndih/validating-account-numbers-uk-modulus-checking-v870.pdf
    text = _digits(raw, 6, 8)
    return (text.zfill(8), None) if text else None


def eori_number(raw: str) -> Result:
    """Normalise a ``GB`` or ``XI`` EORI number (twelve digits).

    ``valid`` is ``None``: the first nine digits are a VAT number only when the trader is registered for VAT.
    """
    # https://www.gov.uk/guidance/economic-operators-registration-and-identification-eori/introduction
    text = _compact(raw)
    return (
        (text, None) if re.fullmatch(r"(?:GB|XI)[0-9]{12}", text) and text[2:].strip("0") else None
    )


def uprn(raw: str) -> Result:
    """Normalise a Unique Property Reference Number (up to twelve digits), dropping leading zeros."""
    # https://alphagov.github.io/data-standards-authority/standards/UPRN
    text = _digits(raw, 1, 12)
    return (text.lstrip("0"), None) if text else None


def land_registry_title_number(raw: str) -> Result:
    """Normalise an HM Land Registry title number: up to three letters and one to six digits.

    Some titles have no letters, so a bare number of up to six digits is accepted. The caller needs context for those.
    """
    # At most nine characters:
    # https://landregistry.github.io/bgtechdoc/documents/online_owner_verification/OOV_Interface_Spec.pdf
    # Letters then a serial number that stops at 999999: https://www.whatdotheyknow.com/request/format_of_title_numbers
    text = _compact(raw)
    return (text, None) if re.fullmatch(r"[A-Z]{0,3}[1-9][0-9]{0,5}", text) else None


def scottish_title_number(raw: str) -> Result:
    """Normalise a Land Register of Scotland title number: a three-letter county code and up to six digits."""
    # Example ABN75601:
    # https://assets.publishing.service.gov.uk/media/65844baced3c34000d3bfd58/Annex-C-Field-Classifications-and-Explanations-RoS.pdf
    text = _compact(raw)
    return (text, None) if re.fullmatch(r"[A-Z]{3}[1-9][0-9]{0,5}", text) else None


def sra_number(raw: str) -> Result:
    """Normalise a Solicitors Regulation Authority number (five to seven digits)."""
    # The SRA publishes no format; register entries have these lengths: https://www.sra.org.uk/consumers/register/
    text = _digits(raw, 5, 7)
    return (text, None) if text and text[0] != "0" else None


def driving_licence_number(raw: str) -> Result:
    """Normalise a 16-character Great Britain driver number, dropping a two-digit issue number.

    The surname padding and the encoded date of birth are checked as part of the shape. The last characters are check
    characters, but the DVLA does not publish how they are made, so ``valid`` is ``None``.
    """
    # Layout: https://www.aph.com/community/holidays/characters-driving-licence-number-really-mean/
    # and https://dvcheck.co.uk/guides/driving-licence-number-format (month plus 50 for women)
    text = _compact(raw)
    match = re.fullmatch(
        r"((?=.{5}[0-9])[A-Z]{1,5}9{0,4}[0-9]([0156][0-9])([0-3][0-9])[0-9][A-Z9]{2}[A-Z0-9]{3})(?:[0-9]{2})?",
        text,
    )
    if not match or len(match[1]) != 16:
        return None
    return (match[1], None) if _day_exists(int(match[3]), int(match[2]) % 50) else None


def postcode(raw: str) -> Result:
    """Normalise a UK postcode to upper case with one space. The shape is checked, not whether it is in use."""
    # Formats and inward letters (never C, I, K, M, O or V):
    # https://assets.publishing.service.gov.uk/media/5a815802e5274a2e8ab537ab/ILRSpecification_2016_17_Appendix_C_Mar2016_v1.pdf
    # Second letter never I or Z, and GIR 0AA (UKPostCodeType in the Home Office schema):
    # https://www.gov.uk/government/publications/bulk-data-transfer-for-sponsors-xml-schema
    text = _compact(raw)
    outward = r"[A-Z][0-9]{1,2}|[A-Z][A-HJ-Y][0-9]{1,2}|[A-Z][0-9][A-Z]|[A-Z][A-HJ-Y][0-9][A-Z]"
    if text == "GIR0AA" or re.fullmatch(rf"(?:{outward})[0-9][ABD-HJLNP-UW-Z]{{2}}", text):
        return f"{text[:-3]} {text[-3:]}", None
    return None


def patent_number(raw: str) -> Result:
    """Normalise a GB patent publication (``GB 2452221 A``) or application number (``GB 0900001.9``).

    A publication number needs its ``GB``. The digit after the point is a check digit, but the office describes it as
    internal and does not publish the method, so ``valid`` is ``None``.
    """
    # Application layout: https://www.wipo.int/en/web/standards/surveys/ipo-practices/current-num-sys/gb-001
    # Publication layout and both examples: https://clarivate.com/intellectual-property/download/dwpi-coverage-united-kingdom/
    text = _compact(raw).replace(",", "")
    if match := re.fullmatch(r"(?:GB)?([0-9]{7}\.[0-9])", text):
        return "GB" + match[1], None
    return (text, None) if re.fullmatch(r"GB[1-9][0-9]{6}(?:[A-Z][0-9]?)?", text) else None


def trade_mark_number(raw: str) -> Result:
    """Normalise a UK trade mark number to ``UK`` and eleven characters, padding the short ``UK 3123456`` form."""
    # UK009 (former EU marks): https://www.citma.org.uk/resources/numbering-for-cloned-eu-trade-marks-in-the-uk.html
    # UK008 (international marks, last character may be a letter):
    # https://citma.org.uk/resources/numbering-for-post-brexit-community-designs-and-international-registrations.html
    text = _compact(raw)
    if match := re.fullmatch(r"UK([1-9][0-9]{6}[A-Z]?)", text):
        text = "UK0000" + match[1]
    return (
        (text, None)
        if re.fullmatch(r"UK(?:0000[1-9][0-9]{6}[A-Z]?|00[89][0-9]{7}[0-9A-Z])", text)
        else None
    )


def duns_number(raw: str) -> Result:
    """Normalise a D-U-N-S number to nine digits.

    The old modulus 10 check was dropped in about 2006, so a number that fails it can be genuine and ``valid`` is
    ``None``.
    """
    # https://en.wikipedia.org/wiki/Data_Universal_Numbering_System
    text = _digits(raw, 9, 9)
    return (text, None) if text else None


def unique_pupil_number(raw: str) -> Result:
    """Check a Unique Pupil Number: a check letter and twelve digits, or eleven digits and a letter if temporary."""
    letters = "ABCDEFGHJKLMNPQRTUVWXYZ"
    text = _compact(raw)
    if not re.fullmatch(rf"[{letters}][0-9]{{11}}[0-9{letters}]", text):
        return None
    # Section 6.1 (temporary numbers) and annex A (multiply by character position, modulus 23, letter table):
    # https://assets.publishing.service.gov.uk/media/5cfa739a40f0b663fd865a6a/UPN_Guide_1.2.pdf
    values = [int(char) if char.isdigit() else letters.index(char) for char in text[1:]]
    total = sum(value * position for position, value in enumerate(values, start=2))
    return text, letters[total % 23] == text[0]
