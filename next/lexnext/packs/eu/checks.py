# ruff: noqa: E501
"""Check digits of European company, tax, bank and security numbers.

Each function takes the normalised number (capitals, no spaces or punctuation,
with or without its country prefix) and says whether its check digit fits, or
``None`` when that kind of number has none. The data files name them by
function name. ``SOURCES-identifiers.md`` says where each rule is published
and on how many real numbers it was tried.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from typing import Final

_LETTERS: Final = "TRWAGMYFPDXBNJZSQVHLCKE"
_CIF_LETTERS: Final = "JABCDEFGHI"
_IE_LETTERS: Final = "WABCDEFGHIJKLMNOPQRSTUV"
_CYCLE: Final = (1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4)
_CF_ODD: Final = (
    1,
    0,
    5,
    7,
    9,
    13,
    15,
    17,
    19,
    21,
    2,
    4,
    18,
    20,
    11,
    3,
    6,
    8,
    12,
    14,
    16,
    10,
    22,
    25,
    24,
    23,
)

# ISO 13616: what follows the country's two letters and the two check digits. n is a digit, a a capital, c either.
_LAYOUTS: Final = """
AD 8n12c AE 19n AL 8n16c AT 16n AZ 4a20c BA 16n BE 12n BG 4a6n8c BH 4a14c BI 23n BR 23n1a1c BY 4c4n16c CH 5n12c
CR 18n CY 8n16c CZ 20n DE 18n DJ 23n DK 14n DO 4c20n EE 16n EG 25n ES 20n FI 14n FK 2a12n FO 14n FR 10n11c2n
GB 4a14n GE 2a16n GI 4a15c GL 14n GR 7n16c GT 24c HN 4a20n HR 17n HU 24n IE 4a14n IL 19n IQ 4a15n IS 22n
IT 1a10n12c JO 4a4n18c KW 4a22c KZ 3n13c LB 4n20c LC 4a24c LI 5n12c LT 16n LU 3n13c LV 4a13c LY 21n MC 10n11c2n
MD 20c ME 18n MK 3n10c2n MN 16n MR 23n MT 4a5n18c MU 4a19n3a NI 4a20n NL 4a10n NO 11n OM 3n16c PK 4a16c PL 24n
PS 4a21c PT 21n QA 4a21c RO 4a16c RS 18n RU 14n15c SA 2n18c SC 4a20n3a SD 14n SE 20n SI 15n SK 20n SM 1a10n12c
SO 19n ST 21n SV 4a20n TL 19n TN 20n TR 6n16c UA 6n19c VA 18n VG 4a16n XK 16n YE 4a4n18c
"""
_CLASSES: Final = {"n": "[0-9]", "a": "[A-Z]", "c": "[A-Z0-9]"}


def _layout(country: str, parts: str) -> re.Pattern[str]:
    body = re.sub(r"(\d+)([nac])", lambda m: f"{_CLASSES[m[2]]}{{{m[1]}}}", parts)
    return re.compile(f"{country}[0-9]{{2}}{body}")


_IBAN: Final = {c: _layout(c, p) for c, p in re.findall(r"([A-Z]{2}) (\S+)", _LAYOUTS)}

# ISO 3166-1 codes in use, then codes of states that have ended (old ISINs keep them).
_COUNTRIES: Final = frozenset(
    [
        "AD",
        "AE",
        "AF",
        "AG",
        "AI",
        "AL",
        "AM",
        "AO",
        "AQ",
        "AR",
        "AS",
        "AT",
        "AU",
        "AW",
        "AX",
        "AZ",
        "BA",
        "BB",
        "BD",
        "BE",
        "BF",
        "BG",
        "BH",
        "BI",
        "BJ",
        "BL",
        "BM",
        "BN",
        "BO",
        "BQ",
        "BR",
        "BS",
        "BT",
        "BV",
        "BW",
        "BY",
        "BZ",
        "CA",
        "CC",
        "CD",
        "CF",
        "CG",
        "CH",
        "CI",
        "CK",
        "CL",
        "CM",
        "CN",
        "CO",
        "CR",
        "CU",
        "CV",
        "CW",
        "CX",
        "CY",
        "CZ",
        "DE",
        "DJ",
        "DK",
        "DM",
        "DO",
        "DZ",
        "EC",
        "EE",
        "EG",
        "EH",
        "ER",
        "ES",
        "ET",
        "FI",
        "FJ",
        "FK",
        "FM",
        "FO",
        "FR",
        "GA",
        "GB",
        "GD",
        "GE",
        "GF",
        "GG",
        "GH",
        "GI",
        "GL",
        "GM",
        "GN",
        "GP",
        "GQ",
        "GR",
        "GS",
        "GT",
        "GU",
        "GW",
        "GY",
        "HK",
        "HM",
        "HN",
        "HR",
        "HT",
        "HU",
        "ID",
        "IE",
        "IL",
        "IM",
        "IN",
        "IO",
        "IQ",
        "IR",
        "IS",
        "IT",
        "JE",
        "JM",
        "JO",
        "JP",
        "KE",
        "KG",
        "KH",
        "KI",
        "KM",
        "KN",
        "KP",
        "KR",
        "KW",
        "KY",
        "KZ",
        "LA",
        "LB",
        "LC",
        "LI",
        "LK",
        "LR",
        "LS",
        "LT",
        "LU",
        "LV",
        "LY",
        "MA",
        "MC",
        "MD",
        "ME",
        "MF",
        "MG",
        "MH",
        "MK",
        "ML",
        "MM",
        "MN",
        "MO",
        "MP",
        "MQ",
        "MR",
        "MS",
        "MT",
        "MU",
        "MV",
        "MW",
        "MX",
        "MY",
        "MZ",
        "NA",
        "NC",
        "NE",
        "NF",
        "NG",
        "NI",
        "NL",
        "NO",
        "NP",
        "NR",
        "NU",
        "NZ",
        "OM",
        "PA",
        "PE",
        "PF",
        "PG",
        "PH",
        "PK",
        "PL",
        "PM",
        "PN",
        "PR",
        "PS",
        "PT",
        "PW",
        "PY",
        "QA",
        "RE",
        "RO",
        "RS",
        "RU",
        "RW",
        "SA",
        "SB",
        "SC",
        "SD",
        "SE",
        "SG",
        "SH",
        "SI",
        "SJ",
        "SK",
        "SL",
        "SM",
        "SN",
        "SO",
        "SR",
        "SS",
        "ST",
        "SV",
        "SX",
        "SY",
        "SZ",
        "TC",
        "TD",
        "TF",
        "TG",
        "TH",
        "TJ",
        "TK",
        "TL",
        "TM",
        "TN",
        "TO",
        "TR",
        "TT",
        "TV",
        "TW",
        "TZ",
        "UA",
        "UG",
        "UM",
        "US",
        "UY",
        "UZ",
        "VA",
        "VC",
        "VE",
        "VG",
        "VI",
        "VN",
        "VU",
        "WF",
        "WS",
        "XK",
        "YE",
        "YT",
        "ZA",
        "ZM",
        "ZW",
    ]
)
# Prefixes that ISO 6166 numbering agencies use besides countries: Euroclear and Clearstream (XS),
# the European Union (EU), stand-in agencies (XA to XD) and the Derivatives Service Bureau (EZ).
_ISIN_PREFIXES: Final = _COUNTRIES | {
    "AN",
    "CS",
    "SU",
    "YU",
    "XS",
    "EU",
    "XA",
    "XB",
    "XC",
    "XD",
    "EZ",
}


def luhn(value: str) -> bool:
    """Luhn, as used for SIREN and SIRET."""
    total = 0
    for place, char in enumerate(reversed(value)):
        digit = int(char) * (1 + place % 2)
        total += digit - 9 if digit > 9 else digit
    return total % 10 == 0


def siret(value: str) -> bool:
    """SIRET. The post office (La Poste) numbers its branches by digit sum instead."""
    if value.startswith("356000000"):
        return sum(map(int, value)) % 5 == 0 or luhn(value)
    return luhn(value) and luhn(value[:9])


def mod97(value: str) -> bool:
    """ISO 7064 mod 97-10 over letters and digits, as used for LEI."""
    return int("".join(str(int(c, 36)) for c in value)) % 97 == 1


def iban(value: str) -> bool:
    """IBAN: mod 97 with the first four characters moved to the end."""
    return mod97(value[4:] + value[:4])


def isin(value: str) -> bool:
    """ISIN: Luhn over the letters written as two digits."""
    return luhn("".join(str(int(c, 36)) for c in value))


def mod11_10(value: str) -> bool:
    """ISO 7064 mod 11,10, as used for German VAT and tax numbers."""
    digits = [int(c) for c in value if c.isdigit()]
    product = 10
    for digit in digits[:-1]:
        total = (digit + product) % 10 or 10
        product = 2 * total % 11
    return (11 - product) % 10 == digits[-1]


def fr_vat(value: str) -> bool | None:
    """French VAT: two characters in front of the SIREN."""
    key, siren = value[-11:-9], value[-9:]
    if not key.isdigit():
        return None
    return int(key) == (12 + 3 * (int(siren) % 97)) % 97 and luhn(siren)


def es_nif(value: str) -> bool:
    """Spanish DNI, NIE and company NIF (once called CIF)."""
    value = value.removeprefix("ES")
    head, body, last = value[0], value[1:-1], value[-1]
    if head.isdigit():
        return _LETTERS[int(value[:-1]) % 23] == last
    if head in "XYZ":
        return _LETTERS[int(str("XYZ".index(head)) + body) % 23] == last
    if head in "KLM":
        return _LETTERS[int(body) % 23] == last or _cif(head, body, last)
    return _cif(head, body, last)


def _cif(head: str, body: str, last: str) -> bool:
    odd = sum(sum(divmod(2 * int(c), 10)) for c in body[::2])
    control = (10 - (odd + sum(int(c) for c in body[1::2])) % 10) % 10
    if head in "ABEH":
        return last == str(control)
    if head in "KPQSNW":
        return last == _CIF_LETTERS[control]
    return last in (str(control), _CIF_LETTERS[control])


def es_ccc(value: str) -> bool:
    """Spanish account number of 20 digits, as used before IBAN. Digits 9 and 10 check the rest."""

    def digit(part: str) -> str:
        rest = 11 - sum(int(c) * 2**i % 11 for i, c in enumerate(part)) % 11
        return str({11: 0, 10: 1}.get(rest, rest))

    return value[8] == digit("00" + value[:8]) and value[9] == digit(value[10:])


def pt_nif(value: str) -> bool:
    """Portuguese NIF and NIPC."""
    digits = [int(c) for c in value if c.isdigit()]
    rest = sum(d * w for d, w in zip(digits[:8], range(9, 1, -1), strict=True)) % 11
    return digits[8] == (0 if rest < 2 else 11 - rest)


def _digits(value: str) -> list[int]:
    return [int(c) for c in value if "0" <= c <= "9"]


def _weigh(digits: Sequence[int], weights: Iterable[int]) -> int:
    """Sum of digit times weight over the shorter of the two."""
    return sum(d * w for d, w in zip(digits, weights, strict=False))


def _double(digits: Sequence[int], first: Iterable[int], second: Iterable[int]) -> int:
    """Modulus 11 with a second set of weights when the first gives 10."""
    rest = _weigh(digits, first) % 11
    if rest == 10:
        rest = _weigh(digits, second) % 11
    return rest % 10


def iban_country(value: str) -> bool:
    """IBAN: the length and layout its country registered, then mod 97."""
    layout = _IBAN.get(value[:2])
    return bool(layout and layout.fullmatch(value)) and iban(value)


def isin_country(value: str) -> bool:
    """ISIN with a real country or agency prefix."""
    return value[:2] in _ISIN_PREFIXES and isin(value)


def bic(value: str) -> bool | None:
    """BIC has no check digit, but its fifth and sixth letters are a country."""
    return None if value[4:6] in _COUNTRIES else False


def at_uid(value: str) -> bool:
    """Austrian VAT number."""
    digits = _digits(value)
    total = sum(d if i % 2 == 0 else sum(divmod(2 * d, 10)) for i, d in enumerate(digits[:7]))
    return (6 - total) % 10 == digits[7]


def at_fn(value: str) -> bool:
    """Austrian company register number: the letter checks the digits."""
    digits = _digits(value)
    digits = [0] * (6 - len(digits)) + digits
    return "ABDFGHIKMPSTVWXYZ"[_weigh(digits, (6, 4, 14, 15, 10, 1)) % 17] == value[-1].upper()


def be_kbo(value: str) -> bool:
    """Belgian enterprise and VAT number, with or without the leading zero."""
    number = "".join(map(str, _digits(value))).zfill(10)
    return number[0] in "01" and 97 - int(number[:8]) % 97 == int(number[8:])


def bg_eik(value: str) -> bool:
    """Bulgarian UIC (EIK): nine digits, or thirteen for a branch."""
    digits = _digits(value)
    if _double(digits[:8], range(1, 9), range(3, 11)) != digits[8]:
        return False
    return len(digits) == 9 or _double(digits[8:12], (2, 7, 3, 5), (4, 9, 5, 7)) == digits[12]


def bg_vat(value: str) -> bool:
    """Bulgarian VAT number: a company's UIC, or a person's ten digits."""
    digits = _digits(value)
    if len(digits) == 9:
        return bg_eik(value)
    citizen = _weigh(digits[:9], (2, 4, 8, 5, 10, 9, 7, 3, 6)) % 11 % 10
    foreigner = _weigh(digits[:9], (21, 19, 17, 13, 11, 9, 7, 3, 1)) % 10
    other = (11 - _weigh(digits[:9], (4, 3, 2, 7, 6, 5, 4, 3, 2)) % 11) % 11
    return digits[9] in (citizen, foreigner, other)


def ch_uid(value: str) -> bool:
    """Swiss UID."""
    digits = _digits(value)
    return (11 - _weigh(digits[:8], (5, 4, 3, 2, 7, 6, 5, 4)) % 11) % 11 == digits[8]


def cy_vat(value: str) -> bool:
    """Cypriot VAT number and TIN: eight digits and a letter."""
    digits = _digits(value)
    total = sum(_CF_ODD[d] if i % 2 == 0 else d for i, d in enumerate(digits))
    return chr(65 + total % 26) == value[-1]


def cz_ico(value: str) -> bool:
    """Czech and Slovak company number (IČO)."""
    digits = [int(c) for c in "".join(map(str, _digits(value))).zfill(8)]
    return (11 - _weigh(digits[:7], range(8, 1, -1)) % 11) % 10 == digits[7]


def cz_vat(value: str) -> bool | None:
    """Czech VAT number: a company's IČO, or a person's birth or other number."""
    digits = _digits(value)
    if len(digits) == 8:
        return cz_ico(value)
    if len(digits) == 9:  # a birth number before 1954 has no check digit
        return (
            digits[8] == (_weigh(digits[1:8], range(8, 1, -1)) % 11 - 2) % 10
            if digits[0] == 6
            else None
        )
    number = int("".join(map(str, digits)))
    return number // 10 % 11 % 10 == number % 10


def dk_cvr(value: str) -> bool:
    """Danish CVR number, also used for VAT."""
    return _weigh(_digits(value), (2, 7, 6, 5, 4, 3, 2, 1)) % 11 == 0


def ee_vat(value: str) -> bool:
    """Estonian VAT number."""
    return _weigh(_digits(value), (3, 7, 1) * 3) % 10 == 0


def ee_reg(value: str) -> bool:
    """Estonian register code."""
    digits = _digits(value)
    return _double(digits[:7], range(1, 8), range(3, 10)) == digits[7]


def el_afm(value: str) -> bool:
    """Greek tax number (AFM)."""
    digits = _digits(value)
    return (
        any(digits) and _weigh(digits[:8], (256, 128, 64, 32, 16, 8, 4, 2)) % 11 % 10 == digits[8]
    )


def fi_ytunnus(value: str) -> bool:
    """Finnish business id, also used for VAT."""
    digits = [int(c) for c in "".join(map(str, _digits(value))).zfill(8)]
    return -_weigh(digits[:7], (7, 9, 10, 5, 8, 4, 2)) % 11 == digits[7]


def hu_tax(value: str) -> bool:
    """Hungarian tax number: the eighth digit checks the first seven."""
    digits = _digits(value)
    return -_weigh(digits[:7], (9, 7, 3, 1, 9, 7, 3)) % 10 == digits[7]


def ie_vat(value: str) -> bool:
    """Irish VAT number, today's form (1234567T, 1234567TW) and the one before (1A23456T)."""
    value = value.removeprefix("IE")
    if not value[1].isdigit():
        value = "0" + value[2:7] + value[0] + value[7:]
    extra = 0 if value[8:] in ("", "W") else ord(value[8]) - 64
    return _IE_LETTERS[(_weigh(_digits(value[:7]), range(8, 1, -1)) + 9 * extra) % 23] == value[7]


def is_kt(value: str) -> bool:
    """Icelandic identity number (kennitala)."""
    digits = _digits(value)
    return (11 - _weigh(digits[:8], (3, 2, 7, 6, 5, 4, 3, 2)) % 11) % 11 == digits[8]


def it_piva(value: str) -> bool:
    """Italian VAT number, which is also a company's codice fiscale."""
    digits = _digits(value)
    return any(digits) and luhn("".join(map(str, digits)))


def it_cf(value: str) -> bool:
    """Codice fiscale: a person's sixteen characters or a company's eleven digits."""
    if len(value) == 11:
        return it_piva(value)
    total = sum(
        (
            _CF_ODD[int(c, 36) % 10 if c.isdigit() else ord(c) - 65]
            if i % 2 == 0
            else int(c)
            if c.isdigit()
            else ord(c) - 65
        )
        for i, c in enumerate(value[:15])
    )
    return chr(65 + total % 26) == value[15]


def lt_code(value: str) -> bool:
    """Lithuanian legal entity code (nine digits)."""
    digits = _digits(value)
    return _double(digits[:8], _CYCLE, _CYCLE[2:]) == digits[8]


def lt_vat(value: str) -> bool:
    """Lithuanian VAT number: nine digits, or twelve for others. The last but one is 1."""
    digits = _digits(value)
    return digits[-2] == 1 and _double(digits[:-1], _CYCLE, _CYCLE[2:]) == digits[-1]


def lu_vat(value: str) -> bool:
    """Luxembourg VAT number."""
    number = "".join(map(str, _digits(value)))
    return int(number[:6]) % 89 == int(number[6:])


def lv_reg(value: str) -> bool | None:
    """Latvian register and VAT number. A person's number may have no check digit."""
    digits = _digits(value)
    if digits[0] > 3:
        return (3 - _weigh(digits[:10], (9, 1, 4, 8, 3, 10, 2, 5, 7, 6))) % 11 == digits[10]
    if digits[:2] == [3, 2]:
        return None
    return (1 + _weigh(digits[:10], (10, 5, 8, 4, 2, 1, 6, 3, 7, 9))) % 11 % 10 == digits[10]


def mt_vat(value: str) -> bool:
    """Maltese VAT number."""
    digits = _digits(value)
    return 37 - _weigh(digits[:6], (3, 4, 6, 7, 8, 9)) % 37 == 10 * digits[6] + digits[7]


def nl_rsin(value: str) -> bool:
    """Dutch RSIN (fiscal number)."""
    digits = _digits(value)
    return any(digits) and _weigh(digits[:8], range(9, 1, -1)) % 11 == digits[8]


def nl_vat(value: str) -> bool:
    """Dutch VAT number: built on the RSIN, or since 2020 on mod 97 for one-person firms."""
    value = "NL" + value.removeprefix("NL")
    return nl_rsin(value[2:11]) or mod97(value)


def no_orgnr(value: str) -> bool:
    """Norwegian organisation number."""
    digits = _digits(value)
    return (11 - _weigh(digits[:8], (3, 2, 7, 6, 5, 4, 3, 2)) % 11) % 11 == digits[8]


def pl_nip(value: str) -> bool:
    """Polish tax number."""
    digits = _digits(value)
    return any(digits) and _weigh(digits[:9], (6, 5, 7, 2, 3, 4, 5, 6, 7)) % 11 == digits[9]


def pl_regon(value: str) -> bool:
    """Polish statistical number: nine digits, or fourteen for a branch."""
    digits = _digits(value)
    if _weigh(digits[:8], (8, 9, 2, 3, 4, 5, 6, 7)) % 11 % 10 != digits[8]:
        return False
    return (
        len(digits) == 9
        or _weigh(digits[:13], (2, 4, 8, 5, 0, 9, 7, 3, 6, 1, 2, 4, 8)) % 11 % 10 == digits[13]
    )


def ro_cui(value: str) -> bool:
    """Romanian tax and company number, two to ten digits."""
    digits = [int(c) for c in "".join(map(str, _digits(value))).zfill(10)]
    return (
        any(digits) and 10 * _weigh(digits[:9], (7, 5, 3, 2, 1, 7, 5, 3, 2)) % 11 % 10 == digits[9]
    )


def se_orgnr(value: str) -> bool:
    """Swedish organisation number."""
    return luhn("".join(map(str, _digits(value)))[-10:])


def se_vat(value: str) -> bool:
    """Swedish VAT number: the organisation number and two more digits."""
    number = "".join(map(str, _digits(value)))
    return "01" <= number[10:] <= "94" and luhn(number[:10])


def si_tax(value: str) -> bool:
    """Slovenian tax and VAT number."""
    digits = _digits(value)
    check = 11 - _weigh(digits[:7], range(8, 1, -1)) % 11
    return check != 11 and check % 10 == digits[7]


def si_reg(value: str) -> bool:
    """Slovenian register number (matična številka): the seventh digit checks the first six."""
    digits = _digits(value)
    return (11 - _weigh(digits[:6], range(7, 1, -1)) % 11) % 10 == digits[6]


def sk_vat(value: str) -> bool:
    """Slovak VAT number and DIČ."""
    digits = _digits(value)
    return digits[0] != 0 and int("".join(map(str, digits))) % 11 == 0


def xi_vat(value: str) -> bool | None:
    """Northern Irish VAT number: nine digits, or twelve for a branch."""
    digits = _digits(value)
    if len(digits) < 9:
        return None
    total = _weigh(digits[:7], range(8, 1, -1)) + 10 * digits[7] + digits[8]
    return total % 97 in (0, 42)


CHECKS: Final[dict[str, Callable[[str], bool | None]]] = {
    f.__name__: f
    for f in (
        luhn, siret, mod97, iban, isin, mod11_10, fr_vat, es_nif, es_ccc, pt_nif,
        iban_country, isin_country, bic, at_uid, at_fn, be_kbo, bg_eik, bg_vat, ch_uid, cy_vat,
        cz_ico, cz_vat, dk_cvr, ee_vat, ee_reg, el_afm, fi_ytunnus, hu_tax, ie_vat, is_kt, it_piva,
        it_cf, lt_code, lt_vat, lu_vat, lv_reg, mt_vat, nl_rsin, nl_vat, no_orgnr, pl_nip, pl_regon,
        ro_cui, se_orgnr, se_vat, si_tax, si_reg, sk_vat, xi_vat,
    )
}  # fmt: skip
