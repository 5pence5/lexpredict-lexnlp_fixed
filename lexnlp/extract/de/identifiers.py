"""Identifiers in German, Austrian and Swiss texts. The coordinates cover the number without its label; the letters of a
register belong to the number ("HRB 12345").

With a check digit that is verified:
    - ``steuer_idnr``: Steuerliche Identifikationsnummer (§ 139b AO), 11 digits, only behind its label.
    - ``ust_idnr``: Umsatzsteuer-Identifikationsnummer, "DE" and 9 digits.
    - ``w_idnr``: Wirtschafts-Identifikationsnummer (§ 139c AO), the same with "-00001" or behind its label.
    - ``uid_at``: Austrian VAT number, "ATU" and 8 digits.
    - ``uid_ch``: Swiss Unternehmens-Identifikationsnummer, "CHE-123.456.789", also with "MWST".
    - ``ahv``: Swiss AHV number, "756.1234.5678.97".
    - ``iban`` (ISO 7064 mod 97-10 and the length of its country) and ``lei`` (only behind its label).

By their form or label only:
    - ``hra``, ``hrb``, ``gnr``, ``vr``, ``pr``, ``gsr``: numbers of the German registers, with the letters that some
      courts put behind the number ("HRB 12345 B").
    - ``fn``: Austrian Firmenbuchnummer, "FN 123456 a"; ``zvr``: Austrian register of associations.
    - ``steuernummer``: "Steuernummer 26/669/00016".
    - ``svnr``: number of the social insurance; ``ausweis``: identity card and passport.
    - ``bic``, ``tender`` ("Vergabenummer") and ``contract`` ("Vertragsnummer").

A run of digits is reported only behind a label that says what it is.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Callable, Iterator
from dataclasses import dataclass

import regex as re

_LABEL_END = r"(?:\s?\(\w[\w.-]{0,12}\))?\s{0,3}(?:(?:lautet|ist|Nr\.)\s)?[:=]?\s{0,5}"

_STEUER_IDNR_RE = re.compile(
    r"""(?<!\w)(?i:steuer(?:liche)?[\s-]{0,2}(?:id(?:nr|-nr|entifikations-?(?:nummer|nr))?|identnummer)|idnr|id-nr|
    identifikations-?(?:nummer|nr)|tin)\.?"""
    + _LABEL_END
    + r"(?P<number>\d{2}[\s.]?\d{3}[\s.]?\d{3}[\s.]?\d{3})(?![\w]|[/-]\d)",
    re.VERBOSE,
)
_UST_IDNR_RE = re.compile(
    r"(?<!\w)(?P<number>DE\s{0,3}\d{3}[\s.]?\d{3}[\s.]?\d{3}(?P<branch>-\d{5})?)(?![\w]|[ .-]?\d)", re.IGNORECASE
)
_W_IDNR_LABEL_RE = re.compile(r"(?i:W-IdNr|Wirtschafts-?(?:id|identifikations))\S{0,12}\s{0,3}:?\s*$")
_UID_AT_RE = re.compile(r"(?<!\w)(?P<number>ATU\s?\d{8})(?!\w)")
_UID_CH_RE = re.compile(
    r"(?<!\w)(?P<number>CHE[-\s]?\d{3}[.\s]?\d{3}[.\s]?\d{3}(?P<vat>\s?(?:MWST|TVA|IVA))?)(?![\w]|[.-]\d)"
)
_AHV_RE = re.compile(r"(?<![\w.])(?P<number>756\.\d{4}\.\d{4}\.\d{2}|756\d{10})(?![\w]|\.\d)")

# Letters behind the number, by which the courts of a state tell the registers apart that they took over
_COURT_LETTERS = r"(?:\s?(?:B|P|CB|FF|NP|FL|KI|PI|HL|NM|EL|HB|BHV)(?!\w))?"
_REGISTER_RE = re.compile(
    rf"(?<!\w)(?P<number>(?P<kind>(?i:HR\s?[AB])|GnR|GNR|GsR|GSR|VR|PR)(?:[\s-]?(?:Nr\.?|Nummer))?:?\s{{0,20}}"
    rf"(?P<digits>\d{{1,3}}(?:[ .]\d{{3}})|\d{{1,7}})(?P<letters>{_COURT_LETTERS}))(?![\w]|[./]\d)"
)
# "VR" and "PR" are short for many things
_REGISTER_WORDS_RE = re.compile(r"(?i:register|amtsgericht|registergericht|(?<!\w)AG\s\p{Lu})")
_FN_RE = re.compile(r"(?<!\w)(?P<number>FN\s?:?\s?(?P<digits>\d{1,6})\s?(?P<letters>[a-z]))(?!\w)")
_FN_WORDS_RE = re.compile(r"(?i:firmenbuch|handelsgericht|landesgericht)")
_FB_RE = re.compile(
    r"(?<!\w)(?i:Firmenbuch-?\s?(?:nummer|nr\.?)|FB-?Nr\.?)\s?:?\s?(?P<number>(?P<digits>\d{1,6})\s?(?P<letters>[a-z]))(?!\w)"
)

_IBAN_LENGTHS = {
    **{"AD": 24, "AT": 20, "BE": 16, "BG": 22, "CH": 21, "CY": 28, "CZ": 24, "DE": 22, "DK": 18, "EE": 20, "ES": 24},
    **{"FI": 18, "FR": 27, "GB": 22, "GR": 27, "HR": 21, "HU": 28, "IE": 22, "IS": 26, "IT": 27, "LI": 21, "LT": 20},
    **{"LU": 20, "LV": 21, "MC": 27, "MT": 31, "NL": 18, "NO": 15, "PL": 28, "PT": 25, "RO": 24, "SE": 24, "SI": 19},
    **{"SK": 24, "SM": 27, "TR": 26},
}
_IBAN_RE = re.compile(rf"(?<!\w)(?P<country>{'|'.join(_IBAN_LENGTHS)})\s?\d{{2}}(?:[ \xa0\n]?[A-Z0-9]){{11,30}}")

# (kind, label, number)
_LABELLED = (
    (
        "steuernummer",
        r"(?:Steuer-?\s?(?:nummer|nr)|St\.?-?\s?Nr|Umsatzsteuernummer|USt-?Nr)\.?",
        r"\d{2,5}(?:\s?/\s?\d{3,5}){1,2}|\d{2,3}\s\d{3}[\s/]\d{4,5}|\d{10,13}",
    ),
    ("lei", r"(?:LEI|Legal\s+Entity\s+Identifier|Rechtsträgerkennung)(?:-Code)?", r"[A-Z0-9]{18}\d{2}"),
    ("bic", r"(?:BIC|SWIFT)(?:[-/\s]?(?:Code|SWIFT|BIC)){0,2}", r"[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?"),
    ("zvr", r"ZVR(?:-?\s?(?:Zahl|Nr|Nummer))?\.?", r"\d{6,10}"),
    (
        "svnr",
        r"(?:(?:Sozial|Renten)versicherungs-?(?:nummer|nr)|SV-?(?:Nummer|Nr)|RV-?Nr|VSNR)\.?",
        r"\d{2}\s?\d{6}\s?[A-Z]\s?\d{3}|\d{4}[\s/-]?\d{6}",
    ),
    (
        "ausweis",
        r"(?:Personalausweis|Ausweis|Reisepass|Pass)(?:-?\s?(?:nummer|nr))?\.?(?:\sNr\.)?",
        r"[A-Z0-9]*(?=\d)[A-Z0-9]{8,10}",
    ),
    (
        "tender",
        r"(?:Vergabe|Ausschreibungs|Bekanntmachungs|Verfahrens)-?\s?(?:nummer|nr)\.?",
        r"(?=[\w./-]{0,30}\d)[A-Z0-9][\w./-]{0,34}\w",
    ),
    (
        "contract",
        r"(?:Rahmen)?(?:vertrags|vertrag|auftrags|bestell|kunden|versicherungs(?:schein|vertrags)?|policen|projekt|rechnungs|angebots)"
        r"-?\s?(?:nummer|nr)\.?",
        r"(?=[\w./-]{0,30}\d)[A-Z0-9][\w./-]{0,34}\w",
    ),
)
_LABELLED_RES = tuple(
    (kind, re.compile(rf"(?<!\w)(?i:{label}){_LABEL_END}(?P<number>{number})(?!\w|[./-]\w)"))
    for kind, label, number in _LABELLED
)


@dataclass(slots=True, frozen=True)
class DeIdentifierMatch:
    """An identifier found in a text.

    Attributes:
        kind: one of the kinds in the module description, for example ``"ust_idnr"`` or ``"hrb"``.
        value: canonicalized identifier (without separators, or in the official notation: ``"HRB 12345 B"``,
            ``"CHE-123.456.789"``).
        surface: matched surface form.
        coords: inclusive-start / exclusive-end character offsets.
        locale: locale tag (defaults to ``"de"``).
        country: ISO code of the country which issued the number, None if its form does not tell.
    """

    kind: str
    value: str
    surface: str
    coords: tuple[int, int]
    locale: str = "de"
    country: str | None = "DE"

    def to_dictionary(self) -> dict:
        """Return a dict representation suitable for downstream consumers."""
        return {
            "record_type": self.kind,
            "coords": self.coords,
            "text": self.surface,
            "value": self.value,
            "locale": self.locale,
            "country": self.country,
        }


# ---------- helpers ----------


def _digits(value: str) -> str:
    """Return only the decimal digits of *value*."""
    return re.sub(r"\D", "", value)


def _make(kind: str, value: str, match: re.Match, country: str | None = "DE") -> DeIdentifierMatch:
    return DeIdentifierMatch(
        kind=kind, value=value, surface=match.group("number"), coords=match.span("number"), country=country
    )


def _steuer_idnr_is_valid(digits: str) -> bool:
    """ISO/IEC 7064 ``MOD 11, 10`` check on a 10-digit body.

    Per § 139b AO the Steuer-IdNr also requires that exactly one digit
    appears either twice or three times (Konsolidierte Variante, 2016)
    and all other digits appear at most once; we keep that runtime
    invariant in addition to the checksum to weed out trivially-incorrect
    numbers. The Bundeszentralamt für Steuern also forbids a leading
    zero, so we reject those up front.
    """
    if len(digits) != 11 or digits[0] == "0" or digits == digits[0] * 11:
        return False
    body, check = digits[:10], int(digits[10])

    # Repeat-digit invariant per Bundeszentralamt für Steuern. Exactly
    # one digit in the 10-digit body appears twice (legacy variant) or
    # three times (new variant since 2016); every other digit appears
    # exactly once. Reject anything else.
    counts = sorted([body.count(c) for c in set(body)], reverse=True)
    if counts not in ([2, 1, 1, 1, 1, 1, 1, 1, 1], [3, 1, 1, 1, 1, 1, 1, 1]):
        return False

    product = 10
    for digit in body:
        sum_mod = (int(digit) + product) % 10
        if sum_mod == 0:
            sum_mod = 10
        product = (sum_mod * 2) % 11
    expected = (11 - product) % 10
    return expected == check


def _ust_idnr_is_valid(digits: str) -> bool:
    """``MOD 11, 10`` check used for VAT IDs in Germany.

    See `Bundeszentralamt für Steuern documentation
    <https://www.bzst.de>`_ for the algorithm spec.
    """
    if len(digits) != 9:
        return False
    product = 10
    for digit in digits[:8]:
        sum_mod = (int(digit) + product) % 10
        if sum_mod == 0:
            sum_mod = 10
        product = (sum_mod * 2) % 11
    expected = (11 - product) % 10
    return expected == int(digits[8])


def _uid_at_is_valid(digits: str) -> bool:
    """Check digit of the Austrian VAT number: every second digit is doubled and its digits are added up."""
    total = sum(sum(divmod(int(d) * 2, 10)) if i % 2 else int(d) for i, d in enumerate(digits[:7]))
    return len(digits) == 8 and (6 - total) % 10 == int(digits[7])


def _uid_ch_is_valid(digits: str) -> bool:
    """Modulo 11 check digit of the Swiss UID, https://www.bfs.admin.ch (eCH-0097)."""
    if len(digits) != 9:
        return False
    total = sum(int(d) * w for d, w in zip(digits[:8], (5, 4, 3, 2, 7, 6, 5, 4), strict=True))
    return (11 - total % 11) % 11 == int(digits[8])


def _ean13_is_valid(digits: str) -> bool:
    return len(digits) == 13 and sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(digits)) % 10 == 0


def _mod97_is_valid(value: str) -> bool:
    """ISO 7064 mod 97-10."""
    return int("".join(str(int(c, 36)) for c in value)) % 97 == 1


# ---------- public API ----------


def get_steuer_idnr_annotations(text: str) -> Iterator[DeIdentifierMatch]:
    """Yield validated Steuer-IdNr matches behind a label like "Steuer-ID" or "IdNr"."""
    for match in _STEUER_IDNR_RE.finditer(text):
        digits = _digits(match.group("number"))
        if _steuer_idnr_is_valid(digits):
            yield _make("steuer_idnr", digits, match)


def get_ust_idnr_annotations(text: str) -> Iterator[DeIdentifierMatch]:
    """Yield validated USt-IdNr and W-IdNr matches found in *text*."""
    for match in _UST_IDNR_RE.finditer(text):
        number = match.group("number")
        branch = match.group("branch") or ""
        digits = _digits(number[: -len(branch)] if branch else number)
        # "de" in lower case is a word
        if not number.startswith("DE") or not _ust_idnr_is_valid(digits):
            continue
        economic = branch or _W_IDNR_LABEL_RE.search(text[max(0, match.start() - 60) : match.start()])
        yield _make("w_idnr" if economic else "ust_idnr", f"DE{digits}{branch}", match)


def get_register_annotations(text: str) -> Iterator[DeIdentifierMatch]:
    """Yield numbers of the German registers (HRA, HRB, GnR, VR, PR, GsR) and of the Austrian Firmenbuch (FN)."""
    for match in _REGISTER_RE.finditer(text):
        kind = "".join(match.group("kind").split()).upper()
        if kind in ("VR", "PR") and not _has_context(text, match, _REGISTER_WORDS_RE):
            continue
        letters = match.group("letters").strip()
        name = {"GNR": "GnR", "GSR": "GsR"}.get(kind, kind)
        yield _make(kind.lower(), f"{name} {_digits(match.group('digits'))} {letters}".strip(), match)
    for pattern in (_FN_RE, _FB_RE):
        for match in pattern.finditer(text):
            # "FN 12 a" may be a footnote
            if pattern is _FN_RE and len(match.group("digits")) < 5 and not _has_context(text, match, _FN_WORDS_RE):
                continue
            yield _make("fn", f"FN {match.group('digits')} {match.group('letters')}", match, "AT")


def _has_context(text: str, match: re.Match, words: re.Pattern) -> bool:
    return bool(words.search(text, max(0, match.start() - 100), min(len(text), match.end() + 60)))


def get_hrb_annotations(text: str) -> Iterator[DeIdentifierMatch]:
    """Yield Handelsregisternummer (``HRB`` / ``HRA``) matches. They have no check digit."""
    yield from (m for m in get_register_annotations(text) if m.kind in ("hra", "hrb"))


def get_uid_annotations(text: str) -> Iterator[DeIdentifierMatch]:
    """Yield validated Austrian VAT numbers and Swiss enterprise and AHV numbers."""
    for match in _UID_AT_RE.finditer(text):
        digits = _digits(match.group("number"))
        if _uid_at_is_valid(digits):
            yield _make("uid_at", "ATU" + digits, match, "AT")
    for match in _UID_CH_RE.finditer(text):
        digits = _digits(match.group("number"))
        if _uid_ch_is_valid(digits):
            value = f"CHE-{digits[:3]}.{digits[3:6]}.{digits[6:]}"
            yield _make("uid_ch", value + (" MWST" if match.group("vat") else ""), match, "CH")
    for match in _AHV_RE.finditer(text):
        digits = _digits(match.group("number"))
        if _ean13_is_valid(digits):
            yield _make("ahv", f"{digits[:3]}.{digits[3:7]}.{digits[7:11]}.{digits[11:]}", match, "CH")


def get_iban_annotations(text: str) -> Iterator[DeIdentifierMatch]:
    """Yield validated IBANs."""
    for match in _IBAN_RE.finditer(text):
        length = _IBAN_LENGTHS[match.group("country")]
        value, end = "", match.start()
        for char in match.group():
            end += 1
            if not char.isspace():
                value += char
            if len(value) == length:
                break
        if len(value) == length and not text[end : end + 1].isalnum() and _mod97_is_valid(value[4:] + value[:4]):
            coords = (match.start(), end)
            yield DeIdentifierMatch("iban", value, text[slice(*coords)], coords, country=value[:2])


def get_labelled_number_annotations(text: str, region: str | None = None) -> Iterator[DeIdentifierMatch]:
    """
    Yield numbers that are known by their label: tax, social insurance, identity card, contract and tender numbers,
    BIC and LEI.
    :param region: ISO code of the country, taken over for numbers whose form does not tell it
    """
    for kind, pattern in _LABELLED_RES:
        for match in pattern.finditer(text):
            value = match.group("number")
            country = region.upper() if region else None
            if kind == "lei":
                if not _mod97_is_valid(value):
                    continue
                country = None
            elif kind == "bic":
                country = value[4:6]
            elif kind == "zvr":
                country = "AT"
            elif kind == "steuernummer":
                if not 9 <= len(_digits(value)) <= 13:
                    continue
                value = re.sub(r"\s?/\s?", "/", value)
                if re.fullmatch(r"\d{2,3}/\d{3,4}/\d{4,5}", value):
                    country = "DE"
            elif kind == "svnr":
                value = _digits(value) if value[-4:].strip().isdigit() and value.replace(" ", "").isdigit() else value
                value = "".join(value.split())
                country = "DE" if re.search("[A-Z]", value) else country
            elif re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{2,4}", value):
                continue  # a date
            yield _make(kind, value, match, country)


_ROUTINES: tuple[Callable[[str], Iterator[DeIdentifierMatch]], ...] = (
    get_iban_annotations,
    get_steuer_idnr_annotations,
    get_ust_idnr_annotations,
    get_uid_annotations,
    get_register_annotations,
)


def get_identifier_annotations(text: str, region: str | None = None) -> Iterator[DeIdentifierMatch]:
    """
    Yield every identifier we know how to extract, in the order of the text and without overlaps.
    :param region: ISO code of the country, taken over for numbers whose form does not tell it
    """
    found = [match for routine in _ROUTINES for match in routine(text)]
    found += get_labelled_number_annotations(text, region)
    end = 0
    # sorted() is stable: of two matches at one place the first one is the more specific
    for match in sorted(found, key=lambda m: m.coords[0]):
        if match.coords[0] >= end:
            end = match.coords[1]
            yield match


def get_identifier_annotation_list(text: str, region: str | None = None) -> list[DeIdentifierMatch]:
    return list(get_identifier_annotations(text, region))


__all__ = [
    "DeIdentifierMatch",
    "get_hrb_annotations",
    "get_iban_annotations",
    "get_identifier_annotation_list",
    "get_identifier_annotations",
    "get_labelled_number_annotations",
    "get_register_annotations",
    "get_steuer_idnr_annotations",
    "get_uid_annotations",
    "get_ust_idnr_annotations",
]
