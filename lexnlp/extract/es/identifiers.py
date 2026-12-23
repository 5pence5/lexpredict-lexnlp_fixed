"""Identifiers in Spanish texts, with the check digits verified.

Spain
    - ``dni``: Documento Nacional de Identidad, 8 digits and a letter ("12.345.678-Z").
    - ``nie``: Número de Identidad de Extranjero, X/Y/Z, 7 digits and a letter.
    - ``nif``: a DNI or a NIE used as tax number.
    - ``cif``: tax number of a company, a letter, 7 digits and a control character ("B-12345678"). See Orden
      EHA/451/2008, https://www.boe.es/buscar/act.php?id=BOE-A-2008-3580.
    - ``vat``: any of them behind "ES".
    - ``hoja``: sheet of a company in the Registro Mercantil ("M-123456"), only behind the word "hoja". It has no
      check digit.

Every country
    - ``iban``: with ISO 7064 mod 97-10 and the length of its country.

Latin America
    - ``rfc`` (Mexico): Registro Federal de Contribuyentes. The two generic numbers of the SAT are accepted.
    - ``curp`` (Mexico): Clave Única de Registro de Población, https://dof.gob.mx/nota_detalle_popup.php?codigo=5526717.
    - ``cuit`` (Argentina): CUIT and CUIL.
    - ``rut`` (Chile): Rol Único Tributario.
    - ``nit`` (Colombia): Número de Identificación Tributaria with its check digit.
    - ``ruc`` (Peru): Registro Único de Contribuyentes.

The check digits of these six were tried on published numbers of authorities and listed companies (SAT, CFE, SII, DIAN,
SUNAT, Banco de la Nación Argentina and others). A run of digits with no letters or separators of its own
("20131312955") needs its label ("RUC", "R.U.C. N.º") close before it, or the matching `region`.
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

_SEP = r"[ \u00a0.\-‐‑–]?"
_EIGHT_DIGITS = r"(?:\d{8}|\d{1,2}\.\d{3}\.\d{3}|\d{1,2} \d{3} \d{3})"
_SEVEN_DIGITS = r"(?:\d{7}|\d\.\d{3}\.\d{3}|\d{2}\.\d{3}\.\d{2}|\d{1} \d{3} \d{3})"
_NOT_BEFORE = r"(?<![\w-]|\d[.,/])"
_NOT_AFTER = r"(?![\w-]|[.,/]\d)"

_DNI_PTN = rf"{_EIGHT_DIGITS}{_SEP}[A-HJ-NP-TV-Z]"
_NIE_PTN = rf"[XYZ]{_SEP}{_SEVEN_DIGITS}{_SEP}[A-HJ-NP-TV-Z]"
# Letter set per Orden EHA/451/2008. Excludes "X", "Y", "Z" (NIE), and "I", "O", "T", which are never assigned.
# The last form is "B-12.345.678", grouped without regard for the control digit.
_CIF_PTN = rf"[ABCDEFGHJKLMNPQRSUVW]{_SEP}(?:{_SEVEN_DIGITS}{_SEP}[A-J0-9]|\d{{2}}\.\d{{3}}\.\d{{3}})"

_DNI_RE = re.compile(rf"{_NOT_BEFORE}(?P<dni>{_DNI_PTN}){_NOT_AFTER}", re.IGNORECASE)
_NIE_RE = re.compile(rf"{_NOT_BEFORE}(?P<nie>{_NIE_PTN}){_NOT_AFTER}", re.IGNORECASE)
_CIF_RE = re.compile(rf"{_NOT_BEFORE}(?P<cif>{_CIF_PTN}){_NOT_AFTER}")
_VAT_RE = re.compile(rf"{_NOT_BEFORE}(?P<vat>ES{_SEP}(?:{_DNI_PTN}|{_NIE_PTN}|{_CIF_PTN})){_NOT_AFTER}")

_DNI_CHECK_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"
_NIE_PREFIX_TO_DIGIT = {"X": "0", "Y": "1", "Z": "2"}
# Legal CIF leading letters per Orden EHA/451/2008. Excludes "I", "O",
# "T" (never assigned), and "X"/"Y"/"Z" (reserved for the NIE namespace).
_CIF_HEAD_LETTERS = frozenset("ABCDEFGHJKLMNPQRSUVW")


@dataclass(slots=True, frozen=True)
class EsIdentifierMatch:
    """A validated Spanish document identifier.

    Attributes:
        kind: ``"dni"``, ``"nie"``, ``"nif"``, ``"cif"``, ``"vat"``, ``"iban"``, ``"hoja"``, ``"rfc"``, ``"curp"``,
            ``"cuit"``, ``"rut"``, ``"nit"`` or ``"ruc"``.
        value: canonicalized identifier (digits + control letter, no
            whitespace or dashes).
        surface: original surface form as found in ``text``.
        coords: inclusive-start / exclusive-end character offsets.
        locale: locale tag (defaults to ``"es"``).
        country: ISO code of the country which issued the number.
    """

    kind: str
    value: str
    surface: str
    coords: tuple[int, int]
    locale: str = "es"
    country: str = "ES"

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


def _strip_seps(value: str) -> str:
    """Remove the spaces, dots and dashes used as visual separators."""
    return re.sub(r"[\s.\-‐‑–]", "", value).upper()


def _dni_letter_for(digits: str) -> str:
    """Return the expected DNI check letter for an 8-digit numeric body."""
    return _DNI_CHECK_LETTERS[int(digits) % 23]


def _dni_is_valid(canonical: str) -> bool:
    """Validate an 8-digit + letter DNI."""
    if len(canonical) != 9 or not canonical[:8].isdigit():
        return False
    return _dni_letter_for(canonical[:8]) == canonical[8]


def _nie_is_valid(canonical: str) -> bool:
    """Validate a NIE: leading letter is folded to a digit, then DNI rule."""
    if len(canonical) != 9:
        return False
    prefix = canonical[0]
    if prefix not in _NIE_PREFIX_TO_DIGIT:
        return False
    body = _NIE_PREFIX_TO_DIGIT[prefix] + canonical[1:8]
    if not body.isdigit():
        return False
    return _dni_letter_for(body) == canonical[8]


def _cif_is_valid(canonical: str) -> bool:
    """Validate a 9-character CIF using the official mod-10 algorithm."""
    if len(canonical) != 9:
        return False
    head, body, control = canonical[0], canonical[1:8], canonical[8]
    if head not in _CIF_HEAD_LETTERS or not body.isdigit():
        return False
    digits = [int(c) for c in body]
    # The CIF mod-10 algorithm walks the body using 1-indexed positions:
    # odd-position digits (1st, 3rd, 5th, 7th — index 0/2/4/6) are doubled
    # and their decimal digits summed; even-position digits (2nd, 4th, 6th
    # — index 1/3/5) are summed as-is.
    odd_pos_sum = 0
    for d in digits[::2]:
        doubled = d * 2
        odd_pos_sum += doubled // 10 + doubled % 10
    even_pos_sum = sum(digits[1::2])
    total = odd_pos_sum + even_pos_sum
    check_digit = (10 - (total % 10)) % 10
    # Letters that *must* use the alpha control character.
    if head in "PQRSNW":
        return control == "JABCDEFGHI"[check_digit]
    # Letters that *must* use the numeric control character.
    if head in "ABEH":
        return control.isdigit() and int(control) == check_digit
    # Remaining letters accept either form.
    if control.isdigit():
        return int(control) == check_digit
    return control == "JABCDEFGHI"[check_digit]


# ---------- public API ----------


def get_dni_annotations(text: str) -> Iterator[EsIdentifierMatch]:
    """Yield validated DNIs found in *text*."""
    for match in _DNI_RE.finditer(text):
        canonical = _strip_seps(match.group("dni"))
        if _dni_is_valid(canonical):
            yield EsIdentifierMatch(
                kind="dni",
                value=canonical,
                surface=match.group("dni"),
                coords=match.span("dni"),
            )


def get_nie_annotations(text: str) -> Iterator[EsIdentifierMatch]:
    """Yield validated NIEs found in *text*."""
    for match in _NIE_RE.finditer(text):
        canonical = _strip_seps(match.group("nie"))
        if _nie_is_valid(canonical):
            yield EsIdentifierMatch(
                kind="nie",
                value=canonical,
                surface=match.group("nie"),
                coords=match.span("nie"),
            )


def get_nif_annotations(text: str) -> Iterator[EsIdentifierMatch]:
    """Yield validated natural-person NIFs (DNIs ∪ NIEs)."""
    for match in get_dni_annotations(text):
        yield EsIdentifierMatch(
            kind="nif",
            value=match.value,
            surface=match.surface,
            coords=match.coords,
        )
    for match in get_nie_annotations(text):
        yield EsIdentifierMatch(
            kind="nif",
            value=match.value,
            surface=match.surface,
            coords=match.coords,
        )


def get_cif_annotations(text: str) -> Iterator[EsIdentifierMatch]:
    """Yield validated legacy CIFs found in *text*."""
    for match in _CIF_RE.finditer(text):
        canonical = _strip_seps(match.group("cif"))
        if _cif_is_valid(canonical):
            yield EsIdentifierMatch(
                kind="cif",
                value=canonical,
                surface=match.group("cif"),
                coords=match.span("cif"),
            )


def get_vat_annotations(text: str) -> Iterator[EsIdentifierMatch]:
    """Yield validated Spanish VAT numbers ("ESB12345674") found in *text*."""
    for match in _VAT_RE.finditer(text):
        canonical = _strip_seps(match.group("vat"))
        number = canonical[2:]
        if _dni_is_valid(number) or _nie_is_valid(number) or _cif_is_valid(number):
            yield EsIdentifierMatch(kind="vat", value=canonical, surface=match.group("vat"), coords=match.span("vat"))


# --- bank accounts and registers ---

# Lengths from the SWIFT IBAN registry (ISO 13616) for the euro area and the Spanish-speaking countries which use IBANs
_IBAN_LENGTHS = {
    **{"AD": 24, "AT": 20, "BE": 16, "BR": 29, "CH": 21, "CR": 22, "CY": 28, "DE": 22, "DO": 28, "EE": 20, "ES": 24},
    **{"FI": 18, "FR": 27, "GB": 22, "GI": 23, "GR": 27, "GT": 28, "HR": 21, "IE": 22, "IT": 27, "LI": 21, "LT": 20},
    **{"LU": 20, "LV": 21, "MC": 27, "MT": 31, "NL": 18, "PT": 25, "SI": 19, "SK": 24, "SM": 27, "SV": 28},
}
_IBAN_RE = re.compile(r"(?<![\w-])[A-Z]{2}\d{2}(?:[ \u00a0.\-]?[A-Z0-9]){12,30}")
_HOJA_RE = re.compile(
    r"(?i:\bhoja)(?:\s(?i:registral|social|n[uú]mero|n[uú]m\.|n\.?\s?[º°o]\.?))?\s?:?\s?(?P<hoja>[A-Z]{1,2}\s?-\s?\d{1,3}(?:\.?\d{3})?)"
    r"(?![\w]|[.,-]\d)"
)


def _iban_is_valid(canonical: str) -> bool:
    """Validate an IBAN: its remainder modulo 97 is 1 after the first four characters moved to the end."""
    moved = canonical[4:] + canonical[:4]
    return int("".join(str(int(char, 36)) for char in moved)) % 97 == 1


def get_iban_annotations(text: str) -> Iterator[EsIdentifierMatch]:
    """Yield validated IBANs found in *text*."""
    for match in _IBAN_RE.finditer(text):
        length = _IBAN_LENGTHS.get(match.group()[:2])
        if not length:
            continue
        # the match may run into the next word: count the characters of the country's format
        end, count = match.start(), 0
        for char in match.group():
            end += 1
            count += char.isalnum()
            if count == length:
                break
        if count < length or text[end : end + 1].isalnum():
            continue
        surface = text[match.start() : end]
        canonical = _strip_seps(surface)
        if _iban_is_valid(canonical):
            yield EsIdentifierMatch(
                kind="iban",
                value=canonical,
                surface=surface,
                coords=(match.start(), end),
                country=canonical[:2],
            )


def get_hoja_annotations(text: str) -> Iterator[EsIdentifierMatch]:
    """Yield the sheets of the Registro Mercantil ("hoja M-123456") found in *text*."""
    for match in _HOJA_RE.finditer(text):
        surface = match.group("hoja")
        value = re.sub(r"[\s.]", "", surface)
        yield EsIdentifierMatch(kind="hoja", value=value, surface=surface, coords=match.span("hoja"))


# --- Mexico ---

_RFC_RE = re.compile(
    r"(?<![\w&-])(?P<rfc>[A-ZÑ&]{3,4}[ -]?\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])[ -]?[A-Z0-9]{2}[0-9A])(?![\w-])"
)
_CURP_RE = re.compile(
    r"(?<![\w-])(?P<curp>[A-Z][AEIOUX][A-Z]{2}\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])[HMX][A-Z]{2}"
    r"[B-DF-HJ-NP-TV-Z]{3}[A-Z0-9]\d)(?![\w-])"
)
_RFC_CHARS = "0123456789ABCDEFGHIJKLMN&OPQRSTUVWXYZ Ñ"
_CURP_CHARS = "0123456789ABCDEFGHIJKLMNÑOPQRSTUVWXYZ"
# "público en general" and foreign residents
_GENERIC_RFCS = frozenset(["XAXX010101000", "XEXX010101000"])


def _mod_11_digit(weighted_sum: int) -> int:
    """Return 11 minus the remainder modulo 11: 1 to 11."""
    return 11 - weighted_sum % 11


def _rfc_is_valid(canonical: str) -> bool:
    if canonical in _GENERIC_RFCS:
        return True
    # numbers of companies have 12 characters and count as if a space stood before them
    body = canonical[:-1].rjust(12)
    digit = _mod_11_digit(sum(_RFC_CHARS.index(char) * (13 - i) for i, char in enumerate(body)))
    return canonical[-1] == {11: "0", 10: "A"}.get(digit, str(digit))


def _curp_is_valid(canonical: str) -> bool:
    total = sum(_CURP_CHARS.index(char) * (18 - i) for i, char in enumerate(canonical[:17]))
    return canonical[17] == str(-total % 10)


def get_rfc_annotations(text: str) -> Iterator[EsIdentifierMatch]:
    """Yield validated Mexican RFCs found in *text*."""
    for match in _RFC_RE.finditer(text):
        canonical = _strip_seps(match.group("rfc"))
        if _rfc_is_valid(canonical):
            yield EsIdentifierMatch(
                kind="rfc", value=canonical, surface=match.group("rfc"), coords=match.span("rfc"), country="MX"
            )


def get_curp_annotations(text: str) -> Iterator[EsIdentifierMatch]:
    """Yield validated Mexican CURPs found in *text*."""
    for match in _CURP_RE.finditer(text):
        curp = match.group("curp")
        if _curp_is_valid(curp):
            yield EsIdentifierMatch(kind="curp", value=curp, surface=curp, coords=match.span("curp"), country="MX")


# --- Argentina, Chile, Colombia, Peru ---


def _cuit_is_valid(digits: str) -> bool:
    if len(digits) != 11 or digits[:2] not in {"20", "23", "24", "25", "26", "27", "30", "33", "34"}:
        return False
    digit = _mod_11_digit(sum(int(d) * w for d, w in zip(digits[:10], (5, 4, 3, 2, 7, 6, 5, 4, 3, 2), strict=True)))
    # 10 is avoided by giving the person or company another prefix
    return digit != 10 and int(digits[10]) == digit % 11


def _ruc_is_valid(digits: str) -> bool:
    if len(digits) != 11 or digits[:2] not in {"10", "15", "16", "17", "20"}:
        return False
    digit = _mod_11_digit(sum(int(d) * w for d, w in zip(digits[:10], (5, 4, 3, 2, 7, 6, 5, 4, 3, 2), strict=True)))
    return int(digits[10]) == digit % 10


def _rut_is_valid(canonical: str) -> bool:
    body, control = canonical[:-1], canonical[-1]
    if not body.isdigit() or not 6 <= len(body) <= 8:
        return False
    digit = _mod_11_digit(sum(int(d) * (2 + i % 6) for i, d in enumerate(reversed(body))))
    return control == {11: "0", 10: "K"}.get(digit, str(digit))


def _nit_is_valid(digits: str) -> bool:
    if not 9 <= len(digits) <= 11:
        return False
    primes = (3, 7, 13, 17, 19, 23, 29, 37, 41, 43)
    remainder = sum(int(d) * prime for d, prime in zip(reversed(digits[:-1]), primes, strict=False)) % 11
    return int(digits[-1]) == (remainder if remainder < 2 else 11 - remainder)


@dataclass(slots=True, frozen=True)
class _LabelledNumber:
    """A number which is recognised by its separators, or else by the label before it."""

    kind: str
    country: str
    distinctive: re.Pattern
    plain: re.Pattern
    label: re.Pattern
    is_valid: Callable[[str], bool]

    def find(self, text: str, region: str | None) -> Iterator[EsIdentifierMatch]:
        found = {match.span(): match for match in self.distinctive.finditer(text)}
        for match in self.plain.finditer(text):
            if region == self.country or self.label.search(text, max(0, match.start() - 60), match.start()):
                found.setdefault(match.span(), match)
        for span, match in sorted(found.items()):
            canonical = _strip_seps(match.group())
            if self.is_valid(canonical):
                yield EsIdentifierMatch(self.kind, canonical, match.group(), span, country=self.country)


def _label(names: str) -> re.Pattern:
    """Compile a label which ends right before the number: "RUC N.º ", "R.U.T. número: ", "CUIT ("."""
    return re.compile(
        rf"(?<!\w)(?:{names})s?(?:\s*/\s*\w{{3,4}})?(?:\s?(?:n[uú]meros?|n[uú]ms?\.?|nros?\.?|n\.?\s?[º°o]s?\.?|n[º°]))?"
        r"(?:\s(?:de|de\sla\ssociedad))?\s?[:(]?\s{0,3}\Z",
        re.IGNORECASE,
    )


_CUIT = _LabelledNumber(
    "cuit",
    "AR",
    re.compile(r"(?<![\w-]|\d[.,/])\d{2}-(?:\d{8}|\d{2}\.\d{3}\.\d{3})-\d(?![\w-]|[.,/]\d)"),
    re.compile(r"(?<![\w-]|\d[.,/])\d{2}[ ./]?\d{8}[ ./]?\d(?![\w-]|[.,/]\d)"),
    _label(r"C\.?U\.?I\.?[TL]\.?|CDI"),
    _cuit_is_valid,
)
_RUT = _LabelledNumber(
    "rut",
    "CL",
    re.compile(r"(?<![\w-]|\d[.,/])\d{1,2}\.\d{3}\.\d{3}\s?[-–‑]\s?[\dkK](?![\w-]|[.,/]\d)"),
    re.compile(r"(?<![\w-]|\d[.,/])(?:\d{7,8}|\d{1,2}\.\d{3}\.\d{3})\s?[-–‑]?\s?[\dkK](?![\w-]|[.,/]\d)"),
    _label(r"R\.?U\.?[TN]\.?|rol\s[uú]nico\stributario|c[eé]dula(?:\s(?:nacional\s)?de\sidentidad)?"),
    _rut_is_valid,
)
_NIT = _LabelledNumber(
    "nit",
    "CO",
    re.compile(r"(?<![\w-]|\d[.,/])[89]\d{2}\.\d{3}\.\d{3}\s?[-–‑]\s?\d(?![\w-]|[.,/]\d)"),
    re.compile(r"(?<![\w-]|\d[.,/])(?:\d{8,10}|\d{1,3}(?:[., ]\d{3}){2,3})\s?[-–‑]?\s?\d(?![\w-]|[.,/]\d)"),
    _label(r"N\.?\s?I\.?\s?T\.?|n[uú]mero\sde\sidentificaci[oó]n\stributaria"),
    _nit_is_valid,
)
_RUC = _LabelledNumber(
    "ruc",
    "PE",
    re.compile(r"(?!)"),
    re.compile(r"(?<![\w-]|\d[.,/])\d{11}(?![\w-]|[.,/]\d)"),
    _label(r"R\.?\s?U\.?\s?C\.?|registro\s[uú]nico\sde\scontribuyentes"),
    _ruc_is_valid,
)


def get_cuit_annotations(text: str, region: str | None = None) -> Iterator[EsIdentifierMatch]:
    """Yield validated Argentine CUITs and CUILs. ``region="AR"`` accepts bare digits without a label."""
    yield from _CUIT.find(text, region)


def get_rut_annotations(text: str, region: str | None = None) -> Iterator[EsIdentifierMatch]:
    """Yield validated Chilean RUTs. ``region="CL"`` accepts numbers without dots and label."""
    yield from _RUT.find(text, region)


def get_nit_annotations(text: str, region: str | None = None) -> Iterator[EsIdentifierMatch]:
    """Yield validated Colombian NITs with their check digit. ``region="CO"`` accepts bare digits without a label."""
    yield from _NIT.find(text, region)


def get_ruc_annotations(text: str, region: str | None = None) -> Iterator[EsIdentifierMatch]:
    """Yield validated Peruvian RUCs. ``region="PE"`` accepts them without a label."""
    yield from _RUC.find(text, region)


# --- everything ---


def get_identifier_annotations(text: str, region: str | None = None) -> Iterator[EsIdentifierMatch]:
    """
    Yield every identifier found in *text*, in the order of the text.

    NIFs are not separately yielded because every DNI and every NIE is already a NIF — emitting them again would
    produce duplicate spans. Where two kinds overlap the longer one counts ("ES B12345674" is a VAT number).

    :param region: ISO country. "AR", "CL", "CO" or "PE" accepts the bare tax numbers of that country without a
        label. None means that such numbers need their label.
    """
    region = region.upper() if region else None
    found = [
        *get_iban_annotations(text),
        *get_vat_annotations(text),
        *get_curp_annotations(text),
        *get_rfc_annotations(text),
        *get_dni_annotations(text),
        *get_nie_annotations(text),
        *get_cif_annotations(text),
        *get_hoja_annotations(text),
        *get_cuit_annotations(text, region),
        *get_rut_annotations(text, region),
        *get_nit_annotations(text, region),
        *get_ruc_annotations(text, region),
    ]
    found.sort(key=lambda match: (match.coords[0], -match.coords[1]))
    last_end = 0
    for match in found:
        if match.coords[0] >= last_end:
            last_end = match.coords[1]
            yield match


def get_identifier_annotation_list(text: str, region: str | None = None) -> list[EsIdentifierMatch]:
    """Return every identifier found in *text*; see :func:`get_identifier_annotations`."""
    return list(get_identifier_annotations(text, region))


def get_identifiers(text: str, region: str | None = None) -> Iterator[dict]:
    """Yield every identifier found in *text* as a dictionary."""
    for match in get_identifier_annotations(text, region):
        yield match.to_dictionary()


def get_identifier_list(text: str, region: str | None = None) -> list[dict]:
    """Return every identifier found in *text* as a dictionary."""
    return list(get_identifiers(text, region))


__all__ = [
    "EsIdentifierMatch",
    "get_cif_annotations",
    "get_cuit_annotations",
    "get_curp_annotations",
    "get_dni_annotations",
    "get_hoja_annotations",
    "get_iban_annotations",
    "get_identifier_annotation_list",
    "get_identifier_annotations",
    "get_identifier_list",
    "get_identifiers",
    "get_nie_annotations",
    "get_nif_annotations",
    "get_nit_annotations",
    "get_rfc_annotations",
    "get_ruc_annotations",
    "get_rut_annotations",
    "get_vat_annotations",
]
