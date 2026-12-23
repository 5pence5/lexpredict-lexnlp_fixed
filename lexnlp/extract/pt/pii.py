"""Personal data in Portuguese texts: phone numbers, e-mail addresses and personal identity numbers.

Phone numbers are Brazilian ("(11) 91234-5678", "+55 11 1234-5678", "0800 123 4567"), Portuguese ("+351 912 345
678", or nine digits after "telefone", "tel.", "telemóvel", "fax") or carry the country code of another
Portuguese-speaking country. A year range ("2019-2020") and the digits of a CPF or CNPJ are not phones.

Personal numbers (CPF, PIS, RG, and the Portuguese NIF, NISS, citizen card and passport) come from
:mod:`lexnlp.extract.pt.identifiers`. Company numbers are not personal data and are left out.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Iterator
from typing import Final

import regex as re

from lexnlp.extract.common.annotations.phone_annotation import PhoneAnnotation
from lexnlp.extract.common.annotations.ssn_annotation import SsnAnnotation
from lexnlp.extract.pt.identifiers import get_identifier_annotations
from lexnlp.extract.pt.regions import normalize_region

# Brazilian phone number formats:
#   ``+55 11 91234-5678``   (international prefix + DDD + 9-digit mobile)
#   ``(11) 91234-5678``      (DDD in parens + 9-digit mobile)
#   ``11 1234-5678``         (DDD + 8-digit landline)
#   ``(0XX11) 1234-5678``    (legacy operator-selection placeholder
#                            from the late-1990s telecom deregulation)
#   ``0 32 11 1234-5678``    (legacy operator-selection with explicit
#                            carrier code, e.g. 32 = Embratel)
#   ``1234-5678``            (legacy 8-digit local without DDD,
#                            requires an explicit dash to keep false
#                            positives in check)
#   ``234-5678``             (legacy 7-digit local without DDD,
#                            also dash-anchored)
#   ``0800 123 4567``        (toll-free)
PHONE_PTN_RE = re.compile(
    r"(?<![\d-])(?<!\d[./])"
    r"(?P<phone>"
    # Format 1: full DDD form. Allows the optional ``+55`` country code
    # OR a legacy ``0XX`` / ``0<digits>`` operator-selection prefix.
    r"(?:\+?55[\s.-]?|0(?:[Xx]{2}|\d{2,3})[\s.-]?)?"
    # DDD: with parens (optionally embedding the operator prefix, e.g.
    # ``(0XX11)``) or bare two digits (with optional leading 0).
    r"(?:\(\s*(?:0(?:[Xx]{2}|\d{2,3}))?\s*0?\d{2}\s*\)|0?\d{2})"
    r"[\s.-]?"
    r"9?\d{4}"  # 8- or 9-digit body, leading ``9`` optional
    r"[\s.-]?"
    r"\d{4}"
    # Format 2: 0800 toll-free.
    r"|0800[\s.-]?\d{3}[\s.-]?\d{3,4}"
    # Format 3: legacy 8-digit local without DDD (mandatory dash).
    r"|\d{4}-\d{4}"
    # Format 4: legacy 7-digit local without DDD (mandatory dash).
    r"|\d{3}-\d{4}"
    r")"
    r"(?![\d-]|[./]\d)"
)

# Pragmatic email regex — matches the vast majority of legitimate
# addresses without trying to fully cover RFC 5321.
EMAIL_PTN_RE = re.compile(
    r"(?<![\w.+-])"
    r"(?P<email>[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
    r"(?![\w.])"
)


#: Country codes of the Portuguese-speaking countries but Brazil: Portugal, Angola, Mozambique, Cape Verde,
#: Guinea-Bissau, Sao Tome and Principe, Timor-Leste.
_INTERNATIONAL_PHONE_RE: Final = re.compile(
    r"(?<![\w+])(?P<phone>(?:\+|00)(?:351|244|258|238|245|239|670)[ .-]?(?:\d[ .-]?){6,8}\d)(?![\d-]|[./]\d)"
)
_PHONE_LABEL_PTN: Final = r"(?:tele(?:fone|móvel|fax)|tel(?:ef|em)?|tlm|tlf|fax|celular|fone|contacto?|whatsapp)"
_LABEL_BEFORE_RE: Final = re.compile(
    rf"(?<!\w){_PHONE_LABEL_PTN}(?:es|s)?\b[\s.:/ºn-]{{0,8}}(?:\(?\+?\d{{2,3}}\)?\s?)?\Z", re.IGNORECASE
)
# Nine digits starting with 2 (fixed), 9 (mobile), 3, 7 or 8 (service numbers), after a label.
_PORTUGUESE_PHONE_RE: Final = re.compile(
    rf"(?<!\w){_PHONE_LABEL_PTN}(?:es|s)?\b[\s.:/ºn-]{{0,8}}"
    r"(?P<phone>(?:2\d{2}|9[1236]\d|3\d{2}|[78]0\d)[ .-]?\d{3}[ .-]?\d{3}|2\d[ .-]\d{3}[ .-]\d{2}[ .-]\d{2})(?![\d-]|[./]\d)",
    re.IGNORECASE,
)
# Written in groups, no label needed when the text is known to be Portuguese.
_GROUPED_PHONE_RE: Final = re.compile(
    r"(?<![\w-])(?<!\d[ ./])(?P<phone>9[1236]\d \d{3} \d{3}|2\d \d{3} \d{2} \d{2}|2\d{2} \d{3} \d{3})(?![\d-]|[ ./]\d)"
)
_YEAR_RANGE_RE: Final = re.compile(r"(?<!\d)(?:1[89]|20)\d{2}-(?:1[89]|20)\d{2}\Z")
_PERSONAL_KINDS: Final = frozenset({"cpf", "pis", "rg", "nif", "niss", "cc", "bi", "passport", "nuit"})
_PHONE_LENGTHS: Final = (
    7,  # NNN-NNNN
    8,  # NNNN-NNNN
    10,  # area code and eight digits
    11,  # area code and nine digits, or 0800
    12,  # 55 or operator prefix, area code, eight digits
    13,  # 55 or operator prefix, area code, nine digits
)


def _digits_only(value: str) -> str:
    """Strip every non-digit character (including ``+``)."""
    return re.sub(r"\D", "", value)


def _phone_spans(text: str, region: str | None) -> Iterator[tuple[int, int]]:
    """Yield the spans of phone numbers, most certain patterns first; they may overlap."""
    for match in _INTERNATIONAL_PHONE_RE.finditer(text):
        yield match.span("phone")
    for match in _PORTUGUESE_PHONE_RE.finditer(text):
        yield match.span("phone")
    if region and normalize_region(region) == "PT":
        for match in _GROUPED_PHONE_RE.finditer(text):
            yield match.span("phone")
    for match in PHONE_PTN_RE.finditer(text):
        surface = match.group("phone")
        if len(_digits_only(surface)) not in _PHONE_LENGTHS:
            continue
        labelled = _LABEL_BEFORE_RE.search(text, max(0, match.start() - 30), match.start())
        # A year range ("art. 11 2020-2021"), or a bare run of digits, is a phone only after a label.
        if not labelled and (surface.isdigit() or ("(" not in surface and _YEAR_RANGE_RE.search(surface))):
            continue
        yield match.span("phone")


def _find_pii(text: str, region: str | None) -> list[PhoneAnnotation | SsnAnnotation]:
    """Return phones and personal numbers in text order. A number that is an identifier is no phone."""
    found: list[tuple[int, int, int, PhoneAnnotation | SsnAnnotation | None]] = []
    for item in get_identifier_annotations(text, region=region):
        annotation = None
        if item.kind in _PERSONAL_KINDS:
            annotation = SsnAnnotation(coords=item.coords, locale="pt", text=item.surface, number=item.value)
        found.append((item.coords[0], 0, item.coords[1], annotation))
    for rank, (start, end) in enumerate(_phone_spans(text, region), start=1):
        surface = text[start:end]
        phone = PhoneAnnotation(coords=(start, end), phone=_digits_only(surface), text=surface, locale="pt")
        found.append((start, rank, end, phone))
    kept: list[PhoneAnnotation | SsnAnnotation] = []
    end_of_previous = 0
    for start, _, end, annotation in sorted(found, key=lambda entry: entry[:3]):
        if start >= end_of_previous:
            end_of_previous = end
            if annotation is not None:
                kept.append(annotation)
    return kept


def get_phone_annotations(text: str, *, region: str | None = None) -> Iterator[PhoneAnnotation]:
    """
    Yield the phone numbers. ``phone`` holds the digits only, ``text`` the number as written.

    ``region="PT"`` also reads Portuguese numbers without a label when they are written in groups
    ("912 345 678"). None means Brazil.
    """
    for annotation in _find_pii(text, region):
        if isinstance(annotation, PhoneAnnotation):
            yield annotation


def get_phones(text: str, *, region: str | None = None) -> Iterator[str]:
    """Yield the digits of every phone number; see :func:`get_phone_annotations`."""
    for ant in get_phone_annotations(text, region=region):
        yield ant.phone


def get_phone_list(text: str, *, region: str | None = None) -> list[str]:
    """Return the digits of every phone number as a list."""
    return list(get_phones(text, region=region))


def get_phone_annotation_list(text: str, *, region: str | None = None) -> list[PhoneAnnotation]:
    """Return the phone annotations as a list."""
    return list(get_phone_annotations(text, region=region))


def get_ssn_annotations(text: str, *, region: str | None = None) -> Iterator[SsnAnnotation]:
    """Yield personal numbers (CPF, PIS, RG, NIF of a person, NISS, citizen card, passport)."""
    for annotation in _find_pii(text, region):
        if isinstance(annotation, SsnAnnotation):
            yield annotation


def get_ssn_annotation_list(text: str, *, region: str | None = None) -> list[SsnAnnotation]:
    """Return what :func:`get_ssn_annotations` yields as a list."""
    return list(get_ssn_annotations(text, region=region))


def get_emails(text: str) -> Iterator[str]:
    """Yield every email address found in *text*."""
    for match in EMAIL_PTN_RE.finditer(text):
        yield match.group("email")


def get_email_list(text: str) -> list[str]:
    """Return all email addresses in *text* as a list."""
    return list(get_emails(text))


def get_pii_annotations(text: str, *, region: str | None = None) -> Iterator[PhoneAnnotation | SsnAnnotation]:
    """
    Yield phone numbers and personal numbers in text order.

    E-mail addresses have no annotation class and come from :func:`get_emails`.
    """
    yield from _find_pii(text, region)


def get_pii_annotation_list(text: str, *, region: str | None = None) -> list[PhoneAnnotation | SsnAnnotation]:
    """Return what :func:`get_pii_annotations` yields as a list."""
    return _find_pii(text, region)


__all__ = [
    "EMAIL_PTN_RE",
    "PHONE_PTN_RE",
    "get_email_list",
    "get_emails",
    "get_phone_annotation_list",
    "get_phone_annotations",
    "get_phone_list",
    "get_phones",
    "get_pii_annotation_list",
    "get_pii_annotations",
    "get_ssn_annotation_list",
    "get_ssn_annotations",
]
