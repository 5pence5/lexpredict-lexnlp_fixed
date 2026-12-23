"""Phone numbers and email addresses in Spanish texts.

Phone numbers are found by themselves when their shape is distinctive: with an international prefix ("+52 55 1234
5678") or as nine Spanish digits in groups ("91 234 56 78", "612 345 678", "900 123 456"; national numbers start with
5 to 9, see the Spanish numbering plan, Real Decreto 2296/2004). Any other run of digits needs a label such as
"teléfono", "Tel.", "móvil" or "fax". Identity and tax numbers are in :mod:`lexnlp.extract.es.identifiers`.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

import regex as re

from lexnlp.extract.common.annotations.phone_annotation import PhoneAnnotation

_SEPARATOR = r"[ \u00a0.\-‑–]"
PHONE_PTN_RE = re.compile(
    r"(?<![\w+.,/-])(?:"
    # +34 912 345 678, +52 (55) 1234-5678, 0034 912345678
    rf"(?P<international>\(?(?:\+|00)[1-9]\d{{0,2}}\)?(?:{_SEPARATOR}?\(?\d{{1,10}}\)?){{1,6}})"
    # 91 234 56 78, 912 34 56 78, 912 345 678, 912.345.678
    rf"|(?P<spanish>[6-9]\d(?:\d{_SEPARATOR}\d{{3}}{_SEPARATOR}\d{{3}}"
    rf"|{_SEPARATOR}\d{{3}}{_SEPARATOR}\d{{2}}{_SEPARATOR}\d{{2}}"
    rf"|\d{_SEPARATOR}\d{{2}}{_SEPARATOR}\d{{2}}{_SEPARATOR}\d{{2}}))"
    r"|(?i:tel[eé]fonos?|tel[eé]f?s?|tfn?os?|tlfn?o?s?|m[oó]vil(?:es)?|celular|fax|whatsapp)\.?"
    r"(?:\s?(?i:de\s(?:contacto|la\s\w{1,20})|n[uú]m(?:ero|\.)|n\.?\s?[ºo°]|m[oó]vil|fijo|y\s(?:fax|tel[eé]fono)))?"
    rf"\s?:?\s{{0,3}}(?P<labelled>\(?\d{{1,10}}\)?(?:{_SEPARATOR}{{1,3}}?\(?\d{{1,10}}\)?){{0,6}}|\d{{7,12}})"
    r")(?!\w|[.,/-]\d|\s?(?:[€$%]|(?i:euros?|pesos?|d[oó]lares|soles|EUR|USD)(?!\w)))"
)
EMAIL_PTN_RE = re.compile(r"(?<![\w.+%-])(?P<email>[\w.+%-]{1,64}+@(?:[\w-]{1,63}\.){1,8}\p{L}{2,24})(?![\w@]|[.-]\w)")


def get_phone_annotations(text: str) -> Generator[PhoneAnnotation]:
    """Yield the phone numbers of a Spanish text; ``phone`` has the digits only."""
    for match in PHONE_PTN_RE.finditer(text):
        kind = match.lastgroup
        surface = match.group(kind)
        digits = re.sub(r"\D", "", surface)
        if digits.startswith("00"):
            digits = digits[2:]
        # ITU-T E.164: at most 15 digits with the country code
        if not (8 if kind == "international" else 7) <= len(digits) <= 15:
            continue
        yield PhoneAnnotation(coords=match.span(kind), phone=digits, text=surface, locale="es")


def get_phone_annotation_list(text: str) -> list[PhoneAnnotation]:
    """Return the phone numbers of a Spanish text; see :func:`get_phone_annotations`."""
    return list(get_phone_annotations(text))


def get_phones(text: str) -> Generator[str]:
    """Yield the digits of the phone numbers of a Spanish text."""
    for annotation in get_phone_annotations(text):
        yield annotation.phone


def get_phone_list(text: str) -> list[str]:
    """Return the digits of the phone numbers of a Spanish text."""
    return list(get_phones(text))


def get_emails(text: str) -> Generator[str]:
    """Yield the email addresses of a text."""
    for match in EMAIL_PTN_RE.finditer(text):
        yield match.group("email")


def get_email_list(text: str) -> list[str]:
    """Return the email addresses of a text."""
    return list(get_emails(text))


def get_pii_annotations(text: str) -> Generator[PhoneAnnotation]:
    """Yield the phone numbers of a text. There is no annotation class for emails: see :func:`get_emails`."""
    yield from get_phone_annotations(text)


def get_pii_annotation_list(text: str) -> list[PhoneAnnotation]:
    """Return the phone numbers of a text; see :func:`get_pii_annotations`."""
    return list(get_pii_annotations(text))
