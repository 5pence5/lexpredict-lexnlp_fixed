"""Phone numbers and email addresses in German text.

A phone number is found by itself if its shape is distinctive: with an international prefix ("+49 (0)30 123456-0"), with
the area code in brackets or before a slash ("(030) 12 34 56", "089/1234567"), a German mobile number ("0171 1234567") or a
Swiss number in its usual groups ("044 123 45 67"). Any other number needs a label such as "Tel." or "Fax". Tax, register and
account numbers are in :mod:`lexnlp.extract.de.identifiers`.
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

_SEPARATOR = r"(?:\s?[/.‑–-]\s?|[ \u00a0])"
_GROUPS = rf"(?:{_SEPARATOR}?\d{{1,12}}){{0,6}}"
PHONE_PTN_RE = re.compile(
    rf"(?<![\w+.,/-])(?<![\d€$][ \u00a0])(?<!(?:Az|Nr|AZ|GZ)\.:?[ \u00a0])(?:"
    rf"(?P<international>\(?(?:\+|00)[1-9]\d{{0,2}}\)?{_SEPARATOR}?(?:\(\d{{1,5}}\){_SEPARATOR}?)?\d{{1,12}}{_GROUPS})"
    rf"|(?P<area>\(0[1-9]\d{{1,4}}\)\s?/?\s?\d{{2,9}}{_GROUPS}|0[1-9]\d{{1,4}}\s?/\s?(?:\d{{5,9}}|\d{{2,4}}(?=[ \u00a0]\d))(?:[ \u00a0‑–-]\d{{1,6}}){{0,4}})"
    rf"|(?P<mobile>01(?:5\d{{1,2}}|6[023]|7\d)[ \u00a0-]?\d{{3,9}}(?:[ \u00a0-]\d{{2,5}}){{0,3}})"
    rf"|(?P<swiss>0[2-9]\d[ \u00a0]\d{{3}}[ \u00a0]\d\d[ \u00a0]\d\d)"
    r"|(?i:telefon(?:nummer|nr\.?)?|tel|telefax|fax|fon|mobil(?:telefon|nummer)?|handy(?:nummer)?|rufnummer|hotline)\.?"
    r"(?:-?(?:Nr\.|Nummer))?(?:\s?/\s?(?i:fax|telefax))?\s?:?\s{0,3}"
    rf"(?P<labelled>\(?\d{{1,12}}\)?{_GROUPS})"
    r")(?![\w]|[.,/-]\d|\s?(?:[€$%]|(?:EUR|CHF|Euro)(?!\w)))"
)
EMAIL_PTN_RE = re.compile(
    r"(?<![\w.+%-])(?P<name>[\w.+%-]{1,64}+)(?:@|\s?[(\[](?:at|ät|@)[)\]]\s?)(?P<domain>(?:[\w-]{1,63}\.){1,8}\p{L}{2,24})(?![\w@]|[.-]\w)"
)
# Digits without the prefix, from the shortest number of a small town to the longest one with an extension
_LENGTHS = {"international": (8, 15), "area": (6, 14), "mobile": (10, 13), "swiss": (10, 10), "labelled": (5, 15)}


def get_phone_annotations(text: str) -> Generator[PhoneAnnotation]:
    """Yield phone numbers. ``phone`` has only the digits, without "00" and the "(0)" behind a country code."""
    for match in PHONE_PTN_RE.finditer(text):
        kind = match.lastgroup
        surface = match.group(kind)
        digits = re.sub(r"\D", "", surface.replace("(0)", "") if kind == "international" else surface)
        if digits.startswith("00"):
            digits = digits[2:]
        shortest, longest = _LENGTHS[kind]
        if shortest <= len(digits) <= longest:
            yield PhoneAnnotation(coords=match.span(kind), phone=digits, text=surface, locale="de")


def get_phone_annotation_list(text: str) -> list[PhoneAnnotation]:
    return list(get_phone_annotations(text))


def get_phones(text: str) -> Generator[str]:
    for annotation in get_phone_annotations(text):
        yield annotation.phone


def get_phone_list(text: str) -> list[str]:
    return list(get_phones(text))


def get_emails(text: str) -> Generator[str]:
    """Yield email addresses; "info(at)muster.de" becomes "info@muster.de"."""
    for match in EMAIL_PTN_RE.finditer(text):
        yield f"{match.group('name')}@{match.group('domain')}"


def get_email_list(text: str) -> list[str]:
    return list(get_emails(text))


def get_pii_annotations(text: str) -> Generator[PhoneAnnotation]:
    """Yield phone numbers. There is no annotation class for email addresses: see ``get_emails``."""
    yield from get_phone_annotations(text)


def get_pii_annotation_list(text: str) -> list[PhoneAnnotation]:
    return list(get_pii_annotations(text))
