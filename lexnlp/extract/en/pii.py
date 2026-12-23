"""PII extraction for English.

This module implements PII extraction functionality in English.

Todo:
  * http://www.doncio.navy.mil/contentview.aspx?id=2428
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

import regex as re

from lexnlp.extract.common.annotations.identifier_annotation import IdentifierAnnotation
from lexnlp.extract.common.annotations.phone_annotation import PhoneAnnotation
from lexnlp.extract.common.annotations.ssn_annotation import SsnAnnotation
from lexnlp.extract.common.annotations.text_annotation import TextAnnotation
from lexnlp.extract.en.identifiers import PERSONAL_TYPES, get_identifier_annotations

# The areas 000, 666 and 9xx are never assigned.
SSN_PATTERN = r"""
(?<![\w\-\u2010-\u2013]|\d[.,])
(?P<block1>(?!000|666|9)[0-9]{3})(?P<separator>[\-\u2010-\u2013\ ]?)(?P<block2>[0-9]{2})(?P=separator)(?P<block3>[0-9]{4})
(?![\w\-\u2010-\u2013]|[.,]\d)
"""
RE_SSN = re.compile(SSN_PATTERN, re.IGNORECASE | re.UNICODE | re.DOTALL | re.VERBOSE)
# Without dashes nine digits are an SSN only if the text says so.
RE_SSN_CONTEXT = re.compile(
    r"\b(?:SSNs?|soc(?:ial|\.)\s+sec(?:urity|\.)|taxpayer\s+id\w*)\b[^;\n]{0,40}$", re.IGNORECASE
)
SSN_CONTEXT_LENGTH = 80

US_PHONE_PATTERN = r"""
(?<![\w\-.]|\d[)]|\d\()
(?:\+?1[\-.\s]{1,2}\K|(?<!\d\s)|(?=\())
(?:\((?P<area_code>[2-9][0-9]{2})\)[\-\s]*|(?P<area_code>[2-9][0-9]{2})(?:\s*[\-\u2010-\u2013.]\s*|/\s?|(?P<spaced>\s)))
(?P<exchange>[2-9][0-9]{2})
(?:\s*[\-\u2010-\u2013.]\s*|\s)
(?P<last4>[0-9]{4})
(?![\w]|[\-\u2010-\u2013.,]\d)
"""
RE_US_PHONE = re.compile(US_PHONE_PATTERN, re.IGNORECASE | re.UNICODE | re.DOTALL | re.VERBOSE)
# Three numbers in a row, such as pages of an index, are a phone number only if the text says so.
RE_PHONE_CONTEXT = re.compile(
    r"\b(?:tel|(?:tele|cell)?phones?|(?:tele)?fax|facsimile|telecop\w*|mobile|cell|call(?:ing)?|dial|contact|toll[ -]free)\b"
    r"[^;\n]{0,40}\n?[^;\n]{0,20}$|\b1\s$",
    re.IGNORECASE,
)
# A British NHS number is written like a phone number: 943 476 5919.
RE_NHS_CONTEXT = re.compile(r"\bNHS\b[^;\n]{0,30}$", re.IGNORECASE)


def get_ssns(
    text: str,
    return_sources: bool = False,
) -> Generator[str | None | tuple[str | None, str]]:
    """
    Find possible SSN references in the text.
    """

    # Iterate through all potential matches
    for ant in get_ssn_annotations(text):
        if return_sources:
            yield ant.number, ant.text
        else:
            yield ant.number


def get_ssn_list(
    text: str,
    return_sources: bool = False,
) -> list[str | None | tuple[str | None, str]]:
    """ """
    return list(get_ssns(text, return_sources))


def get_ssn_annotations(text: str) -> Generator[SsnAnnotation]:
    for match in RE_SSN.finditer(text):  # type: re.Match
        if match.group("separator") in ("", " "):
            context = text[max(0, match.start() - SSN_CONTEXT_LENGTH) : match.start()]
            if RE_SSN_CONTEXT.search(context) is None:
                continue

        # Get individual group matches
        captures = match.capturesdict()
        blocks = [int(captures[f"block{i + 1}"].pop()) for i in range(3)]
        if not all(blocks):
            continue

        ssn = f"{blocks[0]:03d}-{blocks[1]:02d}-{blocks[2]:04d}"
        ant = SsnAnnotation(coords=match.span(), number=ssn, text=match.group())
        yield ant


def get_ssn_annotation_list(text: str) -> list[SsnAnnotation]:
    """ """
    return list(get_ssn_annotations(text))


def get_us_phones(
    text: str,
    return_sources: bool = False,
) -> Generator[str | None | tuple[str | None, str]]:
    """
    Find possible telephone numbers in the text.
    """
    for ant in get_us_phone_annotations(text):
        if return_sources:
            yield ant.phone, ant.text
        else:
            yield ant.phone


def get_us_phone_list(
    text: str,
    return_sources: bool = False,
) -> list[str | None | tuple[str | None, str]]:
    """ """
    return list(get_us_phones(text, return_sources))


def get_us_phone_annotations(text: str) -> Generator[PhoneAnnotation]:
    """
    Find possible telephone numbers in the text.
    """

    # Iterate through all potential matches
    for match in RE_US_PHONE.finditer(text):
        if RE_NHS_CONTEXT.search(text[max(0, match.start() - SSN_CONTEXT_LENGTH) : match.start()]):
            continue
        if match["spaced"] and not RE_PHONE_CONTEXT.search(
            text[max(0, match.start() - SSN_CONTEXT_LENGTH) : match.start()]
        ):
            continue
        # Get individual group matches
        captures = match.capturesdict()
        phone = "({area_code}) {exchange}-{last4}".format(
            area_code=captures["area_code"].pop(),
            exchange=captures["exchange"].pop(),
            last4=captures["last4"].pop(),
        )
        ant = PhoneAnnotation(coords=match.span(), phone=phone, text=match.group(0))
        yield ant


def get_us_phone_annotation_list(text: str) -> list[PhoneAnnotation]:
    """
    Get a list of PhoneAnnotations representing possible US phone numbers found
    in the text.
    """
    return list(get_us_phone_annotations(text))


def get_pii(text: str, return_sources: bool = False, extended: bool = False) -> Generator[tuple]:
    """
    Find possible PII references in the text.

    :param text:
    :param return_sources:
    :param extended: also find the other personal data types of lexnlp.extract.en.identifiers,
        such as bank accounts, passports, dates of birth and e-mail addresses
    :return:
    """

    for ssn in get_ssns(text, return_sources):
        if isinstance(ssn, (tuple, list)):
            row = ["ssn"]
            for v in ssn:
                row.append(v)
            yield tuple(row)
        else:
            yield "ssn", ssn

    for phone in get_us_phones(text, return_sources):
        if isinstance(phone, (tuple, list)):
            row = ["us_phone"]
            for v in phone:
                row.append(v)
            yield tuple(row)
        else:
            yield "us_phone", phone

    if extended:
        for ant in get_extended_pii_annotations(text):
            row = (ant.identifier_type, ant.value)
            yield (*row, ant.text) if return_sources else row


def get_pii_list(text: str, return_sources: bool = False, extended: bool = False) -> list[tuple]:
    """
    Get a list of tuples representing PII references found in text.
    """
    return list(get_pii(text, return_sources, extended))


def get_pii_annotations(text: str, extended: bool = False) -> Generator[TextAnnotation]:
    """
    Find possible PII references in the text.
    """

    yield from get_ssn_annotations(text)
    yield from get_us_phone_annotations(text)
    if extended:
        yield from get_extended_pii_annotations(text)


def get_pii_annotation_list(text: str, extended: bool = False) -> list[TextAnnotation]:
    """
    Get a list of TextAnnotations representing PII references found in text.
    """
    return list(get_pii_annotations(text, extended))


def get_extended_pii_annotations(text: str) -> Generator[IdentifierAnnotation]:
    """
    Find the personal data that get_ssn_annotations and get_us_phone_annotations do not find.
    """
    known = sorted(ant.coords for ant in (*get_ssn_annotations(text), *get_us_phone_annotations(text)))
    i = 0
    for ant in get_identifier_annotations(text, PERSONAL_TYPES):
        while i < len(known) and known[i][1] <= ant.coords[0]:
            i += 1
        if i == len(known) or known[i][0] >= ant.coords[1]:
            yield ant
