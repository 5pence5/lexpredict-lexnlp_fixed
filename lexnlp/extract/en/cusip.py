"""Ratio extraction for English.

This module implements ratio extraction functionality in English.

Todo:
  * Improved unit tests and case coverage
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


# Imports
import calendar
import string
from collections.abc import Generator
from typing import Any

import regex as re

from lexnlp.extract.common.annotations.cusip_annotation import CusipAnnotation

# CINS codes, for issuers outside North America, begin with a letter other than I, O and Z.
# Text taken from a PDF may lack the space after the code: "CUSIP No. 037833100Maturity Date".
# Statements of ownership write the code in groups: "75525X 10 5".
CUSIP_PTN = r"""
(?<!\w|\d[.,])
(?P<code>
    (?P<issuer_id>(?:\d{2}[\dA-Z]|[A-HJ-NP-Y]\d{2})[\dA-Z]{2}[\dA-Z\@\#\*]{1})
    (?P<split>[\ \u00A0\-\u2010-\u2013])?
    (?P<issue_id>[\dA-Z\@\#\*]{2})
    (?(split)[\ \u00A0\-\u2010-\u2013]?)
    (?P<checksum>\d{1})
)
(?:(?P<glued>(?=[A-Z][a-z]{2}))|(?!\w|[.,]\d|\s?%))"""
CUSIP_PTN_RE = re.compile(CUSIP_PTN, re.VERBOSE | re.DOTALL)

# One in ten numbers of nine digits has a valid check digit, so digits alone and codes in groups are a CUSIP only if
# the text says so, next to them or in the heading of a table.
CUSIP_LABEL_RE = re.compile(r"CUSIPs?|\b(?:CINS|PPN)\b", re.IGNORECASE)
MAX_LABEL_DISTANCE = 1000
MAX_LABEL_DISTANCE_AFTER = 40

INTERNAL_ISSUER_ID_PTN = r"""
(?:\d{3}99[\dA-Z]|99\d{3}[\dA-Z])
"""
INTERNAL_ISSUER_ID_PTN_RE = re.compile(INTERNAL_ISSUER_ID_PTN, re.VERBOSE)

PPN_PTN_RE = re.compile(r"[\@\#\*]")

TBA_PTN = r"""
(?P<product_code>\d{2})
(?P<mortgage_type>[A-Z]{1})
(?P<coupon>\d{3})
(?P<maturity>\d{1})
(?P<settlement_month>[1-9A-C])
(?P<checksum>\d{1})
"""
TBA_PTN_RE = re.compile(TBA_PTN, re.VERBOSE)
TBA_MONTHS = {i: calendar.month_name[n + 1] for n, i in enumerate("123456789ABC")}

CHECKSUM_BASE = {i: 10 + n for n, i in enumerate(string.ascii_uppercase)}
CHECKSUM_BASE.update({"*": 36, "@": 37, "#": 38})


def is_cusip_valid(code, return_checksum=False):
    code, _checksum = code[:8], int(code[8])
    _sum = 0
    for pos, char in enumerate(code, start=1):
        if char.isdigit():
            num = int(char)
        elif char in CHECKSUM_BASE:
            num = CHECKSUM_BASE[char]
        else:
            return False
        if pos % 2 == 0:
            num *= 2
        _sum += int(num / 10) + num % 10
    checksum = (10 - _sum % 10) % 10
    if return_checksum:
        return checksum
    return checksum == _checksum


def get_cusip(text: str) -> Generator[dict[str, Any]]:
    for ant in get_cusip_annotations(text):
        yield ant.to_dictionary_legacy()


def get_cusip_list(text: str) -> list[dict[str, Any]]:
    return list(get_cusip(text))


def get_cusip_annotations(text: str) -> Generator[CusipAnnotation]:
    """
    INFO: https://www.cusip.com/pdf/CUSIP_Intro_03.14.11.pdf
    """
    for match in CUSIP_PTN_RE.finditer(text):
        capture = match.capturesdict()
        code = match["issuer_id"] + match["issue_id"] + match["checksum"]
        issuer_id = "".join(capture["issuer_id"])
        issue_id = "".join(capture["issue_id"])
        checksum = int(capture["checksum"][0])
        ppn = False

        # validate CUSIP
        if not is_cusip_valid(code):
            continue
        if (code.isdigit() or match["split"] or match["glued"] is not None) and not _is_labelled(
            text, *match.span("code")
        ):
            continue

        tba = TBA_PTN_RE.fullmatch(code)
        if tba:
            tba = tba.groupdict()
            settlement_month_name = TBA_MONTHS.get(tba["settlement_month"])
            # if not settlement_month_name:
            #     continue
            tba["settlement_month_name"] = settlement_month_name
        elif PPN_PTN_RE.search(code):
            ppn = True

        internal = bool(INTERNAL_ISSUER_ID_PTN_RE.match(issuer_id))
        ant = CusipAnnotation(
            coords=(match.start(1), match.end(1)),
            code=code,
            issuer_id=issuer_id,
            issue_id=issue_id,
            checksum=checksum,
            internal=internal,
            tba=tba,
            ppn=ppn,
        )
        yield ant


def _is_labelled(text: str, start: int, end: int) -> bool:
    before = max(0, start - MAX_LABEL_DISTANCE)
    return CUSIP_LABEL_RE.search(text, before, end + MAX_LABEL_DISTANCE_AFTER) is not None


def get_cusip_annotation_list(text: str) -> list[CusipAnnotation]:
    """ """
    return list(get_cusip_annotations(text))
