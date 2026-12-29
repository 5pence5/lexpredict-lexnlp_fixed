# SPDX-License-Identifier: MIT
"""Tells which dates say when somebody signed.

Filed and scanned contracts lose their layout, so the two columns of a
signature page run into one line, and a label can stand before its date, after
it or on the line below. A date counts when the words beside it say that it is a
signing date and the words around it look like a place to sign.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

from lexnext.core.values import DateValue

from .dates import DateMention

_MONTHS: Final = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
_WEEKDAY: Final = r"(?:(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day,?\s+)?"
# What may stand between a label and its date: ruled lines, brackets, a second label.
_FILL: Final = r"[\s_:.|*\[(\u2013\u2014-]{0,60}"

_LABEL: Final = re.compile(
    r"(?:\b(?i:date\s+(?:signed|executed|of\s+(?:signature|signing|execution|acceptance)|accepted|approved)"
    r"|(?:signature|signing|execution|acceptance)\s+date|dated?\s+this)"
    rf"|\b(?:Dated?|DATED?|date|(?:Signed|SIGNED)\s+(?:on|ON|and\s+dated))|(?<=[a-z])Date){_FILL}(?:(?:on|the|this)\s+)?{_WEEKDAY}$"
)
"""The words that name the date that follows."""
_LINE_LABEL: Final = re.compile(
    rf"(?:^|\n|\||[^\S\n]{{3}})[^\S\n]*(?:Dated?|DATED?)[^\S\n]*[:.]?{_FILL}{_WEEKDAY}$"
)
"""The same, where a line starts."""
_LABEL_AFTER: Final = re.compile(
    r"[\]).]?(?:[^\S\n]*\|)?(?:\s{0,40}+[_-]{3,200}+){0,3}+"
    rf"\s{{1,60}}(?:\(?(?i:date(?:\s+(?:signed|of\s+(?:signature|signing|execution)))?)\b\)?)(?!\s*[:_]?\s*(?:\d|{_MONTHS}|of\b|on\b|the\b))"
)
"""The label under a date, or after it."""

_SIGN: Final = re.compile(
    r"/s/|\\s\\|\(\s*(?:signed|sgd\.?|seal|l\.\s?s\.)\s*\)|\bdigitally\s+signed\b|\bdocusigned\b"
    r"|\b(?:by|name|title|its|signature|signed(?:\s+by)?|signatory|sign|position|witness(?:ed\s+by)?|attest"
    r"|per|print(?:ed)?\s+name|countersigned|approved(?:\s+by)?|accepted(?:\s+by)?|capacity)\s*[:_]"
    r"|\bin\s+witness\s+(?:whereof|of\s+which)\b|\b(?:for\s+and\s+)?on\s+behalf\s+of\b"
    r"|\bauthori[sz]ed\s+(?:signat\w+|officer|representative)|\bsignatures?\b|\bsignator(?:y|ies)\b|\bsigned\s+by\b"
    r"|\bagreed\s+(?:and|to\s+and)\s+accepted\b|\backnowledged\s+and\s+agreed\b|_{8,}",
    re.IGNORECASE,
)
"""Words found where people sign."""
_BEFORE: Final = 450
_AFTER: Final = 220

# "In witness whereof ... this 14th day of April", "Done at Havana, this", "Signed this"
_ATTESTED: Final = re.compile(
    r"(?:\bin\s+(?:witness|testimony|faith)\s+(?:whereof|of\s+which|thereof)\b(?:[^;.]|\.(?=\S|\s[a-z,])|(?<=\bSt)\.){0,400}?"
    r"|(?:^|[\n.;:|\u201d\"]\s*)(?-i:\(?(?:Signed|SIGNED)(?:[^\S\n]+(?:and|AND)[^\S\n]+\w+)?\)?|Executed|EXECUTED|Done|DONE|Given|GIVEN|Agreed(?!\s+Minutes)|AGREED|Made\s+and\s+(?:signed|executed)|Subscribed|SUBSCRIBED|Sworn|SWORN|Accepted|ACCEPTED)\b(?:(?!\d{4})[^;.]|(?<=\bSt)\.){0,200}?"
    r"|\bthis\s+(?:[\w-]+\s+){1,6}?(?:\([^()\n]{3,60}\)\s*)?(?:is|was|has\s+been|have\s+been)\s+(?:duly\s+)?(?:executed|signed)\b[^;.]{0,120}?"
    r"|\bhereunto\s+[^;.]{0,120}?|\bwitness\s+(?:my|our|the)\s+hands?\b[^;.]{0,120}?"
    r"|\b(?:sworn|subscribed|acknowledged)\b[^;.]{0,60}\bbefore\s+me\b[^;.]{0,60}?"
    # "acknowledged before me by Jo Roe, Jr. on the"
    r"|\backnowledged?\s+before\s+me\b[^;]{0,120}?)"
    r"(?:\b(?:this|on|dated|date|of|the)[\s:,]+(?:this\s+|the\s+)?|\b(?:signed|executed)[\s:]+)[\[_\s]{0,20}"
    rf"{_WEEKDAY}$",
    re.IGNORECASE,
)
_NOTARY: Final = re.compile(r"\bon\s+(?:this\s+|the\s+|this\s+the\s+)?$", re.IGNORECASE)
_BEFORE_ME: Final = re.compile(r"[\s,]{1,4}before\s+me\b", re.IGNORECASE)
_AS_OF: Final = re.compile(
    r"\b(?:as\s+(?:of|from)|effective(?:\s+on)?|with\s+effect\s+(?:from|on)|commenc\w+\s+on)\s+(?:the\s+|this\s+)?[\[_\s]{0,20}$",
    re.IGNORECASE,
)
"""A date that a contract gives itself, whenever it was signed."""
_ANOTHER: Final = re.compile(
    r"\b(?:agreement|lease|contract|letter|deed|amendment|note|order|plan|report|invoice|proposal|schedule|filed|exhibit|"
    r"attorney|understanding|born|birth|expir\w+|effective|start|end|due|delivery|issue|revision|version|review|closing|completion|print(?:ed)?|"
    r"commencement|termination|distribution|cut-?off|determination|renewal|payment|maturity|record|hearing|application|update[d]?|modified|created|published|received|passed|adopted|resolutions?)"
    r"(?:[^\S\n]*,)?\s{1,4}\(?(?:dated?|on|date)[\s:]*(?:the\s+)?$",
    re.IGNORECASE,
)
"""A label for some other date: "Expiry Date:", "the Lease dated"."""

# "Trustees U/A/T of Russell Roe, Jr.; dated 2/9/67": the trust, not the signature
_TRUST: Final = re.compile(
    r"(?:\bU/A|\bu/t/a\b|\bU/D/T\b|\b(?:under|by)\s+(?:an?\s+|the\s+)?(?:trust|will|declaration|indenture)\b)"
    r"[^:]{0,120}\bdated\s*$|\btrust\s+dated\s*$",
    re.IGNORECASE,
)
_PAGE_HEAD: Final = re.compile(r"\s{1,20}(?:Page|PAGE)\b")
"""What follows the date at the top of each later page of a letter."""

_SENTENCE: Final = re.compile(r"(?:\b[a-z]{2,}[ \t,]+){6}")
# "Agreement signed at Vienna June 29, 2010", in the heading that a treaty series adds
_HEADED: Final = re.compile(
    r"\b(?:Agreement|Convention|Treaty|Protocol|Notes|Memorandum|Amendment)s?\s+(?:signed|exchanged)\s+at\s+"
    r"(?:[A-Z][\w.]+,?\s+){1,4}$|\n\s*(?:Signed|Done)\s+at\s+(?:[A-Z][\w.]+,?\s+){1,4}$"
)
_STACKED: Final = re.compile(r"\b(?:Date|DATE)D?\s*:\s*(?:Date|DATE)D?\s*:\s*$", re.IGNORECASE)
_ROUTED: Final = 3
"""This many dates in one row of a table show who passed a paper on, not who signed it."""
_BLOCK_SIGN: Final = re.compile(
    r"/s/|\\s\\|\bsignature\b|\(\s*signed\s*\)|\b(?-i:Signed|SIGNED)\b|_{8,}", re.IGNORECASE
)
_OFFICE: Final = re.compile(
    r"\b(?:Secretary|Minister|Under[\s-]?Secretary|Commissioner|Director|President|Chairman|Attorney|Administrator|"
    r"Treasurer|Governor|Counsel|Officer|Manager)\b"
)
_ALONE_BEFORE: Final = re.compile(
    r"(?:^|\n)[^\S\n]*(?:[A-Z][\w.-]+(?:\s[A-Z][\w.-]+){0,2},[^\S\n]+)?(?:the\s+)?$|[^\S\n]{3}$"
)
_PLACE: Final = re.compile(
    r"\n[^\S\n]*[A-Z][a-z][\w.-]+(?:\s[A-Z][\w.-]+){0,2},[^\S\n]+(?:the\s+)?$"
)
_ALONE_AFTER: Final = re.compile(r"\.?[^\S\n]*(?:\n|$|[^\S\n]{3}|\)\s)")
_NAME_AFTER: Final = re.compile(r"\.?\s+(?:[A-Z][\w.'\u2019-]+,?\s+){2,5}")
_CLOSING: Final = re.compile(
    r"\.?\s*(?:$|\n\s*(?:SCHEDULE|ANNEX|APPENDIX|EXHIBIT|Schedule|Annex|Appendix|Exhibit)\b)"
)
_SIGNED_UNDER: Final = re.compile(
    r"\.?\s{1,40}(?:/s/|\\s\\|\(\s*[Ss]igned\s*\)|_{8,}|For\s+(?:the|and\s+on\s+behalf)\b)"
)
_NAME_THEN_DATE: Final = re.compile(r"\s*\n[^\S\n]*[A-Z][^\n:]{2,60}[\s,]Date[^\S\n]*(?:\n|$)")
_SALUTATION: Final = re.compile(r"\s*(?:Dear|Sirs?|Madam|To|Gentlemen|Re)\b")
_REVISION: Final = re.compile(r"(?i:\b(?:rev(?:ision)?|version|form|page|ver)\b)[^\n]{0,20}$")
_LEFT_BLANK: Final = re.compile(r"_{3,}[^\S\n]*\n\s*$")
_LEADS_ON: Final = re.compile(
    r"(?:\b(?:by|on|to|in|into\s+force|until|from|of|after|before|than|and|or|between)|(?i:\bexpires?(?:\s+on)?|(?:updated|revised|published|printed|modified|received)(?:\s+on)?)):?\s+$"
)
# "Note No. 2 ... Buenos Aires, 11 April 2023, I have the honour": letters that make a treaty
_NOTE: Final = re.compile(r"(?:^|\n)[^\S\n]*(?:Note\s+)?No\.?\s*[1-9I]{1,3}\b")
_HONOUR: Final = re.compile(
    r"\.?\s*(?:Dear\b|(?:Your\s+)?Excellency|Sir|Madam|I\s+have\s+the\s+honou?r)\b"
)
# "September 29, 2004", then the address of the reader and "Dear Ms. Roe:"
_LETTER_OPENS: Final = re.compile(
    r"(?:^|\n)[^\S\n]*(?:Dear\s+[A-Z]|(?:Ladies|LADIES)\s+(?:and|AND)\s+(?:Gentlemen|GENTLEMEN)|(?:Gentlemen|Sirs?|Madam)\s*[:,])"
)
_LETTER_TOP: Final = 2500
_ADDRESS: Final = 1000
"""How far the greeting of a letter may stand below its date."""
_FORMAL_LETTER: Final = re.compile(r"\bhave\s+the\s+honou?r\s+to\b", re.IGNORECASE)
_COMPLIMENTS: Final = re.compile(r"\bpresents?\s+(?:its|their|his|her)\s+compl[ie]ments\b")
_AND_THEN: Final = re.compile(r",?\s+and\s+(?:(?:at|in)\s+)?(?:[A-Z]\w+\s+){1,3}on\s+(?:the\s+)?")
_HAS_LABEL: Final = re.compile(r"\b(?:Dated?|DATED?)\b")
_NEXT_COLUMN: Final = re.compile(r"[\s_|:.,;-]*(?:(?:Dated?|DATED?)[\s:_.-]*)?")
_LETTERHEAD: Final = 2000
_CLOSE_BY: Final = 250
_TAIL: Final = 0.6
"""A line such as "Dated: July 25, 1996." this far into the text needs no other sign."""


def signing_dates(text: str, dates: Sequence[DateMention]) -> frozenset[int]:
    """Return where each date begins that says when somebody signed."""
    found: list[int] = []
    routed = _routing_rows(text, dates)
    stacked = False  # whether two labels stand above two dates
    last_end = -1  # the end of the last signing date
    for number, mention in enumerate(dates):
        value = mention.value
        if value is None or value.month is None or number in routed:
            continue
        start, end = mention.start, mention.end
        # "Date: 1/26/2020 Date: 1/27/2020", "7/14/11     7/18/11": the next column
        beside = (
            0 <= last_end >= start - 120
            and ("\n" not in text[last_end:start] or stacked)
            and (
                _NEXT_COLUMN.fullmatch(text, last_end, start)
                or _AND_THEN.fullmatch(text, last_end, start)
            )
        )
        if beside or _is_signing(text, dates, number):
            found.append(start)
            last_end = end
            stacked = _STACKED.search(text, max(0, start - 60), start) is not None
    return frozenset(found)


def _routing_rows(text: str, dates: Sequence[DateMention]) -> set[int]:
    """Return the dates that stand in a row of three or more, with one label or none."""
    rows: set[int] = set()
    row = [0]
    for number in range(1, len(dates) + 1):
        if number < len(dates):
            gap = text[dates[number - 1].end : dates[number].start]
            if gap and not gap.strip(" \t|"):
                row.append(number)
                continue
        if len(row) >= _ROUTED:
            rows.update(row)
        row = [number]
    return rows


def _is_signing(text: str, dates: Sequence[DateMention], number: int) -> bool:
    start, end = dates[number].start, dates[number].end
    before = text[max(0, start - _BEFORE) : start]
    if _AS_OF.search(before[-60:]):
        return False
    if _ATTESTED.search(before):
        return not _ANOTHER.search(before[-60:])
    if start < _LETTERHEAD and _HEADED.search(before[-120:]):
        return True
    if _NOTARY.search(before[-20:]) and _BEFORE_ME.match(text, end):
        return True
    late = start > _TAIL * len(text)
    if _LEFT_BLANK.search(before[-60:]) and _HAS_LABEL.search(before[-90:]):
        return False  # "Date ______", then a date of the page itself
    if _LABEL.search(before[-120:]):
        if _ANOTHER.search(before[-60:]) or _TRUST.search(before[-160:]):
            return False
        return bool(
            _SIGN.search(before)
            or (late and _LINE_LABEL.search(before[-120:]))
            or (late and _SIGN.search(text, end, end + _AFTER))
        )
    if _under_label(text, dates, number):
        return bool(_SIGN.search(before) or late)
    year = dates[number].value
    return (
        year is not None
        and year.year is not None
        and year.day is not None
        and _in_block(text, start, end, before, late=late)
    )


def _opens_letter(text: str, end: int) -> bool:
    """Tell whether a greeting follows, with only an address and a subject between."""
    greeting = _LETTER_OPENS.search(text, end, end + _ADDRESS)
    return greeting is not None and not _SENTENCE.search(text, end, greeting.start())


def near_signature(text: str, start: int, end: int, value: object) -> bool:
    """Tell whether a whole date stands where people sign, whoever says that it is one."""
    if not isinstance(value, DateValue) or None in (value.year, value.month, value.day):
        return False
    before = text[max(0, start - _BEFORE) : start]
    if (
        _AS_OF.search(before[-60:])
        or _ANOTHER.search(before[-60:])
        or _LEADS_ON.search(before[-40:])
    ):
        return False
    return bool(_SIGN.search(before) or _SIGN.search(text, end, end + _AFTER))


def _under_label(text: str, dates: Sequence[DateMention], number: int) -> bool:
    """Tell whether "Date" follows, after the date of the next column if there is one."""
    end = dates[number].end
    for later in dates[number + 1 : number + 3]:
        if text[end : later.start].strip(" \t|_-\n") or later.start - end > 80:
            break
        end = later.end
    return _LABEL_AFTER.match(text, end) is not None


def _in_block(text: str, start: int, end: int, before: str, *, late: bool) -> bool:
    """Tell whether a date with no label stands among names and signatures."""
    if (
        _REVISION.search(before[-40:])
        or _LEADS_ON.search(before[-40:])
        or _TRUST.search(before[-160:])
        or _PAGE_HEAD.match(text, end)
    ):
        return False
    if _NAME_THEN_DATE.match(text, end) and _SIGN.search(before):
        return True
    own_line = _ALONE_BEFORE.search(before) is not None
    alone = _ALONE_AFTER.match(text, end) is not None
    signs = [m.start() for m in _BLOCK_SIGN.finditer(before)]
    # Where the dates have labels, a date without one is something else, such as a print date.
    if signs and alone and not _SENTENCE.search(before, signs[-1]):
        near = before[signs[-1] :]
        if not _HAS_LABEL.search(near) and (own_line or len(near) < _CLOSE_BY):
            return True
    if not own_line:
        return False
    if _HONOUR.match(text, end) and (
        _NOTE.search(before) or _FORMAL_LETTER.search(text, end, end + 1500)
    ):
        return True
    if alone and _NOTE.search(before) and _COMPLIMENTS.search(text, end, end + 300):
        return True  # a note from one embassy to another opens with these words
    if alone and start < _LETTER_TOP and _opens_letter(text, end):
        return True
    after = text[end : end + 160]
    closing = _CLOSING.match(after) is not None
    if (start < _LETTERHEAD and not closing) or _SALUTATION.match(after):
        return False
    if alone and _SIGNED_UNDER.match(after):
        return True
    placed = _PLACE.search(before) is not None and alone
    if _NAME_AFTER.match(after) and not _SENTENCE.search(after[:80]):
        # "26 May 2022 Jane Roe Secretary of State", "Brussels, 14 January 1983." then names
        return placed or (late and _OFFICE.search(after) is not None)
    offices = list(_OFFICE.finditer(before, len(before) - min(len(before), 200)))
    return (
        bool(offices)
        and alone
        and (late or closing)
        and not _HAS_LABEL.search(before[-200:])
        and not _SENTENCE.search(before, offices[-1].start())
    )
