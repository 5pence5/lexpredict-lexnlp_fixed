"""
Dates given by their distance from another date: "the third anniversary of the Effective Date",
"within 10 business days after receipt of the invoice".

The date is computed if the text says when the anchor is, as in 'dated March 5, 2019 (the "Effective Date")'.
Distances are counted as calendars do: one month after January 31 is the last day of February.
"""

import calendar
import datetime
from collections.abc import Generator

import regex as re
from num2words import num2words

from lexnlp.extract.common.annotations.relative_date_annotation import RelativeDateAnnotation
from lexnlp.extract.en.date_grammar import DateMention, find_date_mentions
from lexnlp.extract.en.durations import get_duration_annotations

_ORDINALS = {num2words(number, ordinal=True): number for number in range(1, 100)}
_CARDINALS = {num2words(number): number for number in range(1, 100)}


def _alternatives(names) -> str:
    return "|".join(sorted(names, key=len, reverse=True)).replace("-", r"[\s\-]")


# "third (3rd) anniversary", "one (1) year anniversary", "six-month anniversary", "18 month anniversary"
ANNIVERSARY_RE = re.compile(
    rf"""
    (?<![\w\-])(?:
        (?:(?P<ordinal>{_alternatives(_ORDINALS)})|(?P<number>\d{{1,3}})\s?(?:st|nd|rd|th))
            (?:\s*\(\s*\d{{1,3}}\s?(?:st|nd|rd|th)?\s*\))?(?:[\s\-]+(?P<unit>year|month|annual|monthly))?
        |
        (?:(?P<ordinal>{_alternatives(_CARDINALS)})|(?P<number>\d{{1,3}}))
            (?:\s*\(\s*\d{{1,3}}\s*\))?[\s\-]*(?P<unit>year|month)
    )\s+anniversary(?:\s+date)?\s+(?:of|after|following|from)\s+""",
    re.IGNORECASE | re.VERBOSE,
)
# "the tenth (10th) business day after", "the 5th day following"
NUMBERED_UNIT_RE = re.compile(
    rf"""
    (?<![\w\-])(?:(?P<ordinal>{_alternatives(_ORDINALS)})|(?P<number>\d{{1,3}})\s?(?:st|nd|rd|th))
    (?:\s*\(\s*\d{{1,3}}\s?(?:st|nd|rd|th)?\s*\))?
    \s+(?:(?P<business>business|banking|working|trading)\s+|(?:calendar|consecutive|full)\s+)?
    (?P<unit>day|week|month|year)(?!\w)""",
    re.IGNORECASE | re.VERBOSE,
)
_DIRECTIONS = {
    "after": r"after|following|subsequent\s+to|from(?:\s+and\s+after)?",
    "before": r"before|prior\s+to|preceding|in\s+advance\s+of",
}
DIRECTION_RE = re.compile(
    rf"['’]?(?:\s+period)?(?:\s+(?:immediately|next|beginning|commencing))?\s+"
    rf"(?:(?P<after>{_DIRECTIONS['after']})|(?P<before>{_DIRECTIONS['before']})|(?P<of>of))\s+",
    re.IGNORECASE,
)
# "within 30 days of receipt", but not "30 days of vacation"
WITHIN_RE = re.compile(r"\bwithin\s+(?:(?:a\s+period\s+of|the|not\s+more\s+than|at\s+least)\s+)?$", re.IGNORECASE)

# "of" goes on with the anchor in "receipt of the invoice", while commas and new clauses end it
ANCHOR_RE = re.compile(r"(?=[\w\"“(\[$])(?:[^\s,.;:()]|\.(?=\w)|[^\S\n]|\n(?!\s*\n)){1,120}", re.IGNORECASE)
ANCHOR_END_RE = re.compile(
    r"\s+(?:and|or|shall|will|may|must|is|are|was|were|has|have|had|if|unless|until|at|provided|except|by\s+giving|"
    r"upon|then|but|when|whichever|as\s+(?:set|provided|defined|described))\b",
    re.IGNORECASE,
)

_QUOTED_TERM = r"[\"“”](?P<term>(?=[^\"“”]*(?:Date|Closing|Day|Deadline)\b)[A-Z][^\"“”]{1,50}?)[,.]?[\"“”]"
# March 5, 2019 (the "Effective Date")
TERM_AFTER_DATE_RE = re.compile(rf"\s*,?\s*[(\[][^()\"“”]{{0,60}}{_QUOTED_TERM}")
# "Effective Date" means March 5, 2019; Effective Date: March 5, 2019
TERM_BEFORE_DATE_RE = re.compile(
    rf"(?:{_QUOTED_TERM}\s*[)\]]?,?\s*(?:(?:shall|will)\s+)?(?:mean|means|be|is)\s*[:,]?\s*(?:the\s+date\s+of\s+)?"
    rf"|(?<=(?:^|\n)[^\S\n]*(?:the\s+)?)(?P<term>(?:[A-Z][\w\-]*[^\S\n]+){{1,4}}?Date)\s*:\s*)$",
)
AGREEMENT_DATE_RE = re.compile(
    r"\b(?:dated|made|entered\s+into|effective|executed)\b[^.;\n]{0,40}?\b(?:as\s+of|on|this|the|dated)?\s*(?:the\s+)?$",
    re.IGNORECASE,
)
# The date of the document itself
OWN_DATE_RE = re.compile(
    r"(?:the\s+)?(?:date\s+(?:hereof|(?:first\s+)?(?:set\s+forth\s+|written\s+)?above|"
    r"of\s+this\s+(?:\w+\s+)?(?:agreement|contract|lease|amendment|note))|execution\s+hereof)(?!\w)",
    re.IGNORECASE,
)
# "pursuant to the Underwriting Agreement, dated ...", "dated ..., as amended": the date of another document
OTHER_DOCUMENT_BEFORE_RE = re.compile(
    r"\b(?:that\s+certain|those\s+certain|pursuant\s+to|under|amended\s+by|(?-i:the\s+agreement\s+dated))\b[^.]*$",
    re.IGNORECASE,
)
OTHER_DOCUMENT_AFTER_RE = re.compile(r"[\s,]*(?:\(?as\s+)?(?:previously\s+)?amended\b", re.IGNORECASE)
THIS_DOCUMENT_RE = re.compile(r"\bthis\b", re.IGNORECASE)
MAX_AGREEMENT_DATE_POSITION = 5000


class _Anchors:
    """
    The dates of a document by where they are written and by the terms defined for them.
    """

    def __init__(self, text: str, mentions: list[DateMention]) -> None:
        self.text = text
        # A year which is a guess gives no date to count from
        self.mentions = {m.coords[0]: m for m in mentions if not m.implied_parts}
        self.by_term: dict[str, datetime.date | None] = {}
        self.own_date: datetime.date | None = None
        names_others = False
        for mention in self.mentions.values():
            date = _to_date(mention.date)
            start, end = mention.coords
            before = text[max(0, start - 150) : start]
            for match in (TERM_AFTER_DATE_RE.match(text, end), TERM_BEFORE_DATE_RE.search(before)):
                if match:
                    term = re.sub(r"\s+", " ", match.group("term"))
                    # Two dates for one term: which of them is meant is not known
                    self.by_term[term] = date if self.by_term.get(term, date) == date else None
            if not self.own_date and start < MAX_AGREEMENT_DATE_POSITION and AGREEMENT_DATE_RE.search(before):
                if OTHER_DOCUMENT_BEFORE_RE.search(before) or OTHER_DOCUMENT_AFTER_RE.match(text, end):
                    names_others = True
                # Where other documents were named, only "this agreement" is sure to be the document itself
                elif not names_others or THIS_DOCUMENT_RE.search(before):
                    self.own_date = date
        terms = "|".join(re.escape(term).replace(r"\ ", r"\s+") for term in sorted(self.by_term, key=len, reverse=True))
        # "the Effective Date of the Merger" is another date
        self.term_re = re.compile(
            rf"(?:(?:the|such|said|its)\s+)?(?:date\s+of\s+the\s+)?(?P<term>{terms})(?!\w|\s+of\b)"
            if terms
            else r"(?!)"
        )

    def find(self, position: int) -> tuple[tuple[int, int], datetime.date | None] | None:
        """
        :return: the coordinates of the anchor which starts at the position, and its date if it is known
        """
        if mention := self.mentions.get(position):
            return (position, mention.coords[1]), _to_date(mention.date)
        if match := self.term_re.match(self.text, position):
            return match.span(), self.by_term[re.sub(r"\s+", " ", match.group("term"))]
        if match := OWN_DATE_RE.match(self.text, position):
            return match.span(), self.own_date
        match = ANCHOR_RE.match(self.text, position)
        if not match:
            return None
        end = match.end()
        if stop := ANCHOR_END_RE.search(self.text, position, end):
            end = stop.start()
        end = position + len(self.text[position:end].rstrip())
        return ((position, end), None) if end > position else None


def _to_date(date: datetime.date) -> datetime.date:
    return date.date() if isinstance(date, datetime.datetime) else date


def _add_months(date: datetime.date, months: int) -> datetime.date:
    year, month = divmod(date.year * 12 + date.month - 1 + months, 12)
    return datetime.date(year, month + 1, min(date.day, calendar.monthrange(year, month + 1)[1]))


def _add_business_days(date: datetime.date, days: int) -> datetime.date:
    step = datetime.timedelta(days=1 if days > 0 else -1)
    for _ in range(abs(days)):
        date += step
        while date.weekday() >= 5:
            date += step
    return date


def add_offset(date: datetime.date, offset: dict[str, int], direction: str) -> datetime.date | None:
    """
    Count from a date, with the longest unit first.
    :param offset: whole numbers by unit: "year", "quarter", "month", "week", "day", "business day"
    :param direction: "after" or "before"
    :return: None if the date is out of range or a unit is not known
    """
    sign = -1 if direction == "before" else 1
    months = {"year": 12, "annum": 12, "quarter": 3, "month": 1}
    days = {"week": 7, "day": 1}
    if offset.keys() - months.keys() - days.keys() - {"business day"}:
        return None
    try:
        date = _add_months(date, sign * sum(offset.get(unit, 0) * size for unit, size in months.items()))
        date += sign * datetime.timedelta(days=sum(offset.get(unit, 0) * size for unit, size in days.items()))
        return _add_business_days(date, sign * min(offset.get("business day", 0), 100_000))
    except (ValueError, OverflowError):
        return None


def _get_number(match: re.Match) -> int:
    word = re.sub(r"[\s\-]+", "-", (match.group("ordinal") or "").lower())
    return _ORDINALS.get(word) or _CARDINALS.get(word) or int(match.group("number") or 0)


def _find_offsets(text: str) -> Generator[tuple[int, int, dict[str, int], str]]:
    """
    :return: tuples of the start, the position of the anchor, the distance and its direction
    """
    for match in ANNIVERSARY_RE.finditer(text):
        number = _get_number(match)
        unit = "month" if (match.group("unit") or "").lower().startswith("month") else "year"
        yield match.start(), match.end(), {unit: number}, "after"

    for match in NUMBERED_UNIT_RE.finditer(text):
        # "the first day of the month" is not counted from anything
        direction = DIRECTION_RE.match(text, match.end())
        if direction and not direction.group("of"):
            unit = "business day" if match.group("business") else match.group("unit").lower()
            found = "before" if direction.group("before") else "after"
            yield match.start(), direction.end(), {unit: _get_number(match)}, found

    for duration in get_duration_annotations(text):
        direction = DIRECTION_RE.match(text, duration.coords[1])
        if not direction:
            continue
        start = duration.coords[0]
        if direction.group("of") and not WITHIN_RE.search(text[max(0, start - 40) : start]):
            continue
        amounts = duration.value_dict or {}
        if not amounts or any(amount != int(amount) or amount < 0 for amount in amounts.values()):
            continue
        yield (
            start,
            direction.end(),
            {unit: int(amount) for unit, amount in amounts.items()},
            "before" if direction.group("before") else "after",
        )


def get_relative_date_annotations(text: str) -> Generator[RelativeDateAnnotation]:
    """
    Find dates given by their distance from a date or an event, in the order of the text.
    """
    offsets = sorted(_find_offsets(text), key=lambda found: found[:2])
    if not offsets:
        return
    anchors = _Anchors(text, find_date_mentions(text))
    last_end = 0
    for start, position, offset, direction in offsets:
        anchor = anchors.find(position)
        if not anchor or start < last_end:
            continue
        anchor_coords, anchor_date = anchor
        last_end = position
        yield RelativeDateAnnotation(
            coords=(start, anchor_coords[1]),
            text=text[start : anchor_coords[1]],
            offset=offset,
            direction=direction,
            anchor_text=text[slice(*anchor_coords)],
            anchor_coords=anchor_coords,
            anchor_date=anchor_date,
            date=add_offset(anchor_date, offset, direction) if anchor_date else None,
        )


def get_relative_date_annotation_list(text: str) -> list[RelativeDateAnnotation]:
    return list(get_relative_date_annotations(text))
