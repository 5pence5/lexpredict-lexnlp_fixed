"""The limit which a constraint sets: ">=" and "$1,000,000" for "at least $1,000,000"."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from typing import NamedTuple

import regex as re

from lexnlp.extract.en.clause_spans import FINITE_VERB, iter_breaks, strip_span


class Limit(NamedTuple):
    operator: str  # ">=", "<=", ">", "<" or "=="
    span: tuple[int, int]
    value_type: str  # "duration", "money", "percent", "date", "number", "event" or "other"


_WORD = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen"
    r"|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|half|third|quarter|dozen)"
)
_WORDS = rf"{_WORD}(?:(?:[\s\-]+(?:and\s+)?){_WORD}s?)*"
_DIGITS = r"(?:\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?|\.\d+|\[[\s*●•_\w]{0,12}\]|_{2,})"
_ORDINAL_PART = (
    r"(?:hal(?:f|ves)|thirds?|quarters?|fourths?|fifths?|sixths?|sevenths?|eighths?|ninths?|tenths?|hundredths?)\b"
)
_NUMBER = rf"(?:(?:{_WORDS}|{_DIGITS})(?:[\s\-]+{_ORDINAL_PART}(?:\s*\(\s*\d+/\d+(?:th|rd|nd|st)?\s*\))?)?(?:\s*\(\s*{_DIGITS}\s*(?:%|percent)?\s*\)|\s*\(\s*{_WORDS}\s*\))?(?:st|nd|rd|th)?(?:\s+(?:hundred|thousand|million|billion))?)"
_UNIT = r"(?:(?:full|consecutive|calendar|business|working|banking|trading|contract|additional|successive|fiscal)[\s,]+){0,3}(?:seconds?|minutes?|hours?|days?|weeks?|fortnights?|months?|quarters?|years?)\b(?:['’](?=\s))?"
_MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\b\.?"
_CURRENCY = r"(?:US\$|U\.S\.\s*\$|C\$|A\$|HK\$|[$€£¥]|(?:USD|EUR|GBP|CAD|AUD|CHF|JPY|RMB|CNY)\b)"
_CURRENCY_NAME = r"(?:(?:U\.?S\.?|United\s+States|Canadian|Australian)\s+)?(?:dollars?|euros?|pounds?(?:\s+sterling)?|cents?|yen|francs?|USD|EUR|GBP|CAD|CHF|RMB)\b"

_MONEY = (
    rf"(?:{_CURRENCY}\s*{_DIGITS}(?:\s*(?:hundred|thousand|million|billion|[MmBbKk]\b))?(?:\s*\(\s*{_CURRENCY}[^()]{{1,30}}\))?"
    rf"|(?:{_NUMBER}\s+(?:and\s+\w+/\d+\s+)?{_CURRENCY_NAME})(?:\s*\(\s*{_CURRENCY}?\s*{_DIGITS}[^()]{{0,20}}\))?)"
)
_PERCENT = rf"(?:{_NUMBER}\s*(?:%|per\s?cent(?:age\s+points?)?\b|basis\s+points\b)(?:\s*\(\s*{_DIGITS}\s*%\s*\))?)"
_DATE = (
    rf"(?:(?:the\s+)?(?:\d{{1,2}}(?:st|nd|rd|th)?(?:\s+day)?(?:\s+of)?\s+{_MONTH}(?:,?\s+\d{{4}})?|{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s*\d{{4}})?|{_MONTH}\s+\d{{4}})"
    r"|\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}|\d{4}-\d{2}-\d{2})"
)
_DURATION = rf"(?:{_NUMBER}(?:\s*[-–]\s*|\s+)(?:\(\s*\d+\s*\)\s*)?{_UNIT}|(?:each|every|an?)\s+{_UNIT})"
_TIME = r"(?:(?:midnight|noon|\d{1,2}(?::\d{2})?\s*(?:a\.?m\b\.?|p\.?m\b\.?|o'clock)|\d{1,2}:\d{2})(?:\s*(?:\(?(?:Eastern|Central|Pacific|Mountain|local|ET|EST|EDT|CT|CST|PT|PST|GMT|UTC)(?:\s+(?:Standard\s+|Daylight\s+)?time)?\b\)?))?)"

RE_VALUE = re.compile(
    rf"(?P<money>{_MONEY})|(?P<percent>{_PERCENT})|(?P<date>{_DATE})|(?P<other>{_TIME})|(?P<duration>{_DURATION})|(?P<number>{_NUMBER})(?!\w)",
    re.IGNORECASE,
)
# "at least" and the number may be separated by "a total of", "the greater of", "an aggregate amount of"
RE_LEAD = re.compile(
    r"(?:(?:,|an?|the|any|its|total|aggregate|amounts?|sum|maximum|minimum|average|period|terms?|of|equal|to|at|least|most|about|approximately|on|such|prior|written|notice|in|cumulative|combined|more|less|than|is|be|shall|each|other|by)\b[\s,]*){0,7}",
    re.IGNORECASE,
)
RE_BACKWARD = re.compile(
    rf"(?:(?P<money>{_MONEY})|(?P<percent>{_PERCENT})|(?P<duration>{_DURATION})|(?P<date>{_DATE})|(?P<number>{_NUMBER}))(?P<unit>\s+per\s+\w+|\s+(?!or\b|and\b)[a-z]+){{0,2}}\s*,?\s*\(?$",
    re.IGNORECASE,
)

_AT_LEAST = re.compile(
    r"at least|(?:not|no|in no event)(?: be)? (?:less|lesser|fewer|earlier|sooner) than|not before|not prior to|(?:for |at )?(?:a )?minimum(?: of)?$|or (?:more|greater|later)|on or after|reaches"
    r"|greater than or equal|more than or equal"
)
_AT_MOST = re.compile(
    r"at most|(?:not|no|in no event)(?: be)? (?:more|greater|later|longer|more frequently) than|not after|not (?:to )?exceed|not exceeding|not in excess|(?:for )?(?:a )?maximum(?: of)?$|up to|within"
    r"|or (?:less|fewer|earlier)|on or (?:before|prior)|by\b|capped|limited|less than or equal|until no later"
)
_MORE = re.compile(r"more than|greater(?: than)?$|in excess|exceed|after|following|later than")
_LESS = re.compile(r"less(?:er)? than|fewer than|before|prior to|earlier than")
_EQUAL = re.compile(r"equal to|exactly|for a (?:period|term) of|one and only")
RE_NEGATED_EARLIER = re.compile(r"\b(?:not|never|in\s+no\s+(?:event|case)|nor)\b[^.;,]{0,60}$", re.IGNORECASE)
_NEGATION = {">": "<=", "<": ">=", ">=": "<", "<=": ">"}
_TIME_CUES = re.compile(r"(?:not |on or )?(?:after|before|prior to|following)$")
RE_EVENT_START = re.compile(
    r"\s+(?!(?:that|which|it|him|her|them|me|us)\b|the\s+(?:Court|court|tribunal)\b)(?=[\w\[(\"“])", re.IGNORECASE
)
RE_EVENT_END = re.compile(
    rf"\s+(?=(?:{FINITE_VERB}|and|or|but|if|unless|which|that|who|in\s+accordance|in\s+order|pursuant|as\s+(?:set|provided|defined)|for\s+(?:any|the\s+purpose)|with\s+respect|without|(?-i:to\s+[a-z]+)|in\s+(?:which|connection)|at\s+(?:which|the\s+same))\b)|\s*\(",
    re.IGNORECASE,
)


# "within ten (10) days after receipt" is one limit, and "after" only says when its days begin
RE_LIMITED_PERIOD = re.compile(
    r"\b(?:within|at least|at most|(?:no|not) (?:less|more|later|fewer|earlier) than|(?:less|more|fewer) than|up to|(?:minimum|maximum) of|exceed(?:s|ing)?)\s+"
    rf"(?:the\s+|an?\s+)?(?:(?:first|next)\s+)?(?:{_NUMBER}\s*)?{_UNIT}\s*$",
    re.IGNORECASE,
)


def _operator(phrase: str) -> str | None:
    for operator, pattern in ((">=", _AT_LEAST), ("<=", _AT_MOST), ("==", _EQUAL), (">", _MORE), ("<", _LESS)):
        if pattern.match(phrase):
            return operator
    return None


def find_limit(text: str, phrase: str, cue: tuple[int, int], sentence: tuple[int, int]) -> Limit | None:
    """
    :param text: the whole text
    :param phrase: the constraint in lower case, "at least"
    :param cue: its position
    :param sentence: bounds of its sentence
    :return: the limit, or None when nothing next to the phrase can be one
    """
    operator = _operator(phrase)
    if operator is None:
        return None
    stop = max(cue[1], min(sentence[1], len(text)))
    if phrase == "one and only":
        value = RE_VALUE.match(text, cue[1] + 1, stop)
        return Limit(operator, value.span(), "number") if value and value["number"] else None
    if phrase.startswith("or "):
        value = RE_BACKWARD.search(text, max(sentence[0], cue[0] - 90, 0), cue[0])
        return (
            Limit(operator, value.span(value.lastgroup if value.lastgroup != "unit" else _group(value)), _group(value))
            if value
            else None
        )

    before = text[max(sentence[0], cue[0] - 70) : cue[0]]
    if operator in "<>" and not _TIME_CUES.match(phrase) and RE_NEGATED_EARLIER.search(before):
        operator = _NEGATION[operator]  # "in no event shall the fee be less than"

    if _TIME_CUES.match(phrase) and RE_LIMITED_PERIOD.search(text, max(sentence[0], cue[0] - 120, 0), cue[0]):
        return None

    lead = RE_LEAD.match(text, cue[1] + 1, stop)
    for start in (cue[1] + 1, lead.end() if lead else cue[1]):
        value = RE_VALUE.match(text, start, stop)
        if value:
            kind = _group(value)
            if (phrase == "within" and kind == "number") or (phrase == "by" and kind not in ("date", "other")):
                return None
            if phrase == "following" and kind != "date":
                return None
            return Limit(operator, value.span(), kind)
    if phrase in (
        "by",
        "following",
        "on or before",
        "on or after",
        "on or prior to",
        "no later than",
        "not later than",
        "later than",
    ) or _TIME_CUES.match(phrase):
        event = _event(text, cue[1], stop)
        if event and (
            phrase not in ("by", "following")
            or re.match(
                r"(?:the\s+)?(?:close|end|expiration|termination|effective\s+date|closing|date)\b",
                text[event[0] : event[1]],
                re.IGNORECASE,
            )
        ):
            return Limit(operator, event, "event")
    return None


def _group(match: re.Match) -> str:
    return next(
        name for name in ("money", "percent", "date", "other", "duration", "number") if match.groupdict().get(name)
    )


def _event(text: str, start: int, stop: int) -> tuple[int, int] | None:
    if not RE_EVENT_START.match(text, start, stop):
        return None
    end = start
    for end, _ in iter_breaks(text, start, min(stop, start + 240)):
        if text[start:end].strip():
            break
    paired = re.match(
        r"\s*(?:and|or)/?(?:or)?\s+(?:after|before|during|following|upon|on)\b", text[start:end], re.IGNORECASE
    )
    if paired:
        start += paired.end()  # "prior to and after the Effective Date"
    limit = RE_EVENT_END.search(text, start + 2, end)
    if limit:
        end = limit.start()
    return strip_span(text, start, end)
