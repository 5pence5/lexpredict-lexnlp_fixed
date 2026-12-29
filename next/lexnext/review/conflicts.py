# ruff: noqa: RUF001
"""Checks for a contract that says two different things."""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import date
from decimal import Decimal
from typing import Final

from lexnext.core.values import DateValue, DurationValue

from .contract import EVERYONE, Contract, Sentence, rx
from .model import Point, Quote

# -- words and figures ----------------------------------------------------------

_ONES: Final = {
    word: n
    for n, word in enumerate(
        re.findall(
            r"\w+",
            "zero one two three four five six seven eight nine ten eleven twelve thirteen"
            " fourteen fifteen sixteen seventeen eighteen nineteen",
        )
    )
}
_TENS: Final = {
    word: 10 * n
    for n, word in enumerate(
        re.findall(r"\w+", "twenty thirty forty fifty sixty seventy eighty ninety"), start=2
    )
} | {"fourty": 40}
_SCALES: Final = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
_NUMBER_WORD: Final = "|".join([*_ONES, *_TENS, "hundred", *_SCALES])
_BOTH: Final = rx(
    rf"""(?<![\w-])(?P<words>(?:{_NUMBER_WORD})(?:(?:\s+and\s+|\s*-\s*|\s*,\s*
        |\s+)(?:{_NUMBER_WORD})){{0,11}})
    (?P<unit>(?:\s+(?:U\.?\s?S\.?|United\s+States|Canadian|Australian))?\s+(?:dollars|pounds
        |euros?|percent|per\s+cent))?
    \s*\(\s*(?P<sign>(?:US|U\.S\.|CA?|A
        |HK)?\s?[$£€]\s?)?(?P<figure>\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?)
    \s*(?P<scale>thousand|million|billion|[MK](?![a-z]))?\s*(?P<percent>%|percent)?\s*\)"""
)
_BEFORE: Final = rx(
    r"(?:\bpoint|\band|\b(?:section|clause|article|schedule|exhibit|part|item|phase"
    r"|year|table|annex|appendix|step|figure)|[\w-])\s*$"
)


def read_words(words: str) -> int | None:
    """Return the number that English words spell, or ``None`` when they spell none.

    >>> read_words("two hundred and fifty thousand")
    250000
    """
    total = group = 0
    last = 0  # the size of the last word, to refuse "five six"
    for word in re.findall(r"[a-z]+", words.lower()):
        if word == "and":
            continue
        if word == "hundred":
            if not 0 < group < 100:
                return None
            group, last = group * 100, 100
        elif word in _SCALES:
            if not group:
                return None
            total, group, last = total + group * _SCALES[word], 0, 1000
        elif word in _TENS:
            if group % 100:
                return None
            group, last = group + _TENS[word], 10
        elif word in _ONES:
            if group % 10 or (last == 10 and _ONES[word] > 9) or (last == 1):
                return None
            if last == 10 and _ONES[word] == 0:
                return None
            group, last = group + _ONES[word], 1
        else:
            return None
    return total + group


def words_and_figures(contract: Contract) -> Iterator[Point]:
    """Find "sixty (30) days"."""
    for match in _BOTH.finditer(contract.text):
        said = read_words(match["words"])
        if said is None:
            continue
        lead = contract.text[max(0, match.start() - 24) : match.start()]
        if re.search(r"\b(?:point|and|hundred|thousand|million|half|quarter)[\s,-]*$", lead, re.I):
            continue  # the start of the number was not read
        if re.search(
            r"\b(?:half|quarters?|thirds?|fourths?|fifths?|eighths?|tenths?|hundredths?)\s+of\s+$",
            lead,
            re.I,
        ):
            continue  # "one half of one percent (0.5%)"
        figure = Decimal(match["figure"].replace(",", ""))
        scale = (match["scale"] or "").lower()
        figure *= {"k": 1_000, "m": 1_000_000}.get(scale, _SCALES.get(scale, 1))
        if figure == said or _is_label(contract.text, match):
            continue
        if not scale and any(figure * size == said for size in _SCALES.values()):
            continue  # "five million ($5)" in a table headed "in millions"
        if int(figure) == said and figure != int(figure) and not match["sign"]:
            continue  # "five (5.0)" and "one (1.5)" are read elsewhere
        start = max(contract.text.rfind("\n", 0, match.start()) + 1, match.start() - 160)
        sentence = contract.sentence_at(match.start())
        quote = (
            contract.quote_near(
                sentence, match.start() - sentence.start, match.end() - sentence.start
            )
            if sentence
            else contract.quote(start, match.end())
        )
        words = " ".join(match["words"].split())
        yield Point(
            check="words_and_figures",
            group="contradiction",
            title=f"The words say {words.lower()}, the figures say {_figure(match)}.",
            why="One of the two is a mistake. Courts often let the words win.",
            quotes=(quote,),
            sure=said != 1 or bool(match["sign"]),
            weight=85,
        )


def _figure(match: re.Match[str]) -> str:
    parts = (
        match["sign"],
        match["figure"],
        match["scale"] and f" {match['scale']}",
        match["percent"],
    )
    return "".join(p.strip() if i != 2 else p for i, p in enumerate(parts) if p)


def _is_label(text: str, match: re.Match[str]) -> bool:
    """Tell "Schedule One (2)" and a list number from a repeated figure."""
    if re.search(
        r"\b(?:section|clause|article|schedule|exhibit|part|item|phase|table|annex|appendix|step"
        r"|figure|note|footnote)\s*$",
        text[max(0, match.start() - 14) : match.start()],
        re.I,
    ):
        return True
    small = not match["sign"] and not match["percent"] and not match["unit"]
    after = text[match.end() : match.end() + 24]
    # "at least one (2) the Buyer ...": a list, not a count of something
    return small and not re.match(
        r"['\u2019]?s?\s*[\])]?\s*-?\s*(?:additional|successive|consecutive|calendar"
        r"|business|working|full|further|prior"
        r"|more|equal|separate|days?|weeks?|months?|years?|hours?|minutes?|copies"
        r"|originals?|times?|percent"
        r"|per\s*cent|shares?|units?|quarters?|installments?|instalments?|members?"
        r"|counterparts?|persons?"
        r"|dollars|pounds|euros?|[a-z]+s\b)",
        after,
        re.I,
    )


# -- law and courts ---------------------------------------------------------------

_PLACE: Final = r"(?-i:[A-Z][A-Za-z.]+(?:\s+(?:and\s+(?=Wales\b))?[A-Z][A-Za-z.]+){0,3})"
_LAW: Final = rx(
    rf"""\b(?:govern(?:ed|s)?|constru(?:ed|es?)|interpret(?:ed)?)\b[^.;]{{0,200}}?
    (?:\blaws?\s+(?:and\s+\w+\s+)?(?:of|in\s+force\s+in)\s+(?:the\s+)?
       (?:(?:State|Commonwealth|Province|Republic|People['’]s\s+Republic
           |Kingdom)\s+of\s+)?(?:the\s+)?(?P<a>{_PLACE})
      |\b(?P<b>(?-i:English|Scottish|Scots|Irish|Swiss|German|French|Dutch|Delaware
          |New\s+York|California|Texas))\s+law\b)"""
)
_ABOUT_IT: Final = rx(
    r"""\b(?:this|the)\s+(?:\w+\s+){0,3}?(?:agreement|contract|lease|licen[cs]e|deed|terms
        |note|warrant|guarant(?:y|ee)|undertaking|letter|appointment|engagement)\b
    |^\W*(?:it|governing\s+law)\b"""
)
_PART_ONLY: Final = rx(
    r"""\b(?:except|to\s+the\s+extent|with\s+respect\s+to|as\s+regards|in\s+the\s+case\s+of
        |solely|other\s+than
    |arbitra\w+|award|patents?|trade\s?marks?|intellectual\s+property|real\s+property|escrow
        |if\s+(?:the|you|a|any))\b"""
)
_SAME: Final = {
    "english": "england",
    "england and wales": "england",
    "scottish": "scotland",
    "scots": "scotland",
    "irish": "ireland",
    "swiss": "switzerland",
    "german": "germany",
    "french": "france",
    "dutch": "netherlands",
    "u.s.a.": "united states",
    "usa": "united states",
    "united states of america": "united states",
    "united states": "united states",
    "prc": "china",
    "peoples republic of china": "china",
    "ny": "new york",
}
_WIDE: Final = frozenset({"united states", "european union", "united kingdom"})
"""A country beside one of its own states is no contradiction."""


_IF_ELSEWHERE: Final = rx(
    r"\b(?:if|where)\b[^.;]{0,200}\b(?:additional|special|following)\s+(?:\w+\s+)?"
    r"(?:provisions?|terms?)\s+(?:will|shall)\s+apply\b"
)
"""Rules that apply only to a party from a certain place."""


def governing_laws(contract: Contract) -> Iterator[Point]:
    """Find two sentences that put the contract under different laws."""
    found: dict[str, list[tuple[Sentence, re.Match[str]]]] = {}
    for sentence, match in contract.having(_LAW):
        if not _ABOUT_IT.search(sentence.text[: match.end()]):
            continue
        if _IF_ELSEWHERE.search(contract.text, max(0, sentence.start - 500), sentence.start):
            continue
        if _PART_ONLY.search(sentence.text) or contract.attachment_at(sentence.start):
            continue
        place = _place(match["a"] or match["b"])
        if place and place not in _WIDE:
            found.setdefault(place, []).append((sentence, match))
    if len(found) < 2:
        return
    firsts = [items[0] for items in found.values()]
    names = [" ".join((m["a"] or m["b"]).split()).title() for _, m in firsts]
    yield Point(
        check="governing_law_conflict",
        group="contradiction",
        title=f"Two governing laws: {' and '.join(names[:3])}.",
        why="Unless each covers a different part of the contract, it is unclear which law applies.",
        quotes=tuple(contract.quote_around(s, *m.span()) for s, m in firsts[:3]),
        weight=90,
    )


def _place(name: str) -> str:
    plain = " ".join(re.sub(r"[^a-z. ]", " ", name.lower()).split()).strip(" .")
    plain = re.sub(
        r"\s+(?:without|with|and|excluding|as|applicable|usa|u\.s\.a?|united states.*)$", "", plain
    )
    return _SAME.get(plain, plain)


_COURTS_ONLY: Final = rx(
    r"""\bexclusive(?:ly)?\s+(?:\w+\s+){0,3}?(?:jurisdiction|venue)\b|\b(?:jurisdiction
        |venue)\b[^.;]{0,80}\bexclusive(?:ly)?\b
    |\bexclusively\s+(?:in|by|before)\s+(?:the\s+)?(?:\w+\s+){0,4}courts?\b"""
)
_NOT_ONLY: Final = rx(r"\bnon-?\s?exclusive|\bnot\s+(?:be\s+)?exclusive")
_ARBITRATED: Final = rx(
    r"""\b(?:any|all|every|each)\s+(?:\w+[\s,]+){0,8}?(?:disputes?|controvers(?:y|ies)
        |claims?|differences?)\b[^.;]{0,260}?
    \b(?:shall|will|must)\s+(?:\w+\s+){0,4}?(?:be\s+)?(?:\w+\s+){0,3}?(?:settled|resolved
        |determined|decided|submitted|referred)\b[^.;]{0,80}?\barbitrat\w+"""
)
_ROOM: Final = rx(
    r"""\b(?:arbitra\w+|award|injuncti\w+|equitable|interim|enforce\w*\s+(?:any|the|an)
        |subject\s+to|except|without\s+prejudice|in\s+aid)\b"""
)


def courts_and_arbitration(contract: Contract) -> Iterator[Point]:
    """Find disputes that go only to a court in one place and to arbitration in another."""
    courts = [
        (s, m)
        for s, m in contract.having(_COURTS_ONLY)
        if not _NOT_ONLY.search(s.text)
        and not _ROOM.search(s.text)
        and re.search(r"\bcourts?\b", s.text, re.I)
        and not contract.attachment_at(s.start)
    ]
    panels = [
        (s, m)
        for s, m in contract.having(_ARBITRATED)
        if not re.search(
            r"\b(?:may|except|other\s+than|if\s+both|mutual(?:ly)?\s+agree)\b", s.text, re.I
        )
        and not contract.attachment_at(s.start)
    ]
    if not courts or not panels:
        return
    yield Point(
        check="courts_and_arbitration",
        group="contradiction",
        title="One clause sends disputes only to the courts, another to arbitration.",
        why="Check that the contract says which disputes go where.",
        quotes=(
            contract.quote_around(courts[0][0], *courts[0][1].span()),
            contract.quote_around(panels[0][0], *panels[0][1].span()),
        ),
        sure=False,
        weight=60,
    )


# -- dates ------------------------------------------------------------------------

_FROM: Final = rx(
    r"\b(?:commenc\w+|beginning|begins?|starting|starts?|from|effective)\b[\w\s,]{0,30}$"
)
_TO: Final = rx(
    r"\b(?:ending|ends?|expir\w+|through|until|terminat\w+|conclud\w+|to|till)\b[\w\s,]{0,30}$"
)
_FOR: Final = rx(r"\b(?:period|term)\s+of\s*$|\bfor\s+(?:an?\s+)?(?:initial\s+)?$|\ba\s*$")
_IN_MONTHS: Final = {"month": 1, "quarter": 3, "year": 12}


def term_dates(contract: Contract) -> Iterator[Point]:
    """Find "three years from 1 January 2020 to 31 December 2021"."""
    result = contract.result
    dates = [
        e
        for e in result.of_kind("date")
        if isinstance(e.value, DateValue) and e.kind != "date.signature"
    ]
    lengths = [
        e
        for e in result.of_kind("duration")
        if isinstance(e.value, DurationValue) and e.value.unit in _IN_MONTHS
    ]
    text = contract.text
    for sentence in contract.sentences:
        inside = [d for d in dates if sentence.start <= d.start and d.end <= sentence.end]
        if len(inside) != 2:
            continue
        first, last = inside
        begins, ends = _whole(first.value), _whole(last.value)
        if not (begins and ends) or last.start - first.end > 90:
            continue
        if not _FROM.search(text[max(sentence.start, first.start - 60) : first.start]):
            continue
        between = text[first.end : last.start]
        if not _TO.search(between) or re.search(
            r"\b(?:earlier|later|and\s+from|extend\w*)\b", between, re.I
        ):
            continue
        if ends < begins:
            yield Point(
                check="term_dates",
                group="contradiction",
                title="The period ends before it begins.",
                why="One of the two dates is probably a mistake.",
                quotes=(
                    contract.quote_around(
                        sentence, first.start - sentence.start, last.end - sentence.start
                    ),
                ),
                weight=80,
            )
            continue
        near = [
            d
            for d in lengths
            if sentence.start <= d.start
            and first.start - 90 <= d.end <= first.start
            and _FOR.search(text[max(sentence.start, d.start - 40) : d.start])
        ]
        if len(near) != 1:
            continue
        value = near[0].value
        assert isinstance(value, DurationValue)  # noqa: S101 - checked above
        months = float(value.count) * _IN_MONTHS[value.unit]
        real = (ends - begins).days / 30.4375
        gap = abs(real - months)
        if gap < 0.6:
            continue
        yield Point(
            check="term_dates",
            group="contradiction",
            title=f"The period is given as {_flat(near[0].text)}, "
            f"but the dates are {_length(real)} apart.",
            why="Either the length or one of the dates is probably a mistake.",
            quotes=(
                contract.quote_around(
                    sentence, near[0].start - sentence.start, last.end - sentence.start
                ),
            ),
            sure=gap > 1.5,
            weight=80,
        )


def _whole(value: object) -> date | None:
    if not isinstance(value, DateValue) or value.year is None:
        return None
    if value.month is None or value.day is None:
        return None
    try:
        return date(value.year, value.month, value.day)
    except ValueError:
        return None


def _length(months: float) -> str:
    if months >= 23.5:
        years = round(months / 12, 1)
        return f"about {years:g} years"
    return f"about {round(months, 1):g} months"


def _flat(text: str) -> str:
    return " ".join(text.split())


# -- two time limits for one thing ------------------------------------------------

_INVOICE: Final = rx(r"\binvoices?\b")
_PAY: Final = rx(r"\b(?:pay|paid|payable|payments?|remit\w*|settle[ds]?|due)\b")
_NOT_MAIN: Final = rx(
    r"""\b(?:disput\w+|interest|late|overdue|refund\w*|reimburs\w+|terminat\w+|suspend\w*
        |fails?|failure|object\w*|audit\w*|final|expenses?|error|adjust\w*|withh\w+
        |credit\w*|correct\w*|discount\w*)\b"""
)


def payment_periods(contract: Contract) -> Iterator[Point]:
    """Find two different times to pay an invoice."""
    found: dict[tuple[str, str], tuple[Sentence, int, int, frozenset[str]]] = {}
    for item in contract.result.of_kind("deadline"):
        value = item.value
        offset = getattr(value, "offset", None)
        if not isinstance(offset, DurationValue) or getattr(value, "role", "") != "payment":
            continue
        if getattr(value, "relation", "") not in {"after", "within"}:
            continue
        sentence = contract.sentence_at(item.start)
        if sentence is None or contract.attachment_at(item.start):
            continue
        near = contract.text[
            max(sentence.start, item.start - 160) : min(sentence.end, item.end + 80)
        ]
        if not (_INVOICE.search(near) and _PAY.search(near)) or _NOT_MAIN.search(sentence.text):
            continue
        payer = contract.first_meant(sentence.start, item.start)
        key = (str(offset.count.normalize()), offset.unit)
        found.setdefault(
            key, (sentence, item.start - sentence.start, item.end - sentence.start, payer)
        )
    if len(found) != 2:
        return
    (a, b) = found.values()
    if a[0] is b[0] or (a[3] and b[3] and a[3] != b[3] and EVERYONE not in a[3] | b[3]):
        return
    lengths = [_flat(s.text[i:j]) for s, i, j, _ in (a, b)]
    quotes: tuple[Quote, ...] = tuple(contract.quote_around(s, i, j) for s, i, j, _ in (a, b))
    yield Point(
        check="payment_periods",
        group="contradiction",
        title=f"Two times to pay an invoice: “{lengths[0]}” and “{lengths[1]}”.",
        why="They may cover different invoices. If not, it is unclear when payment is late.",
        quotes=quotes,
        sure=False,
        weight=65,
    )
