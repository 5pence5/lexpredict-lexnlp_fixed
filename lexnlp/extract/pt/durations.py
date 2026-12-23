"""Durations in Portuguese.

- Digits, words or both: ``30 dias``, ``dois anos``, ``30 (trinta) dias úteis``, ``trinta (30) dias``, ``um ano e meio``;
- parts in falling order are one duration: ``2 anos e 6 meses``;
- periods named by one word: ``biênio`` / ``biénio`` (2 years), ``semestre`` (6 months), ``quinzena`` (15 days).

``duration_type`` is the unit as written and ``duration_type_en`` its English name, as in the German extractor.
``value_dict`` has English names too. Units without an English counterpart in LexNLP are converted: "um semestre" is
6 months. Business days have the English name "business day", and ``duration_days`` counts five to the week, without holidays.

Ages ("18 anos de idade"), times of the day ("às 14 horas") and the days of a date ("aos 5 dias do mês de março") are
not durations.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Iterator
from decimal import Decimal
from fractions import Fraction
from typing import Final

import regex as re

from lexnlp.extract.common.annotations.duration_annotation import DurationAnnotation
from lexnlp.extract.pt.number_words import QUANTITY_PTN, compile_with_numbers, parse_quantity

BUSINESS_DAY: Final = "business day"

# The values of the English and the German parser
_DURATION_DAYS: Final = {
    "second": Fraction(1, 60 * 60 * 24),
    "minute": Fraction(1, 60 * 24),
    "hour": Fraction(1, 24),
    BUSINESS_DAY: Fraction(7, 5),
    "day": Fraction(1),
    "week": Fraction(7),
    "month": Fraction(30),
    "quarter": Fraction(365, 4),
    "year": Fraction(365),
}

# Portuguese unit: English unit and how many of them
_UNITS: Final = {
    "segundo": ("second", 1),
    "minuto": ("minute", 1),
    "hora": ("hour", 1),
    "dia": ("day", 1),
    "semana": ("week", 1),
    "quinzena": ("day", 15),
    "mês": ("month", 1),
    "mes": ("month", 1),
    "bimestre": ("month", 2),
    "trimestre": ("quarter", 1),
    "quadrimestre": ("month", 4),
    "semestre": ("month", 6),
    "ano": ("year", 1),
    "década": ("year", 10),
    "decada": ("year", 10),
}
# These say how long they are without a number in front of them.
_PERIOD_PTN: Final = r"(?:bi|tri|quadri|quinqu|qüinqü|sex|set|dec)[êeé]nios?"
_PERIOD_YEARS: Final = (("bi", 2), ("tri", 3), ("quadri", 4), ("qu", 5), ("qü", 5), ("sex", 6), ("set", 7), ("dec", 10))

_UNIT_PTN: Final = (
    r"(?:quadrimestres?|trimestres?|bimestres?|semestres?|quinzenas?|segundos?|minutos?|semanas?|d[ée]cadas?"
    r"|meses|m[êe]s|horas?|dias?|anos?)"
)
_BUSINESS_PTN: Final = r"[úu]teis|[úu]til"
_KIND_PTN: Final = (
    rf"(?:{_BUSINESS_PTN}|corridos?|correntes?|consecutiv[oa]s?|seguid[oa]s?|ininterrupt[oa]s?|sucessiv[oa]s?|complet[oa]s?"
    r"|de\s+calendário|naturais|letivos?|lectivos?)"
)
_PREFIX_PTN: Final = (
    r"(?:aproximadamente|cerca\s+de|no\s+m[ií]nimo(?:\s+de)?|no\s+m[áa]ximo(?:\s+de)?|pelo\s+menos|até|aprox\.?)"
)

DURATION_PTN_RE = compile_with_numbers(
    rf"""
    (?:(?<!\w)(?P<prefix>{_PREFIX_PTN})\s+)?
    (?P<text>
        (?P<num>{QUANTITY_PTN}|(?<!\w)meia(?=\s+hora))\s+
        (?:(?P<unit>{_UNIT_PTN})(?!\w)(?:\s+(?P<kind>{_KIND_PTN})(?!\w))?(?P<half>\s+e\s+mei[oa](?!\w))?
          |(?P<period>{_PERIOD_PTN})(?!\w))
      | (?<!\w)(?P<period>{_PERIOD_PTN})(?!\w|\s*(?:de\s+)?\d)
    )
    """,
    re.VERBOSE,
)

_AFTER_NOT_DURATION_RE = re.compile(r"\s+(?:de\s+idade(?!\w)|do\s+m[êe]s(?!\w))", re.IGNORECASE)
_AGE_BEFORE_RE = re.compile(
    r"(?<!\w)(?:(?:maior|menor)(?:es)?\s+de|idade\s+(?:m[íi]nima\s+|m[áa]xima\s+)?(?:de|entre|superior\s+a|inferior\s+a|igual\s+a))\s+$",
    re.IGNORECASE,
)
_CLOCK_BEFORE_RE = re.compile(r"(?<!\w)(?:às|as|das)\s+$", re.IGNORECASE)
_WORD_BEHIND_RE = re.compile(r"\s+(?!(?:e|a|ou|de|para|por|em|após|antes|depois)\b)\p{L}")
_GAP_RE = re.compile(r"\s*,?\s*(?:e\s+|mais\s+)?", re.IGNORECASE)


def _to_decimal(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _singular(unit: str) -> str:
    return "mês" if unit in {"meses", "mes"} else unit.removesuffix("s") if unit != "mês" else unit


def _is_duration(match: re.Match[str], text: str) -> bool:
    if match["unit"] is None:
        return True
    unit = _singular(match["unit"].lower())
    before = text[max(0, match.start("text") - 40) : match.start("text")]
    if _AFTER_NOT_DURATION_RE.match(text, match.end()):
        return False
    if unit == "ano" and _AGE_BEFORE_RE.search(before):
        return False
    if unit == "hora" and _CLOCK_BEFORE_RE.search(before):
        return False
    # "um segundo contrato" is another contract
    return not (match["unit"].lower() == "segundo" and _WORD_BEHIND_RE.match(text, match.end()))


def _make_annotation(match: re.Match[str]) -> DurationAnnotation | None:
    amount = Decimal("0.5") if (match["num"] or "").lower() == "meia" else parse_quantity(match["num"] or "um")
    if amount is None:
        return None
    if match["period"]:
        written = match["period"].lower()
        unit = "year"
        amount *= next(years for start, years in _PERIOD_YEARS if written.startswith(start))
    else:
        written = match["unit"].lower()
        unit, count = _UNITS[_singular(written)]
        if match["half"]:
            amount += Decimal("0.5")
        amount *= count
        if match["kind"]:
            written = f"{written} {match['kind'].lower()}"
            if unit == "day" and re.match(_BUSINESS_PTN, match["kind"], re.IGNORECASE):
                unit = BUSINESS_DAY
    return DurationAnnotation(
        coords=match.span("text"),
        locale="pt",
        text=match["text"],
        amount=amount,
        prefix=match["prefix"] or None,
        duration_days=_to_decimal(_DURATION_DAYS[unit]) * amount,
        duration_type=written,
        duration_type_en=unit,
        value_dict={unit: float(amount)},
    )


def _is_continuation(prev: DurationAnnotation, curr: DurationAnnotation, text: str) -> bool:
    """Tell whether the two are one duration: a smaller unit follows, with nothing but "e" or a comma between them."""
    if BUSINESS_DAY in (prev.duration_type_en, curr.duration_type_en):
        return False
    if _DURATION_DAYS[curr.duration_type_en] >= _DURATION_DAYS[prev.duration_type_en]:
        return False
    return _GAP_RE.fullmatch(text, prev.coords[1], curr.coords[0]) is not None


def _sum_group(group: list[DurationAnnotation], text: str) -> DurationAnnotation:
    """Merge the parts of one duration. The amount is in days, whichever units it was written in."""
    coords = (group[0].coords[0], group[-1].coords[1])
    days = sum((part.duration_days for part in group), start=Decimal(0))
    return DurationAnnotation(
        coords=coords,
        locale="pt",
        text=text[slice(*coords)],
        amount=days,
        prefix=group[0].prefix,
        duration_days=days,
        duration_type="dia",
        duration_type_en="day",
        is_complex=True,
        value_dict={part.duration_type_en: float(part.amount) for part in group},
    )


def get_duration_annotations(text: str) -> Iterator[DurationAnnotation]:
    """Yield the durations in ``text`` in reading order. See the module's description for the units."""
    group: list[DurationAnnotation] = []
    for match in DURATION_PTN_RE.finditer(text):
        if not _is_duration(match, text) or (ant := _make_annotation(match)) is None:
            continue
        if group and not _is_continuation(group[-1], ant, text):
            yield group[0] if len(group) == 1 else _sum_group(group, text)
            group = []
        group.append(ant)
    if group:
        yield group[0] if len(group) == 1 else _sum_group(group, text)


def get_durations(text: str) -> Iterator[dict]:
    """Yield dictionaries describing each duration expression in *text*."""
    for ant in get_duration_annotations(text):
        yield {
            "location_start": ant.coords[0],
            "location_end": ant.coords[1],
            "source_text": ant.text,
            "amount": ant.amount,
            "duration_type": ant.duration_type,
            "duration_type_en": ant.duration_type_en,
            "duration_days": ant.duration_days,
            "is_complex": ant.is_complex,
        }


def get_duration_annotation_list(text: str) -> list[DurationAnnotation]:
    """Return all duration annotations in *text* as a list."""
    return list(get_duration_annotations(text))


def get_duration_list(text: str) -> list[dict]:
    """Return all duration annotations as a list of plain dictionaries."""
    return list(get_durations(text))


__all__ = [
    "BUSINESS_DAY",
    "DURATION_PTN_RE",
    "get_duration_annotation_list",
    "get_duration_annotations",
    "get_duration_list",
    "get_durations",
]
