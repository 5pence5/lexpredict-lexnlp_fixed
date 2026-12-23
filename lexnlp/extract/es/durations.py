"""Duration extraction for Spanish.

The number is in digits, in words or both: "15 días naturales", "dos años", "treinta (30) días hábiles".

Units without an English counterpart in ``duration_type_en`` are counted in the units they are made of: "un bienio" is
2 years, "un semestre" 6 months, "una quincena" 15 days (the sense given by the Diccionario de la lengua española,
https://dle.rae.es/quincena). ``duration_type`` keeps the Spanish word.

Working days ("días hábiles", "días laborables") have the type "business day". ``duration_days`` counts five to the
week, without holidays. Whether Saturday is one of them depends on the country and the court.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator
from decimal import Decimal
from fractions import Fraction

import regex as re

from lexnlp.extract.common.annotations.duration_annotation import DurationAnnotation
from lexnlp.extract.es.number_words import Quantity, iter_quantities, repeats_value, round_value

_DURATION_DAYS = {
    "second": Fraction(1, 60 * 60 * 24),
    "minute": Fraction(1, 60 * 24),
    "hour": Fraction(1, 24),
    "day": Fraction(1),
    "business day": Fraction(7, 5),
    "week": Fraction(7),
    "month": Fraction(30),
    "quarter": Fraction(365, 4),
    "year": Fraction(365),
}

# Spanish unit, singular: how many of which English unit
_UNITS = {
    "segundo": (1, "second"),
    "minuto": (1, "minute"),
    "hora": (1, "hour"),
    "día": (1, "day"),
    "semana": (1, "week"),
    "quincena": (15, "day"),
    "mes": (1, "month"),
    "bimestre": (2, "month"),
    "trimestre": (1, "quarter"),
    "cuatrimestre": (4, "month"),
    "semestre": (6, "month"),
    "año": (1, "year"),
    "bienio": (2, "year"),
    "trienio": (3, "year"),
    "cuatrienio": (4, "year"),
    "quinquenio": (5, "year"),
    "lustro": (5, "year"),
    "sexenio": (6, "year"),
    "decenio": (10, "year"),
    "década": (10, "year"),
    "siglo": (100, "year"),
}
_UNIT_PTN = (
    r"segundo|minuto|hora|d[ií]a|semana|quincena|mes|cuatrimestre|bimestre|trimestre|semestre|a[ñn]o|bienio|trienio|"
    r"cuatrienio|quinquenio|lustro|sexenio|decenio|d[eé]cada|siglo"
)
_UNIT_RE = re.compile(
    rf"\s*+(?:(?:primer[oa]s|[uú]ltim[oa]s|siguientes|pr[oó]xim[oa]s)\s++)?(?P<unit>{_UNIT_PTN})(?:e?s|\(e?s\))?(?!\w)"
    r"(?P<half>\s++y\s++medi[oa](?!\w))?"
    r"(?P<kind>\s++(?:(?P<business>h[aá]bil(?:es|\(es\))?|laborables?|laborales|bancarios?|de\s++trabajo)"
    r"(?:\s++(?:bancarios?|administrativos?))?"
    r"|naturales|natural|corridos?|continuos|calendario|consecutivos|calendarios)(?!\w))?",
    re.IGNORECASE,
)
_HALF_RE = re.compile(
    rf"(?<!\w)(?:(?P<only_half>medi[oa])\s++(?P<unit>hora|d[ií]a|mes|a[ñn]o|siglo)"
    rf"|(?P<unit>{_UNIT_PTN})\s++y\s++medi[oa])(?!\w)",
    re.IGNORECASE,
)

# Ages: "mayor de 18 años", "de 18 años de edad", "menores de catorce años"
_AGE_BEFORE_RE = re.compile(
    r"\b(?:mayor|menor)(?:es)?\s+(?:de|a|que)\s+(?:los\s+)?\Z|\bedad\s+(?:de|m[ií]nima\s+de)\s+\Z", re.I
)
_AGE_AFTER_RE = re.compile(r"\s++(?:cumplidos\s++)?de\s++edad(?!\w)", re.IGNORECASE)
# Dates: "a los 15 días del mes de marzo"
_DATE_AFTER_RE = re.compile(
    r"\s*+(?:\([^()]{1,20}\)\s*+)?,?\s*+(?:del\s++(?:presente\s++)?mes|de\s++(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|sep?tiembre|octubre|noviembre|diciembre))(?!\w)",
    re.I,
)
# Times: "a las 10 horas", "siendo las doce horas"
_TIME_BEFORE_RE = re.compile(r"\b(?:a|hasta|desde|sobre|siendo|son)\s+las\s+\Z", re.IGNORECASE)
_TIME_RANGE_RE = re.compile(r"\s++(?:a|hasta)\s++las(?!\w)", re.IGNORECASE)

_PREFIX_RE = re.compile(
    r"\b(aproximadamente|aprox\.|alrededor\s+de|cerca\s+de|unos|unas|al\s+menos|como\s+m[ií]nimo|como\s+m[aá]ximo"
    r"|m[aá]s\s+de|menos\s+de|hasta|no\s+(?:superior|inferior)\s+a)\s+\Z",
    re.IGNORECASE,
)
_CONJUNCTION_RE = re.compile(r"\s*+,?\s*+(?:(?:y|e|con|m[aá]s)\s++)?")
_CLOSING_RE = re.compile(r"\s*+[)\]]")
_LIST_END_RE = re.compile(r"\s++y\s++(?:\d|un)", re.IGNORECASE)
_ACCENTS = {"dia": "día", "ano": "año", "decada": "década"}


def _make_annotation(
    text: str, start: int, end: int, amount: Decimal, match: re.Match, float_digits: int
) -> DurationAnnotation:
    unit = match.group("unit").lower()
    unit = _ACCENTS.get(unit, unit)
    size, unit_en = _UNITS[unit]
    groups = match.groupdict()
    duration_type = unit
    if groups.get("business") and unit_en == "day":
        unit_en, duration_type = "business day", "día hábil"
    amount *= size
    days = _DURATION_DAYS[unit_en]
    prefix = _PREFIX_RE.search(text, max(0, start - 30), start)
    return DurationAnnotation(
        coords=(start, end),
        locale="es",
        text=text[start:end],
        amount=round_value(amount, float_digits),
        prefix=" ".join(prefix.group(1).lower().split()) if prefix else None,
        duration_days=round_value(amount * days.numerator / days.denominator, float_digits),
        duration_type=duration_type,
        duration_type_en=unit_en,
        value_dict={unit_en: float(amount)},
    )


def _is_age_date_or_time(text: str, quantity: Quantity, match: re.Match) -> bool:
    unit = match.group("unit").lower()
    start, end = quantity.start, match.end()
    before = max(0, start - 30)
    if unit in ("año", "ano"):
        return bool(_AGE_BEFORE_RE.search(text, before, start) or _AGE_AFTER_RE.match(text, end))
    if unit in ("día", "dia"):
        return bool(_DATE_AFTER_RE.match(text, end))
    if unit == "hora":
        return bool(_TIME_BEFORE_RE.search(text, before, start) or _TIME_RANGE_RE.match(text, end))
    return False


def _get_simple_annotations(text: str, float_digits: int, region: str | None) -> Generator[DurationAnnotation]:
    halves = _HALF_RE.finditer(text)
    half = next(halves, None)

    def make_half(match: re.Match) -> DurationAnnotation:
        amount = Decimal("0.5") if match.group("only_half") else Decimal("1.5")
        return _make_annotation(text, *match.span(), amount, match, float_digits)

    last_end = 0
    for quantity in iter_quantities(text, region):
        match = _UNIT_RE.match(text, quantity.end)
        if not match or quantity.start < last_end:
            continue
        while half and half.start() < quantity.start:
            if half.end() <= quantity.start:
                yield make_half(half)
            half = next(halves, None)
        end = match.end()
        # "un año y medio": the half belongs to this duration
        while half and half.start() < end:
            half = next(halves, None)
        if _is_age_date_or_time(text, quantity, match):
            continue
        amount = quantity.value + (Decimal("0.5") if match.group("half") else 0)
        end = repeats_value(text, end, amount, region)
        last_end = end
        yield _make_annotation(text, quantity.start, end, amount, match, float_digits)
    while half:
        yield make_half(half)
        half = next(halves, None)


def _join_repeated(text: str, previous: DurationAnnotation, current: DurationAnnotation) -> bool:
    """Extend `previous` over its repetition in brackets: "treinta días (30 días)"."""
    gap = text[previous.coords[1] : current.coords[0]]
    if gap.strip() not in ("(", "[") or len(gap) > 5:
        return False
    if (previous.amount, previous.duration_type_en) != (current.amount, current.duration_type_en):
        return False
    closing = _CLOSING_RE.match(text, current.coords[1])
    if not closing:
        return False
    previous.coords = (previous.coords[0], closing.end())
    previous.text = text[slice(*previous.coords)]
    return True


def _continues(text: str, previous: DurationAnnotation, current: DurationAnnotation) -> bool:
    """Tell whether "seis meses" belongs to "un año" before it: "un año y seis meses"."""
    if _DURATION_DAYS[current.duration_type_en] >= _DURATION_DAYS[previous.duration_type_en]:
        return False
    if "business day" in (previous.duration_type_en, current.duration_type_en):
        return False
    if "," in text[previous.coords[1] : current.coords[0]] and not _LIST_END_RE.match(text, current.coords[1]):
        # "24 meses, 30 días" are two durations, "dos años, tres meses y un día" is one
        return False
    return bool(_CONJUNCTION_RE.fullmatch(text, previous.coords[1], current.coords[0]))


def _sum_group(text: str, group: list[DurationAnnotation]) -> DurationAnnotation:
    coords = (group[0].coords[0], group[-1].coords[1])
    days = sum((annotation.duration_days for annotation in group), start=Decimal(0))
    parts: dict[str, float] = {}
    for annotation in group:
        unit = annotation.duration_type_en
        parts[unit] = parts.get(unit, 0.0) + float(annotation.amount)
    return DurationAnnotation(
        coords=coords,
        locale="es",
        text=text[slice(*coords)],
        amount=days,
        prefix=group[0].prefix,
        duration_days=days,
        duration_type="día",
        duration_type_en="day",
        is_complex=True,
        value_dict=parts,
    )


def get_duration_annotations(
    text: str, float_digits: int = 4, region: str | None = None
) -> Generator[DurationAnnotation]:
    """
    Yield the durations of a Spanish text.

    "un año y seis meses" is one duration in days with ``is_complex=True``; its parts are in ``value_dict``. Ages
    ("mayor de 18 años"), dates ("a los 15 días del mes de marzo") and times ("a las 10 horas") are no durations.

    :param region: ISO country; decides how the separators of numbers are read. None means Spain.
    """
    group: list[DurationAnnotation] = []
    for annotation in _get_simple_annotations(text, float_digits, region):
        if group:
            if _join_repeated(text, group[-1], annotation):
                continue
            if not _continues(text, group[-1], annotation):
                yield group[0] if len(group) == 1 else _sum_group(text, group)
                group = []
        group.append(annotation)
    if group:
        yield group[0] if len(group) == 1 else _sum_group(text, group)


def get_duration_annotation_list(
    text: str, float_digits: int = 4, region: str | None = None
) -> list[DurationAnnotation]:
    """Return the durations of a Spanish text; see :func:`get_duration_annotations`."""
    return list(get_duration_annotations(text, float_digits, region))


def get_durations(text: str, float_digits: int = 4, region: str | None = None) -> Generator[dict]:
    """Yield the durations of a Spanish text as dictionaries."""
    for annotation in get_duration_annotations(text, float_digits, region):
        yield {
            "location_start": annotation.coords[0],
            "location_end": annotation.coords[1],
            "source_text": annotation.text,
            "unit_name_local": annotation.duration_type,
            "unit_name": annotation.duration_type_en,
            "unit_prefix": annotation.prefix,
            "amount": annotation.amount,
            "amount_days": annotation.duration_days,
            "is_complex": annotation.is_complex,
        }


def get_duration_list(text: str, float_digits: int = 4, region: str | None = None) -> list[dict]:
    """Return the durations of a Spanish text as dictionaries."""
    return list(get_durations(text, float_digits, region))
