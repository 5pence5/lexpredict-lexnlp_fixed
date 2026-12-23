"""Annotations for money, percentages, ratios, distances and measures in every language."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from collections.abc import Iterable, Iterator
from decimal import Decimal

from lexnlp.extract.common.annotations.distance_annotation import DistanceAnnotation
from lexnlp.extract.common.annotations.measure_annotation import MeasureAnnotation
from lexnlp.extract.common.annotations.money_annotation import MoneyAnnotation
from lexnlp.extract.common.annotations.percent_annotation import PercentAnnotation
from lexnlp.extract.common.annotations.ratio_annotation import RatioAnnotation
from lexnlp.extract.common.numbers import units
from lexnlp.extract.common.numbers.expressions import (
    MEASURES,
    MONEY,
    PERCENT,
    PERCENT_UNITS,
    RATIO,
    Quantity,
    read_quantities,
)
from lexnlp.extract.common.numbers.rounding import round_value

_PERCENT_SIGNS = {
    "de": {
        **dict.fromkeys(["prozentpunkt", "prozentpunkte", "prozentpunkten"], "prozentpunkte"),
    },
    "es": {"por cien": "por ciento", "por cento": "por ciento", "por 100": "por ciento"},
    "pt": {"p.c.": "por cento", "p.c": "por cento"},
}


def _read(text: str, language: str, region: str | None, *kinds: str) -> Iterator[Quantity]:
    return (quantity for quantity in read_quantities(text, language, region) if quantity.kind in kinds)


def _source(text: str, quantity: Quantity, language: str) -> str:
    source = text[quantity.start : quantity.end]
    # English percentages, ratios and distances have always been returned in lower case
    return source.lower() if language == "en" and quantity.kind != MONEY else source


def add_unit(language: str, unit: str, kind: str, forms: Iterable[str]) -> None:
    """
    Teach the reader a unit, for the whole process: ``add_unit("en", "furlong", "length", ["furlong", "furlongs"])``.
    :param language: "en", "de", "es" or "pt"
    :param unit: the name that results have, in singular English
    :param kind: "length", "area", "volume", "mass", "energy" or "power"
    :param forms: how the text writes it, in any case and of at most four words
    """
    if kind not in units.KINDS:
        raise ValueError(f"{kind!r} is none of {units.KINDS}")
    if units.UNIT_KINDS.get(unit, kind) != kind:
        raise ValueError(f"{unit!r} is already of kind {units.UNIT_KINDS[unit]!r}")
    known = units.UNITS[language]
    names = [" ".join(form.lower().split()) for form in forms]
    for name in names:
        if known.get(name, (kind, unit)) != (kind, unit):
            raise ValueError(f"{name!r} already means {known[name][1]!r}")
    units.UNIT_KINDS[unit] = kind
    known.update(dict.fromkeys(names, (kind, unit)))
    read_quantities.cache_clear()


def find_money(
    text: str, language: str, float_digits: int | None = 4, region: str | None = None
) -> Iterator[MoneyAnnotation]:
    for quantity in _read(text, language, region, MONEY):
        yield MoneyAnnotation(
            coords=quantity.coords,
            locale=language,
            text=_source(text, quantity, language),
            amount=round_value(quantity.value, float_digits, language),
            currency=quantity.unit,
        )


def find_percents(
    text: str, language: str, float_digits: int | None = 4, region: str | None = None
) -> Iterator[PercentAnnotation]:
    # 1.234 percent is 0.01234: a fraction needs two decimals more
    fraction_digits = float_digits + 2 if float_digits else float_digits
    for quantity in _read(text, language, region, PERCENT):
        sign = _PERCENT_SIGNS.get(language, {}).get(quantity.sign, quantity.sign)
        if language == "de" and "prozent" in sign and sign != "prozentpunkte":
            sign = "prozent"  # "Volumenprozent"
        # "25 basis points": the amount is 25, the fraction 0.0025
        factor = PERCENT_UNITS[language].get(quantity.sign, Decimal(1))
        amount = round_value(quantity.value / factor, float_digits, language)
        yield PercentAnnotation(
            coords=quantity.coords,
            locale=language,
            text=_source(text, quantity, language),
            amount=amount,
            sign=sign,
            fraction=round_value(amount * factor / 100, fraction_digits, language),
        )


def find_ratios(
    text: str, language: str, float_digits: int | None = 4, region: str | None = None
) -> Iterator[RatioAnnotation]:
    for quantity in _read(text, language, region, RATIO):
        yield RatioAnnotation(
            coords=quantity.coords,
            locale=language,
            text=_source(text, quantity, language),
            left=round_value(quantity.value, float_digits, language),
            right=round_value(quantity.right, float_digits, language),
            ratio=round_value(quantity.value / quantity.right, float_digits, language),
        )


def find_distances(
    text: str, language: str, float_digits: int | None = 4, region: str | None = None
) -> Iterator[DistanceAnnotation]:
    for quantity in _read(text, language, region, "length"):
        yield DistanceAnnotation(
            coords=quantity.coords,
            locale=language,
            text=_source(text, quantity, language),
            amount=round_value(quantity.value, float_digits, language),
            distance_type=quantity.unit,
        )


def find_measures(
    text: str, language: str, float_digits: int | None = 4, region: str | None = None
) -> Iterator[MeasureAnnotation]:
    """Lengths, areas, volumes, masses, energy and power."""
    for quantity in _read(text, language, region, *MEASURES):
        yield MeasureAnnotation(
            coords=quantity.coords,
            locale=language,
            text=text[quantity.start : quantity.end],
            amount=round_value(quantity.value, float_digits, language),
            unit=quantity.unit,
            kind=quantity.kind,
        )
