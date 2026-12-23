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
from lexnlp.extract.common.durations.durations_parser import DurationParser
from lexnlp.extract.de.amounts import AmountParserDE
from lexnlp.extract.en.amounts import quantize_by_float_digit

amounts_parser = AmountParserDE()
get_amounts = amounts_parser.parse


class DeDurationParser(DurationParser):
    DURATION_MAP = {
        "second": Fraction(1, (60 * 60 * 24)),
        "minute": Fraction(1, (60 * 24)),
        "hour": Fraction(1, 24),
        "day": Fraction(1),
        "business day": Fraction(7, 5),
        "week": Fraction(7),
        "month": Fraction(30),  # 365.25/12.,
        "quarter": Fraction(365, 4),
        "year": Fraction(365),  # 365.25,
        "annum": Fraction(365),
        "anniversary": Fraction(365),
        "anniversaries": Fraction(365),
    }

    DURATION_TRANSLATION_MAP = {
        "sekunde": "second",
        "sekunden": "second",
        "minute": "minute",
        "minuten": "minute",
        "stunde": "hour",
        "stunden": "hour",
        "tag": "day",
        "tage": "day",
        "tages": "day",
        "tagen": "day",
        "woche": "week",
        "wochen": "week",
        "monat": "month",
        "monate": "month",
        "monats": "month",
        "monates": "month",
        "monaten": "month",
        "vierteljahr": "quarter",
        "vierteljahre": "quarter",
        "vierteljahres": "quarter",
        "vierteljahren": "quarter",
        "quartal": "quarter",
        "quartale": "quarter",
        "quartals": "quarter",
        "quartalen": "quarter",
        "jahr": "year",
        "jahre": "year",
        "jahres": "year",
        "jahren": "year",
    }

    duration_items = sorted(DURATION_TRANSLATION_MAP.keys(), key=len, reverse=True)
    duration_items_joined = "|".join(duration_items)
    DURATION_MAP_RE = re.compile(duration_items_joined)

    DURATION_PTN = rf"""
    (?P<text>
        (?:(?P<num_text>{amounts_parser.NUM_PTN})(?:\s*\([^()]{{1,20}}\)|\s*\))?[\s\.\-]*|(?<!\w))
        (?P<unit_prefix>kalend[ae]r|lebens|bank(?:arbeits|geschäfts)|geschäfts|vertrags|werk|arbeits|bank|börsen|handels|actual)?
        (?P<unit_name>{duration_items_joined})
    )(?!\w)
    """

    DURATION_PTN_RE = re.compile(DURATION_PTN, re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE)

    # Days by the words in front of "tag". Saturday is a Werktag (BUrlG, section 3), so six of them pass in a week.
    BUSINESS_DAYS = {
        **dict.fromkeys(
            ("arbeits", "bank", "bankarbeits", "bankgeschäfts", "börsen", "geschäfts", "handels"), Fraction(7, 5)
        ),
        "werk": Fraction(7, 6),
    }

    INNER_CONJUNCTIONS = ["und", "plus"]

    INNER_PUNCTUATION = re.compile(r"[\s\,]")

    LOCALE = "de"
    DAY_UNIT = "tag"

    @classmethod
    def get_all_annotations(cls, text: str, float_digits: int = 4) -> list[DurationAnnotation]:
        all_annotations: list[DurationAnnotation] = []
        for match in cls.DURATION_PTN_RE.finditer(text):
            capture = match.capturesdict()
            amount_text = "".join(capture.get("num_text") or "")
            amounts = list(get_amounts(amount_text, float_digits=float_digits))
            if len(amounts) != 1:
                amount = Decimal("1.0")
            else:
                amount = amounts[0]
            unit_name_local = "".join(capture.get("unit_name", "")).lower()
            unit_prefix = "".join(capture.get("unit_prefix", "")).lower()
            unit_name_local = cls.DURATION_MAP_RE.findall(unit_name_local)
            if not unit_name_local:
                continue
            unit_name_local = unit_name_local[0]
            unit_name_en = cls.DURATION_TRANSLATION_MAP.get(unit_name_local)

            _duration_fraction: Fraction = cls.DURATION_MAP[unit_name_en]
            if unit_name_en == "day" and unit_prefix in cls.BUSINESS_DAYS:
                unit_name_en = "business day"
                _duration_fraction = cls.BUSINESS_DAYS[unit_prefix]
            amount_days: Decimal = Decimal((_duration_fraction.numerator * amount) / _duration_fraction.denominator)

            if float_digits:
                amount_days: Decimal = quantize_by_float_digit(amount=amount_days, float_digits=float_digits)

            ant: DurationAnnotation = DurationAnnotation(
                coords=match.span("text"),
                text="".join(capture.get("text", "")),
                amount=amount,
                duration_days=amount_days,
                duration_type_en=unit_name_en,
                duration_type=unit_name_local,
                prefix=unit_prefix,
                locale=cls.LOCALE,
                value_dict={unit_name_en: float(amount)},
            )
            all_annotations.append(ant)
        return all_annotations


def get_durations(text: str, float_digits: int = 4) -> Generator:
    for ant in DeDurationParser.get_annotations(text, float_digits):
        yield dict(
            location_start=ant.coords[0],
            location_end=ant.coords[1],
            source_text=ant.text,
            unit_name_local=ant.duration_type,
            unit_name=ant.duration_type_en,
            unit_prefix=ant.prefix,
            amount=ant.amount,
            amount_days=ant.duration_days,
        )


def get_duration_annotations(text: str, float_digits: int = 4) -> Generator[DurationAnnotation]:
    yield from DeDurationParser.get_annotations(text, float_digits)


def get_duration_annotations_list(text: str, float_digits: int = 4) -> list[DurationAnnotation]:
    return DeDurationParser.get_annotations(text, float_digits)


def get_duration_list(text: str, float_digits: int = 4) -> list:
    return list(get_durations(text, float_digits))
