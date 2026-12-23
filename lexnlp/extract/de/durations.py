"""Duration extraction for German.

"14 Tagen", "drei Monaten", "eines Monats", "dreißig (30) Tage", "ein halbes Jahr", "Monatsfrist",
"Dreimonatsfrist", "14-tägig", "sechsmonatige". Neighbouring units are added up: "zwei Jahre und einen Tag".

Working days ("Werktage", "Arbeitstage", "Bankarbeitstage", "Geschäftstage", "Börsentage") have the English type
"business day". ``duration_days`` spreads them over whole weeks, without holidays: five to the week, but six
"Werktage", because Saturday is one (BUrlG § 3 Abs. 2).

A unit without a quantity ("pro Jahr", "im Kalenderjahr", "zum Monatsende"), an ordinal number ("das
14. Lebensjahr") and an age ("18 Jahre alt") are no durations.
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
from lexnlp.extract.common.durations.durations_parser import DurationParser
from lexnlp.extract.de.number_words import number_reader
from lexnlp.extract.en.amounts import quantize_by_float_digit

_FLAGS = re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE

_UNIT_FORMS = {
    "second": "sekunde sekunden sek.",
    "minute": "minute minuten min.",
    "hour": "stunde stunden std. stdn.",
    "day": "tag tage tages tagen",
    "week": "woche wochen",
    "month": "monat monate monats monates monaten",
    "quarter": "vierteljahr vierteljahre vierteljahres vierteljahrs vierteljahren quartal quartale quartals quartalen",
    "year": "jahr jahre jahres jahrs jahren",
}
# The number directly before the unit: "Dreimonatsfrist", "sechsmonatig"
_GLUED_NUMBERS = (
    "ein zwei drei vier fünf sechs sieben acht neun zehn elf zwölf fünfzehn zwanzig dreißig sechzig neunzig"
)
_GLUED_NUMBERS = (
    rf"(?:{'|'.join(_GLUED_NUMBERS.split())}|vierzehn|achtzehn|vierundzwanzig|sechsunddreißig|achtundvierzig)"
)
_PERIOD = r"(?:frist|zeitraum|zeitspanne|periode|laufzeit)\w{0,4}"

_ADJECTIVES = r"(?:(?:vol|ganz|weiter|vollständig|zusätzlich|aufeinander\s?folgend|zusammenhängend|angefangen|voll\s?endet)\w{0,6}\s++)?"
_BUSINESS = r"werk|arbeits|bank(?:arbeits|geschäfts|en)?|geschäfts|börsen(?:handels|geschäfts)?|handels"
_PREFIXES = r"kalend[ae]r|geschäfts|vertrags|wirtschafts|haushalts|dienst|beitrags|zeit|actual"

_CONTEXT_RE = re.compile(
    r"""(?<!\w)(?:binnen|innert|innerhalb|während|für|seit|nach|um|über|mindestens|höchstens|wenigstens|maximal|
    längstens|spätestens|frühestens|jeweils|nur|von|bis\s+zu|weniger\s+als|mehr\s+als|länger\s+als)\s+(?:mindestens\s+|höchstens\s+|je\s+|nur\s+)?$""",
    _FLAGS,
)
_CONTEXT_AFTER_RE = re.compile(
    r"\s+(?:vor|nach|lang|dauer|später|früher|zuvor|danach|im\s+voraus)(?!\w)", re.IGNORECASE
)
_AGE_BEFORE_RE = re.compile(
    r"""(?<!\w)(?:alters?\s+(?:von|ab|bis(?:\s+zu)?|unter|über|zwischen)|altersgrenze\s+von|
    (?:kinder|kindern|personen|jugendliche|jugendlichen|minderjährige|minderjährigen)\s+(?:unter|über|ab|bis|von))
    \s+(?:mindestens\s+|höchstens\s+|etwa\s+|ca\.\s+)?$""",
    _FLAGS,
)
_AGE_AFTER_RE = re.compile(
    r"\s+(?:und\s+\w{1,12}\s+monate\s+)?(?:alt|alte|alten|alter|altes|jung)(?!\w)", re.IGNORECASE
)
_CHAIN_RE = re.compile(r"\s*(?:,|und|plus|sowie)?\s*")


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

    DURATION_TRANSLATION_MAP = {form: unit for unit, forms in _UNIT_FORMS.items() for form in forms.split()}

    duration_items = sorted(DURATION_TRANSLATION_MAP, key=len, reverse=True)
    duration_items_joined = "|".join(re.escape(i) for i in duration_items)

    # The unit is optional, so that the search goes on behind a number without one
    DURATION_PTN = rf"""
    (?P<num_text>{number_reader.FRACTION_PTN}|{number_reader.NUM_PTN})
    (?:
        (?:\s*+\((?P<repeated>[^()]{{1,40}})\))?
        (?:\s++|\s?[-–]\s?)?
        (?P<half>halbe[nsmr]?\s++)?
        {_ADJECTIVES}
        (?:(?P<business>{_BUSINESS})(?=tag)|(?P<unit_prefix>{_PREFIXES}))?
        (?P<unit_name>{duration_items_joined})
        (?:\((?:e|en|s|n)\))?
        (?!\w)
    )?
    """
    DURATION_PTN_RE = re.compile(DURATION_PTN, _FLAGS)

    COMPOUND_PTN_RE = re.compile(
        rf"""
        (?<![\w.,/-])
        (?:
            (?:(?P<num_text>\d{{1,3}}\s?-\s?|\d{{1,3}}|{_GLUED_NUMBERS}-?))?
            (?P<unit_name>stunden|tages?|wochen|monats|quartals|jahres?)-?
            {_PERIOD}
        |
            (?P<num_text>\d{{1,3}}\s?-?\s?|{_GLUED_NUMBERS})
            (?P<unit_name>stündig|tägig|wöchig|monatig)(?:e[nmrs]?)?
        |
            (?P<num_text>\d{{1,3}}\s?-?\s?|{_GLUED_NUMBERS})
            (?P<unit_name>jährig)(?:e[nmrs]?)?
            (?=\s+(?:\w{{1,30}}\s+)?\w{{0,30}}(?:{_PERIOD}|zeit|dauer|verjährung\w{{0,12}}|verlängerung|bindung|garantie)(?!\w))
        |
            (?P<half>halbe[nsmr]?)\s++(?P<unit_name>stunde|tag|tages|monat|monats|jahr|jahres)
        )
        (?!\w)
        """,
        _FLAGS,
    )
    COMPOUND_UNITS = {
        "stunden": "hour",
        "stündig": "hour",
        "stunde": "hour",
        "tägig": "day",
        "wochen": "week",
        "wöchig": "week",
        "monatig": "month",
        "jährig": "year",
        "quartals": "quarter",
    }

    INNER_CONJUNCTIONS = ["und", "plus"]

    INNER_PUNCTUATION = re.compile(r"[\s\,]")

    LOCALE = "de"
    DAY_UNIT = "tag"

    @classmethod
    def check_ant_continues_group(cls, ant_group: list[DurationAnnotation], ant: DurationAnnotation, text: str) -> bool:
        # working days and calendar units have no sum
        if "business day" in (ant_group[-1].duration_type_en, ant.duration_type_en):
            return False
        return super().check_ant_continues_group(ant_group, ant, text)

    @classmethod
    def get_all_annotations(cls, text: str, float_digits: int = 4) -> list[DurationAnnotation]:
        matches = list(cls.COMPOUND_PTN_RE.finditer(text))
        matches += [m for m in cls.DURATION_PTN_RE.finditer(text) if m.group("unit_name")]
        annotations: list[DurationAnnotation] = []
        end = 0
        for match in sorted(matches, key=lambda m: m.start()):
            if match.start() < end:
                continue
            ant = cls._convert(text, match, end, float_digits)
            if ant:
                annotations.append(ant)
                end = ant.coords[1]
        return annotations

    @classmethod
    def _convert(cls, text: str, match: re.Match, previous_end: int, float_digits: int) -> DurationAnnotation | None:
        groups = match.groupdict()
        unit_local = groups["unit_name"].lower()
        unit = cls.DURATION_TRANSLATION_MAP.get(unit_local) or cls.COMPOUND_UNITS.get(unit_local)
        if not unit:
            return None
        start, end = match.span()
        number = (groups["num_text"] or "ein").strip("- \n\t\xa0")
        repeated = groups.get("repeated")
        if repeated and not number_reader.NUM_PTN_RE.search(repeated):
            return None
        amount = number_reader.convert(number, float_digits)
        if amount is None:
            return None
        if groups.get("half"):
            if amount != 1:
                return None
            amount = Decimal("0.5")
        prefix = (groups.get("business") or groups.get("unit_prefix") or "").lower()
        if unit in ("day", "year") and cls._is_no_quantity(text, match, number.lower(), prefix, unit, previous_end):
            return None
        if groups.get("business"):
            unit = "business day"
        fraction = Fraction(7, 6) if prefix == "werk" else cls.DURATION_MAP[unit]
        amount_days = fraction.numerator * amount / fraction.denominator
        if float_digits:
            amount_days = quantize_by_float_digit(amount=amount_days, float_digits=float_digits)
        return DurationAnnotation(
            coords=(start, end),
            text=text[start:end],
            amount=amount,
            duration_days=amount_days,
            duration_type_en=unit,
            duration_type=unit_local,
            prefix=prefix,
            locale=cls.LOCALE,
            value_dict={unit_local: float(amount)},
        )

    @staticmethod
    def _is_no_quantity(text: str, match: re.Match, number: str, prefix: str, unit: str, previous_end: int) -> bool:
        """Tell an age or a point in time ("an einem Bankarbeitstag", "eines Tages") from a duration."""
        start, end = match.span()
        before = text[max(0, start - 60) : start]
        if unit == "year" and (_AGE_BEFORE_RE.search(before) or _AGE_AFTER_RE.match(text, end)):
            return True
        if not re.fullmatch(r"eine?[nmrs]?", number) or (unit == "year" and not prefix):
            return False
        if match.re is DeDurationParser.COMPOUND_PTN_RE:
            return False
        if previous_end and _CHAIN_RE.fullmatch(text, previous_end, start):
            return False
        return not (_CONTEXT_RE.search(before) or _CONTEXT_AFTER_RE.match(text, end))


def get_durations(text: str, float_digits: int = 4) -> Generator[dict]:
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


def get_duration_annotation_list(text: str, float_digits: int = 4) -> list[DurationAnnotation]:
    return DeDurationParser.get_annotations(text, float_digits)


# The name before the other languages agreed on "get_..._annotation_list"
get_duration_annotations_list = get_duration_annotation_list


def get_duration_list(text: str, float_digits: int = 4) -> list[dict]:
    return list(get_durations(text, float_digits))
