"""Ratios in the languages that LexNLP reads."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from collections.abc import Iterator

from lexnlp.extract.all_locales.languages import DEFAULT_LANGUAGE, Locale
from lexnlp.extract.common.annotations.ratio_annotation import RatioAnnotation
from lexnlp.extract.de.ratios import get_ratio_annotations as get_ratio_annotations_de
from lexnlp.extract.en.ratios import get_ratio_annotations as get_ratio_annotations_en
from lexnlp.extract.es.ratios import get_ratio_annotations as get_ratio_annotations_es
from lexnlp.extract.pt.ratios import get_ratio_annotations as get_ratio_annotations_pt

ROUTINE_BY_LOCALE = {
    "en": get_ratio_annotations_en,
    "de": get_ratio_annotations_de,
    "es": get_ratio_annotations_es,
    "pt": get_ratio_annotations_pt,
}


def get_ratio_annotations(locale: str, text: str, float_digits: int = 4) -> Iterator[RatioAnnotation]:
    """
    :param locale: "es" or, better, "es-MX": the country settles what "$" and "1.500" mean
    """
    routine = ROUTINE_BY_LOCALE.get(Locale(locale).language, ROUTINE_BY_LOCALE[DEFAULT_LANGUAGE.code])
    yield from routine(text, float_digits, region=locale[3:].upper() or None)
