__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

from lexnlp.extract.all_locales.languages import DEFAULT_LANGUAGE, LANG_DE, LANG_EN, LANG_ES, LANG_PT, Locale
from lexnlp.extract.common.annotations.money_annotation import MoneyAnnotation
from lexnlp.extract.de.money import get_money_annotations as get_money_annotations_de
from lexnlp.extract.en.money import get_money_annotations as get_money_annotations_en
from lexnlp.extract.es.numbers import get_money_annotations as get_money_annotations_es
from lexnlp.extract.pt.money import get_money_annotations as get_money_annotations_pt

ROUTINE_BY_LOCALE = {
    LANG_EN.code: get_money_annotations_en,
    LANG_DE.code: get_money_annotations_de,
    LANG_ES.code: get_money_annotations_es,
    LANG_PT.code: get_money_annotations_pt,
}


def get_money_annotations(
    locale: str,
    text: str,
    float_digits: int = 4,
) -> Generator[MoneyAnnotation]:
    parsed_locale = Locale(locale)
    routine = ROUTINE_BY_LOCALE.get(parsed_locale.language, ROUTINE_BY_LOCALE[DEFAULT_LANGUAGE.code])
    if parsed_locale.language == LANG_ES.code:
        # the separators of numbers depend on the country
        yield from routine(text, float_digits, region=parsed_locale.locale_code)
    else:
        yield from routine(text, float_digits)
