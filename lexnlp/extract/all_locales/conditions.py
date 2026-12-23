__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

from lexnlp.extract.all_locales.languages import (
    LANG_DE,
    LANG_EN,
    LANG_ES,
    LANG_PT,
    Locale,
    select_routine,
)
from lexnlp.extract.common.annotations.condition_annotation import ConditionAnnotation
from lexnlp.extract.de.conditions import get_condition_annotations as get_condition_annotations_de
from lexnlp.extract.en.conditions import get_condition_annotations as get_condition_annotations_en
from lexnlp.extract.es.conditions import get_condition_annotations as get_condition_annotations_es
from lexnlp.extract.pt.conditions import get_condition_annotations as get_condition_annotations_pt

ROUTINE_BY_LOCALE = {
    LANG_EN.code: get_condition_annotations_en,
    LANG_DE.code: get_condition_annotations_de,
    LANG_ES.code: get_condition_annotations_es,
    LANG_PT.code: get_condition_annotations_pt,
}


def get_condition_annotations(locale: str, text: str, **kwargs) -> Generator[ConditionAnnotation]:
    routine = select_routine(ROUTINE_BY_LOCALE, Locale(locale))
    yield from routine(text, **kwargs)
