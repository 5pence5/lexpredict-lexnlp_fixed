__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

from lexnlp.extract.all_locales.languages import LANG_DE, LANG_ES, LANG_PT, Locale, select_routine
from lexnlp.extract.common.annotations.text_annotation import TextAnnotation
from lexnlp.extract.de.laws import get_law_annotations as get_law_annotations_de
from lexnlp.extract.es.laws import get_law_annotations as get_law_annotations_es
from lexnlp.extract.pt.regulations import get_regulation_annotations as get_law_annotations_pt

ROUTINE_BY_LOCALE = {
    LANG_DE.code: get_law_annotations_de,
    LANG_ES.code: get_law_annotations_es,
    LANG_PT.code: get_law_annotations_pt,
}


def get_law_annotations(locale: str, text: str) -> Generator[TextAnnotation]:
    """Yield the references to legislation, each as one whole: "§ 5 Abs. 2 BGB", "art. 421 do Código Civil"."""
    yield from select_routine(ROUTINE_BY_LOCALE, Locale(locale))(text)
