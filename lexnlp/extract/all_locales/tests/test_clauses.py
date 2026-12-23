"""Conditions and constraints are found by the extractor of the language which a locale names."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import pytest

from lexnlp.extract.all_locales.conditions import get_condition_annotations
from lexnlp.extract.all_locales.constraints import get_constraint_annotations


@pytest.mark.parametrize(
    ("locale", "text", "condition", "limit"),
    [
        ("en-US", "If the tenant is late, it shall pay within ten days.", "if", "ten days"),
        ("de-DE", "Wenn der Mieter nicht zahlt, muss er innerhalb von zwei Wochen ausziehen.", "wenn", "zwei Wochen"),
        ("es-ES", "Si el cliente no paga, deberá salir en un plazo máximo de diez días.", "si", "diez días"),
        ("pt-BR", "Se o cliente não pagar, deverá sair no prazo máximo de dez dias.", "se", "dez dias"),
    ],
)
def test_the_locale_chooses_the_language(locale, text, condition, limit):
    assert [ant.condition for ant in get_condition_annotations(locale, text)] == [condition]
    assert limit in [ant.value for ant in get_constraint_annotations(locale, text)]
