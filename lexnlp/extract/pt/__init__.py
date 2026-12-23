"""Portuguese extraction for Brazil and Portugal, with the basics for Angola and Mozambique.

``amounts``, ``money``, ``percents``, ``durations``, ``distances``, ``ratios``
    share one number grammar: digits, words, and both together ("30 (trinta) dias").
``dates``
    a grammar for "1º de março de 2024", "aos 5 dias do mês de março de 2024", "01/03/2024".
``regulations``
    whole references: "art. 5º, inciso XXXV, da Constituição Federal", "artigo 405.º do Código Civil".
``citations``
    docket numbers of the Brazilian and Portuguese courts, ECLI, súmulas and temas.
``courts``
    Brazilian, Portuguese and European courts with their chambers.
``identifiers``, ``pii``
    CPF, CNPJ, OAB, NIF, NIPC, NISS, IBAN, tender numbers; phones and personal numbers.
``definitions``, ``copyrights``, ``trademarks``, ``urls``
    as in the other languages.

Extractors whose rules differ by country take ``region``, an ISO country code; None means Brazil. The names
below are imported when they are first used, so one light module does not load all of them.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lexnlp.extract.pt.amounts import get_amount_annotations, get_amounts
    from lexnlp.extract.pt.citations import get_citation_annotations, get_citations
    from lexnlp.extract.pt.copyrights import get_copyright_annotations, get_copyrights
    from lexnlp.extract.pt.courts import get_court_annotations, get_courts
    from lexnlp.extract.pt.dates import get_date_annotations, get_dates
    from lexnlp.extract.pt.definitions import get_definition_annotations, get_definitions
    from lexnlp.extract.pt.distances import get_distance_annotations, get_distances
    from lexnlp.extract.pt.durations import get_duration_annotations, get_durations
    from lexnlp.extract.pt.identifiers import (
        get_cnpj_annotations,
        get_cpf_annotations,
        get_iban_annotations,
        get_identifier_annotations,
        get_identifiers,
        get_nif_annotations,
        get_oab_annotations,
    )
    from lexnlp.extract.pt.language_tokens import PtLanguageTokens
    from lexnlp.extract.pt.money import get_money, get_money_annotations
    from lexnlp.extract.pt.percents import get_percent_annotations, get_percents
    from lexnlp.extract.pt.pii import (
        get_email_list,
        get_emails,
        get_phone_annotations,
        get_phones,
        get_pii_annotations,
        get_ssn_annotations,
    )
    from lexnlp.extract.pt.ratios import get_ratio_annotations, get_ratios
    from lexnlp.extract.pt.regulations import get_regulation_annotations, get_regulations
    from lexnlp.extract.pt.trademarks import (
        get_entity_suffix_annotations,
        get_trademark_annotations,
        get_trademarks,
    )
    from lexnlp.extract.pt.urls import get_url_annotations, get_urls

_MODULE_OF: dict[str, str] = {
    "PtLanguageTokens": "language_tokens",
    "get_amount_annotations": "amounts",
    "get_amounts": "amounts",
    "get_citation_annotations": "citations",
    "get_citations": "citations",
    "get_cnpj_annotations": "identifiers",
    "get_copyright_annotations": "copyrights",
    "get_copyrights": "copyrights",
    "get_court_annotations": "courts",
    "get_courts": "courts",
    "get_cpf_annotations": "identifiers",
    "get_date_annotations": "dates",
    "get_dates": "dates",
    "get_definition_annotations": "definitions",
    "get_definitions": "definitions",
    "get_distance_annotations": "distances",
    "get_distances": "distances",
    "get_duration_annotations": "durations",
    "get_durations": "durations",
    "get_email_list": "pii",
    "get_emails": "pii",
    "get_entity_suffix_annotations": "trademarks",
    "get_iban_annotations": "identifiers",
    "get_identifier_annotations": "identifiers",
    "get_identifiers": "identifiers",
    "get_money": "money",
    "get_money_annotations": "money",
    "get_nif_annotations": "identifiers",
    "get_oab_annotations": "identifiers",
    "get_percent_annotations": "percents",
    "get_percents": "percents",
    "get_phone_annotations": "pii",
    "get_phones": "pii",
    "get_pii_annotations": "pii",
    "get_ratio_annotations": "ratios",
    "get_ratios": "ratios",
    "get_regulation_annotations": "regulations",
    "get_regulations": "regulations",
    "get_ssn_annotations": "pii",
    "get_trademark_annotations": "trademarks",
    "get_trademarks": "trademarks",
    "get_url_annotations": "urls",
    "get_urls": "urls",
}
_SUBMODULES = frozenset(_MODULE_OF.values()) | {"regions"}


def __getattr__(name: str) -> Any:
    """Import an exported name, or a module of this package, on first use (PEP 562)."""
    if name in _MODULE_OF:
        value = getattr(import_module(f"{__name__}.{_MODULE_OF[name]}"), name)
    elif name in _SUBMODULES:
        value = import_module(f"{__name__}.{name}")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_MODULE_OF, *_SUBMODULES})


__all__ = [
    "PtLanguageTokens",
    "get_amount_annotations",
    "get_amounts",
    "get_citation_annotations",
    "get_citations",
    "get_cnpj_annotations",
    "get_copyright_annotations",
    "get_copyrights",
    "get_court_annotations",
    "get_courts",
    "get_cpf_annotations",
    "get_date_annotations",
    "get_dates",
    "get_definition_annotations",
    "get_definitions",
    "get_distance_annotations",
    "get_distances",
    "get_duration_annotations",
    "get_durations",
    "get_email_list",
    "get_emails",
    "get_entity_suffix_annotations",
    "get_iban_annotations",
    "get_identifier_annotations",
    "get_identifiers",
    "get_money",
    "get_money_annotations",
    "get_nif_annotations",
    "get_oab_annotations",
    "get_percent_annotations",
    "get_percents",
    "get_phone_annotations",
    "get_phones",
    "get_pii_annotations",
    "get_ratio_annotations",
    "get_ratios",
    "get_regulation_annotations",
    "get_regulations",
    "get_ssn_annotations",
    "get_trademark_annotations",
    "get_trademarks",
    "get_url_annotations",
    "get_urls",
]
