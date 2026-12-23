"""Spanish (es) extraction support for LexNLP, for Spain and Latin America.

Modules: ``citations``, ``copyrights``, ``courts``, ``dates``, ``definitions``, ``distances``, ``durations``,
``identifiers``, ``laws``, ``numbers`` (amounts, money, percents), ``pii``, ``ratios``, ``regulations``, ``trademarks``
and ``urls``.

Where countries differ, the extractors take ``region``, the ISO code of the country of a text ("MX", "CO"). It decides
between "1.234" and "1,234", which currency "$" is, and whose "Código Civil" or "Tribunal Constitucional" a text means.
Without it numbers are read as in Spain, and a currency, country or jurisdiction which the text does not tell is left
empty.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from lexnlp.extract.es.amounts import (
    get_amount_annotation_list,
    get_amount_annotations,
    get_amount_list,
    get_amounts,
)
from lexnlp.extract.es.citations import (
    get_citation_annotation_list,
    get_citation_annotations,
    get_citation_list,
    get_citations,
)
from lexnlp.extract.es.copyrights import (
    get_copyright_annotation_list,
    get_copyright_annotations,
    get_copyright_list,
    get_copyrights,
)
from lexnlp.extract.es.courts import (
    get_court_annotation_list,
    get_court_annotations,
    get_court_list,
    get_courts,
)
from lexnlp.extract.es.dates import (
    get_date_annotation_list,
    get_date_annotations,
    get_date_list,
    get_dates,
)
from lexnlp.extract.es.definitions import (
    get_definition_annotation_list,
    get_definition_annotations,
    get_definition_list,
    get_definitions,
)
from lexnlp.extract.es.distances import (
    get_distance_annotation_list,
    get_distance_annotations,
    get_distance_list,
    get_distances,
)
from lexnlp.extract.es.durations import (
    get_duration_annotation_list,
    get_duration_annotations,
    get_duration_list,
    get_durations,
)
from lexnlp.extract.es.identifiers import (
    EsIdentifierMatch,
    get_cif_annotations,
    get_cuit_annotations,
    get_curp_annotations,
    get_dni_annotations,
    get_hoja_annotations,
    get_iban_annotations,
    get_identifier_annotation_list,
    get_identifier_annotations,
    get_identifier_list,
    get_identifiers,
    get_nie_annotations,
    get_nif_annotations,
    get_nit_annotations,
    get_rfc_annotations,
    get_ruc_annotations,
    get_rut_annotations,
    get_vat_annotations,
)
from lexnlp.extract.es.laws import (
    get_law_annotation_list,
    get_law_annotations,
    get_law_list,
    get_laws,
)
from lexnlp.extract.es.money import (
    get_money,
    get_money_annotation_list,
    get_money_annotations,
    get_money_list,
)
from lexnlp.extract.es.percents import (
    get_percent_annotation_list,
    get_percent_annotations,
    get_percent_list,
    get_percents,
)
from lexnlp.extract.es.pii import (
    get_email_list,
    get_emails,
    get_phone_annotation_list,
    get_phone_annotations,
    get_phone_list,
    get_phones,
    get_pii_annotation_list,
    get_pii_annotations,
)
from lexnlp.extract.es.ratios import (
    get_ratio_annotation_list,
    get_ratio_annotations,
    get_ratio_list,
    get_ratios,
)
from lexnlp.extract.es.regulations import (
    get_regulation_annotation_list,
    get_regulation_annotations,
    get_regulation_list,
    get_regulations,
)
from lexnlp.extract.es.trademarks import (
    get_entity_suffix_annotations,
    get_entity_suffix_list,
    get_trademark_annotation_list,
    get_trademark_annotations,
    get_trademark_list,
    get_trademarks,
)
from lexnlp.extract.es.urls import (
    get_url_annotation_list,
    get_url_annotations,
    get_url_list,
    get_urls,
)

__all__ = [
    "EsIdentifierMatch",
    "get_amount_annotation_list",
    "get_amount_annotations",
    "get_amount_list",
    "get_amounts",
    "get_cif_annotations",
    "get_citation_annotation_list",
    "get_citation_annotations",
    "get_citation_list",
    "get_citations",
    "get_copyright_annotation_list",
    "get_copyright_annotations",
    "get_copyright_list",
    "get_copyrights",
    "get_court_annotation_list",
    "get_court_annotations",
    "get_court_list",
    "get_courts",
    "get_cuit_annotations",
    "get_curp_annotations",
    "get_date_annotation_list",
    "get_date_annotations",
    "get_date_list",
    "get_dates",
    "get_definition_annotation_list",
    "get_definition_annotations",
    "get_definition_list",
    "get_definitions",
    "get_distance_annotation_list",
    "get_distance_annotations",
    "get_distance_list",
    "get_distances",
    "get_dni_annotations",
    "get_duration_annotation_list",
    "get_duration_annotations",
    "get_duration_list",
    "get_durations",
    "get_email_list",
    "get_emails",
    "get_entity_suffix_annotations",
    "get_entity_suffix_list",
    "get_hoja_annotations",
    "get_iban_annotations",
    "get_identifier_annotation_list",
    "get_identifier_annotations",
    "get_identifier_list",
    "get_identifiers",
    "get_law_annotation_list",
    "get_law_annotations",
    "get_law_list",
    "get_laws",
    "get_money",
    "get_money_annotation_list",
    "get_money_annotations",
    "get_money_list",
    "get_nie_annotations",
    "get_nif_annotations",
    "get_nit_annotations",
    "get_percent_annotation_list",
    "get_percent_annotations",
    "get_percent_list",
    "get_percents",
    "get_phone_annotation_list",
    "get_phone_annotations",
    "get_phone_list",
    "get_phones",
    "get_pii_annotation_list",
    "get_pii_annotations",
    "get_ratio_annotation_list",
    "get_ratio_annotations",
    "get_ratio_list",
    "get_ratios",
    "get_regulation_annotation_list",
    "get_regulation_annotations",
    "get_regulation_list",
    "get_regulations",
    "get_rfc_annotations",
    "get_ruc_annotations",
    "get_rut_annotations",
    "get_trademark_annotation_list",
    "get_trademark_annotations",
    "get_trademark_list",
    "get_trademarks",
    "get_url_annotation_list",
    "get_url_annotations",
    "get_url_list",
    "get_urls",
    "get_vat_annotations",
]
