"""German (de) extraction support for LexNLP.

Surfaces the extractors for identifiers, distances, ratios, web addresses,
trademarks, phone numbers and email addresses.
The existing per-feature extractors (``amounts``, ``citations``,
``courts``, ``dates``, ``definitions``, …) remain importable directly
from their submodules.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from lexnlp.extract.de.distances import get_distance_annotation_list, get_distance_annotations
from lexnlp.extract.de.identifiers import (
    DeIdentifierMatch,
    get_hrb_annotations,
    get_iban_annotations,
    get_identifier_annotation_list,
    get_identifier_annotations,
    get_labelled_number_annotations,
    get_register_annotations,
    get_steuer_idnr_annotations,
    get_uid_annotations,
    get_ust_idnr_annotations,
)
from lexnlp.extract.de.pii import get_email_list, get_phone_annotation_list, get_phone_annotations
from lexnlp.extract.de.ratios import get_ratio_annotation_list, get_ratio_annotations
from lexnlp.extract.de.trademarks import get_trademark_annotation_list, get_trademark_annotations
from lexnlp.extract.de.urls import get_url_annotation_list, get_url_annotations

__all__ = [
    "DeIdentifierMatch",
    "get_distance_annotation_list",
    "get_distance_annotations",
    "get_email_list",
    "get_hrb_annotations",
    "get_iban_annotations",
    "get_identifier_annotation_list",
    "get_identifier_annotations",
    "get_labelled_number_annotations",
    "get_phone_annotation_list",
    "get_phone_annotations",
    "get_ratio_annotation_list",
    "get_ratio_annotations",
    "get_register_annotations",
    "get_steuer_idnr_annotations",
    "get_trademark_annotation_list",
    "get_trademark_annotations",
    "get_uid_annotations",
    "get_url_annotation_list",
    "get_url_annotations",
    "get_ust_idnr_annotations",
]
