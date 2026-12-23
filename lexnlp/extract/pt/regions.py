"""Countries whose Portuguese-language rules differ.

The extractors take ``region``, an ISO 3166 country code. None means Brazil.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from typing import Final

DEFAULT_REGION: Final = "BR"

#: Country names as the annotations report them.
COUNTRY_NAMES: Final = {
    "BR": "Brazil",
    "PT": "Portugal",
    "AO": "Angola",
    "MZ": "Mozambique",
    "CV": "Cape Verde",
    "GW": "Guinea-Bissau",
    "ST": "Sao Tome and Principe",
    "TL": "Timor-Leste",
}


def normalize_region(region: str | None) -> str:
    """
    Return the upper-case country code, Brazil for None and "".

    Raises ValueError for countries without Portuguese-language law: a typo must not silently mean Brazil.
    """
    code = (region or DEFAULT_REGION).upper()
    if code not in COUNTRY_NAMES:
        raise ValueError(f"No Portuguese rules for the region {region!r}. Known regions: {', '.join(COUNTRY_NAMES)}.")
    return code


__all__ = ["COUNTRY_NAMES", "DEFAULT_REGION", "normalize_region"]
