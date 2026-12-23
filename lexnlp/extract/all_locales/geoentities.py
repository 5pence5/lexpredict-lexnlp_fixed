__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

from lexnlp.config.en.geoentities_config import MIN_ALIAS_LEN
from lexnlp.extract.all_locales.languages import DEFAULT_LANGUAGE, LANG_DE, LANG_EN, Locale
from lexnlp.extract.common.annotations.geo_annotation import GeoAnnotation
from lexnlp.extract.common.geoentity_detector import GeoEntityLocator
from lexnlp.extract.de.geoentities import get_geoentity_annotations as get_geoentity_annotations_de
from lexnlp.extract.en.dict_entities import DictionaryEntry
from lexnlp.extract.en.geoentities import get_geoentity_annotations as get_geoentity_annotations_en

ROUTINE_BY_LOCALE = {LANG_EN.code: get_geoentity_annotations_en, LANG_DE.code: get_geoentity_annotations_de}


def get_geoentity_annotations(
    locale: str,
    text: str,
    geo_config_list: list[DictionaryEntry],
    conflict_resolving_field: str = "none",
    priority_direction: str = "asc",
    text_languages: list[str] | None = None,
    min_alias_len: int | None = None,
    prepared_alias_ban_list: dict[str, tuple[list[str], list[str]]] | None = None,
    simplified_normalization: bool = False,
) -> Generator[GeoAnnotation]:
    """
    Selects a locale-specific extraction routine and yields GeoAnnotation objects for geographic entities found in the text.

    Parameters:
        locale (str): Locale identifier (e.g., 'en_US') used to select the language-specific extraction routine.
        text (str): Text to analyze for geographic entities.
        geo_config_list (list[DictionaryEntry]): Dictionary entries and metadata that guide extraction and matching.
        conflict_resolving_field (str): Field name used to resolve conflicting matches; use 'none' to disable conflict resolution.
        priority_direction (str): Match priority direction ('asc' or 'desc') used when resolving ties.
        text_languages (list[str] | None): Optional list of language tags to prefer for ambiguous aliases; pass None to use defaults.
        min_alias_len (int | None): Optional minimum alias token length to consider; pass None to disable length filtering.
        prepared_alias_ban_list (dict[str, tuple[list[str], list[str]]] | None): Optional mapping from dictionary keys to (exact_bans, prefix_bans) to exclude specific aliases.
        simplified_normalization (bool): If True, apply a faster, reduced normalization routine when matching aliases.

    Returns:
        Generator[GeoAnnotation]: An iterator yielding GeoAnnotation objects for each detected geographic entity.
    """
    language = Locale(locale).language or DEFAULT_LANGUAGE.code
    routine = ROUTINE_BY_LOCALE.get(language)
    if routine is None:
        # Matching is driven by the caller's dictionary, not by grammar, so any language works as long as aliases
        # are looked up in that language.
        yield from GeoEntityLocator(
            language,
            geo_config_list,
            prepared_alias_ban_list,
            conflict_resolving_field=conflict_resolving_field,
            priority_direction=priority_direction,
            text_languages=text_languages,
            min_alias_len=min_alias_len or MIN_ALIAS_LEN,
            simplified_normalization=simplified_normalization,
        ).get_geoentity_annotations(text)
        return
    yield from routine(
        text,
        geo_config_list,
        conflict_resolving_field,
        priority_direction,
        text_languages,
        min_alias_len,
        prepared_alias_ban_list,
        simplified_normalization,
    )
