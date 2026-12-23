"""Law extraction for German.

References to legislation ("§ 823 Abs. 1 BGB", "Art. 6 DSGVO", "Verordnung (EU) 2016/679", "Aktiengesetz") are
found without any preparation, see :mod:`lexnlp.extract.de.statutes`.

A :class:`LawsParser` adds names from data frames of the caller. Assign it to ``parser`` of this module to have
its results merged into those of the functions below.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from bisect import bisect_left
from collections.abc import Generator

from pandas import DataFrame

from lexnlp.extract.common.annotations.law_annotation import LawAnnotation
from lexnlp.extract.de.language_tokens import DeLanguageTokens
from lexnlp.extract.de.statutes import find_statutes
from lexnlp.utils.lines_processing.line_processor import LineProcessor, LineSplitParams
from lexnlp.utils.parse_df import DataframeEntityParser

ANNOTATION_SET_NAME = "Laws and Rules"


class LawsParser:
    def __init__(self, gesetze_df: DataFrame, verordnungen_df: DataFrame, concept_df: DataFrame):
        parse_columns = ("Kurztitel", "Titel", "Abkürzung")
        dependent_columns = {"Titel": "External Reference Normalized"}
        preformed_entity = {
            "External Reference Type": "Laws and Rules",
            "External Reference Source": "BaFin",
            "External Reference Issuing Country": "Germany",
        }
        split_params = LineSplitParams()
        split_params.line_breaks = {".", ";", "!", "?"}
        split_params.abbreviations = DeLanguageTokens.abbreviations
        split_params.abbr_ignore_case = True
        proc = LineProcessor(line_split_params=split_params)

        self.gesetze_parser = DataframeEntityParser(
            gesetze_df,
            parse_columns,
            result_columns=dependent_columns,
            preformed_entity=preformed_entity,
            line_processor=proc,
        )

        self.verordnungen_parser = DataframeEntityParser(
            verordnungen_df,
            parse_columns,
            result_columns=dependent_columns,
            preformed_entity=preformed_entity,
            line_processor=proc,
        )

        parse_columns = ("b",)
        dependent_columns = {"b": "External Reference Normalized", "a": "External Reference Type"}
        preformed_entity.pop("External Reference Type")

        self.concept_parser = DataframeEntityParser(
            concept_df,
            parse_columns,
            result_columns=dependent_columns,
            preformed_entity=preformed_entity,
            line_processor=proc,
        )

    def parse(self, text: str, locale: str = "de") -> Generator[LawAnnotation]:
        for entity_parser in (self.gesetze_parser, self.verordnungen_parser, self.concept_parser):
            for entity in entity_parser.get_entity_list(text):
                start, end = entity["location_start"], entity["location_end"]
                # the entity parser includes the characters around the phrase
                while start < end and not text[start].isalnum():
                    start += 1
                while end > start and not text[end - 1].isalnum():
                    end -= 1
                yield LawAnnotation(name=entity["source"], coords=(start, end), text=entity["source"], locale=locale)


parser: LawsParser | None = None


def get_law_annotations(text: str, language: str = "de", region: str | None = None) -> Generator[LawAnnotation]:
    """
    Yield references to legislation, in the order of the text.

    ``name`` is the whole reference with normalized blanks. Every annotation also has the attributes
    ``provision`` ("§ 5 Abs. 2"), ``law`` ("BGB"), ``title`` ("Bürgerliches Gesetzbuch", if known) and
    ``country`` ("DE", "AT", "CH", "EU", "INT" for a treaty, or None).

    Parameters:
        text (str): Text to scan.
        language (str): Locale of the annotations.
        region (str | None): ISO code of the country the text comes from ("DE", "AT", "CH"). It decides between
            laws of the same name: "StGB" has no country without it. "CH" also makes the bare words "OR" and "BV"
            laws.
    """
    annotations = []
    for reference in find_statutes(text, region):
        annotation = LawAnnotation(
            name=reference.name, coords=reference.coords, text=text[slice(*reference.coords)], locale=language
        )
        annotation.provision = reference.provision
        annotation.law = " ".join(reference.law.split())
        annotation.title = reference.title
        annotation.country = reference.country
        annotations.append(annotation)
    if parser:
        taken = [a.coords for a in annotations]
        for annotation in parser.parse(text, language):
            start, end = annotation.coords
            position = bisect_left(taken, (end, 0))
            # The spans don't overlap each other, so only the last one which starts before the end can reach in
            if position and taken[position - 1][1] > start:
                continue
            annotation.provision, annotation.law, annotation.title = "", annotation.name, ""
            annotation.country = None
            annotations.append(annotation)
        annotations.sort(key=lambda a: a.coords)
    yield from annotations


def get_law_annotation_list(text: str, language: str = "de", region: str | None = None) -> list[LawAnnotation]:
    return list(get_law_annotations(text, language, region))


def get_laws(text: str, language: str = "de", region: str | None = None) -> Generator[dict]:
    for annotation in get_law_annotations(text, language, region):
        yield annotation.to_dictionary()


def get_law_list(text: str, language: str = "de", region: str | None = None) -> list[dict]:
    return list(get_laws(text, language, region))
