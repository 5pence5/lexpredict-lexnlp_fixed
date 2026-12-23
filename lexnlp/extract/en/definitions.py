__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from bisect import bisect_right
from collections.abc import Generator

from lexnlp.extract.common.annotation_locator_type import AnnotationLocatorType
from lexnlp.extract.common.annotations.definition_annotation import DefinitionAnnotation
from lexnlp.extract.en.definition_parsing_methods import (
    DefinitionCaught,
    get_definition_list_in_sentence,
    get_normalized_sentence,
)
from lexnlp.extract.en.definition_structure import DefinitionSpan, find_definition_spans
from lexnlp.extract.ml.en.definitions.definition_candidate_detector import DefinitionCandidateDetector
from lexnlp.nlp.en.segments.sentences import get_sentence_span


def get_definitions_in_sentence(sentence: str, return_sources=False, decode_unicode=True) -> Generator:
    definitions = get_definition_list_in_sentence((0, len(sentence), sentence), decode_unicode)
    for df in definitions:
        if return_sources:
            yield df.name, df.text
        else:
            yield df.name


def get_definition_objects_list(
    text, decode_unicode=True, spans: list[DefinitionSpan] | None = None
) -> list[DefinitionCaught]:
    """
    :param text: text to search for definitions
    :param decode_unicode: replace typographic quotes and the like by ASCII characters in the source sentences
    :param spans: definitions which were already found in ``text``, by default those the rules find
    :return: a list of found definitions - objects of class DefinitionCaught
    """
    if spans is None:
        spans = find_definition_spans(text)
    if not spans:
        return []
    sentences = list(get_sentence_span(text))
    starts = [sentence[0] for sentence in sentences]
    definitions = []
    for span in spans:
        start, end = span.term_span
        i = bisect_right(starts, start) - 1
        inside = i >= 0 and start < sentences[i][1]
        source = sentences[i][2] if inside else text[start:end]
        definitions.append(
            DefinitionCaught(
                get_normalized_sentence(span.term, decode_unicode),
                get_normalized_sentence(source, decode_unicode),
                span.term_span,
                structure=span,
            )
        )
    return definitions


# Call parser_ml_classifier.load_compressed() before using AnnotationLocatorType.MlWordVectorBased
parser_ml_classifier = DefinitionCandidateDetector()


def _locate_definitions(text: str, decode_unicode: bool, locator_type: AnnotationLocatorType) -> list[DefinitionCaught]:
    spans = None
    if locator_type == AnnotationLocatorType.MlWordVectorBased:
        if not parser_ml_classifier.initialized:
            raise Exception('"parser_ml_classifier" object should be initialized (call load_compressed method)')
        spans = parser_ml_classifier.find_definition_spans(text)
    return get_definition_objects_list(text, decode_unicode, spans)


def get_definition_annotations(text: str, **kwargs) -> Generator[DefinitionAnnotation]:
    decode_unicode = kwargs.get("decode_unicode", True)
    locator_type = kwargs.get("locator_type", AnnotationLocatorType.RegexpBased)

    for d in _locate_definitions(text, decode_unicode, locator_type):
        structure = d.structure
        meaning = structure.meaning_span if structure else None
        ant = DefinitionAnnotation(
            coords=d.coords,
            text=d.text,
            name=d.name,
            kind=structure.kind if structure else None,
            definition=text[slice(*meaning)] if meaning else None,
            definition_coords=meaning,
            aliases=structure.aliases if structure else (),
            scope=structure.scope if structure else None,
        )
        yield ant


def get_definitions(
    text: str,
    return_sources=False,
    decode_unicode=True,
    return_coords=False,
    locator_type: AnnotationLocatorType = AnnotationLocatorType.RegexpBased,
) -> Generator:
    """
    Find possible definitions in natural language in text.
    The text will be split to sentences first.
    :param return_coords: returns a (x, y) tuple in each record. x - definition's text start, y - definition's text end
    :param decode_unicode:
    :param return_sources: returns a tuple with the extracted term and the source sentence
    :param text: the input text
    :param locator_type: use default (Regexp-based) or ML-based locator
    :return: Generator[name] or Generator[name, text] or Generator[name, text, coords]
    """
    for df in _locate_definitions(text, decode_unicode, locator_type):
        if return_coords:
            yield df.name, df.text, (df.coords[0], df.coords[1])
        elif return_sources:
            yield df.name, df.text
        else:
            yield df.name


def get_definitions_explicit(
    text, decode_unicode=True, locator_type: AnnotationLocatorType = AnnotationLocatorType.RegexpBased
) -> Generator:
    yield from get_definitions(
        text, return_sources=True, decode_unicode=decode_unicode, return_coords=True, locator_type=locator_type
    )
