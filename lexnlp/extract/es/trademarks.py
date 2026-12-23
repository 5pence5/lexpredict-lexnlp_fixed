"""Trademarks and company names with their legal form in Spanish texts.

A trademark is a name with a mark ("Danone®", "Cola Cao™", "Bimbo (R)") or a quoted name behind the word "marca"
("la marca «Zara»"). Company names end in a legal form of a Spanish-speaking country: "Iberia, S.A.", "Cemex, S.A.B. de
C.V.", "Mercado Libre S.R.L.", "Bancolombia S.A.", "Copec SpA".
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

import regex as re

from lexnlp.extract.common.annotations.trademark_annotation import TrademarkAnnotation

_NAME_WORD = r"[\p{Lu}\p{N}][\p{L}\p{N}&'’.\-]{0,40}+"
TRADEMARK_PTN_RE = re.compile(
    rf"(?<![\p{{L}}\p{{N}}])(?P<name>(?:[\p{{L}}\p{{N}}][\p{{L}}\p{{N}}&'’\-]{{0,40}}(?=[™®Ⓡ])"
    rf"|{_NAME_WORD}(?:[ \u00a0]{_NAME_WORD}){{0,4}}))\s?(?:[™®Ⓡ]|\((?:R|TM)\)|(?<=\s)TM(?!\w))"
    r"|(?i:(?<!\w)marcas?(?:\s++(?:registradas?|comercial(?:es)?|denominativas?|mixtas?|nacional(?:es)?|n[uú]m\.\s?\d++))"
    r"{0,3}\s++)[\"“«'](?P<name>[^\"”»'\n]{1,80})[\"”»']"
)

#: legal forms, longest first
LEGAL_FORM_PTN = (
    r"(?:S\.?\s?A\.?\s?(?:P\.?\s?I\.?|B\.?)?\s?(?:de|DE)\s?C\.?\s?V\.?"
    r"|S\.?\s?(?:de|DE)\s?R\.?\s?L\.?(?:\s?(?:de|DE)\s?C\.?\s?V\.?)?"
    r"|S\.\s?[AL]\.\s?[ULPACSE]\.?(?!\w)|S\.\s?R\.\s?L\.?|S\.\s?C\.\s?[ALPR]\.?|E\.\s?I\.\s?R\.\s?L\.?|S\.\s?[ALC]\.|S/A"
    r"|S\.\s?en\s?C\.(?:\s?(?:por|p\.)\s?A\.)?|A\.\s?I\.\s?E\.|U\.\s?T\.\s?E\.|S\.\s?Coop\."
    r"|(?:SAU|SLU|SLP|SLL|SAL|SRL|SAS|SAC|SAA|EIRL|SpA|SPA|SA|SL|SE|AIE|UTE)(?!\w)|(?:LTDA|Ltda)\.?)"
)
ENTITY_SUFFIX_RE = re.compile(
    r"(?<![\p{L}\p{N}])(?P<full>\p{Lu}[\p{L}\p{N}&'’.\-]{0,40}?"
    r"(?:[ \u00a0](?:(?:de|del|la|las|los|el|y|e|&|en|para)[ \u00a0]){0,3}[\p{Lu}\p{N}][\p{L}\p{N}&'’.\-]{0,40}?){0,8}?"
    rf",?[ \u00a0]{LEGAL_FORM_PTN})(?!\w)"
)


def get_trademark_annotations(text: str) -> Generator[TrademarkAnnotation]:
    """Yield the trademarks of a Spanish text. ``trademark`` is the name; the span takes in "®", but not quotes."""
    for match in TRADEMARK_PTN_RE.finditer(text):
        coords = match.span("name") if text[match.end() - 1] in "\"”»'" else match.span()
        yield TrademarkAnnotation(
            coords=coords, trademark=match.group("name").strip(), text=text[slice(*coords)], locale="es"
        )


def get_trademark_annotation_list(text: str) -> list[TrademarkAnnotation]:
    """Return the trademarks of a Spanish text; see :func:`get_trademark_annotations`."""
    return list(get_trademark_annotations(text))


def get_trademarks(text: str) -> Generator[str]:
    """Yield the names of the trademarks of a Spanish text."""
    for annotation in get_trademark_annotations(text):
        yield annotation.trademark


def get_trademark_list(text: str) -> list[str]:
    """Return the names of the trademarks of a Spanish text."""
    return list(get_trademarks(text))


def get_entity_suffix_annotations(text: str) -> Generator[TrademarkAnnotation]:
    """Yield company names with a legal form ("Iberia, S.A."), in the container the Portuguese module uses."""
    for match in ENTITY_SUFFIX_RE.finditer(text):
        name = match.group("full")
        yield TrademarkAnnotation(coords=match.span("full"), trademark=name, text=name, locale="es")


def get_entity_suffix_list(text: str) -> list[TrademarkAnnotation]:
    """Return the company names with a legal form; see :func:`get_entity_suffix_annotations`."""
    return list(get_entity_suffix_annotations(text))
