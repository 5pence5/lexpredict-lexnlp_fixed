"""Trademarks and company names in German text.

A trademark is a name with a mark ("Persil®", "Uhu (R)") or a quoted name behind a word such as "Marke" ("die Wortmarke
„Nivea“"). Company names end in a legal form of Germany, Austria or Switzerland ("Muster GmbH & Co. KG", "Beispiel
Ges.m.b.H.") and have functions of their own.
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

_WORD = r"[\p{Lu}\p{N}][\p{L}\p{N}&'’.+-]{0,40}+"
TRADEMARK_PTN_RE = re.compile(
    rf"(?<![\p{{L}}\p{{N}}])(?P<name>[\p{{L}}\p{{N}}][\p{{L}}\p{{N}}&'’+-]{{0,40}}+(?=\s?[™®Ⓡ])"
    rf"|{_WORD}(?:[ \u00a0]{_WORD}){{0,3}})\s?(?:[™®Ⓡ]|\((?:R|TM)\))"
)
QUOTED_PTN_RE = re.compile(
    r"(?<!\w)(?:[\p{L}/-]{0,25}[Mm]arken?|Marken(?:zeichen|name[ns]?)|Warenzeichens?)(?:\s(?:Nr\.\s\d{1,12}|mit\sdem\sNamen))?\s"
    r"[„\"»«‚](?P<name>[^„“”\"»«‚‘\n]{1,60})[“”\"«»‘]"
)

_LEGAL_FORM = (
    r"(?:(?:g?GmbH|AG|SE|UG(?:\s\(haftungsbeschränkt\))?|Ltd\.?|Stiftung|Ges\.?\s?m\.?\s?b\.?\s?H\.?)\s?(?:&|und)\s?"
    r"(?:Co\.?|Cie\.?|Compagnie)\.?\s?(?:KGaA|KG|OHG|oHG|OG)"
    r"|(?:g?GmbH|mbH|GesmbH|Ges\.\s?m\.\s?b\.\s?H\.|gAG|AG|SE|KGaA|KG|OHG|oHG|OG|GbR|eG|Gen|SCE|Sàrl|SA)"
    r"(?:\s?&\s?Co\.\s?KGaA)?|UG(?:\s\(haftungsbeschränkt\))?|FlexCo|FlexKapG"
    r"|PartG(?:\s?mbB)?|PartGmbB|e\.\s?V\.|e\.\s?U\.|e\.\s?K(?:fm|fr)?\.|e\.\s?G\.)"
)
ENTITY_SUFFIX_RE = re.compile(
    rf"(?<![\p{{L}}\p{{N}}.&-])(?P<full>[\p{{Lu}}\p{{N}}][\p{{L}}\p{{N}}&'’.+-]{{0,40}}?"
    rf"(?:[ \u00a0](?:(?:&|und|für|der|die|des|zur|von|in|am|im|mit|\+)[ \u00a0]){{0,2}}[\p{{Lu}}\p{{N}}(][\p{{L}}\p{{N}}&'’.+()-]{{0,40}}?){{0,7}}?"
    rf",?[ \u00a0]{_LEGAL_FORM})(?![\p{{L}}\p{{N}}]|-\p{{L}})"
)
# Capitalised words at the beginning of a sentence or before a name
_NO_NAME_RE = re.compile(
    r"(?:(?:[Dd]ie|[Dd]er|[Dd]as|[Dd]en|[Dd]em|[Dd]es|Den|Dem|Des|Eine?[rnms]?|Zwischen|Für|Bei|Von|Vom|Mit|Und|In|Im|An|Am|Auf|Firma|Fa\.|Gegen|Durch|Zur?|Zum|Nach|Als"
    r"|Wenn|Dass|Klägerin|Kläger|Beklagten?|Gesellschaft|Verkäuferin|Käuferin|Auftraggeberin|Auftragnehmerin|Mieterin|Vermieterin"
    r"|Aktien|Tochter|Arbeitgeberin|Schuldnerin|Gläubigerin|Herrn?|Frau)[ \u00a0])+"
)


def get_trademark_annotations(text: str) -> Generator[TrademarkAnnotation]:
    """Yield trademarks. ``trademark`` is the name; the span takes in "®", but no quotation marks."""
    found = [(match.span(), match.group("name")) for match in TRADEMARK_PTN_RE.finditer(text)]
    found += [(match.span("name"), match.group("name")) for match in QUOTED_PTN_RE.finditer(text)]
    end = 0
    for (start, stop), name in sorted(found):
        if article := _NO_NAME_RE.match(name):
            start += article.end()
            name = name[article.end() :]
        if start < end or not name:
            continue
        end = stop
        yield TrademarkAnnotation(coords=(start, stop), trademark=name.strip(), text=text[start:stop], locale="de")


def get_trademark_annotation_list(text: str) -> list[TrademarkAnnotation]:
    return list(get_trademark_annotations(text))


def get_trademarks(text: str) -> Generator[str]:
    for annotation in get_trademark_annotations(text):
        yield annotation.trademark


def get_trademark_list(text: str) -> list[str]:
    return list(get_trademarks(text))


def get_entity_suffix_annotations(text: str) -> Generator[TrademarkAnnotation]:
    """Yield company names with their legal form ("Muster GmbH & Co. KG")."""
    for match in ENTITY_SUFFIX_RE.finditer(text):
        start, end = match.span("full")
        if article := _NO_NAME_RE.match(text, start, end):
            start = article.end()
        name = text[start:end]
        if re.fullmatch(_LEGAL_FORM, name):
            continue
        yield TrademarkAnnotation(coords=(start, end), trademark=name, text=name, locale="de")


def get_entity_suffix_list(text: str) -> list[TrademarkAnnotation]:
    return list(get_entity_suffix_annotations(text))
