"""Definition extraction for Portuguese.

A definition is reported where a term gets its meaning or its short name:

* ``doravante denominada “CONTRATANTE”``, ``adiante designada por Cedente``, ``a seguir "Vendedor"``
* ``(o "Contratante")``, ``(em conjunto, as “Partes”)``
* ``"Software" significa ...``, ``Afiliada: significa ...``, ``«Dados pessoais», informação ...`` in a list
* ``entende-se por consumidor a pessoa ...``, ``Consumidor é toda pessoa ...``
* ``Lei Geral de Proteção de Dados (LGPD)``, when the letters are the initials of the words before them

``coords`` cover the term alone, without quote marks; ``name`` is the term and ``text`` the sentence or line
around it. "O contrato é nulo" says something about a contract and defines nothing.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator, Iterator
from typing import Final

import regex as re

from lexnlp.extract.common.annotations.definition_annotation import DefinitionAnnotation
from lexnlp.extract.common.pattern_found import PatternFound

_OPEN_PTN: Final = r"[\"“”„«‘]"
_CLOSE_PTN: Final = r"[\"”“»’]"
_QUOTED_PTN: Final = rf"{_OPEN_PTN}\s?[^\"“”„«»\n]{{1,80}}+{_CLOSE_PTN}"
# Capitalised words: "Partes Relacionadas", "Data de Início", "CONTRATANTE".
_CAPITALS_PTN: Final = r"(?-i:\p{Lu}[\p{L}\d&/-]*+(?:[ \n](?:(?:d[aeo]s?|e|em|para)[ \n])?\p{Lu}[\p{L}\d&/-]*+){0,5}+)"
_ARTICLE_PTN: Final = r"(?:(?:os?|as?|ao?s?|à|um|uma)\s+)"
_NAMED_PTN: Final = (
    r"(?:denominad|designad|chamad|referid|identificad|intitulad|nomead|definid|qualificad|mencionad|abreviad)"
    r"(?:[oa]s?|[oa]\([oa]\)|\([oa]\))"
)
_ADVERB_PTN: Final = (
    r"(?:simplesmente|também|apenas|só|somente|abreviadamente|conjuntamente|individualmente|coletivamente|"
    r"em\s+conjunto|genericamente|indistintamente|respectivamente)"
)
_FURTHER_PTN: Final = rf"(?:\s*(?:,|/|\be/ou\b|\be\b|\bou\b)\s*{_ARTICLE_PTN}?{_QUOTED_PTN}){{0,6}}"

_HEREINAFTER_RE: Final = re.compile(
    rf"\b(?:(?:doravante|adiante|a\s+seguir|(?:de\s+ora|daqui)\s+(?:em|por)\s+diante|ora)\b"
    rf"(?:[\s,]+(?:{_ADVERB_PTN}|{_NAMED_PTN}|por|como|de)\b){{0,5}}+"
    rf"|{_NAMED_PTN}(?:[\s,]+(?:{_ADVERB_PTN}|por|como|de)\b){{0,3}}+(?=[\s,:]*{_ARTICLE_PTN}?{_OPEN_PTN}))"
    rf"[\s,:]*{_ARTICLE_PTN}?"
    rf"(?:(?P<quoted>{_QUOTED_PTN}{_FURTHER_PTN})|(?P<plain>{_CAPITALS_PTN})"
    rf"|(?<={_NAMED_PTN}(?:\s+(?:por|como|{_ADVERB_PTN}))?\s+)(?P<lower>\p{{Ll}}{{4,30}})(?=\s*[,.;)]))",
    re.IGNORECASE,
)
_PARENTHESES_RE: Final = re.compile(
    rf"\(\s*(?:(?:{_ARTICLE_PTN}|{_ADVERB_PTN}|{_NAMED_PTN}|cada\s+um[a]?|cada|quando|por|como|se|ou|e|,)[\s,]*){{0,8}}+"
    rf"(?P<quoted>{_QUOTED_PTN}(?:[\s,]*(?:(?:{_ARTICLE_PTN}|{_ADVERB_PTN}|e/ou|ou|e|,|cada\s+um[a]?|quando)[\s,]*){{0,6}}+"
    rf"{_QUOTED_PTN}){{0,6}})\s*\)",
    re.IGNORECASE,
)
_MEANS_PTN: Final = (
    r"(?:significa(?:m|rá|rão)?|refere(?:m)?-se|designa(?:m|rá)?|quer(?:em)?\s+dizer|denota(?:m)?|"
    r"corresponde(?:m)?\s+a|equivale(?:m)?\s+a|(?:é|são)\s+definid[oa]s?\s+como|(?:tem|têm|terá|terão)\s+o\s+significado|"
    r"entende-se|deve(?:rá)?\s+ser\s+entendid[oa]|inclui(?:rá|em)?|abrange(?:m|rá)?|compreende(?:m|rá)?)"
)
_PURPOSE_PTN: Final = r"(?:\s*,?\s*para\s+(?:os\s+)?(?:fins|efeitos)\s+[^,;:\n]{1,80},)?"
_QUOTED_MEANS_RE: Final = re.compile(
    rf"(?P<quoted>{_QUOTED_PTN}(?:\s+(?:ou|e)\s+{_QUOTED_PTN}){{0,3}}){_PURPOSE_PTN}\s*"
    rf"(?::(?=\s*\p{{L}})|[:–-]?\s*{_MEANS_PTN}\b"
    rf"|(?:é|são)\s+(?:os?|as?|uma?|tod[oa]s?|qualquer|quaisquer|aquel[ea]s?)\b)",
    re.IGNORECASE,
)
_ITEM_PTN: Final = r"(?:\(?(?:[a-z]{1,2}|[ivxlc]{1,6}|\d{1,2})\)|[IVXLC]{1,7}(?:\s?[.–—\x96-]|[ ]{2}|[ ]\x96)|\d{1,2}(?:\.\d{1,2}){0,3}\.?[ºª°]?|[•▪–—-])"
# "Partes Relacionadas: significa ...", "Afiliada significa ..." at the start of a line.
_LINE_MEANS_RE: Final = re.compile(
    rf"^[ \t]*(?:{_ITEM_PTN}[ \t]+)?{_ARTICLE_PTN}?(?P<term>{_CAPITALS_PTN}(?:[ ]\p{{Ll}}[\p{{L}}-]*+){{0,4}}?)"
    rf"(?:[ ]?[:–-][ ]?designa(?:m)?|[ ]?[:–-]?[ ]?(?:significa(?:m)?|quer(?:em)?\s+dizer|refere(?:m)?-se\s+a|"
    rf"(?:é|são)\s+definid[oa]s?\s+como))\b",
    re.IGNORECASE | re.MULTILINE,
)
_EVERY_PTN: Final = r"(?:tod[oa]s?|qualquer|quaisquer|aquel[ea]s?|aquilo|quem)\b"
_TERM_WORDS_PTN: Final = r"\p{L}[\p{L}-]*+(?:[ \n]\p{L}[\p{L}-]*+){0,6}?"
_UNDERSTOOD_RE: Final = re.compile(
    rf"\b(?:entende(?:m|r)?-se(?:-[áã]o?)?\s+(?:por|como)\s+{_ARTICLE_PTN}?(?P<term>{_QUOTED_PTN}|{_TERM_WORDS_PTN})"
    rf"\s*,?\s+(?:os?|as?|uma?|{_EVERY_PTN})\s"
    # With the purpose stated an article is enough, without it "considera-se nula a cláusula" would match.
    rf"|para\s+(?:os\s+)?(?:fins|efeitos)\s+[^,;:\n]{{1,80}},\s+consideram?-se\s+{_ARTICLE_PTN}?"
    rf"(?P<term>{_QUOTED_PTN}|{_TERM_WORDS_PTN})\s*,?\s+(?:os?|as?|uma?|{_EVERY_PTN})\s"
    rf"|considera(?:m)?-se\s+{_ARTICLE_PTN}?(?P<term>{_QUOTED_PTN}|{_TERM_WORDS_PTN})\s*,?\s+"
    rf"(?:{_EVERY_PTN}|a\s+pessoa|o\s+conjunto))",
    re.IGNORECASE,
)
# "Consumidor é toda pessoa ...": the subject opens the sentence, the provision or the item.
_IS_EVERY_RE: Final = re.compile(
    rf"(?:^|[.;:]\s|(?:art\.|artigo|§)\s?\d{{1,4}}\s?[º°.ª]{{0,2}}(?:-[A-Z])?\s?[.–-]?\s|{_ITEM_PTN}[ \t]+)[ \t]*"
    rf"{_ARTICLE_PTN}?(?P<term>\p{{L}}[\p{{L}}-]*+(?:[ ]\p{{L}}[\p{{L}}-]*+){{0,4}}?)\s+(?:é|são)\s+{_EVERY_PTN}",
    re.IGNORECASE | re.MULTILINE,
)
_LIST_HEAD_RE: Final = re.compile(
    r"(?:para\s+(?:os\s+)?(?:fins|efeitos)\b|consideram?-se|entendem?-se|definições|defini[- ]se|significado)"
    r"[^\n:;]{0,200}+(?:\n[^\n:;]{1,120}+)?:[ \t]*(?=\n|[IVX(a])",
    re.IGNORECASE,
)
_LIST_ITEM_RE: Final = re.compile(
    rf"[ \t]*{_ITEM_PTN}[ \t]*(?:(?P<quoted>{_QUOTED_PTN})[ \t]*[,:–-]|(?P<term>\p{{L}}[\p{{L}} /,()-]{{1,70}}?)[ ]?(?::|\s[–—]\s))"
)
_LIST_END_RE: Final = re.compile(r"[ \t]*(?:art\.|artigo|§|parágrafo|cláusula|capítulo|seção|secção)", re.IGNORECASE)
_ACRONYM_RE: Final = re.compile(
    r"(?<=[\p{L}\d][ \n]{1,2})(?:\((?P<term>\p{Lu}[\p{L}\d&.-]{1,11})\)|[–—-][ ](?P<term>\p{Lu}[\p{Lu}\d]{1,9})\b(?![ \t]*[-–/]))"
)
_WORD_RE: Final = re.compile(r"\p{L}[\p{L}'’-]*+")
_STATE_CODES: Final = frozenset(
    [
        "AC",
        "AL",
        "AM",
        "AP",
        "BA",
        "CE",
        "DF",
        "ES",
        "GO",
        "MA",
        "MG",
        "MS",
        "MT",
        "PA",
        "PB",
        "PE",
        "PI",
        "PR",
        "RJ",
        "RN",
        "RO",
        "RR",
        "RS",
        "SC",
        "SE",
        "SP",
        "TO",
    ]
)
# Words that open a sentence of this shape without naming anything.
_NOT_A_TERM_RE: Final = re.compile(
    r"(?:(?:ele|ela|eles|elas|isso|isto|est[ea]s?|ess[ea]s?|aquel[ea]s?|aquilo|que|quem|não|também|como|se|§|art)\b"
    r"|.*\s(?:a\s+\p{L}+[aei]r|sobre|de|d[ao]s?|a|em|n[ao]s?|por|para|com|que|e|ou)\Z)",
    re.IGNORECASE | re.DOTALL,
)
_LEADING_ARTICLE_RE: Final = re.compile(r"(?-i:os?|as?)\s+(?=\p{L})")
_SENTENCE_BREAK_RE: Final = re.compile(r"\n|[.;!?]\s+(?=\p{Lu}|\()|[;!?]")
_CONTEXT_WINDOW: Final = 600


class PortugueseParsingMethods:
    """Definition matchers that can be used on one phrase."""

    @staticmethod
    def match_pt_def_by_parenthesised_label(phrase: str) -> list[PatternFound]:
        """
        Match quoted labels in parentheses: ``(o "Contratante")``, ``(o "Locador" ou "Locatário")``.

        One result per label, probability 85. start and end are those of the parentheses.
        """
        results: list[PatternFound] = []
        for match in _PARENTHESES_RE.finditer(phrase):
            for start, end in _quoted_terms(phrase, *match.span("quoted")):
                entry = PatternFound()
                entry.name = phrase[start:end]
                entry.start, entry.end = match.span()
                entry.probability = 85
                results.append(entry)
        return results


def _trim(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Drop blanks, quote marks and the article around a term; None if no name is left."""
    while start < end and (text[start].isspace() or text[start] in "\"“”„«»‘’'*,"):
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in "\"“”„«»‘’'*,.:"):
        end -= 1
    article = _LEADING_ARTICLE_RE.match(text, start, end)
    if article is not None:
        start = article.end()
    if not re.search(r"\p{L}{2}|\p{Lu}", text[start:end]) or _NOT_A_TERM_RE.match(text, start, end):
        return None
    return start, end


def _quoted_terms(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    """Yield the spans of the quoted terms between two positions."""
    for quoted in re.finditer(_QUOTED_PTN, text, pos=start, endpos=end):
        span = _trim(text, *quoted.span())
        if span is not None:
            yield span


def _is_acronym_of(letters: str, words: list[str]) -> bool:
    """
    Say whether the letters are the initials of the last words, in order.

    Short words in lower case may be skipped and so may one capitalised word, as in "Empresa Brasileira de
    Correios e Telégrafos (ECT)". The first letter belongs to a capitalised word.
    """
    # (letters still to place, capitalised words skipped) reachable before each word, from the last one back.
    states = {(len(letters), 0)}
    for word in reversed(words):
        following: set[tuple[int, int]] = set()
        capital = word[0].isupper()
        for left, skipped in states:
            if word[0].upper() == letters[left - 1]:
                if left == 1:
                    if capital:
                        return True
                    continue
                following.add((left - 1, skipped))
            if left < len(letters):
                if not capital and len(word) <= 5:
                    following.add((left, skipped))
                elif skipped == 0 and len(letters) > 2:
                    following.add((left, 1))
        if not following:
            return False
        states = following
    return False


def _acronyms(text: str) -> Iterator[tuple[int, int]]:
    for match in _ACRONYM_RE.finditer(text):
        name = match.group("term").rstrip(".-")
        letters = "".join(c for c in name if c.isupper())
        if len(letters) < 2 or name in _STATE_CODES:
            continue
        before = text[max(0, match.start() - 160) : match.start()].rpartition("\n\n")[2]
        # Words cut by the window or across punctuation do not belong to the name.
        words = _WORD_RE.findall(re.split(r"[.;:,()]", before)[-1])
        if _is_acronym_of(letters, words[-14:]):
            yield match.start("term"), match.start("term") + len(name)


def _definition_list_terms(text: str) -> Iterator[tuple[int, int]]:
    """Yield the terms of the lists introduced by "Para os efeitos desta Lei, considera-se:"."""
    done = 0
    for head in _LIST_HEAD_RE.finditer(text):
        if head.start() < done:
            continue
        position = head.end()
        while position < len(text):
            line_end = text.find("\n", position)
            line_end = len(text) if line_end < 0 else line_end
            if _LIST_END_RE.match(text, position, line_end):
                break
            item = _LIST_ITEM_RE.match(text, position, line_end)
            if item is not None:
                yield item.span(item.lastgroup)
            position = line_end + 1
        done = position


def _candidates(text: str) -> Iterator[tuple[int, int]]:
    """Yield the spans of possible terms, in no order and with repetitions."""
    for pattern in (_HEREINAFTER_RE, _PARENTHESES_RE, _QUOTED_MEANS_RE):
        for match in pattern.finditer(text):
            if match.lastgroup == "quoted":
                yield from _quoted_terms(text, *match.span("quoted"))
            else:
                yield match.span(match.lastgroup)
    for pattern in (_LINE_MEANS_RE, _UNDERSTOOD_RE, _IS_EVERY_RE):
        for match in pattern.finditer(text):
            yield match.span("term")
    yield from _definition_list_terms(text)
    yield from _acronyms(text)


def _context(text: str, start: int, end: int) -> str:
    """Return the sentence or line around a term."""
    left = max(0, start - _CONTEXT_WINDOW)
    for sentence_break in _SENTENCE_BREAK_RE.finditer(text, left, start):
        left = sentence_break.end()
    right = _SENTENCE_BREAK_RE.search(text, end, end + _CONTEXT_WINDOW)
    return text[left : right.start() if right else end + _CONTEXT_WINDOW].strip().rstrip(".")


class PtDefinitionsParser:
    """Finds definitions. Keeps no state between calls."""

    def parse(self, text: str, locale: str = "pt") -> Generator[DefinitionAnnotation]:
        """Yield the definitions in text order, each term where it is defined, without overlaps."""
        spans = {span for candidate in _candidates(text) if (span := _trim(text, *candidate)) is not None}
        end_of_previous = 0
        for start, end in sorted(spans, key=lambda span: (span[0], -span[1])):
            if start < end_of_previous:
                continue
            end_of_previous = end
            yield DefinitionAnnotation(
                coords=(start, end),
                locale=locale,
                name=" ".join(text[start:end].split()),
                text=_context(text, start, end),
            )


def make_pt_definitions_parser() -> PtDefinitionsParser:
    """Build the parser of Portuguese definitions."""
    return PtDefinitionsParser()


parser = make_pt_definitions_parser()


def get_definition_annotations(text: str, language: str = "pt") -> Generator[DefinitionAnnotation]:
    """Yield the terms defined in the text; ``language`` becomes the locale of the annotations."""
    yield from parser.parse(text, language)


def get_definition_annotation_list(text: str, language: str = "pt") -> list[DefinitionAnnotation]:
    """Return what :func:`get_definition_annotations` yields as a list."""
    return list(get_definition_annotations(text, language))


def get_definitions(text: str, language: str = "pt") -> Generator[dict]:
    """Yield the definitions as dictionaries; see :func:`get_definition_annotations`."""
    for annotation in parser.parse(text, language):
        yield annotation.to_dictionary()


def get_definition_list(text: str, language: str = "pt") -> list[dict]:
    """Return what :func:`get_definitions` yields as a list."""
    return list(get_definitions(text, language))


__all__ = [
    "PortugueseParsingMethods",
    "PtDefinitionsParser",
    "get_definition_annotation_list",
    "get_definition_annotations",
    "get_definition_list",
    "get_definitions",
    "make_pt_definitions_parser",
    "parser",
]
