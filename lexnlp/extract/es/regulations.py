"""Regulation extraction for Spanish (es).

Reported are

- references to legislation, whole ("artículo 5 de la Ley Orgánica 4/2015, de 30 de marzo"), as
  :mod:`lexnlp.extract.es.laws` finds them;
- articles whose law is not named ("art. 5", "apartado 2 del art. 14"), but not the articles of a contract and not the
  headings of a law;
- official gazettes ("BOE-A-2018-16673", "BOE núm. 294, de 6 de diciembre de 2018", "DO L 119 de 4.5.2016").

The country is the one the reference tells. "Código Civil" or "art. 5" belong to no certain country: these get the
country of `region`, and an empty string without it.

Names of authorities ("Comisión Nacional Bancaria y de Valores", "Secretaría de Hacienda y Crédito Público") are no
regulations. ``RegulationsParser(include_authorities=True)`` reports them by the triggers of
``lexnlp/config/es/es_regulations.csv``.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import os
from bisect import bisect
from collections.abc import Iterator

import regex as re
from pandas import DataFrame, read_csv

from lexnlp.extract.common.annotations.regulation_annotation import RegulationAnnotation
from lexnlp.extract.common.base_path import lexnlp_base_path
from lexnlp.extract.es.laws import COUNTRY_NAMES, EUROPEAN_UNION, PARTS_RE
from lexnlp.extract.es.laws import parser as laws_parser

# --- formal Spanish citation patterns ----------------------------------------------------
# The parser finds acts with lexnlp.extract.es.laws. These patterns are kept for callers who import them.
# Covers state, autonomic and EU-derived norms commonly cited in BOE / DOG /
# DOGC / DOCM. Number formats: "4/2015" or "12345/2020"; optional "de DD de
# <mes> de YYYY" trailing tail.
_ACT_TYPE_RE = (
    r"(?:"
    r"Ley(?:\s+Orgánica|\s+Foral|\s+Ordinaria|\s+General)?|"
    r"Real\s+Decreto(?:-Ley|\s+Legislativo)?|"
    r"Decreto(?:-Ley|\s+Legislativo|\s+Foral)?|"
    r"Reglamento|"
    r"Orden(?:\s+Ministerial)?|"
    r"Resolución|"
    r"Instrucción|"
    r"Circular|"
    r"Directiva"
    r")"
)
FORMAL_CITATION_RE = re.compile(
    rf"(?P<full>{_ACT_TYPE_RE}\s+"
    r"(?:n[.º°]\s*)?"
    r"(?P<number>\d{1,5}(?:[/.-]\d{2,4})?)"
    r"(?:\s*,?\s*de\s+\d{1,2}\s+de\s+\p{L}+(?:\s+de\s+\d{4})?)?)",
    re.UNICODE | re.IGNORECASE,
)

# "art. 5", "artículo 1.234", "art. 5.2 LEC". Two patterns share group
# names so callers can iterate ``itertools.chain(re1.finditer(t),
# re2.finditer(t))`` and treat both as homogeneous matches.
ARTICLE_REFERENCE_RE = re.compile(
    r"(?P<full>(?:art\.?|artículo)\s*"
    r"(?P<number>\d+(?:\.\d+)*[ºª]?(?:\s+bis|\s+ter|\s+quater)?)"
    r"(?:\s*,?\s*(?:apartado|párrafo|inciso)\s*(?P<para>\d+[ºª]?))?)",
    re.UNICODE | re.IGNORECASE,
)
# "apartado 2 del art. 14", "párrafo 3 del artículo 5", "inciso b del art. 12"
PARAGRAPH_LEADING_REFERENCE_RE = re.compile(
    r"(?P<full>"
    r"(?:apartado\s*(?P<para>\d+[ºª]?)"
    r"|párrafo\s*(?P<parrafo>\d+[ºª]?|primero|segundo|tercero|cuarto|quinto)"
    r"|inciso\s*[\"']?(?P<inc>[a-z])[\"']?)"
    r"\s+del\s+(?:art\.?|artículo)\s*"
    r"(?P<number>\d+(?:\.\d+)*[ºª]?))",
    re.UNICODE | re.IGNORECASE,
)

# "Constitución Española", "CE/78", "CE 1978". "CE" is written in capitals and stands alone: the end of "Directiva
# 95/46/CE", "(CE)" and "marcado CE" mean the European Community.
CONSTITUTIONAL_REF_RE = re.compile(
    r"(?<![\w/(])(?<!(?i:marcado|marca|directiva|reglamento|norma|conformidad|certificado)\s)"
    r"(?P<full>(?i:Constitución\s+Española(?:\s+de\s+\d{4})?)|CE(?:[/\s]\d{2,4})?)(?![\w)])"
)

# --- articles without a law, official gazettes, authorities ------------------------------

_ARTICLE_RE = re.compile(r"(?<!\w)(?i:art[ií]culos?|arts?\.?)\s?[\dIVXLCup]")
# articles of a contract or of statutes of a company
_PRIVATE_RE = re.compile(
    r"\s*+,?\s*+(?:del?\s)?\s*+(?:(?i:el|la|los|las|est[eao]s?|dich[oa]s?|presentes?|citad[oa]s?|mism[oa]s?|nuestros?|sus?)\s++){0,3}"
    r"(?i:contratos?|acuerdos?|convenio|estatutos(?!\sde\slos)|condiciones|p[oó]liza|pliegos?|bases|anexo|escritura|cl[aá]usulas?|pacto|documento)(?!\w)"
)
_HEADING_BEFORE_RE = re.compile(r"(?:\A|\n)[^\S\n]*+\Z")
_HEADING_AFTER_RE = re.compile(r"\s?(?:\.\s?[-–—]|[-–—:]|\.\s+\p{Lu}|[^\S\n]*+(?:\n|\Z)|\.[^\S\n]*+(?:\n|\Z))")

_GAZETTE_DATE_PTN = r"(?:del?\s++)?(?:(?:fecha|d[ií]a)\s++)?(?:\d{1,2}\s++de\s++\p{Ll}{4,10}(?:\s++del?\s++\d{4})?|\d{1,2}[./-]\d{1,2}[./-]\d{2,4})(?!\d)"
_GAZETTE_NUMBER_PTN = r"(?:n[uú]ms?\.?|n[uú]mero|n\.?\s?[º°o]\.?|n(?:ro|o)\.)\s?\d{1,3}(?:\.\d{3})?(?![\d/])"
_GAZETTES = [
    (r"BOE|B\.O\.E\.|Bolet[ií]n\sOficial\sdel\sEstado", "Spain"),
    (r"BOCM|BOJA|DOGC|DOGV|BOPV|BOCYL|BOCyL|DOCM|BOIB|BOPA|BOC|BORM|BON|BOR|BOA|DOE|BORME|DOG", "Spain"),
    (r"DOF|D\.O\.F\.|Diario\sOficial\sde\sla\sFederaci[oó]n", "Mexico"),
    (r"Bolet[ií]n\sOficial\sde\sla\sRep[uú]blica\sArgentina|BORA", "Argentina"),
]
_GAZETTE_RES = [
    # the identifiers of https://www.boe.es: BOE-A-2018-16673
    (re.compile(r"(?<![\w-])BO(?:E|CM|RME)-[A-Z]-\d{4}-\d{1,6}(?![\w-])"), "Spain"),
    *(
        (
            re.compile(
                rf"(?<![\w-])(?:{names})\s?,?\s?(?:{_GAZETTE_NUMBER_PTN}(?:(?:\s*+,)?\s++{_GAZETTE_DATE_PTN})?|(?<=[\s,]){_GAZETTE_DATE_PTN})"
            ),
            country,
        )
        for names, country in _GAZETTES
    ),
    # "DO L 119 de 4.5.2016, p. 1", "DOUE L, 2024/1689"
    (
        re.compile(
            r"(?<![\w-])(?:DOUE|DOCE|DO|Diario\sOficial\sde\sla\sUni[oó]n\sEuropea)\s[LC],?\s(?:n\.?\s?[º°o]\s?)?\d{1,4}(?:/\d{1,4})?(?!\d)"
            rf"(?:(?:\s*+,)?\s++{_GAZETTE_DATE_PTN})?(?:,\sp(?:[aá]gs?|p)?\.\s\d{{1,4}}(?:[-–]\d{{1,4}})?)?"
        ),
        EUROPEAN_UNION,
    ),
]
# "Comisión Nacional Bancaria y de Valores": capitalised words and the small ones between them
_AUTHORITY_TAIL_PTN = r"(?:\s(?:(?:del?|la|las|los|el|y|e|para|en|a|al|sobre)\s){0,3}\p{Lu}[\p{L}-]++){0,12}+"


class RegulationsParser:
    """Finds Spanish legal references; it keeps no state between calls."""

    def __init__(self, regulations_dataframe: DataFrame | None = None, include_authorities: bool = False):
        """
        :param regulations_dataframe: columns ``trigger`` and ``position``. Phrases which begin with one of these
            triggers (position "start") are reported up to the next punctuation mark.
        :param include_authorities: without own triggers, report the authorities of ``es_regulations.csv`` too.
        """
        self.has_own_triggers = regulations_dataframe is not None
        self.include_authorities = include_authorities
        self.regulations_dataframe = regulations_dataframe
        self.start_triggers: list[str] = []
        self.reg_start_triggers: list[re.Pattern] = []
        self.load_trigger_words()
        self.setup_regexes()

    def setup_regexes(self) -> None:
        """Compile a single regex that matches any registered start trigger."""
        self.reg_start_triggers = []
        if not self.start_triggers or not (self.has_own_triggers or self.include_authorities):
            return
        triggers = sorted(self.start_triggers, key=len, reverse=True)
        # the only pattern triggers may contain is a capital letter
        capital = re.escape(r"\p{Lu}")
        triggers_ptn = "|".join(re.escape(trigger).replace(capital, r"(?-i:\p{Lu})") for trigger in triggers)
        if self.has_own_triggers:
            # a full stop is a part of a number only: "1.234"
            pattern = rf"(?:(?<=\s)|(?<=^))(?i:{triggers_ptn})(?:[^,;.\n]|\.(?=\d))++"
        else:
            pattern = rf"(?<![\w-])(?=\p{{Lu}})(?i:{triggers_ptn})(?:(?<=\s(?i:de|para))|(?!\w)){_AUTHORITY_TAIL_PTN}"
        self.reg_start_triggers = [re.compile(pattern)]

    def load_trigger_words(self) -> None:
        """Populate ``start_triggers`` from CSV or injected DataFrame."""
        if self.regulations_dataframe is None:
            path = os.path.join(lexnlp_base_path, "lexnlp/config/es/es_regulations.csv")
            self.regulations_dataframe = read_csv(
                path,
                encoding="utf-8",
                on_bad_lines="skip",
                dtype={"trigger": str, "position": str},
            )
        subset = self.regulations_dataframe[["trigger", "position"]]
        self.start_triggers = [trigger for trigger, position in subset.values if position == "start"]

    @staticmethod
    def _find_articles(text: str) -> Iterator[tuple[int, int]]:
        for match in PARTS_RE.finditer(text):
            start, end = match.span()
            if not _ARTICLE_RE.search(match.group()) or _PRIVATE_RE.match(text, end):
                continue
            if _HEADING_BEFORE_RE.search(text, max(0, start - 40), start) and _HEADING_AFTER_RE.match(text, end):
                continue
            yield start, end

    def _find(self, text: str, region: str | None) -> Iterator[tuple[int, int, str, str]]:
        """Yield start, end, name and country, the more certain finds first."""
        default = COUNTRY_NAMES.get(region.upper(), "") if region else ""
        for reference in laws_parser.parse(text, region):
            name = reference.name
            # abbreviations alone and the constitution get their full names
            if not reference.article and (" " not in name or name.lower().startswith("constitución española")):
                name = reference.law
            yield reference.start, reference.end, name, reference.country
        for pattern, country in _GAZETTE_RES:
            for match in pattern.finditer(text):
                yield *match.span(), " ".join(match.group().split()), country
        for start, end in self._find_articles(text):
            yield start, end, " ".join(text[start:end].split()), default
        for pattern in self.reg_start_triggers:
            for match in pattern.finditer(text):
                yield *match.span(), match.group(), default

    # --- public API ----------------------------------------------------

    def parse(self, text: str, locale: str = "es", region: str | None = None) -> Iterator[RegulationAnnotation]:
        """Yield the references found in *text* in their order, without overlaps."""
        taken: list[tuple[int, int]] = []
        kept = []
        for item in self._find(text, region):
            index = bisect(taken, item[:2])
            if (index and taken[index - 1][1] > item[0]) or (index < len(taken) and taken[index][0] < item[1]):
                continue
            taken.insert(index, item[:2])
            kept.append(item)
        for start, end, name, country in sorted(kept):
            yield RegulationAnnotation(
                name=name, coords=(start, end), text=text[start:end], locale=locale, country=country
            )


parser = RegulationsParser()


def get_regulation_annotations(
    text: str, language: str = "es", region: str | None = None
) -> Iterator[RegulationAnnotation]:
    """
    Yield the references to legislation, articles and gazettes found in *text*.

    :param language: becomes the ``locale`` of the annotations
    :param region: ISO country of the text, reported for references which do not tell their country
    """
    yield from parser.parse(text, language, region)


def get_regulation_annotation_list(
    text: str, language: str = "es", region: str | None = None
) -> list[RegulationAnnotation]:
    """Return all regulation annotations from *text* as a list."""
    return list(parser.parse(text, language, region))


def get_regulations(text: str, language: str = "es", region: str | None = None) -> Iterator[dict]:
    """Yield regulation annotations as serialisable dictionaries."""
    for reg in parser.parse(text, language, region):
        yield reg.to_dictionary()


def get_regulation_list(text: str, language: str | None = None, region: str | None = None) -> list[dict]:
    """Return all regulation annotations as a list of dictionaries."""
    return list(get_regulations(text, language or "es", region))


__all__ = [
    "ARTICLE_REFERENCE_RE",
    "CONSTITUTIONAL_REF_RE",
    "FORMAL_CITATION_RE",
    "PARAGRAPH_LEADING_REFERENCE_RE",
    "RegulationsParser",
    "get_regulation_annotation_list",
    "get_regulation_annotations",
    "get_regulation_list",
    "get_regulations",
    "parser",
]
