"""Definition extraction for Spanish.

A definition is found where a text gives a term its meaning or gives a thing a name:

- ``«Arrendatario» significa ...``, ``"Software" se refiere a ...``, ``“Datos” tendrá el significado ...``;
- ``se entenderá por "obra" ...``, ``por «fuerza mayor» se entiende ...``, ``Se considera “disponible” el ...``;
- ``(en adelante, el «Vendedor»)``, ``en lo sucesivo, "ESET" o "el Proveedor"``, ``a quien se le denominará “EL ARRENDADOR”``;
- ``(las «Condiciones Generales»)``, ``Ley de Instituciones de Seguros y de Fianzas (LISF)``;
- entries of a list of definitions: ``«datos personales»: toda información ...``;
- general sentences of the form ``El tabaquismo es la adicción al tabaco, provocada ...``.

``coords`` cover the term alone, without its quotation marks, ``name`` is the term with single spaces, and ``text`` is
the passage which defines it. "El contrato es nulo de pleno derecho" states a consequence and is no definition.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from collections.abc import Generator, Iterator

import regex as re

from lexnlp.extract.common.annotations.definition_annotation import DefinitionAnnotation

_QUOTED_PTN = r"""(?:["“”„«‹‘]\s?(?P<term>[^\s"“”„«»‹›‘()](?:[^"“”„«»‹›‘\n()]|\((?:e?s|a|as|n)\)|\n(?!\s*+\n)){0,119}+)["”“»›’])"""
_QUOTED_RE = re.compile(_QUOTED_PTN)
_QUOTED = _QUOTED_PTN.replace("?P<term>", "?:")
# a term in brackets, a unit or an acronym between a term and its verb: «Producto» (o «Productos») significa
_ASIDE = r"(?:\s?\([^()\n]{1,80}\))?"
_CAPITAL_TERM = r"(?:\p{Lu}[\p{L}\d&/.-]*+(?<![.])(?:\s(?:(?:del?|de\s(?:la|las|los)|y|e|para|en|la|el|los|las)\s)?\p{Lu}[\p{L}\d&/-]*+){0,7}+)"

_FILLER_PTN = (
    r"(?i:el|la|los|las|un|una|se|le|les|lo|como|y|e|o|u|y/o|a|que|ser[aá]n?|denominad[oa]s?|denominar[aá]n?|llamad[oa]s?|llamar[aá]n?|"
    r"denomina|denominan|identificad[oa]s?|identificar[aá]n?|designad[oa]s?|designar[aá]n?|referid[oa]s?|mencionad[oa]s?|conocid[oa]s?|"
    r"conocer[aá]n?|referir[aá]n?|tambi[eé]n|conjuntamente|indistintamente|individualmente|colectivamente|simplemente|[uú]nicamente|solamente|"
    r"respectivamente|cada|todos|todas|ellos|ellas|junt[oa]s|separadamente|conjunto|en|de|forma|manera|por|separado|abreviadamente|simplificada|"
    r"abreviada|breve|t[eé]rmino|nombre|denominaci[oó]n|bajo|con|efectos?|para|del?|est[ea]|presente|contrato|acuerdo|al|cual|quien|"
    r"adelante|sucesivo|ahora|aqu[ií]|parte|una)(?!\w)"
)
_HEREAFTER_PTN = (
    r"(?<!\w)(?<!\d\s)(?i:(?:(?:de|desde)\s(?:ahora|aqu[ií]|hoy)\s)?en\s(?:adelante|lo\ssucesivo|lo\ssiguiente|delante)"
    r"|(?:se\s)?(?:le|les)\s(?:denominar[aá]n?|llamar[aá]n?|designar[aá]n?|identificar[aá]n?\scomo|conocer[aá]n?\scomo)"
    r"|(?:se\s)(?:denominar[aá]n?|llamar[aá]n?)|denominad[oa]s?)(?!\w)"
)
_FILLERS = rf"(?:[\s,:]++|{_FILLER_PTN}){{0,30}}+"
_HEREAFTER_RE = re.compile(
    rf"(?P<trigger>{_HEREAFTER_PTN})(?P<fillers>{_FILLERS})(?:(?P<quoted>{_QUOTED}(?:{_FILLERS}{_QUOTED}){{0,7}}+)|(?P<plain>{_CAPITAL_TERM}))"
)
_BRACKET_RE = re.compile(rf"\((?:[\s,:;]++|{_FILLER_PTN}|{_QUOTED})*+\)")
_ARTICLE_BEFORE_RE = re.compile(r"(?<!\w)(?i:el|la|los|las)\s\Z")

_MEANS_PTN = (
    r"(?i:(?:que\s)?(?:significa(?:n|r[aá]n?)?|quiere\sdecir|quieren\sdecir|designan?|denota(?:n|r[aá]n?)?|comprende(?:n|r[aá]n?)?"
    r"|incluye(?:n)?|incluir[aá]n?|abarca(?:n|r[aá]n?)?|equivale(?:n|dr[aá]n?)?\sa"
    r"|(?:se\s)?(?:refiere(?:n)?|referir[aá]n?|har[aá]n?\sreferencia|hacen?\sreferencia)\s(?:al?|en)"
    r"|se\s(?:entiende(?:n)?|entender[aá]n?|define(?:n)?|definir[aá]n?|interpretar[aá]n?|considera(?:n|r[aá]n?)?)(?!\sque\s)"
    r"|(?:tienen?|tendr[aá]n?)\s(?:el|los|la)\s(?:mismo\s)?(?:siguientes?\s)?(?:significados?|definici[oó]n|sentidos?)"
    r"|(?:es|son|ser[aá]n?)\s(?:el|la|los|las|una?|unos|unas|cualquier|cualesquiera|tod[oa]s?|aquel|aquell[oa]s?)))(?!\w)"
)
_TERM_MEANS_RE = re.compile(rf"{_QUOTED_PTN}{_ASIDE}(?:\s?,)?\s{{1,4}}{_MEANS_PTN}")
_MEANS_TERM_RE = re.compile(
    r"(?<!\w)(?i:se\s(?:entiende|entienden|entender[aá]n?)\s(?:por|como)|se\s(?:considera|consideran|considerar[aá]n?|define|definen|definir[aá]n?)(?:\scomo)?"
    r"|entendi[eé]ndose\s(?:por|como)|entendido\scomo|entender\spor)(?:\s?:)?\s{1,4}(?:(?i:el|la|los|las|un|una)\s)?"
    rf"{_QUOTED_PTN}"
)
_BY_TERM_RE = re.compile(
    rf"(?<!\w)[Pp]or\s{_QUOTED_PTN}{_ASIDE}(?:\s?,)?\sse\s(?:entiende|entienden|entender[aá]n?)(?!\w)"
)
# without quotation marks the words around the term must leave no doubt
_PLAIN_WORDS = r"(?P<term>(?!(?:que|tal|tales|como|lo|cuenta|separado)\s)\p{L}[\p{L}-]*+(?:\s(?!(?:al?|el|la|los|las|tod[oa]s?|aquel|aquell[oa]s?|cualquier|una?|lo)\s)\p{L}[\p{L}-]*+){0,7}+)"
_MEANING_STARTS = r"(?:\s?[:,]\s|\s(?:al?|el|la|los|las|tod[oa]s?|aquel|aquell[oa]s?|cualquier|una?|lo)\s)"
_PLAIN_MEANS_RE = re.compile(
    rf"(?<!\w)(?i:se\s(?:entiende|entienden|entender[aá]n?)\spor)\s(?:(?:el|la|los|las|un|una)\s)?{_PLAIN_WORDS}(?={_MEANING_STARTS})"
)
_PLAIN_BY_RE = re.compile(rf"(?<!\w)[Pp]or\s{_PLAIN_WORDS}(?=\sse\s(?:entiende|entienden|entender[aá]n?)\s(?!que))")
_PLAIN_CONSIDER_RE = re.compile(
    r"(?<!\w)(?:(?P<purpose>(?i:a|para)\s(?i:los\s|tales\s|estos\s)?(?i:efectos?|fines)(?![^,\n]{0,100}\bse\sconsidera)[^,.;\n]{0,100},\s)?)"
    rf"(?i:se\sconsidera(?:n|r[aá]n?)?)\s{_PLAIN_WORDS}(?={_MEANING_STARTS}(?P<list>(?:los|las)\ssiguientes)?)"
)
_PARTICIPLE_RE = re.compile(
    r"(?:[ai]d[oa]s?|v[aá]lid[oa]s?|nul[oa]s?|responsables?|efectu\p{L}+|hech[oa]s?|cumplid\p{L}+|resuelt[oa]s?|suficientes?|definitiv[oa]s?|necesari[oa]s?)$"
)

_LABEL = r"(?:(?:\(?(?:\d{1,2}(?:\.\d{1,2}){0,3}|[a-zñ]{1,2}|[ivxIVX]{1,6}|[A-ZÑ])[).]|\d{1,2}(?:\.\d{1,2}){1,3}|[-–—•*·])\s*+(?:\.?-\s?)?)"
_TERM_COLON_RE = re.compile(
    rf"(?m)^[^\S\n]*+{_LABEL}?[^\S\n]*+{_QUOTED_PTN}{_ASIDE}\s?(?::|=|\.\s?[-–—])\s*+(?=[\p{{L}}\d(«“\"])"
)
_LIST_START_RE = re.compile(
    r"(?<!\w)(?i:se\s(?:entiende|entienden|entender[aá]n?)\s(?:por|como)|(?:significados?|definiciones)(?:\s[^:\n]{0,80})?|se\s(?:definen|entienden)(?:\s[^:\n]{0,60})?)\s?:[^\S\n]*+\n"
)
_LIST_TERM_RE = re.compile(
    rf"[^\S\n]*+{_LABEL}?[^\S\n]*+(?P<term>(?!Ar\s?t(?:[ií]culo|\.))\p{{Lu}}[^\n:;.\"“«]{{1,80}}?)\s?(?::|\.\s?[-–—])\s*+(?=[\p{{L}}\d(])"
)
_LIST_END_RE = re.compile(r"\s*+(?i:art[ií]culo|cl[aá]usula|cap[ií]tulo|t[ií]tulo|secci[oó]n|anexo)\s")
_LIST_GAP = 6  # lines of text between two entries of a list

_GENERAL_RE = re.compile(
    r"(?:(?<=\A\s*+)|(?<=[.!?\n]\s*+))(?:El|La|Los|Las|Un|Una)\s(?P<term>\p{Ll}[\p{L}-]++(?:\s(?!es\s|son\s)\p{Ll}[\p{L}-]*+){0,4}+)"
    r"\s(?:es|son)\s(?:el|la|los|las|una?|unos|unas|aquel|aquell[oa]s?)\s"
    r"(?!(?:que|de|del|mism[oa]s?|siguientes?|[uú]nic[oa]s?|responsables?|encargad[oa]s?|titular(?:es)?|propietari[oa]s?|objeto|obligad[oa]s?|indicad[oa]s?|"
    r"establecid[oa]s?|previst[oa]s?|fijad[oa]s?|vigentes?|m[aá]xim[oa]s?|m[ií]nim[oa]s?|correspondientes?|parte|cantidad|suma|total|primer[oa]?)(?!\w))"
    r"\p{Ll}[\p{L}-]++(?=[^.;\n]{0,200}?(?:,|\s(?:que|por\s(?:el|la|los|las)\sque|por\s(?:el|la)\scual|mediante|en\svirtud|en\s(?:el|la)\s(?:que|cual))\s))"
)

_ACRONYM_RE = re.compile(r"\(\s?(?P<term>\p{Lu}[\p{L}\d&/-]{0,12}\p{Lu})\s?\)")
_WORD_RE = re.compile(r"[\p{L}\d][\p{L}\d'’&-]*+")
_SMALL_WORDS = frozenset(
    [
        "a",
        "al",
        "ante",
        "bajo",
        "con",
        "contra",
        "de",
        "del",
        "della",
        "di",
        "da",
        "do",
        "e",
        "el",
        "en",
        "entre",
        "la",
        "las",
        "lo",
        "los",
        "o",
        "para",
        "por",
        "sin",
        "sobre",
        "su",
        "sus",
        "u",
        "un",
        "una",
        "y",
        "the",
        "of",
        "and",
    ]
)
_MONTHS = frozenset(
    ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "setiembre", "octubre"]
    + ["noviembre", "diciembre"]
)
_ACRONYM_WINDOW = 200

_PASSAGE_END_RE = re.compile(r";|[.!?](?=\s|$)|\n\s*+\n|$")
_ABBREVIATION_END_RE = re.compile(r"(?<!\w)(?:\p{Lu}|art|arts|n[uú]m|p[aá]g|Sra?|D[ñr]?a?|S\.\s?A|S\.\s?L|etc|inc)\Z")
_PASSAGE_LIMIT = 1000


def _passage_end(text: str, position: int) -> int:
    """Return where the sentence at a position ends."""
    limit = min(len(text), position + _PASSAGE_LIMIT)
    for match in _PASSAGE_END_RE.finditer(text, position, limit):
        if match.group() == "." and _ABBREVIATION_END_RE.search(text, max(0, match.start() - 8), match.start()):
            continue
        return match.start()
    return limit


def _acronym_start(words: list[re.Match], acronym: str) -> int | None:
    """
    Return the index of the word where the full name of an acronym begins.

    Every capitalised word gives its first letters, small words may give one: "CDF" and "Canal del Fútbol", "NAFIN" and
    "Nacional Financiera".
    """
    letters = re.sub(r"[^\p{L}\d]", "", acronym)
    # (index of the word before which the name is read, count of letters still to be found)
    states = {len(letters)}
    for index in range(len(words) - 1, -1, -1):
        word = words[index].group()
        # "Ley 29/1994, de 24 de noviembre, de Arrendamientos Urbanos (LAU)"
        if word[0].isdigit() or word.lower() in _MONTHS:
            continue
        small = word.lower() in _SMALL_WORDS or word[0].islower()
        following = set()
        for left in states:
            if small:
                if word.lower() in _SMALL_WORDS:
                    following.add(left)
                if left and letters[left - 1].lower() == word[0].lower():
                    following.add(left - 1)
                continue
            for size in range(1, min(4, left, len(word)) + 1):
                part = letters[left - size : left]
                if part.lower() == word[:size].lower() and (part[0].isupper() or left != len(letters)):
                    following.add(left - size)
        if 0 in following and not small and index < len(words) - 1:
            return index
        states = following - {0}
        if not states:
            return None
    return None


class EsDefinitionsParser:
    """Finds defined terms; it keeps no state between calls."""

    def _find_named(self, text: str) -> Iterator[tuple[int, int, int, int]]:
        for match in _HEREAFTER_RE.finditer(text):
            if match.group("quoted"):
                for term in _QUOTED_RE.finditer(text, *match.span("quoted")):
                    yield *term.span("term"), *match.span()
                continue
            # "en adelante, el Vendedor)": without quotation marks the term ends its phrase
            start, end = match.span("plain")
            if re.compile(r"\s?[),.;]").match(text, end) and (
                re.search(r"(?<!\w)(?:el|la|los|las)\s$", match.group("fillers"))
                or text[end : end + 2].strip().startswith(")")
            ):
                yield start, end, *match.span()
        for match in _BRACKET_RE.finditer(text):
            for term in _QUOTED_RE.finditer(text, *match.span()):
                start = term.start("term")
                if text[start].isupper() or _ARTICLE_BEFORE_RE.search(text, max(0, term.start() - 5), term.start()):
                    yield *term.span("term"), *match.span()

    def _find_acronyms(self, text: str) -> Iterator[tuple[int, int, int, int]]:
        for match in _ACRONYM_RE.finditer(text):
            window = max(0, match.start() - _ACRONYM_WINDOW)
            before = text[window : match.start()]
            before = before[max(before.rfind(mark) for mark in (";", ":", "(", ")", "\n\n")) + 1 :]
            words = list(_WORD_RE.finditer(before))
            if not words or before[words[-1].end() :].strip(' \n\t"”»'):
                continue
            first = _acronym_start(words, match.group("term"))
            if first is not None:
                offset = match.start() - len(before)
                yield *match.span("term"), offset + words[first].start(), match.end()

    def _find_meanings(self, text: str) -> Iterator[tuple[int, int, int, int]]:
        for pattern in (_TERM_MEANS_RE, _MEANS_TERM_RE, _BY_TERM_RE, _TERM_COLON_RE):
            # overlapped: the closing mark of a quotation can look like the opening mark of the next one
            for match in pattern.finditer(text):
                start, end = match.span("term")
                passage = match.start() if pattern in (_MEANS_TERM_RE, _BY_TERM_RE) else start - 1
                yield start, end, passage, _passage_end(text, match.end())
        for pattern in (_PLAIN_MEANS_RE, _PLAIN_BY_RE, _GENERAL_RE):
            for match in pattern.finditer(text):
                yield *match.span("term"), match.start(), _passage_end(text, match.end())
        for match in _PLAIN_CONSIDER_RE.finditer(text):
            if (match.group("purpose") or match.group("list")) and not _PARTICIPLE_RE.search(
                match.group("term").split()[0]
            ):
                yield *match.span("term"), match.start(), _passage_end(text, match.end())

    def _find_listed(self, text: str) -> Iterator[tuple[int, int, int, int]]:
        last_end = 0
        for match in _LIST_START_RE.finditer(text):
            if match.start() < last_end:
                continue
            position, gap = match.end(), 0
            while position < len(text) and gap <= _LIST_GAP:
                line_end = text.find("\n", position)
                line_end = len(text) if line_end < 0 else line_end
                if _LIST_END_RE.match(text, position, line_end):
                    break
                entry = _LIST_TERM_RE.match(text, position, line_end)
                if entry and len(entry.group("term").split()) <= 8:
                    gap = 0
                    yield *entry.span("term"), entry.start("term"), _passage_end(text, entry.end())
                elif _TERM_COLON_RE.match(text, position, line_end):
                    gap = 0
                elif text[position:line_end].strip():
                    gap += 1
                position = line_end + 1
            last_end = position

    def parse(self, text: str, locale: str = "es") -> Iterator[DefinitionAnnotation]:
        """Yield the terms defined in a text in their order."""
        found = sorted(
            [*self._find_meanings(text), *self._find_named(text), *self._find_acronyms(text), *self._find_listed(text)],
            key=lambda item: (item[0], -item[1]),
        )
        last_end = 0
        for start, end, passage_start, passage_end in found:
            if start < last_end:
                continue
            term = text[start:end]
            start += len(term) - len(term.lstrip())
            end = start + len(term.strip().rstrip(" ,;:"))
            # “Sofome.”: the full stop of the sentence, unlike the one of "S.A."
            if text[start:end].count(".") == 1 and text[end - 1] == ".":
                end -= 1
            name = " ".join(text[start:end].split())
            if not re.search(r"\p{L}", name) or len(name.split()) > 15:
                continue
            last_end = end
            yield DefinitionAnnotation(
                coords=(start, end), locale=locale, name=name, text=text[passage_start:passage_end].strip()
            )


def make_es_definitions_parser() -> EsDefinitionsParser:
    return EsDefinitionsParser()


parser = make_es_definitions_parser()


def get_definition_annotations(text: str, language: str = "es") -> Generator[DefinitionAnnotation]:
    """
    Yield the terms a Spanish text defines.

    :param language: becomes the ``locale`` of the annotations
    """
    yield from parser.parse(text, language)


def get_definition_annotation_list(text: str, language: str = "es") -> list[DefinitionAnnotation]:
    """Return the terms a Spanish text defines; see :func:`get_definition_annotations`."""
    return list(get_definition_annotations(text, language))


def get_definitions(text: str, language: str = "es") -> Generator[dict]:
    """Yield the terms a Spanish text defines as dictionaries."""
    for annotation in get_definition_annotations(text, language):
        yield annotation.to_dictionary()


def get_definition_list(text: str, language: str = "es") -> list[dict]:
    """Return the terms a Spanish text defines as dictionaries."""
    return list(get_definitions(text, language))
