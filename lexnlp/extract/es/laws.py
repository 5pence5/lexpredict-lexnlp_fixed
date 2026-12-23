"""References to legislation in Spanish texts.

A reference is reported whole: "artículo 1124 del Código Civil", "art. 5.1.b) de la Ley Orgánica 3/2018, de 5 de
diciembre", "fracción III del artículo 27 de la Ley del Impuesto sobre la Renta". It names

- an act by number ("Real Decreto-ley 8/2020", "Ley 1437 de 2011", "Ley N.° 27444", "Orden HFP/1234/2017");
- an act by date ("Real Decreto de 24 de julio de 1889");
- an act of the European Union ("Reglamento (UE) 2016/679", "Directiva 95/46/CE");
- a code, constitution or law by name or abbreviation ("Código Civil", "LEC"). The names of
  ``lexnlp/config/es/es_laws.csv`` are found in any case, other laws when their titles are in capitals ("Ley de
  Movilidad Sostenible").

Articles without a law ("el artículo 5") and references of a law to itself ("esta Ley") are not reported here;
:mod:`lexnlp.extract.es.regulations` has the former.

The country is reported only when the reference tells it: "Real Decreto" is Spanish, but Spain, Mexico and others have a
"Código Civil", and "Ley 24.240" may be of several countries. ``region`` fills these gaps.

Titles and abbreviations follow the consolidated texts at https://www.boe.es/biblioteca_juridica/ (Spain),
https://www.diputados.gob.mx/LeyesBiblio/ (Mexico) and https://eur-lex.europa.eu/ (European Union).
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import os
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from itertools import pairwise

import regex as re
from pandas import read_csv

from lexnlp.extract.common.annotations.law_annotation import LawAnnotation
from lexnlp.extract.common.base_path import lexnlp_base_path

COUNTRY_NAMES = {
    "ES": "Spain",
    "MX": "Mexico",
    "AR": "Argentina",
    "CL": "Chile",
    "CO": "Colombia",
    "PE": "Peru",
    "UY": "Uruguay",
    "PY": "Paraguay",
    "BO": "Bolivia",
    "EC": "Ecuador",
    "VE": "Venezuela",
    "CR": "Costa Rica",
    "PA": "Panama",
    "GT": "Guatemala",
    "HN": "Honduras",
    "SV": "El Salvador",
    "NI": "Nicaragua",
    "CU": "Cuba",
    "DO": "Dominican Republic",
    "PR": "Puerto Rico",
}
EUROPEAN_UNION = "European Union"

# --- parts of an act ----------------------------------------------------------------------

_ORDINALS = (
    r"(?:primer[oa]?|segund[oa]|tercer[oa]?|cuart[oa]|quint[oa]|sext[oa]|s[eé]ptim[oa]|octav[oa]|noven[oa]|d[eé]cim[oa]"
    r"|und[eé]cim[oa]|duod[eé]cim[oa]|vig[eé]sim[oa]|trig[eé]sim[oa]|[uú]nic[oa]|[uú]ltim[oa]|final)"
)
_NUMBER_PTN = (
    r"\d{1,4}(?:\.\d{1,3}){0,4}(?:\s?[º°ª]|\.[º°ª]|o(?!\w)\.?|a(?!\w)\.?(?=\s))?"
    r"(?:[ -](?i:bis|ter|qu[aá]ter|quinquies|quinquiens|sexies|septies|octies|nonies|decies)(?!\w)(?:\s\d{1,2}(?!\w))?)?"
    r"(?:-[A-Z](?!\w))?(?:\.?\s?[a-zñ]{1,2}\)|\.[a-z](?!\w))?(?:\.?\s?\d{1,2}[ºª]\.?)?"
)
_LETTER_PTN = r"[\"“«']?[A-Za-zñ][\"”»']?\)?(?!\w)(?!\s?/)"
_ID_PTN = rf"(?:{_NUMBER_PTN}(?![\d/])|[IVXLCDM]{{1,9}}(?!\w)|(?i:{_ORDINALS})(?!\w)(?:\s(?i:{_ORDINALS})(?!\w))?(?!\s++(?i:p[aá]rrafo|inciso|apartado|supuesto))|{_LETTER_PTN})"
_JOIN_PTN = r"(?:\s*+,\s*+(?:[yeo]\s++)?|\s++(?:y|e|o|a|al|y/o)\s++)"
_IDS_PTN = (
    rf"{_ID_PTN}(?:{_JOIN_PTN}{_ID_PTN}){{0,24}}"
    r"(?:(?:\s*+,)?\s++[ye]\s++(?:ss\.?|sigs?\.?|siguientes|concordantes)(?!\w)(?:\s++[ye]\s++concordantes)?)?"
)
_ARTICLE_PTN = r"(?i:art[ií]culos?|arts?\.?|a\sr\st\.)"
_PART_NAMES_PTN = (
    r"(?i:apartados?|aptdos?\.|apdos?\.|ap\.|p[aá]rrafos?|p[aá]rr\.|incisos?|inc\.|fracci(?:[oó]n|ones)|fracc?\.|letras?|"
    r"ordinal(?:es)?|numeral(?:es)?|n[uú]meros?|n[uú]ms?\.|n\.[º°]|puntos?|reglas?|bases?|t[ií]tulos?|cap[ií]tulos?|secci[oó]n|"
    r"secciones|libros?|anexos?|disposici(?:[oó]n|ones)\s(?:adicional|transitoria|final|derogatoria)(?:es|s)?|"
    r"considerandos?|exposici[oó]n\sde\smotivos)"
)
_PART_PTN = (
    rf"(?:(?:{_ARTICLE_PTN}|{_PART_NAMES_PTN})\s?{_IDS_PTN}"
    rf"|(?i:{_ORDINALS})\s++(?i:p[aá]rrafo|inciso|apartado|supuesto)(?!\w))"
)
_OF_PTN = r"(?:\s*+,?\s*+(?:del|de\s++(?:la|los|las|el))\s++)"
_PARTS_PTN = (
    rf"{_PART_PTN}(?:(?:\s*+,\s*+(?:[ye]\s++)?|\s++(?:[ye]\s++|en\s++relaci[oó]n\s++con\s++(?:el|la|los|las)\s++)?|{_OF_PTN})"
    rf"(?:{_PART_PTN}|{_NUMBER_PTN}(?![\d/]))){{0,10}}"
)
PARTS_RE = re.compile(rf"(?<![\w.-])(?P<parts>{_PARTS_PTN})")
#: the words between an article and its law: "del", "de la vigente", "," or nothing
_LINK_RE = re.compile(
    r"\s*+,?\s*+(?:,\s*+)?(?:(?:todos|ambos)\s++)?(?:del?\s++)?(?:(?:el|la|los|las|dich[oa]|ese|esa)\s++)?"
    r"(?:(?:propi|citad|mencionad|referid|repetid|vigente|actual|nuev|antigu|derogad|precitad|anterior|indicad)\w{0,2}\s++){0,2}"
    r"(?:(?:TR|T\.R\.|Texto\s++Refundido|texto\s++refundido)\s++(?:aprobado\s++por\s++(?:el|la)\s++|del?\s++(?:la|el)?\s*+))?"
)
_NEXT_PART_RE = re.compile(rf"\s++(?:y|e|o)\s++(?=(?P<parts>{_NUMBER_PTN}(?![\d/])))")

# --- acts by number and date --------------------------------------------------------------

_MONTHS_PTN = r"(?i:enero|febrero|marzo|abril|mayo|junio|julio|agosto|sep?tiembre|octubre|noviembre|diciembre)"
_DAY_MONTH_PTN = rf"\d{{1,2}}(?:\s?[º°]|er)?\s++(?i:de)\s++{_MONTHS_PTN}(?!\w)"
_DATE_TAIL_PTN = rf"(?:(?:\s*+,)?\s++(?i:del?)\s++(?:(?i:fecha|d[ií]a)\s++)?{_DAY_MONTH_PTN}(?:(?:\s*+,)?\s++(?i:del?)\s++(?:a[ñn]o\s++)?\d{{4}}(?!\d))?)"
_YEAR_TAIL_PTN = r"(?:(?:\s*+,)?\s++(?i:del?)\s++(?:(?i:a[ñn]o)\s++)?(?:19|20)\d{2}(?!\d))"
_LABEL_PTN = r"(?i:n[uú]ms?\.?|n[uú]mero|n\.?\s?[º°o]\.?|n(?:ro|o)\.)"

_LAW_TYPES_PTN = (
    r"(?:(?i:ley)(?:\s(?i:org[aá]nica|foral|ordinaria|general|federal|nacional|estatutaria|marco|provincial|auton[oó]mica))?"
    r"|(?i:real\sdecreto(?:\s?-\s?ley|\sley|\slegislativo)?)"
    r"|(?i:decreto(?:\s?-\s?ley|\sley|\slegislativo|\sforal(?:\snormativo)?|\ssupremo|\sreglamentario|\sejecutivo|\sde\surgencia"
    r"|\scon\sfuerza\sde\sley|\s[uú]nico\sreglamentario|\snacional|\spresidencial|\sde\snecesidad\sy\surgencia)?)"
    r"|LO|L\.O\.|RDL|RD-?[Ll]ey|RDLeg\.?|RDLG|RD-?L|RD|R\.D\.(?:\s?L\.)?|R\.?D\.?\s?[Ll]egislativo|DFL|D\.F\.L\.|D\.L\.|DL|D\.S\.|DS|DNU)"
)
_REGULATION_TYPES_PTN = (
    r"(?i:orden(?:\s(?:ministerial|foral))?|resoluci[oó]n(?:\s(?:general(?:\sconjunta)?|ministerial|directoral|legislativa|exenta|suprema|normativa|conjunta"
    r"|administrativa|de\ssuperintendencia|de\sconsejo\sdirectivo))?(?-i:\s\p{Lu}{2,8})?|circular(?:\s(?:externa|b[aá]sica(?:\s\w{1,12})?))?(?-i:\s\p{Lu}{2,8})?"
    r"|instrucci[oó]n|acuerdo\s(?:general|gubernativo|ministerial|plenario|legislativo)|ordenanza(?:\s(?:municipal|fiscal|general))?|acto\slegislativo|reglamento)"
)
_NUMBERED_RE = re.compile(
    rf"(?<![\w-])(?P<type>{_LAW_TYPES_PTN}|{_REGULATION_TYPES_PTN})\s++"
    rf"(?:(?P<label>{_LABEL_PTN})\s?)?"
    r"(?P<number>\p{Lu}{2,4}/\d{1,5}/\d{4}"  # Orden HFP/1234/2017
    r"|\d{1,4}-\d{2,4}(?:-\p{Lu}{2,10}(?:/\p{Lu}{1,5})?)?(?![\d/])"  # Decreto Supremo 003-97-TR
    r"|\d{1,3}(?:\.\d{3})?/(?:\d{4}|\d{2})|\d{1,5}/(?:\d{4}|\d{2})"
    r"|\d{1,3}\.\d{3}|\d{1,5})(?![\d/])(?!\.\d)"
    rf"(?P<tail>{_DATE_TAIL_PTN}|{_YEAR_TAIL_PTN})?"
)
_DATED_RE = re.compile(
    rf"(?<![\w-])(?P<type>(?i:ley(?:\sorg[aá]nica)?|real\s(?:decreto(?:-ley)?|orden)|decreto(?:-ley)?|orden(?:\sministerial)?|resoluci[oó]n|reglamento))"
    rf"(?:\s*+,)?\s++(?i:de)\s++(?:(?i:fecha)\s++)?{_DAY_MONTH_PTN}\s++(?i:del?)\s++\d{{4}}(?!\d)"
)
_EU_RE = re.compile(
    r"(?<!\w)(?i:reglamento(?:\s(?:delegado|de\sejecuci[oó]n))?|directiva(?:\s(?:delegada|de\sejecuci[oó]n))?|decisi[oó]n(?:\s(?:marco|de\sejecuci[oó]n))?"
    r"|recomendaci[oó]n)\s++"
    rf"(?:(?P<body>\((?:UE|CE|CEE|UE,\sEuratom|CE,\sEuratom|Euratom|CECA)\))\s?)?(?:{_LABEL_PTN}\s?)?"
    r"(?P<number>\d{1,4}/\d{1,4})(?!\d)(?P<suffix>/(?:UE|CEE|CE|JAI|PESC|JAI/PESC|Euratom)(?!\w))?"
    r"(?:(?:\s*+,)?\s++del\s++(?i:Parlamento\s++Europeo\s++y\s++(?:del?\s++)?(?:el\s++)?Consejo|Consejo|la\s++Comisi[oó]n)(?!\w)|\s++de\s++la\s++Comisi[oó]n(?!\w))?"
    rf"(?:{_DATE_TAIL_PTN})?"
)

# --- acts by name -------------------------------------------------------------------------

_HEADS_PTN = (
    r"(?i:ley|leyes|c[oó]digo|real|decreto|reglamento|constituci[oó]n|estatuto|orden|directiva|tribunal|juzgado|audiencia|"
    r"sala|bolet[ií]n|diario|don|doña|art[ií]culo|sentencia|contrato|cl[aá]usula|anexo|t[ií]tulo|cap[ií]tulo|secci[oó]n|ministerio)(?!\w)"
)
_WORD_PTN = rf"(?!{_HEADS_PTN})\p{{Lu}}[\p{{L}}-]{{1,40}}+"
_SMALL_PTN = (
    r"(?:del?|las?|los|el|lo|[yeou]|sobre|para|por|contra|entre|sus?|una?|que|con|en(?=\s++(?i:materia|relaci|posesi[oó]n|el|la|los))"
    r"|al|a(?=\s++(?:las?|los|una?)\s))"
)
# a space or line break inside a title, but no empty line
_GAP_PTN = r"(?:[^\S\n]++(?:\n[^\S\n]*+)?+(?!\n)|\n(?!\s*+\n)[^\S\n]*+)"
_TITLE_PTN = (
    rf"(?:{_WORD_PTN}|(?:(?:del?|sobre|para|contra|que|reguladora|por){_GAP_PTN})(?:{_SMALL_PTN}{_GAP_PTN}){{0,3}}{_WORD_PTN})"
    rf"(?:(?:{_GAP_PTN}{_SMALL_PTN}){{0,4}}{_GAP_PTN}{_WORD_PTN}|,{_GAP_PTN}{_WORD_PTN}(?=[^.;:\n()]{{0,60}}\s[ye]\s)){{0,16}}"
)
_TITLED_RE = re.compile(
    r"(?<![\w-])(?:(?P<head>Ley|LEY|Reglamento\s++(?:General|de\s++la\s++Ley|del\s++Impuesto|de\s++Ejecuci[oó]n)|Texto\s++Refundido\s++de\s++la\s++Ley"
    r"|Ley\s++reguladora))"
    rf"{_GAP_PTN}(?P<title>{_TITLE_PTN})"
)
_NOT_TITLES_RE = re.compile(
    r"(?:Aplicable|APLICABLE|Vigente|Especial|Seca|Nueva|Anterior|Suprema|Fundamental|Penal|Civil|Mercantil|Tributaria|Y|Natural|Divina)$"
)
# "de Cataluña", "para el Distrito Federal", "del Estado de Jalisco", "argentino"
_CODE_TAIL_RE = re.compile(
    r"\s++(?:(?:(?:para|de|del)\s++(?:el\s++|la\s++)?(?:(?:Estado|Provincia|Distrito\s++Federal|Ciudad)(?:\s++(?:Libre\s++y\s++Soberano\s++)?de\s++(?:la\s++|las\s++|los\s++|el\s++)?)?)"
    r"(?:\p{Lu}\p{Ll}++(?:\s++\p{Lu}\p{Ll}++|\s++de\s++(?:la\s++)?\p{Lu}\p{Ll}++){0,3})?)"
    r"|de\s++(?:la\s++)?(?:Naci[oó]n|Rep[uú]blica|España|Cataluña|Catalunya|M[eé]xico|Argentina|Chile|Colombia|Costa\s++Rica|Paraguay|Uruguay|Bolivia|Guatemala|Venezuela|Panam[aá]|Honduras|Nicaragua)"
    r"|del\s++(?:Per[uú]|Ecuador)|[Ee]spañol|[Aa]rgentino|[Cc]hileno|[Cc]olombiano|[Pp]eruano|[Mm]exicano|[Ff]ederal)(?!\w)"
)
_COUNTRY_WORDS = [
    (re.compile(r"Españ|español|Catalu", re.I), "Spain"),
    (re.compile(r"M[eé]xic|Mexican|Distrito Federal|de la Federaci[oó]n", re.I), "Mexico"),
    (re.compile(r"Argentin", re.I), "Argentina"),
    (re.compile(r"Chile", re.I), "Chile"),
    (re.compile(r"Colombia", re.I), "Colombia"),
    (re.compile(r"Per[uú](?!\w)|peruan", re.I), "Peru"),
    (re.compile(r"Costa Rica", re.I), "Costa Rica"),
    (re.compile(r"Uruguay", re.I), "Uruguay"),
    (re.compile(r"Paraguay", re.I), "Paraguay"),
    (re.compile(r"Bolivia", re.I), "Bolivia"),
    (re.compile(r"Guatemala", re.I), "Guatemala"),
    (re.compile(r"Venezuela", re.I), "Venezuela"),
    (re.compile(r"Panam[aá]", re.I), "Panama"),
    (re.compile(r"Honduras", re.I), "Honduras"),
    (re.compile(r"Nicaragua", re.I), "Nicaragua"),
    (re.compile(r"Ecuador", re.I), "Ecuador"),
]
# "de Enjuiciamiento Civil" in "Ley 1/2000, de 7 de enero, de Enjuiciamiento Civil"
_ACT_TITLE_RE = re.compile(
    rf"\s?,?{_GAP_PTN}(?=(?:del?|sobre|para|contra|por\sla\sque|reguladora)\s)(?P<title>{_TITLE_PTN})"
)
# "artículo 283 de la LISF", "artículo 5 de la Ley": an abbreviation or a word defined elsewhere, only behind an article
_SHORT_LAW_RE = re.compile(
    r"(?<![\w/(.-])(?:(?:TR|R)?L[A-Z][A-Za-z]{0,8}[A-Z]|C[PF][A-Z]{1,5}|RL?[A-Z]{3,6})(?![\w/])"
    r"|(?<=\s(?:la|el|las|los|del|citada|citadas|citado|mencionada|mencionadas|referida|referidas)\s)"
    r"(?:Ley|Normas|Reglamento|C[oó]digo|Directiva|Decreto|Real\sDecreto|Lineamientos)(?!\w|\s++(?:\p{Lu}|\d|de\s))"
)
# "la Constitución": the word alone, in capitals, behind its article
_CONSTITUTION_RE = re.compile(
    r"(?<=(?<!\w)(?i:la|nuestra|cuya|de|esta)\s{1,3})Constituci[oó]n(?:\s++Pol[ií]tica)?(?:\s++(?:Española|española|Nacional|Federal|Argentina|General(?:\s++de\s++la\s++República)?)(?!\p{L}))?"
    r"(?:\s++del?\s++(?:la\s++)?(?:República(?:\s++de\s++\p{Lu}\p{L}++)?|\p{Lu}\p{Ll}++(?=\W)))?(?:\s++de\s++(?:18|19|20)\d{2})?(?!\p{L})"
    r"(?!\s++de\s++(?:la\s++)?(?:sociedad|empresa|garant|hipoteca|una?))"
)
_BRACKET_ACT_RE = re.compile(r"\s++\(\s?")


@dataclass(slots=True, frozen=True)
class LawReference:
    """
    A reference to an act.

    ``name`` is the reference with its spaces normalised, ``law`` the act alone, ``article`` the parts before it.
    """

    start: int
    end: int
    name: str
    law: str
    article: str = ""
    country: str = ""


@dataclass(slots=True, frozen=True)
class _Act:
    start: int
    end: int
    name: str
    country: str
    needs_article: bool = False


def _clean(text: str) -> str:
    return " ".join(text.split())


class LawsParser:
    """Finds references to legislation; it keeps no state between calls."""

    def __init__(self, path: str | None = None):
        laws = read_csv(
            path or os.path.join(lexnlp_base_path, "lexnlp/config/es/es_laws.csv"), dtype=str, keep_default_na=False
        )
        self.countries: dict[str, str] = {}
        self.names: dict[str, str] = {}
        abbreviations: dict[str, tuple[str, str]] = {}
        ambiguous: dict[str, list[tuple[str, str]]] = {}
        for name, short, country, unsure in laws.itertuples(index=False):
            self.names[name.lower()] = name
            self.countries[name] = country
            for abbreviation in filter(None, short.split(";")):
                ambiguous.setdefault(abbreviation, []).append((name, country))
                abbreviations[abbreviation] = (name, country)
            for abbreviation in filter(None, unsure.split(";")):
                ambiguous.setdefault(abbreviation, []).append((name, country))
        self.abbreviations = abbreviations
        self.meanings = ambiguous
        names = sorted(self.names, key=len, reverse=True)
        names_ptn = "|".join(
            re.escape(name).replace(r"\ ", r"\s++").replace("ó", "[oó]").replace("í", "[ií]") for name in names
        )
        self.name_re = re.compile(rf"(?<![\w-])(?:{names_ptn})(?!\w)", re.IGNORECASE)
        titles = {
            re.sub(r"^\p{L}+(?:\sOrgánica)?\s", "", name) for name in names if name.startswith(("Ley", "Reglamento"))
        }
        titles_ptn = "|".join(
            re.escape(title).replace(r"\ ", r"\s++") for title in sorted(titles, key=len, reverse=True) if " " in title
        )
        self.title_re = re.compile(rf"\s?,?\s++(?:{titles_ptn})(?!\w)", re.IGNORECASE)
        shorts = sorted({*abbreviations, *ambiguous}, key=len, reverse=True)
        self.abbreviation_re = re.compile(
            rf"(?<![\w/(.-])(?:{'|'.join(map(re.escape, shorts))})(?:[/\s](?:19)?78(?!\d))?(?![\w/])"
        )

    # --- acts ---

    def _find_named(self, text: str) -> Iterator[_Act]:
        for match in self.name_re.finditer(text):
            surface = _clean(match.group())
            name = self.names.get(surface.lower(), surface)
            # "constitución nacional de la sociedad", "código fiscal" without capitals is no title
            if surface[0].islower() and not surface.lower().startswith(("código", "codigo", "ley ", "estatuto de los")):
                continue
            end, country = match.end(), self.countries.get(name, "")
            if name.startswith(("Código", "Constitución")) and (tail := _CODE_TAIL_RE.match(text, end)):
                end = tail.end()
                name = _clean(text[match.start() : end])
                country = country or self._get_country(name)
            elif name == "Constitución Española" and (year := re.match(r"\s++de\s++1978(?!\d)", text[end : end + 12])):
                end += year.end()
            yield _Act(match.start(), end, name, country)
        for match in _CONSTITUTION_RE.finditer(text):
            surface = _clean(match.group())
            yield _Act(*match.span(), surface, self._get_country(surface))
        for match in _TITLED_RE.finditer(text):
            title = match.group("title")
            if _NOT_TITLES_RE.match(title):
                continue
            surface = _clean(match.group())
            yield _Act(*match.span(), surface, self.countries.get(surface) or self._get_country(surface))
        for match in _SHORT_LAW_RE.finditer(text):
            if match.group() not in self.abbreviations:
                yield _Act(*match.span(), _clean(match.group()), "", needs_article=match.group() not in self.meanings)
        for match in self.abbreviation_re.finditer(text):
            short = re.sub(r"[/\s](?:19)?78$", "", match.group())
            meanings = {country for _, country in self.meanings.get(short, [])}
            names = {name for name, _ in self.meanings.get(short, [])}
            yield _Act(
                *match.span(),
                names.pop() if len(names) == 1 else short,
                meanings.pop() if len(meanings) == 1 else "",
                needs_article=short not in self.abbreviations and short == match.group(),
            )

    @staticmethod
    def _get_country(name: str) -> str:
        return next((country for ptn, country in _COUNTRY_WORDS if ptn.search(name)), "")

    @staticmethod
    def _get_country_of_act(kind: str, number: str, tail: str | None) -> str:
        kind = _clean(kind).lower()
        if kind.startswith(("real ", "ley foral", "decreto foral", "orden foral")) or re.match(r"r\.?d", kind):
            return "Spain"
        if kind in ("ley orgánica", "ley organica", "lo", "l.o.") and "/" in number:
            return "Spain"
        if re.fullmatch(r"\p{Lu}{2,4}/\d+/\d{4}", number):
            return "Spain"
        if kind in ("ley", "decreto-ley", "decreto legislativo") and re.fullmatch(
            r"\d{1,3}/(?:19[3-9]|20)\d\d", number
        ):
            return "Spain"
        if kind in ("dfl", "d.f.l.", "decreto con fuerza de ley"):
            return "Chile"
        if kind in ("dnu", "decreto de necesidad y urgencia"):
            return "Argentina"
        if kind == "decreto de urgencia" or (kind in ("decreto supremo", "d.s.", "ds") and number.count("-") >= 2):
            return "Peru"
        if kind == "decreto único reglamentario":
            return "Colombia"
        return ""

    def _get_end_of_title(self, text: str, end: int) -> int:
        """Return the end of the title behind the date of an act, or `end` if there is none."""
        known = self.title_re.match(text, end)
        title = _ACT_TITLE_RE.match(text, end)
        return max(end, known.end() if known else 0, title.end() if title else 0)

    def _find_numbered(self, text: str) -> Iterator[_Act]:
        for match in _EU_RE.finditer(text):
            first, _ = match.group("number").split("/")
            # without "(UE)" or "/CE" the year comes first: "Reglamento 2016/679"
            if not (match.group("body") or match.group("suffix") or (len(first) == 4 and first[:2] in ("19", "20"))):
                continue
            yield _Act(*match.span(), _clean(match.group()), EUROPEAN_UNION)
        for match in _NUMBERED_RE.finditer(text):
            kind, number, tail = match.group("type", "number", "tail")
            is_act = re.match(_LAW_TYPES_PTN, kind)
            if not is_act and not ("/" in number or "-" in number or match.group("label") or tail):
                continue
            if number.isdigit() and len(number) < 2 and not (match.group("label") or tail):
                continue
            end = self._get_end_of_title(text, match.end()) if tail else match.end()
            yield _Act(match.start(), end, _clean(match.group()), self._get_country_of_act(kind, number, tail))
        for match in _DATED_RE.finditer(text):
            yield _Act(
                *match.span(), _clean(match.group()), "Spain" if match.group("type").lower().startswith("real") else ""
            )

    def find_acts(self, text: str) -> list[_Act]:
        """Return the acts named in a text without overlaps, the longest first where they start together."""
        acts: list[_Act] = []
        for act in sorted([*self._find_numbered(text), *self._find_named(text)], key=lambda act: (act.start, -act.end)):
            if acts and act.start < acts[-1].end:
                continue
            previous = acts[-1] if acts else None
            # "Ley de Contratos del Sector Público (Ley 9/2017)" is one act
            if (
                previous
                and not previous.needs_article
                and not act.needs_article
                and _BRACKET_ACT_RE.fullmatch(text, previous.end, act.start)
                and text[act.end : act.end + 1] == ")"
                and not previous.name[-1].isdigit()
            ):
                acts[-1] = _Act(previous.start, act.end + 1, previous.name, previous.country or act.country)
                continue
            acts.append(act)
        return acts

    # --- references ---

    def parse(self, text: str, region: str | None = None) -> Generator[LawReference]:
        """Yield the references to legislation of a text in their order."""
        default = COUNTRY_NAMES.get(region.upper(), "") if region else ""
        acts = self.find_acts(text)
        by_start = {act.start: act for act in acts}
        parts_of: dict[int, tuple[int, str]] = {}
        merged: dict[int, _Act] = {}
        for match in PARTS_RE.finditer(text):
            link = _LINK_RE.match(text, match.end())
            act = by_start.get(link.end()) if link else None
            if act:
                parts_of[act.start] = (match.start(), _clean(match.group()))
        # "Ley Reglamentaria de las fracciones I y II del artículo 105 de la Constitución" is one act
        for act, following in pairwise(acts):
            if act.name == "Ley Reglamentaria" and following.start in parts_of:
                start, _ = parts_of[following.start]
                if _LINK_RE.fullmatch(text, act.end, start):
                    del parts_of[following.start], by_start[following.start]
                    merged[act.start] = following
        # "artículos 5 del Código Civil y 12 de la Ley Hipotecaria"
        for act in acts:
            following = _NEXT_PART_RE.match(text, act.end) if act.start in parts_of else None
            if following:
                start = following.start("parts")
                link = _LINK_RE.match(text, following.end("parts"))
                next_act = by_start.get(link.end()) if link and link.end() > following.end("parts") else None
                if next_act and next_act.start not in parts_of:
                    parts_of[next_act.start] = (start, following.group("parts"))
        for act in acts:
            if act.start not in by_start:
                continue
            start, article = parts_of.get(act.start, (act.start, ""))
            if inner := merged.get(act.start):
                act = _Act(act.start, inner.end, _clean(text[act.start : inner.end]), act.country or inner.country)
            if act.needs_article and not article:
                continue
            yield LawReference(start, act.end, _clean(text[start : act.end]), act.name, article, act.country or default)


parser = LawsParser()


def get_law_annotations(text: str, language: str = "es", region: str | None = None) -> Generator[LawAnnotation]:
    """
    Yield the references to legislation of a Spanish text.

    ``name`` is the whole reference, with single spaces. The annotation gets a ``country`` as well.

    :param region: ISO country of the text. It is taken for the country of laws which several countries have
        ("Código Civil", "Ley 24.240"); with None these have no country.
    """
    for reference in parser.parse(text, region):
        annotation = LawAnnotation(
            coords=(reference.start, reference.end),
            locale=language,
            name=reference.name,
            text=text[reference.start : reference.end],
        )
        annotation.country = reference.country
        yield annotation


def get_law_annotation_list(text: str, language: str = "es", region: str | None = None) -> list[LawAnnotation]:
    """Return the references to legislation of a Spanish text; see :func:`get_law_annotations`."""
    return list(get_law_annotations(text, language, region))


def get_laws(text: str, language: str = "es", region: str | None = None) -> Generator[dict]:
    """Yield the references to legislation of a Spanish text as dictionaries."""
    for annotation in get_law_annotations(text, language, region):
        yield annotation.to_dictionary()


def get_law_list(text: str, language: str = "es", region: str | None = None) -> list[dict]:
    """Return the references to legislation of a Spanish text as dictionaries."""
    return list(get_laws(text, language, region))
