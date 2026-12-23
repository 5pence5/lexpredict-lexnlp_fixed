"""Court extraction for Spanish.

Two kinds of names are found:

- the courts listed in ``lexnlp/config/es/es_courts.csv`` with their aliases ("Tribunal Supremo", "SCJN", "TJUE"),
  capitalised as in names;
- names built from the kind of a court, its number and its place: "Juzgado de lo Mercantil n.º 3 de Barcelona",
  "Audiencia Provincial de Madrid", "Tercer Tribunal Colegiado en Materia Civil del Primer Circuito", "Cámara Nacional de
  Apelaciones en lo Comercial", "Corte de Apelaciones de Santiago", "Juzgado 5 Civil del Circuito de Bogotá".

The chamber is a part of the name: "Sala de lo Civil del Tribunal Supremo", "Audiencia Provincial de Madrid, Sección
28.ª". In Spain "Tribunal de Instancia" replaces the Juzgados since 2025 (Ley Orgánica 1/2025,
https://www.boe.es/buscar/act.php?id=BOE-A-2025-76); both are read.

``jurisdiction`` is the territory of the court: a country for national courts, else the region or place in the name.
Several countries have a "Tribunal Constitucional" or a "Corte Suprema de Justicia": without `region` these have no
jurisdiction.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


# pylint: disable=unused-argument

import os
import warnings
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from typing import Any

import regex as re
from pandas import read_csv

from lexnlp.extract.all_locales.languages import LANG_ES
from lexnlp.extract.common.annotations.court_annotation import CourtAnnotation
from lexnlp.extract.common.base_path import lexnlp_base_path
from lexnlp.extract.en.dict_entities import (
    DictionaryEntry,
    DictionaryEntryAlias,
    conflicts_take_first_by_id,
    find_dict_entities,
)


def _get_courts(
    text: str,
    court_config_list: list[DictionaryEntry],
    priority: bool = False,
    text_languages: list[str] | None = None,
    simplified_normalization: bool = False,
) -> Generator[tuple[DictionaryEntry, DictionaryEntryAlias], Any, Any]:
    """
    Extracts court dictionary matches from the given text using the provided dictionary entries.

    This function is deprecated and emits a DeprecationWarning when called.

    Parameters:
        text (str): Text to search for court entities.
        court_config_list (list[DictionaryEntry]): Dictionary entries to match against the text.
        priority (bool): If True, resolve overlapping/conflicting matches by taking the entry with highest priority (first by id).
        text_languages (list[str] | None): Optional list of language codes to guide language-specific matching.
        simplified_normalization (bool): If True, apply simplified normalization rules during matching.

    Returns:
        Generator[tuple[DictionaryEntry, DictionaryEntryAlias], Any, Any]: Yields a tuple of (DictionaryEntry, DictionaryEntryAlias) for each matched entity.
    """
    warnings.warn("This function will be removed in a future version of LexNLP", DeprecationWarning)
    for ent in find_dict_entities(
        text,
        court_config_list,
        default_language=LANG_ES.code,
        conflict_resolving_func=conflicts_take_first_by_id if priority else None,
        text_languages=text_languages,
        simplified_normalization=simplified_normalization,
    ):
        yield ent.entity


# --- parts of names -----------------------------------------------------------------------

_GAP = r"(?:[^\S\n]++(?:\n[^\S\n]*+)?+(?!\n)|\n(?!\s*+\n)[^\S\n]*+)"  # a space or one line break
_ORDINAL_PTN = (
    r"(?i:primer[oa]?|segund[oa]|tercer[oa]?|cuart[oa]|quint[oa]|sext[oa]|s[eé]ptim[oa]|octav[oa]|noven[oa]|d[eé]cim[oa]"
    r"|und[eé]cim[oa]|duod[eé]cim[oa]|decimo\p{L}+|d[eé]cimo\s\p{L}{5,9}|vig[eé]sim[oa](?:\s\p{L}{5,9})?"
    r"|trig[eé]sim[oa](?:\s\p{L}{5,9})?|[uú]nic[oa])(?!\w)"
)
# "Juzgado Doce Laboral", "Juzgado Treinta y Dos Civil"
_CARDINAL_PTN = r"(?:Once|Doce|Trece|Catorce|Quince|Dieci\p{Ll}+|Veint[ei]\p{Ll}*|(?:Tre|Cuare|Cincue|Sese|Sete|Oche|Nove)i?nta)(?!\w)"
_NUMBER_LABEL_PTN = r"(?i:n[uú]ms?\.?|n[uú]mero|n\.?\s?[º°o]s?\.?|n(?:ro|o)\.)"
_NUMBER_WORDS = r"(?i:uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce)(?!\w)"
_NUMBER_PTN = (
    rf"(?:{_NUMBER_LABEL_PTN}\s?(?:\d{{1,3}}(?!\d|[/.]\d)|{_NUMBER_WORDS}|{_ORDINAL_PTN})"
    r"|\d{1,3}(?!\d|[/.,]\d)(?:\s?\.?[ªº°])?)"
)
# words in capitals which begin something else
_STOP_PTN = (
    r"(?!(?i:don|doña|dña|sentencias?|autos?|sala|secci[oó]n|juzgados?|tribunal(?:es)?|audiencias?|corte|magistrad[oa]s?|jue[cz]|jueza|"
    r"ley|art[ií]culo|ministerio|registro|fiscal[ií]a|recurso|procedimiento|expediente|ponente|demandante|demandado|"
    r"avenida|calle|sra?|excm[oa]|ilm[oa]|que|se|el|la|los|las|en|con|por|no|del|de|enero|febrero|marzo|abril|mayo|junio|julio|agosto|"
    r"septiembre|octubre|noviembre|diciembre)(?!\w))"
)
_WORD_PTN = rf"{_STOP_PTN}\p{{Lu}}[\p{{L}}'’-]{{1,30}}+"
PLACE_PTN = (
    rf"(?:(?:(?i:las?|los|el)\s|L['’]))?{_WORD_PTN}"
    rf"(?:(?:\s(?i:del?|de\s(?:la|las|los)|la|las|i)\s|[ ]){_WORD_PTN}){{0,4}}"
)
_CHAMBER_WORDS = (
    r"(?:lo|la|las|los|de|del|en|y|e|para|con|"
    r"(?i:civil|penal|social|militar|contencioso|administrativ[oa]|contencioso-administrativo|criminal|laboral|comercial|mercantil|"
    r"constitucional|casaci[oó]n|revisi[oó]n|selecci[oó]n|tutelas|plena|superior|regional|especializada|permanente|transitoria|familia|"
    r"apelaciones?|vacaciones|gobierno|consulta|servicio|segunda|instancia|unitaria|especial|menores|electoral|sala|secci[oó]n|"
    r"subsecci[oó]n|jurisdiccional|derecho|p[uú]blico|privado|agraria|bis))"
)
_CHAMBER_PART = rf"(?:{_CHAMBER_WORDS}(?!\w)|{_ORDINAL_PTN}|{_NUMBER_PTN}|[A-M](?!\w)|[IVX]{{1,5}}(?!\w))"
_CHAMBER_PTN = (
    rf"(?:(?:{_ORDINAL_PTN}|\d{{1,2}}\.?\s?[ªº°])\s)?(?:Gran\s)?(?:Sala|SALA|Secci[oó]n|SECCI[OÓ]N|Secc?\.|Pleno|PLENO|Subsecci[oó]n)"
    rf"(?:,?{_GAP}{_CHAMBER_PART}){{0,12}}"
)
_CHAMBER_BEFORE_RE = re.compile(rf"(?<!\w){_CHAMBER_PTN}(?:,?{_GAP}(?:del|de\s(?:la|el))|(?<=\s(?:del|la))){_GAP}\Z")
_CHAMBER_AFTER_RE = re.compile(
    rf"(?:,?{_GAP}(?:{_CHAMBER_PTN})(?:,{_GAP}{_CHAMBER_PTN})?(?!\w)|\s?\({_CHAMBER_PTN}(?:,\s{_CHAMBER_PTN})?\))"
)
_ENDS_IN_SMALL_WORD_RE = re.compile(r"(?:,?\s++(?:lo|la|las|los|de|del|en|y|e|para|con))+$")

# --- names built from kind, number and place -----------------------------------------------

_SMALL_PTN = r"(?:del?|en|lo|la|las|los|el|con|y|e|por|para|sobre|sede)"
_NAME_WALK_PTN = (
    rf"(?:{_GAP}(?:{_SMALL_PTN}{_GAP}){{0,4}}(?:(?i:materias?|residencia|sede|especializado|primera\sinstancia){_GAP}(?:{_SMALL_PTN}{_GAP}){{0,2}})?"
    rf"(?:(?:(?:Las?|Los|El)\s)?{_WORD_PTN}|{_NUMBER_PTN}|{_ORDINAL_PTN})){{0,14}}"
)
_JUZGADO_KINDS_PTN = (
    r"(?i:primera\sinstancia(?:\se\sinstrucci[oó]n)?|instrucci[oó]n|menores|paz|familia|vigilancia\spenitenciaria"
    r"|violencia\ssobre\sla\smujer|lo\s(?:mercantil|social|penal|civil|contencioso[\s-]administrativo)|marca\s(?:comunitaria|de\sla\suni[oó]n\seuropea))"
)
_BUILT_RES = [
    # Spain, in any case: "juzgado de primera instancia n.º 5 de Madrid"
    re.compile(
        rf"(?<![\w-])(?P<kind>(?i:juzgados?)\s(?:(?i:central(?:es)?)\s)?(?i:de)\s{_JUZGADO_KINDS_PTN})(?!\w)"
        rf"(?P<specific>(?:,?{_GAP}{_NUMBER_PTN})?(?:(?:{_GAP}|,{_GAP})de(?:{_GAP}la\s(?:ciudad|villa|localidad)\sde)?{_GAP}(?P<place>{PLACE_PTN}))?)"
    ),
    re.compile(
        rf"(?<![\w-])(?P<kind>Audiencia\s[Pp]rovincial|AUDIENCIA\sPROVINCIAL)(?P<specific>{_GAP}(?i:de){_GAP}(?P<place>{PLACE_PTN}))?"
    ),
    re.compile(
        rf"(?<![\w-])(?P<kind>Tribunal\sSuperior\sde\s[Jj]usticia|TRIBUNAL\sSUPERIOR\sDE\sJUSTICIA|TSJ)"
        rf"(?P<specific>{_GAP}(?i:del?)(?:\s(?:la|las|los))?{_GAP}(?P<place>(?:(?:Estado|Provincia)\s(?:Libre\sy\sSoberano\s)?de\s(?:la\s)?)?{PLACE_PTN}(?:\sy\s(?:León|LEÓN))?))?"
    ),
    re.compile(rf"(?<![\w-])(?P<kind>AP)(?P<specific>\sde\s(?P<place>{PLACE_PTN}))"),
    re.compile(
        rf"(?<![\w-])(?P<kind>(?i:juzgados?\sy\stribunales|tribunales))(?P<specific>\s(?i:ordinarios\s|competentes\s)?de(?:\sla\s(?:ciudad|villa|capital)\sde)?{_GAP}(?P<place>{PLACE_PTN}))"
    ),
    # "Juzgado Quinto de Distrito en Materia Civil en la Ciudad de México", "1° Juzgado Civil de Santiago"
    re.compile(
        rf"(?<![\w-])(?P<kind>(?:(?:{_ORDINAL_PTN}|\d{{1,2}}\s?(?:[º°]|er\.?|\.º))\s)?(?:Juzgado|JUZGADO)"
        rf"(?={_GAP}(?:{_ORDINAL_PTN}|{_NUMBER_PTN}|{_CARDINAL_PTN}|(?i:de\s(?:distrito|lo|la|letras|garant[ií]a|familia|polic[ií]a|cobranza|primera|ejecuci[oó]n|control|instrucci[oó]n|paz|partido)"
        r"|central|nacional|federal|civil|penal|promiscuo|laboral|administrativo|municipal|mercantil|comercial|militar|contencioso|especializado|letrado))))"
        rf"(?P<walk>{_NAME_WALK_PTN})"
    ),
    # "Tercer Tribunal Colegiado en Materia Civil del Primer Circuito", "Tribunal Superior del Distrito Judicial de Bogotá"
    re.compile(
        rf"(?<![\w-])(?P<kind>(?:(?:{_ORDINAL_PTN}|\d{{1,2}}\s?(?:[º°]|er\.?))\s)?(?:Superior\s)?(?:Tribunal|TRIBUNAL)"
        rf"(?={_GAP}(?i:colegiado|unitario|superior\s(?:del|de)|administrativo|econ[oó]mico[\s-]administrativo|militar|arbitral|electoral|federal|fiscal|laboral"
        r"|oral|ambiental|central|regional|estatal|departamental|nacional|agrario|de\s(?:instancia|justicia|apelaci[oó]n|alzada|casaci[oó]n|juicio|sentencia|distrito|lo"
        r"|enjuiciamiento|primera|segunda|marcas?|conciliaci[oó]n|trabajo|familia))(?!\w)))"
        rf"(?P<walk>{_NAME_WALK_PTN})"
    ),
    re.compile(
        rf"(?<![\w-])(?P<kind>(?:(?:{_ORDINAL_PTN})\s)?(?:C[aá]mara|C[AÁ]MARA)"
        rf"(?={_GAP}(?i:nacional|federal|primera|segunda|tercera|de\sapelaci|civil|penal|contencioso|en\slo|del\strabajo)[^.;\n]{{0,80}}?(?i:apelaci|casaci|electoral|seguridad\ssocial|civil|trabajo)))"
        rf"(?P<walk>{_NAME_WALK_PTN})"
    ),
    re.compile(
        rf"(?<![\w-])(?P<kind>(?:Corte|CORTE)(?={_GAP}(?i:de\s(?:apelaciones|arbitraje)|superior\sde\sjusticia|provincial\sde\sjusticia|suprema\sde\sjusticia\sde|centroamericana)))"
        rf"(?P<walk>{_NAME_WALK_PTN})"
    ),
    re.compile(
        rf"(?<![\w-])(?P<kind>(?:Centro|Instituto)(?={_GAP}(?i:(?:nacional\s|internacional\s)?de\s(?:(?:conciliaci[oó]n|mediaci[oó]n|resoluci[oó]n\sde\sconflictos)(?:\sy\s|,\s))?arbitraje)(?!\w)))"
        rf"(?P<walk>{_NAME_WALK_PTN})"
    ),
]
# words of a name which tell only the kind of a court
_KIND_WORDS_RE = re.compile(
    r"(?i:juzgado|tribunal|c[aá]mara|corte|centro|instituto|instancia|instrucci[oó]n|civil|penal|social|mercantil|comercial|laboral|"
    r"administrativ[oa]|contencioso|contencioso-administrativo|federal|nacional|central|superior|regional|estatal|municipal|distrito|circuito|letras|"
    r"garant[ií]a|familia|trabajo|colegiado|unitario|apelaci[oó]n|apelaciones|casaci[oó]n|justicia|materia|materias|promiscuo|arbitraje|arbitral|"
    r"electoral|militar|fiscal|primera|segunda|judicial|enjuiciamiento|oral|juicio|menores|econ[oó]mico-administrativo|penales|civiles|"
    r"departamental|provincial|agrario|comercio|judicial|selecci[oó]n|conciliaci[oó]n|mediaci[oó]n|sala|seguridad|correccional|criminal|internacional|especializado)$"
)
_LAST_PLACE_RE = re.compile(rf"(?:\s(?:de|del|en)(?:\s(?:la|las|los|el))?\s)(?P<place>{PLACE_PTN})$")
_ARTICLED_ABBREVIATION_RE = re.compile(r"(?<=(?<!\w)(?i:el|del|al|por\sel|nuestro)\s)(?P<name>TS|TC)(?![\w-])")
_ABBREVIATED_KINDS = {"TSJ": "Tribunal Superior de Justicia", "AP": "Audiencia Provincial"}
# chambers of the Colombian Constitutional Court, which are named by themselves
_TUTELA_CHAMBER_RE = re.compile(
    rf"(?<![\w-])Sala\s(?:(?:[Dd]e\s)?[Ss]elecci[oó]n(?:\sde\s[Tt]utelas?)?\s{_NUMBER_PTN}|(?:{_ORDINAL_PTN}|{_NUMBER_WORDS})\sde\s[Rr]evisi[oó]n(?:\sde\s[Tt]utelas)?)(?!\w)(?:\sde\sla\sCorte\sConstitucional(?!\w))?"
)
# "Ley Orgánica del Tribunal Constitucional" is a law
_LAW_BEFORE_RE = re.compile(
    r"(?<!\w)(?:Ley|LEY|Reglamento|REGLAMENTO|Estatuto|C[oó]digo)(?:\s(?i:org[aá]nica|org[aá]nico|federal|general|interior|interno|procesal)){0,2}"
    r"\s(?i:del|de\s(?:la|el|los))\s\Z"
)
_PARTIAL_RE = re.compile(r"(?<![\w-])Tribunal\sSuperior(?![\w-]|\s(?:de|del|[A-Z]))")
_OF_THE_CHAMBER_RE = re.compile(
    r"(?i:sala\s(?:especial\s)?de\slo\scontencioso|consejer[oa]\s(?:ponente|de\sestado)|secci[oó]n)[^.;]{0,80}\Z"
)
_COUNCIL_RE = re.compile(r"(?<![\w-])Consejo\sde\sEstado(?!\w)")


@dataclass(slots=True, frozen=True)
class _Court:
    name: str
    court_type: str
    jurisdiction: str
    entity_id: int
    country: str


@dataclass(slots=True, frozen=True)
class _CourtMatch:
    start: int
    end: int
    name: str
    court_type: str
    jurisdiction: str = ""
    entity_id: int = 0


def _clean(text: str) -> str:
    return " ".join(text.split())


def _title(place: str) -> str:
    """Write a place in capitals ("MADRID", "LAS PALMAS") as a name."""
    if not place.isupper():
        return place
    small = {"DE", "DEL", "LA", "LAS", "LOS", "Y"}
    words = place.split()
    return " ".join(word.lower() if i and word in small else word.capitalize() for i, word in enumerate(words))


class EsCourtsParser:
    """Finds the names of courts; it keeps no state between calls."""

    def __init__(self, path: str):
        courts = read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
        self.courts: dict[str, list[_Court]] = {}
        for row in courts.to_dict("records"):
            court = _Court(
                row["Court Name"],
                row["Court Type"],
                row["Jurisdiction"],
                int(row["Court ID"]),
                row["Term Locale"].partition("-")[2],
            )
            for name in [court.name, *filter(None, row["Alias"].split(";"))]:
                self.courts.setdefault(name.lower(), []).append(court)
        names = sorted(self.courts, key=len, reverse=True)
        names_ptn = "|".join(re.escape(name).replace(r"\ ", _GAP) for name in names)
        self.names_re = re.compile(rf"(?<![\w-])(?=\p{{Lu}})(?:{names_ptn})(?![\w-])", re.IGNORECASE)

    def _choose(self, courts: list[_Court], region: str | None) -> _Court:
        """Take the court of the region; a name of several countries has no jurisdiction otherwise."""
        if len(courts) == 1:
            court = courts[0]
            # the plain name means the Spanish court, but not in a text from Venezuela or Puerto Rico
            if court.name == "Tribunal Supremo" and region and region != court.country:
                return _Court(court.name, court.court_type, "", 0, "")
            return court
        for court in courts:
            if court.country == region:
                return court
        return _Court(courts[0].name, courts[0].court_type, "", 0, "")

    def _find_listed(self, text: str, region: str | None) -> Iterator[_CourtMatch]:
        for match in self.names_re.finditer(text):
            surface = _clean(match.group())
            # aliases in capitals are no words: "cima", "Tca"
            if " " not in surface and not re.match(r"\p{Lu}{2}", surface):
                continue
            court = self._choose(self.courts[surface.lower()], region)
            yield _CourtMatch(*match.span(), court.name, court.court_type, court.jurisdiction, court.entity_id)
        for match in _ARTICLED_ABBREVIATION_RE.finditer(text):
            name = "tribunal supremo" if match.group() == "TS" else "tribunal constitucional"
            court = self._choose(self.courts[name], region)
            yield _CourtMatch(*match.span(), court.name, court.court_type, court.jurisdiction, court.entity_id)
        for match in _COUNCIL_RE.finditer(text):
            # in Spain the Consejo de Estado gives advice, in Colombia it is the highest administrative court
            if region == "CO" or _OF_THE_CHAMBER_RE.search(text, max(0, match.start() - 120), match.start()):
                yield _CourtMatch(
                    *match.span(), "Consejo de Estado", "Consejo de Estado", "Colombia" if region == "CO" else ""
                )
        for match in _TUTELA_CHAMBER_RE.finditer(text):
            yield _CourtMatch(*match.span(), _clean(match.group()), "Corte Constitucional", "Colombia")
        for match in _PARTIAL_RE.finditer(text):
            yield _CourtMatch(*match.span(), "Tribunal Superior", "Tribunal Superior")

    @staticmethod
    def _split_place(name: str) -> tuple[str, str]:
        """Split "Corte de Apelaciones de Santiago" in its kind and its place."""
        place = _LAST_PLACE_RE.search(name)
        if not place:
            return name, ""
        start = place.start("place")
        # the pattern of a place takes "Apelaciones de Santiago" as one name
        while start < len(name):
            word = re.compile(r"[\p{L}\d-]+").match(name, start)
            if not word or not (_KIND_WORDS_RE.match(word.group()) or word.group() in {"del", "de", "y", "en"}):
                break
            start = word.end() + 1
        found = name[start:]
        if not found or (re.match(_ORDINAL_PTN, found) and not re.search(r"(?i:circuito|regi[oó]n)$", found)):
            return name, ""
        return re.sub(r"(?:\s(?:del?|en|la|las|los|el))+$", "", name[:start].rstrip()), _title(found)

    def _find_built(self, text: str) -> Iterator[_CourtMatch]:
        for pattern in _BUILT_RES:
            for match in pattern.finditer(text):
                groups = match.groupdict()
                kind = _clean(match.group("kind"))
                if "walk" in groups:
                    name = _clean(match.group())
                    words = re.findall(r"[\p{L}\d-]+", name[len(kind) :])
                    has_ordinal = bool(re.match(rf"(?:{_ORDINAL_PTN}|\d)", kind))
                    # "Juzgado de Primera Instancia" is a kind of courts, not a court
                    if (
                        not has_ordinal
                        and not kind.lower().startswith("c")
                        and all(_KIND_WORDS_RE.match(word) or word.islower() for word in words)
                    ):
                        continue
                    court_type, place_name = self._split_place(name)
                    yield _CourtMatch(*match.span(), name, court_type, place_name)
                    continue
                specific = match.group("specific")
                if not specific and kind.lower().startswith("juzgado"):
                    continue
                kind_name = _ABBREVIATED_KINDS.get(kind, kind)
                if kind.isupper() and " " in kind:
                    kind_name = (
                        kind.capitalize()
                        .replace("superior", "Superior")
                        .replace("justicia", "Justicia")
                        .replace("provincial", "Provincial")
                    )
                name = f"{kind_name} {_clean(specific)}" if specific else kind_name
                if kind.isupper() and " " in kind and specific:
                    small, place = _clean(specific[: match.start("place") - match.start("specific")]), match["place"]
                    name = f"{kind_name} {small.lower()} {_title(_clean(place))}"
                if kind_name == "Tribunal Superior de Justicia":
                    listed = self.courts.get(_clean(name).lower())
                    if listed:
                        court = listed[0]
                        yield _CourtMatch(
                            *match.span(), court.name, court.court_type, court.jurisdiction, court.entity_id
                        )
                        continue
                    if not specific and kind == "TSJ":
                        yield _CourtMatch(*match.span(), kind_name, "Tribunal Superior")
                        continue
                place = _clean(match.group("place") or "")
                court_type = "Tribunal Superior" if kind_name == "Tribunal Superior de Justicia" else kind_name
                yield _CourtMatch(*match.span(), name, court_type, _title(place))

    @staticmethod
    def _add_chamber(text: str, match: _CourtMatch, last_end: int) -> _CourtMatch:
        """Extend a name over the chamber before or behind it."""
        start, end, name = match.start, match.end, match.name
        before = _CHAMBER_BEFORE_RE.search(text, max(last_end, start - 160), start)
        if before:
            start = before.start()
            name = f"{_clean(text[start : match.start])} {name}"
        after = _CHAMBER_AFTER_RE.match(text, end)
        if after:
            chamber = _ENDS_IN_SMALL_WORD_RE.sub("", after.group())
            # "Tribunal Supremo, Sala" tells no chamber
            if re.search(r"(?i:sala|secc[^\s]*|pleno)\W+\w|\w+\W+(?i:sala|secci[oó]n)|(?i:pleno)", chamber):
                end += len(chamber)
                name += _clean(chamber) if chamber.startswith(",") else f" {_clean(chamber)}"
        return _CourtMatch(start, end, name, match.court_type, match.jurisdiction, match.entity_id)

    def parse(self, text: str, locale: str = "es", region: str | None = None) -> Iterator[CourtAnnotation]:
        """Yield the courts named in a text in their order."""
        region = region.upper() if region else None
        found = sorted(
            [*self._find_listed(text, region), *self._find_built(text)],
            key=lambda match: (match.start, -match.end, -match.entity_id),
        )
        last_end = 0
        for match in found:
            if match.start < last_end:
                continue
            if _LAW_BEFORE_RE.search(text, max(0, match.start - 60), match.start):
                last_end = match.end
                continue
            match = self._add_chamber(text, match, last_end)
            last_end = match.end
            yield CourtAnnotation(
                coords=(match.start, match.end),
                locale=locale,
                name=match.name,
                text=text[match.start : match.end],
                jurisdiction=match.jurisdiction,
                court_type=match.court_type,
                entity_id=match.entity_id,
            )


def setup_es_parser() -> EsCourtsParser:
    return EsCourtsParser(os.path.join(lexnlp_base_path, "lexnlp/config/es/es_courts.csv"))


parser = setup_es_parser()


def get_court_annotations(text: str, language: str = "es", region: str | None = None) -> Generator[CourtAnnotation]:
    """
    Yield the courts named in a Spanish text, with their chambers.

    :param language: becomes the ``locale`` of the annotations
    :param region: ISO country of the text. It decides whose court a name of several countries means ("Tribunal
        Constitucional", "Corte Suprema de Justicia"). None leaves the jurisdiction of these names empty.
    """
    yield from parser.parse(text, language, region)


def get_court_annotation_list(text: str, language: str = "es", region: str | None = None) -> list[CourtAnnotation]:
    """Return the courts named in a Spanish text; see :func:`get_court_annotations`."""
    return list(get_court_annotations(text, language, region))


def get_courts(text: str, language: str = "es", region: str | None = None) -> Generator[dict]:
    """Yield the courts named in a Spanish text as dictionaries."""
    for court_annotation in get_court_annotations(text, language, region):
        yield court_annotation.to_dictionary()


def get_court_list(text: str, language: str = "es", region: str | None = None) -> list[CourtAnnotation]:
    """Return the courts named in a Spanish text as annotations."""
    return get_court_annotation_list(text, language, region)
