"""Court extraction for Portuguese: Brazil, Portugal, the European courts, Angola and Mozambique.

Courts come from two tables: ``pt_courts.csv`` (Brazil) and ``pt_courts_other.csv`` (everything else, and
the Brazilian courts of accounts). Trial courts are too many for a table and are read by pattern:
"2ª Vara Cível da Comarca de Campinas", "Juízo Central Cível de Lisboa". A chamber written before the court
belongs to the match ("Terceira Turma do STJ"); the name stays that of the court. Arbitration bodies
are read by pattern too ("Câmara de Arbitragem do Mercado").

"Tribunal de Justiça" alone is not a court name in Brazil, where every state has one, and is not reported.

Sources for the names outside pt_courts.csv:

* Portugal, judicial courts: Lei n.º 62/2013 (LOSJ), articles 29 to 33, 81 and 83,
  https://www.pgdlisboa.pt/leis/lei_mostra_articulado.php?nid=1974&tabela=leis, and Decreto-Lei n.º 49/2014,
  https://diariodarepublica.pt/dr/detalhe/decreto-lei/49-2014-571615
* Portugal, administrative courts: Decreto-Lei n.º 325/2003 as amended by Decreto-Lei n.º 182/2007,
  https://diariodarepublica.pt
* Mozambique: Lei n.º 24/2007 (judicial organisation).
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import csv
import os
import warnings
from collections.abc import Generator, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import regex as re

from lexnlp.extract.common.annotations.court_annotation import CourtAnnotation
from lexnlp.extract.common.base_path import lexnlp_base_path
from lexnlp.extract.pt.regions import DEFAULT_REGION, normalize_region

if TYPE_CHECKING:
    from lexnlp.extract.en.dict_entities import DictionaryEntry, DictionaryEntryAlias


@dataclass(frozen=True, slots=True)
class _Court:
    region: str
    entity_id: int
    jurisdiction: str
    court_type: str
    name: str


#: Regions whose abbreviations are read in every text.
_SHARED_REGIONS: Final = ("BR", "EU", "INT")

#: What shows that a text without a stated region comes from one country.
_COUNTRY_EVIDENCE: Final = {
    "PT": re.compile(
        r"\bPortugal\b|\bportugues[ae]s?\b|\bRelação (?:de (?:Lisboa|Coimbra|Évora|Guimarães)|do Porto)\b"
        r"|\bTribunal Central Administrativo\b|\bSupremo Tribunal Administrativo\b|\bECLI:PT:"
    ),
    "AO": re.compile(r"\bAngola\b|\bangolan[ao]s?\b|\bLuanda\b"),
    "MZ": re.compile(r"\bMoçambique\b|\bmoçambican[ao]s?\b|\bMaputo\b"),
    "CV": re.compile(r"\bCabo Verde\b|\bcabo-?verdian[ao]s?\b"),
    "GW": re.compile(r"\bGuiné-Bissau\b|\bguineenses?\b"),
    "ST": re.compile(r"\bSão Tomé e Príncipe\b|\bsão-tomenses?\b"),
    "BR": re.compile(r"\bBrasil\b|\bbrasileir[ao]s?\b|\bCNPJ\b|\bSuperior Tribunal de Justiça\b"),
}

#: Names several countries use. They get a jurisdiction only when the country is known.
_SHARED_NAMES: Final = {"tribunal constitucional", "tribunal supremo", "tribunal administrativo"}

#: Too general to report unless the text is known to come from a country that has one such court.
_COUNTRY_ONLY_NAMES: Final = {"tribunal de contas", "tribunal administrativo", "tribunal marítimo"}


def _normalize(name: str) -> str:
    """Make spellings of one name equal: case, line breaks, "1.ª"/"1a", "do Estado"."""
    name = " ".join(name.casefold().split())
    name = re.sub(r"(\d)\s?\.?\s?[ªa]\b", r"\1ª", name)
    return re.sub(r"\bdo estado (?=d[eoa]s? )", "", name)


def _read_rows(file_name: str) -> Iterable[dict[str, str]]:
    path = os.path.join(lexnlp_base_path, "lexnlp", "config", "pt", file_name)
    with open(path, encoding="utf-8", newline="") as source:
        yield from csv.DictReader(source)


_ORDINALS: Final = (
    "primeira",
    "segunda",
    "terceira",
    "quarta",
    "quinta",
    "sexta",
    "sétima",
    "oitava",
    "nona",
    "décima",
)
_ORDINAL_PTN: Final = (
    r"(?:\d{1,3}\s?\.?\s?[ªºa°]|(?:vig[ée]sim|trig[ée]sim|d[ée]cim)[ao](?:[ \t]+(?:primeir|segund|terceir|quart|"
    r"quint|sext|s[ée]tim|oitav|non)[ao])?|(?:primeir|segund|terceir|quart|quint|sext|s[ée]tim|oitav|non)[ao])"
)


def _load() -> tuple[dict[str, list[_Court]], dict[str, list[_Court]], list[str]]:
    """Read both tables: courts by normalised name, courts by abbreviation without separators, spellings."""
    names: dict[str, list[_Court]] = {}
    aliases: dict[str, list[_Court]] = {}
    spellings: dict[str, str] = {}

    def add(court: _Court, variants: list[str], alias: str) -> None:
        for variant in variants:
            names.setdefault(_normalize(variant), []).append(court)
            spellings.setdefault(_normalize(variant), variant)
        if alias:
            aliases.setdefault(re.sub(r"\W", "", alias), []).append(court)

    for row in _read_rows("pt_courts.csv"):
        court = _Court("BR", int(row["Court ID"]), row["Jurisdiction"], row["Court Type"], row["Court Name"])
        variants = [court.name]
        # "Tribunal Regional Eleitoral do Mato Grosso" is also written "de Mato Grosso".
        if " Mato Grosso" in court.name:
            swapped = court.name.replace("do Mato", "de Mato") if "do Mato" in court.name else None
            variants.append(swapped or court.name.replace("de Mato", "do Mato"))
        if "Federal e Territórios" in court.name:
            variants += [
                court.name.replace("e Territórios", "e dos Territórios"),
                court.name.replace(" e Territórios", ""),
            ]
        region = re.search(r"(Tribunal Regional (?:Federal|do Trabalho)) da (\d+)ª Região", court.name)
        if region is not None:
            head, number = region.group(1), int(region.group(2))
            short = re.sub(r"\d+", "", row["Alias"])
            variants += [f"{short} da {number}ª Região", f"{short} {number}ª Região", f"{head} {number}ª Região"]
            if number <= len(_ORDINALS):
                variants.append(f"{head} da {_ORDINALS[number - 1]} Região")
        add(court, variants, row["Alias"])
    for row in _read_rows("pt_courts_other.csv"):
        court = _Court(row["Region"], int(row["Court ID"]), row["Jurisdiction"], row["Court Type"], row["Court Name"])
        add(court, [court.name, *filter(None, row["Other Names"].split("|"))], row["Alias"])
    return names, aliases, list(spellings.values())


_COURTS_BY_NAME, _COURTS_BY_ALIAS, _SPELLINGS = _load()


def _name_pattern(name: str) -> str:
    """One spelling as a pattern: any case, any spacing, optional "do Estado", ordinal variants."""
    name = re.sub(r"\bdo Estado (?=d)", "", name)
    pattern = r"\s+".join(re.escape(word) for word in name.split())
    pattern = re.sub(r"(\d)ª", r"\1\\s?\\.?\\s?[ªa]", pattern)
    return re.sub(r"(?<=Eleitoral|Contas|Justiça|Militar)\\s\+(?=d)", r"\\s+(?:do\\s+Estado\\s+)?", pattern)


# Capitalised words joined by blanks: a place never runs over a line end.
_PLACE_PTN: Final = (
    r"(?-i:\p{Lu}[\p{L}'’-]+)(?:[ \t]+(?:(?:d[eoa]s?|e)[ \t]+)?(?-i:\p{Lu}[\p{Ll}'’-]+)){0,4}+"
    r"(?:[ \t]?[/–-][ \t]?(?-i:[A-Z]{2})\b)?"
)
_IN_PTN: Final = r"\s+d[eoa]s?\s+"
_SPECIALITY_PTN: Final = (
    r"(?:c[íi]ve(?:l|is)|crimina(?:l|is)|federa(?:l|is)|empresaria(?:l|is)|única|regional|central|gabinete|"
    r"(?:de|do|da|das|dos)\s+(?:trabalho|fazendas?\s+públicas?(?:\s+(?:estadual|municipal))?|família|"
    r"sucessões|órfãos|infância|juventude|idoso|júri|execuç(?:ão|ões)(?:\s+(?:fisca(?:l|is)|pena(?:l|is)|"
    r"crimina(?:l|is)))?|falências?|recuperaç(?:ão|ões)(?:\s+judicia(?:l|is))?|registros?\s+públicos?|"
    r"acidentes?\s+d[eo]\s+trabalho|direito\s+(?:público|privado|empresarial)|violência\s+doméstica|conflitos\s+(?:relacionados|relativos)\s+à\s+arbitragem))"
)
_SPECIALITIES_PTN: Final = (
    rf"{_SPECIALITY_PTN}(?:(?:\s+e\s+|\s*,\s*|\s+)"
    rf"(?:{_SPECIALITY_PTN}|família|sucessões|juventude|ausentes|execuç(?:ão|ões)|recuperaç(?:ão|ões)\s+judiciais)"
    rf"\b){{0,4}}+"
)
_DISTRICT_PTN: Final = (
    r"(?:comarca|foro(?:\s+(?:central(?:\s+cível|\s+criminal)?|regional(?:\s+[IVX]+)?))?|"
    r"(?:sub)?seção\s+judiciária|circunscrição\s+judiciária)"
)
_VARA_PTN: Final = (
    rf"(?:(?:{_ORDINAL_PTN}\s+)?(?:vara|juizado\s+especial)\s+{_SPECIALITIES_PTN}|"
    rf"(?:{_ORDINAL_PTN}\s+(?:vara|juizado\s+especial)|vara\s+única))"
    rf"(?:{_IN_PTN}{_DISTRICT_PTN}\b(?!{_IN_PTN}{_DISTRICT_PTN}))?"
    rf"(?:{_IN_PTN}{_DISTRICT_PTN})?{_IN_PTN}{_PLACE_PTN}"
)
_JUIZO_PTN: Final = (
    r"juízo\s+(?:(?:central|local)\s+(?:cível|criminal|de\s+pequena\s+criminalidade)|"
    r"de\s+(?:comércio|trabalho|família\s+e\s+menores|instrução\s+criminal|execução|competência\s+genérica|"
    rf"proximidade)|d[oe]\s+trabalho){_IN_PTN}{_PLACE_PTN}"
    r"(?:\s*[–,-]\s*juiz\s+\d{1,2}\b)?"
)
_OTHER_TRIAL_PTN: Final = (
    rf"tribunal\s+(?:judicial\s+)?d[ae]\s+comarca{_IN_PTN}{_PLACE_PTN}"
    rf"|tribunal\s+judicial\s+d[ao]\s+(?:província|distrito|cidade){_IN_PTN}{_PLACE_PTN}"
    rf"|tribunal\s+judicial{_IN_PTN}{_PLACE_PTN}"
    rf"|tribunal\s+superior\s+de\s+recurso{_IN_PTN}{_PLACE_PTN}"
    rf"|tribunal\s+d[oe]\s+(?:trabalho|família\s+e\s+menores|comércio){_IN_PTN}{_PLACE_PTN}"
    rf"|julgados?\s+de\s+paz{_IN_PTN}{_PLACE_PTN}"
)

# Families written with or without a separator: TJSP, TJ-SP, TJ/SP; TRF4, TRF-4.
_ALIAS_FAMILY_RE: Final = re.compile(r"(?:TJ|TRE|TCE|TCM|TJM)[A-Z]{2}|TR[FT]\d+")
# "Câmara de Arbitragem do Mercado": capitalised words with "Arbitragem" among them, and something after it.
_CAPITALS_PTN: Final = r"(?-i:(?:\s+(?:(?:d[eoa]s?|e)\s+)?\p{Lu}[\p{Ll}\p{Lu}-]+))"
_ARBITRATION_PTN: Final = (
    rf"(?-i:C[âÂ]mara|CÂMARA|Centro|CENTRO|Corte|CORTE)(?:{_CAPITALS_PTN}(?<!Arbitragem|ARBITRAGEM)){{0,4}}"
    rf"(?-i:\s+(?:d[ea]\s+|e\s+)?(?:Arbitragem|ARBITRAGEM))(?:\s+e\s+Mediação)?{_CAPITALS_PTN}{{1,8}}+"
)

_ALIAS_WORDS: Final = "|".join(
    sorted((alias for alias in _COURTS_BY_ALIAS if not _ALIAS_FAMILY_RE.fullmatch(alias)), key=len, reverse=True)
)
_ALIAS_PTN: Final = (
    rf"(?-i:(?:TJ|TRE|TCE|TCM)(?:[ ]?[/–-][ ]?)?[A-Z]{{2}}|TJM[/-]?[A-Z]{{2}}|TR[FT][ ]?-?[ ]?\d{{1,2}}|{_ALIAS_WORDS})"
)
_NAME_PTN: Final = "|".join(sorted((_name_pattern(name) for name in _SPELLINGS), key=len, reverse=True))

_COURT_RE: Final = re.compile(
    rf"(?<![\w@-]|ECLI:[A-Z]{{2}}:)(?:"
    rf"(?P<name>(?-i:(?=[TSCR]))(?:{_NAME_PTN}))"
    rf"|(?P<alias>{_ALIAS_PTN})(?!\.(?:jus|gov)\b|-\d)"
    rf"|(?P<trial>(?=[\dvjpstqondc]){_VARA_PTN}|(?-i:(?=[JT]))(?:{_JUIZO_PTN}|{_OTHER_TRIAL_PTN}))"
    rf"|(?P<arbitration>(?-i:(?=C)){_ARBITRATION_PTN})"
    rf")(?!\w)",
    re.IGNORECASE,
)

# What may stand between a chamber or a trial court and the court it belongs to.
_OF_RE: Final = re.compile(r"\s*,?\s+d[oa]\s+(?:(?:Egrégio|Colendo|E\.|C\.)\s+)?|\s*[,/–-]\s*(?=T)", re.IGNORECASE)
_CHAMBER_RE: Final = re.compile(
    rf"(?<!\w)(?:{_ORDINAL_PTN}\s+(?:turma|se[cç]?ção|câmara|subse[cç]?ção|juízo)"
    r"(?:\s+(?:cível|criminal|social|recursal|especializada|extraordinária|reservada|julgadora|"
    r"d[eoa]\s+(?:direito\s+(?:público|privado|criminal|empresarial)|contencioso\s+(?:administrativo|tributário)|"
    r"dissídios\s+(?:individuais|coletivos)))){0,2}+"
    r"|corte\s+especial|tribunal\s+pleno|(?:tribunal\s+)?plen[áo]rio?|órgão\s+especial|grande\s+secção"
    r"|se[cç]?ção\s+(?:cível|criminal|social|de\s+contencioso\s+(?:administrativo|tributário)))"
    r"\s+d[oa]\s+(?:(?:egrégio|colendo|e\.|c\.)\s+)?\Z",
    re.IGNORECASE,
)
_CHAMBER_WINDOW: Final = 110


def _country_of(text: str, region: str | None) -> str | None:
    """The stated region, else the only country the text gives evidence of, else None."""
    if region:
        return normalize_region(region)
    found = [country for country, pattern in _COUNTRY_EVIDENCE.items() if pattern.search(text)]
    return found[0] if len(found) == 1 else None


def _choose(candidates: list[_Court], country: str | None) -> _Court | None:
    """The court of the given country, else the only one that is not tied to a country."""
    for court in candidates:
        if court.region == country:
            return court
    if len({court.name for court in candidates}) == 1 and len(candidates) == 1:
        return candidates[0]
    return next((court for court in candidates if court.region in _SHARED_REGIONS), None)


def _trial_court(text: str, country: str | None) -> _Court:
    """A trial court read by pattern. Its jurisdiction is the country, if the words tell."""
    lowered = text.casefold()
    if re.search(r"\b(?:vara|juizado)\b", lowered):
        return _Court("BR", 0, "Brasil", "Vara" if "vara" in lowered else "Juizado Especial", text)
    if lowered.startswith("juízo"):
        return _Court("PT", 0, "Portugal", "Juízo", text)
    names = {"PT": "Portugal", "AO": "Angola", "MZ": "Moçambique", "BR": "Brasil"}
    return _Court(country or "", 0, names.get(country or "", ""), "Tribunal de Primeira Instância", text)


class PtCourtsParser:
    """Finds courts. Keeps no state between calls."""

    def parse(self, text: str, locale: str = "pt", *, region: str | None = None) -> Generator[CourtAnnotation]:
        """
        Yield the courts in text order.

        ``region`` (ISO country code) says which country's abbreviations and shared names apply: "STJ" is the
        Superior Tribunal de Justiça in Brazil and the Supremo Tribunal de Justiça in Portugal, "TRE" an
        electoral court or the Relação de Évora. None means Brazil, unless the text names exactly one other
        country. "Tribunal Constitucional" gets a jurisdiction only when the country is known.
        """
        country = _country_of(text, region)
        previous: CourtAnnotation | None = None
        end_of_previous = 0
        for match in _COURT_RE.finditer(text):
            court = self._resolve(match, country)
            if court is None:
                continue
            start, end = match.span()
            chamber = _CHAMBER_RE.search(text, max(end_of_previous, start - _CHAMBER_WINDOW), start)
            if chamber is not None:
                start = chamber.start()
            if previous is not None:
                link = _OF_RE.fullmatch(text, previous.coords[1], start)
                if link is not None and previous.entity_id == 0 and match.lastgroup in ("name", "alias"):
                    # "Juízo Central Cível de Lisboa do Tribunal Judicial da Comarca de Lisboa" is one court.
                    previous.coords = (previous.coords[0], end)
                    previous.text = text[previous.coords[0] : end]
                    previous.jurisdiction = court.jurisdiction or previous.jurisdiction
                    end_of_previous = end
                    continue
                yield previous
            previous = CourtAnnotation(
                coords=(start, end),
                locale=locale,
                name=court.name,
                text=text[start:end],
                jurisdiction=court.jurisdiction,
                court_type=court.court_type,
                entity_id=court.entity_id,
            )
            end_of_previous = end
        if previous is not None:
            yield previous

    @staticmethod
    def _resolve(match: re.Match, country: str | None) -> _Court | None:
        if match.lastgroup == "trial":
            return _trial_court(" ".join(match.group().split()), country)
        if match.lastgroup == "arbitration":
            return _Court("INT", 0, "", "Tribunal Arbitral", " ".join(match.group().split()))
        if match.lastgroup == "alias":
            candidates = [
                court
                for court in _COURTS_BY_ALIAS.get(re.sub(r"[\W_]", "", match.group()), ())
                if court.region in _SHARED_REGIONS or court.region == country
            ]
            return _choose(candidates, country) if candidates else None
        name = _normalize(match.group())
        if name in _COUNTRY_ONLY_NAMES and country in (None, DEFAULT_REGION):
            return None
        candidates = _COURTS_BY_NAME[name]
        for court in candidates:
            if court.region == country:
                return court
        first = candidates[0]
        if name in _SHARED_NAMES or (len(candidates) > 1 and country is not None):
            return _Court("", 0, "", first.court_type, first.name)
        # "Supremo Tribunal de Justiça" with no other country in sight is the Portuguese one.
        return first


def setup_pt_parser() -> PtCourtsParser:
    """Build the parser of Portuguese-language courts."""
    return PtCourtsParser()


parser = setup_pt_parser()


def _get_courts(
    text: str,
    court_config_list: list["DictionaryEntry"],
    priority: bool = False,
    text_languages: list[str] | None = None,
    simplified_normalization: bool = False,
) -> Generator[tuple["DictionaryEntry", "DictionaryEntryAlias"], Any, Any]:
    """
    Yield (entry, alias) for the courts of ``court_config_list`` found in the text. Deprecated.

    ``priority`` keeps the first entry by id when several match, ``text_languages`` limits the aliases to
    those languages, ``simplified_normalization`` normalises the text faster.
    """
    # The dictionary matcher pulls in nltk; the other functions do not need it.
    from lexnlp.extract.all_locales.languages import LANG_PT
    from lexnlp.extract.en.dict_entities import conflicts_take_first_by_id, find_dict_entities

    warnings.warn("This function will be removed in a future version of LexNLP", DeprecationWarning, stacklevel=2)
    for ent in find_dict_entities(
        text,
        court_config_list,
        default_language=LANG_PT.code,
        conflict_resolving_func=conflicts_take_first_by_id if priority else None,
        text_languages=text_languages,
        simplified_normalization=simplified_normalization,
    ):
        yield ent.entity


def get_court_annotations(text: str, language: str = "pt", *, region: str | None = None) -> Generator[CourtAnnotation]:
    """
    Yield the courts named in the text.

    ``region`` (ISO country code, None = Brazil) decides what "STJ", "TRE" and shared names mean; see
    :meth:`PtCourtsParser.parse`. ``language`` becomes the locale of the annotations.
    """
    yield from parser.parse(text, language, region=region)


def get_court_annotation_list(text: str, language: str = "pt", *, region: str | None = None) -> list[CourtAnnotation]:
    """Return what :func:`get_court_annotations` yields as a list."""
    return list(get_court_annotations(text, language, region=region))


def get_courts(text: str, language: str = "pt", *, region: str | None = None) -> Generator[dict]:
    """Yield the courts as dictionaries; see :func:`get_court_annotations`."""
    for court_annotation in get_court_annotations(text, language, region=region):
        yield court_annotation.to_dictionary()


def get_court_list(text: str, language: str = "pt", *, region: str | None = None) -> list[CourtAnnotation]:
    """Return the court annotations as a list; see :func:`get_court_annotations`."""
    return list(get_court_annotations(text, language, region=region))
