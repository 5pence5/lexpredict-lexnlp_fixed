"""Citations of court decisions in Spanish texts.

Every country
    - ECLI ("ECLI:ES:TS:2020:1234", https://e-justice.europa.eu/topics/legislation-and-case-law/european-case-law-identifier-ecli/es_es);
    - Court of Justice of the EU ("C-311/18", "T-123/05 P"), European Court of Human Rights and Inter-American Court.

Spain
    - "STS 123/2020, de 5 de marzo", "ATS de 3 de junio de 2015", "STC 31/2010", "SAP Madrid 45/2019", "STSJ
      Cataluña 12/2018" and the other usual abbreviations, plurals ("SSTS") included;
    - ROJ numbers ("Roj: STS 1234/2020") and the 20 digits of the CENDOJ database;
    - reporters: "RJ 2008/1234", "RTC 2010, 31", "JUR 2020\\1234", "LA LEY 1234/2020", "EDJ 2010/1234".

Latin America
    - Mexico: theses of the Semanario Judicial ("1a./J. 22/2016 (10a.)", "I.4o.A. J/103 (9a.)", "PC.I.P. J/31 P
      (10a.)"), "registro digital 2011456", "amparo en revisión 237/2014", "contradicción de tesis 293/2011";
    - Argentina: "Fallos 328:2056";
    - Colombia: "C-355/06", "T-025 de 2004", "SU-214 de 2016";
    - Chile: "Rol N° 1234-2020"; Peru: "Expediente N.° 00123-2020-PA/TC", "Casación N.° 1465-2007".

"C-355/06" has the form of both a Colombian decision and an EU case. The words around it decide, then the region; when
neither tells, ``court`` stays empty.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator, Iterator
from dataclasses import dataclass

import regex as re

from lexnlp.extract.common.annotations.citation_annotation import CitationAnnotation
from lexnlp.extract.es.dates import get_date_annotations

_HYPHEN = r"[-‐‑–]"
_MONTHS_PTN = r"(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|sep?tiembre|octubre|noviembre|diciembre)"
_DAY_MONTH_PTN = rf"\d{{1,2}}(?:\s?[º°])?\s++de\s++{_MONTHS_PTN}(?!\w)"
_DATE_TAIL_PTN = rf"(?:(?:\s*+,)?\s++de(?:l\s++d[ií]a)?\s++(?P<date>{_DAY_MONTH_PTN}(?:\s++del?\s++\d{{4}})?))"
_NUMBER_LABEL_PTN = r"(?i:n[uú]ms?\.?|n[uú]meros?|n\.?\s?[º°o]s?\.?|nros?\.?|no\.)"

# --- Spain ---

_ES_COURTS = {
    "TS": "Tribunal Supremo",
    "TC": "Tribunal Constitucional",
    "AN": "Audiencia Nacional",
    "AP": "Audiencia Provincial",
    "TSJ": "Tribunal Superior de Justicia",
    "TJUE": "Tribunal de Justicia de la Unión Europea",
    "TJCE": "Tribunal de Justicia de las Comunidades Europeas",
    "TGUE": "Tribunal General de la Unión Europea",
    "TPI": "Tribunal de Primera Instancia de las Comunidades Europeas",
    "TEDH": "Tribunal Europeo de Derechos Humanos",
    "JPI": "Juzgado de Primera Instancia",
    "JM": "Juzgado de lo Mercantil",
    "JS": "Juzgado de lo Social",
    "JCA": "Juzgado de lo Contencioso-Administrativo",
    "JP": "Juzgado de lo Penal",
}
_PLACE_PTN = (
    r"(?:(?:de\s)?(?:Las?\s|Los\s|El\s|Illes\s|Islas\s)?\p{Lu}\p{L}+(?:[ -](?:de\s(?:la\s)?|y\s|i\s|la\s|[-–]\s?)?\p{Lu}\p{L}+){0,3}"
    r"|\p{Lu}{1,3})"
)
_SPAIN_RE = re.compile(
    # SSTS, STS, ATS, STC, ATC, SAN, SAP, AAP, STSJ, STJUE, STEDH, SJPI, SJM ...
    r"(?<![\w-])(?P<reporter>(?:SS|AA|S|A)(?P<court>TSJ|TS|TC|AN|AP|TJUE|TJCE|TGUE|TPI|TEDH|JPII?|JM|JS|JCA|JP)(?:UE)?)(?!\w)\.?"
    rf"(?:\s(?P<place>{_PLACE_PTN})(?=[\s,(]))?"
    r"(?:\s?[(,]\s?(?P<chamber>(?i:Sala|Secci[oó]n|Secc?\.|Pleno|Gran\sSala)[^()\n;]{0,60}?|\d{1,2}\.?[ªº])(?:\)|,(?=\s)))?"
    rf"(?:\s?,?\s?(?:{_NUMBER_LABEL_PTN})?\s?(?P<number>\d{{1,5}}(?:\.\d{{3}})?/(?:\d{{4}}|\d{{2}}))(?![\d/]){_DATE_TAIL_PTN}?"
    r"|(?=,?\s+de)"
    rf"{_DATE_TAIL_PTN})"
)
_ROJ_RE = re.compile(
    r"(?i:\bROJ)\s?:?\s?(?P<number>(?:[SA]{1,2}|)(?P<court>TS|AN|AP|TSJ|J\p{Lu}{1,4})(?:\s?\p{Lu}{1,4})?\s\d{1,6}/\d{4})(?!\d)"
)
_CENDOJ_RE = re.compile(r"(?i:cendoj)\D{0,15}?(?P<number>\d{20})(?!\d)")
_REPORTER_NAMES = {
    "RJ": "Repertorio de Jurisprudencia Aranzadi",
    "RTC": "Repertorio Aranzadi del Tribunal Constitucional",
    "RJCA": "Repertorio Aranzadi de Jurisprudencia Contencioso-Administrativa",
    "JUR": "Aranzadi JUR",
    "TJCE": "Repertorio Aranzadi TJCE",
    "TEDH": "Repertorio Aranzadi TEDH",
    "AC": "Aranzadi Civil",
    "ARP": "Aranzadi Penal",
    "AS": "Aranzadi Social",
    "LA LEY": "La Ley",
    "EDJ": "El Derecho Jurisprudencia",
    "EDE": "El Derecho",
}
_REPORTER_RE = re.compile(
    r"(?<![\w-])(?:(?P<reporter>RJCA|RJ|RTC|JUR|TJCE|TEDH|AC|ARP|AS|EDJ|EDE)\s(?P<number>(?P<year>(?:19|20)\d{2})\s?[/\\,]\s?\d{1,7})"
    r"|(?P<reporter>LA\sLEY)\s(?P<number>\d{1,7}\s?/\s?(?P<year>(?:19|20)\d{2})))(?!\d)"
)
_DOCKET_RE = re.compile(
    r"(?<!\w)(?i:recursos?|rec\.|rcud\.?|rcas\.?|apelaci[oó]n|rollos?|autos|procedimiento\sordinario|juicio\sverbal"
    r"|cuesti[oó]n\sde\sinconstitucionalidad|conflicto\sde\scompetencia|diligencias\sprevias)"
    r"(?:\s(?i:de|ordinari[oa]s?|civil|penal|casaci[oó]n|extraordinario|por|infracci[oó]n|procesal|contencioso[- ]administrativo"
    r"|apelaci[oó]n|amparo|inconstitucionalidad|sala|unificaci[oó]n|para|la|doctrina|cas\.|unif\.|y|del?|previas)){0,9}"
    rf"\s(?:{_NUMBER_LABEL_PTN}\s?)?(?P<number>\d{{1,5}}(?:\.\d{{3}})?[/-](?:19|20)\d{{2}})(?![\d/-])"
)
# "la sentencia del Tribunal Supremo núm. 123/2020, de 5 de marzo"
_SPELLED_RE = re.compile(
    r"(?<!\w)(?i:sentencias?|autos?|providencia)(?:\s(?i:firme|dictada|plenaria|n[uú]mero|del?|la|el|los?|las|por|en|lo|y|e|con|sede|citada|de\slo))"
    r"{0,4}+(?:[\s,]{1,2}(?:\p{Lu}[\p{L}-]*+|(?i:del?|la|el|lo|las|los|y|en|con|sede)(?!\w)|\d{1,2}\.?\s?[ªº])){0,16}?[\s,(]{1,3}"
    rf"{_NUMBER_LABEL_PTN}?\s?(?P<number>\d{{1,5}}/(?:19|20)\d{{2}})(?![\d/])"
)

# --- Europe and human rights ---

_CJEU_RE = re.compile(
    rf"(?<![\w-])(?P<number>(?P<series>[CTF]){_HYPHEN}\d{{1,4}}/\d{{2}}(?!\d)(?:\s(?:P(?:PU)?(?:\s?\(R\))?|RENV|REV|R)(?!\w))?)"
)
_CJEU_CONTEXT_RE = re.compile(
    r"\basuntos?\b|\bas(?:to)?\.|TJ[UC]E|Tribunal\s+(?:General|de\s+Justicia)|Uni[oó]n\s+Europea|\bUE\b|prejudicial|Schrems",
    re.I,
)
_CO_CONTEXT_RE = re.compile(r"Corte\s+Constitucional|\btutelas?\b|\bM\.?\s?P\.|Colombia|exequib", re.IGNORECASE)
_ECHR_RE = re.compile(rf"(?i:demandas?)\s{_NUMBER_LABEL_PTN}?\s?(?P<number>\d{{1,5}}/\d{{2}})(?![\d/])")
_IACHR_RE = re.compile(r"(?<!\w)(?P<number>Serie\s[AC]\s(?:N[oº°]\.?|n[uú]m\.)\s?\d{1,3})(?!\d)")

# --- Latin America ---

_CO_RE = re.compile(
    rf"(?<![\w-])(?P<number>(?P<series>C|T|SU){_HYPHEN}\s?\d{{2,4}}[A-Z]?(?:\s?/\s?(?:\d{{4}}|\d{{2}})|\s(?:del?)\s(?:19|20)\d{{2}}))(?![\d/])"
)
_EPOCH_PTN = r"(?:\s?\(\d{1,2}(?:a|ª|\.ª|a\.)\.?\))"
_MX_THESIS_RE = re.compile(
    r"(?<![\w.])(?P<number>(?:"
    # Supreme Court: "1a./J. 22/2016", "P. LXIX/2011", "2a. XII/2015"
    r"(?:P|1a|2a|1ª|2ª)\.\s?(?:/J\.\s?\d{1,4}/\d{2,4}|/J\.\s?\d{1,4}|(?:[IVXLCDM]{1,10}|\d{1,3})/\d{2,4})"
    # Plenos and Tribunales Colegiados: "PC.I.P. J/31 P", "I.4o.A. J/103", "VI.2o.A.20 A", "PR.A.CN. J/5 A"
    r"|P[CR]\.(?:[IVX]{1,6}|[A-Z]{1,2})\.(?:[A-Z]{1,3}\.){0,3}\s?(?:J/)?\d{1,4}\s[ACKLPT](?:\s\(\d+[a-zª.]*\))?"
    r"|[IVX]{1,6}\.(?:\d{1,2}[oº]\.)(?:[ACPT]{1,3}(?:\.[ACPT]{1,3}){0,3}\.)?\s?(?:J/\d{1,4}|\d{1,4})(?:\s[ACKLPT](?!\w))?"
    rf"){_EPOCH_PTN}?)(?![\w/])"
)
_MX_REGISTER_RE = re.compile(
    rf"(?i:registro)(?:\s(?i:digital|ius))?\s?(?:{_NUMBER_LABEL_PTN})?\s?:?\s?(?P<number>[12]\d{{6}}|[1-9]\d{{5}})(?![\d.,]?\d|[/-]\d)"
)
_MX_CASE_RE = re.compile(
    r"(?<!\w)(?P<number>(?i:amparo\s(?:directo|indirecto|en\srevisi[oó]n)(?:\s(?:en\srevisi[oó]n|penal|civil|administrativo|laboral|directo))?"
    r"|contradicci[oó]n\sde\s(?:tesis|criterios)|acci[oó]n\sde\sinconstitucionalidad|controversia\sconstitucional"
    r"|recurso\sde\s(?:reclamaci[oó]n|queja|revisi[oó]n)|(?:expediente\s)?varios)"
    rf"\s(?:{_NUMBER_LABEL_PTN}\s?)?\d{{1,5}}/(?:19|20)\d{{2}})(?![\d/])"
)
_AR_RE = re.compile(r"(?<!\w)(?P<number>(?i:Fallos):?\s(?P<volume>[1-3]\d{2}):(?P<page>\d{1,4}))(?!\d)")
_CL_RE = re.compile(
    r"(?<!\w)(?i:rol(?:es)?|RIT|RUC)(?:\s(?i:ingreso|corte|de\singreso))?\s?"
    rf"(?:{_NUMBER_LABEL_PTN})?\s?(?P<number>(?:[A-Z]{{1,2}}{_HYPHEN})?\d{{1,3}}(?:\.?\d{{3}})?{_HYPHEN}(?:19|20)\d{{2}})(?![\d-])"
)
_PE_RE = re.compile(
    r"(?<!\w)(?i:expedientes?|exp(?:te)?\.|STC|RTC|casaci[oó]n|cas\.|acuerdo\splenario)\s?"
    rf"(?:{_NUMBER_LABEL_PTN})?\s?(?P<number>\d{{1,5}}{_HYPHEN}(?:19|20)\d{{2}}(?:{_HYPHEN}[A-Z]{{1,3}}/[A-Z]{{1,3}}|(?:{_HYPHEN}\d)?(?:/CJ{_HYPHEN}\d{{3}})?(?:{_HYPHEN}\p{{Lu}}\p{{L}}++(?:\s\p{{Lu}}\p{{L}}++)?)?))"
    r"(?![\d/])"
)
_ECLI_RE = re.compile(
    r"(?<![\w:])(?P<number>ECLI:\s?(?P<country>[A-Z]{2}):(?P<court>[A-Z][A-Z0-9]{0,6}):(?P<year>\d{4}):[A-Z0-9.]{0,24}[A-Z0-9])",
)
_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_SHORT_YEAR_RE = re.compile(r"/\s?(\d{2})(?:\s?P(?:PU)?)?$")


@dataclass(slots=True)
class _Found:
    start: int
    end: int
    reporter: str
    number: str
    court: str | None = None
    date: str | None = None
    year: int | None = None
    volume: int | None = None
    page: int | None = None
    full_name: str | None = None


def _year_of(number: str) -> int | None:
    if match := _YEAR_RE.search(number):
        return int(match.group())
    if match := _SHORT_YEAR_RE.search(number):
        year = int(match.group(1))
        return year + (1900 if year >= 50 else 2000)
    return None


def _plain(match: re.Match, reporter: str, court: str | None = None) -> _Found:
    number = match.group("number")
    return _Found(*match.span("number"), reporter, number, court, year=_year_of(number))


# "SSTC 31/2010, de 28 de junio, y 12/2008"
_NEXT_DECISION_RE = re.compile(
    r"(?:\s?,\s?(?:FF?\.?\s?JJ?\.?|fundamentos?(?:\sjur[ií]dicos?)?)\s?\d{1,3}(?:\s?[-–ay]\s?\d{1,3})?(?:\s?[A-Za-z]?\)|))?"
    rf"(?:\s?[,;]\s?(?:y\s|e\s)?|\s(?:y|e)\s)(?:{_NUMBER_LABEL_PTN}\s?)?(?P<number>\d{{1,5}}/(?:19|20)\d{{2}})(?![\d/])"
    rf"{_DATE_TAIL_PTN}?"
)


def _set_date(found: _Found, date: str | None) -> None:
    if not date:
        return
    # "STS 123/2020, de 5 de marzo": the year is that of the number
    full_date = date if _YEAR_RE.search(date) or not found.year else f"{date} de {found.year}"
    for annotation in get_date_annotations(full_date):
        found.date = annotation.date.date().isoformat()
        found.year = found.year or annotation.date.year


def _find_spanish(text: str) -> Iterator[_Found]:
    for match in _SPAIN_RE.finditer(text):
        start, end = match.span()
        # the citation ends with its number; a date which is part of it goes to the attribute
        end_of_number = match.end("number") if match.group("number") else end
        number, date, place = match.group("number"), match.group("date"), match.group("place")
        found = _Found(
            start,
            end_of_number,
            match.group("reporter"),
            number or "",
            _ES_COURTS.get(match.group("court").replace("JPII", "JPI")),
        )
        found.year = _year_of(number) if number else None
        if (
            found.court
            and place
            and match.group("court") in ("AP", "TSJ", "JPI", "JM", "JS", "JCA", "JP")
            and len(place) > 2
        ):
            found.court += f" de {place.removeprefix('de ')}"
        _set_date(found, date)
        yield found
        while found.reporter.startswith(("SS", "AA")) and (match := _NEXT_DECISION_RE.match(text, end)):
            end = match.end()
            number = match.group("number")
            following = _Found(*match.span("number"), found.reporter, number, found.court, year=_year_of(number))
            _set_date(following, match.group("date"))
            yield following


def _find_european_or_colombian(text: str, region: str | None) -> Iterator[_Found]:
    for match in _CO_RE.finditer(text):
        found = _plain(match, match.group("series"))
        start = found.start
        european = _CJEU_RE.match(text, start)
        colombian = True
        if european:
            around = (text, max(0, start - 150), min(len(text), found.end + 100))
            is_european, is_colombian = bool(_CJEU_CONTEXT_RE.search(*around)), bool(_CO_CONTEXT_RE.search(*around))
            if is_european == is_colombian:
                is_colombian = region == "CO"
                is_european = region is not None and region == "ES"
            colombian = is_colombian
            if not is_colombian:
                found.end, found.number = european.end(), european.group()
                if is_european:
                    found.court = _ES_COURTS["TGUE" if match.group("series") == "T" else "TJUE"]
        if colombian:
            found.court = "Corte Constitucional de Colombia"
        yield found
    for match in _CJEU_RE.finditer(text):
        if match.group("series") == "F" or len(match.group().split("/")[0]) < 4:
            yield _plain(match, match.group("series"), _ES_COURTS["TJUE"] if match.group("series") == "C" else None)


def _find_all(text: str, region: str | None) -> Iterator[_Found]:
    for match in _ECLI_RE.finditer(text):
        found = _plain(match, "ECLI")
        found.year = int(match.group("year"))
        if match.group("country") == "ES":
            found.court = _ES_COURTS.get(match.group("court"))
        yield found
    yield from _find_spanish(text)
    for match in _ROJ_RE.finditer(text):
        yield _plain(match, "ROJ", _ES_COURTS.get(match.group("court")))
    for match in _CENDOJ_RE.finditer(text):
        yield _Found(*match.span("number"), "CENDOJ", match.group("number"))
    for match in _REPORTER_RE.finditer(text):
        found = _plain(match, match.group("reporter"))
        found.start, found.end = match.span()
        found.full_name = _REPORTER_NAMES[" ".join(match.group("reporter").split())]
        found.year = int(match.group("year"))
        yield found
    yield from _find_european_or_colombian(text, region)
    for match in _AR_RE.finditer(text):
        found = _plain(match, "Fallos", "Corte Suprema de Justicia de la Nación")
        found.volume, found.page, found.year = int(match.group("volume")), int(match.group("page")), None
        yield found
    for match in _MX_THESIS_RE.finditer(text):
        supreme = match.group().startswith(("P.", "1", "2"))
        yield _plain(
            match, "Semanario Judicial de la Federación", "Suprema Corte de Justicia de la Nación" if supreme else None
        )
    for match in _MX_REGISTER_RE.finditer(text):
        yield _Found(*match.span("number"), "registro digital", match.group("number"))
    for ptn, reporter, court in _SIMPLE:
        for match in ptn.finditer(text):
            yield _plain(match, reporter, court)


_SIMPLE: list[tuple[re.Pattern, str, str | None]] = [
    (_IACHR_RE, "Serie", "Corte Interamericana de Derechos Humanos"),
    (_ECHR_RE, "demanda", None),
    (_MX_CASE_RE, "expediente", None),
    (_CL_RE, "rol", None),
    (_PE_RE, "expediente", None),
    (_DOCKET_RE, "recurso", None),
    (_SPELLED_RE, "sentencia", None),
]


def get_citation_annotations(text: str, region: str | None = None) -> Generator[CitationAnnotation]:
    """
    Yield the citations of court decisions of a Spanish text, in the order of the text.

    ``reporter`` is the abbreviation or collection ("STS", "ECLI", "Fallos"), ``volume_str`` the number,
    ``date`` the ISO date if one belongs to the citation ("STS 123/2020, de 5 de marzo"). The span covers the date
    only when there is no number ("ATS de 3 de junio de 2015").

    :param region: ISO country. "CO" reads "C-355/06" as Colombian and "ES" as European when the words around it do
        not tell. None leaves the court of such a citation empty.
    """
    region = region.upper() if region else None
    last_end = 0
    for found in sorted(_find_all(text, region), key=lambda item: (item.start, -item.end)):
        if found.start < last_end:
            continue
        last_end = found.end
        surface = text[found.start : found.end]
        yield CitationAnnotation(
            coords=(found.start, found.end),
            locale="es",
            text=surface,
            volume=found.volume,
            volume_str=found.number or None,
            year=found.year,
            reporter=found.reporter,
            reporter_full_name=found.full_name,
            page=found.page,
            court=found.court,
            source=surface,
            date=found.date,
        )


def get_citation_annotation_list(text: str, region: str | None = None) -> list[CitationAnnotation]:
    """Return the citations of a Spanish text; see :func:`get_citation_annotations`."""
    return list(get_citation_annotations(text, region))


def get_citations(text: str, region: str | None = None) -> Generator[dict]:
    """Yield the citations of a Spanish text as dictionaries."""
    for annotation in get_citation_annotations(text, region):
        yield annotation.to_dictionary()


def get_citation_list(text: str, region: str | None = None) -> list[dict]:
    """Return the citations of a Spanish text as dictionaries."""
    return list(get_citations(text, region))
