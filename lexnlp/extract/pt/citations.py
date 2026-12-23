"""Citations of case law in Portuguese.

Brazil
    ``REsp nº 1.234.567/SP``, ``AgRg no AREsp 234.567/RS``, ``ADI n. 4.277``, ``Habeas Corpus nº 126.292``;
    ``RR-1234-56.2010.5.02.0001`` (labour courts); ``Súmula Vinculante nº 10``, ``Súmula 83/STJ``, ``Tema 1.046``;
    ``RTJ 99/1234``; and the unique case numbers ``0001234-56.2020.8.26.0100``, whose check digits are verified.
    Source: Resolução CNJ 65/2008 with its Anexo VIII,
    https://atos.cnj.jus.br/files/resolucao_comp_65_16122008_26032019140041.pdf
Portugal
    ``Acórdão n.º 353/2012``, ``Acórdão Uniformizador de Jurisprudência n.º 4/2014``, and case numbers behind
    "processo": ``123/09.4TVLSB.L1.S1``.
Europe
    ``ECLI:PT:STJ:2015:...``, ``C-131/12``. Source for the Portuguese ECLI:
    https://e-justice.europa.eu/topics/legislation-and-case-law/european-case-law-identifier-ecli/pt_pt

The annotation covers the citation without the name of the court.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Iterator
from typing import Final

import regex as re

from lexnlp.extract.common.annotations.citation_annotation import CitationAnnotation

# --- Brazil -------------------------------------------------------------------------------------------------------------

# Abbreviated classes of the Supremo Tribunal Federal and the Superior Tribunal de Justiça. The pattern sorts them by
# length, so that "AREsp" isn't read as "ARE".
_CLASSES: Final = (
    *("EREsp", "EAREsp", "AREsp", "REsp", "RHC", "RMS", "IUJur", "PUIL", "SIRDR", "IAC", "IRDR", "HDE", "SEC"),
    *(
        "ADPF",
        "ADI",
        "ADIn",
        "ADC",
        "ADO",
        "ARE",
        "RE",
        "HC",
        "HD",
        "MS",
        "MI",
        "CC",
        "Rcl",
        "RCL",
        "ACO",
        "PSV",
        "STP",
    ),
)
# These abbreviate other things too: they need "nº" or a number with a full stop, or at least three digits.
_AMBIGUOUS_CLASSES: Final = (
    "AP",
    "AI",
    "AR",
    "SL",
    "SS",
    "STA",
    "Ext",
    "Pet",
    "Inq",
    "PET",
    "INQ",
    "Rp",
    "MC",
    "RR",
    "AIRR",
)
# Appeals within a case: "AgRg no", "EDcl nos EDcl no", "ED-AgR-"
_INNER: Final = r"(?:AgRg|AgInt|AgR|EDcl|EDv|ED|EI|EmbDecl|QO|MC|TP|PExt|RG|Ag|ProAfR|RCD|IDC|EDiv|AgReg)"
_LONG_CLASSES: Final = (
    ("Recurso Especial", "REsp"),
    ("Agravo em Recurso Especial", "AREsp"),
    ("Embargos de Divergência em Recurso Especial", "EREsp"),
    ("Recurso Extraordinário com Agravo", "ARE"),
    ("Recurso Extraordinário", "RE"),
    ("Recurso Ordinário em Habeas Corpus", "RHC"),
    ("Recurso em Habeas Corpus", "RHC"),
    ("Recurso Ordinário em Mandado de Segurança", "RMS"),
    ("Recurso em Mandado de Segurança", "RMS"),
    ("Habeas Corpus", "HC"),
    ("Mandado de Segurança", "MS"),
    ("Mandado de Injunção", "MI"),
    ("Ação Direta de Inconstitucionalidade por Omissão", "ADO"),
    ("Ação Direta de Inconstitucionalidade", "ADI"),
    ("Ação Declaratória de Constitucionalidade", "ADC"),
    ("Arguição de Descumprimento de Preceito Fundamental", "ADPF"),
    ("Conflito de Competência", "CC"),
    ("Agravo de Instrumento", "AI"),
    ("Reclamação", "Rcl"),
    ("Ação Penal", "AP"),
    ("Ação Rescisória", "AR"),
    ("Apelação Cível", "AC"),
    ("Apelação Criminal", "ACr"),
    ("Recurso de Revista", "RR"),
)
_REPORTERS: Final = ("RTJ", "RSTJ", "RT", "JTJ", "RDA", "RF", "JSTJ")
_STATES: Final = "AC|AL|AM|AP|BA|CE|DF|ES|GO|MA|MG|MS|MT|PA|PB|PE|PI|PR|RJ|RN|RO|RR|RS|SC|SE|SP|TO"


def _any_of(words: tuple[str, ...]) -> str:
    return "|".join(re.escape(word) for word in sorted(words, key=len, reverse=True))


_NUMBER_MARK: Final = r"(?:[Nn](?:[.\s]{0,2}[ºª°o]s?(?!\w)\.?|\.)\s*)"
_NUMBER: Final = r"(?:\d{1,3}(?:\.\d{3})+|\d{1,7})(?!\d|\.\d|-\d)"
_TAIL: Final = rf"(?:(?:\s?/\s?|\s?[-–]\s?|\s+)(?P<uf>{_STATES})(?!\w)|/(?P<year>\d{{4}}|\d{{2}})(?!\d))?(?:\s?[-–]?\s?(?:AgR|RG|MC|ED|QO)(?!\w))*"
_COMPOUND: Final = rf"(?:{_INNER}(?:\s+n[oa]s?\s+|-|\s+em\s+)){{0,5}}"

# "REsp 12.345/SP", "AgRg no AREsp nº 234.567 - RS", "RE-AgR 123.456"
CASE_CITATION_RE = re.compile(
    rf"(?<![\w./-])(?P<full>(?P<reporter>{_COMPOUND}(?:{_any_of(_CLASSES)})(?:-{_INNER})*)[\s-]\s*{_NUMBER_MARK}?"
    rf"(?P<source>(?P<number>{_NUMBER}){_TAIL}))"
    rf"|(?<![\w./-])(?P<full>(?P<reporter>{_COMPOUND}(?:{_any_of(_AMBIGUOUS_CLASSES)})(?:-{_INNER})*)\s+"
    rf"(?:{_NUMBER_MARK}|(?=\d{{1,3}}\.\d{{3}}|\d{{3,}}))(?P<source>(?P<number>{_NUMBER}){_TAIL}))",
    re.UNICODE,
)
_LONG_CITATION_RE = re.compile(
    rf"(?<!\w)(?P<full>(?P<reporter>(?i:{_any_of(tuple(name for name, _ in _LONG_CLASSES))}))\s*(?:\((?:{_any_of(_CLASSES)})\)\s*)?"
    rf"{_NUMBER_MARK}?(?P<source>(?P<number>{_NUMBER}){_TAIL}))",
    re.UNICODE,
)
_SHORT_NAME: Final = {name.casefold(): short for name, short in _LONG_CLASSES}

# NNNNNNN-DD.AAAA.J.TR.OOOO. The labour courts leave out zeros in front, and put the class before the number.
CNJ_PROCESS_RE = re.compile(
    r"(?<![\d.-])"
    r"(?P<full>(?:(?P<reporter>(?:[A-Z][A-Za-z]{0,7}-){1,5}))?(?P<sequencial>(?(reporter)\d{1,7}|\d{7}))-(?P<digito>\d{2})\."
    r"(?P<ano>\d{4})\.(?P<segmento>\d)\.(?P<tribunal>\d{2})\.(?P<origem>\d{4}))"
    r"(?!\d)"
)

_SUMMARY_RE = re.compile(
    rf"(?<!\w)(?P<full>(?P<reporter>(?i:s[úu]mula(?:\s+vinculante)?|SV|orienta[çc][ãa]o\s+jurisprudencial|OJ|tema(?:\s+repetitivo)?))\s+"
    rf"{_NUMBER_MARK}?(?P<source>(?P<number>\d{{1,2}}\.\d{{3}}|\d{{1,4}})(?!\d|[.,]\d)(?:\s?/\s?(?P<court>STF|STJ|TST|TSE|TNU))?))(?!\w|\s*%)",
    re.UNICODE,
)
_REPORTER_RE = re.compile(
    rf"(?<![\w-])(?P<full>(?P<reporter>{_any_of(_REPORTERS)})\s+(?P<volume>\d{{1,4}})(?:/|,\s*p(?:\.|[áa]g\.)\s*)(?P<page>\d{{1,4}}))(?![\d/])"
)

# --- Portugal and Europe ------------------------------------------------------------------------------------------------

_PORTUGUESE_CASE: Final = r"\d{1,6}/\d{2,4}(?:\.\d[A-Z]{1,8}(?:-[A-Z0-9]{1,3})?(?:\.[A-Z]{1,2}\d{1,2})*)?(?![\w/]|\.\w)"
# "Processo n.º 75/2025", with the whole year and no letters, is mostly a file of an authority: see identifiers.
_PROCESS_RE = re.compile(
    rf"(?<!\w)(?i:processos?|procs?\.|p\.)\s*(?:[Nn][.\s]{{0,2}}[ºo°]s?\.?\s*)?(?!\d+/\d{{4}}(?!\.?\w))(?P<full>{_PORTUGUESE_CASE})"
    # with the letters of the court of first instance the number needs no word in front of it
    r"|(?<![\w./-])(?P<full>\d{1,6}/\d{2}\.\d[A-Z]{2,8}(?:-[A-Z0-9]{1,3})?(?:\.[A-Z]{1,2}\d{1,2})*)(?!\w)"
)
_RULING_RE = re.compile(
    r"(?<!\w)(?P<full>(?P<reporter>(?i:ac[óo]rd[ãa]o(?:\s+(?:uniformizador|de\s+uniformiza[çc][ãa]o)\s+de\s+jurisprud[êe]ncia)?)|AUJ|(?i:assento))"
    r"(?:\s+(?P<court>TC|STJ|STA))?\s+[Nn][.\s]{0,2}[ºo°]\.?\s*(?P<source>(?P<number>\d{1,3}(?:\.\d{3})+|\d{1,5})/(?P<year>\d{4}|\d{2})))(?!\d)"
)
# "Acórdãos n.os 429/2023, 606/2023 e 609/2023", "Súmulas 5 e 7/STJ", "Súmulas nºs 282 e 356 do STF"
_LISTED_NUMBER: Final = (
    r"(?<![\d/.])\d{1,3}(?:\.\d{3}|\d{0,2})(?!\d|\.\d)(?:/(?:\d{4}|\d{2})(?!\d)|/(?:STF|STJ|TST|TSE|TNU))?(?!\s*%)"
)
_PLURAL_RE = re.compile(
    r"(?<!\w)(?P<reporter>Acórdãos|ACÓRDÃOS|S[úu]mulas(?:\s+(?:V|v)inculantes)?|SÚMULAS|Temas(?:\s+(?:R|r)epetitivos)?)\s+"
    rf"{_NUMBER_MARK}?(?P<number>{_LISTED_NUMBER})"
    rf"(?P<more>(?:\s*(?:,\s*(?:e\s+)?|e\s+){_NUMBER_MARK}?{_LISTED_NUMBER}){{1,60}}+)"
)
_LISTED_NUMBER_RE = re.compile(_LISTED_NUMBER)
_ECLI_RE = re.compile(
    r"(?<!\w)(?P<full>ECLI:(?P<country>[A-Z]{2}):(?P<court>[A-Z0-9]{1,7}):(?P<year>\d{4}):(?P<number>[A-Z0-9](?:[A-Z0-9.]{0,23}[A-Z0-9])?))"
)
_EU_CASE_RE = re.compile(r"(?<![\w/-])(?P<full>[CTF][-‑–]\d{1,4}/\d{2}(?:\s(?:P|R|PPU)(?!\w))*)(?![\d/])")


_SINGULAR: Final = {"Acórdãos": "Acórdão", "Súmulas": "Súmula", "Sumulas": "Súmula", "Temas": "Tema"}


def _parse_int(value: str | None) -> int | None:
    """Convert ``value`` to ``int`` after stripping thousands separators."""
    digits = (value or "").replace(".", "")
    return int(digits) if digits.isdigit() else None


def _normalise_year(value: str | None) -> int | None:
    """Read a year of two or four digits: /85 is 1985, /20 is 2020."""
    if value and len(value) == 2 and value.isdigit():
        year = int(value)
        return 1900 + year if year >= 50 else 2000 + year
    return _parse_int(value)


def is_valid_cnj_number(number: str) -> bool:
    """
    Verify the check digits of a Brazilian case number, "NNNNNNN-DD.AAAA.J.TR.OOOO", by modulo 97 of base 10.

    A number whose digits don't fit was mistyped, or predates the scheme.
    """
    match = CNJ_PROCESS_RE.fullmatch(number)
    if match is None:
        return False
    digits = "".join(match[part].zfill(size) for part, size in (("sequencial", 7), ("ano", 4), ("segmento", 1)))
    return int(digits + match["tribunal"] + match["origem"] + match["digito"]) % 97 == 1


def get_case_citation_annotations(text: str) -> Iterator[CitationAnnotation]:
    """Yield Brazilian citations by class and number: "REsp 12.345/SP", "Recurso Especial nº 12.345/SP"."""
    for pattern in (CASE_CITATION_RE, _LONG_CITATION_RE):
        for match in pattern.finditer(text):
            reporter = re.sub(r"\s+", " ", match["reporter"])
            short = _SHORT_NAME.get(reporter.casefold())
            yield CitationAnnotation(
                coords=match.span("full"),
                text=match["full"],
                reporter=short or reporter,
                reporter_full_name=reporter if short else None,
                source=match["source"],
                volume=_parse_int(match["number"]),
                year=_normalise_year(match["year"]),
                court=match["uf"],
                locale="pt",
            )


def get_cnj_process_annotations(text: str) -> Iterator[CitationAnnotation]:
    """
    Yield the unique case numbers of the Brazilian courts.

    ``volume_str`` has the parts of the number: the branch of the judiciary ("seg"), the court ("tr") and where the
    case began ("orig"), and "dv=invalid" if the check digits are wrong.
    """
    for match in CNJ_PROCESS_RE.finditer(text):
        parts = f"seg={match['segmento']} tr={match['tribunal']} orig={match['origem']}"
        yield CitationAnnotation(
            coords=match.span("full"),
            text=match["full"],
            source=match["full"],
            reporter=match["reporter"].rstrip("-") if match["reporter"] else None,
            year=int(match["ano"]),
            volume_str=parts if is_valid_cnj_number(match["full"]) else f"{parts} dv=invalid",
            locale="pt",
        )


def _get_summary_annotations(text: str) -> Iterator[CitationAnnotation]:
    for match in _SUMMARY_RE.finditer(text):
        yield CitationAnnotation(
            coords=match.span("full"),
            text=match["full"],
            reporter=re.sub(r"\s+", " ", match["reporter"]),
            source=match["source"],
            volume=_parse_int(match["number"]),
            court=match["court"],
            locale="pt",
        )
    for match in _REPORTER_RE.finditer(text):
        yield CitationAnnotation(
            coords=match.span("full"),
            text=match["full"],
            reporter=match["reporter"],
            source=match["full"],
            volume=int(match["volume"]),
            page=int(match["page"]),
            locale="pt",
        )


def _get_list_annotations(text: str) -> Iterator[CitationAnnotation]:
    """Yield the members of lists; the first one is annotated with the word in front."""
    for match in _PLURAL_RE.finditer(text):
        reporter = re.sub(r"\s+", " ", match["reporter"]).title()
        spans = [(match.start(), match.end("number"))]
        spans += [number.span() for number in _LISTED_NUMBER_RE.finditer(text, *match.span("more"))]
        for start, end in spans:
            number, _, rest = text[start:end].rpartition(" ")[2].partition("/")
            yield CitationAnnotation(
                coords=(start, end),
                text=text[start:end],
                reporter=_SINGULAR[reporter.split(" ")[0]] + (" Vinculante" if "Vinculantes" in reporter else ""),
                source=text[start:end],
                volume=_parse_int(re.sub(r"[^\d.]", "", number)),
                year=_normalise_year(rest) if rest.isdigit() else None,
                court=rest if rest.isalpha() else None,
                locale="pt",
            )


def _get_european_annotations(text: str) -> Iterator[CitationAnnotation]:
    for match in _PROCESS_RE.finditer(text):
        yield CitationAnnotation(
            coords=match.span("full"),
            text=match["full"],
            source=match["full"],
            year=_normalise_year(re.search(r"/(\d+)", match["full"])[1]),
            locale="pt",
        )
    for match in _RULING_RE.finditer(text):
        yield CitationAnnotation(
            coords=match.span("full"),
            text=match["full"],
            reporter=re.sub(r"\s+", " ", match["reporter"]),
            source=match["source"],
            volume=_parse_int(match["number"]),
            year=_normalise_year(match["year"]),
            court=match["court"],
            locale="pt",
        )
    for match in _ECLI_RE.finditer(text):
        yield CitationAnnotation(
            coords=match.span("full"),
            text=match["full"],
            reporter="ECLI",
            source=match["full"],
            year=int(match["year"]),
            court=match["court"],
            locale="pt",
        )
    for match in _EU_CASE_RE.finditer(text):
        yield CitationAnnotation(
            coords=match.span("full"),
            text=match["full"],
            source=match["full"],
            year=_normalise_year(re.search(r"/(\d+)", match["full"])[1]),
            locale="pt",
        )


def get_citation_annotations(text: str) -> Iterator[CitationAnnotation]:
    """Yield every citation of case law in ``text`` in reading order, the longest one where several patterns match."""
    found = [
        *get_case_citation_annotations(text),
        *get_cnj_process_annotations(text),
        *_get_summary_annotations(text),
        *_get_list_annotations(text),
        *_get_european_annotations(text),
    ]
    position = 0
    for ant in sorted(found, key=lambda ant: (ant.coords[0], -ant.coords[1])):
        if ant.coords[0] >= position:
            position = ant.coords[1]
            yield ant


def get_citations(text: str) -> Iterator[str]:
    """Yield the surface form of every case citation in *text*."""
    for ant in get_citation_annotations(text):
        yield ant.text


def get_citation_annotation_list(text: str) -> list[CitationAnnotation]:
    """Return all citation annotations in *text* as a list."""
    return list(get_citation_annotations(text))


def get_citation_list(text: str) -> list[str]:
    """Return all citation surface strings in *text* as a list."""
    return list(get_citations(text))


__all__ = [
    "CASE_CITATION_RE",
    "CNJ_PROCESS_RE",
    "get_case_citation_annotations",
    "get_citation_annotation_list",
    "get_citation_annotations",
    "get_citation_list",
    "get_citations",
    "get_cnj_process_annotations",
    "is_valid_cnj_number",
]
