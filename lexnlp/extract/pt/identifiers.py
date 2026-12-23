"""Identifiers of people, companies and public contracts in Portuguese texts.

========================  =========================================================  ==========
kind                      what                                                       check
========================  =========================================================  ==========
``cpf``, ``cnpj``         Brazilian taxpayer numbers, CNPJ also in its letters form  two digits
``pis``                   Brazilian PIS/PASEP/NIT, only after its label              one digit
``oab``                   Brazilian bar registration                                 none
``crea``, ``crm``, ...    other Brazilian professional councils                      none
``rg``, ``nire``, ``ie``  Brazilian identity card, company register, state and
``im``                    municipal tax registration, only after their labels        none
``nif``, ``nipc``         Portuguese taxpayer number of a person / a legal person    one digit
``niss``, ``cc``, ``bi``  Portuguese social security number, citizen card, old card  none
``passport``              passport number, only after its label                      none
``nuit``                  Mozambican taxpayer number, only after its label           none
``register``              Portuguese commercial register number                      none
``iban``                  bank account number                                        mod 97
``tender``, ``process``   number of a public tender, an administrative process, a
``contract``              contract, only after their labels                          none
========================  =========================================================  ==========

A number with a wrong check digit is not reported. NISS and citizen cards have check digits too, but no
official description of them was found, so they are recognised by label and shape only.

Sources:

* CNPJ with letters (issued from July 2026): Serpro, "Cálculo do dígito verificador",
  https://serpro.gov.br/menu/noticias/videos/calculodvcnpjalfanaumerico.pdf, and Receita Federal,
  https://www.gov.br/receitafederal/pt-br/centrais-de-conteudo/publicacoes/perguntas-e-respostas/cnpj/cnpj-alfanumerico.pdf
* NIF: Decreto-Lei n.º 14/2013 for the leading 45. The check digit and the other leading digits follow the
  common description of the number; no official text of the formula was found.
* IBAN: ISO 13616 check by mod 97.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass
from typing import Final

import regex as re

from lexnlp.extract.pt.regions import normalize_region

# A number must not be a piece of a longer one: "1.529.982.247-25", "52998224725-1".
_START_PTN: Final = r"(?<![\w])(?<!\d[./-])"
_END_PTN: Final = r"(?!\w|[./-]\d)"

_CPF_RE = re.compile(rf"{_START_PTN}(?P<cpf>\d{{3}}\.?\d{{3}}\.?\d{{3}}[-/]?\d{{2}}){_END_PTN}")

# The letters form is only read with its punctuation or after the label: fourteen capitals and digits alone
# are too common in serial numbers.
_CNPJ_RE = re.compile(
    rf"{_START_PTN}(?P<cnpj>\d{{2}}\.?\d{{3}}\.?\d{{3}}\s?/?\s?\d{{4}}-?\d{{2}}"
    r"|[0-9A-Z]{2}\.[0-9A-Z]{3}\.[0-9A-Z]{3}/[0-9A-Z]{4}-\d{2}"
    rf"|(?<=CNPJ[^\w\n]{{0,3}}(?:n[ºo°.]{{0,2}} ?)?)[0-9A-Z]{{12}}\d{{2}}){_END_PTN}"
)

_UF_PTN: Final = r"AC|AL|AM|AP|BA|CE|DF|ES|GO|MA|MG|MS|MT|PA|PB|PE|PI|PR|RJ|RN|RO|RR|RS|SC|SE|SP|TO"
_OAB_RE = re.compile(
    r"(?<!\w)OAB"
    r"(?:\s*[/–-]\s*|\s+)"
    rf"(?P<uf>{_UF_PTN})"
    r"\s*(?:,?\s*sob\s+o\s+)?(?:nº|n\.?\s?[º°]?|no\.?)?\s*"
    # At least four digits, so "OAB/SP 1" is not a registration.
    r"(?P<number>\d{1,3}(?:\.\d{3})+|\d{4,7})"
    r"(?!\d)",
    re.IGNORECASE,
)
_COUNCIL_RE = re.compile(
    r"(?<!\w)(?P<council>CREA|CRM|CRMV|CRO|CRC|CAU|CRF|CRP|COREN|CRECI|CRN|CRQ|CRA|CREFITO)"
    rf"(?:\s*[/–-]\s*|\s+)(?P<uf>{_UF_PTN})\b"
    r"[\s,:]*(?:sob\s+o\s+)?(?:n(?:\.?\s?[ºo°]|\.|úmero)?)?\s*"
    r"(?P<number>\d{1,3}(?:\.\d{3})+(?:-\d)?|\d{4,10}(?:-\d)?|\d{2}[.-]\d{5,6}(?:-\d)?)"
    r"(?![\d/])"
)


@dataclass(slots=True, frozen=True)
class IdentifierMatch:
    """One identifier: ``value`` is its canonical form, ``surface`` the text at ``coords``."""

    kind: str  # one of the kinds in the module docstring
    value: str  # letters and digits only; "UF/number" for bar and council registrations
    surface: str
    coords: tuple[int, int]
    locale: str = "pt"

    def to_dictionary(self) -> dict:
        """Return the match as a dictionary with record_type, coords, text, value and locale."""
        return {
            "record_type": self.kind,
            "coords": self.coords,
            "text": self.surface,
            "value": self.value,
            "locale": self.locale,
        }


# ---------- validators ----------


def _digits(value: str) -> str:
    """Return the digits of ``value``."""
    return re.sub(r"\D", "", value)


def _alphanumerics(value: str) -> str:
    """Return the letters and digits of ``value``, letters in upper case."""
    return re.sub(r"[\W_]", "", value).upper()


def _mod11(values: Iterable[int], weights: Iterable[int]) -> int:
    """Return the usual modulus 11 check digit: 11 minus the remainder, 0 where that has two digits."""
    remainder = sum(value * weight for value, weight in zip(values, weights, strict=True)) % 11
    return 0 if remainder < 2 else 11 - remainder


def _cpf_is_valid(digits: str) -> bool:
    """Say whether the eleven digits are a CPF with right check digits. Repeated digits are not one."""
    if not re.fullmatch(r"[0-9]{11}", digits) or digits == digits[0] * 11:
        return False
    numbers = [int(c) for c in digits]
    return _mod11(numbers[:9], range(10, 1, -1)) == numbers[9] and _mod11(numbers[:10], range(11, 1, -1)) == numbers[10]


_CNPJ_WEIGHTS: Final = (6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2)


def _cnpj_is_valid(value: str) -> bool:
    """
    Say whether the fourteen characters are a CNPJ with right check digits.

    The first twelve may be capital letters (value: character code minus 48). Repeated digits are not one.
    """
    if not re.fullmatch(r"[0-9A-Z]{12}[0-9]{2}", value) or value == value[0] * 14:
        return False
    numbers = [ord(c) - 48 for c in value]
    return _mod11(numbers[:12], _CNPJ_WEIGHTS[1:]) == numbers[12] and _mod11(numbers[:13], _CNPJ_WEIGHTS) == numbers[13]


def _pis_is_valid(digits: str) -> bool:
    """Say whether the eleven digits are a PIS/PASEP/NIT with a right check digit."""
    if not re.fullmatch(r"[0-9]{11}", digits) or digits == digits[0] * 11:
        return False
    numbers = [int(c) for c in digits]
    return _mod11(numbers[:10], (3, 2, 9, 8, 7, 6, 5, 4, 3, 2)) == numbers[10]


def _nif_is_valid(digits: str) -> bool:
    """Say whether the nine digits are a Portuguese NIF or NIPC: known first digits, right check digit."""
    if not re.fullmatch(r"(?:[1235689][0-9]|45|7[0-9])[0-9]{7}", digits):
        return False
    numbers = [int(c) for c in digits]
    return _mod11(numbers[:8], range(9, 1, -1)) == numbers[8]


def _iban_is_valid(value: str) -> bool:
    """Say whether the letters and digits pass the IBAN check."""
    return int("".join(str(int(c, 36)) for c in value[4:] + value[:4])) % 97 == 1


# ---------- labelled numbers ----------

# What stands between a label and its number: "n.º", "sob o nº", ":", "(NIF)".
_NO_PTN: Final = (
    r"[\s,:]*(?:\((?:NIF|NIPC|NISS|RG)\)[\s,:]*)?(?:(?:sob|com|é)\s+)?(?:o\s+)?"
    r"(?:(?:n(?:\.?\s?[ºo°]s?|\.)|número|núm\.|registrad[oa]\s+sob\s+o\s+n[ºo°])\s?\.?)?[\s:]*"
)
_NIF_LABEL_PTN: Final = (
    r"(?:N\.?I\.?F\.?|N\.?I\.?P\.?C\.?|(?:contribuinte|NIF)(?:\s+fiscal)?|pessoa\s+colec?tiva|"
    r"identificação\s+(?:fiscal|de\s+pessoa\s+colec?tiva)|IVA|VAT)(?:\s*/\s*(?:NIPC|NIF))?"
)
_REFERENCE_PTN: Final = r"(?:[A-Z]{1,6}[-/ ]?)?\d{1,3}(?:\.\d{3})*\d{0,6}(?:[/.-][A-Z0-9]{1,12}){0,3}"
_YEAR_REFERENCE_PTN: Final = r"\d{1,3}(?:\.\d{3})*\d{0,4}/(?:19|20)\d{2}(?:[/-][A-Z]{2,12}\b)?"


def _labelled(label: str, number: str, end: str = _END_PTN) -> re.Pattern:
    return re.compile(rf"(?<!\w)(?:{label}){_NO_PTN}(?P<number>(?-i:{number})){end}", re.IGNORECASE)


@dataclass(slots=True, frozen=True)
class _Rule:
    kind: str
    pattern: re.Pattern
    canonical: Callable[[str], str] = _alphanumerics
    is_valid: Callable[[str], bool] = bool


def _squeeze(value: str) -> str:
    return re.sub(r"\s+", "", value)


_RULES: Final = (
    _Rule(
        "pis", _labelled(r"PIS(?:\s*/\s*PASEP)?|PASEP|NIT|NIS", r"\d{3}\.?\d{5}\.?\d{2}-?\d"), _digits, _pis_is_valid
    ),
    _Rule(
        "rg",
        _labelled(
            r"(?:(?:carteira|cédula|documento)\s+de\s+identidade(?:\s+civil)?(?:\s+R\.?G\.?)?|\bR\.?G\.?)",
            r"(?:[A-Z]{2}-?)?\d{1,2}\.?\d{3}\.?\d{3}(?:-?[\dXx])?",
        ),
    ),
    _Rule("nire", _labelled(r"N\.?I\.?R\.?E\.?", r"\d{2}[.\d]{7,12}(?:-?\d)?"), _digits),
    _Rule("ie", _labelled(r"inscrição\s+estadual|I\.E\.", r"\d{2,3}[.\d/-]{5,14}\d")),
    _Rule("im", _labelled(r"inscrição\s+municipal|I\.M\.|C\.?C\.?M\.?", r"\d[.\d/-]{4,14}\d")),
    _Rule(
        "niss",
        _labelled(r"NISS|(?:n\.?º\s+de\s+)?segurança\s+social", r"[12]\d{2}[ .]?\d{3}[ .]?\d{3}[ .]?\d{2}"),
        _digits,
    ),
    _Rule(
        "cc",
        _labelled(r"cartão\s+d[eo]\s+cidadão|C\.?C\.?", r"\d{8}(?:[ -]?\d(?:[ -]?[A-Z0-9]{2}\d)?)?"),
    ),
    _Rule("bi", _labelled(r"bilhete\s+de\s+identidade|B\.?I\.?", r"\d{7,8}(?:[ -]\d)?|\d{9}[A-Z]{2}\d{3}")),
    _Rule("passport", _labelled(r"passaporte", r"[A-Z]{1,2}\s?\d{6,7}")),
    _Rule("nuit", _labelled(r"NUIT", r"\d{3}[ .]?\d{3}[ .]?\d{3}"), _digits),
    _Rule(
        "register",
        _labelled(
            r"Conservatória\s+do\s+Regist[ro]o?\s+Comercial(?:\s+d[eoa]\s+[\p{L} ]{2,40}?)?,?\s+sob",
            r"\d{1,3}(?:[. ]?\d{3})*\d{0,3}(?:/\d{4,8})?",
        ),
        _squeeze,
    ),
    _Rule(
        "tender",
        _labelled(
            r"(?:pregão(?:\s+(?:eletr[ôo]nico|presencial))?|concorrência(?:\s+(?:pública|eletr[ôo]nica))?|"
            r"tomada\s+de\s+preços?|dispensa(?:\s+(?:de\s+licitação|eletr[ôo]nica))?|inexigibilidade(?:\s+de\s+licitação)?|"
            r"chama(?:mento|da)\s+públic[oa]|credenciamento|leilão(?:\s+eletr[ôo]nico)?|edital(?:\s+de\s+[\p{L} ]{3,30}?)?|"
            r"concurso(?:\s+público)?|ajuste\s+direto|consulta\s+prévia|licitação|acordo[ -]quadro)",
            _REFERENCE_PTN,
        ),
        _squeeze,
    ),
    _Rule(
        "process",
        _labelled(
            r"(?:processo|procedimento)(?:\s+(?:administrativo|licitatório|de\s+(?:compra|contratação|aquisição)|SEI))?",
            rf"\d{{5}}\.\d{{6}}/\d{{4}}-\d{{2}}|{_YEAR_REFERENCE_PTN}",
        ),
        _squeeze,
    ),
    _Rule(
        "contract",
        _labelled(
            r"(?:contrato(?:\s+administrativo|\s+de\s+[\p{L} ]{3,40}?)?|convênio|ata\s+de\s+registro\s+de\s+preços|"
            r"nota\s+de\s+(?:empenho|encomenda)|empenho)\s+(?=n|sob)",
            _REFERENCE_PTN,
        ),
        _squeeze,
    ),
)
# Tender numbers need "n.º" or a year: "o concurso 3" says nothing.
_NEEDS_NUMBER_SIGN: Final = frozenset({"tender"})

_NIF_RE: Final = _labelled(_NIF_LABEL_PTN, r"(?:PT[ ]?)?\d{3}[ .]?\d{3}[ .]?\d{3}")
_NIF_PREFIXED_RE: Final = re.compile(rf"{_START_PTN}(?P<number>PT[ ]?\d{{3}}[ .]?\d{{3}}[ .]?\d{{3}}){_END_PTN}")
_ANGOLA_NIF_RE: Final = _labelled(_NIF_LABEL_PTN, r"\d{10}|\d{9}[A-Z]{2}\d{3}")

#: IBAN lengths by country.
_IBAN_LENGTHS: Final = {
    "AO": 25, "AT": 20, "BE": 16, "BR": 29, "CH": 21, "CV": 25, "DE": 22, "ES": 24, "FR": 27, "GB": 22,
    "GW": 25, "IE": 22, "IT": 27, "LU": 20, "MZ": 25, "NL": 18, "PT": 25, "ST": 25, "TL": 23,
}  # fmt: skip
_IBAN_RE: Final = re.compile(
    rf"(?<!\w)(?P<number>(?:{'|'.join(_IBAN_LENGTHS)})\d{{2}}(?:[ .]?[0-9A-Z]){{12,30}}+)(?!\w)"
)


# ---------- public API ----------


def _match(kind: str, match: re.Match, group: str, value: str) -> IdentifierMatch:
    return IdentifierMatch(kind=kind, value=value, surface=match.group(group), coords=match.span(group))


def get_cpf_annotations(text: str) -> Generator[IdentifierMatch]:
    """Yield the CPF numbers with right check digits, with or without punctuation."""
    for match in _CPF_RE.finditer(text):
        digits = _digits(match.group("cpf"))
        if _cpf_is_valid(digits):
            yield _match("cpf", match, "cpf", digits)


def get_cnpj_annotations(text: str) -> Generator[IdentifierMatch]:
    """Yield the CNPJ numbers with right check digits, digits only or with letters (since July 2026)."""
    for match in _CNPJ_RE.finditer(text):
        value = _alphanumerics(match.group("cnpj"))
        if _cnpj_is_valid(value):
            yield _match("cnpj", match, "cnpj", value)


def get_oab_annotations(text: str) -> Generator[IdentifierMatch]:
    """
    Yield the bar registrations ("OAB/SP 123.456"), value "SP/123456".

    The bar publishes no check digit. The span includes the label, unlike that of the other kinds.
    """
    for match in _OAB_RE.finditer(text):
        yield IdentifierMatch(
            kind="oab",
            value=f"{match.group('uf').upper()}/{_digits(match.group('number'))}",
            surface=match.group(0),
            coords=match.span(),
        )


def get_nif_annotations(text: str, *, region: str | None = None) -> Generator[IdentifierMatch]:
    """
    Yield Portuguese taxpayer numbers with a right check digit, after a label or with the prefix "PT".

    kind is "nipc" for legal persons (first digit 5, 6, 7 or 9) and "nif" for people. ``region="AO"`` reads the
    Angolan numbers instead (ten characters for companies, fourteen for people), which have no check.
    """
    if region and normalize_region(region) == "AO":
        for match in _ANGOLA_NIF_RE.finditer(text):
            yield _match("nif", match, "number", match.group("number"))
        return
    for pattern in (_NIF_RE, _NIF_PREFIXED_RE):
        for match in pattern.finditer(text):
            digits = _digits(match.group("number"))
            if _nif_is_valid(digits) and not (pattern is _NIF_PREFIXED_RE and _NIF_RE.match(text, match.start())):
                yield _match("nipc" if digits[0] in "5679" else "nif", match, "number", digits)


def get_iban_annotations(text: str) -> Generator[IdentifierMatch]:
    """Yield the IBANs that have their country's length and pass the check."""
    for match in _IBAN_RE.finditer(text):
        start = match.start()
        wanted = _IBAN_LENGTHS[match.group()[:2]]
        # The pattern may have run into the next word; the country says where the number ends.
        end, count = start, 0
        while end < match.end() and count < wanted:
            count += text[end].isalnum()
            end += 1
        value = _alphanumerics(text[start:end])
        if count == wanted and not text[end : end + 1].isalnum() and _iban_is_valid(value):
            yield IdentifierMatch(kind="iban", value=value, surface=text[start:end], coords=(start, end))


def _get_council_annotations(text: str) -> Generator[IdentifierMatch]:
    for match in _COUNCIL_RE.finditer(text):
        value = f"{match.group('uf')}/{_digits(match.group('number'))}"
        yield _match(match.group("council").lower(), match, "number", value)


def _get_labelled_annotations(text: str) -> Generator[IdentifierMatch]:
    for rule in _RULES:
        for match in rule.pattern.finditer(text):
            number = match.group("number")
            if rule.kind in _NEEDS_NUMBER_SIGN and "/" not in number:
                between = text[match.start() : match.start("number")]
                if not re.search(r"n\.?\s?[ºo°]|n\.|número", between, re.IGNORECASE):
                    continue
            value = rule.canonical(number)
            if rule.is_valid(value):
                yield _match(rule.kind, match, "number", value)


def get_identifier_annotations(text: str, *, region: str | None = None) -> Generator[IdentifierMatch]:
    """
    Yield every kind of identifier in text order, without overlaps.

    ``region`` (ISO country code, None = Brazil) matters only for Angola, whose NIF looks different: the
    label, not the region, says which country's number follows.
    """
    checked = [
        *get_cpf_annotations(text),
        *get_cnpj_annotations(text),
        *get_nif_annotations(text, region=region),
        *get_iban_annotations(text),
        *get_oab_annotations(text),
        *_get_council_annotations(text),
    ]
    found = [(match.coords[0], 0, -match.coords[1], match) for match in checked]
    found += [(match.coords[0], 1, -match.coords[1], match) for match in _get_labelled_annotations(text)]
    end_of_previous = 0
    for start, _, _, match in sorted(found, key=lambda item: item[:3]):
        if start >= end_of_previous:
            yield match
            end_of_previous = match.coords[1]


def get_identifier_annotation_list(text: str, *, region: str | None = None) -> list[IdentifierMatch]:
    """Return what :func:`get_identifier_annotations` yields as a list."""
    return list(get_identifier_annotations(text, region=region))


def get_identifiers(text: str, *, region: str | None = None) -> Generator[dict]:
    """Yield the identifiers as dictionaries; see :func:`get_identifier_annotations`."""
    for match in get_identifier_annotations(text, region=region):
        yield match.to_dictionary()


def get_identifier_list(text: str, *, region: str | None = None) -> list[dict]:
    """Return what :func:`get_identifiers` yields as a list."""
    return list(get_identifiers(text, region=region))


__all__ = [
    "IdentifierMatch",
    "get_cnpj_annotations",
    "get_cpf_annotations",
    "get_iban_annotations",
    "get_identifier_annotation_list",
    "get_identifier_annotations",
    "get_identifier_list",
    "get_identifiers",
    "get_nif_annotations",
    "get_oab_annotations",
]
