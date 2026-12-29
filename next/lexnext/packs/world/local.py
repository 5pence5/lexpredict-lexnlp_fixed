# ruff: noqa: E501
"""Finds laws in Czech, Slovak, Brazilian, Latin American and Canadian French texts.

Each pattern begins with words of one language, so a text in another language costs little.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Final

from lexnext.scanning import Scanner

from .laws import Law

__all__ = ["find_local_laws"]

_NUM: Final = r"[0-9]{1,4}(?:[A-Za-z]{1,2}(?![A-Za-z]))?"

# -- Czech and Slovak --------------------------------------------------------------------------------

_CZECH = Scanner(
    r"(?<!\w)(?P<title>(?i:z\u00e1kon(?:a|u|em|om|e|n\u00edk(?:u|em)?)?|vyhl\u00e1\u0161k(?:a|y|ou|e|u)|na\u0159\u00edzen\u00ed(?:m)?\s{1,2}vl\u00e1dy|nariaden(?:ie|ia|\u00edm)\s{1,2}vl\u00e1dy))"
    r"\s{1,2}(?:\u010d|c)\.\s{0,2}(?P<number>[0-9]{1,4}/(?:19|20)[0-9]{2})(?:\s{0,2}(?P<coll>Sb|Zb|Z\.\s?z)\.)?"
    r"(?P<name>,?\s{1,2}(?:o\s{1,2}[^\W\d_][^,.;:()\n]{2,80}|[Oo]b\u010dansk[\u00fdy]\s{1,2}z\u00e1kon+\u00edk|[Oo]bchodn[\u00fd\u00ed]\s{1,2}z\u00e1kon+\u00edk|[Zz]\u00e1kon+\u00edk\s{1,2}pr\u00e1ce))?"
)
_CZECH_BEFORE = re.compile(
    rf"(?P<unit>\u00a7{{1,2}}|(?i:paragraf(?:u|em)?)|\u010dl\.|\u010dl\u00e1nk(?:u|em))\s{{0,2}}(?P<number>{_NUM})(?:\s{{1,2}}(?:odst\.|ods\.)\s{{0,2}}(?P<part>[0-9]{{1,2}}))?(?:\s{{1,2}}(?:p\u00edsm\.|p\u00edsm)\s{{0,2}}(?P<letter>[a-z])\)?)?\s{{1,2}}$"
)

# -- Brazil --------------------------------------------------------------------------------------------

_BR_NUMBER = r"[0-9]{1,3}(?:\.[0-9]{3}){0,2}(?:-[0-9A-Z])?|[0-9]{4,6}"
_MES = r"(?:janeiro|fevereiro|mar\u00e7o|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro)"
_BRAZIL = Scanner(
    r"(?<!\w)(?P<kind>(?:Lei|LEI)(?:\s{1,2}(?:Complementar|Federal|Estadual|Municipal|Distrital|Org\u00e2nica|COMPLEMENTAR|FEDERAL|ESTADUAL|MUNICIPAL))?|(?:Decreto|DECRETO)(?:-(?:Lei|LEI))?(?:\s{1,2}(?:Federal|Estadual|Municipal|Legislativo))?"
    r"|Medida\s{1,2}Provis\u00f3ria|Emenda\s{1,2}Constitucional|Instru\u00e7\u00e3o\s{1,2}Normativa|Resolu\u00e7\u00e3o|Delibera\u00e7\u00e3o|Portaria|Circular|Ato\s{1,2}Normativo)"
    r"(?P<body>(?:\s{1,2}(?:[A-Z\u00c0-\u00dd]{2,10}(?:/[A-Z]{2,10})?|Conjunta|Normativa|Interministerial|da\s{1,2}[A-Z]{3,10})){0,3})"
    rf",?\s{{1,2}}(?:n(?:\.?\s?[\u00ba\u00b0o]|\.)?\.?\s{{0,2}}|N[\u00ba\u00b0O]\.?\s{{0,2}})?(?P<number>{_BR_NUMBER})(?P<year>\s?/\s?(?:(?:19|20)[0-9]{{2}}|[0-9]{{2}}))?(?![0-9])"
    rf"(?P<date>,?\s{{1,2}}de\s{{1,2}}(?P<day>[0-9]{{1,2}})(?:[\u00ba\u00b0o])?\s{{1,2}}de\s{{1,2}}(?P<month>{_MES})\s{{1,2}}de\s{{1,2}}(?P<dyear>(?:19|20)[0-9]{{2}}))?"
)
_BR_NAMES: Final = {
    "Consolida\u00e7\u00e3o das Leis do Trabalho": "Consolida\u00e7\u00e3o das Leis do Trabalho",
    "CLT": "Consolida\u00e7\u00e3o das Leis do Trabalho",
    "C\u00f3digo Civil Brasileiro": "C\u00f3digo Civil",
    "C\u00f3digo Civil": "C\u00f3digo Civil",
    "C\u00f3digo de Processo Civil": "C\u00f3digo de Processo Civil",
    "CPC": "C\u00f3digo de Processo Civil",
    "C\u00f3digo Penal": "C\u00f3digo Penal",
    "C\u00f3digo de Defesa do Consumidor": "C\u00f3digo de Defesa do Consumidor",
    "CDC": "C\u00f3digo de Defesa do Consumidor",
    "C\u00f3digo Tribut\u00e1rio Nacional": "C\u00f3digo Tribut\u00e1rio Nacional",
    "Lei Geral de Prote\u00e7\u00e3o de Dados Pessoais": "Lei Geral de Prote\u00e7\u00e3o de Dados",
    "Lei Geral de Prote\u00e7\u00e3o de Dados": "Lei Geral de Prote\u00e7\u00e3o de Dados",
    "LGPD": "Lei Geral de Prote\u00e7\u00e3o de Dados",
    "Lei das Sociedades por A\u00e7\u00f5es": "Lei das Sociedades por A\u00e7\u00f5es",
    "Lei das S.A.": "Lei das Sociedades por A\u00e7\u00f5es",
    "Lei do Inquilinato": "Lei do Inquilinato",
    "Lei de Licita\u00e7\u00f5es": "Lei de Licita\u00e7\u00f5es",
    "Lei de Arbitragem": "Lei de Arbitragem",
    "Lei Anticorrup\u00e7\u00e3o": "Lei Anticorrup\u00e7\u00e3o",
    "Marco Civil da Internet": "Marco Civil da Internet",
}  # fmt: skip
_BR_NAMED = Scanner(
    r"(?<![\w/])(?:(?P<name>"
    + "|".join(
        re.escape(n).replace(r"\ ", r"\s{1,2}") for n in sorted(_BR_NAMES, key=len, reverse=True)
    )
    + r")(?![\w/-])|(?P<constitution>Constitui\u00e7\u00e3o\s{1,2}(?:da\s{1,2}Rep\u00fablica\s{1,2}Federativa\s{1,2}do\s{1,2}Brasil|Federal|da\s{1,2}Rep\u00fablica|Estadual)(?:\s{1,2}(?:de|/)\s{0,2}(?P<cyear>19[0-9]{2}|88))?))"
)
_BR_SIGNS = re.compile(r"R\$|\bCNPJ\b|\bCPF\b|\bBrasil\b|\bbrasileir[oa]s?\b|\bCLT\b|\bCEP\b")
_BR_LEAST = 2
_ARTICLES = (
    r"(?:(?i:artigos?|arts?\.?)\s{0,2})"
    r"(?P<items>[0-9]{1,4}(?:\.[0-9]{3})?(?:-[A-Z])?\s?[\u00ba\u00b0o]?(?:(?:\s{0,2},\s{0,2}(?:e\s{1,2})?|\s{1,2}(?:e|a|ao|ou)\s{1,2})[0-9]{1,4}(?:\.[0-9]{3})?(?:-[A-Z])?\s?[\u00ba\u00b0]?){0,12})"
    r"(?P<inner>(?:\s{0,2},?\s{1,2}(?:e\s{1,2})?(?:(?i:par\u00e1grafo)\s{1,2}(?:\u00fanico|[0-9]{1,2}[\u00ba\u00b0]?)|\u00a7{1,2}\s?[0-9]{1,2}\s?[\u00ba\u00b0]?|(?i:incisos?|inc\.)\s{1,2}[IVXLC]{1,7}|[IVXLC]{1,7}(?=\s?,)|(?i:al\u00edneas?|al\.)\s{1,2}[\"\u201c\u2018']?[a-z][\"\u201d\u2019')]?|(?i:caput))){0,5})"
    r"\s{0,2},?\s{1,2}(?:d[aeo]s?|do\s{1,2}(?:atual|novo)|ambos\s{1,2}d[ao])\s{1,2}$"
)
_BR_BEFORE = re.compile(_ARTICLES)
_BR_ITEM = re.compile(r"[0-9]{1,4}(?:\.[0-9]{3})?(?:-[A-Z])?")
_BR_INNER = re.compile(
    r"(?i:par\u00e1grafo)\s{1,2}(?P<named>\u00fanico|[0-9]{1,2})|\u00a7{1,2}\s?(?P<paragraph>[0-9]{1,2})|(?P<roman>(?<![A-Z])[IVXLC]{1,7}(?![A-Za-z]))|(?i:al\u00edneas?|al\.)\s{1,2}[\"\u201c\u2018']?(?P<letter>[a-z])"
)
_PARENTHESIS = re.compile(r"\s{0,2}\((?=(?:Lei|Decreto|LEI|DECRETO)\b)")

# -- Quebec and Canada, in French -------------------------------------------------------------------------

_QUEBEC = Scanner(
    r"(?<!\w)(?P<title>Loi\s{1,2}(?:sur|concernant|visant|relative|r\u00e9gissant|de|d['\u2019]|constituant|instituant|favorisant|assurant)[^.;:()\n]{3,110}?|Code\s{1,2}(?:civil|de|des|du|municipal)[^.;:()\n]{0,60}?|Charte\s{1,2}[^.;:()\n]{3,60}?)"
    r"\s{0,2}[,(]\s{0,2}(?P<volume>RLRQ|CQLR|L\.?R\.?Q\.?|L\.?R\.?C\.?|L\.?Q\.?|L\.?C\.?|L\.?R\.?O\.?|L\.?O\.?)(?:\s{0,2},?\s{0,2}\(?(?P<year>(?:19|20)[0-9]{2})\)?)?\s{0,2},\s{0,2}(?:c|ch|chap)\.?\s{0,2}(?P<chapter>[A-Z]{1,5}-[0-9]{1,3}(?:\.[0-9]{1,3}){0,3}|[0-9]{1,4})(?![0-9])\)?"
)
_QC_BEFORE = re.compile(
    r"(?i:articles?|art\.)\s{0,2}(?P<number>[0-9]{1,4}(?:\.[0-9]{1,3}){0,2})\s{1,2}(?:de\s{1,2}la|du|de\s{1,2}l['\u2019])\s{0,2}$"
)

# -- Sweden ----------------------------------------------------------------------------------------------

_SWEDISH = Scanner(
    r"(?<!\w)(?:(?P<title>(?:[a-z\u00e5\u00e4\u00f6]{0,40}(?:lag(?:en)?|f\u00f6rordning(?:en)?|balk(?:en)?)))\s{1,2}\((?P<number>(?:17|18|19|20)[0-9]{2}:[0-9]{1,4})\)(?P<name>\s{1,2}om\s{1,2}(?:[a-z\u00e5\u00e4\u00f6]{2,40}(?:\s{1,2}(?:och|av|i|f\u00f6r|vid)\s{1,2}(?![a-z\u00e5\u00e4\u00f6]{2,30}(?:balken|lagen)\b)[a-z\u00e5\u00e4\u00f6]{2,40}){0,3}))?"
    r"|(?P<balk>(?:jorda|brotts|milj\u00f6|handels|k\u00f6p|skadest\u00e5nds|f\u00f6r\u00e4ldra|\u00e4rvda|r\u00e4tteg\u00e5ngs|utl\u00e4nnings)(?:balken|lagen)))(?!\w)"
    r"(?:\s{1,2}(?P<chapter>[0-9]{1,2})\s{0,2}kap\.)?(?:\s{1,2}(?P<section>[0-9]{1,3}(?:\s?[a-z])?)\s{0,2}\u00a7)?"
)
_SWEDISH_BEFORE = re.compile(
    r"(?:(?P<chapter>[0-9]{1,2})\s{0,2}kap\.\s{0,2})?(?P<section>[0-9]{1,3}(?:\s?[a-z])?)\s{0,2}\u00a7\s{1,2}(?:i\s{1,2})?$"
)

# -- constitutions of Latin America, in Spanish -----------------------------------------------------------

_SPANISH = Scanner(
    r"Constituci\u00f3n\s{1,2}(?:Pol\u00edtica|Nacional|Federal|de\s{1,2}la\s{1,2}(?:Rep\u00fablica|Naci\u00f3n))(?:\s{1,2}(?:de\s{1,2}los\s{1,2}Estados\s{1,2}Unidos\s{1,2}Mexicanos|de\s{1,2}la\s{1,2}Rep\u00fablica(?:\s{1,2}(?:de|del)\s{1,2}[A-Z][a-z\u00e1-\u00fa]+)?|del?\s{1,2}[A-Z][a-z\u00e1-\u00fa]+))?"
)
_ES_BEFORE = re.compile(
    r"(?i:art\u00edculos?|arts?\.)\s{1,2}(?P<items>[0-9]{1,3}(?:\s?[\u00ba\u00b0])?(?:[^.;:()\n]{0,90}?)),?\s{1,2}de\s{1,2}(?:la|nuestra)\s{1,2}$"
)
_ES_ITEM = re.compile(
    r"(?:^|(?:,|\by|\be)\s{1,2}(?:y\s{1,2})?)(?P<article>[0-9]{1,3})\s?[\u00ba\u00b0]?(?P<inner>(?:,?\s{1,2}(?:fracci\u00f3n|apartado|p\u00e1rrafo|inciso)\s{1,2}(?:[IVXLC]{1,7}|[A-Za-z]\b\)?|[a-z]{4,10}|[0-9]{1,2})){0,3})"
)
_ES_STEP = re.compile(r"(?P<unit>fracci\u00f3n|apartado|p\u00e1rrafo|inciso)\s{1,2}(?P<value>\w+)")
_ES_UNITS: Final = {
    "fracci\u00f3n": "number",
    "apartado": "part",
    "p\u00e1rrafo": "paragraph",
    "inciso": "letter",
}

_REACH = 160


def _spanish(text: str, region: str) -> Iterator[Law]:
    for m in _SPANISH.finditer(text):
        land = "mx" if "Mexicanos" in m[0] else region
        if not land or land == "es":
            continue
        title = " ".join(m[0].split())
        before = None
        window = max(0, m.start() - 130)
        for lead in re.finditer(r"(?<!\w)(?i:art\u00edculos?|arts?\.)\s", text[window : m.start()]):
            before = _ES_BEFORE.fullmatch(text, window + lead.start(), m.start()) or before
        items = list(_ES_ITEM.finditer(before["items"])) if before else []
        if before is None or not items:
            yield Law(m.start(), m.end(), title, land, "constitution", score=0.85)
            continue
        base = before.start("items")
        for number, item in enumerate(items):
            steps = tuple(
                (_ES_UNITS[s["unit"]], s["value"]) for s in _ES_STEP.finditer(item["inner"])
            )
            yield Law(
                base + item.start("article") if number else before.start(),
                m.end() if number == len(items) - 1 else base + item.end(),
                title, land, "constitution", pinpoint=(("article", item["article"]), *steps), score=0.85,
            )  # fmt: skip


def _swedish(text: str) -> Iterator[Law]:
    for m in _SWEDISH.finditer(text):
        title = " ".join((m["balk"] or m["title"] + (m["name"] or "")).split())
        law = Law(m.start(), m.end(), title, "se", "number" if m["number"] else "name", score=0.85)
        if m["number"]:
            law.fields["number"], law.year = m["number"], m["number"][:4]
        place = m if m["section"] or m["chapter"] else None
        if place is None:
            place = _SWEDISH_BEFORE.search(text, max(0, m.start() - 30), m.start())
            law.start = place.start() if place else law.start
        if place:
            law.pinpoint = tuple(
                (unit, "".join(place[unit].split()))
                for unit in ("chapter", "section")
                if place[unit]
            )
        yield law


def _czech(text: str, region: str) -> Iterator[Law]:
    for m in _CZECH.finditer(text):
        if not m["coll"] and not m["title"].lower().startswith("z\u00e1kon"):
            continue
        slovak = m["coll"] in ("Zb", "Z. z", "Z.z") or region == "sk" or "\u010dl\u00e1nkom" in text
        law = Law(m.start(), m.end(), "", "sk" if slovak else "cz", "number", score=0.9)
        kind = next(
            name
            for name in ("z\u00e1kon", "vyhl\u00e1\u0161ka", "na")
            if m["title"].lower().startswith(name[:6])
        )
        kind = " ".join(m["title"].lower().split()) if kind == "na" else kind
        law.title = f"{kind} \u010d. {m['number']}" + (f" {m['coll']}." if m["coll"] else "")
        law.fields["number"] = m["number"]
        law.year = m["number"][-4:]
        if before := _CZECH_BEFORE.search(text, max(0, m.start() - 60), m.start()):
            unit = "section" if before["unit"][0] in "\u00a7pP" else "article"
            law.start = before.start()
            law.pinpoint = ((unit, before["number"]),)
            if before["part"]:
                law.pinpoint += (("subsection", before["part"]),)
            if before["letter"]:
                law.pinpoint += (("letter", before["letter"]),)
        yield law


def _brazil(text: str) -> Iterator[Law]:
    found: list[Law] = []
    for m in _BRAZIL.finditer(text):
        kind, year = " ".join(m["kind"].split()), None
        own = kind.split()[0].lower()
        if m["year"]:
            year = m["year"].strip(" /")
            year = year if len(year) == 4 else ("19" if int(year) > 40 else "20") + year
        if own in (
            "circular",
            "portaria",
            "resolu\u00e7\u00e3o",
            "delibera\u00e7\u00e3o",
            "ato",
        ) and not (year or m["date"]):
            continue
        law = Law(m.start(), m.end(), "", "br", "number", score=0.9)
        law.fields["number"] = m["number"] + (f"/{year}" if year else "")
        law.title = (
            " ".join(f"{kind}{m['body'] or ''}".split()) + f" n\u00ba {law.fields['number']}"
        )
        if m["date"]:
            month = _MONTHS.index(m["month"]) + 1
            law.date, year = f"{m['dyear']}-{month:02}-{int(m['day']):02}", m["dyear"]
        law.year = year
        found.append(law)
    numbered = {law.start: law for law in found}
    for m in _BR_NAMED.finditer(text):
        if m["constitution"]:
            year = m["cyear"] and ("1988" if m["cyear"] == "88" else m["cyear"])
            law = Law(
                m.start(),
                m.end(),
                "Constitui\u00e7\u00e3o Federal",
                "br",
                "constitution",
                year=year,
                score=0.9,
            )
            if "Estadual" in m[0]:
                law.title = "Constitui\u00e7\u00e3o Estadual"
        else:
            law = Law(
                m.start(), m.end(), _BR_NAMES[" ".join(m["name"].split())], "br", "name", score=0.85
            )
            opened = _PARENTHESIS.match(text, m.end())
            if opened and (inside := numbered.get(opened.end())):
                law.end = text.find(")", inside.end) + 1 or inside.end
                if law.end - inside.end > 60:
                    law.end = inside.end
                law.fields, law.year, law.date = dict(inside.fields), inside.year, inside.date
        found.append(law)
    found.sort(key=lambda x: (x.start, -x.end))
    last = 0
    for law in found:
        if law.start < last:
            continue
        yield from _brazil_articles(text, law, last)
        last = law.end


_MONTHS = [
    "janeiro",
    "fevereiro",
    "março",
    "abril",
    "maio",
    "junho",
    "julho",
    "agosto",
    "setembro",
    "outubro",
    "novembro",
    "dezembro",
]


def _brazil_articles(text: str, law: Law, stop: int) -> Iterator[Law]:
    window = max(stop, law.start - _REACH)
    before = None
    if text[max(0, law.start - 4) : law.start].strip().lower() in {"da", "de", "do", "das", "dos"}:
        for lead in re.finditer(
            r"(?<!\w)(?i:artigos?|arts?\.?)\s{0,2}(?=[0-9])", text[window : law.start]
        ):
            if before := _BR_BEFORE.fullmatch(text, window + lead.start(), law.start):
                break
    if before is None:
        yield law
        return
    items = list(_BR_ITEM.finditer(text, *before.span("items")))
    for number, item in enumerate(items):
        last = number == len(items) - 1
        path = [("article", item[0])]
        if last:
            for step in _BR_INNER.finditer(before["inner"]):
                unit = {
                    "named": "paragraph",
                    "paragraph": "paragraph",
                    "roman": "number",
                    "letter": "letter",
                }[step.lastgroup or ""]
                path.append((unit, step[step.lastgroup or 0]))
        yield Law(
            item.start() if number else before.start(),
            law.end if last else item.end(),
            law.title, law.jurisdiction, law.rule,
            year=law.year, date=law.date, fields=dict(law.fields), pinpoint=tuple(path), score=law.score,
        )  # fmt: skip


def _quebec(text: str) -> Iterator[Law]:
    for m in _QUEBEC.finditer(text):
        volume = m["volume"].replace(".", "")
        land = {
            "RLRQ": "ca-qc",
            "CQLR": "ca-qc",
            "LRQ": "ca-qc",
            "LQ": "ca-qc",
            "LRO": "ca-on",
            "LO": "ca-on",
        }.get(volume, "ca")
        law = Law(
            m.start(),
            m.end(),
            " ".join(m["title"].split()),
            land,
            "volume",
            year=m["year"],
            score=0.9,
        )
        law.fields |= {
            "volume": volume + (f" {m['year']}" if m["year"] else ""),
            "chapter": m["chapter"],
        }
        if m[0].endswith(")") and "(" not in m[0]:
            law.end -= 1
        if before := _QC_BEFORE.search(text, max(0, m.start() - 40), m.start()):
            law.start, law.pinpoint = before.start(), (("article", before["number"]),)
        yield law


def find_local_laws(text: str, locale: str = "") -> list[Law]:
    """List the laws in the languages that this module reads."""
    parts = locale.lower().replace("_", "-").split("-")
    language, region = parts[0], next((p for p in parts[1:] if len(p) == 2), "")
    found: list[Law] = []
    if language == "sv":
        found += _swedish(text)
    if language not in ("en", "pt"):
        found += _czech(text, region)
    if language in ("fr", "en"):
        found += _quebec(text)
    if language == "es":
        found += _spanish(text, region)
    if language == "pt" and region in ("", "br"):
        signs = len({m[0] for m in _BR_SIGNS.finditer(text)})
        if region or signs >= _BR_LEAST:
            found += _brazil(text)
    found.sort(key=lambda x: (x.start, -x.end))
    for law in found:
        law.source = law.start
    return found
