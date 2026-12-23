# ruff: noqa: D103, E501, RUF001
"""Rebuild ``data/laws/pt.tsv`` from the official journal of Portugal.

    python -I tools/build_pt.py [folder for downloads]

The source is the public search of https://diariodarepublica.pt, which answers any visitor.
It takes about 330 small requests. The list holds acts of which the journal keeps a consolidated
version, and the acts in ``EXTRA``. ``SOURCES-pt.md`` gives the terms.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import time
import unicodedata
import urllib.request
from collections import Counter
from collections.abc import Iterator
from html import unescape
from pathlib import Path
from typing import Any, Final

SITE: Final = "https://diariodarepublica.pt/dr/"
SEARCH: Final = SITE + "screenservices/dr/Pesquisas/PesquisaResultado/DataActionGetPesquisas"
TOKEN: Final = (
    "T6C+9iB49TLra4jEsMeSckDMNhQ="  # the value that the site's own script gives every visitor
)
API: Final = "PRsQKjEXDVBC3ZSqkS8k6A"
OUT: Final = Path(__file__).resolve().parents[1] / "data" / "laws" / "pt.tsv"
PAGE: Final = 25
RANKS: Final = {
    "Lei": ("lei", "lei"),
    "Decreto-Lei": ("dl", "dec-lei"),
    "Lei Orgânica": ("lei-organica", "leiorg"),
    "Lei Constitucional": ("lei-constitucional", ""),
    "Decreto": ("decreto", "dec"),
    "Decreto Regulamentar": ("decreto-regulamentar", "decregul"),
    "Decreto Legislativo Regional": ("decreto-regional", "declegreg"),
    "Decreto Regional": ("decreto-regional", ""),
    "Decreto Regulamentar Regional": ("decreto-regulamentar-regional", "decregulreg"),
}
# Acts that pt.toml names. Each is looked up by number, since not all of them have a consolidated version.
EXTRA: Final = {
    "Decreto-Lei": """
    110/2018 114/94 131/95 132/93 15/93 18/2008 207/95 215/89 224-A/96 224/84 262/86 287/2003 291/2007 298/92
    314/78 321-B/90 330/90 34/2008 36/2003 38382 394-B/84 398/98 4/2015 400/82 403/86 433/82 433/99 44129
    442-A/88 442-B/88 442/91 446/85 47344 48/95 480/99 486/99 49408 498/72 53/2004 555/99 63/85 64-A/89
    72/2008 73/2010 78/87
    """,
    "Lei": """
    100/2003 110/2009 115/2009 119/2015 13/2002 13/91 141/2015 145/2015 147/99 15/2001 15/2002 150/99 16/2022
    166/99 168/99 19/2012 21/85 24/96 28/82 3/99 34/2004 35/2014 37/81 39/80 4/2007 41/2013 58/2005 6/2006
    62/2013 63/2011 67/2007 67/98 68/2019 7/2009 75/2013 78/2001 95/2019 98/2009 98/97 99/2003
    """,
}
ELI_SINCE: Final = 1991  # older acts have no ELI in the journal
# The start of a title that people use as a name, rather than a summary of what the act does.
NAME: Final = re.compile(
    r"(?:Código|Lei|Regime|Estatuto|Regulamento Geral|Novo [Rr]egime|Bases|Regimento) (?:[a-zà-ÿA-Z]+ ){0,20}[\wà-ÿ-]+"
)
NOT_NAME: Final = re.compile(
    r"(?i)altera|revoga|transp|proced|extin|aprova|orçamento|excecional|transitóri|\d|[;:.]"
)
ACRONYM: Final = re.compile(r"\s[-–]\s?([A-Z]{2,9})$")
OLD_NEW: Final = (
    ("acç", "aç"),
    ("ecç", "eç"),
    ("opç", "oç"),
    ("epç", "eç"),
    ("activ", "ativ"),
    ("actua", "atua"),
    ("electr", "eletr"),
    ("colectiv", "coletiv"),
    ("direct", "diret"),
    ("project", "projet"),
    ("sector", "setor"),
    ("objecto", "objeto"),
    ("respectiv", "respetiv"),
    ("arquitect", "arquitet"),
    ("actos", "atos"),
    ("acto ", "ato "),
)


# The journal gives these to the land register and to an act that approves two codes; lawyers use them otherwise.
NOT_ACRONYM: Final = ("CRP", "CIMT")


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    store = folder / "acts.json"
    if not store.is_file():
        store.write_text(json.dumps(list(download()), ensure_ascii=False), encoding="utf-8")
    acts = json.loads(store.read_text(encoding="utf-8"))
    rows = {row[0]: row for act in acts if (row := make_row(act))}
    count = Counter(name.casefold() for row in rows.values() for name in set(row[2] + row[3]))
    lines = ["id\ttitle\tnames\tambiguous\turl\tdate\teli"]
    for key in sorted(
        rows, key=lambda k: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", k)]
    ):
        work, title, names, acronyms, url, date, eli = rows[key]
        unique = [
            "|".join(n for n in dict.fromkeys(group) if count[n.casefold()] == 1)
            for group in (names, acronyms)
        ]
        lines.append("\t".join([work, title, *unique, url, date, eli]))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(len(rows), "acts,", sum(bool(x.split("\t")[2]) for x in lines[1:]), "with a name")


def download() -> Iterator[dict[str, Any]]:
    """Yield every act that the journal has consolidated, then the extra ones."""
    with urllib.request.urlopen(SITE + "moduleservices/moduleinfo?1", timeout=60) as answer:
        version = json.load(answer)["manifest"]["versionToken"]
    start, total = 0, 1
    while start < total:
        found = search(version, "lei", start, consolidated=True)
        total = found["total"]["value"]
        for hit in found["hits"]:
            yield slim(hit["_source"])
        start += PAGE
    for rank, number in (
        (rank, number) for rank, numbers in EXTRA.items() for number in numbers.split()
    ):
        for hit in search(version, f"{rank} {number}", 0, consolidated=False)["hits"]:
            act = hit["_source"]
            if act.get("tipo") == rank and act.get("numero", "").replace(" ", "") == number:
                yield slim(act)


def search(version: str, text: str, start: int, *, consolidated: bool) -> dict[str, Any]:
    query = {
        "IsPesquisaSimples": True,
        "FiltrosDePesquisa": {"texto": text, "IsLegConsolidadaSelected": consolidated},
        "Pesquisa": {"List": [text]},
        "PesquisaSimplesFiltro": text,
        "TipoOrdenacaoId": 9,
        "StartIndex": start,
    }
    body = {
        "versionInfo": {"moduleVersion": version, "apiVersion": API},
        "viewName": "Pesquisas.PesquisaResultado",
        "screenData": {"variables": query},
        "clientVariables": {},
    }
    headers = {
        "Content-Type": "application/json; charset=UTF-8",
        "X-CSRFToken": TOKEN,
        "User-Agent": "Mozilla/5.0",
    }
    request = urllib.request.Request(SEARCH, json.dumps(body).encode(), headers)
    for attempt in range(4):
        time.sleep(0.2 + 3 * attempt)
        try:
            with urllib.request.urlopen(request, timeout=90) as answer:
                hits: dict[str, Any] = json.loads(json.load(answer)["data"]["Resultado"])["hits"]
                return hits
        except (OSError, KeyError, ValueError) as error:
            print(start, text, error, file=sys.stderr)
    raise SystemExit("The journal does not answer.")


def slim(act: dict[str, Any]) -> dict[str, Any]:
    keys = ("tipo", "numero", "ano", "dataPublicacao", "dbId", "designacao", "sumario")
    return {k: act.get(k) for k in keys}


def make_row(act: dict[str, Any]) -> tuple[str, str, list[str], list[str], str, str, str] | None:
    """Turn one search result into a line of the table."""
    rank, number = RANKS.get(act["tipo"] or ""), re.sub(r"[ .]", "", act["numero"] or "")
    parts = re.fullmatch(r"(\d{1,5}(?:-[A-Z]{1,2})?)(?:/\d{2,4}(?:/([AM]))?)?", number)
    if rank is None or parts is None:
        return None
    year, date = act["ano"], act["dataPublicacao"]
    work = (
        f"ptleg:{rank[0]}/{parts[1]}"
        + (f"/{year}" if "/" in number else "")
        + (f"/{parts[2]}" if parts[2] else "")
    )
    title = clean(act["designacao"] or act["sumario"] or "")
    names, acronyms = [], []
    if match := ACRONYM.search(title):
        acronyms = [] if match[1] in NOT_ACRONYM else [match[1]]
        title = title[: match.start()].strip()
    if (
        act["designacao"]
        and NAME.fullmatch(title)
        and not NOT_NAME.search(title)
        and 14 < len(title) < 130
    ):
        names = list(spellings(title))
    title = title if len(title) <= 160 else title[:157].rsplit(" ", 1)[0] + "…"
    slug = f"{fold(act['tipo'])}/{parts[1].lower()}-{year}-{act['dbId']}"
    eli = ""
    if int(year) >= ELI_SINCE and rank[1] and "/" in number:
        owner = (parts[2] or "p").lower()
        eli = f"https://data.dre.pt/eli/{rank[1]}/{parts[1].lower()}/{year}/{date.replace('-', '/')}/{owner}/dre/pt/html"
    return work, title or number, names, acronyms, SITE + "detalhe/" + slug, date, eli


def spellings(title: str) -> Iterator[str]:
    """Yield a name as published, and as written before and after the spelling reform."""
    yield title
    after = before = title
    for old, new in OLD_NEW:
        after = after.replace(old, new)
        before = (
            before
            if old in before
            else before.replace(new, old)
            if new not in ("aç", "eç", "oç")
            else before
        )
    yield after
    if before != title:
        yield before


def clean(text: str) -> str:
    return " ".join(unescape(re.sub(r"<[^>]+>", "", text)).replace("|", "/").split()).rstrip(".")


def fold(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text.casefold())
    return re.sub(r"[^a-z]+", "-", "".join(c for c in plain if not unicodedata.combining(c)))


if __name__ == "__main__":
    main()
