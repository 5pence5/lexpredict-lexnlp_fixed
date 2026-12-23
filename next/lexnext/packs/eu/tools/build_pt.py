# ruff: noqa: E501, RUF001
"""Rebuild ``data/laws/pt.tsv`` from what Portugal told the EU about its laws.

    python -m lexnext.packs.eu.tools.build_pt

Member states report the laws that carry out each directive. The EU Publications
Office publishes these reports with number, date, title and often the ELI, under
the reuse terms quoted in ``SOURCES-pt.md``. Laws that carry out no directive
are not in the list. The pack still recognises them by number.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Final

ENDPOINT: Final = "https://publications.europa.eu/webapi/rdf/sparql"
OUT: Final = Path(__file__).resolve().parents[1] / "data" / "laws" / "pt.tsv"
QUERY: Final = """
PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
SELECT ?work ?title ?eli WHERE {{
  ?work cdm:measure_national_implementing_implemented_by_country
    <http://publications.europa.eu/resource/authority/country/PRT> ; cdm:work_title ?title .
  OPTIONAL {{ ?work cdm:eli ?eli }}
}} ORDER BY ?work LIMIT {size} OFFSET {start}
"""
PAGE: Final = 5000
RANKS: Final = {
    "decreto-lei": "dl",
    "lei": "lei",
    "lei orgânica": "lei-organica",
    "portaria": "portaria",
    "decreto regulamentar": "decreto-regulamentar",
}
MONTHS: Final = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"]  # fmt: skip
HEAD: Final = re.compile(
    r"\s*(?P<rank>Decreto[- ]Lei|Lei Orgânica|Lei|Portaria|Decreto Regulamentar)"
    r"\s+n[\Wº°o]{0,5}(?P<number>\d{1,4}(?:-[A-Z]{1,2})?)/(?P<year>\d{4}|\d{2})(?:/1)?,?\s+de\s+"
    r"(?:(?P<day>\d{1,2})[\Wº°]{0,2}\s*de\s+(?P<month>[A-Za-zç]+)(?:\s+de\s+(?P<long>\d{4}))?"
    r"|(?P<d>\d{1,2})/(?P<m>\d{1,2})/(?P<y>\d{4}))",
    re.IGNORECASE,
)
JOURNAL: Final = re.compile(r"^\W*Diário da Rep[uú]blica[^-–]{0,90}?(?:\d{4}-\d{2}-\d{2})\W*", re.I)
ELI: Final = re.compile(r"https://data\.dre\.pt/eli/[a-z-]+/[\w-]+/\d{4}/\d{2}/\d{2}/p/dre/pt/html")
MAX_TITLE: Final = 160


def rows() -> list[dict[str, str]]:
    """Fetch every report that Portugal made."""
    out: list[dict[str, str]] = []
    while True:
        query = QUERY.format(size=PAGE, start=len(out))
        address = f"{ENDPOINT}?{urllib.parse.urlencode({'query': query})}"
        request = urllib.request.Request(
            address, headers={"Accept": "application/sparql-results+json"}
        )
        with urllib.request.urlopen(request, timeout=90) as answer:
            page = json.load(answer)["results"]["bindings"]
        out += [{k: v["value"] for k, v in row.items()} for row in page]
        if len(page) < PAGE:
            return out


def read(row: dict[str, str]) -> tuple[str, str, str, str] | None:
    """Return id, title, date and ELI of one report, or None when its title has no number."""
    match = HEAD.match(row["title"])
    if match is None:
        return None
    if match["d"]:
        year, month, day = int(match["y"]), int(match["m"]), int(match["d"])
    else:
        short = int(match["long"] or match["year"])
        year = short if short > 99 else 1900 + short if short > 40 else 2000 + short
        if match["month"].casefold() not in MONTHS:
            return None
        month, day = MONTHS.index(match["month"].casefold()) + 1, int(match["day"])
    if not (year % 100 == int(match["year"]) % 100 and 1 <= month <= 12 and 1 <= day <= 31):
        return None
    rank = RANKS[match["rank"].casefold().replace("decreto lei", "decreto-lei")]
    rest = JOURNAL.sub("", row["title"][match.end() :].strip(" .,;:-–"))
    title = re.split(r"\.?\s+Di[aá]rio da Rep", " ".join(rest.split()))[0].strip(" .,;:-–")
    if len(title) > MAX_TITLE:
        title = title[:MAX_TITLE].rsplit(" ", 1)[0].rstrip(" ,.;") + "…"
    if not re.match(r"[A-ZÀ-Ý]", title) or title.startswith("Diário"):
        title = ""
    link = ELI.fullmatch(row.get("eli", ""))
    date = f"{year:04}-{month:02}-{day:02}"
    eli = link[0] if link and date.replace("-", "/") in link[0] else ""
    return f"ptleg:{rank}/{match['number'].upper()}/{year}", title, date, eli


def main() -> None:
    """Write the table."""
    found: dict[str, list[tuple[str, str, str]]] = {}
    reports = rows()
    for row in reports:
        if entry := read(row):
            found.setdefault(entry[0], []).append(entry[1:])
    lines = ["id\ttitle\tnames\tambiguous\turl\tdate\teli"]
    for key, entries in sorted(found.items()):
        dates = [date for _, date, _ in entries]
        date = max(sorted(set(dates)), key=dates.count)
        same = [e for e in entries if e[1] == date]
        title = max((e[0] for e in same), key=lambda t: (len(t), t))
        eli = max(e[2] for e in same)
        lines.append("\t".join((key, title or key.split(":")[1], "", "", eli, date, eli)))
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(reports)} reports, {len(lines) - 1} laws")


if __name__ == "__main__":
    main()
