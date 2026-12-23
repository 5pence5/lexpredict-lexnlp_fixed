# ruff: noqa: E501
"""Rebuild ``data/laws/nl.tsv``: Dutch laws and decrees by citation title and abbreviation.

    python -m lexnext.packs.eu.tools.build_nl

Source: the Basiswettenbestand of the Dutch government, CC0 (see SOURCES-nl.md). The search service
lists the regulations in force on a few dates, so that repealed laws which judgments still cite are
in the table too. The file "WTI" of each regulation holds its citation titles and abbreviations.
"""

from __future__ import annotations

import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from html import unescape
from pathlib import Path

SEARCH = "https://zoekservice.overheid.nl/sru/Search?operation=searchRetrieve&version=1.2&x-connection=BWB"
FILES = "https://repository.officiele-overheidspublicaties.nl/bwb/{0}/{0}.WTI"
OUT = Path(__file__).resolve().parent.parent / "data" / "laws" / "nl.tsv"
TYPES = ("wet", "rijkswet", "AMvB", "KB", "rijksKB")
DATES = ("2003-01-01", "2008-01-01", "2013-01-01", "2018-01-01")
PAGE = 1000
# Titles that the publisher made up for acts that only change another act. Nobody cites them.
AMENDING = re.compile(r"Wijzigings(?:wet|besluit|rijkswet)\b")
# Abbreviations that mostly mean something else, or (Zvw) are listed with an introductory act only.
DOUBTFUL = {"zvw", "gba", "mer", "isp", "obg", "fido", "rpr", "gvp", "wet samen", "wet dop", "wmo"}
HEAD = 6000  # bytes of a WTI file that hold its names


def fetch(url: str, last: int | None = None) -> str:
    """Return the text of an address, or its first bytes."""
    headers = {"User-Agent": "text-fetch"} | ({"Range": f"bytes=0-{last}"} if last else {})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=60
            ) as answer:
                return str(answer.read(last or -1).decode("utf-8", "ignore"))
        except OSError:
            if attempt == 2:
                raise
    raise AssertionError


def listed(kind: str, date: str) -> dict[str, tuple[str, str]]:
    """Return BWB id -> title and first day in force, of what was in force on a date."""
    found: dict[str, tuple[str, str]] = {}
    start = 1
    while True:
        query = urllib.parse.quote(f"dcterms.type=={kind} and overheidbwb.geldigheidsdatum=={date}")
        for _ in range(5):  # under load the service sometimes answers with an empty or a short page
            page = fetch(f"{SEARCH}&query={query}&maximumRecords={PAGE}&startRecord={start}")
            match = re.search(r"<numberOfRecords>(\d+)", page)
            total = int(match[1]) if match else -1
            if total >= 0 and page.count("<record>") == min(PAGE, max(0, total - start + 1)):
                break
            time.sleep(3)
        else:
            raise OSError(f"no full answer for {kind} on {date}")
        for record in page.split("<record>")[1:]:
            key = re.search(r"<dcterms:identifier>(BWB\w+)<", record)
            title = re.search(r"<dcterms:title>([^<]*)<", record)
            since = re.search(r"geldigheidsperiode_startdatum>([\d-]+)<", record)
            if key and title:
                found[key[1]] = " ".join(unescape(title[1]).split()), since[1] if since else ""
        start += PAGE
        if start > total:
            return found


def names(key: str) -> tuple[list[str], list[str]]:
    """Return the citation titles and the abbreviations of one regulation."""
    head = fetch(FILES.format(key), HEAD)
    titles = [
        " ".join(unescape(t).split()) for t in re.findall(r"<citeertitel [^>]*>([^<]+)<", head)
    ]
    short = [" ".join(unescape(t).split()) for t in re.findall(r"<afkorting[^>]*>([^<]+)<", head)]
    return list(dict.fromkeys(titles)), list(dict.fromkeys(short))


def usable(name: str) -> bool:
    """Leave out names that would match ordinary words, and long titles nobody writes out."""
    return (
        2 < len(name) <= 160
        and not re.search(r"[|\t]", name)
        and name.casefold() not in {"wet", "besluit"}
    )


def main() -> None:
    """Write the table."""
    today = datetime.now(UTC).date().isoformat()
    now: dict[str, tuple[str, str]] = {}
    old: dict[str, tuple[str, str]] = {}
    for kind in TYPES:
        now |= listed(kind, today)
        for date in DATES:
            old |= listed(kind, date)
    now = {k: v for k, v in now.items() if not AMENDING.match(v[0])}
    old = {k: v for k, v in old.items() if k not in now and not AMENDING.match(v[0])}
    keys = [*sorted(now), *sorted(old, key=lambda k: old[k][1], reverse=True)]
    with ThreadPoolExecutor(6) as pool:
        found = dict(zip(keys, pool.map(names, keys), strict=True))
    taken: set[str] = set()
    rows = []
    for key in keys:  # what is in force now comes first and keeps its name
        title = (now.get(key) or old[key])[0]
        full, short = found[key]
        # A short title of one word is an abbreviation in the first place only if it has two capitals.
        full = [n for n in dict.fromkeys([*full, title]) if usable(n) and n.casefold() not in taken]
        short = [
            n
            for n in short
            if usable(n) and n.casefold() not in {*DOUBTFUL, *taken} and n not in full
        ]
        taken |= {n.casefold() for n in (*full, *short)}
        if full or short:
            url = f"https://wetten.overheid.nl/{key}/[#Artikel{{article}}]"
            rows.append(f"nlleg:{key.lower()}\t{title}\t{'|'.join(full)}\t{'|'.join(short)}\t{url}")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(
        "id\ttitle\tnames\tambiguous\turl\n" + "\n".join(sorted(rows)) + "\n", encoding="utf-8"
    )
    print(len(rows), "regulations,", len(now), "in force")


if __name__ == "__main__":
    main()
