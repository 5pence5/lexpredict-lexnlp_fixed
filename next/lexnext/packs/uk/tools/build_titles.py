"""Turn the pages saved by ``fetch_legislation_titles.py`` into the data files of the pack.

python tools/build_titles.py CACHE_DIR

``titles.tsv.gz`` has one line for each Act or instrument, with four columns: the
legislation.gov.uk path, the calendar year (only when the path has a regnal year), ``R`` when the
site marks it as repealed or revoked, and the short title. Acts that only have a long title ("An
Act to ...") keep an empty title, so that they can still be found by chapter number.
``titles.index.gz`` makes looking up a title fast.
"""

from __future__ import annotations

import csv
import gzip
import re
import sys
from collections import defaultdict
from pathlib import Path

from lexnext.packs.uk.titles import pack_index

TARGET = Path(__file__).resolve().parents[1] / "data" / "titles.tsv.gz"
INDEX = TARGET.with_name("titles.index.gz")
FIRST_YEARS = {"uksi": 1948, "nisr": 1974, "ssi": 1999, "wsi": 1999}
"""Lists that are saved year by year, and the first year of each."""
NEARLY_FULL = 290
"""A page holds 300 rows. The site can leave a few out, so a page this long may have another."""
_ENDED = re.compile(
    r"\s*\((?:repealed|revoked|expired|spent|lapsed|superseded)\b[^()]*(?:\([^()]*\)[^()]*)*\)\s*$",
    re.IGNORECASE,
)


def clean(path: str, year: str, title: str) -> str:
    """Return one line of the data file."""
    short = _ENDED.sub("", title)
    ended = "R" if short != title else ""
    short = " ".join(short.split())
    if short.startswith(("An Act ", "An act ")):
        short = ""
    return "\t".join((path, "" if f"/{year}/" in path else year, ended, short))


def gaps(cache: Path) -> list[str]:
    """Return the lists that are missing or that stop at a full page."""
    pages: dict[str, list[Path]] = defaultdict(list)
    for page in sorted(cache.glob("*.csv")):
        pages[page.stem.rpartition("-")[0]].append(page)
    found = []
    for kind, first in FIRST_YEARS.items():
        years = [int(name.rpartition("-y")[2]) for name in pages if name.startswith(f"{kind}-y")]
        wanted = range(first, max(years, default=first) + 1)
        found += [f"{kind} {year}: missing" for year in wanted if year not in years]
    for name, saved in pages.items():
        with saved[-1].open(encoding="utf-8", newline="") as handle:
            rows = sum(1 for _ in csv.DictReader(handle))
        if rows >= NEARLY_FULL and name not in FIRST_YEARS:
            found.append(f"{name}: page {len(saved)} is full and there is no next page")
    return found


def main() -> None:
    """Read every cached page and write the data file."""
    if missing := gaps(Path(sys.argv[1])):
        sys.exit("the download is not complete:\n" + "\n".join(missing))
    lines = set()
    for page in sorted(Path(sys.argv[1]).glob("*.csv")):
        with page.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                path = row["ID"].partition("/id/")[2]
                lines.add(clean(path, row["YEAR"], row["TITLE"]))
    ordered = sorted(lines)
    body = "\n".join(ordered) + "\n"
    TARGET.write_bytes(gzip.compress(body.encode("utf-8"), 9, mtime=0))
    INDEX.write_bytes(gzip.compress(pack_index(ordered), 9, mtime=0))
    print(f"{len(lines)} titles, {TARGET.stat().st_size} bytes")


if __name__ == "__main__":
    main()
