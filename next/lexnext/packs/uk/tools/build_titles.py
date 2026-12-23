"""Turn the pages saved by ``fetch_legislation_titles.py`` into ``data/titles.tsv.gz``.

python tools/build_titles.py CACHE_DIR

One line for each Act or instrument, with four columns: the legislation.gov.uk path, the calendar
year (only when the path has a regnal year), ``R`` when the site marks it as repealed or revoked,
and the short title. Acts that only have a long title ("An Act to ...") keep an empty title, so
that they can still be found by chapter number.
"""

from __future__ import annotations

import csv
import gzip
import re
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parents[1] / "data" / "titles.tsv.gz"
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


def main() -> None:
    """Read every cached page and write the data file."""
    lines = set()
    for page in sorted(Path(sys.argv[1]).glob("*.csv")):
        with page.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                path = row["ID"].partition("/id/")[2]
                lines.add(clean(path, row["YEAR"], row["TITLE"]))
    body = "\n".join(sorted(lines)) + "\n"
    TARGET.write_bytes(gzip.compress(body.encode("utf-8"), 9, mtime=0))
    print(f"{len(lines)} titles, {TARGET.stat().st_size} bytes")


if __name__ == "__main__":
    main()
