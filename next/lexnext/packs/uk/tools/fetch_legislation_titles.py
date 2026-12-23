"""Download the title list of UK legislation from legislation.gov.uk.

Contains public sector information licensed under the Open Government Licence v3.0.

The site asks crawlers to wait five seconds between requests, so a full run takes a few hours.
Every page is saved, and a second run continues where the first one stopped.

    python tools/fetch_legislation_titles.py CACHE_DIR [TYPE ...]

Then run ``build_titles.py`` to turn the cache into the data file that the pack ships.
"""

from __future__ import annotations

import csv
import io
import sys
import time
import urllib.request
from http import HTTPStatus
from pathlib import Path

BASE = "https://www.legislation.gov.uk"
PAGE_SIZE = 300
DELAY_SECONDS = 5
TYPES = [
    "ukpga",
    "asp",
    "nia",
    "anaw",
    "asc",
    "mwa",
    "apni",
    "mnia",
    "ukcm",
    "aep",
    "aosp",
    "aip",
    "apgb",
    "nisi",
    "ssi",
    "wsi",
    "uksi",
    "nisr",
    "ukla",
    "ukci",
    "nisro",
    "uksro",
    "ukmo",
]


def fetch(url: str) -> str:
    """Return the body of ``url``, trying five times before giving up."""
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "uk-law-pack-builder/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response:
                body: bytes = response.read()
                # A busy site answers 202 with an empty page, which is not the end of the list.
                if response.status == HTTPStatus.OK and body.lstrip(b"\xef\xbb\xbf").startswith(
                    b"ID,"
                ):
                    return body.decode("utf-8-sig")
                print(f"  retry {attempt + 1}: status {response.status}", file=sys.stderr)
        except OSError as error:
            print(f"  retry {attempt + 1}: {error}", file=sys.stderr)
        time.sleep(DELAY_SECONDS * 4 ** (attempt + 1))
    raise RuntimeError(f"could not download {url}")


# Long lists are asked for year by year: the site stops answering deep pages of a long list.
FIRST_YEARS = {"uksi": 1948, "nisr": 1974, "ssi": 1999, "wsi": 1999}


def lists(kind: str) -> list[tuple[str, str]]:
    """Return the lists that make up a type, as pairs of cache name and address path."""
    first = FIRST_YEARS.get(kind)
    if first is None:
        return [(kind, kind)]
    this_year = time.gmtime().tm_year
    return [(f"{kind}-y{year}", f"{kind}/{year}") for year in range(this_year, first - 1, -1)]


def main() -> None:
    """Download every page of every requested type into the cache."""
    cache = Path(sys.argv[1])
    cache.mkdir(parents=True, exist_ok=True)
    wanted = [item for kind in sys.argv[2:] or TYPES for item in lists(kind)]
    for kind, path in wanted:
        page = 1
        while True:
            target = cache / f"{kind}-{page:04d}.csv"
            if not target.exists():
                body = fetch(f"{BASE}/{path}/data.csv?results-count={PAGE_SIZE}&page={page}")
                slim = io.StringIO()
                writer = csv.writer(slim, lineterminator="\n")
                writer.writerow(["ID", "TITLE", "YEAR", "NUMBER", "UPDATED"])
                for row in csv.DictReader(io.StringIO(body)):
                    writer.writerow(
                        [row["ID"], row["TITLE"], row["YEAR"], row["NUMBER"], row["UPDATED"]]
                    )
                partial = target.with_suffix(".part")
                partial.write_text(slim.getvalue(), encoding="utf-8")
                partial.rename(target)
                time.sleep(DELAY_SECONDS)
            with target.open(encoding="utf-8", newline="") as handle:
                rows = sum(1 for _ in csv.reader(handle)) - 1
            print(f"{kind} page {page}: {rows}", flush=True)
            if rows < PAGE_SIZE:
                break
            page += 1


if __name__ == "__main__":
    main()
