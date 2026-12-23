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
from collections import deque
from http import HTTPStatus
from pathlib import Path

BASE = "https://www.legislation.gov.uk"
PAGE_SIZE = 300
NEARLY_FULL = 290
"""The site can leave a few rows out of a full page."""
DELAY_SECONDS = 5
MOST_TRIES = 8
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
    "ukci",
    "nisro",
    "uksro",
    "ukmo",
]


def fetch(url: str) -> str | None:
    """Return the body of ``url``, or ``None`` when the site is not ready to give it."""
    request = urllib.request.Request(url, headers={"User-Agent": "uk-law-pack-builder/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body: bytes = response.read()
            if "data.csv" not in response.url:
                return "ID,TITLE,YEAR,NUMBER,UPDATED\n"  # a page after the last leads to the list
            # While it prepares a list, the site answers 202 with an empty page. That is not the
            # end of the list.
            if response.status == HTTPStatus.OK and body.lstrip(b"\xef\xbb\xbf").startswith(b"ID,"):
                return body.decode("utf-8-sig")
            print(f"  not ready: status {response.status}", file=sys.stderr)
    except OSError as error:
        print(f"  not ready: {error}", file=sys.stderr)
    return None


# Long lists are asked for year by year: the site stops answering deep pages of a long list.
FIRST_YEARS = {"uksi": 1948, "nisr": 1974, "ssi": 1999, "wsi": 1999}


def lists(kind: str) -> list[tuple[str, str]]:
    """Return the lists that make up a type, as pairs of cache name and address path."""
    first = FIRST_YEARS.get(kind)
    if first is None:
        return [(kind, kind)]
    this_year = time.gmtime().tm_year
    return [(f"{kind}-y{year}", f"{kind}/{year}") for year in range(this_year, first - 1, -1)]


def save(target: Path, body: str) -> None:
    """Keep the five columns that the pack needs."""
    slim = io.StringIO()
    writer = csv.writer(slim, lineterminator="\n")
    writer.writerow(["ID", "TITLE", "YEAR", "NUMBER", "UPDATED"])
    for row in csv.DictReader(io.StringIO(body)):
        writer.writerow([row["ID"], row["TITLE"], row["YEAR"], row["NUMBER"], row["UPDATED"]])
    partial = target.with_suffix(".part")
    partial.write_text(slim.getvalue(), encoding="utf-8")
    partial.rename(target)


def main() -> None:
    """Download every page of every requested type into the cache."""
    cache = Path(sys.argv[1])
    cache.mkdir(parents=True, exist_ok=True)
    kinds = sys.argv[2:] or TYPES
    # A list that is not ready goes to the back of the queue.
    queue = deque((name, path, 1, 0) for kind in kinds for name, path in lists(kind))
    failed = []
    while queue:
        name, path, page, tries = queue.popleft()
        target = cache / f"{name}-{page:04d}.csv"
        if not target.exists():
            time.sleep(DELAY_SECONDS * (1 + 4 * tries))
            body = fetch(f"{BASE}/{path}/data.csv?results-count={PAGE_SIZE}&page={page}")
            if body is None:
                print(f"{name} page {page}: later", flush=True)
                if tries < MOST_TRIES:
                    queue.append((name, path, page, tries + 1))
                else:
                    failed.append(f"{name} page {page}")
                continue
            save(target, body)
        with target.open(encoding="utf-8", newline="") as handle:
            rows = sum(1 for _ in csv.reader(handle)) - 1
        print(f"{name} page {page}: {rows}", flush=True)
        if rows >= NEARLY_FULL:
            queue.appendleft((name, path, page + 1, 0))
    if failed:
        sys.exit("not complete, run again later: " + ", ".join(failed))


if __name__ == "__main__":
    main()
