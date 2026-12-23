"""Build ``scotus.tsv.gz``: the decisions of the US Supreme Court in U.S. Reports.

Sources
    * https://www.supremecourt.gov/opinions/casefinder.aspx, the Case Citation
      Finder of the Reporter of Decisions: name, volume, page and year of every
      signed, per curiam and in-chambers opinion (work of the US government,
      public domain).  It is asked for one year at a time, one request per
      second, as robots.txt wants.
      The appendices with roman page numbers in 131 U.S. are left out, and so are
      cases whose page is not known yet ("610 U. S. ___").
    * https://static.case.law/us/ and https://static.case.law/s-ct/ metadata
      (Harvard Caselaw Access Project, CC0 1.0): last pages, parallel cites and
      the opinions relating to orders that the finder leaves out.

Rows (UTF-8, tab separated, no header, sorted)
    volume, first page, year, short name, S. Ct. cite, L. Ed. cite, last page.
    A value that is unknown or was found to be wrong is empty.

Which cases are kept
    Everything in the Case Citation Finder, and those CAP entries of the Supreme
    Court that (a) have at least 60 words, or (b) in volumes 1-550 have a
    parallel cite or a Supreme Court Database number, or (c) are cited, without
    another candidate on the page, by an opinion in U.S. Reports.  The rest are
    one-line entries of order lists ("Certiorari denied").  In volumes 551-572
    CAP gives every order a parallel cite, so (b) says nothing there.

Repairs
    * CAP writes "L. Ed. 2d" for all of volumes 331-351 U.S.; the second series
      starts with 352 U.S., so those become "L. Ed.".
    * A parallel cite is dropped if its volume fits neither the U.S. volume nor
      the year (see :func:`drop_strays`).
    * Where CAP's page label and its official cite differ, the one the finder
      knows wins, else the cite, unless it names another volume.  If the label
      loses, the last page is left empty.

    python build_cases.py --cache DIR --out data
"""

from __future__ import annotations

import argparse
import gzip
import html
import http.cookiejar
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CAP = "https://static.case.law/"
FINDER = "https://www.supremecourt.gov/opinions/casefinder.aspx"
USER_AGENT = "Mozilla/5.0 (compatible; data-build/1.0)"
FIRST_YEAR = 1791
# U.S. volume = nominative volume + offset.
NOMINATIVE = {"Dall.": 0, "Cranch": 4, "Wheat.": 13, "Pet.": 25, "How.": 41, "Black": 65,
              "Wall.": 67}  # fmt: skip
# Courts in the Supreme Court volumes whose CAP label is a mistake (whole volumes 44 and 421).
MISLABELLED = {(44, "N.Y. Sup. Ct."), (421, "W.D. Pa.")}
PARALLEL = re.compile(r"(\d+) (S\. Ct\.|L\. Ed\.)( 2d)? (\d+)")
SECOND_SERIES = 352
ORDER_WORDS = 60


@dataclass
class Case:
    """One decision, as it will be written."""

    volume: int
    page: int
    year: int
    name: str
    last: str = ""
    cites: dict[str, str] = field(default_factory=dict)
    decision: bool = True

    def row(self) -> tuple[int, int, int, str, str, str, str]:
        """Return the output columns."""
        cites = (self.cites.get("S. Ct.", ""), self.cites.get("L. Ed.", ""))
        return (self.volume, self.page, self.year, self.name, *cites, self.last)


# ---------------------------------------------------------------------------- download


def cap_json(path: str, cache: Path) -> Any:
    """Return a static.case.law JSON file, downloading it into ``cache`` once."""
    target = cache / path.replace("/", "_")
    if not target.exists():
        request = urllib.request.Request(CAP + path, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=180) as response:
            target.write_bytes(response.read())
    return json.loads(target.read_bytes())


class Finder:
    """A polite client for the Case Citation Finder (an ASP.NET form)."""

    prefix = "ctl00$ctl00$MainEditable$mainContent$"

    def __init__(self) -> None:
        jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        self.opener.addheaders = [("User-Agent", USER_AGENT)]

    def request(self, form: dict[str, str] | None = None) -> str:
        """Send one request, wait a second, and return the page."""
        data = urllib.parse.urlencode(form).encode() if form else None
        for attempt in range(5):
            try:
                with self.opener.open(FINDER, data, timeout=120) as response:
                    page: str = response.read().decode("utf-8", "replace")
                time.sleep(1.1)
                return page
            except OSError:
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("the Case Citation Finder does not answer")

    def submit(self, page: str, term: str, extra: dict[str, str]) -> str:
        """Post the form found in ``page``."""
        hidden = re.findall(r'<input type="hidden" name="([^"]*)"[^>]*value="([^"]*)"', page)
        form = {html.unescape(name): html.unescape(value) for name, value in hidden}
        form |= {self.prefix + "txtSearch": term, self.prefix + "ddlSort": "Volume"}
        return self.request(form | extra)

    def search(self, term: str) -> list[str]:
        """Return the text of every result for ``term``."""
        page = self.submit(self.request(), term, {self.prefix + "cmdSearch": "Search"})
        count = re.search(r"Page \d+ of (\d+) - (\d+) total", page)
        if not count:
            return []
        found = self.results(page)
        for number in range(2, int(count[1]) + 1):
            page = self.submit(page, term, {"__EVENTTARGET": self.prefix + "cmdNext"})
            if f"Page {number} of" not in page:
                raise RuntimeError(f"lost the result pages of {term} at {number}")
            found += self.results(page)
        if len(found) != int(count[2]):
            raise RuntimeError(f"{term}: {len(found)} results, {count[2]} announced")
        return found

    @staticmethod
    def results(page: str) -> list[str]:
        """Return the citations on one result page."""
        blocks = re.findall(r"(?s)<fieldset.*?</fieldset>", page)
        texts = (html.unescape(re.sub(r"<[^>]+>", "", block)) for block in blocks)
        return [re.sub(r"\s+", " ", text).strip() for text in texts]


def clean_name(name: str) -> str:
    """Normalise quotation marks, spaces and the comma before the cite."""
    name = unicodedata.normalize("NFC", name)
    name = name.translate({0x2019: "'", 0x2018: "'", 0x201C: '"', 0x201D: '"', 0xA0: " "})
    return re.sub(r"\s+", " ", name).strip().rstrip(",").replace(',"', '"').strip()


def official_cases(cache: Path, last_year: int) -> tuple[list[Case], list[str]]:
    """Return the cases of the Case Citation Finder and the results not understood."""
    finder = Finder()
    cite = re.compile(
        r"(?P<name>.+?),? (?P<volume>\d+) (?P<reporter>U\. ?S\.(?: Appx\.)?|"
        + "|".join(map(re.escape, NOMINATIVE))
        + r") (?P<page>\d+)(?: \((?P<year>\d{4})\))?(?: ?\(.*\))?"
    )
    cases: dict[tuple[int, int, str], Case] = {}
    odd = []
    for year in range(last_year, FIRST_YEAR - 1, -1):
        target = cache / f"finder_{year}.json"
        if not target.exists():
            target.write_text(json.dumps(finder.search(str(year)), ensure_ascii=False), "utf-8")
        for text in json.loads(target.read_text("utf-8")):
            match = cite.fullmatch(text)
            if not match or not match["year"]:
                odd.append(text)
                continue
            volume = int(match["volume"]) + NOMINATIVE.get(match["reporter"], 0)
            name = clean_name(match["name"])
            key = (volume, int(match["page"]), name)
            cases[key] = Case(volume, int(match["page"]), int(match["year"]), name)
    return list(cases.values()), odd


# --------------------------------------------------------------------------------- CAP


def parallels(entry: dict[str, Any], volume: int) -> dict[str, str]:
    """Return the S. Ct. and L. Ed. cites of a CAP entry, with the series repaired."""
    cites = {}
    for item in entry["citations"]:
        match = PARALLEL.fullmatch(item["cite"])
        if match:
            series = " 2d" if match[2] == "L. Ed." and volume >= SECOND_SERIES else ""
            cites[match[2]] = f"{match[1]} {match[2]}{series} {match[4]}"
    return cites


def cap_cases(cache: Path, known: set[tuple[int, int]]) -> tuple[list[Case], Counter[str]]:
    """Return the kept CAP entries of U.S. Reports and counts of what was done.

    ``known`` holds the (volume, page) pairs of the official list.
    """
    stats: Counter[str] = Counter()
    listing = cap_json("us/VolumesMetadata.json", cache)
    folders = sorted({v["volume_folder"] for v in listing}, key=int)
    paths = [f"us/{folder}/CasesMetadata.json" for folder in folders]
    with ThreadPoolExecutor(4) as pool:
        for path in paths:
            pool.submit(cap_json, path, cache)
    cited: set[int] = set()
    entries: list[tuple[int, dict[str, Any]]] = []
    for folder, path in zip(folders, paths, strict=True):
        for entry in cap_json(path, cache):
            for target in entry.pop("cites_to", []):
                if target["reporter"] == "U.S." and len(target.get("case_ids", [])) == 1:
                    cited.add(target["case_ids"][0])
            entries.append((int(folder), entry))
    stats["CAP entries"] = len(entries)
    cases = []
    for volume, entry in entries:
        court = entry["court"]["name_abbreviation"]
        if court != "U.S." and (volume, court) not in MISLABELLED:
            stats["other courts dropped"] += 1
            continue
        cites = parallels(entry, volume)
        listed = bool(cites) or any(c["cite"].startswith("SCDB") for c in entry["citations"])
        words = (entry.get("analysis") or {}).get("word_count") or 0
        decision = listed if volume < 551 else words >= 300
        if not (words >= ORDER_WORDS or decision or entry["id"] in cited):
            stats["order entries dropped"] += 1
            continue
        page = first = int(entry["first_page"])
        last = entry["last_page"]
        official = [
            re.fullmatch(r"(\d+) U\.S\. (\d+)", item["cite"])
            for item in entry["citations"]
            if item["type"] == "official"
        ]
        for match in official:
            if match and int(match[1]) == volume:
                page = int(match[2])
        if (volume, first) in known and (volume, page) not in known:
            page = first
        if page != first:
            stats["page label differs from cite"] += 1
        if page != first or not last.isdigit() or int(last) < page:
            last = ""
        cases.append(Case(volume, page, int(entry["decision_date"][:4]),
                          clean_name(entry["name_abbreviation"]), last, cites,
                          decision))  # fmt: skip
    return cases, stats


def drop_strays(cases: list[Case], stats: Counter[str]) -> None:
    """Remove parallel cites whose volume fits neither the U.S. volume nor the year.

    A volume fits if three cases of the same U.S. volume share it, or if it lies
    between the volumes that at least three cases of the same year have.
    """
    by_volume: dict[tuple[str, int], Counter[int]] = defaultdict(Counter)
    by_year: dict[tuple[str, int], Counter[int]] = defaultdict(Counter)
    for case in cases:
        for reporter, cite in case.cites.items():
            by_volume[reporter, case.volume][int(cite.split()[0])] += 1
            by_year[reporter, case.year][int(cite.split()[0])] += 1
    for case in cases:
        for reporter, cite in list(case.cites.items()):
            number = int(cite.split()[0])
            common = [v for v, n in by_year[reporter, case.year].items() if n >= 3]
            fits = by_volume[reporter, case.volume][number] >= 3 or (
                bool(common) and min(common) <= number <= max(common)
            )
            # Years with a handful of cases cannot vote; both series ran in step then.
            if not fits and sum(by_volume[reporter, case.volume].values()) >= 6:
                stats[f"stray {reporter} cite dropped"] += 1
                del case.cites[reporter]


# ------------------------------------------------------------------------------- merge


def words_of(name: str) -> list[str]:
    """Split a case name into comparable words."""
    plain = unicodedata.normalize("NFKD", name.casefold().replace("'", "").replace(".", ""))
    skip = {"v", "the", "of", "and", "in", "re", "ex", "rel", "parte", "for", "a", "co", "inc"}
    return [word for word in re.findall(r"[a-z0-9]+", plain) if word not in skip]


def alike(left: str, right: str) -> float:
    """Return the share of words two case names have in common, allowing abbreviations."""
    a, b = words_of(left), words_of(right)
    if not a or not b:
        return 0.0
    free = list(b)
    hits = 0
    for word in a:
        for other in free:
            short, long = sorted((word, other), key=len)
            letters = iter(long)
            if short == long or (
                len(short) >= 3
                and short[0] == long[0]
                and all(letter in letters for letter in short)
            ):
                free.remove(other)
                hits += 1
                break
    return hits / min(len(a), len(b))


def merge(official: list[Case], cap: list[Case], stats: Counter[str]) -> list[Case]:
    """Join both sources; the official name, page and year win."""
    pages: dict[tuple[int, int], list[Case]] = defaultdict(list)
    for case in cap:
        pages[case.volume, case.page].append(case)
    result = []
    groups: dict[tuple[int, int], list[Case]] = defaultdict(list)
    for case in official:
        groups[case.volume, case.page].append(case)
    for key, group in groups.items():
        candidates = pages[key]
        pairs = sorted(
            ((alike(a.name, b.name), b.decision, -i, -j)
             for i, a in enumerate(group) for j, b in enumerate(candidates)),
            reverse=True,
        )  # fmt: skip
        used_a: dict[int, int] = {}
        for score, _, i, j in pairs:
            if score >= 0.5 and -i not in used_a and -j not in used_a.values():
                used_a[-i] = -j
        rest_a = [i for i in range(len(group)) if i not in used_a]
        rest_b = [j for j, b in enumerate(candidates)
                  if j not in used_a.values() and b.decision]  # fmt: skip
        if len(rest_a) == len(rest_b) == 1:
            used_a[rest_a[0]] = rest_b[0]
            stats["matched by page alone"] += 1
        for i, case in enumerate(group):
            if i in used_a:
                other = candidates[used_a[i]]
                case.last, case.cites = other.last, other.cites
                if abs(case.year - other.year) > 1:
                    stats["official year differs by more than one"] += 1
                stats["in both sources"] += 1
            else:
                stats["official only"] += 1
            result.append(case)
        taken = set(used_a.values())
        pages[key] = [b for j, b in enumerate(candidates) if j not in taken]
    for group in pages.values():
        stats["CAP only"] += len(group)
        result += group
    return result


def add_later_parallels(cases: list[Case], cache: Path, stats: Counter[str]) -> None:
    """Give cases after CAP's U.S. volumes the cites CAP has for 134-140 S. Ct."""
    index: dict[int, list[tuple[str, dict[str, str]]]] = defaultdict(list)
    for volume in range(134, 141):
        for entry in cap_json(f"s-ct/{volume}/CasesMetadata.json", cache):
            words = (entry.get("analysis") or {}).get("word_count") or 0
            cites = parallels(entry, SECOND_SERIES)
            if words >= 300 and cites:
                name = clean_name(entry["name_abbreviation"])
                index[int(entry["decision_date"][:4])].append((name, cites))
    found: dict[str, list[Case]] = defaultdict(list)
    for case in cases:
        if case.cites or case.volume <= 572 or case.year not in index:
            continue
        # Among equals, "Lee v. United States" beats "In re United States".
        scored = [
            ((score := alike(case.name, name), score * min(size := len(words_of(case.name)),
              other := len(words_of(name))) / max(size, other, 1)), cites)
            for name, cites in index[case.year]
        ]  # fmt: skip
        best = max(score for score, _ in scored)
        winners = {json.dumps(c, sort_keys=True) for s, c in scored if s == best}
        if best[0] >= 0.75 and len(winners) == 1:
            found[winners.pop()].append(case)
    for printed, group in found.items():
        # Two decisions cannot both be the one opinion printed on that page.
        if len(group) == 1:
            group[0].cites = json.loads(printed)
            stats["later parallel cites added"] += 1


def rows_in_order(cases: list[Case]) -> Iterator[str]:
    """Yield the distinct output lines, sorted by volume and page."""
    for row in sorted({case.row() for case in cases}):
        yield "\t".join(map(str, row))


def report(cases: list[Case]) -> None:
    """Print coverage and continuity."""
    volumes = Counter(case.volume for case in cases)
    print("missing volumes:", [v for v in range(1, max(volumes) + 1) if v not in volumes])
    print("fewest rows:", sorted(volumes.items(), key=lambda item: item[1])[:6])
    for label, low, high in (("1-572", 1, 572), ("573-", 573, 9999)):
        part = [case for case in cases if low <= case.volume <= high]
        print(f"volumes {label}: {len(part)} rows,",
              f"S. Ct. {sum('S. Ct.' in c.cites for c in part)},",
              f"L. Ed. {sum('L. Ed.' in c.cites for c in part)},",
              f"last page {sum(bool(c.last) for c in part)}")  # fmt: skip


def main() -> None:
    """Build the table and print the numbers behind it."""
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--last-year", type=int, default=time.gmtime().tm_year)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    official, odd = official_cases(args.cache, args.last_year)
    print("official cases:", len(official), "; not usable:", len(odd), odd[:12])
    cap, stats = cap_cases(args.cache, {(case.volume, case.page) for case in official})
    cases = merge(official, cap, stats)
    drop_strays(cases, stats)
    add_later_parallels(cases, args.cache, stats)
    lines = list(rows_in_order(cases))
    with (args.out / "scotus.tsv.gz").open("wb") as raw:  # noqa: SIM117
        with gzip.GzipFile("", "wb", 9, raw, mtime=0) as out:
            out.write(("\n".join(lines) + "\n").encode())
    print("rows:", len(lines), dict(stats))
    report(cases)


if __name__ == "__main__":
    main()
