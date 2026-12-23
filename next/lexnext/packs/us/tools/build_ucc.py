#!/usr/bin/env python3
# ruff: noqa: E501
"""Build ``data/ucc_states.tsv``: where each state keeps each UCC section.

Rows are ``jurisdiction, code_id, ucc, section, basis`` (UTF-8 TSV, no header,
sorted).

* ``ucc`` is an article (``9``, ``2A``) or one section (``9-102``). A section
  row overrides the row of its article. An article without a row of its own is
  irregular: only the sections listed for it are known.
* ``section`` is the number inside ``code_id``. ``{n}`` stands for what follows
  the first hyphen of the uniform number (``102`` in ``9-102``). Codes cited by title have
  ``title/section`` (``6/9-102``, ``810/5/9-102``).
* ``basis`` is ``listing`` (every section compared with an official table of
  sections), ``sample`` (the official text of about twelve sections was
  opened) or ``secondary`` (only seen in search results; the official site
  could not be read).

Sources, retrieved 2026-12-23: Nebraska Legislature (uniform numbers with
their headings), The Florida Senate, Ohio Laws and Administrative Rules, North
Dakota Legislative Branch, Michigan Legislature, Montana Legislature, Idaho
Legislature and Oregon Legislative Assembly. Only section numbers are written
to the table; headings are used to pair them and are not kept.

Usage: ``build_ucc.py --cache DIR [--data DIR]``. Pages already in the cache
are not fetched again.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import re
import sys
import time
import urllib.request
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

AGENT = "Mozilla/5.0 (compatible; table-builder)"
ALL = ["1", "2", "2A", "3", "4", "4A", "5", "7", "8", "9"]
REFERENCE = "https://nebraskalegislature.gov/laws/browse-ucc.php"

#: state -> (code_id, default pattern, articles that differ, basis).
#: ``{a}`` is the article; a pattern of ``None`` means "no row".
REGULAR: dict[str, tuple[str, str, dict[str, str | None], str]] = {
    "ak": (
        "us-ak-stat",
        "45.0{a}.{n}",
        {"2A": "45.12.{n}", "4A": "45.14.{n}", "9": "45.29.{n}"},
        "sample",
    ),
    "al": ("us-al-code", "7-{a}-{n}", {"9": "7-9A-{n}"}, "secondary"),
    "ar": ("us-ar-code", "4-{a}-{n}", {}, "secondary"),
    "az": ("us-az-rs", "47-{a}{n}", {}, "sample"),
    "ca": ("us-ca-com", "{a}{n}", {"2A": "10{n}", "4A": "11{n}"}, "secondary"),
    "co": ("us-co-rs", "4-{a}-{n}", {"2A": "4-2.5-{n}", "4A": "4-4.5-{n}"}, "secondary"),
    "ct": ("us-ct-gs", "42a-{a}-{n}", {}, "sample"),
    "dc": ("us-dc-code", "28:{a}-{n}", {}, "sample"),
    "de": ("us-de-code", "6/{a}-{n}", {}, "sample"),
    "ga": ("us-ga-code", "11-{a}-{n}", {}, "secondary"),
    # Guam: only Divisions 1, 2 and 9 were seen in search results.
    "gu": (
        "us-gu-gca",
        "13/{a}{n}",
        dict.fromkeys(("2A", "3", "4", "4A", "5", "7", "8")),
        "secondary",
    ),
    "hi": ("us-hi-rs", "490:{a}-{n}", {}, "secondary"),
    "ia": ("us-ia-code", "554.{a}{n}", {"2A": "554.13{n}", "4A": "554.12{n}"}, "sample"),
    "id": ("us-id-code", "28-{a}-{n}", {"2A": "28-12-{n}", "4A": None}, "sample"),
    "il": ("us-il-ilcs", "810/5/{a}-{n}", {}, "secondary"),
    "in": (
        "us-in-code",
        "26-1-{a}-{n}",
        {
            "2A": "26-1-2.1-{n}",
            "3": "26-1-3.1-{n}",
            "4A": "26-1-4.1-{n}",
            "5": "26-1-5.1-{n}",
            "8": "26-1-8.1-{n}",
            "9": "26-1-9.1-{n}",
        },
        "secondary",
    ),
    "ks": ("us-ks-sa", "84-{a}-{n}", {"2A": "84-2a-{n}", "4A": "84-4a-{n}"}, "sample"),
    "ky": ("us-ky-krs", "355.{a}-{n}", {}, "secondary"),
    "la": ("us-la-rs", "10:{a}-{n}", {"2": None, "2A": None}, "secondary"),
    "ma": ("us-ma-gl", "106/{a}-{n}", {}, "sample"),
    "md": ("us-md-gcl", "{a}-{n}", {}, "sample"),
    "me": (
        "us-me-stat",
        "11/{a}-{n}",
        {
            "1": "11/1-1{n}",
            "2A": "11/2-1{n}",
            "3": "11/3-1{n}",
            "4A": "11/4-1{n}",
            "5": "11/5-1{n}",
            "7": "11/7-1{n}",
            "8": "11/8-1{n}",
            "9": "11/9-1{n}",
        },
        "sample",
    ),
    "mi": ("us-mi-mcl", "440.{a}{n}", {"2A": None, "4A": None}, "sample"),
    "mn": ("us-mn-stat", "336.{a}-{n}", {}, "sample"),
    "mo": ("us-mo-rs", "400.{a}-{n}", {}, "sample"),
    # The Commonwealth kept the articles as enacted in 1983 (no 2A, 4A).
    "mp": ("us-mp-cmc", "5/{a}{n}", {"2A": None, "4A": None}, "sample"),
    "ms": ("us-ms-code", "75-{a}-{n}", {}, "secondary"),
    "mt": (
        "us-mt-code",
        "30-{a}-{n}",
        {"1": None, "5": None, "8": None, "9": "30-9A-{n}"},
        "sample",
    ),
    "nc": ("us-nc-gs", "25-{a}-{n}", {}, "sample"),
    "ne": ("us-ne-ucc", "{a}-{n}", {}, "sample"),
    "nh": ("us-nh-rsa", "382-A:{a}-{n}", {}, "sample"),
    "nj": ("us-nj-stat", "12A:{a}-{n}", {}, "secondary"),
    "nm": ("us-nm-stat", "55-{a}-{n}", {}, "secondary"),
    "nv": ("us-nv-rs", "104.{a}{n}", {"2A": "104A.2{n}", "4A": "104A.4{n}"}, "sample"),
    "ny": ("us-ny-ucc", "{a}-{n}", {"2A": "2-A-{n}", "4A": "4-A-{n}"}, "sample"),
    "ok": ("us-ok-stat", "12A/{a}-{n}", {"9": "12A/1-9-{n}"}, "sample"),
    "pa": ("us-pa-cs", "13/{a}{n}", {}, "sample"),
    "ri": ("us-ri-gl", "6A-{a}-{n}", {"2A": "6A-2.1-{n}", "4A": "6A-4.1-{n}"}, "sample"),
    "sc": ("us-sc-code", "36-{a}-{n}", {}, "sample"),
    "sd": ("us-sd-cl", "57A-{a}-{n}", {}, "sample"),
    "tn": ("us-tn-code", "47-{a}-{n}", {}, "secondary"),
    "tx": ("us-tx-bc", "{a}.{n}", {}, "sample"),
    "ut": (
        "us-ut-code",
        "70A-{a}-{n}",
        {
            "1": "70A-1a-{n}",
            "2A": "70A-2a-{n}",
            "4A": "70A-4a-{n}",
            "7": "70A-7a-{n}",
            "9": "70A-9a-{n}",
        },
        "sample",
    ),
    "va": (
        "us-va-code",
        "8.{a}A-{n}",
        {"2": "8.2-{n}", "2A": "8.2A-{n}", "4": "8.4-{n}", "4A": "8.4A-{n}", "7": "8.7-{n}"},
        "sample",
    ),
    "vi": ("us-vi-code", "11A/{a}-{n}", {"2A": None, "3": None, "5": None}, "secondary"),
    "vt": ("us-vt-stat", "9A/{a}-{n}", {}, "sample"),
    "wa": ("us-wa-rcw", "62A.{a}-{n}", {"9": "62A.9A-{n}"}, "sample"),
    "wi": ("us-wi-stat", "40{a}.{n}", {"2A": "411.{n}", "4A": "410.{n}"}, "secondary"),
    "wv": ("us-wv-code", "46-{a}-{n}", {}, "sample"),
    "wy": ("us-wy-stat", "34.1-{a}-{n}", {"2A": "34.1-2.A-{n}", "4A": "34.1-4.A-{n}"}, "sample"),
}

_FL = {
    "1": "671",
    "2": "672",
    "2A": "680",
    "3": "673",
    "4": "674",
    "4A": "670",
    "5": "675",
    "7": "677",
    "8": "678",
    "9": "679",
}
_MT = "https://mca.legmt.gov/bills/mca/title_0300/chapter_00{c}0/part_00{p}0/sections_index.html"
_MI = "https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-174-1962-{a}-{p}"

#: (state, code_id, article) -> (pages, section-number regex, candidate patterns).
#: These are paired with the uniform text by number and heading.
PAIRED: dict[tuple[str, str, str], tuple[list[str], str, list[str]]] = {
    **{
        ("fl", "us-fl-stat", a): (
            [f"https://www.flsenate.gov/Laws/Statutes/2026/Chapter{c}/All"],
            rf"{c}\.\d{{2,5}}",
            [f"{c}.{{n}}", f"{c}.{{n}}1"],
        )
        for a, c in _FL.items()
    },
    **{
        ("mi", "us-mi-mcl", a): (
            [_MI.format(a=a, p=p) for p in range(1, 6)],
            rf"440\.{a[0]}\d{{3}}[a-z]?",
            [],
        )
        for a in ("2A", "4A")
    },
    **{
        ("mt", "us-mt-code", a): (
            [_MT.format(c=a, p=p) for p in range(1, last + 1)],
            rf"30-{a}-\d{{3}}",
            [f"30-{a}-{{n}}"],
        )
        for a, last in (("1", 3), ("5", 1), ("8", 5))
    },
    ("id", "us-id-code", "4A"): (
        ["https://legislature.idaho.gov/statutesrules/idstat/Title28/T28CH4PT6/"],
        r"28-4-6\d\d[A-Z]?",
        [],
    ),
    **{
        ("or", "us-or-ors", a): (
            [f"https://www.oregonlegislature.gov/bills_laws/ors/ors{c}.html"],
            rf"{c.lstrip('0')}\.\d{{4}}",
            [f"{c.lstrip('0')}.{{n}}0", f"{c.lstrip('0')}.0{{n}}"],
        )
        for a, c in {
            "1": "071",
            "2": "072",
            "2A": "072A",
            "3": "073",
            "4": "074",
            "4A": "074A",
            "5": "075",
            "7": "077",
            "8": "078",
            "9": "079A",
        }.items()
    },
}

#: Michigan rewrote the headings of these articles but kept the order: each part
#: is moved by a fixed number. All 118 pairs of headings were read side by side.
SHIFTED: dict[tuple[str, str, str], dict[int, int]] = {
    ("mi", "us-mi-mcl", "2A"): {1: 2700, 2: 2650, 3: 2600, 4: 2530, 5: 2450},
    ("mi", "us-mi-mcl", "4A"): {1: 4500, 2: 4500, 3: 4500, 4: 4500, 5: 4450},
}

#: State pages that print the uniform number next to their own.
TAGGED: dict[tuple[str, str], tuple[list[str], str]] = {
    ("oh", "us-oh-rc"): (
        [
            f"https://codes.ohio.gov/ohio-revised-code/chapter-{c}"
            for c in (1301, 1302, 1303, 1304, 1305, 1307, 1308, 1309, 1310)
        ],
        r"Section (?P<own>13\d\d\.\d+) \|(?P<head>(?:(?!Effective:|Section 13\d\d\.\d+ \|).){0,400})",
    ),
    ("nd", "us-nd-cc"): (
        [
            f"https://ndlegis.gov/cencode/t41c{c}.html"
            for c in ["01", "02", "02-1", "03", "04", "04-1", "05", "07", "08", "09"]
        ],
        r"(?P<own>41-\d\d(?:\.\d)?-\d{2,3}(?:\.\d+)?) (?P<head>\(\d+A?-[^)]{1,40}\))",
    ),
}


def fetch(url: str, cache: Path) -> str:
    """Return the page at ``url``, from ``cache`` when it is there."""
    path = cache / (hashlib.sha256(url.encode()).hexdigest()[:16] + ".html")
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": AGENT})
        with urllib.request.urlopen(request, timeout=90) as answer:
            path.write_bytes(answer.read())
        time.sleep(0.5)
    return path.read_bytes().decode("utf-8", "replace")


def text(page: str) -> str:
    """Strip tags and squeeze white space; all hyphens become ``-``."""
    page = re.sub(r"<(script|style)\b.*?</\1>", " ", page, flags=re.S | re.I)
    page = html.unescape(re.sub(r"<[^>]+>", " ", page))
    page = re.sub("[\u2010-\u2012\ufffd]", lambda m: "-" if m[0] != "\ufffd" else " ", page)
    return re.sub(r"\s+", " ", page)


def reference(cache: Path) -> dict[str, str]:
    """Uniform section number -> heading."""
    rows = re.findall(
        r'<a href="/laws/ucc\.php\?code=(\d+A?-\d+[A-Z]?)">.*?</a></span>\s*<span[^>]*>(.*?)</span>',
        fetch(REFERENCE, cache),
        flags=re.S,
    )
    heads = {number: text(head).strip(" .") for number, head in rows}
    return {
        number: head for number, head in heads.items() if not re.match("Repealed|Omitted", head)
    }


def listing(pages: list[str], number: str) -> dict[str, list[str]]:
    """Own section number -> what follows each mention of it.

    Most mentions are cross-references; the heading is one of them.
    """
    out: dict[str, list[str]] = {}
    for page in pages:
        found = list(re.finditer(rf"(?<![\d.\-])(?:{number})(?![\d\-]|\.\d)", page))
        for here, after in zip(found, found[1:] + [None]):  # noqa: B905, RUF005
            stop = min(after.start() if after else len(page), here.end() + 160)
            head = page[here.end() : stop].strip(" .\u2014")
            head = re.sub(r"^Section |\s*Section$", "", head)
            if (
                len(head) > 3
                and re.match(r"[A-Z\u201c\"]", head)
                and head not in out.get(here[0], [])
            ):
                out.setdefault(here[0], []).append(head)
    return out


def words(heading: str) -> str:
    """Heading reduced to lower-case words for comparison."""
    heading = re.sub(r"^UCC \S+ ", "", heading.strip())
    return " ".join(re.findall(r"[a-z]+", heading.lower()))


def pair(ref: dict[str, str], own: dict[str, list[str]], patterns: list[str]) -> dict[str, str]:
    """Pair uniform numbers with own numbers.

    A pair needs a near-identical heading, or a fitting number and a similar
    one. Anything unclear, or claimed twice, is left out.
    """
    out: dict[str, str] = {}
    for number, head in ref.items():
        n = number.split("-", 1)[1]
        want = words(head)
        fits = {p.replace("{n}", n) for p in patterns}
        scored = []
        for section, headings in own.items():
            score = 0.0
            for got in map(words, headings):
                if section in fits and got and (want.startswith(got) or got.startswith(want)):
                    score = 1.0
                for shown in (got, got[: len(want) + 8]):
                    match = SequenceMatcher(None, want, shown, False)
                    if match.quick_ratio() > score:
                        score = max(score, match.ratio())
            scored.append((score + (0.25 if section in fits else 0), score, section))
        scored.sort(reverse=True)
        if not scored:
            continue
        total, score, section = scored[0]
        margin = total - scored[1][0] if len(scored) > 1 else 1.0
        if (section in fits and score >= 0.55) or (score >= 0.88 and margin >= 0.05):
            out[number] = section
    twice = {s for s, k in Counter(out.values()).items() if k > 1}
    return {number: section for number, section in out.items() if section not in twice}


def summarise(article: str, pairs: dict[str, str], patterns: list[str]) -> dict[str, str]:
    """One article row when a pattern fits every pair, else the pairs."""
    for pattern in patterns:
        if pairs and all(s == pattern.replace("{n}", u.split("-", 1)[1]) for u, s in pairs.items()):
            return {article: pattern}
        # Later insertions such as 9-105A may sit elsewhere; the rest is regular.
        odd = {u: s for u, s in pairs.items() if s != pattern.replace("{n}", u.split("-", 1)[1])}
        if pairs and all(u[-1].isalpha() for u in odd):
            return {article: pattern, **odd}
    return pairs


def tagged(pages: list[str], pattern: str, ref: dict[str, str]) -> dict[str, str]:
    """Read ``uniform number -> own number`` from pages that print both."""
    out: dict[str, set[str]] = {}
    order = list(ref)
    for page in pages:
        for match in re.finditer(pattern, page):
            head = match["head"]
            spot = head.find("UCC ")
            head = head[spot:] if spot >= 0 else head if head.startswith("(") else ""
            for first, last in re.findall(r"(\d+A?-\d{3}[A-Z]?)(?: to (\d+A?-\d{3}[A-Z]?))?", head):
                span = [first]
                if last and first in ref and last in ref:
                    span = order[order.index(first) : order.index(last) + 1]
                for number in span:
                    out.setdefault(number, set()).add(match["own"])
    return {number: min(own) for number, own in out.items() if len(own) == 1 and number in ref}


def build(cache: Path) -> tuple[list[tuple[str, ...]], list[str]]:
    """Return the rows and one report line per irregular article."""
    rows: list[tuple[str, ...]] = []
    log: list[str] = []
    for state, (code, default, special, basis) in REGULAR.items():
        for article in ALL:
            pattern = special.get(article, default)
            if pattern is not None:
                rows.append((f"us-{state}", code, article, pattern.replace("{a}", article), basis))
    ref = reference(cache)
    if len(ref) < 600:
        raise SystemExit(f"reference list too short: {len(ref)}")
    for (state, code, article), (urls, number, patterns) in PAIRED.items():
        own = listing([text(fetch(u, cache)) for u in urls], number)
        part = {u: h for u, h in ref.items() if u.split("-")[0] == article}
        if (state, code, article) in SHIFTED:
            moved = SHIFTED[state, code, article]
            pairs = {}
            for u in part:
                n = int(re.sub(r"\D+$", "", u.split("-")[1]))
                if (section := f"440.{n + moved[n // 100]}") in own:
                    pairs[u] = section
        else:
            pairs = pair(part, own, patterns)
        result = summarise(article, pairs, patterns)
        log.append(
            f"{state} {article}: {len(part)} uniform, {len(own)} own, {len(pairs)} paired, {len(result)} rows"
        )
        rows += [(f"us-{state}", code, u, s, "listing") for u, s in result.items()]
    for (state, code), (urls, pattern) in TAGGED.items():
        pairs = tagged([text(fetch(u, cache)) for u in urls], pattern, ref)
        for article in ALL:
            part = {u: s for u, s in pairs.items() if u.split("-")[0] == article}
            total = sum(u.split("-")[0] == article for u in ref)
            chapters = Counter(s.rsplit(".", 1)[0] for s in part.values())
            guess = [f"{c}.{{n}}" for c in chapters] if state == "oh" else []
            result = summarise(article, part, guess)
            log.append(
                f"{state} {article}: {total} uniform, {len(part)} tagged, {len(result)} rows"
            )
            rows += [(f"us-{state}", code, u, s, "listing") for u, s in result.items()]
    return sorted(rows), log


def main() -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parent.parent / "data"
    )
    options = parser.parse_args()
    options.cache.mkdir(parents=True, exist_ok=True)
    rows, log = build(options.cache)
    (options.data / "ucc_states.tsv").write_text(
        "".join("\t".join(r) + "\n" for r in rows), encoding="utf-8"
    )
    print("\n".join(log))
    print(f"{len(rows)} rows, {len({r[0] for r in rows})} jurisdictions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
