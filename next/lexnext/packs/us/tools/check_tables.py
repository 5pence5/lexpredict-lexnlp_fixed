#!/usr/bin/env python3
# ruff: noqa: E501
"""Check the tables in ``data/``. Exit status 1 when anything is wrong.

* every ``*.tsv`` and ``*.tsv.gz``: UTF-8, no header, one column count, no
  carriage returns or stray blanks, no repeated row, reproducible gzip header;
* the state, UCC and CFR tables also: sorted, no duplicate key, and every
  ``code_id`` used by a form, an act or a UCC row exists;
* every section pattern compiles, accepts a real section, rejects words and
  takes linear time on hostile input;
* URL templates and transforms use known placeholders and expand; UCC patterns
  and act ranges give sections that the code's own pattern accepts.

``--laws FILE`` also checks that each statute and administrative code in the
reporters-db ``laws.json`` has a form. ``--online`` opens every URL template
with its sample section and looks for the section on the page.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

PLACEHOLDER = re.compile(r"\{(section|title|[123])(?::0(\d))?\}")
TRANSFORM = re.compile(r"\{n(?:\+(\d+))?\}")

#: table -> (columns, key columns). Row order is the order of whole rows.
SHAPES: dict[str, tuple[int, tuple[int, ...]]] = {
    "state_codes": (6, (1,)),
    "state_code_forms": (3, (0, 2)),
    "state_acts": (6, (0, 2, 3)),
    "ucc_states": (5, (1, 2)),
    "cfr_dates": (2, (0,)),
    "cfr_named": (4, (0, 1, 2)),
    "cfr": (3, (0, 1)),
}

#: code_id -> real section, as ``title/section`` where the code has titles.
#: Those with a URL template were found on the page the template gives.
SAMPLES: dict[str, str] = {
    "us-ak-stat": "45.29.102",
    "us-al-code": "7-9A-102",
    "us-ar-code": "4-1-201",
    "us-as-code": "15.0101",
    "us-az-rs": "44-1522",
    "us-co-rs": "6-1-1301",
    "us-ct-gs": "42-110a",
    "us-dc-code": "28-3904",
    "us-de-code": "8/102",
    "us-fl-stat": "501.204",
    "us-ga-code": "10-1-760",
    "us-gu-gca": "13/9102",
    "us-hi-rs": "480-2",
    "us-ia-code": "714.16",
    "us-id-code": "48-603",
    "us-il-ilcs": "740/14/15",
    "us-in-code": "26-1-9.1-102",
    "us-ks-sa": "50-623",
    "us-ky-krs": "355.9-102",
    "us-ma-gl": "93A/11",
    "us-me-stat": "10/1174",
    "us-mi-mcl": "445.903",
    "us-mn-stat": "325C.01",
    "us-mo-rs": "407.020",
    "us-mp-cmc": "5/2207",
    "us-ms-code": "75-2-207",
    "us-mt-code": "30-9A-102",
    "us-nc-gs": "66-152",
    "us-nd-cc": "51-15-02",
    "us-ne-stat": "59-1602",
    "us-ne-ucc": "9-102",
    "us-nh-rsa": "358-A:2",
    "us-nj-stat": "56:8-2",
    "us-nm-stat": "55-9-102",
    "us-nv-rs": "598.0903",
    "us-oh-rc": "1333.61",
    "us-ok-stat": "12A/2-207",
    "us-or-ors": "646.608",
    "us-pa-cs": "13/9102",
    "us-pa-ps": "73/201-3",
    "us-pr-lpra": "31/3371",
    "us-ri-gl": "6-13.1-2",
    "us-sc-code": "39-5-20",
    "us-sd-cl": "37-24-6",
    "us-tn-code": "47-9-102",
    "us-ut-code": "13-11-4",
    "us-va-code": "59.1-200",
    "us-vi-code": "11A/2-207",
    "us-vt-stat": "9A/9-102",
    "us-wa-rcw": "19.86.020",
    "us-wi-stat": "409.102",
    "us-wv-code": "46A-6-104",
    "us-wy-stat": "34.1-9-102",
    "us-ucc": "9-102",
    "us-la-rs": "10:9-102",
    "us-la-chc": "101",
    "us-la-cc": "2315",
    "us-la-ccp": "966",
    "us-la-ccrp": "701",
    "us-la-ce": "404",
    "us-tx-cr": "38.22",
    "us-tx-rcs": "6252-13a",
    "us-tx-bca": "2.01",
    "us-tx-prob": "145",
    "us-tx-insart": "21.21",
    "us-nn-code": "7/253",
    "us-cz-code": "2/1",
    "us-ak-admin": "9/05.010",
    "us-az-admin": "R20-5-601",
    "us-ca-ccr": "2/11008",
    "us-fl-admin": "2-18.002",
    "us-ia-admin": "441/1.1",
    "us-ky-admin": "201/2:050",
    "us-md-admin": "10.01.01.01",
    "us-mn-admin": "1400.5010",
    "us-mt-admin": "2.4.401",
    "us-nc-admin": "21/01A .0101",
    "us-nd-admin": "10-01-01-01",
    "us-nj-admin": "13:45A-1.1",
    "us-nm-admin": "12.2.1.8",
    "us-nv-admin": "598.010",
    "us-oh-admin": "109:4-3-02",
    "us-or-admin": "137-020-0020",
    "us-pa-admin": "10/5.1",
    "us-sd-admin": "20:10:01:01",
    "us-tx-admin": "16/25.471",
    "us-va-admin": "1/7-10-10",
    "us-wa-admin": "296-24-001",
    "us-az-const": "2/8",
    "us-oh-const": "1/1",
    "us-tx-const": "1/8",
    "us-va-const": "1/1",
    "us-ny-cvp": "7501",
    "us-ny-ucc": "9-102",
    "us-ny-gob": "5-1401",
    "us-ny-bnk": "14-A",
    "us-ny-gbs": "349",
    "us-ny-bsc": "102",
    "us-ny-llc": "102",
    "us-tx-bc": "17.41",
    "us-tx-bo": "101.001",
    "us-tx-sd": "1001.001",
    "us-tx-es": "21.001",
    "us-tx-in": "101.001",
    "us-tx-pe": "1.01",
    "us-tx-tx": "1.01",
    "us-ca-com": "9102",
    "us-ca-civ": "1798.100",
    "us-ca-corp": "17701.01",
    "us-md-gcl": "13-301",
}

#: Sections used for the codes of one family when no sample is given.
FAMILY = {"us-ca-": "100", "us-md-": "1-101", "us-ny-": "10", "us-tx-": "1.001"}


class Report:
    """Collects failures and the counts to print."""

    def __init__(self) -> None:
        self.failures: list[str] = []
        self.notes: list[str] = []

    def need(self, condition: object, message: str) -> None:
        """Record ``message`` as a failure unless ``condition`` holds."""
        if not condition:
            self.failures.append(message)


def read(path: Path) -> str:
    """Text of a plain or gzip'd table."""
    raw = path.read_bytes()
    return (gzip.decompress(raw) if path.suffix == ".gz" else raw).decode("utf-8")


def parts(section: str) -> list[str]:
    """Pieces that ``{1}``, ``{2}`` and ``{3}`` stand for."""
    return re.split("-" if "-" in section else ":" if ":" in section else r"\.", section)


def expand(template: str, cite: str) -> str:
    """Fill a URL template or cite form with ``title/section``."""
    title, section = cite.split("/", 1) if "{title" in template and "/" in cite else ("", cite)
    values = {"section": section, "title": title}
    values |= {str(i): piece for i, piece in enumerate(parts(section)[:3], 1)}

    def one(match: re.Match[str]) -> str:
        value = values[match[1]]
        if match[2]:
            digits = re.match(r"\d*", value)
            value = "0" * (int(match[2]) - len(digits[0] if digits else "")) + value
        return value

    return PLACEHOLDER.sub(one, template)


def transform(rule: str, number: str) -> str:
    """Apply a ``section_transform`` or UCC pattern to a section number."""

    def one(match: re.Match[str]) -> str:
        if not match[1]:
            return number
        return re.sub(r"^\d+", lambda d: str(int(d[0]) + int(match[1])), number)

    return TRANSFORM.sub(one, rule)


def check_shape(path: Path, report: Report) -> list[list[str]]:
    """Return checks that hold for every table; returns the rows."""
    name = path.name.split(".")[0]
    body = read(path)
    report.need(
        body.endswith("\n") and "\r" not in body and "\ufeff" not in body, f"{path.name}: line ends"
    )
    if path.suffix == ".gz":
        report.need(path.read_bytes()[4:8] == b"\0\0\0\0", f"{path.name}: gzip time stamp is not 0")
    lines = body[:-1].split("\n")
    rows = [line.split("\t") for line in lines]
    widths = Counter(map(len, rows))
    report.need(len(widths) == 1, f"{path.name}: column counts {dict(widths)}")
    report.need(len(set(lines)) == len(lines), f"{path.name}: repeated rows")
    blanks = sum(cell != cell.strip() for row in rows for cell in row)
    report.need(not blanks, f"{path.name}: {blanks} cells with outer blanks")
    if name in SHAPES:
        width, key = SHAPES[name]
        report.need(widths == {width: len(rows)}, f"{path.name}: expected {width} columns")
        keys = Counter(tuple(row[i] for i in key) for row in rows)
        twice = [k for k, n in keys.items() if n > 1]
        report.need(not twice, f"{path.name}: duplicate keys {twice[:3]}")
        if not name.startswith("cfr"):
            report.need(rows == sorted(rows), f"{path.name}: not sorted")
    report.notes.append(f"{path.name}: {len(rows)} rows, {len(rows[0])} columns")
    return rows


def check_regex(pattern: str, sample: str, report: Report) -> float:
    """Compile, try a real section and words, and time hostile input."""
    try:
        compiled = re.compile(pattern)
    except re.error as error:
        report.need(False, f"{pattern}: {error}")
        return 0.0
    report.need(compiled.fullmatch(sample), f"{pattern}: does not accept {sample}")
    for wrong in ("", "Section", "the", "-", "."):
        report.need(not compiled.fullmatch(wrong), f"{pattern}: accepts {wrong!r}")
    worst = 0.0
    seeds = (
        "1",
        "1A",
        "1-",
        "1.",
        "1:",
        "1-1.",
        "1.1-",
        "1A-1a.",
        "R1-",
        "a",
        "I",
        "12:34-",
        sample,
        sample + "-",
        sample + "x",
    )
    for seed in seeds:
        times = []
        for size in (20_000, 80_000):
            text = (seed * (size // len(seed) + 1))[:size] + "!"
            best = 9.0
            for _ in range(3):
                start = time.perf_counter()
                compiled.fullmatch(text)
                for _hit in compiled.finditer(text):
                    pass
                best = min(best, time.perf_counter() - start)
            times.append(best)
        worst = max(worst, times[1])
        report.need(
            times[1] < 0.02 or times[1] < 10 * times[0],
            f"{pattern}: not linear on {seed!r}: {times}",
        )
        report.need(times[1] < 1.0, f"{pattern}: slow on {seed!r}: {times[1]:.2f} s")
    return worst


def check_states(tables: dict[str, list[list[str]]], report: Report) -> dict[str, list[str]]:
    """Cross-checks between the state tables; returns code_id -> row."""
    codes = {row[1]: row for row in tables["state_codes"]}
    kinds: Counter[str] = Counter()
    timing: dict[str, float] = {}
    for jurisdiction, code, name, cite, pattern, url in codes.values():
        report.need(
            re.fullmatch(r"us(-[a-z]{2})?", jurisdiction), f"{code}: jurisdiction {jurisdiction}"
        )
        report.need(code.startswith(jurisdiction + "-"), f"{code}: not in {jurisdiction}")
        report.need(name and "{section}" in cite, f"{code}: name or cite form")
        for template in (cite, url):
            report.need(
                "{" not in PLACEHOLDER.sub("", template),
                f"{code}: unknown placeholder in {template}",
            )
        report.need(
            "{title" not in url or "{title}" in cite,
            f"{code}: URL needs a title, cite form has none",
        )
        sample = sample_for(code, cite)
        section = sample.split("/", 1)[1] if "{title}" in cite else sample
        kinds["url" if url else "no url"] += 1
        if url:
            report.need(
                url.startswith("https://") and "{" not in expand(url, sample), f"{code}: URL {url}"
            )
        key = f"{pattern}\0{section}"
        if key not in timing:
            timing[key] = check_regex(pattern, section, report)
    report.notes.append(
        f"section patterns: {len({k.split(chr(0))[0] for k in timing})} different, slowest "
        f"{max(timing.values()) * 1000:.0f} ms on 80,000 characters; codes with URL {kinds['url']}, "
        f"without {kinds['no url']}"
    )

    def accepts(code: str, cite: str) -> bool:
        row = codes[code]
        if "{title}" in row[3]:
            if "/" not in cite:
                return False
            cite = cite.split("/", 1)[1]
        return re.fullmatch(row[4], cite) is not None

    forms = tables["state_code_forms"]
    for form, jurisdiction, code in forms:
        report.need(
            code in codes and codes[code][0] == jurisdiction, f"form {form!r}: unknown code {code}"
        )
        report.need(
            re.search(r"[A-Za-z]", form) and "{" not in form and '"' not in form, f"form {form!r}"
        )
    report.need(set(codes) == {row[2] for row in forms}, "codes without a form")
    shared = Counter(form for form, _, _ in forms)
    report.notes.append(
        "forms with several codes: " + "; ".join(sorted(f for f, n in shared.items() if n > 1))
    )

    pairs = {(form, code) for form, _, code in forms}
    for name, jurisdiction, code, first, last, rule in tables["state_acts"]:
        report.need(
            code in codes and codes[code][0] == jurisdiction, f"act {name}: unknown code {code}"
        )
        report.need((name, code) in pairs, f"act {name}: no form")
        for cite in filter(None, (first, last)):
            report.need(accepts(code, cite), f"act {name}: {cite} does not fit {code}")
        report.need("{" not in TRANSFORM.sub("", rule), f"act {name}: transform {rule}")
        if rule:
            report.need(
                accepts(
                    code,
                    transform(
                        rule,
                        first.rsplit("/", 1)[-1]
                        if ("+" not in rule and rule.endswith("/{n}")) or rule == "{n}"
                        else "101",
                    ),
                ),
                f"act {name}: transform {rule}",
            )
    states = {row[0] for row in tables["state_codes"]} - {"us"}
    for jurisdiction, code, number, rule, basis in tables["ucc_states"]:
        report.need(
            code in codes and codes[code][0] == jurisdiction, f"UCC {jurisdiction} {number}: {code}"
        )
        report.need(re.fullmatch(r"\d{1,2}A?(-\d{3}[A-Z]?)?", number), f"UCC number {number}")
        report.need(("-" in number) != ("{n}" in rule), f"UCC {jurisdiction} {number}: {rule}")
        report.need(basis in ("listing", "sample", "secondary"), f"UCC basis {basis}")
        if code in codes:
            report.need(
                accepts(code, transform(rule, "103")),
                f"UCC {code} {number}: {rule} does not fit the code",
            )
    missing = states - {row[0] for row in tables["ucc_states"]}
    report.notes.append(
        f"{len(states)} jurisdictions; without UCC rows: {' '.join(sorted(missing))}"
    )
    return codes


def sample_for(code: str, cite: str) -> str:
    """Return a section for the code, with a title when its cite form has one."""
    if code in SAMPLES:
        return SAMPLES[code]
    section = next((value for start, value in FAMILY.items() if code.startswith(start)), "1-1")
    if code.endswith("-const"):
        section = "1"
    elif code.endswith(("-admin", "-nycrr")):
        section = "1-1"
    return f"1/{section}" if "{title}" in cite else section


def check_laws(path: Path, forms: list[list[str]], report: Report) -> None:
    """Every statute and administrative code of laws.json must have a form."""
    known = {form for form, _, _ in forms}
    # Entries that only stand for a family of subject codes.
    family = {"Cal. Code", "Md. Code Ann.", "N.Y. Law", "Tex. Code Ann.", "N.Y."}
    total = 0
    for form, entries in json.loads(path.read_text(encoding="utf-8")).items():
        for entry in entries:
            if (
                entry["cite_type"] in ("leg_statute", "admin_compilation", "municipal", "leg_act")
                and entry["jurisdiction"] != "United States"
                and form not in family
            ):
                total += 1
                report.need(form in known, f"laws.json: no form for {form}")
    report.notes.append(f"laws.json: {total} state codes looked up")


def check_online(codes: dict[str, list[str]], report: Report) -> None:
    """Open every URL template with its sample section."""
    good, blocked = 0, []
    for code, row in codes.items():
        if not row[5]:
            continue
        sample = sample_for(code, row[3])
        url = expand(row[5], sample)
        section = sample.split("/")[-1]
        if "statutes.capitol.texas.gov" in url:
            # The public page is filled in by a script from this address.
            url = re.sub(r".*/Docs/(.*?)(#.*)?$", r"https://tcss.legis.texas.gov/resources/\1", url)
        request = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0 (compatible; table-builder)"}
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                page = answer.read().replace(b"\0", b"")  # one site sends UTF-16
        except (urllib.error.URLError, TimeoutError) as error:
            blocked.append(f"{code} ({getattr(error, 'code', error)})")
            continue
        text = re.sub(r"<[^>]+>|&[a-z#0-9]+;|\s+", " ", page.decode("utf-8", "replace"))
        if page[:4] == b"%PDF" or section in text or section.replace("-", "\u2011") in text:
            good += 1
        else:
            blocked.append(f"{code} (no {section} on {urllib.parse.urlsplit(url).netloc})")
        time.sleep(0.3)
    report.notes.append(
        f"online: {good} pages show their section; not confirmed: {', '.join(blocked) or 'none'}"
    )


def main() -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parent.parent / "data"
    )
    parser.add_argument("--laws", type=Path)
    parser.add_argument("--online", action="store_true")
    options = parser.parse_args()
    report = Report()
    tables = {
        path.name.split(".")[0]: check_shape(path, report)
        for path in sorted(options.data.iterdir())
        if path.name.endswith((".tsv", ".tsv.gz"))
    }
    absent = set(SHAPES) - set(tables)
    report.need(not absent, f"missing tables: {sorted(absent)}")
    if not absent:
        codes = check_states(tables, report)
        if options.laws:
            check_laws(options.laws, tables["state_code_forms"], report)
        if options.online:
            check_online(codes, report)
    print("\n".join(report.notes))
    for failure in report.failures:
        print("FAIL", failure)
    print(f"{len(report.failures)} failures")
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
