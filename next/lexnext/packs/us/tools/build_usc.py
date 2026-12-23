# ruff: noqa: E501, PLR0915, PLW2901, RUF001, RUF003
"""Build the United States Code tables of the US law pack.

Writes three gzip'd TSV files (UTF-8, no header, sorted, reproducible):

``usc.tsv.gz``
    ``title, section, status, target, heading``: one row per section.
``acts.tsv.gz``
    ``act_id, name, kind, usc, year, public_law_or_chapter``: one row per name.
``act_sections.tsv.gz``
    ``act_id, act_section, usc``: where each section of an act is codified.

A target in ``act_sections`` ends in ``/`` when the act's own subdivisions do not carry over (the act
section was restated in a positive law title, or it adds or amends the text of the
Code section): use the section and append nothing.

``measure`` writes the evaluation sample ``act_pairs_usc.tsv.gz``: ``quote,
act_section, act_name, usc``.

Sources, all retrieved on 2026-12-23. All but the last are works of the US Government in the public domain (17
USC 105); the first ones are at https://uscode.house.gov/ , Office of the Law
Revision Counsel:

* the United States Code in USLM XML (``xml_uscAll@*.zip``, unpacked),
* the Popular Name Tool, ``/popularnames/popularnames.html``,
* Table III, ``/table3/<law>.html``, one page per law,
* Table I (revised titles), ``/tables/usctable1.html``, and
  Table II (Revised Statutes of 1878), ``/tables/usctable2.html``,
* the titles of the eCFR in ``REGULATION_TITLES`` in XML, https://www.govinfo.gov/bulkdata/ECFR , for the
  acronyms and short names of acts only,
* the Federal Register documents listed at ``FEDERAL_REGISTER_NAMES``, for fourteen
  short names,
* 23 volumes of the Caselaw Access Project, https://static.case.law/ (CC0), for the
  same purpose.

Usage::

    python build_usc.py fetch   --work WORK --popular P.html   # Table III pages, cached
    python build_usc.py build   --work WORK --xml DIR --popular P.html --table1 T1.html --table2 T2.html --out DATA
    python build_usc.py measure --work WORK --table1 T1.html --out DATA --eval EVAL

Leave ``--out`` and ``--eval`` out to write to this pack.

``build`` parses the XML once and caches the result in ``WORK/ext``; delete that
folder after a new release point. Standard library only.

How to look a section up (``resolve`` below is the reference implementation):

1. name -> ``act_id`` (there may be several).
2. Find ``act_id`` in ``act_sections``. If it has no rows for the section, drop
   the last path component of the id (``/us/pl/117/328/dHH/tV`` ->
   ``/us/pl/117/328/dHH`` -> ``/us/pl/117/328``) and try again.
3. Take the longest stored prefix of the act section (``10(b)`` -> ``10``) and
   append what is left to the target (``15:78j`` + ``/b``). Nothing is appended
   to a target that ends in ``/note`` or ``/``; the final ``/`` is dropped.
4. Still nothing: look in the ids below the act's id (``/us/pl/116/92`` ->
   ``/us/pl/116/92/dA``), for acts whose sections sit in a division or inside a
   section of the public law.
5. Still nothing: other parts of the same act section have rows (``305`` when
   only ``305(a)`` and ``305(b)`` are listed); their sections are the answer.

Section numbers use the ASCII hyphen (``78j-1``). A section value that contains
``/`` is the rest of the USLM path (``courtRules/Civil/rule23``), every other one
is the part after ``s``. ``15:7201/note`` means a note under the section.
"""

from __future__ import annotations

import argparse
import gzip
import html
import io
import json
import random
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

BASE_URL = "https://uscode.house.gov"
USER_AGENT = "us-law-tables-builder/1.0"
NS = "{http://xml.house.gov/schemas/uslm/1.0}"
REGULATION_TITLES = (
    5,
    12,
    14,
    15,
    16,
    17,
    19,
    20,
    21,
    22,
    24,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    40,
    41,
    42,
    45,
    46,
    47,
    48,
    49,
    50,
)  # read for act acronyms only
# Volumes of static.case.law read for the same purpose: reporter, volumes.
OPINION_VOLUMES = (
    ("f3d", tuple(range(500, 921, 30))),
    ("f-supp-2d", (500, 600, *range(700, 951, 50))),
)
SEED = 20260101
MAX_PAIRS = 20_000

# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------

_SPACES = str.maketrans(dict.fromkeys("\xa0\u2002\u2003\u2009\u202f\u2007", " "))


def norm(text: str) -> str:
    """Collapse white space and turn dashes inside a token into ASCII hyphens."""
    text = text.translate(_SPACES)
    text = re.sub(r"(?<=[\w)])[\u2010\u2011\u2013](?=[\w(])", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_tags(fragment: str) -> str:
    """Plain text of a small HTML fragment."""
    return norm(html.unescape(re.sub(r"<[^>]+>", "", fragment)))


_BREAK_AFTER = {NS + t for t in ("p", "heading", "num", "content", "chapeau", "td", "th")}


def flat(elem: ET.Element | None, paragraph: str = " ") -> str:
    """Text of an element without footnotes and footnote marks.

    With ``paragraph="\\n"`` the result keeps one line per paragraph.
    """  # noqa: D301
    if elem is None:
        return ""
    out: list[str] = []

    def walk(e: ET.Element, top: bool) -> None:
        skip = (
            (e.tag == NS + "note" and e.get("type") == "footnote")
            or (e.tag == NS + "ref" and "footnoteRef" in (e.get("class") or ""))
            or (e.tag == NS + "sup" and (e.text or "").strip().isdigit())
        )
        if not skip:
            if e.text:
                out.append(e.text)
            for child in e:
                walk(child, False)
            if e.tag in _BREAK_AFTER:
                out.append(paragraph)
        if e.tail and not top:
            out.append(e.tail)

    walk(elem, True)
    if paragraph == "\n":
        lines = "".join(t if t == "\n" else t.replace("\n", " ") for t in out).split("\n")
        return "\n".join(n for line in lines if (n := norm(line)))
    return norm("".join(out))


def natural_key(text: str) -> list[tuple[int, int, str]]:
    """Sort key that orders 9 before 10."""
    return [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.findall(r"\d+|\D+", text)]


def write_table(path: Path, rows: Iterable[tuple[str, ...]]) -> int:
    """Write sorted, unique rows as a reproducible gzip'd TSV; return the count."""
    stripped = {tuple(cell.strip() for cell in row) for row in rows}
    unique = sorted(stripped, key=lambda r: [natural_key(c) for c in r])
    buffer = io.StringIO()
    for row in unique:
        assert not any("\t" in c or "\n" in c for c in row), row
        buffer.write("\t".join(row) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw, gzip.GzipFile("", "wb", 9, raw, mtime=0) as gz:
        gz.write(buffer.getvalue().encode())
    return len(unique)


def read_table(path: Path) -> list[list[str]]:
    """Read a table written by :func:`write_table`."""
    with gzip.open(path, "rt", encoding="utf-8", newline="\n") as f:
        return [line.rstrip("\n").split("\t") for line in f]


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------


def fetch(work: Path, popular: Path) -> None:
    """Download Table III, for every law the Popular Name Tool links to, and the eCFR."""
    out = work / "table3"
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(set(re.findall(r"/table3/[\w-]+\.html", popular.read_text("utf-8"))))

    def get(path: str) -> str:
        target = out / path.rsplit("/", 1)[1]
        missing = target.with_suffix(".404")
        if target.exists() or missing.exists():
            return ""
        for attempt in range(5):
            try:
                request = urllib.request.Request(
                    BASE_URL + path, headers={"User-Agent": USER_AGENT}
                )
                with urllib.request.urlopen(request, timeout=60) as response:
                    body = response.read()
                if not body.rstrip().endswith(b"</html>"):
                    raise OSError("truncated page")
                part = target.with_suffix(".tmp")
                part.write_bytes(body)
                part.rename(target)
                return ""
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    missing.touch()
                    return ""
                time.sleep(2**attempt)
            except OSError:
                time.sleep(2**attempt)
        return path

    with ThreadPoolExecutor(4) as pool:
        failed = [p for p in pool.map(get, paths) if p]
    folder = work / "ecfr"
    folder.mkdir(exist_ok=True)
    for title in REGULATION_TITLES:  # large files, one at a time
        target = folder / f"ECFR-title{title}.xml"
        if not target.exists():
            url = f"https://www.govinfo.gov/bulkdata/ECFR/title-{title}/ECFR-title{title}.xml"
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=600) as response:
                target.write_bytes(response.read())
    folder = work / "opinions"
    folder.mkdir(exist_ok=True)
    for reporter, volumes in OPINION_VOLUMES:
        for volume in volumes:
            target = folder / f"{reporter}_{volume}.zip"
            if not target.exists():
                url = f"https://static.case.law/{reporter}/{volume}.zip"
                request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(request, timeout=600) as response:
                    target.write_bytes(response.read())
    print(f"table3: {len(paths)} pages wanted, {len(failed)} failed {failed[:5]}")


# --------------------------------------------------------------------------
# USLM XML -> JSON records
# --------------------------------------------------------------------------

_LEVELS = {
    NS + t
    for t in (
        "subsection",
        "paragraph",
        "subparagraph",
        "clause",
        "subclause",
        "item",
        "subitem",
        "level",
    )
}
_UNITS = {NS + "section", NS + "courtRule", NS + "reorganizationPlan"}


def _notes(elem: ET.Element) -> list[tuple[str, str, str]]:
    return [
        (n.get("topic") or "", flat(n.find(NS + "heading")), flat(n, "\n"))
        for n in elem.iter(NS + "note")
        if n.get("type") != "footnote"
    ]


def extract_file(job: tuple[str, str]) -> None:
    """Turn one title's XML into a JSON list of flat records."""
    source, target = job
    records: list[dict[str, Any]] = []
    stack: list[ET.Element] = []
    for event, elem in ET.iterparse(source, ("start", "end")):
        if event == "start":
            stack.append(elem)
            continue
        stack.pop()
        inside = {e.tag for e in stack}
        if elem.tag in _UNITS and not inside & {NS + "quotedContent", NS + "reorganizationPlan"}:
            num = elem.find(NS + "num")
            subs: list[str] = []

            def walk(e: ET.Element, found: list[str]) -> None:
                for child in e:
                    if child.tag in _LEVELS and child.get("identifier"):
                        found.append(norm(child.get("identifier") or ""))
                    if child.tag not in (NS + "notes", NS + "quotedContent"):
                        walk(child, found)

            walk(elem, subs)
            skip = {NS + t for t in ("num", "heading", "sourceCredit", "notes")}
            records.append(
                {
                    "tag": elem.tag[len(NS) :],
                    "id": norm(elem.get("identifier") or ""),
                    "status": elem.get("status") or "",
                    "num": norm(num.get("value") or "") if num is not None else "",
                    "head": flat(elem.find(NS + "heading")),
                    "act": next(
                        (
                            flat(e.find(NS + "heading"))
                            for e in stack
                            if e.tag == NS + "compiledAct"
                        ),
                        "",
                    ),
                    "subs": subs,
                    "credit": " ".join(flat(c) for c in elem.findall(NS + "sourceCredit")),
                    "notes": [n for ns in elem.findall(NS + "notes") for n in _notes(ns)],
                    "body": " ".join(flat(c) for c in elem if c.tag not in skip),
                }
            )
            tail = elem.tail
            elem.clear()
            elem.tail = tail
        elif elem.tag == NS + "notes" and not inside & _UNITS:
            records.append(
                {
                    "tag": "upper",
                    "id": norm(stack[-1].get("identifier") or ""),
                    "notes": _notes(elem),
                }
            )
            elem.clear()
    Path(target).write_text(json.dumps(records, ensure_ascii=False), "utf-8")


def load_records(work: Path, xml: Path) -> dict[str, list[dict[str, Any]]]:
    """All records by title ("15", "28a"), parsing the XML when not cached."""
    cache = work / "ext"
    cache.mkdir(parents=True, exist_ok=True)
    jobs = []
    for source in sorted(xml.glob("usc*.xml"), key=lambda p: -p.stat().st_size):
        target = cache / (source.stem.lower() + ".json")
        if not target.exists():
            jobs.append((str(source), str(target)))
    if jobs:
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(extract_file, jobs))
    return {
        p.stem[3:].lstrip("0"): json.loads(p.read_text("utf-8"))
        for p in sorted(cache.glob("usc*.json"))
    }


# --------------------------------------------------------------------------
# Laws and act sections written in credits ("Pub. L. 111-203, title VI, § 619")
# --------------------------------------------------------------------------

_MONTHS = {
    m: i + 1
    for i, m in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "June", "July", "Aug", "Sept", "Oct", "Nov", "Dec"]
    )
}
_DATE = r"(?:Jan|Feb|Mar|Apr|May|June|July|Aug|Sept|Oct|Nov|Dec)\.? \d{1,2}, \d{4}"
_SEC1 = r"\d+[A-Za-z]*(?:[-.]\d+[A-Za-z]*|-[A-Z]{1,2}\b)*(?:\([0-9A-Za-z]{1,6}\))*"
_SUB = r"(?:\([0-9A-Za-z]{1,6}\))+"
_SPEC = rf"(?:{_SEC1}|{_SUB})(?:(?:, and |, or |, | and | or | to |-|–)(?:{_SEC1}(?![\d,]* Stat)|{_SUB}))*"


def _verbose(pattern: str) -> str:
    """Return a pattern for use inside a re.X expression, where bare spaces do not count."""
    return pattern.replace(" ", "\\ ")


_TOKEN = re.compile(
    rf"""
      (?P<pl>Pub\.\ L\.\ (?P<cong>\d+)-(?P<pln>\d+))
    | (?P<act>(?P<date>{_verbose(_DATE)}),\ ch\.\ (?P<ch>\d+[A-Z]?))
    | (?P<rs>R\.S\.)
    | (?P<added>as\ (?:originally\ )?(?:added|restated))
    | (?P<formerly>formerly)
    | (?P<div>div\.\ (?P<divn>[A-Z]+))
    | (?P<title>\btitle\ (?P<titlen>[IVXLC]+(?:-[A-Z])?[A-Z]?)\b)
    | (?P<sec>§§?\ (?P<spec>{_verbose(_SPEC)}))
    | (?P<stat>\d+A?\ Stat\.)
    | (?P<lb>\[)
    | (?P<rb>\])
    | (?P<gone>\b(?:renumbered|amended|repealed|redesignated)\b)
    """,
    re.X,
)


def iso_date(text: str) -> str:
    """``Aug. 9, 1956`` -> ``1956-08-09``."""
    month, day, year = re.findall(r"\w+", text)
    return f"{year}-{_MONTHS[month]:02d}-{int(day):02d}"


def section_path(section: str) -> str:
    """``1(a)(5)`` -> ``/s1/a/5``."""
    base, subs = split_ref(section)
    return "/s" + "/".join([base, *subs])


class Provision(NamedTuple):
    """One act section named in a credit."""

    law: str  # /us/pl/111/203 or /us/act/1934-06-06/ch404 or /us/rs
    div: str  # "", "A"
    title: str  # "", "VI"
    wrap: str  # "" or path of the section that carries a bracketed act, "/dA/s101/f"
    section: str  # "619" or "10(b)"; "" when the credit gives none
    role: str  # host, former, adder, amend


def split_ref(section: str) -> tuple[str, list[str]]:
    """``10(b)(1)`` -> ``("10", ["b", "1"])``."""
    base, _, _ = section.partition("(")
    return base, re.findall(r"\(([^()]*)\)", section)


def _join(base: str, subs: list[str]) -> str:
    return base + "".join(f"({s})" for s in subs)


def _level(label: str) -> str:
    return "1" if label.isdigit() else "a" if label.islower() else "A"


def fill_range(first: str, last: str) -> list[str]:
    """Return what lies between two section numbers, when the numbering makes it plain."""
    if first.isdigit() and last.isdigit():
        a, b = int(first), int(last)
        return [str(n) for n in range(a + 1, b)] if a < b <= a + 400 else []
    if m := re.match(r"\d+", last):  # 291-291L, 3839aa to 3839aa-8
        for sep, one in ((r"", "A"), (r"", "a"), ("-", "1")):
            rest = last[len(first) :]
            if last.startswith(first) and rest.startswith(sep) and rest[len(sep) :]:
                tail = rest[len(sep) :]
                if one == "1" and sep and tail.isdigit() and int(tail) < 200:
                    return [f"{first}-{n}" for n in range(1, int(tail))]
                if (
                    not sep
                    and len(tail) == 1
                    and tail >= one
                    and tail.isupper() == one.isupper()
                    and tail.isalpha()
                ):
                    return [first + chr(n) for n in range(ord(one), ord(tail))]
        if (
            m
            and first[:-1] == last[:-1]
            and first[-1].isalpha()
            and last[-1].isalpha()
            and first[-1] < last[-1]
        ):
            return [first[:-1] + chr(n) for n in range(ord(first[-1]) + 1, ord(last[-1]))]
        a2, b2 = re.fullmatch(r"(.*-)(\d+)", first), re.fullmatch(r"(.*-)(\d+)", last)
        if a2 and b2 and a2[1] == b2[1] and int(a2[2]) < int(b2[2]) < int(a2[2]) + 200:
            return [f"{a2[1]}{n}" for n in range(int(a2[2]) + 1, int(b2[2]))]
    return []


def expand_sections(spec: str) -> list[str]:
    """Expand a list such as ``205(d), 206, 210-212, 303(a)(1), (2)``.

    Ranges are filled in where :func:`fill_range` knows what lies between.
    """
    out: list[str] = []
    previous = ""
    pieces = re.split(r"(, and |, or |, | and | or | to |–|-(?=\())", spec.strip())
    dash = False
    for piece in pieces:
        if re.fullmatch(r", and |, or |, | and | or | to |–|-", piece):
            dash = piece in (" to ", "–", "-")
            continue
        if not piece:
            continue
        ends = [piece]
        plain = re.fullmatch(
            r"(\d+)([A-Z]*)((?:\([^()]*\))*)-(\d+)([A-Za-z]*)((?:\([^()]*\))*)", piece
        )
        if plain and (int(plain[4]) > int(plain[1]) or (plain[4] == plain[1] and plain[5])):
            left, right = piece.split("-", 1)
            ends = [left, right]
        for i, item in enumerate(ends):
            if item.startswith("("):
                base, subs = split_ref(previous)
                new = re.findall(r"\(([^()]*)\)", item)
                keep = len(subs) - 1
                while keep > 0 and _level(subs[keep]) != _level(new[0]):
                    keep -= 1
                item = _join(base, subs[: max(keep, 0)] + new)
            is_range = i == 1 or dash
            dash = False
            if is_range and previous and "(" not in previous:
                last = split_ref(item)[0]
                between = fill_range(previous, last)
                if not between and previous.isdigit() and (whole := re.match(r"\d+", last)):
                    between = fill_range(previous, whole[0]) + (
                        [whole[0]] if whole[0] not in (last, previous) else []
                    )
                out += between
            elif is_range and previous:
                base, subs = split_ref(previous)
                base2, subs2 = split_ref(item)
                if base == base2 and len(subs) == len(subs2) and subs and subs[:-1] == subs2[:-1]:
                    a, b = subs[-1], subs2[-1]
                    if a.isdigit() and b.isdigit() and int(a) < int(b) < int(a) + 60:
                        mid = [str(n) for n in range(int(a) + 1, int(b))]
                    elif len(a) == len(b) == 1 and _level(a) == _level(b) and a < b:
                        mid = [chr(n) for n in range(ord(a) + 1, ord(b))]
                    else:
                        mid = []
                    out += [_join(base, subs[:-1] + [m]) for m in mid]  # noqa: RUF005
            out.append(item)
            previous = item
    return list(dict.fromkeys(out))


def parse_statement(statement: str, role: str) -> list[Provision]:
    """Provisions named in one credit statement (text between semicolons)."""
    found: list[Provision] = []
    law = div = title = wrap = last = ""
    past_stat = False
    current = "adder" if role == "host" and re.match(r"\(?Added\b", statement) else role
    seen_section = False
    wraps: list[tuple[str, str, str]] = []

    def close() -> None:
        if law and not seen_section:
            found.append(Provision(law, div, title, wrap, "", current))

    for m in _TOKEN.finditer(statement):
        kind = m.lastgroup
        if m["pl"] or m["act"] or m["rs"]:
            close()
            law = (
                f"/us/pl/{m['cong']}/{m['pln']}"
                if m["pl"]
                else "/us/rs"
                if m["rs"]
                else f"/us/act/{iso_date(m['date'])}/ch{m['ch']}"
            )
            div = title = wrap = last = ""
            wraps = []
            past_stat = seen_section = False
        elif kind == "added":
            close()
            seen_section = True
            current = "adder" if role in ("host", "note") else role
        elif kind == "formerly" and current == "host":
            current = "former"
        elif kind == "gone" and role == "host":
            break
        elif m["div"]:
            div = m["divn"]
        elif m["title"]:
            title = m["titlen"]
        elif kind == "stat":
            past_stat = True
        elif kind == "lb" and last:
            wraps.append((wrap, div, title))
            if not wrap:
                wrap = (f"/d{div}" if div else "") + section_path(last)
                div = ""
            title = ""
            inner = re.match(rf"\[({_SEC1})", statement[m.start() :])
            if inner:  # "§ 2[3]": section 3 of the act that section 2 contains
                found.append(Provision(law, div, title, wrap, inner[1], current))
        elif kind == "rb" and wraps:
            wrap, div, title = wraps.pop()
        elif m["sec"] and law and not past_stat:
            for section in expand_sections(m["spec"]):
                found.append(Provision(law, div, title, wrap, section, current))
                last = section
            seen_section = True
    close()
    return found


def parse_credit(credit: str) -> list[Provision]:
    """All provisions of a source credit; the first statement gives the host."""
    depth = 0
    parts, start = [], 0
    for i, c in enumerate(credit):
        depth += (c == "[") - (c == "]")
        if c == ";" and depth == 0:
            parts.append(credit[start:i])
            start = i + 1
    parts.append(credit[start:])
    out = parse_statement(parts[0], "host")
    for part in parts[1:]:
        out += parse_statement(part, "amend")
    return out


# --------------------------------------------------------------------------
# usc.tsv
# --------------------------------------------------------------------------

POSITIVE_LAW = {
    "1",
    "3",
    "4",
    "5",
    "9",
    "10",
    "11",
    "13",
    "14",
    "17",
    "18",
    "23",
    "28",
    "31",
    "32",
    "35",
    "36",
    "37",
    "38",
    "39",
    "40",
    "41",
    "44",
    "46",
    "49",
    "51",
    "54",
}
_STATUS = {"unknown": "repealed", "vacant": "reserved"}
_LIVE_ORDER = {"": 0, "transferred": 1, "renumbered": 2, "reserved": 3, "omitted": 4, "repealed": 5}


def split_title_ref(text: str, title: str) -> str:
    """Return ``this title`` or ``Title 42`` -> title number."""
    m = re.match(r"[Tt]itle (\d+)", text)
    return m[1] if m else title


_SECNUM = r"\d+[A-Za-z]*(?:-\d+[A-Za-z]*)*"
_SEC_LIST = rf"{_SECNUM}(?:(?:, and |, | and | to ){_SECNUM})*"
_MOVED = re.compile(
    rf"(?:reclassified|transferred|renumbered|redesignated)[^.;]{{0,80}}?\b(?:as|to|under|as a note under) "
    rf"sections? (?P<to>{_SEC_LIST})(?:\([^ ]*)?(?:, respectively,)? of (?P<title>this title|Title \d+)"
)
_FORMERLY = re.compile(
    rf"formerly classified to section (?P<sec>{_SECNUM}) of "
    r"(?P<where>this title|Title \d+|the former Appendix to (?:this title|Title \d+))"
    r"(?:, [^.]{0,80}?,)? prior to (?:editorial reclassification|transfer|renumbering)"
)


def section_list(text: str) -> list[str]:
    """``1, 2 and 5 to 7`` -> the sections named; numeric ranges are filled in."""
    out: list[str] = []
    for piece in re.split(r", and |, | and ", text):
        ends = piece.split(" to ")
        if len(ends) == 2:
            out += [ends[0], *fill_range(ends[0], ends[1]), ends[1]]
        else:
            out += ends
    return [o for o in out if o]


@dataclass
class Section:
    """One row of usc.tsv and what the act mapping needs to know about it."""

    title: str
    section: str
    status: str
    target: str
    heading: str
    subs: set[str] = field(default_factory=set)
    record: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:  # noqa: D102
        return f"{self.title}:{self.section}"


def _record_sections(title: str, record: dict[str, Any], act: str) -> list[str]:
    """Section keys of a record: one for most, several for ``§§ 1491 to 1497``."""
    ident: str = record["id"]
    if record["tag"] == "courtRule":
        if title == "11a":
            return ["courtRules/Bankr/" + ident.rsplit("/", 1)[1]] if ident else []
        return [ident.removeprefix(f"/us/usc/t{title}/")] if ident else []
    if record["tag"] == "reorganizationPlan" or (title == "18a" and ident):
        return [ident.removeprefix(f"/us/usc/t{title}/")] if ident else []
    if title == "5a":
        numbers = section_list(record["num"])
        return [f"{act}/s{n}" for n in numbers] if act else []
    out: list[str] = []
    for part in ident.split():
        value = part.rsplit("/s", 1)[-1]
        if "..." in value:
            out += section_list(value.replace("...", " to "))
        else:
            out.append(value)
    return out or section_list(record["num"])


def build_usc(
    records: dict[str, list[dict[str, Any]]], table1: dict[str, dict[str, list[str]]]
) -> dict[str, Section]:
    """All sections by key, with transfer targets followed to their end."""
    table: dict[str, Section] = {}

    def add(new: Section) -> None:
        old = table.get(new.key)
        if old is None or _LIVE_ORDER[new.status] < _LIVE_ORDER[old.status]:
            table[new.key] = new

    for title, recs in records.items():
        law_of_act: dict[str, str] = {}
        for record in recs:
            if record["tag"] == "upper":
                continue
            if record["act"] and record["act"] not in law_of_act:
                # The appendix to title 5 prints whole acts without identifiers.
                m = re.search(
                    r"Pub\. L\. (\d+)-(\d+), (?:title \w+, )?§",
                    " ".join(n[2] for n in record["notes"]),
                )
                if m:
                    law_of_act[record["act"]] = f"pl/{m[1]}/{m[2]}"
            sections = _record_sections(title, record, law_of_act.get(record["act"], ""))
            status = _STATUS.get(record["status"], record["status"])
            heading = record["head"].rstrip("]").strip()
            if record["tag"] == "courtRule" and re.search(r"\bAbrogated\b|^\[?Rescinded", heading):
                status = "repealed"
            base = record["id"].split()[0] if record["id"] else ""
            subs = {s[len(base) + 1 :] for s in record["subs"] if s.startswith(base + "/")}
            targets: list[str] = []
            if status == "renumbered":
                m = re.search(rf"Renumbered §§? ?({_SEC_LIST})", record["head"])
                if m:
                    targets = [f"{title}:{t}" for t in section_list(m[1])]
            for i, number in enumerate(sections):
                target = ""
                if status in ("transferred", "renumbered"):
                    if len(targets) == len(sections):
                        target = targets[i]
                    elif len(targets) == 1:
                        target = targets[0]
                    else:
                        target = _transfer_target(title, number, sections, record)
                elif title == "5a" and status in ("repealed", "omitted"):
                    target = _see_section(title, number, record)
                add(Section(title, number, status, target, heading, subs, record))
            if (
                len(sections) > 1
                and status in ("repealed", "omitted", "transferred")
                and title != "5a"
            ):
                for topic, _, text in record["notes"]:
                    m = re.match(rf"Section ({_SECNUM}), ", text)
                    if topic == "removalDescription" and m and f"{title}:{m[1]}" not in table:  # noqa: SIM102
                        if not any(m[1] == s for s in sections):
                            add(Section(title, m[1], status, "", heading))

    # The new location says where it came from; this also covers the former
    # appendix to title 50, which has no pages of its own any more.
    for section in list(table.values()):
        if section.status:
            continue
        for topic, _, text in section.record["notes"]:
            if topic != "codification":
                continue
            for m in _FORMERLY.finditer(text.replace("\n", " ")):
                old_title = split_title_ref(
                    re.sub(r"^the former Appendix to ", "", m["where"]), section.title
                )
                if "Appendix" in m["where"]:
                    old_title += "a"
                old = table.get(f"{old_title}:{m['sec']}")
                if old is None:
                    add(Section(old_title, m["sec"], "transferred", section.key, "Transferred"))
                elif old.status in ("transferred", "renumbered") and not old.target:
                    old.target = section.key
    # Former appendices of titles that were later enacted as positive law.
    for title in ("40a", "46a", "49a"):
        for old_section, new in table1.get(title, {}).items():
            live = [n for n in new if n in table]
            if re.fullmatch(_SECNUM, old_section) and len(live) == len(new) == 1:
                add(
                    Section(
                        title, old_section, "transferred", live[0], "Restated in positive law title"
                    )
                )

    # Titles 10, 14, 38, 46 ...: "Added Pub. L. ..., 110 Stat. 424, § 7362; renumbered
    # § 8702, Pub. L. 115-232": the old number, when nothing else uses it now.
    for section in list(table.values()):
        if section.status or section.title not in POSITIVE_LAW | {"26"} or not section.record:
            continue
        credit = section.record["credit"]
        first = re.match(rf"[^;]*? Stat\. [^;]*?, § ({_SECNUM})[;.)]", credit)
        olds = ([first[1]] if first else []) + re.findall(rf"renumbered § ({_SECNUM})\b", credit)
        for old_number in olds:
            if old_number != section.section and f"{section.title}:{old_number}" not in table:
                add(
                    Section(
                        section.title,
                        old_number,
                        "renumbered",
                        section.key,
                        f"Renumbered § {section.section}",
                    )
                )

    for section in table.values():
        seen = {section.key}
        while section.target:
            following = table.get(section.target)
            if following is None:
                section.target = ""
            elif not following.target or following.target in seen:
                break
            else:
                seen.add(following.key)
                section.target = following.target
        if section.target == section.key:
            section.target = ""
    return table


def _transfer_target(title: str, section: str, sections: list[str], record: dict[str, Any]) -> str:
    """Where the codification note says a transferred section went."""
    text = " ".join(n[2] for n in record["notes"] if n[0] in ("codification", "removalDescription"))
    text = text.replace("\n", " ")
    if len(sections) > 1:
        # "Section 883, Pub. L. ..., was transferred to section ..." per section.
        m = re.search(rf"\bSection {re.escape(section)}\b(?!\w)(.*?)(?=\bSection \d|$)", text)
        if m and (moved := _MOVED.search(m[1])):
            return f"{split_title_ref(moved['title'], title)}:{section_list(moved['to'])[0]}"
        moves = list(_MOVED.finditer(text))
        if moves:
            to = section_list(moves[-1]["to"])
            if len(to) == len(sections):
                return f"{split_title_ref(moves[-1]['title'], title)}:{to[sections.index(section)]}"
            if len(to) == 1:
                return f"{split_title_ref(moves[-1]['title'], title)}:{to[0]}"
        return ""
    moves = list(_MOVED.finditer(text))
    if not moves:
        return ""
    best = next(
        (m for m in moves if "editorially" in text[max(0, m.start() - 20) : m.start()]), moves[0]
    )
    return f"{split_title_ref(best['title'], title)}:{section_list(best['to'])[0]}"


_SEE = re.compile(
    rf"See sections? (?P<to>{_SEC_LIST})(?:\([^ ]*)? of (?P<title>this title|Title \d+)"
)


def _see_section(title: str, section: str, record: dict[str, Any]) -> str:
    """Successor of an act section restated in title 5 ("See section 404 of this title")."""
    number = section.rsplit("/s", 1)[-1]
    for topic, _, text in record["notes"]:
        if topic == "removalDescription" and re.match(rf"Section(?: {re.escape(number)})?,", text):
            m = _SEE.search(text)
            if m:
                return (
                    f"{split_title_ref(m['title'], title.rstrip('a'))}:{section_list(m['to'])[0]}"
                )
    return ""


def parse_table1(path: Path) -> dict[str, dict[str, list[str]]]:
    """Table I: former section of a revised title -> current sections.

    Keys are title numbers, with ``a`` for a former appendix.
    """
    text = path.read_text("utf-8")
    out: dict[str, dict[str, list[str]]] = defaultdict(dict)
    chunks = re.split(r'<a name="TITLE(\d+)\s*">', text)
    for title, chunk in zip(chunks[1::2], chunks[2::2], strict=True):
        tables = [
            (strip_tags(" ".join(re.findall(r"<th.*?</th>", t, re.S))), t)
            for t in re.findall(r"<table>.*?</table>", chunk, re.S)
        ]
        if any(
            "Revision Sections" in header for header, _ in tables
        ):  # revised twice: last step only
            tables = [t for t in tables if "Revision Sections" in t[0]]
        for header, table in tables:
            m = re.match(r"Title (\d+)(,? App)?", header)  # 10 also lists former title 34
            if not m:
                continue
            olds = [m[1] + "a"] if m[2] else [m[1]]
            if re.search(r" or (?:Title \d+ )?App", header):
                olds.append(m[1] + "a")
            for row in re.findall(r"<tr>(.*?)</tr>", table, re.S):
                cells = [strip_tags(c) for c in re.findall(r"<td.*?</td>", row, re.S)]
                if len(cells) != 2 or not re.match(r"\d", cells[1]):
                    continue
                old_text = re.sub(r" \((?=[^)]* ).*", "", cells[0])  # drop "(related to ...)"
                current = re.sub(r"\b(\d+)-(\d+)\b", r"\1 to \2", re.sub(r" ?\(.*", "", cells[1]))
                new = [f"{title}:{s}" for s in section_list(current) if s[0].isdigit()]
                for old in expand_sections(old_text) if re.match(r"\d", old_text) else []:
                    for t in olds:
                        slot = out[t].setdefault(old, [])
                        slot += [n for n in new if n not in slot]
    return out


# --------------------------------------------------------------------------
# Popular Name Tool -> acts.tsv
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Act:
    """One row of acts.tsv."""

    act_id: str
    name: str
    kind: str
    usc: str
    year: str
    number: str


def clean_name(text: str) -> str:
    """Return a name as printed, with straight quotes."""
    text = norm(text).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return text.strip(" ,;")


def name_key(name: str) -> str:
    """Comparison key of an act name."""
    text = clean_name(name).lower().replace("&", " and ")
    text = re.sub(r"[.'\"()\[\]]", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return re.sub(r"^the ", "", text)


def law_number(law: str) -> tuple[str, str]:
    """(year or "", "111-203" or "ch. 404") of a law id."""
    parts = law.split("/")
    if parts[2] == "pl":
        return "", f"{parts[3]}-{parts[4]}"
    if parts[2] == "act":
        return parts[3][:4], "ch. " + parts[4][2:]
    return "", ""


def scope_path(text: str) -> str:
    """Id suffix for the part of a law named in a Popular Name citation."""
    text = re.split(r", as added|, (?=" + _DATE + r")", text)[0]
    path = ""
    wrapped = re.search(rf"Sec\. ({_SEC1}) ?\[(.*?)\]", text)
    if wrapped:
        outer = re.search(r"\bdiv\. ([A-Z]+)\b", text[: wrapped.start()])
        path = (f"/d{outer[1]}" if outer else "") + section_path(wrapped[1])
        text = wrapped[2]
    text = re.sub(r"\(Secs?\..*?\)", "", text)
    for pattern, prefix in (
        (r"\bdiv\. ([A-Z]+)\b", "d"),
        (r"\btitle ([IVXLC]+(?:-[A-Z])?[A-Z]?)\b", "t"),
        (r"\bsubtitle ([A-Z0-9]+)\b", "st"),
        (r"\b(?:part|pt\.) ([A-Z0-9]+)\b", "pt"),
    ):
        if m := re.search(pattern, text):
            path += f"/{prefix}{m[1]}"
    if not wrapped and (m := re.search(rf"\bSec\. ({_SEC1})(?! et seq)", text)):
        path += section_path(m[1])
    return path


class Popular:
    """The parsed Popular Name Tool."""

    def __init__(self, path: Path) -> None:
        self.names: dict[str, list[Act]] = {}
        self.see: list[tuple[str, str]] = []  # (other name, known name)
        self.div_pages: dict[str, dict[str, tuple[int, ...]]] = defaultdict(dict)
        text = path.read_text("utf-8")
        for entry in re.findall(r"class='popular-name-table-entry'.*?</div>", text, re.S):
            m = re.search(r"<p class='popular-name'>(.*?)</p>", entry, re.S)
            name = clean_name(strip_tags(m[1])) if m else ""
            if not re.search(r"[A-Za-z]", name) or "____" in name:
                continue
            short = ""
            cites: list[tuple[str, str, str]] = []
            for kind, attrs, body in re.findall(
                r"content-type='([^']*)'([^>]*)>(.*?)</p>", entry, re.S
            ):
                plain = strip_tags(body)
                if kind == "short-title-ref":
                    k = re.search(r"usckey='(\d+a?:[^'(]+)", attrs)
                    short = short or (k[1] if k and k[1][-1] != "e" and "note" not in k[1] else "")
                elif kind in ("see", "renamed", "also-known-as"):
                    other = re.sub(r"^(?:See(?: also)?|Renamed|Also known as) (?:the )?", "", plain)
                    self.see.append((name, clean_name(other)))
                elif kind == "cite":
                    day = re.search(r"datekey='([\d-]+)'", attrs)
                    cites.append((plain, day[1] if day else "", attrs))
            for plain, date, attrs in cites:
                if (k := re.search(r"t3searchkey='\d{4}:(\d+[A-Z]?)'", attrs)) and plain.count(
                    ", ch. "
                ) == 1:
                    plain = re.sub(
                        r", ch\. \d+[A-Z]?", f", ch. {k[1]}", plain
                    )  # the link is right when they differ
                self._cite(name, plain, date, short)

    def _cite(self, name: str, plain: str, date: str, short: str) -> None:
        usc = re.search(r"\((\d+a?) U\.S\.C\. ([^ ()]+)", plain)
        base = f"{usc[1]}:{usc[2].rstrip(',')}" if usc else short
        head = re.sub(r"\(\d+a? U\.S\.C\. .*", "", plain)
        laws = list(re.finditer(rf"Pub\. L\. (\d+)-(\d+)|({_DATE}), ch\. (\d+[A-Z]?)", head))
        for i, m in enumerate(laws):
            before = head[laws[i - 1].end() if i else 0 : m.start()]
            if re.search(r"as added|amended|renumbered", before):
                break
            law = f"/us/pl/{m[1]}/{m[2]}" if m[1] else f"/us/act/{iso_date(m[3])}/ch{m[4]}"
            end = laws[i + 1].start() if i + 1 < len(laws) else len(head)
            scope = scope_path(head[m.end() : end])
            year, number = law_number(law)
            self.names.setdefault(name_key(name), []).append(
                Act(law + scope, name, "name", base, year or date[:4], number)
            )
            page = re.search(r"\d+A? Stat\. ([\d-]+)", head[m.end() :])
            div = re.match(r"/d([A-Z]+)", scope)
            if page and div:
                start = tuple(int(n) for n in page[1].split("-") if n)
                old = self.div_pages[law].get(div[1])
                self.div_pages[law][div[1]] = (
                    min(start, old) if old and len(old) == len(start) else start
                )


_CITED_AS = re.compile(
    r"(?:may|shall|to) be (?:cited|known|referred to)(?: and (?:cited|referred to))? as (?:the )?[‘“](?P<name>[^’”]{4,200}?)[.,]?[’”]"
    r"(?:,? (?:or|and) (?:as )?(?:the )?[‘“](?P<also>[^’”]{3,200}?)[.,]?[’”])?"
)
_PROVIDED = re.compile(r"provided(?:,? in part,?)? that:?")
_REFERRED = re.compile(
    rf"\bThe (?P<name>[A-Z][^,;.“”]{{3,120}}?(?:, [A-Z][^,;.“”]{{2,60}}?){{0,3}}|[A-Z][^;.“”]{{3,120}}? Act of \d{{4}}), "
    rf"referred to in [^;]{{1,200}}?, is (?P<part>(?:div\. [A-Z]+|title [IVXLC]+[A-Z]?)(?:, | )(?:of )?)?"
    rf"(?:act )?(?P<law>Pub\. L\. \d+-\d+|{_DATE}, ch\. \d+[A-Z]?)(?P<rest>[^;]{{0,120}})"
)


_DEFINED = re.compile(  # "the term ‘PHS Act’ means the Public Health Service Act (42 U.S.C. ..."
    r"[Tt]erm [“‘](?P<a1>[A-Z][^”’]{3,60} (?:Act|Code))[”’] means (?:the )?(?P<n1>[A-Z][^;:“”()\[]{5,120}?)(?: [(\[]|[.;])"
    r"|(?P<n2>[A-Z][^;:“”()\[]{5,120}? (?:Act|Code)(?: of \d{4})?) [(\[][^()\[\]]{0,60}?"
    r"[“‘](?:the )?(?P<a2>[A-Z][^”’]{3,60} (?:Act|Code))[”’][)\]]"
)
# First words of a defined name that say nothing outside the text defining it.
_VAGUE = {
    "water",
    "adjustment",
    "settlement",
    "compact",
    "reform",
    "defense",
    "olympic",
    "social",
    "adoption",
    "basic",
    "authorization",
}


_ACRONYM = re.compile(
    r"\b((?:[A-Z][\w.'’-]*,? |and |of |for |the |to |in |on |with |under |& ){2,18}?"
    r"(?:Act|Code|Law)(?: of \d{4}|, \d{4})?)(?:,? \d+ U\.S\.C\.[^()]{1,60})?,? \((?:the )?[“‘\"]?([A-Z][A-Za-z&-]*[A-Z][A-Za-z&-]*)[”’\"]?[,;)]"
)
_MEANS = re.compile(  # "Exchange Act means the Securities Exchange Act of 1934 (15 U.S.C. ..."
    r"(?:^|[.;)] )(?:The )?(?P<a>[A-Z][\w-]*(?: [A-Z][\w-]*){1,4} Act) means (?:the )?"
    r"(?P<n>[A-Z][^;:“”()\[]{5,120}?(?:Act|Act of \d{4}|Act, \d{4}))(?=,? (?:\(|as |\[)|[.;,])"
)


def short_forms(
    text: str, acronyms: Counter[tuple[str, str]], defined: Counter[tuple[str, str]]
) -> None:
    """Count the acronyms and short names a text gives for act names."""
    for m in _ACRONYM.finditer(text):
        acronyms[clean_name(m[1]), m[2]] += 1
    for m in _DEFINED.finditer(text):
        defined[clean_name(m["a1"] or m["a2"]), clean_name(m["n1"] or m["n2"])] += 1


def regulation_forms(
    folder: Path, acronyms: Counter[tuple[str, str]], defined: Counter[tuple[str, str]]
) -> None:
    """Return the same from the Code of Federal Regulations, which abbreviates far more."""
    for path in sorted(folder.glob("ECFR-title*.xml")):
        for line in re.findall(r"<P>(.*?)</P>|<FP[^>]*>(.*?)</FP>", path.read_text("utf-8"), re.S):
            if "Act" not in (raw := line[0] or line[1]):
                continue
            text = strip_tags(raw)
            short_forms(text, acronyms, defined)
            for m in _MEANS.finditer(text):
                defined[clean_name(m["a"]), clean_name(m["n"])] += 1


def opinion_forms(
    folder: Path, acronyms: Counter[tuple[str, str]], defined: Counter[tuple[str, str]]
) -> None:
    """Return the same from court opinions (Caselaw Access Project volumes)."""
    for path in sorted(folder.glob("*.zip")):
        with zipfile.ZipFile(path) as volume:
            for name in sorted(n for n in volume.namelist() if n.startswith("json/")):
                case = json.loads(volume.read(name))
                for opinion in case["casebody"]["opinions"]:
                    short_forms(norm(opinion["text"]), acronyms, defined)


def note_laws(text: str) -> Iterator[tuple[str, str]]:
    """(citation, text of the provision) for every law set out in a note.

    A set-out law starts a paragraph with its citation, "Pub. L. 107-204, title
    I, § 1(a), July 30, 2002, 116 Stat. 745, provided that: ..."; the paragraphs
    up to the next such citation belong to it.
    """
    head, quote = "", ""
    for line in text.split("\n"):
        start = re.match(rf"\[?(?:Pub\. L\. \d+-\d+|(?:Act )?{_DATE}, ch\. \d+)", line)
        stat = re.search(r"\d+A? Stat\. [\d\w, -]+", line)
        if start and stat and "“" not in line[: stat.start()]:
            if head:
                yield head, quote
            head, quote = line[: stat.end()], line[stat.end() :] + "\n"
        else:
            quote += line + "\n"
    if head:
        yield head, quote


def xml_names(
    records: dict[str, list[dict[str, Any]]], table: dict[str, Section]
) -> tuple[list[Act], Counter[tuple[str, str]], Counter[tuple[str, str]]]:
    """Names from short-title provisions and from "referred to in text" notes.

    Also counts acronyms the Code prints after a name, "... Act of 1974 (ERISA)".
    """
    acts: list[Act] = []
    acronyms: Counter[tuple[str, str]] = Counter()
    defined: Counter[tuple[str, str]] = Counter()

    def add(law: str, scope: str, name: str, kind: str, usc: str, date: str) -> None:
        name = clean_name(name)
        if not re.search(  # noqa: SIM102
            r"\b(?:Act|Acts|Amendments?|Law|Code|Resolution|Statutes?|Reauthorization)\b", name
        ):
            if kind == "alias" or not re.search(r"^[A-Z]", name):
                return
        year, number = law_number(law)
        acts.append(Act(law + scope, name, kind, usc, year or date[-4:], number))

    for title, recs in records.items():
        for record in recs:
            keys = [] if record["tag"] == "upper" else _record_sections(title, record, "")
            key = f"{title}:{keys[0]}" if keys and f"{title}:{keys[0]}" in table else ""
            texts = [n[2] for n in record["notes"]]
            for text in [record.get("body", ""), *(t.replace("\n", " ") for t in texts)]:
                short_forms(text, acronyms, defined)
                for m in _REFERRED.finditer(text):
                    law = parse_statement(m["law"], "host")
                    date = re.search(_DATE, m["law"] + m["rest"])
                    if law and date:
                        scope = scope_path(
                            (m["part"] or "") + re.sub(r"§.*", "", m["rest"].split("Stat.")[0])
                        )
                        base = re.search(
                            rf"\(§ ({_SECNUM}) et seq\.\) of (this title|Title \d+)",
                            text[m.end() :][:300],
                        )
                        usc = f"{split_title_ref(base[2], title)}:{base[1]}" if base else ""
                        add(
                            law[0].law,
                            scope,
                            re.sub(r"^the ", "", m["name"]),
                            "alias",
                            usc,
                            date[0],
                        )
            for text in texts:
                for intro, quote in note_laws(text):
                    cited = _CITED_AS.search(quote[:1200])
                    laws = [
                        p for p in parse_statement(intro.split(";")[0], "note") if p.role == "note"
                    ]
                    date = re.search(_DATE, intro)
                    if not cited or not laws or not date:
                        continue
                    lead = re.sub(
                        r"^.*provided(?:,? in part,?)? that:?|^.*?“(?:section|sec\\.) \\d.*?\\. *\n",
                        "",
                        quote[: cited.start()].lower(),
                        flags=re.S,
                    )
                    unit = re.search(
                        r"(?:^\W*|[“.] ?|\n\W*)(?:that )?(?:this|the|sections?) ?(act|division|title|subtitle|part|chapter|section)?",
                        lead,
                    )
                    kind = unit[1] if unit else ""
                    if re.search(r"(?:^|\n)\W*(?:that )?sections? \d[^.]*$", lead):
                        kind = "section"
                    p = laws[0]
                    if kind == "act" or not kind:
                        scope = p.wrap
                    elif kind == "division":
                        scope = p.wrap + (f"/d{p.div}" if p.div else "")
                    elif kind in ("title", "subtitle"):
                        scope = (
                            p.wrap
                            + (f"/d{p.div}" if p.div else "")
                            + (f"/t{p.title}" if p.title else "")
                        )
                    else:
                        continue  # a chapter or section with its own name: too small to cite sections of
                    for n in (cited["name"], cited["also"]):
                        if n:
                            add(p.law, scope, n, "name", key, date[0])
            # The act's own short title section: "This chapter may be cited as the ..."
            if key and record.get("credit") and (own := _CITED_AS.search(record["body"][:600])):
                host = [p for p in parse_credit(record["credit"]) if p.role == "host"]
                lead = record["body"][: own.start()].lower()
                if host and re.search(
                    r"this (?:act|chapter|title|subchapter|division|subtitle)\b", lead
                ):
                    p = host[0]
                    if title == "26":  # FUTA, FICA: cited with Code numbers
                        acts.append(
                            Act(
                                "/us/usc/t26",
                                clean_name(own["name"]),
                                "code",
                                key,
                                p.law.split("/")[3][:4],
                                "ch. 736",
                            )
                        )
                        continue
                    whole = (
                        re.search(r"this (?:act|chapter)\b", lead) and p.section in ("1", "")
                    ) or not p.title
                    scope = (
                        p.wrap
                        + (f"/d{p.div}" if p.div else "")
                        + ("" if whole or not p.title else f"/t{p.title}")
                    )
                    date = re.search(_DATE, record["credit"])
                    if date:
                        for n in (own["name"], own["also"]):
                            if n:
                                add(p.law, scope, n, "name", key, date[0])
    return acts, acronyms, defined


# Written by hand: names that are cited with Code section numbers ("section 365(n)
# of the Bankruptcy Code", "section 706 of the APA"). The id is the part of the Code
# and not the enacting law, whose own section numbers are different ones. Some of
# these names also have a row for the enacting law from the Popular Name Tool.
CODES: tuple[tuple[str, str, str, str, str, str], ...] = (
    # act id, name, first section, year, law, pattern of the sections it covers
    ("/us/usc/t26", "Internal Revenue Code of 1986", "26:1", "1954", "ch. 736", ""),
    ("/us/usc/t26", "Internal Revenue Code of 1954", "26:1", "1954", "ch. 736", ""),
    ("/us/usc/t26", "Internal Revenue Code", "26:1", "1954", "ch. 736", ""),
    ("/us/usc/t11", "Bankruptcy Code", "11:101", "1978", "95-598", ""),
    ("/us/usc/t17", "Copyright Act of 1976", "17:101", "1976", "94-553", ""),
    ("/us/usc/t17", "Copyright Act", "17:101", "1976", "94-553", ""),
    ("/us/usc/t35", "Patent Act", "35:1", "1952", "ch. 950", ""),
    ("/us/usc/t35", "Patent Act of 1952", "35:1", "1952", "ch. 950", ""),
    ("/us/usc/t10/ch47", "Uniform Code of Military Justice", "10:801", "1956", "ch. 1041", ""),
    ("/us/usc/t10/ch47", "UCMJ", "10:801", "1956", "ch. 1041", ""),
    (
        "/us/usc/t5/ch5",
        "Administrative Procedure Act",
        "5:551",
        "1966",
        "89-554",
        r"55[1-9]|70[1-6]",
    ),
    ("/us/usc/t5/ch5", "APA", "5:551", "1966", "89-554", r"55[1-9]|70[1-6]"),
    ("/us/usc/t5/s552", "Freedom of Information Act", "5:552", "1966", "89-554", r"552"),
    ("/us/usc/t5/s552", "FOIA", "5:552", "1966", "89-554", r"552"),
    ("/us/usc/t5/s552a", "Privacy Act of 1974", "5:552a", "1974", "93-579", r"552a"),
    ("/us/usc/t5/s552a", "Privacy Act", "5:552a", "1974", "93-579", r"552a"),
    ("/us/usc/t18/ch96", "RICO", "18:1961", "1970", "91-452", r"196[1-8]"),
    (
        "/us/usc/t18/ch96",
        "Racketeer Influenced and Corrupt Organizations Act",
        "18:1961",
        "1970",
        "91-452",
        r"196[1-8]",
    ),
    (
        "/us/usc/t28/ch171",
        "Federal Tort Claims Act",
        "28:2671",
        "1948",
        "ch. 646",
        r"1346|26[78]\d",
    ),
    ("/us/usc/t28/ch171", "FTCA", "28:2671", "1948", "ch. 646", r"1346|26[78]\d"),
)


# Short names the sources above happen not to print, each with a Federal Register
# document that does (https://www.federalregister.gov/d/<number>, public domain,
# read 2026-12-23): short name, name, document.
FEDERAL_REGISTER_NAMES: tuple[tuple[str, str, str], ...] = (
    ("FCPA", "Foreign Corrupt Practices Act of 1977", "2024-08337"),
    ("PPACA", "Patient Protection and Affordable Care Act", "2026-23237"),
    ("COGSA", "Carriage of Goods by Sea Act", "2018-27181"),
    ("COPPA", "Children's Online Privacy Protection Act of 1998", "2026-07087"),
    ("BHCA", "Bank Holding Company Act of 1956", "2025-13589"),
    ("BHC Act", "Bank Holding Company Act of 1956", "2026-05544"),
    ("DSHEA", "Dietary Supplement Health and Education Act of 1994", "2026-12238"),
    ("PDUFA", "Prescription Drug User Fee Act of 1992", "2025-21692"),
    ("DTSA", "Defend Trade Secrets Act of 2016", "2024-27115"),
    ("CTA", "Corporate Transparency Act", "2026-16576"),
    ("EAA", "Export Administration Act of 1979", "2024-09709"),
    ("BPCIA", "Biologics Price Competition and Innovation Act of 2009", "2024-07105"),
    ("ILSA", "Interstate Land Sales Full Disclosure Act", "2026-05516"),
    ("MMA", "Medicare Prescription Drug, Improvement, and Modernization Act of 2003", "2025-06167"),
)


def acronym_fits(name: str, acronym: str) -> bool:
    """Return true when the capitals of an acronym spell the name.

    Each capital starts a word of the name in order, or follows the last matched
    letter ("SOX" for Sarbanes-Oxley). One capital of four or more may fail.
    """
    letters = [c.lower() for c in acronym if c.isupper()]
    if len(letters) < 3 or "-" in acronym:
        return False
    text = re.sub(r"[^a-z]+", " ", re.sub(r",? (?:of )?\d{4}$", "", name).lower()).strip()
    starts = [m.start() for m in re.finditer(r"\b\w", text)]
    if text[0] != letters[0]:
        return False
    position, missed = 0, 0
    for letter in letters[1:]:
        if text[position + 1 : position + 2] == letter:
            position += 1
            continue
        following = next((i for i in starts if i > position and text[i] == letter), None)
        if following is None:
            missed += 1
        else:
            position = following
    return missed <= (1 if len(letters) >= 4 else 0)


def build_acts(
    popular: Popular,
    records: dict[str, list[dict[str, Any]]],
    table: dict[str, Section],
    work: Path,
    rows: Iterable[tuple[str, str, str, int]],
) -> list[Act]:
    """All acts.tsv rows."""
    by_key: dict[str, dict[str, Act]] = defaultdict(dict)

    def add(act: Act, extra: str = "") -> None:
        slot = by_key[name_key(act.name) + extra]
        old = slot.get(act.act_id)
        if old is None or (act.usc and not old.usc):
            slot[act.act_id] = act

    codes = {name_key(c[1]) for c in CODES if c[0] == "/us/usc/t26"}
    for key, acts in popular.names.items():
        if key not in codes:
            for act in acts:
                add(act)
    for act_id, name, usc, year, number, _ in CODES:
        add(Act(act_id, name, "code", usc, year, number))
    names, acronyms, defined = xml_names(records, table)
    regulation_forms(work / "ecfr", acronyms, defined)
    opinion_forms(work / "opinions", acronyms, defined)
    for kind in ("name", "alias"):  # text notes only fill gaps of the short titles
        known = {k for k, v in by_key.items() if v and (kind == "alias" or k in popular.names)}
        for act in names:
            key = name_key(act.name)
            if act.kind == "code" and kind == "name":
                add(act)
                continue
            if act.kind != kind or key in codes or key in known:
                continue
            laws = {a.act_id for a in by_key[key].values()}
            base = "/".join(act.act_id.split("/")[:5])
            if not any(i == base or i.startswith(base + "/") for i in laws):
                add(act)

    def alias(new: str, known: str) -> None:
        for act in list(by_key.get(name_key(known), {}).values()):
            if name_key(new) != name_key(known):
                add(Act(act.act_id, new, "alias", act.usc, act.year, act.number))

    for _ in range(2):  # an alias may point at an alias
        for name, other in popular.see:
            if name_key(other) in by_key:
                alias(name, other)
            if name_key(name) in by_key:
                alias(other, name)
    for key in list(by_key):  # "Clayton Act (Antitrust)" is cited as "Clayton Act"
        for act in list(by_key[key].values()):
            bare = re.sub(r" \((?!Billy|the )[^()]*\)$", "", act.name)
            if bare != act.name and " " in bare:
                alias(bare, act.name)
    for act in yearless_aliases([a for slot in by_key.values() for a in slot.values()], rows):
        add(act)

    def known_tail(name: str, test: Any = None) -> str:
        """Return the longest end of a phrase that is a known act name."""
        words = name.split(" ")
        for i in range(len(words) - 1):
            candidate = " ".join(words[i:])
            if name_key(candidate) in by_key and (test is None or test(candidate)):
                return candidate
        return ""

    meanings: dict[str, Counter[str]] = defaultdict(Counter)
    for (name, acronym), count in acronyms.items():
        full = known_tail(name, lambda c, a=acronym: acronym_fits(c, a))
        if full:
            meanings[acronym][full] += count
    for (short, name), count in defined.items():
        if name_key(short).split()[0] in _VAGUE or re.match(r"\d|the ", name_key(short)):
            continue
        if full := known_tail(name):
            meanings[short][full] += count
    for short, options in sorted(meanings.items()):
        # One meaning must account for four in five uses.
        votes: Counter[frozenset[str]] = Counter()
        for full, count in options.items():
            votes[frozenset(by_key[name_key(full)])] += count
        ids, top = votes.most_common(1)[0]
        if name_key(short) not in by_key and top * 5 >= sum(votes.values()) * 4:
            alias(
                short,
                max((c, f) for f, c in options.items() if frozenset(by_key[name_key(f)]) == ids)[1],
            )

    for short, name, _ in FEDERAL_REGISTER_NAMES:
        if name_key(name) not in by_key:
            print("unknown act name:", name)
        alias(short, name)

    rs_year = "1874"
    for name in ("Revised Statutes", "Revised Statutes of the United States"):
        add(Act("/us/rs", name, "code", "", rs_year, "R.S."))
    # "Foreign Missions Act: Pub. L. 97-241, title II (22 USC 4301 et seq.)", where
    # that title only added title II to an older act: the sections are numbered in
    # the older act, so the name gets its id too.
    for slot in by_key.values():
        for act in list(slot.values()):
            section = table.get(act.usc)
            if act.kind == "code" or section is None or not section.record:
                continue
            credit = parse_credit(section.record["credit"])
            law = "/".join(act.act_id.split("/")[:5])
            hosts = [p for p in credit if p.role == "host" and p.section]
            if not hosts:
                continue
            host = hosts[-1]
            if (
                law.startswith("/us/act")
                and host.law != law
                and host.law.rpartition("/")[0] == law.rpartition("/")[0]
            ):
                # Same day, other chapter: a slip in the Popular Name Tool.
                new = host.law + act.act_id[len(law) :]
                del slot[act.act_id]
                slot.setdefault(
                    new, Act(new, act.name, act.kind, act.usc, act.year, law_number(new)[1])
                )
                print("chapter corrected:", act.name, act.act_id, "->", new)
                continue
            if host.law != law and any(p.role == "adder" and p.law == law for p in credit):
                new = host.law + host.wrap + (f"/t{host.title}" if host.title else "")
            elif host.law == law and host.wrap and act.act_id == law:
                new = law + host.wrap  # "§ 2[3]": the act is what section 2 contains
                del slot[law]
            else:
                continue
            slot.setdefault(
                new, Act(new, act.name, act.kind, act.usc, act.year, law_number(new)[1])
            )
    out: list[Act] = []
    for slot in by_key.values():
        for act in slot.values():
            usc = act.usc
            section = table.get(usc)
            if usc and section is None:
                usc = ""
            elif section is not None and section.target:
                usc = section.target
            out.append(Act(act.act_id, act.name, act.kind, usc, act.year, act.number))
    return out


# --------------------------------------------------------------------------
# act_sections.tsv
# --------------------------------------------------------------------------

# Tiers, best first. A lower tier is used only when a better one has no row for
# the same section of the same act.
HOST, ENACTS, NOTE, RESTATED, AMENDS, FORMER, DEAD = range(7)


class Row3(NamedTuple):
    """One line of a Table III page."""

    sections: list[tuple[str, str]]  # (wrapping section, section)
    page: tuple[int, ...]
    usc: list[str]  # keys, "/note" added for notes
    status: str


def parse_table3(path: Path, order: dict[str, dict[str, int]]) -> tuple[str, list[Row3]]:
    """Read a Table III page: (law id, rows)."""
    text = path.read_text("utf-8")
    name = path.stem
    a, underscore, b = name.rpartition("_")
    if not underscore:
        return "", []
    if len(a) == 4:
        m = re.search(r'class="textdate">(.*?)</span>', text, re.S)
        date = re.search(_DATE, strip_tags(m[1]) if m else "")
        if not date:
            return "", []
        law = f"/us/act/{iso_date(date[0])}/ch{b}"
    else:
        law = f"/us/pl/{a}/{b}"
    rows: list[Row3] = []
    for tr in re.findall(r'<tr class="table3row.*?</tr>', text, re.S):
        cells = [strip_tags(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        if len(cells) != 5:
            continue
        act, page, title, usc, status = cells
        title = title.replace(" App.", "a")
        keys = _table3_usc(title, usc, order)
        pages = tuple(int(n) for n in re.findall(r"\d+", page.split(",")[0])[:2])
        if act and keys:
            rows.append(Row3(_table3_sections(act), pages, keys, status))
    return law, rows


def table1_current(table1: dict[str, dict[str, list[str]]], title: str, section: str) -> list[str]:
    """Sections of the present title that replaced a former section.

    Table I often lists the parts of a section one by one; their union is the
    answer for the whole section.
    """
    former = table1.get(title, {})
    base, subs = split_ref(section)
    for n in range(len(subs), -1, -1):
        if hit := former.get(_join(base, subs[:n])):
            return hit
    start = _join(base, subs) + "("
    parts = [new for old, news in former.items() if old.startswith(start) for new in news]
    if not parts and subs:
        parts = [new for old, news in former.items() if old.startswith(base + "(") for new in news]
    return list(dict.fromkeys(parts))


def parse_table2(path: Path, order: dict[str, dict[str, int]]) -> list[Row3]:
    """Table II, sections of the Revised Statutes, in the shape of Table III rows."""
    rows: list[Row3] = []
    act = ""
    for tr in re.findall(r"<tr>(.*?)</tr>", path.read_text("utf-8"), re.S):
        cells = [strip_tags(c) for c in re.findall(r"<td.*?</td>", tr, re.S)]
        if len(cells) != 4:
            continue
        act = cells[0] or act
        keys = _table3_usc(cells[1].replace(" App.", "a"), cells[2], order) if cells[1] else []
        if keys:
            rows.append(Row3(_table3_sections(act), (), keys, cells[3]))
    return rows


def _table3_sections(act: str) -> list[tuple[str, str]]:
    act = act.replace(" (", "(")
    act = re.sub(r"\[(\([^\[\]]*)\]", r"\1", act)  # 301[(a)] -> 301(a)
    if m := re.fullmatch(rf"({_SEC1})\[({_SEC1})\](\(.*)", act):  # misnumbered: 4027[4207](a)
        return [("", s) for n in (m[1], m[2]) for s in expand_sections(n + m[3])]
    if m := re.fullmatch(rf"({_SEC1})\[(.*)\]", act):
        return [(m[1], s) for s in expand_sections(m[2])] if re.match(r"\d", m[2]) else []
    if not re.match(r"\d", act) or re.search(r"[\[\]_]|\([^)]*$", act):
        return []
    return [("", s) for s in expand_sections(act)]


def _table3_usc(title: str, text: str, order: dict[str, dict[str, int]]) -> list[str]:
    """Targets of a Table III row; chapter analyses ("prec. 501") give none."""
    text = re.sub(r"\bnt\.? prec\. ([^,]*)", r"\1 nt", text)  # a note before a chapter
    if "prec" in text or not text:
        return []
    known = order.get(title, {})
    out: list[str] = []
    for piece in text.split(", "):
        note = bool(re.search(r" nts?$", piece))
        piece = re.sub(r" nts?$", "", piece)
        ends = piece.split(" to ")
        if len(ends) == 1 and piece not in known and "-" in piece:
            for i, c in enumerate(piece):
                if c == "-" and piece[:i] in known and piece[i + 1 :] in known:
                    ends = [piece[:i], piece[i + 1 :]]
                    break
        if len(ends) == 2 and ends[0] in known and ends[1] in known:
            lo, hi = known[ends[0]], known[ends[1]]
            names = [s for s, i in known.items() if lo <= i <= hi] if lo < hi else ends
        elif len(ends) == 2:
            names = [ends[0], *fill_range(ends[0], ends[1]), ends[1]]
        elif (
            len(ends) == 1
            and piece not in known
            and (m := re.fullmatch(r"(\d+[a-z]*)-(\d+[a-z]*)", piece))
            and (fill := fill_range(m[1], m[2]))
        ):
            names = [m[1], *fill, m[2]]
        else:
            names = ends
        out += [f"{title}:{n}" + ("/note" if note else "") for n in names]
    return out


class ActMap:
    """Collects (act, section) -> USC rows and settles conflicts."""

    def __init__(self, table: dict[str, Section], table1: dict[str, dict[str, list[str]]]) -> None:
        self.table = table
        self.table1 = table1
        # (law + div + wrap, base section) -> section -> tier -> {usc: titles}
        self.data: dict[tuple[str, str], dict[str, dict[int, dict[str, set[str]]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
        )
        self.where: dict[tuple[str, str, str], set[tuple[str, str]]] = defaultdict(set)
        self.divisions: dict[str, set[str]] = defaultdict(set)
        self.hosts: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self.others: dict[str, dict[tuple[str, str], int]] = defaultdict(dict)
        self.added: set[tuple[str, str]] = set()
        self.stats: Counter[str] = Counter()

    def scope(self, p: Provision) -> str:
        """Id of the numbering space a provision belongs to."""
        return p.law + p.wrap + (f"/d{p.div}" if p.div else "")

    def put(self, scope: str, title: str, section: str, usc: str, tier: int) -> None:
        """Store one row under its numbering space."""
        base = split_ref(section)[0]
        self.data[scope, base][section][tier][usc].add(title)
        if tier == RESTATED and base != section:  # restated acts were cut up freely
            self.data[scope, base][base][tier][usc].add(title)

    def current(self, usc: str) -> list[str]:
        """Follow transfers; [] when the Code has no such section."""
        key, slash, rest = usc.partition("/note")
        section = self.table.get(key)
        if section is None:
            return []
        return [(section.target or key) + slash + rest]

    # -- the Code itself --------------------------------------------------

    def add_section(self, section: Section) -> None:
        """Use the source credit, the notes and the repeal descriptions."""
        record = section.record
        if not record:
            return
        key = section.target or section.key
        if section.status == "":
            for p in parse_credit(record["credit"]):
                self._credit(section, key, p)
        for topic, _, lines in record["notes"]:
            text = lines.replace("\n", " ")
            if topic == "historicalAndRevision" and not section.status:
                self._restated(key, text)
            elif topic == "derivation":
                for head, _ in note_laws(lines):
                    for p in parse_statement(head.split(";")[0], "host"):
                        if p.section and p.role == "host" and not section.status:
                            # Title 9 keeps the numbers and text of the act it restates.
                            same = section.key == f"{section.title}:{p.section}"
                            self.put(
                                self.scope(p), p.title, p.section, key, HOST if same else RESTATED
                            )
            elif topic in ("priorProvisions", "amendments"):
                continue
            elif topic == "removalDescription":
                self._removed(section, text)
            elif topic == "codification" and section.status:
                m = re.match(r"Codification Sections?(?: [\w-]+)?, (.*)", text)
                if m and not section.record["id"].count(" "):
                    for p in parse_statement(m[1].split(";")[0], "host"):
                        if p.section and p.role == "host":
                            self.put(
                                self.scope(p),
                                p.title,
                                p.section,
                                key,
                                DEAD if not section.target else RESTATED,
                            )
            elif section.status == "" or section.target:
                self._note(key, lines)

    def _remember(self, p: Provision, key: str) -> None:
        base = split_ref(p.section)[0]
        self.where[p.law, base, key.partition("/note")[0]].add((self.scope(p), p.title))
        if p.div:
            self.divisions[p.law].add(p.div)

    def _credit(self, section: Section, key: str, p: Provision) -> None:
        if not p.section:
            return
        base = split_ref(p.section)[0]
        self._remember(p, key)
        if p.role == "host":
            self.hosts[key].add((p.law, base))
            self.put(
                self.scope(p), p.title, p.section, self._retained(section, key, p.section), HOST
            )
        elif p.role == "adder":
            self.others[key][p.law, base] = ENACTS
            self.added.add((self.scope(p), base))
            self.put(self.scope(p), p.title, p.section, key, ENACTS)
        elif p.role == "former":
            self.others[key].setdefault((p.law, base), FORMER)
            self.put(
                self.scope(p), p.title, p.section, self._retained(section, key, p.section), FORMER
            )
        else:
            self.others[key].setdefault((p.law, base), AMENDS)
            self.put(self.scope(p), p.title, p.section, key, AMENDS)

    @staticmethod
    def _retained(section: Section, key: str, act_section: str) -> str:
        """Target path of ``2(a)`` when the Code section kept its "(a)"."""
        subs = "/".join(split_ref(act_section)[1])
        return f"{key}/{subs}" if subs and subs in section.subs else key

    def _removed(self, section: Section, text: str) -> None:
        m = re.match(rf"Section(?: ({_SECNUM}))?, (.*)", text)
        if not m:
            return
        key = f"{section.title}:{m[1]}" if m[1] and section.title[-1] != "a" else section.key
        see = list(_SEE.finditer(text))
        targets = []
        # "See section" is a restatement only when it points into a positive law title.
        if see and split_title_ref(see[-1]["title"], section.title.rstrip("a")) in POSITIVE_LAW:
            t = split_title_ref(see[-1]["title"], section.title.rstrip("a"))
            targets = [f"{t}:{s}" for s in section_list(see[-1]["to"])]
        for p in parse_statement(m[2].split(";")[0], "host"):
            if p.role != "host" or not p.section:
                continue
            self._remember(p, key)
            for target in targets:
                for usc in self.current(target):
                    self.put(self.scope(p), p.title, p.section, usc, RESTATED)
            known = self.table.get(key)
            if known is not None and known.status and not known.target:
                self.put(self.scope(p), p.title, p.section, key, DEAD)

    def _note(self, key: str, text: str) -> None:
        for head, quote in note_laws(text):
            for p in parse_statement(head.split(";")[0], "note"):
                if p.role != "note":
                    continue
                sections = (
                    [p.section]
                    if p.section
                    else re.findall(r"“(?:SEC\.|SECTION|Sec\.) (\d+[A-Z]?)\.\s", quote)
                )
                for section in sections:  # without a section the note sets out the whole act
                    q = p._replace(section=section)
                    self._remember(q, key)
                    self.put(self.scope(q), q.title, section, key + "/note", NOTE)

    def _restated(self, key: str, text: str) -> None:
        """Revision notes of positive law titles name the act sections they restate."""
        for m in re.finditer(
            rf"\d+(?: App\.)?:[^ .]+(?: \([^)]*\))*\.? ?(?=(?:Pub\. L\. \d|{_DATE}, ch\. ))", text
        ):
            statement = re.split(r";|Stat\.", text[m.end() : m.end() + 400])[0]
            for p in parse_statement(statement, "host"):
                if p.section and p.role == "host":
                    self._remember(p, key)
                    self.put(self.scope(p), p.title, p.section, key, RESTATED)

    # -- Table III --------------------------------------------------------

    def add_table3(self, law: str, rows: list[Row3], pages: dict[str, tuple[int, ...]]) -> None:
        """Use one Table III page; ``pages`` gives the first page of each division."""
        starts = sorted((p, d) for d, p in pages.items() if len(p) == 1)
        multi = len(self.divisions[law] | set(pages)) > 1
        for row in rows:
            if len(row.sections) > 1 and len(row.usc) > 1:
                if len(row.sections) != len(row.usc):
                    self.stats["table3 lists of unequal length, skipped"] += 1
                    continue
                pairs = list(zip(row.sections, row.usc, strict=True))
            else:
                pairs = [(s, u) for s in row.sections for u in row.usc]
            for (wrap, section), usc in pairs:
                self._table3_row(law, wrap, section, usc, row, starts, multi)

    def _table3_row(
        self,
        law: str,
        wrap: str,
        section: str,
        usc: str,
        row: Row3,
        starts: Sequence[tuple[tuple[int, ...], str]],
        multi: bool,
    ) -> None:
        base = split_ref(section)[0]
        note = usc.endswith("/note")
        title, _, number = usc.removesuffix("/note").partition(":")
        if row.status.startswith("Rev. T"):
            targets = [
                (c, RESTATED)
                for t in table1_current(self.table1, title, number)
                for c in self.current(t)
            ]
        elif row.status:
            key = usc.removesuffix("/note")
            known = self.table.get(key)
            live = known is not None and known.status == "" and not known.target
            laws = {h[0] for h in self.hosts[key]} | {h[0] for h in self.others[key]}
            if known is None or (live and not note and law not in laws):
                # The number may belong to another provision by now.
                self.stats["table3 repealed rows on a live section, skipped"] += 1
                return
            targets = [((known.target or key) + ("/note" if note else ""), DEAD)]
        else:
            targets = [(t, NOTE if note else ENACTS) for t in self.current(usc)]
            if not targets:
                self.stats["table3 target unknown, skipped"] += 1
        for target, tier in targets:
            plain = target.removesuffix("/note")
            if tier == ENACTS:
                held = self.others[plain].get((law, base))
                if (law, base) in self.hosts[plain]:
                    tier = HOST
                elif held is not None:
                    tier = held
                elif any(h[0] == law for h in self.hosts[plain]):
                    tier = FORMER  # the act section now has another number
                elif self.hosts[plain] or self.others[plain]:
                    tier = AMENDS if self.hosts[plain] else ENACTS
            places = self.where.get((law, base, plain), set())
            if wrap:
                scopes = places or {(law + section_path(wrap), "")}
            elif places:
                scopes = places
            elif multi:
                div = ""
                if len(row.page) == 1:
                    for start, d in starts:
                        if start <= row.page:
                            div = d
                self.stats["table3 division by page" if div else "table3 division unknown"] += 1
                scopes = {(law + (f"/d{div}" if div else ""), "")}
            else:
                scopes = {(law, "")}
            if tier in (HOST, FORMER):
                known = self.table.get(plain)
                if known is not None:
                    target = self._retained(known, target, section)
            for scope, act_title in scopes:
                self.put(scope, act_title, section, target, tier)

    # -- result -----------------------------------------------------------

    def rows(self) -> Iterator[tuple[str, str, str, int]]:
        """Return final rows: best tier per section, parents filled in, redundancy removed."""
        for (scope, base), sections in self.data.items():
            titles = {
                t
                for tiers in sections.values()
                for tier in (HOST, ENACTS)
                for ts in tiers.get(tier, {}).values()
                for t in ts
                if t
            }
            groups: dict[str, dict[str, dict[int, set[str]]]] = defaultdict(
                lambda: defaultdict(dict)
            )
            for section, tiers in sections.items():
                for tier, targets in tiers.items():
                    for usc, ts in targets.items():
                        # Titles of one law sometimes restart the numbering.
                        names = {t for t in ts if t in titles} if len(titles) > 1 else set()
                        for t in names or {""}:
                            suffix = f"/t{t}" if t else ""
                            groups[scope + suffix][section].setdefault(tier, set()).add(usc)
            for act_id, group in groups.items():
                yield from self._settle(act_id, base, group)

    def _settle(
        self, act_id: str, base: str, group: dict[str, dict[int, set[str]]]
    ) -> Iterator[tuple[str, str, str, int]]:
        best: dict[str, tuple[int, set[str]]] = {}
        for section, tiers in group.items():
            tier = min(tiers)
            chosen = set(tiers[tier])
            if tier == HOST:
                chosen |= tiers.get(ENACTS, set())
            whole = {c.split("/")[0] for c in chosen if "/" in c and not c.endswith("/note")}
            best[section] = (tier, {c for c in chosen if c not in whole})
        # Amending parts of a law: the parts are listed down to "201(a)" only.
        for section in [k for k, v in best.items() if v[0] == AMENDS]:
            _, subs = split_ref(section)
            if len(subs) > 1:
                short = _join(base, subs[:1])
                held = best.setdefault(short, (AMENDS, set()))
                if held[0] == AMENDS:
                    held[1].update(best[section][1])
                del best[section]
        for section, (tier, targets) in best.items():
            _, subs = split_ref(section)
            parent = None
            for n in range(len(subs) - 1, -1, -1):
                parent = best.get(_join(base, subs[:n]))
                if parent:
                    rest = subs[n:]
                    break
            if parent and tier >= AMENDS and parent[0] < RESTATED:
                self.stats["amending, former or dead parts of a codified section, dropped"] += 1
                continue
            if parent and targets == {
                p + "".join("/" + r for r in rest) for p in parent[1] if "/note" not in p
            }:
                continue
            for usc in targets:
                fixed = tier in (ENACTS, RESTATED, AMENDS) and (act_id, base) in self.added
                fixed = fixed or tier in (RESTATED, AMENDS)
                yield act_id, section, usc + ("/" if fixed and "/" not in usc else ""), tier


def yearless_aliases(acts: list[Act], rows: Iterable[tuple[str, str, str, int]]) -> list[Act]:
    """ "Foreign Assistance Act" for the one act of several years that is codified.

    Given only when no act bears the bare name and one law has at least 20
    codified sections and ten times those of any other law with that name.
    """  # noqa: D210
    size: Counter[str] = Counter()
    for act_id, _, _, tier in rows:
        if tier in (HOST, ENACTS):
            size[act_id] += 1
    ids = sorted(size)
    known = {name_key(a.name) for a in acts}
    groups: dict[str, dict[str, Act]] = defaultdict(dict)
    for act in acts:
        bare = re.sub(r",? (?:of )?\d{4}$", "", act.name)
        if (
            bare != act.name
            and act.kind == "name"
            and " " in bare
            and name_key(bare) not in known
            and not bare.endswith(("Year", "Years", "Congress"))
        ):
            groups[name_key(bare)][act.act_id] = Act(
                act.act_id, bare, "alias", act.usc, act.year, act.number
            )

    def codified(act_id: str) -> int:
        start = bisect_left(ids, act_id)
        total = 0
        while start < len(ids) and ids[start].startswith(act_id):
            if ids[start][len(act_id) :][:1] in ("", "/"):
                total += size[ids[start]]
            start += 1
        while not total and act_id.count("/") > 4:
            act_id = act_id.rsplit("/", 1)[0]
            total = size[act_id]
        return total

    out: list[Act] = []
    for options in groups.values():
        ranked = sorted(options.values(), key=lambda a: (-codified(a.act_id), a.act_id))
        top = codified(ranked[0].act_id)
        if len(ranked) == 1 or (
            top >= 20 and all(codified(a.act_id) * 10 <= top for a in ranked[1:])
        ):
            out.append(ranked[0])
    return out


def build(
    work: Path, xml: Path, popular_path: Path, table1_path: Path, table2_path: Path, out: Path
) -> None:
    """Build the three tables."""
    records = load_records(work, xml)
    table1 = parse_table1(table1_path)
    table = build_usc(records, table1)
    popular = Popular(popular_path)

    order: dict[str, dict[str, int]] = defaultdict(dict)
    for title, recs in records.items():
        for record in recs:
            if record["tag"] == "section" and title[-1] != "a":
                for s in _record_sections(title, record, ""):
                    order[title].setdefault(s, len(order[title]))
    for section in table.values():
        if section.title[-1] == "a":
            order[section.title].setdefault(section.section, len(order[section.title]))

    mapping = ActMap(table, table1)
    for section in sorted(table.values(), key=lambda s: s.key):
        mapping.add_section(section)
    mapping.add_table3("/us/rs", parse_table2(table2_path, order), {})
    pages = 0
    for path in sorted((work / "table3").glob("*.html")):
        law, rows = parse_table3(path, order)
        if rows:
            pages += 1
            mapping.add_table3(law, rows, popular.div_pages.get(law, {}))
    tiered = set(mapping.rows())
    unknown = {r for r in tiered if r[2].split("/")[0] not in table}
    print("targets that are not in the Code, dropped", len(unknown), sorted(unknown)[:5])
    tiered -= unknown
    result = {r[:3] for r in tiered}
    acts = build_acts(popular, records, table, work, tiered)
    write_table(work / "tiers.tsv.gz", [(*r[:3], str(r[3])) for r in tiered])  # for measure only

    for code, covered in sorted({(c[0], c[5]) for c in CODES}):
        title = code.split("/")[3][1:]
        for section in table.values():
            if section.title != title or section.status in ("reserved", "omitted"):
                continue
            number = section.section
            if covered and not re.fullmatch(covered, number):
                continue
            if code.endswith("/ch47"):
                m = re.match(r"(?:Art\.|Article) (\d+[a-z]?)\.", section.heading)
                if not m or not 801 <= int(re.match(r"\d+", number)[0]) <= 946:  # type: ignore[index]
                    continue
                number = m[1]
            result.add((code, number, section.target or section.key))

    print(
        "usc",
        write_table(
            out / "usc.tsv.gz",
            [(s.title, s.section, s.status, s.target, s.heading) for s in table.values()],
        ),
    )
    print(
        "acts",
        write_table(
            out / "acts.tsv.gz", [(a.act_id, a.name, a.kind, a.usc, a.year, a.number) for a in acts]
        ),
    )
    print("act_sections", write_table(out / "act_sections.tsv.gz", result))
    print("table3 pages with rows", pages, dict(mapping.stats))
    print("status", Counter(s.status for s in table.values()))
    print(
        "moved without target",
        sum(s.status in ("transferred", "renumbered") and not s.target for s in table.values()),
    )
    print("kinds", Counter(a.kind for a in acts))
    print("bytes", {p.name: p.stat().st_size for p in out.glob("*.gz")})


# --------------------------------------------------------------------------
# Lookup and measurement
# --------------------------------------------------------------------------


class Resolver:
    """Reference lookup over the built tables."""

    def __init__(self, data: Path) -> None:
        self.ids: dict[str, dict[str, None]] = defaultdict(dict)
        self.yearless: dict[str, dict[str, None]] = defaultdict(dict)
        for act_id, name, *_ in read_table(data / "acts.tsv.gz"):
            key = name_key(name)
            self.ids[key][act_id] = None
            self.yearless[re.sub(r" (?:of )?\d{4}$", "", key)][act_id] = None
        self.sections: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for act_id, section, usc in read_table(data / "act_sections.tsv.gz"):
            self.sections[act_id][section].append(usc)
        self.sorted_ids = sorted(self.sections)
        self.used: list[tuple[str, str, str]] = []
        self.status: dict[str, str] = {}
        self.moved = {
            f"{t}:{s}": target for t, s, _, target, _ in read_table(data / "usc.tsv.gz") if target
        }
        self.status = {f"{t}:{s}": status for t, s, status, *_ in read_table(data / "usc.tsv.gz")}

    def acts(self, name: str) -> list[str]:
        """Act ids of a name; a missing or extra year is forgiven when unambiguous."""
        key = name_key(name)
        if key in self.ids:
            return list(self.ids[key])
        bare = re.sub(r" (?:of )?\d{4}$", "", key)
        if bare != key and bare in self.ids:
            return list(self.ids[bare])
        found = list(self.yearless.get(key, {}))
        return found if len({"/".join(f.split("/")[:5]) for f in found}) == 1 else []

    def _prefix(self, act_id: str, base: str, subs: list[str]) -> list[str]:
        table = self.sections.get(act_id)
        for n in range(len(subs), -1, -1) if table else ():
            if hit := table.get(_join(base, subs[:n])):  # type: ignore[union-attr]
                self.used = [(act_id, _join(base, subs[:n]), h) for h in hit]
                rest = "".join("/" + s for s in subs[n:])
                return [
                    h if h.endswith("/note") else h[:-1] if h.endswith("/") else h + rest
                    for h in hit
                ]
        return []

    def _parts(self, act_id: str, base: str) -> list[str]:
        table = self.sections.get(act_id, {})
        hits = [(act_id, s, u) for s in table if s.startswith(base + "(") for u in table[s]]
        self.used = hits
        return list(dict.fromkeys(u if u.endswith("/note") else u.split("/")[0] for *_, u in hits))

    def resolve(self, act_id: str, section: str) -> list[str]:
        """USC targets of a section of an act."""
        base, subs = split_ref(section)
        ups = [act_id]
        while ups[-1].count("/") > (4 if act_id.startswith(("/us/pl", "/us/act")) else 2):
            ups.append(ups[-1].rsplit("/", 1)[0])
        start = bisect_left(self.sorted_ids, act_id + "/")
        downs = []
        while start < len(self.sorted_ids) and self.sorted_ids[start].startswith(act_id + "/"):
            downs.append(self.sorted_ids[start])
            start += 1
        finders: tuple[Callable[[str], list[str]], ...] = (
            lambda i: self._prefix(i, base, subs),
            lambda i: self._parts(i, base),
        )
        for find in finders:
            for up in ups:
                if hit := find(up):
                    return hit
            if hit := [h for d in downs for h in find(d)]:
                return hit
        return []

    def current(self, usc: str) -> str:
        """Follow a transfer."""
        key, slash, rest = usc.partition("/")
        return self.moved.get(key, key) + slash + rest


_UNIT = r"(?:[Ss]ubsection|[Pp]aragraph|[Ss]ubparagraph|[Cc]lause|[Ss]ubclause)"
_PAIR = re.compile(
    rf"(?:\b{_UNIT} (?P<sub>{_SUB}) of )?\b[Ss]ection (?P<sec>{_SEC1}) of (?:[Tt]itle [IVXLC]+[A-Z]? of )?(?:the )?"
    r"(?P<name>[A-Z0-9][^;:“”\[\]()§]{2,160}?(?: \([A-Za-z][^()]{1,30}\)[^;:“”\[\]()§]{0,60}?)?),? "
    r"(?:\((?:Public Law \d+-\d+[,;] )?|\[(?:Pub\. L\. \d+-\d+[,;] )?)"
    rf"(?P<title>\d+) U\.S\.C\. (?P<usc>{_SEC1})(?P<note> note)?[)\]]"
)
_NAME_END = r"\b(?:Act|Acts|Code|Law|Amendments|Statutes|Resolution)\b"


def extract_pairs(records: dict[str, list[dict[str, Any]]]) -> list[tuple[str, str, str, str]]:
    """(quote, act section, act name, usc as printed) wherever the Code states both.

    Left out: names that only a definition nearby explains ("the Act", "the 1934
    Act"), acts named by their date, and the last member of a list of sections,
    whose parenthesis may belong to another member.
    """
    found: dict[tuple[str, str, str], str] = {}
    for recs in records.values():
        for record in recs:
            for text in [
                record.get("body", ""),
                *(n[2].replace("\n", " ") for n in record["notes"]),
            ]:
                for m in _PAIR.finditer(text):
                    name = re.sub(
                        r",? (?:as (?:so )?amended|\d+ Stat\.).*", "", clean_name(m["name"])
                    )
                    if not re.search(_NAME_END, name) or re.fullmatch(
                        r"(?:\d+ |Reform |such |said )?(?:Act|Code|Law)(?: of \d{4})?|.*\bof such Act|.*\b[Ss]ection .*"
                        r"|.*\bPublic Law\b.*|Act (?:approved |entitled )?.*|.*\bTitle \d+\b.*",
                        name,
                    ):
                        continue
                    if re.search(
                        rf"[Ss]ections? [^ ]+(?:, (?:and |or )?| and | or )(?:{_UNIT} [^ ]+ of )?$",
                        text[max(0, m.start() - 60) : m.start()],
                    ):
                        continue
                    base, subs = split_ref(m["usc"])
                    usc = f"{m['title']}:{'/'.join([base, *subs])}" + ("/note" if m["note"] else "")
                    quote = clean_name(text[max(0, m.start() - 110) : m.end()])
                    found.setdefault((m["sec"] + (m["sub"] or ""), name, usc), quote)
    return sorted((q, *k) for k, q in found.items())


def present_day(
    resolver: Resolver, table1: dict[str, dict[str, list[str]]], quote: str, usc: str
) -> list[str]:
    """Where a printed citation is today: transfers and, for old text, Table I.

    Revised titles reuse numbers, so Table I is used only when the quote speaks
    of replaced text or the section printed is not in the Code now.
    """
    key, _, rest = usc.partition("/")
    title, _, section = key.partition(":")
    now = resolver.current(usc)
    old = re.search(
        r"substituted|in the original|struck out|former|for “?\"?section",
        quote[: quote.rfind("section")],
    )
    if not old and resolver.status.get(key) == "":
        return [now]
    subs = rest.split("/") if rest and rest != "note" else []
    # "section 306108 of title 54" substituted for "section 106 of the ... Act"
    said = [
        f"{m[2]}:{split_ref(m[1])[0]}"
        for m in re.finditer(rf"sections? ({_SEC1}) of title (\d+)", quote)
    ]
    return (table1_current(table1, title, _join(section, subs)) or [now]) + (said if old else [])


def judge(resolver: Resolver, section: str, name: str, want: list[str]) -> tuple[str, list[str]]:
    """Outcome of one pair: exact, section, wrong, no_act, no_section."""
    ids = resolver.acts(name)
    if not ids:
        return "no_act", []
    got = [u for i in ids for u in resolver.resolve(i, section)]
    if not got:
        return "no_section", []
    if set(want) & set(got):
        return "exact", got
    if {w.split("/")[0] for w in want} & {g.split("/")[0] for g in got}:
        return "section", got
    return "wrong", got


def measure(work: Path, table1_path: Path, data: Path, evaluation: Path) -> None:
    """Extract the pairs, write the sample and report how the tables do."""
    records = {
        p.stem: json.loads(p.read_text("utf-8")) for p in sorted((work / "ext").glob("usc*.json"))
    }
    table1 = parse_table1(table1_path)
    pairs = extract_pairs(records)
    resolver = Resolver(data)
    tier_of = {(a, s, u): int(t) for a, s, u, t in read_table(work / "tiers.tsv.gz")}
    names = ("host", "enacts", "note", "restated", "amends", "former", "dead")
    by_tier: dict[str, Counter[str]] = defaultdict(Counter)
    counts: Counter[str] = Counter()
    several = moved = 0
    kept: list[tuple[str, str, str, str]] = []
    lines: list[str] = []
    for quote, section, name, usc in pairs:
        want = present_day(resolver, table1, quote, usc)
        moved += want != [usc]
        resolver.used = []
        kind, got = judge(resolver, section, name, want)
        counts[kind] += 1
        several += len({g.split("/")[0] for g in got}) > 1
        tier = min((tier_of.get(u, 0) for u in resolver.used), default=0)
        if got:
            by_tier[names[tier]][kind] += 1
        if len(want) == 1:
            kept.append((quote, section, name, want[0]))
        if kind != "exact":
            lines.append(
                "\t".join(
                    [kind, section, name, ",".join(want), ",".join(got[:6]), names[tier], quote]
                )
            )
    total = len(pairs)
    good = counts["exact"] + counts["section"]
    resolved = good + counts["wrong"]
    print(f"pairs {total}; printed citation since moved: {moved}")
    print(
        f"resolved {resolved} ({resolved / total:.1%}); right section {good / resolved:.2%} of those;"
    )
    print(
        f"right to the last level {counts['exact'] / resolved:.2%}; more than one section returned: {several}"
    )
    print(dict(counts))
    for tier_name, c in by_tier.items():
        print(f"  {tier_name:9}", dict(c))
    (work / "failures.tsv").write_text("\n".join(lines) + "\n", "utf-8")
    if len(kept) > MAX_PAIRS:
        kept = random.Random(SEED).sample(kept, MAX_PAIRS)
    print("written", write_table(evaluation / "act_pairs_usc.tsv.gz", kept))


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("command", choices=("fetch", "build", "measure"))
    parser.add_argument("--work", type=Path, required=True, help="cache folder")
    parser.add_argument("--xml", type=Path, help="folder with usc01.xml ...")
    parser.add_argument("--popular", type=Path, help="saved Popular Name Tool page")
    parser.add_argument("--table1", type=Path, help="saved usctable1.html")
    parser.add_argument("--table2", type=Path, help="saved usctable2.html")
    here = Path(__file__).resolve().parent.parent
    parser.add_argument("--out", type=Path, default=here / "data")
    parser.add_argument("--eval", type=Path, default=here / "eval")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.work, args.popular)
    elif args.command == "build":
        build(args.work, args.xml, args.popular, args.table1, args.table2, args.out)
    else:
        measure(args.work, args.table1, args.out, args.eval)


if __name__ == "__main__":
    main()
