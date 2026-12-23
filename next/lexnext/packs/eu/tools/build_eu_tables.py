# ruff: noqa: D103, D401, E501, PLR0915, RUF001
#!/usr/bin/env python3
"""Rebuild data/eu_acts.json.gz and data/eu_cases.json.gz from Cellar.

    python3 tools/build_eu_tables.py               # download (or reuse the cache) and write both tables
    python3 tools/build_eu_tables.py --check-names # check every CELEX and title in data/eu_names.toml

Source: the SPARQL endpoint of the EU Publications Office. Standard library only.
Raw answers are cached in /tmp/eu-cache; delete that folder to take a new snapshot.
The same cached answers always give byte-identical tables.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import gzip
import hashlib
import json
import re
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

ENDPOINT = "https://publications.europa.eu/webapi/rdf/sparql"
USER_AGENT = "law-tables-builder/1.0"
CACHE = Path("/tmp/eu-cache")
DATA = Path(__file__).resolve().parent.parent / "data"
PREFIX = "PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>\nPREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
LANG = "http://publications.europa.eu/resource/authority/language/"
FIRST_YEAR = 1951
WORKERS = 3
PAUSE = 0.3  # seconds each worker rests after a download

# Sector 3 letters. R regulation, L directive, D decision, H recommendation, F framework decision,
# E common foreign policy act, S and K ECSC decision and recommendation, O ECB guideline, Q internal rules.
ACT_TYPES = "RLDHFESKOQ"
# Sector 6. CJ/TJ/FJ judgments, CO/TO/FO orders, CC/TC opinions and CP views of Advocates General,
# CV opinions of the Court, CD review decisions, CX rulings, CS garnishee orders, CT/TT third-party proceedings.
CASE_TYPES = (
    "CJ",
    "CO",
    "CC",
    "CP",
    "CV",
    "CD",
    "CS",
    "CT",
    "CX",
    "TJ",
    "TO",
    "TC",
    "TT",
    "FJ",
    "FO",
)

Row = dict[str, str]


# ------------------------------------------------------------------ download


def query(sparql: str) -> list[Row]:
    path = CACHE / (hashlib.sha256(sparql.encode()).hexdigest()[:24] + ".json")
    if path.exists():
        answer = json.loads(path.read_text(encoding="utf-8"))
    else:
        body = urllib.parse.urlencode({"query": PREFIX + sparql}).encode()
        headers = {"Accept": "application/sparql-results+json", "User-Agent": USER_AGENT}
        for attempt in range(6):
            try:
                request = urllib.request.Request(ENDPOINT, data=body, headers=headers)
                with urllib.request.urlopen(request, timeout=180) as response:
                    answer = json.loads(response.read())
                break
            except (OSError, ValueError) as error:
                print(f"retry {attempt + 1}: {error}", file=sys.stderr)
                time.sleep(3 * 2**attempt)
        else:
            raise SystemExit("the endpoint kept failing; run again to resume from the cache")
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(answer), encoding="utf-8")
        temporary.replace(path)
        time.sleep(PAUSE)
    return [{k: v["value"] for k, v in row.items()} for row in answer["results"]["bindings"]]


def _works(sector: int, kind: str, year: int) -> str:
    return (
        f'?w cdm:resource_legal_id_sector "{sector}"^^xsd:string ; cdm:resource_legal_type "{kind}"^^xsd:string ; '
        f'cdm:resource_legal_year "{year}"^^xsd:gYear ; cdm:resource_legal_id_celex ?c .'
    )


def acts_query(kind: str, year: int) -> str:
    return (
        "SELECT DISTINCT ?c ?e ?f ?rt ?d WHERE { "
        + _works(3, kind, year)
        + " OPTIONAL{?w cdm:resource_legal_eli ?e} OPTIONAL{?w cdm:resource_legal_in-force ?f}"
        + " OPTIONAL{?w cdm:work_has_resource-type ?rt} OPTIONAL{?w cdm:work_date_document ?d} } ORDER BY ?c"
    )


def cases_query(kind: str, year: int) -> str:
    return (
        "SELECT DISTINCT ?c ?e ?rt ?d WHERE { "
        + _works(6, kind, year)
        + " OPTIONAL{?w cdm:case-law_ecli ?e} OPTIONAL{?w cdm:work_has_resource-type ?rt}"
        + " OPTIONAL{?w cdm:work_date_document ?d} } ORDER BY ?c"
    )


def names_query(kind: str, year: int, language: str) -> str:
    return (
        "SELECT DISTINCT ?c ?i ?n ?alt WHERE { "
        + _works(6, kind, year)
        + f" ?x cdm:expression_belongs_to_work ?w ; cdm:expression_uses_language <{LANG}{language}> ."
        + " OPTIONAL{?x cdm:expression_case-law_identifier_case ?i} OPTIONAL{?x cdm:expression_case-law_parties ?n}"
        + " OPTIONAL{?x cdm:expression_title_alternative ?alt} } ORDER BY ?c"
    )


def stray_acts_query() -> str:
    """A handful of works store their sector as a literal that the typed pattern does not match."""
    return (
        'SELECT DISTINCT ?c ?e ?f ?rt ?d WHERE { ?w cdm:resource_legal_id_sector "3" ; cdm:resource_legal_id_celex ?c .'
        " OPTIONAL{?w cdm:resource_legal_eli ?e} OPTIONAL{?w cdm:resource_legal_in-force ?f}"
        " OPTIONAL{?w cdm:work_has_resource-type ?rt} OPTIONAL{?w cdm:work_date_document ?d} } ORDER BY ?c"
    )


def total_query(sector: int, letters: str) -> str:
    """Every CELEX number of a shape, whatever the other fields say. An independent check of completeness."""
    return (
        "SELECT (SUBSTR(STR(?c), 2, 4) AS ?y) (COUNT(DISTINCT STR(?c)) AS ?n) "
        "WHERE { ?w cdm:resource_legal_id_celex ?c "
        f'FILTER(REGEX(STR(?c), "^{sector}[0-9]{{4}}{letters}[0-9]{{4}}"))'
        " } GROUP BY SUBSTR(STR(?c), 2, 4) ORDER BY ?y"
    )


def snapshot_date() -> str:
    path = CACHE / "snapshot.txt"
    if not path.exists():
        path.write_text(datetime.datetime.now(datetime.UTC).date().isoformat(), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip()


def download(queries: Iterable[str]) -> list[list[Row]]:
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(query, queries))


def check_totals(sector: int, letters: str, seen: set[str]) -> None:
    here = Counter(celex[1:5] for celex in seen)
    for row in query(total_query(sector, letters)):
        if int(row["n"]) != here[row["y"]]:
            print(
                f"warning: {letters} {row['y']}: {here[row['y']]} downloaded, {row['n']} in Cellar",
                file=sys.stderr,
            )


# ------------------------------------------------------------------ encoding helpers


def ranges(numbers: list[int]) -> str:
    """[1, 2, 3, 7] -> "1-3,7"."""
    parts: list[str] = []
    start = previous = numbers[0]
    for number in [*numbers[1:], None]:
        if number is not None and number == previous + 1:
            previous = number
            continue
        parts.append(str(start) if start == previous else f"{start}-{previous}")
        if number is not None:
            start = previous = number
    return ",".join(parts)


def runs(symbols: list[str]) -> str:
    """["a", "a", "b"] -> "a2b". Symbols are single characters that are not digits."""
    out: list[str] = []
    i = 0
    while i < len(symbols):
        j = i
        while j < len(symbols) and symbols[j] == symbols[i]:
            j += 1
        out.append(symbols[i] + (str(j - i) if j - i > 1 else ""))
        i = j
    return "".join(out)


def day_deltas(dates: list[str | None]) -> list[int | None]:
    """Days since the previous date in the list; the first counts from 1950-01-01. None stays None."""
    previous = datetime.date(1950, 1, 1).toordinal()
    out: list[int | None] = []
    for date in dates:
        if date is None:
            out.append(None)
            continue
        day = datetime.date.fromisoformat(date).toordinal()
        out.append(day - previous)
        previous = day
    return out


def write(name: str, table: dict[str, object]) -> None:
    text = json.dumps(table, ensure_ascii=False, separators=(",", ":")) + "\n"
    path = DATA / name
    path.write_bytes(gzip.compress(text.encode("utf-8"), 9, mtime=0))
    print(f"{path.name}: {path.stat().st_size:,} bytes, {table['counts']}")


def tail(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


# ------------------------------------------------------------------ acts

ACT = re.compile(r"3(\d{4})([A-Z])(\d{4,5})((?:\(\d+\))?|P\d+)")


def form_of(uris: set[str]) -> str:
    """One resource type per act. Three acts carry two; a real type beats "corrigendum" or "information"."""
    return min(
        map(tail, uris), key=lambda form: (form in {"CORRIGENDUM", "INFO"}, form), default=""
    )


def build_acts() -> None:
    last_year = int(snapshot_date()[:4])
    jobs = [(kind, year) for kind in ACT_TYPES for year in range(FIRST_YEAR, last_year + 1)]
    seen: set[str] = set()
    acts: dict[str, dict[str, set[str]]] = {}
    for rows in download([*(acts_query(*job) for job in jobs), stray_acts_query()]):
        for row in rows:
            celex = row["c"]
            seen.add(celex)
            if not ACT.fullmatch(celex):
                continue  # corrigenda, R(01) and so on
            fields = acts.setdefault(celex, defaultdict(set))
            for key in ("e", "f", "rt", "d"):
                if key in row:
                    fields[key].add(row[key])
    check_totals(3, f"[{ACT_TYPES}]", seen)

    form_counts = Counter(form_of(f["rt"]) for f in acts.values() if f["rt"])
    forms = {
        form: chr(ord("a") + i) if i < 26 else chr(ord("A") + i - 26)
        for i, (form, _) in enumerate(sorted(form_counts.items(), key=lambda x: (-x[1], x[0])))
    }
    groups: dict[str, dict[str, dict[str, object]]] = {}
    exceptions: dict[str, str] = {}
    keyed = defaultdict(list)
    for celex in acts:
        year, letter, digits, suffix = ACT.fullmatch(celex).groups()  # type: ignore[union-attr]
        keyed[letter, year, f"{len(digits)}" if not suffix else "x"].append(
            (int(digits), suffix, celex)
        )
    for letter, year, width in sorted(keyed):
        members = sorted(keyed[letter, year, width])
        fields_of = [acts[celex] for _, _, celex in members]
        form = [form_of(f["rt"]) for f in fields_of]
        groups.setdefault(letter, {})[f"{year}:{width}"] = {
            "n": ranges([n for n, _, _ in members])
            if width != "x"
            else " ".join(celex[6:] for _, _, celex in members),
            "f": runs([forms[x] if x else "-" for x in form]),
            "v": runs([{"1": "y", "0": "n"}.get(max(f["f"], default=""), "-") for f in fields_of]),
            "d": day_deltas([min(f["d"], default=None) for f in fields_of]),
        }
        for (number, _, celex), fields, kind in zip(members, fields_of, form, strict=True):
            eli = min(fields["e"], default="").removeprefix("http://data.europa.eu/eli/")
            derived = f"{ELI_TYPE.get(kind, kind.lower())}/{year}/{number}/oj"
            if eli != derived:
                exceptions[celex] = eli
    write(
        "eu_acts.json.gz",
        {
            "format": 1,
            "source": ENDPOINT,
            "licence": "Commission Decision 2011/833/EU; (c) European Union",
            "snapshot": snapshot_date(),
            "types": ACT_TYPES,
            "counts": {"acts": len(acts), **dict(sorted(Counter(c[5] for c in acts).items()))},
            "forms": {symbol: form for form, symbol in forms.items()},
            "eli_types": ELI_TYPE,
            "eli_exceptions": dict(sorted(exceptions.items())),
            "groups": groups,
        },
    )


# Resource type -> ELI type, where lower-casing the resource type is not enough.
ELI_TYPE = {"DEC_ENTSCHEID": "dec", "PROC_INTERNAL": "proc_rules"}

# ------------------------------------------------------------------ cases

CASE = re.compile(r"6(\d{4})([CTF])([A-Z])(\d{4})(?:\((\d+)\))?")
# Extracts, summaries and abstracts repeat the decision itself.
SKIP_FORMS = {"SUM_JUR", "ABSTRACT_JUR", "INFO_JUR", "CORRIGENDUM", "INFO_JUDICIAL"}
HYPHENS = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-") | {
    0xA0: " ",
    0x202F: " ",
    0x2009: " ",
}
NUMBER = re.compile(r"(?:\b([CTF])\s?-\s?)?\b(\d{1,4})\s?[/-]\s?(\d{2})\b")
RANGE_WORD = re.compile(r"[\sP]*(?:to|à)\s+")

PARTIES = [
    (re.compile(pattern), short)
    for pattern, short in (
        (
            r"Office (?:for|of) Harmoni[sz]ation in the Internal Market(?: ?\(Trade [Mm]arks and Designs\))?(?: ?\(OHIM\))?",
            "OHIM",
        ),
        (
            r"Office de l'harmonisation dans le marché intérieur(?: ?\(marques, dessins et modèles\))?(?: ?\(OHMI\))?",
            "OHIM",
        ),
        (r"European Union Intellectual Property Office(?: ?\(EUIPO\))?", "EUIPO"),
        (r"Office de l'Union européenne pour la propriété intellectuelle(?: ?\(EUIPO\))?", "EUIPO"),
        (
            r"(?:the )?Commission of the European (?:Communities|Union|Community)|(?:the )?European Commission",
            "Commission",
        ),
        (r"Commission des Communautés européennes|Commission européenne", "Commission"),
        (
            r"(?:the )?Council of the European (?:Union|Communities)|Conseil de l'Union européenne|Conseil des Communautés européennes",
            "Council",
        ),
        (r"European Parliament|Parlement européen", "Parliament"),
        (r"(?:the )?High Authority of the European Coal and Steel Community", "High Authority"),
        (r"European Central Bank(?: ?\(ECB\))?|Banque centrale européenne(?: ?\(BCE\))?", "ECB"),
        (r"Federal Republic of Germany|République fédérale d'Allemagne", "Germany"),
        (r"French Republic|République française", "France"),
        (r"Italian Republic|République italienne", "Italy"),
        (r"Hellenic Republic|République hellénique", "Greece"),
        (r"Portuguese Republic|République portugaise", "Portugal"),
        (r"Kingdom of Spain|Royaume d'Espagne", "Spain"),
        (r"Kingdom of Belgium|Royaume de Belgique", "Belgium"),
        (r"Kingdom of (?:the )?Netherlands|Royaume des Pays-Bas", "Netherlands"),
        (r"Kingdom of Denmark|Royaume de Danemark", "Denmark"),
        (r"Kingdom of Sweden|Royaume de Suède", "Sweden"),
        (r"Grand Duchy of Luxembourg|Grand-Duché de Luxembourg", "Luxembourg"),
        (
            r"United Kingdom of Great Britain and Northern Ireland|Royaume-Uni de Grande-Bretagne et d'Irlande du Nord",
            "United Kingdom",
        ),
        (
            r"Republic of (Austria|Poland|Finland|Bulgaria|Slovenia|Lithuania|Latvia|Estonia|Croatia|Cyprus|Malta)",
            r"\1",
        ),
        (r"Slovak Republic", "Slovakia"),
        (r"République slovaque", "Slovakia"),
    )
]
MAX_NAME = 120


def clean(text: str) -> str:
    text = text.translate(HYPHENS).replace("’", "'")
    text = re.sub(r"<[^>]+>|/\*.*?\*/", " ", text)
    return re.sub(r"\s+", " ", text).strip(" .,;#")


def shorten(parties: str) -> str:
    """Bring the full list of parties near the Court's usual short form."""
    name = re.sub(r"\s*\([CTF]-\d+/\d\d(?: P)?\)", "", clean(parties))
    name = re.sub(r"\s+(?:contre|gegen)\s+", " v ", name)
    for pattern, short in PARTIES:
        name = pattern.sub(short, name)
    if len(name) <= MAX_NAME:
        return name
    sides = []
    for side in name.split(" v "):
        first = re.split(
            r", (?!(?:S\.?[AL]|Inc|Ltd|LLC|Lda|a\.s)\b)| and (?!Others)| et (?!autres)",
            side,
            maxsplit=1,
        )[0]
        others = first != side and not first.endswith("Others")
        sides.append(first + (" and Others" if others else ""))
    # Several joined cases repeat "A v B, C v D": the first pair names them all.
    name = " v ".join(sides[:2])
    if len(name) > MAX_NAME:
        name = name[: MAX_NAME - 1].rsplit(" ", 1)[0].rstrip(" ,;-") + "…"
    return name


def numbers_in(identifier: str) -> tuple[list[tuple[str, int, int]], bool]:
    """Case numbers in "Joined Cases C-293/12 and C-594/12", and whether the C- prefix is used."""
    text = identifier.translate(HYPHENS)
    found: list[tuple[str, int, int]] = []
    previous_end, prefixed = 0, False
    for match in NUMBER.finditer(text):
        court = match[1] or (found[-1][0] if found else "C")
        prefixed |= match[1] is not None
        short = int(match[3])
        item = (court, 1900 + short if short > 50 else 2000 + short, int(match[2]))
        if found and RANGE_WORD.fullmatch(text[previous_end : match.start()]):
            last = found[-1]
            if last[:2] == item[:2] and 0 < item[2] - last[2] < 200:
                found.extend((*item[:2], n) for n in range(last[2] + 1, item[2]))
        found.append(item)
        previous_end = match.end()
    return found, prefixed


def build_cases() -> None:
    last_year = int(snapshot_date()[:4])
    jobs = [(kind, year) for kind in CASE_TYPES for year in range(FIRST_YEAR, last_year + 1)]
    seen: set[str] = set()
    cases: dict[str, dict[str, set[str]]] = {}
    for rows in download(cases_query(*job) for job in jobs):
        for row in rows:
            seen.add(row["c"])
            if not CASE.fullmatch(row["c"]) or tail(row.get("rt", "")) in SKIP_FORMS:
                continue
            fields = cases.setdefault(row["c"], defaultdict(set))
            for key in ("e", "d"):
                if key in row:
                    fields[key].add(row[key])
    check_totals(6, f"({'|'.join(CASE_TYPES)})", seen)

    names: dict[tuple[str, int, int], list[tuple[int, str, str]]] = defaultdict(list)
    joined: dict[str, set[tuple[str, int, int]]] = defaultdict(set)
    prefixed_1989: set[int] = set()
    for rank, language in enumerate(("ENG", "FRA")):
        for rows in download(names_query(*job, language) for job in jobs):
            for row in rows:
                match = CASE.fullmatch(row["c"])
                if (
                    row["c"] not in cases or not match or match[3] in "VX"
                ):  # opinions of the Court have no parties
                    continue
                case = (match[2], int(match[1]), int(match[4]))
                interim = 3 * (match[3] != "J") + 5 * bool(match[5])
                if "alt" in row:
                    names[case].append((20 * rank + interim, row["c"], clean(row["alt"])))
                if "n" in row:
                    names[case].append((20 * rank + 10 + interim, row["c"], shorten(row["n"])))
                if "i" in row:
                    found, prefixed = numbers_in(row["i"])
                    if case in found:  # otherwise the identifier belongs to something else
                        joined[row["c"]].update(set(found) - {case})
                        if prefixed and case[1] == 1989:
                            prefixed_1989.add(case[2])

    # The Court's own short name comes first, then the shortened list of parties, English before French.
    def best(key: tuple[str, int, int]) -> str:
        return min((n for n in names.get(key, ()) if n[2]), default=(0, "", ""))[2]

    keyed = defaultdict(list)
    for celex in cases:
        year, court, letter, digits, suffix = CASE.fullmatch(celex).groups()  # type: ignore[union-attr]
        keyed[court, letter, year].append((int(digits), int(suffix or 0), celex))
    groups: dict[str, dict[str, object]] = {}
    titles: dict[str, dict[str, object]] = {}
    for court, year in sorted({(c, y) for c, _, y in keyed}):
        own = sorted(
            {
                n
                for c, letter, y in keyed
                if (c, y) == (court, year)
                for n, _, _ in keyed[c, letter, y]
            }
        )
        named = [(n, best((court, int(year), n))) for n in own]
        titles[court + year] = {
            "n": ranges([n for n, name in named if name]),
            "t": "\n".join(name for _, name in named if name),
        }
    ecli_exceptions: dict[str, str] = {}
    for court, letter, year in sorted(keyed):
        members = sorted(keyed[court, letter, year])
        dates: list[str | None] = []
        ordinals: list[int] = []
        for _, _, celex in members:
            ecli = min(cases[celex]["e"], default="")
            ecli_year = ecli.split(":")[3] if ecli else ""
            # A few works carry two dates; the ECLI year tells which one belongs to the decision.
            options = sorted(cases[celex]["d"], key=lambda d: (d[:4] != ecli_year, d))
            dates.append(options[0] if options else None)
            ordinal = ecli.rsplit(":", 1)[-1]
            if ecli == f"ECLI:EU:{court}:{(dates[-1] or '')[:4]}:{ordinal}" and ordinal.isdecimal():
                ordinals.append(int(ordinal))
            else:
                ordinals.append(0)
                if ecli:
                    ecli_exceptions[celex] = ecli
        groups[f"{court}{letter}{year}"] = {
            "n": " ".join(str(n) + (f"({s:02d})" if s else "") for n, s, _ in members),
            "e": ordinals,
            "d": day_deltas(dates),
        }
    write(
        "eu_cases.json.gz",
        {
            "format": 1,
            "source": ENDPOINT,
            "licence": "Commission Decision 2011/833/EU; (c) European Union",
            "snapshot": snapshot_date(),
            "counts": {
                "decisions": len(cases),
                "with_ecli": sum(bool(f["e"]) for f in cases.values()),
                "with_name": sum(
                    m[3] not in "VX" and bool(best((m[2], int(m[1]), int(m[4]))))
                    for m in map(CASE.fullmatch, cases)
                    if m
                ),
                **dict(sorted(Counter(c[5:7] for c in cases).items())),
            },
            "prefixed_1989": sorted(prefixed_1989),
            "ecli_exceptions": dict(sorted(ecli_exceptions.items())),
            "joined": {
                celex: " ".join(f"{c}{y % 100:02d}/{n}" for c, y, n in sorted(keys))
                for celex, keys in sorted(joined.items())
                if keys
            },
            "names": titles,
            "groups": groups,
        },
    )


# ------------------------------------------------------------------ names


def check_names() -> int:
    """Compare every entry of eu_names.toml with the English title Cellar holds for that CELEX."""
    acts = tomllib.loads((DATA / "eu_names.toml").read_text(encoding="utf-8"))["act"]
    titles: dict[str, set[str]] = defaultdict(set)
    for i in range(0, len(acts), 40):
        values = " ".join(f'"{act["celex"]}"^^xsd:string' for act in acts[i : i + 40])
        for row in query(
            f"SELECT DISTINCT ?c ?t WHERE {{ VALUES ?c {{{values}}} ?w cdm:resource_legal_id_celex ?c . "
            f"?e cdm:expression_belongs_to_work ?w ; cdm:expression_uses_language <{LANG}ENG> ; "
            "cdm:expression_title ?t } ORDER BY ?c ?t"
        ):
            titles[row["c"]].add(re.sub(r"\s+", " ", row["t"]).strip())
    wrong = [act["celex"] for act in acts if act["title"] not in titles[act["celex"]]]
    for celex in wrong:
        print(f"{celex}: title differs. Cellar has: {sorted(titles[celex]) or 'no such work'}")
    print(f"{len(acts)} entries checked, {len(wrong)} differ")
    return 1 if wrong else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--check-names", action="store_true", help="only check data/eu_names.toml against Cellar"
    )
    arguments = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if arguments.check_names:
        return check_names()
    build_acts()
    build_cases()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
