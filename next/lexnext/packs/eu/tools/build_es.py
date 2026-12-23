# ruff: noqa: E501, PLW2901
"""Rebuild ``data/laws/es.tsv`` from the open data of the Boletín Oficial del Estado.

    python -m lexnext.packs.eu.tools.build_es [--cache FOLDER]

The list of consolidated laws gives each law's rank, number, date, BOE id, ELI
and title. ``SOURCES-es.md`` has the terms of reuse. The names that lawyers use
are cut out of the titles; hand-made names stay in ``data/lang/es.toml``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from lexnext.packs.eu.rules import expand, fold

API = "https://www.boe.es/datosabiertos/api/legislacion-consolidada"
PAGE = 10_000
DATA = Path(__file__).resolve().parents[1] / "data"
ELI = "https://www.boe.es/"

RANKS = {
    "Ley": "ley",
    "Ley Orgánica": "lo",
    "Real Decreto": "rd",
    "Real Decreto-ley": "rdl",
    "Real Decreto Legislativo": "rdleg",
    "Decreto-ley": "dl",
    "Decreto": "decreto",
    "Orden": "orden",
    "Ley Foral": "ley-foral",
    "Decreto Legislativo": "dleg",
    "Decreto Foral Legislativo": "dleg-foral",
    "Decreto-ley Foral": "dl-foral",
}
# BOE writes the body in full. The codes are those of ELI and ISO 3166-2.
REGIONS = {
    "Andalucía": "an", "Aragón": "ar", "Asturias": "as", "Baleares": "ib", "Balears": "ib", "Canarias": "cn",
    "Cantabria": "cb", "Castilla y León": "cl", "Castilla-La Mancha": "cm", "Cataluña": "ct", "Extremadura": "ex",
    "Galicia": "ga", "La Rioja": "ri", "Madrid": "md", "Murcia": "mc", "Navarra": "nc", "País Vasco": "pv",
    "Valenciana": "vc",
}  # fmt: skip
_AFTER_NUMBER = re.compile(
    r"^[^,]*?(?:,? de(?:l)? \d{1,2} de \w+(?: de \d{4})?)?,? (?=(?:de|del|sobre|para|por|reguladora|reguladoras|General|Reguladora|Cambiaria|Concursal|Hipotecaria)\b)"
)
_APPROVES = re.compile(
    r"\baprueban? (?:con carácter \w+ )?(?:el|la|los) (?:(?:nuevo|nueva) )?"
    r"(?P<refunded>(?:texto|Texto) (?:refundido|Refundido|articulado) (?:y \w+ )?de la )?"
    r"(?P<name>(?:Ley|Reglamento|Código|Estatuto|Plan General|Norma|Instrucción)\b.*)"
)
_STATUTE = re.compile(r"\bEstatuto de Autonomía (?:de|para) .+")
_CHANGES = re.compile(
    r"(?i)\b(?:modific|reform|derog|adapta|transpon|complementaria|se (?:establec|regul|desarroll|dict|aprueb|cre)|medidas)"
)
_INNER_NUMBER = re.compile(
    r"\b(Ley(?: Orgánica)?) \d{1,3}/\d{4}(?:, de \d{1,2} de \w+)?,? (?=(?:de|del|General|reguladora|sobre)\b)"
)
_END = re.compile(
    r"(?:, (?:aprobad|en |que |con |y (?:se|por|de)|por |para la ejec|tras )| y se | y por la | por el que | por la que | \(|; |, de \d|\. |\.$)"
)


def download(cache: Path | None) -> list[dict[str, Any]]:
    """Read the whole list, 10,000 laws at a time."""
    laws: dict[str, dict[str, Any]] = {}
    for page in range(20):
        stored = cache / f"es-laws-{page}.json" if cache else None
        if stored and stored.is_file():
            raw = stored.read_bytes()
        else:
            address = f"{API}?limit={PAGE}&offset={page * PAGE}"
            with urlopen(
                Request(address, headers={"Accept": "application/json"}), timeout=300
            ) as reply:
                raw = reply.read()
            if stored:
                stored.write_bytes(raw)
        rows = json.loads(raw)["data"]
        laws |= {row["identificador"]: row for row in rows}
        if len(rows) < PAGE:
            break
    return list(laws.values())


def region(row: dict[str, Any]) -> str | None:
    """Return the ELI code of the region that made the law."""
    if row["ambito"]["codigo"] == "1":
        return None
    body = row["departamento"]["texto"]
    return next(code for name, code in REGIONS.items() if name in body)


def names(row: dict[str, Any], where: str | None) -> list[str]:
    """Cut the everyday names of a law out of its title."""
    title = " ".join(row["titulo"].split()).replace("«", "").replace("»", "")
    out = []
    if match := _STATUTE.search(title):
        if row["rango"]["texto"] in ("Ley", "Ley Orgánica") and not re.search(
            r"(?i)modific|artículo|disposici", title
        ):
            out.append(match[0])
    elif match := _APPROVES.search(title):
        out.append(match["name"])
        if match["refunded"]:
            out.append(f"Texto Refundido de la {match['name']}")
    elif row["rango"]["texto"] in ("Ley", "Ley Orgánica", "Ley Foral") and (
        match := _AFTER_NUMBER.match(title)
    ):
        rest = title[match.end() :]
        if not _CHANGES.search(rest[:60]) and not rest.startswith(("por la que", "por el que")):
            out.append(f"{row['rango']['texto']} {rest}")
            if row["rango"]["texto"] != "Ley":
                out.append(f"Ley {rest}")
    # "Reglamento de la Ley 33/2003, de 3 de noviembre, del Patrimonio …" is cited without number and date.
    out += [short for name in out if (short := _INNER_NUMBER.sub(r"\1 ", name)) != name]
    clean = []
    for name in out:
        end = _END.search(name)
        name = (name[: end.start()] if end else name).strip(" .,")
        if where and not any(place in name for place in REGIONS):
            continue  # "Ley de Urbanismo" does not say of which region
        if re.search(r"\bde \d{1,2} de [a-z]", name):
            continue
        words = name.split()
        if (3 <= len(words) <= 22 and "|" not in name) or (
            len(words) == 2 and where is None and words[0] == "Ley"
        ):
            clean.append(name)
    # Both "Ley del Registro" and "Ley de Registro" are in use.
    return [*clean, *(n.replace(" del ", " de ", 1) for n in clean if re.match(r"Ley del ", n))]


def build(rows: list[dict[str, Any]]) -> list[list[str]]:
    """Make the table."""
    toml = tomllib.loads((DATA / "lang" / "es.toml").read_text(encoding="utf-8"))
    by_hand = {
        fold(s)
        for law in toml["law"]
        for n in [*law["names"], *law.get("ambiguous", [])]
        for s in expand(n)
    }
    by_boe = {law["boe"]: law["id"] for law in toml["law"] if "boe" in law}
    out: dict[str, list[str]] = {}
    meaning: dict[str, set[str]] = defaultdict(set)
    named: dict[str, list[str]] = {}
    for row in sorted(rows, key=lambda r: (r["fecha_disposicion"], r["identificador"])):
        rank = RANKS.get(row["rango"]["texto"])
        number, boe = row.get("numero_oficial") or "", row["identificador"]
        day = row["fecha_disposicion"]
        date = f"{day[:4]}-{day[4:6]}-{day[6:]}"
        where = region(row)
        front = f"esleg:{where}/" if where else "esleg:"
        cited = []
        if rank is None and boe not in by_boe:
            continue
        if re.fullmatch(r"[A-Z]{2,4}/\d+/\d{4}|\d+/\d{4}", number):
            key = f"{rank}/{number.lower()}"
            law = by_boe.get(boe, front + key)
            cited.append(f"esleg:{key}")
            if rank in ("rdl", "rdleg"):
                cited.append(f"esleg:rdl-rdleg/{number}")
        elif rank == "orden" and boe not in by_boe:
            continue  # many orders share a day, so the date does not settle which
        else:
            key = f"{rank}/{date}"
            law = by_boe.get(boe, front + key)
            if rank in ("ley", "decreto", "rd", "dl"):
                cited.append(f"esleg:{key}")
        if law in out:
            law = f"esleg:{boe.lower()}"
        found = [n for n in dict.fromkeys(names(row, where)) if fold(n) not in by_hand]
        for name in found:
            meaning[fold(name)].add(law)
        named[law] = found
        title = " ".join(row["titulo"].split()).rstrip(".")
        title = title if len(title) <= 160 else title[:157].rsplit(" ", 1)[0] + " …"
        url = f"https://www.boe.es/buscar/act.php?id={boe}"
        eli = str(row.get("url_eli") or "").removeprefix(ELI)
        out[law] = [law, title, "", "", url, date, eli, "|".join([*cited, f"boe:{boe}"])]
    for law, found in named.items():
        # A name that three laws or more share tells nothing.
        out[law][2] = "|".join(n for n in found if len(meaning[fold(n)]) < 3)
    missing = {law["id"] for law in toml["law"] if law["id"].startswith("esleg:")} - set(out)
    if missing:
        print("in es.toml but not in the BOE list:", *sorted(missing), file=sys.stderr)
    return [out[key] for key in sorted(out)]


def main() -> None:
    """Write the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="folder for the downloaded pages")
    args = parser.parse_args()
    table = build(download(args.cache))
    head = ["id", "title", "names", "ambiguous", "url", "date", "eli", "cited"]
    lines = ["\t".join(row) for row in [head, *table]]
    (DATA / "laws" / "es.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(len(table), "laws")


if __name__ == "__main__":
    main()
