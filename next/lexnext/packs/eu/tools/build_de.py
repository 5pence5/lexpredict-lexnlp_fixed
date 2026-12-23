# ruff: noqa: E501, PLW2901
"""Build ``data/laws/de.tsv`` and the court places of ``data/lang/de.toml``.

    python -I build_de.py CACHE          # rebuild from the files in CACHE
    python -I build_de.py CACHE --fetch  # first fetch what is missing

Sources and licences are in ``SOURCES-de.md``. Nothing here is typed from memory:
a short name comes from Wikidata (joined on the address of the law at
gesetze-im-internet.de), or from another statute that gives it with the date and
the page in the law gazette of the very law.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

PACK: Final = Path(__file__).resolve().parents[1]
REPOSITORY: Final = "https://github.com/bundestag/gesetze"
PORTAL: Final = "https://www.gesetze-im-internet.de"
WIKIDATA: Final = "https://query.wikidata.org/sparql"
_LAWS_QUERY: Final = """SELECT ?g ?l ?s WHERE { ?c wdt:P7677 ?g .
  OPTIONAL { ?c rdfs:label ?l . FILTER(lang(?l) = "de") } OPTIONAL { ?c wdt:P1813 ?s } }"""
_LAW_WORD: Final = re.compile(
    r"(?i)gesetz|ordnung|buch|vertr[aä]g|abkommen|übereinkommen|protokoll|statut|konvention|satzung|erla(?:ss|ß)"
    r"|bekanntmachung|richtlinie|vorschrift|vereinbarung|verfassung|regel|beschlu|akte|charta"
)
_OTHERS_QUERY: Final = """SELECT ?c ?l ?s WHERE { ?c wdt:P1813 ?s ; rdfs:label ?l ; wdt:P31/wdt:P279* wd:Q49371 .
  FILTER(lang(?l) = "de") FILTER(lang(?s) = "de") { ?c wdt:P1001 wd:Q183 } UNION { ?c wdt:P17 wd:Q183 } }"""
_COURTS_QUERY: Final = """SELECT DISTINCT ?t ?l WHERE {
  VALUES ?t { wd:Q480477 wd:Q13384978 wd:Q3250652 wd:Q2305602 wd:Q2520412 wd:Q452543
              wd:Q1802087 wd:Q897056 wd:Q2011365 wd:Q1802611 }
  ?c wdt:P31 ?t ; wdt:P17 wd:Q183 ; rdfs:label ?l . FILTER(lang(?l) = "de") }"""

# The portal files some laws under its own short form. Lawyers write another one, found in
# Wikidata's "short name" for the same page. Listed: portal form, common form.
# The portal files some laws under an abbreviation that nobody writes any more.
_COMMON: Final = {
    "WoEigG": "WEG", "BBauG": "BauGB", "AsylVfG": "AsylG", "PartG": "ParteiG", "KredWG": "KWG", "EntgFG": "EFZG",
    "TTDSG": "TDDDG", "BerathiG": "BerHG", "GeschmMG": "DesignG", "WStrG": "WStG", "VersammlG": "VersG",
    "WehrPflG": "WPflG", "ErsDiG": "ZDG", "FinAusglG": "FAG", "WiPrO": "WPO", "WPapG": "DepotG", "BeratungsG": "SchKG",
}  # fmt: skip
_MONTHS: Final = {
    name: i
    for i, name in enumerate(
        [
            "Januar",
            "Februar",
            "März",
            "April",
            "Mai",
            "Juni",
            "Juli",
            "August",
            "September",
            "Oktober",
            "November",
            "Dezember",
        ],
        1,
    )
}
# Notices, orders on who may appoint whom, and acts that only amend are never cited like a law.
_SKIP: Final = re.compile(r"Bek\b|Bek\d|AnO\b|AnO\d|§|Münz|ÄndG|ÄndV|AufhG|ErnAn|^$")
_YEAR: Final = re.compile(r"[ -]((?:18|19|20)\d\d)(?:-\d\d)*(?:/\d)?$")
_SAFE_CAPS: Final = frozenset(
    [
        "BGB",
        "HGB",
        "ZPO",
        "FGO",
        "SGG",
        "GVG",
        "GKG",
        "RVG",
        "ZVG",
        "WEG",
        "UWG",
        "GWB",
        "KWG",
        "VAG",
        "TKG",
        "TMG",
        "TDDDG",
        "WHG",
        "BRAO",
        "EGBGB",
        "EGHGB",
        "EGZPO",
        "VVG",
        "GBO",
        "BJAG",
        "JGG",
        "AGG",
        "EEG",
        "EFZG",
        "BEEG",
        "BDSG",
        "AEUV",
        "BZRG",
        "LFGB",
        "NABEG",
        "GNDEW",
        "GEG",
        "BNDG",
        "ZAG",
        "GG",
    ]
)
_TREATIES: Final = ("EUV", "AEUV", "GRC", "EGV", "EAGV")
"""Everybody means the EU treaty, not the rare federal rule with the same letters."""
_CITED: Final = re.compile(
    r"\b(?:des|dem|das|der|die) ((?:[A-ZÄÖÜ][a-zäöüß]+-)?[A-ZÄÖÜ][a-zäöüß]{3,60}"
    r"(?:gesetz|gesetzes|[Oo]rdnung|verordnung|buch|buchs|buches))"
    r" (?:in der Fassung der Bekanntmachung )?vom (\d{1,2})\. ([A-Z][a-zä]+) (\d{4}) \((?:BGBl|RGBl)\. ?(?:I )?S\. (\d+)"
)

RIS: Final = (
    "https://data.bka.gv.at/ris/api/v2.6/Bundesrecht?Applikation=BrKons&Abschnitt.Von=0&Abschnitt.Bis=0"
    "&Abschnitt.Typ=Alle&Fassung.FassungVom=2026-12-23&DokumenteProSeite=OneHundred&Seitennummer="
)
_AT_TITLE: Final = re.compile(
    r"[A-ZÄÖÜ][\w-]{2,60}(?:gesetz|gesetzbuch|ordnung|verordnung|verfassungsgesetz)(?: \d{4})?"
    r"|(?:[A-ZÄÖÜ][\w-]+,? (?:und |über |für )?){1,7}[\w-]*(?:gesetz|gesetzbuch|ordnung)(?: \d{4})?"
)
_AT_COMMON: Final = {"Geschäftsordnung", "Prüfungsordnung", "Studienordnung", "Geschäftsverordnung"}


@dataclass(slots=True)
class Act:
    """One law of the federal collection."""

    slug: str
    short: str
    title: str
    marks: set[tuple[int, int, int, int]] = field(default_factory=set)
    """Year, month, day and page of the gazette, for the law and for its new wordings."""
    names: set[str] = field(default_factory=set)
    current: bool = False


def main() -> None:
    """Read the cache and write the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.cache)
    acts = read_repository(args.cache / "gesetze")
    read_portal(args.cache, acts)
    mined = mine(args.cache / "gesetze", acts)
    known = read_wikidata(args.cache / "wdgii.json", acts)
    read_others(args.cache / "wdother.json", acts)
    split_glued(acts)
    rows = [(*row, "de") for row in table(acts)]
    austrian = austria(args.cache)
    rows += austrian
    head = "id\ttitle\tnames\tambiguous\turl\tjurisdiction"
    path = PACK / "data" / "laws" / "de.tsv"
    path.write_text("\n".join([head, *("\t".join(r) for r in rows)]) + "\n", encoding="utf-8")
    print(
        f"{len(rows)} laws, {len(austrian)} of them Austrian, {mined} short names from other statutes, {known} from Wikidata"
    )
    write_places(args.cache / "wd.json")


# ------------------------------------------------------------ fetching


def fetch(cache: Path) -> None:
    """Get what is missing. The portal is slow and drops connections, so ask gently."""
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "ris").mkdir(exist_ok=True)
    for page in range(1, 200):
        path = cache / "ris" / f"{page}.json"
        if not path.exists():
            with urllib.request.urlopen(f"{RIS}{page}", timeout=60) as answer:
                path.write_bytes(answer.read())
        if '"OgdDocumentReference"' not in path.read_text(encoding="utf-8"):
            path.unlink()
            break
    if not (cache / "gesetze").exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--no-checkout",
                REPOSITORY,
                str(cache / "gesetze"),
            ],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(cache / "gesetze"),
                "sparse-checkout",
                "set",
                "--no-cone",
                "*.md",
                "LICENSE",
            ],
            check=True,
        )
        subprocess.run(["git", "-C", str(cache / "gesetze"), "checkout", "-q"], check=True)
    for name, query in (
        ("wdgii.json", _LAWS_QUERY),
        ("wdother.json", _OTHERS_QUERY),
        ("wd.json", _COURTS_QUERY),
    ):
        address = f"{WIKIDATA}?{urllib.parse.urlencode({'query': query, 'format': 'json'})}"
        _get(address, cache / name)
    _get(f"{PORTAL}/gii-toc.xml", cache / "toc.xml")
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789":
        _get(f"{PORTAL}/Teilliste_{letter}.html", cache / f"Teilliste_{letter}.html")


def _get(url: str, path: Path) -> None:
    for wait in (2, 5, 15, 30):
        if path.exists():
            return
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "lawpack-build/1.0"})
            with urllib.request.urlopen(request, timeout=90) as answer:
                path.write_bytes(answer.read())
        except OSError as error:
            print(url, error)
        time.sleep(wait)


# ------------------------------------------------------------ reading


def read_repository(folder: Path) -> dict[str, Act]:
    """Read the head of each law in the bundestag/gesetze repository."""
    acts: dict[str, Act] = {}
    for path in sorted(folder.glob("*/*/index.md")):
        text = path.read_text(encoding="utf-8")[:12000]
        match = re.search(r"(?:\A|\n)---\n(Title: .*?)\n\n?---", text, re.S)
        if match is None:
            continue
        lines = re.sub(r"\n\s+", " ", match[1])
        values = dict(line.split(": ", 1) for line in lines.split("\n") if ": " in line)
        title = values["Title"].strip("'\" ")
        before = " ".join(text[: match.start() + 1].split()) if match.start() else ""
        title = _title(f"{before} {title}" if before else title)
        act = Act(values["slug"], values["jurabk"].strip("'\""), title)
        made = re.search(r"Ausfertigungsdatum\n: +(\d{4})-(\d\d)-(\d\d)", text)
        page = re.search(r"Fundstelle\n: +[^\n]*?\d{4}, (\d+)", text)
        if made and page:
            act.marks.add((int(made[1]), int(made[2]), int(made[3]), int(page[1])))
        for new in re.finditer(r"Bek\. v\. (\d{1,2})\.(\d{1,2})\.(\d{4}) I (\d+)", text):
            act.marks.add((int(new[3]), int(new[2]), int(new[1]), int(new[4])))
        acts[act.slug] = act
    return acts


def _title(title: str) -> str:
    title = re.sub(r" ?\((?:Artikel|Art\.|Anhang|BGBl)[^()]*(?:\([^()]*\)[^()]*)*\)", "", title)
    return " ".join(html.unescape(title).replace("|", "/").replace("*)", "").split())


def read_portal(cache: Path, acts: dict[str, Act]) -> None:
    """Add laws made since, and note which are in force, from the portal's own lists."""
    slugs = {}
    for match in re.finditer(
        r"<title>(.*?)</title>\s*<link>[^<]*?/([^/<]+)/xml\.zip</link>",
        (cache / "toc.xml").read_text(encoding="utf-8"),
        re.S,
    ):
        slugs[match[2]] = _title(html.unescape(match[1]))
    shorts: dict[str, str] = {}
    for path in cache.glob("Teilliste_*.html"):
        page = path.read_bytes().decode("latin-1")
        for match in re.finditer(
            r'<a href="\./([^/"]+)/index\.html"><abbr title="[^"]*">\s*(.*?)\s*</abbr>', page, re.S
        ):
            shorts[match[1]] = html.unescape(match[2])
    for slug, title in slugs.items():
        if slug in acts:
            acts[slug].current = True
        else:
            acts[slug] = Act(slug, shorts.get(slug, ""), title, current=True)


def mine(folder: Path, acts: dict[str, Act]) -> int:
    """Find short names that another statute gives together with date and page of the law."""
    by_mark: dict[tuple[int, int, int, int], set[str]] = defaultdict(set)
    for act in acts.values():
        for mark in act.marks:
            by_mark[mark].add(act.slug)
    votes: dict[tuple[str, str], int] = defaultdict(int)
    for path in folder.glob("*/*/index.md"):
        text = " ".join(path.read_text(encoding="utf-8").split())
        for match in _CITED.finditer(text):
            if match[3] not in _MONTHS:
                continue
            owners = by_mark.get(
                (int(match[4]), _MONTHS[match[3]], int(match[2]), int(match[5])), set()
            )
            if len(owners) == 1:
                name = re.sub(r"(gesetz)es$|(buch)e?s$", lambda m: m[1] or m[2], match[1])
                votes[name, next(iter(owners))] += 1
    best: dict[str, tuple[int, str]] = {}
    for (name, slug), count in votes.items():
        best[name] = max(best.get(name, (0, "")), (count, slug))
    for name, (_, slug) in best.items():
        acts[slug].names.add(name)
    return len(best)


def read_wikidata(path: Path, acts: dict[str, Act]) -> int:
    """Add the label and short names that Wikidata has for the page of a law."""
    count = 0
    for row in json.loads(path.read_text(encoding="utf-8"))["results"]["bindings"]:
        act = acts.get(row["g"]["value"].strip("/"))
        if act is None:
            continue
        for key in ("l", "s"):
            name = " ".join(row.get(key, {}).get("value", "").split())
            name = re.sub(r" (?:\*|in Deutschland|\((?:Deutschland|Bund|BRD|\d{4})\))$", "", name)
            if _is_law_name(name) and name not in act.names:
                act.names.add(name)
                count += 1
    return count


def read_others(path: Path, acts: dict[str, Act]) -> None:
    """Add what Wikidata knows of laws without a page at the portal: names, or a law no longer in force."""
    items: dict[str, tuple[str, set[str]]] = {}
    for row in json.loads(path.read_text(encoding="utf-8"))["results"]["bindings"]:
        label = re.sub(r" ?\([^()]*\)", "", row["l"]["value"])
        items.setdefault(row["c"]["value"], (label, set()))[1].add(
            " ".join(row["s"]["value"].split())
        )
    by_short = {_YEAR.sub("", a.short): a for a in acts.values()}
    for item, (label, shorts) in items.items():
        shorts = {s for s in shorts if not re.search(r"[()|§*]|Münz|Bek\b", s)}
        short = [s for s in sorted(shorts) if _is_short(s)]
        act = next((by_short[s] for s in short if s in by_short), None)
        if act is None:
            if not short or _is_short(label):
                continue
            slug = f"wikidata:{item.rsplit('/', 1)[1]}"
            act = acts[slug] = Act(slug, short[0], label)
        act.names |= {n for n in {label, *shorts} if _is_law_name(n)}


# ------------------------------------------------------------ writing


def split_glued(acts: dict[str, Act]) -> None:
    """Take apart two short names that stand in Wikidata as one: "EFZGEntgFZG"."""
    for act in acts.values():
        for name in list(act.names):
            for tail in [n for n in act.names if len(n) > 3 and name.endswith(n) and _is_short(n)]:
                head = name.removesuffix(tail)
                if len(head) > 3 and head[-1] in "GVO" and _is_short(head):
                    act.names.discard(name)
                    act.names.add(head)


def slugify(text: str) -> str:
    """Spell a short name for an identifier: ``SGB 7`` gives ``sgb-7``."""
    for old, new in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        text = text.replace(old, new).replace(old.upper(), new)
    return "-".join(re.findall(r"[a-z0-9]+", text.casefold()))


def table(acts: dict[str, Act]) -> list[tuple[str, ...]]:
    """Give every law its identifier and sort its names into safe and ambiguous ones."""
    groups: dict[str, list[Act]] = defaultdict(list)
    for act in acts.values():
        if not act.short:
            act.short = next((n for n in sorted(act.names) if _is_short(n)), "")
        if _SKIP.search(act.short):
            continue
        groups[_YEAR.sub("", act.short)].append(act)
    rows = []
    taken: set[str] = set()
    for base, members in sorted(groups.items()):
        members.sort(
            key=lambda a: (a.current, ((m := _YEAR.search(a.short)) is not None and m[1]) or "0"),
            reverse=True,
        )
        for i, act in enumerate(members):
            common = _common(base, act, groups)
            shorts = {act.short}
            if i == 0:
                shorts |= {base, common, *_numbered(base)}
            key = slugify(common if i == 0 else act.short)
            if key in taken or not key:
                continue
            taken.add(key)
            names: set[str] = set()
            unsure: set[str] = set()
            for name in shorts | {n for n in act.names if _is_short(n)}:
                (names if _is_safe(name) else unsure).add(name)
            for name in {act.title, *(n for n in act.names if not _is_short(n))}:
                if (
                    5 < len(name) < 130
                    and not re.search(r"[()|\t]", name)
                    and (i == 0 or name != members[0].title)
                ):
                    names |= inflect(name)
            url = f"{PORTAL}/{act.slug}/[__{{section}}.html]"
            if act.slug.startswith("wikidata:"):
                url = f"https://www.wikidata.org/wiki/{act.slug[9:]}"
            if act.slug == "gg":
                url = f"{PORTAL}/{act.slug}/[art_{{article}}.html]"
            title = act.title or max(act.names, key=len, default=act.short)
            rows.append(
                (
                    f"deleg:{key}",
                    title,
                    "|".join(sorted(names)),
                    "|".join(sorted(unsure - names)),
                    url,
                )
            )
    return sorted(settle(rows, {a.slug for a in acts.values() if a.current}))


def austria(cache: Path) -> list[tuple[str, ...]]:
    """List the federal law of Austria that has an official abbreviation or a short title."""
    found = []
    for path in sorted(cache.glob("ris/*.json"), key=lambda p: int(p.stem)):
        hits = json.loads(path.read_text(encoding="utf-8"))["OgdSearchResult"]
        for item in hits["OgdDocumentResults"].get("OgdDocumentReference", []):
            law = item["Data"]["Metadaten"]["Bundesrecht"]
            more = law["BrKons"]
            if more["Typ"] not in ("BG", "BVG", "V", "BG (Grundsatzgesetz)", "K"):
                continue
            title = " ".join(str(law["Kurztitel"]).split())
            shorts = [" ".join(x.split()) for x in re.split(r"[;,|]", more.get("Abkuerzung", ""))]
            shorts = [
                x for x in shorts if re.fullmatch(r"[\w. /\u2013-]{2,30}", x) and _capitals(x)
            ]
            rank = 0 if more["Typ"].startswith(("BG", "BVG")) else 1
            plain_law = re.search(r"gesetz|ordnung|gesetzbuch", title.casefold()) is None
            year = _YEAR.search(shorts[0]) if shorts else None
            found.append(
                (
                    rank,
                    plain_law,
                    -int(year[1]) if year else 0,
                    title,
                    shorts,
                    more["Gesetzesnummer"],
                )
            )
    rows: dict[str, tuple[str, ...]] = {}
    taken: set[str] = set()
    found.sort()
    # A name that a law has as it stands is never the short form of one with a year.
    owner: dict[str, str] = {}
    for *_, title, shorts, number in found:
        for name in (*shorts, title):
            owner.setdefault(name, number)
    for rank, _, _, title, shorts, number in found:
        plain = _YEAR.sub("", title)
        named = _AT_TITLE.fullmatch(title) and title not in _AT_COMMON
        if not shorts and (rank or not named):
            continue
        key = slugify(shorts[0] if shorts else title)
        if key in rows or not key:
            continue
        names: set[str] = set()
        unsure: set[str] = set()
        for short in dict.fromkeys([*shorts, *(_YEAR.sub("", x) for x in shorts)]):
            if owner.get(short, number) == number and short not in taken and _capitals(short):
                (names if _is_safe(short) else unsure).add(short)
                if rank == 0 and " " not in short[:3]:
                    names.add(f"ö{short}")
        if named:
            for name in {title, plain}:
                if owner.get(name, number) == number and len(name) > 8:
                    names |= (
                        inflect(name)
                        if name == plain
                        else {f"{x}{title[len(plain) :]}" for x in inflect(plain)}
                    )
        names -= taken
        unsure -= taken
        taken |= names | unsure
        url = f"https://www.ris.bka.gv.at/GeltendeFassung.wxe?Abfrage=Bundesnormen&Gesetzesnummer={number}"
        rows[key] = (
            f"atleg:{key}",
            title,
            "|".join(sorted(names)),
            "|".join(sorted(unsure)),
            url,
            "at",
        )
    return sorted(rows.values())


def _capitals(name: str) -> bool:
    return sum(c.isupper() for c in name) > 1


def settle(rows: Sequence[tuple[str, ...]], current: set[str]) -> list[tuple[str, ...]]:
    """Leave each name with one law: its own short form, the law in force, the plainest identifier."""
    owners: dict[str, list[tuple[bool, bool, int, str]]] = defaultdict(list)
    for key, _, names, unsure, url in rows:
        slug = url.split("/")[3] if PORTAL in url else ""
        for name in {*names.split("|"), *unsure.split("|")} - {""}:
            own = slugify(_YEAR.sub("", name)) == key.split(":")[1]
            owners[name].append((not own, slug not in current, len(key), key))
    best = {name: min(claims)[-1] for name, claims in owners.items()}
    for name in _TREATIES:
        best[name] = ""
    out = []
    for key, title, names, unsure, url in rows:
        kept = [
            "|".join(n for n in part.split("|") if best.get(n) == key) for part in (names, unsure)
        ]
        out.append((key, title, *kept, url))
    return out


def _common(base: str, act: Act, groups: dict[str, list[Act]]) -> str:
    """Return the form lawyers write: ``EGBGB`` for what the portal files as ``BGBEG``."""
    if base in _COMMON and _COMMON[base] in act.names:
        return _COMMON[base]
    if base.endswith("EG") and base[:-2] in groups and f"EG{base[:-2]}" in act.names:
        return f"EG{base[:-2]}"
    return base


def _numbered(base: str) -> set[str]:
    """``BImSchV 4`` is cited as ``4. BImSchV``, and ``SGB 7`` as ``SGB VII``."""
    match = re.fullmatch(r"(\w+V|\w+VO|\w+DV) (\d{1,3})", base)
    if match:
        return {f"{match[2]}. {match[1]}"}
    if match := re.fullmatch(r"SGB (\d+)", base):
        roman = [
            "",
            "I",
            "II",
            "III",
            "IV",
            "V",
            "VI",
            "VII",
            "VIII",
            "IX",
            "X",
            "XI",
            "XII",
            "XIII",
            "XIV",
        ]
        return {f"SGB {roman[int(match[1])]}", f"SGB-{roman[int(match[1])]}"}
    return set()


def _is_law_name(name: str) -> bool:
    """Leave out the articles on a subject that Wikidata ties to a law: "Offene Vermögensfragen"."""
    return not re.search(r"[()|„“\"*§]", name) and (
        _is_short(name) or _LAW_WORD.search(name) is not None
    )


def _is_short(name: str) -> bool:
    return (
        bool(re.fullmatch(r"(?:\d+\. )?[\w./-]{2,30}(?: [\dIVX]{1,4})?", name))
        and sum(c.isupper() for c in name) > 1
        and not re.search(r"[a-zß](?:gesetz|ordnung|vertrag|buch|Verordnung|Ordnung|Gesetz)$", name)
    )


def _is_safe(name: str) -> bool:
    """Say whether a short form can hardly be anything but this law, even without a provision."""
    plain = _YEAR.sub("", name)
    if plain in _SAFE_CAPS or plain.startswith("SGB") or re.match(r"\d+\. \w+V$", plain):
        return True
    return (
        len(plain) > 3
        and any(c.islower() for c in plain[1:])
        and bool(re.search(r"[a-zäöüß][A-ZÄÖÜ]{0,3}(?:G|V|O|VO|GB)$", plain))
    )


def inflect(name: str) -> set[str]:
    """Return a name with its case endings."""
    out = set()
    for spelling in {
        name,
        name.replace("prozeß", "prozess").replace("schluß", "schluss").replace("Prozeß", "Prozess"),
    }:
        words = spelling.split(" ")
        head = 0
        while (
            head < len(words) - 1
            and re.fullmatch(r"[A-ZÄÖÜa-zäöüß-]+(?:es|e|er)", words[head])
            and not _NOUN.search(words[head])
        ):
            head += 1
        noun = words[head]
        if re.search(
            r"(?:[Gg]esetz|[Vv]ertrag|[Ss]tatut|[Aa]bkommen|[Üü]bereinkommen|[Pp]rotokoll|[Bb]uche?)$",
            noun,
        ):
            words[head] = noun + {
                "g": "(|s|es)",
                "z": "(|es)",
                "h": "(|s|es)",
                "n": "(|s)",
                "e": "(|s)",
            }.get(noun[-1], "(|s)")
            ends = r"es$", "(es|en|e)"
        else:
            ends = r"e$", "(e|en|er)"
        for i in range(head):
            words[i] = re.sub(*ends, words[i])
        out |= set(expand(" ".join(words)))
    return out


def expand(pattern: str) -> set[str]:
    """Write out ``Gesetz(|es)`` as two names."""
    match = re.search(r"\(([^()]*)\)", pattern)
    if match is None:
        return {pattern}
    return {
        x
        for c in match[1].split("|")
        for x in expand(pattern[: match.start()] + c + pattern[match.end() :])
    }


_NOUN: Final = re.compile(
    r"(?:gesetz|ordnung|buche?|vertrag|statut|abkommen|kommen|protokoll|satzung|tarif)$", re.I
)


def write_places(path: Path) -> None:
    """Put the places that have a court into the data file, between two marks."""
    places: set[str] = set()
    for row in json.loads(path.read_text(encoding="utf-8"))["results"]["bindings"]:
        match = re.fullmatch(
            r"(?:Amts|Land|Arbeits|Sozial|Verwaltungs|Oberlandes|Landesarbeits|Finanz)gericht ([A-ZÄÖÜ][^\d]+?)(?: Zweigstelle.*)?",
            row["l"]["value"],
        )
        if match and not re.search(r"\b(?:Zweigstelle|Außenstelle|Nebenstelle|Gericht)", match[1]):
            places.add(
                re.sub(
                    r" ?\((?!Oder|Saale|Spree|Eider|Donau|Jagst|Ems)[^)]*\)", "", match[1]
                ).strip()
            )
    lines, line = [], ""
    for place in sorted(places):
        if len(line) + len(place) > 110:
            lines.append(line.rstrip())
            line = ""
        line += json.dumps(place, ensure_ascii=False) + ", "
    lines.append(line.rstrip())
    data = PACK / "data" / "lang" / "de.toml"
    text = data.read_text(encoding="utf-8")
    block = "\n".join(["# <places from tools/build_de.py>", *lines, "# </places>"])
    new = re.sub(
        r"# <places from tools/build_de\.py>.*?# </places>", lambda _: block, text, flags=re.S
    )
    print(
        f"{len(places)} places with a court",
        "" if new != text or block in text else "- no marks in de.toml",
    )
    data.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()
