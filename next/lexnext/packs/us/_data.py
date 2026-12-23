# ruff: noqa: E501, RUF001
"""The tables of the pack. Each is read on first use and shared by all threads."""

from __future__ import annotations

import gzip
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from functools import cached_property, lru_cache
from importlib.resources import files
from typing import NamedTuple


def _text(name: str) -> str:
    raw = (files(__package__) / "data" / name).read_bytes()
    return (gzip.decompress(raw) if name.endswith(".gz") else raw).decode("utf-8")


def _rows(name: str) -> list[list[str]]:
    return [line.split("\t") for line in _text(name).split("\n") if line]


_BLOCK = re.compile(r"^([^\t\n]+)\t[^\n]*(?:\n\1\t[^\n]*)*", re.MULTILINE)


class Blocks[T](Mapping[str, T]):
    """A large table whose first column repeats. The rows of one key are parsed when it is asked for.

    Two threads may parse the same block at once; both get the same content, so no lock is needed.
    """

    def __init__(self, name: str, parse: Callable[[str, Iterator[list[str]]], T]) -> None:
        self._table = _text(name)
        self._spans = {m[1]: m.span() for m in _BLOCK.finditer(self._table)}
        self._parse = parse
        self._read: dict[str, T] = {}

    def __getitem__(self, key: str) -> T:
        found = self._read.get(key)
        if found is None:
            start, end = self._spans[key]
            lines = self._table[start:end].split("\n")
            found = self._read[key] = self._parse(key, (line.split("\t")[1:] for line in lines))
        return found

    def __iter__(self) -> Iterator[str]:
        return iter(self._spans)

    def __len__(self) -> int:
        return len(self._spans)

    def __contains__(self, key: object) -> bool:
        return key in self._spans


def squash(text: str) -> str:
    """Key of a written form: letters and digits only, lower case."""
    return "".join(filter(str.isalnum, text.replace("&", "and").casefold()))


_QUIET = re.compile(r"[.'’‘\"“”()\[\]]")
_GAPS = re.compile(r"[^a-z0-9]+")


def name_key(name: str) -> str:
    """Key of the name of an act: lower case words, one space between them."""
    return _GAPS.sub(" ", _QUIET.sub("", name.lower().replace("&", " and "))).strip()


# --- cases ------------------------------------------------------------------


class Edition(NamedTuple):
    """One reading of a written reporter, such as ``F.2d`` or ``S.Ct.``."""

    name: str
    slug: str
    type: str
    first: int
    last: int
    places: frozenset[str]
    flags: frozenset[str]


_REPORTER_QUIET = re.compile(r"[\s.,'’()]+")


def reporter_key(text: str) -> str:
    """Key of a written reporter. Case counts: ``Us`` is not ``US``."""
    return _REPORTER_QUIET.sub("", text)


@lru_cache(maxsize=1)
def reporters() -> dict[str, tuple[Edition, ...]]:
    """Written reporter (see ``reporter_key``) to its possible editions."""
    found: dict[str, dict[str, Edition]] = defaultdict(dict)
    for form, name, _root, kind, first, last, places, flags in _rows("reporters.tsv.gz"):
        states = frozenset(p.split(";")[0].split(":")[1] for p in places.split("|") if ":" in p)
        edition = Edition(
            name,
            squash(name),
            kind,
            int(first or 0),
            int(last or 9999),
            states,
            frozenset(flags.split(",")),
        )
        known = found[reporter_key(form)].get(name)
        if known is None or "edition" in edition.flags:
            found[reporter_key(form)][name] = edition
    for form, name in _MORE_REPORTERS.items():
        original = next(e for e in found[reporter_key(name)].values() if e.name == name)
        found[reporter_key(form)].setdefault(name, original)
    return {key: tuple(editions.values()) for key, editions in found.items()}


#: Common written forms that reporters-db does not list.
_MORE_REPORTERS = {"N.E.3rd": "N.E.3d", "Fed.Appx.": "F. App'x", "Fed. App'x.": "F. App'x"}


@lru_cache(maxsize=1)
def reporter_courts() -> dict[str, str]:
    """Edition to the one court it reports."""
    return {
        row[0]: row[2] for row in _rows("reporter_court.tsv") if not row[3] or float(row[3]) >= 0.97
    }


class Decision(NamedTuple):
    """A decision of the Supreme Court."""

    volume: int
    page: int
    year: str
    name: str
    last: int
    parallel: tuple[str, ...]


_PARALLEL = {"S. Ct.": "sct", "L. Ed.": "led", "L. Ed. 2d": "led2d"}


def _decisions(volume: str, rows: Iterator[list[str]]) -> list[Decision]:
    found = [
        Decision(
            int(volume), int(page), year, name, int(last or page), tuple(c for c in (sct, led) if c)
        )
        for page, year, name, sct, led, last in rows
    ]
    found.sort(key=lambda d: d.page)
    return found


class Scotus:
    """Every decision in the U.S. Reports, found by any of its citations."""

    def __init__(self) -> None:
        self.pages = Blocks("scotus.tsv.gz", _decisions)

    @cached_property
    def volumes(self) -> dict[tuple[str, str], list[tuple[int, Decision]]]:
        """Volume of a parallel reporter to its first pages."""
        found: dict[tuple[str, str], list[tuple[int, Decision]]] = defaultdict(list)
        for row in (d for rows in self.pages.values() for d in rows):
            for cite in row.parallel:
                volume, _, rest = cite.partition(" ")
                reporter, _, first = rest.rpartition(" ")
                found[_PARALLEL[reporter], volume].append((int(first), row))
        return found

    def find(self, slug: str, volume: str, page: int) -> list[Decision]:
        """Decisions that start at this page."""
        if slug == "us":
            return [d for d in self.pages.get(volume, ()) if d.page == page]
        return [d for first, d in self.volumes.get((slug, volume), ()) if first == page]

    def near(self, slug: str, volume: str, pin: str) -> Decision | None:
        """Return the decision in a parallel reporter that starts closest before a page."""
        lead = re.match(r"\d+", pin)
        rows = [
            (first, d)
            for first, d in self.volumes.get((slug, volume), [])
            if lead and first <= int(lead[0])
        ]
        return max(rows, key=lambda x: x[0])[1] if rows else None

    def around(self, volume: int, page: int) -> list[Decision]:
        """Decisions of the U.S. Reports that contain this page."""
        rows = self.pages.get(str(volume), [])
        i = bisect_right(rows, page, key=lambda d: d.page)
        hits = [d for d in rows[max(0, i - 6) : i] if d.page <= page <= d.last]
        started = [d for d in hits if d.last > d.page]
        return started or hits


@lru_cache(maxsize=1)
def scotus() -> Scotus:
    """Return the index of Supreme Court decisions."""
    return Scotus()


# --- courts -----------------------------------------------------------------


class Court(NamedTuple):
    """A court, as one written form describes it."""

    id: str
    name: str
    place: str
    level: str
    first: int
    last: int


@lru_cache(maxsize=1)
def courts() -> dict[str, tuple[Court, ...]]:
    """Written court (see ``squash``) to the courts it can mean."""
    found: dict[str, dict[str, Court]] = defaultdict(dict)
    for form, court, name, place, level, first, last in _rows("courts.tsv.gz"):
        found[court_key(form)][court] = Court(
            court, name, place, level, int(first or 0), int(last or 9999)
        )
    return {key: tuple(value.values()) for key, value in found.items()}


_ORDINAL = re.compile(r"(\d)(?:nd|rd)\b")


def court_key(text: str) -> str:
    """Key of a written court. ``2nd`` counts as ``2d``."""
    return squash(_ORDINAL.sub(r"\1d", text))


# --- federal law ------------------------------------------------------------


@lru_cache(maxsize=1)
def usc() -> Mapping[str, dict[str, tuple[str, str, str]]]:
    """Title, then section, to status, new place and heading."""
    return Blocks(
        "usc.tsv.gz",
        lambda _title, rows: {
            section: (status, target, title) for section, status, target, title in rows
        },
    )


@lru_cache(maxsize=1)
def cfr() -> Mapping[str, dict[str, str]]:
    """Title, then section or part (``p240``), to its heading where known."""
    return Blocks("cfr.tsv.gz", lambda _title, rows: dict(rows))


#: Name, in the form of ``name_key``, to postal code.
STATE_NAMES = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca", "colorado": "co",
    "connecticut": "ct", "delaware": "de", "florida": "fl", "georgia": "ga", "hawaii": "hi", "idaho": "id",
    "illinois": "il", "indiana": "in", "iowa": "ia", "kansas": "ks", "kentucky": "ky", "louisiana": "la",
    "maine": "me", "maryland": "md", "massachusetts": "ma", "michigan": "mi", "minnesota": "mn",
    "mississippi": "ms", "missouri": "mo", "montana": "mt", "nebraska": "ne", "nevada": "nv",
    "new hampshire": "nh", "new jersey": "nj", "new mexico": "nm", "new york": "ny", "north carolina": "nc",
    "north dakota": "nd", "ohio": "oh", "oklahoma": "ok", "oregon": "or", "pennsylvania": "pa",
    "rhode island": "ri", "south carolina": "sc", "south dakota": "sd", "tennessee": "tn", "texas": "tx",
    "utah": "ut", "vermont": "vt", "virginia": "va", "washington": "wa", "west virginia": "wv",
    "wisconsin": "wi", "wyoming": "wy", "district of columbia": "dc",
}  # fmt: skip
_SHORT_STATES = {
    "ala": "al", "ariz": "az", "ark": "ar", "cal": "ca", "colo": "co", "conn": "ct", "del": "de", "fla": "fl",
    "ga": "ga", "haw": "hi", "ill": "il", "ind": "in", "kan": "ks", "ky": "ky", "la": "la", "me": "me", "md": "md",
    "mass": "ma", "mich": "mi", "minn": "mn", "miss": "ms", "mo": "mo", "mont": "mt", "neb": "ne", "nev": "nv",
    "nh": "nh", "nj": "nj", "nm": "nm", "ny": "ny", "nc": "nc", "nd": "nd", "okla": "ok", "or": "or", "ore": "or",
    "pa": "pa", "ri": "ri", "sc": "sc", "sd": "sd", "tenn": "tn", "tex": "tx", "vt": "vt", "va": "va",
    "wash": "wa", "wva": "wv", "wis": "wi", "wyo": "wy", "dc": "dc", "oh": "oh", "ohio": "oh", "iowa": "ia",
}  # fmt: skip


class NamedRule(NamedTuple):
    """A regulation people cite by name."""

    name: str
    title: str
    place: str
    unit: str


@lru_cache(maxsize=1)
def named_rules() -> dict[str, NamedRule]:
    """Name (see ``name_key``) of a regulation to its place in the CFR."""
    return {name_key(row[0]): NamedRule(*row) for row in _rows("cfr_named.tsv")}


class Law(NamedTuple):
    """An act or code that a name can mean."""

    name: str
    id: str  # USLM path for federal law, code id for state law
    place: str  # "us" or "us-ca"
    base: str  # where it starts: "15:78a", or "8/101" in a state code
    transform: str  # how a state act's own section numbers become code sections
    year: str
    whole_code: bool = False


@lru_cache(maxsize=1)
def laws() -> dict[str, tuple[Law, ...]]:
    """Name (see ``name_key``) to the acts and codes it can mean."""
    found: dict[str, dict[tuple[str, str], Law]] = defaultdict(dict)
    dated: dict[str, dict[tuple[str, str], Law]] = defaultdict(dict)
    for act, name, kind, place, year, _number in _rows("acts.tsv.gz"):
        key = name_key(name)
        if len(key) < 3 or key in _NOT_A_NAME:
            continue
        law = Law(name, act, "us", place, "", year, kind == "code" and act.count("/") == 3)
        found[key][act, ""] = law
        if match := _DATED.fullmatch(key):
            dated[match[1]][act, ""] = law
    for name, place, code, first, _last, transform in _rows("state_acts.tsv"):
        found[name_key(name)][code, first] = Law(name, code, place, first, transform, "")
    for form, place, code in _rows("state_code_forms.tsv"):
        key = name_key(form)
        if len(squash(form)) > 4 and not any(law.base for law in found.get(key, {}).values()):
            found[key][code, ""] = Law(form, code, place, "", "{n}", "", True)
    for name, code in STATE_NAMES.items():
        title = name.title().replace(" Of ", " of ")
        for form in (f"{title} Uniform Commercial Code", f"Uniform Commercial Code of {title}"):
            key = name_key(form)
            if key not in found:
                place = f"us-{code}"
                found[key] = {("us-ucc", place): Law(form, "us-ucc", place, "", "{n}", "", True)}
    for key, readings in dated.items():
        if (
            key not in found
            and " " in key
            and len({law.id.split("/t")[0] for law in readings.values()}) == 1
        ):
            found[key] = readings
    for name, act in _MORE_LAWS.items():
        if act in found and name not in found:
            found[name] = found[act]
    for name, act, place in _BY_HAND:
        key = name_key(name)
        old = next(iter(found.get(key, {}).values()), None)
        found[key] = {(act, ""): Law(name, old.id if old and not act else act, "us", place, "", "")}
    return {key: tuple(value.values()) for key, value in found.items()}


def state_code(text: str) -> str | None:
    """``us-ca`` for ``California`` and ``Cal.``."""
    key = name_key(text)
    code = STATE_NAMES.get(key) or _SHORT_STATES.get(key.replace(" ", ""))
    return f"us-{code}" if code else None


@lru_cache(maxsize=1)
def laws_at() -> dict[str, Law]:
    """Section of the US Code to the oldest act that begins there."""
    found: dict[str, dict[str, Law]] = defaultdict(dict)
    for readings in laws().values():
        for law in readings:
            if law.base and law.year and law.id.startswith(("/us/act/", "/us/pl/")):
                found[law.base].setdefault("/".join(law.id.split("/")[:5]), law)
    return {base: min(acts.values(), key=lambda x: x.year) for base, acts in found.items()}


_DATED = re.compile(r"(.+?)(?: of)? \d{4}")
_NOT_A_NAME = frozenset(
    {"act", "code", "law", "laws", "the act", "the code", "general laws", "public law"}
)
#: Laws that the Popular Name Tool lacks, or starts at an unhelpful place. An empty act keeps the known one.
_BY_HAND = (
    ("Stark Law", "/us/usc/t42", "42:1395nn"),
    ("Anti-Kickback Statute", "/us/usc/t42", "42:1320a-7b/b"),
    ("False Claims Act", "/us/usc/t31", "31:3729"),
    ("Hart-Scott-Rodino Antitrust Improvements Act of 1976", "", "15:18a"),
    ("Stark Laws", "/us/usc/t42", "42:1395nn"),
    ("Bank Merger Act", "/us/usc/t12", "12:1828/c"),
    ("HSR Act", "/us/pl/94/435", "15:18a"),
    ("Hart-Scott-Rodino Act", "/us/pl/94/435", "15:18a"),
)
#: Everyday names, each pointing to a name in the tables.
_MORE_LAWS = {
    "1933 act": "securities act of 1933",
    "1934 act": "securities exchange act of 1934",
    "1940 act": "investment company act of 1940",
    "advisers act": "investment advisers act of 1940",
    "trust indenture act": "trust indenture act of 1939",
    "irc": "internal revenue code",
    "tax code": "internal revenue code",
    "united states bankruptcy code": "bankruptcy code",
    "dodd frank act": "dodd frank wall street reform and consumer protection act",
    "sarbanes oxley act": "sarbanes oxley act of 2002",
    "aca": "patient protection and affordable care act",
    "families first act": "families first coronavirus response act",
    "general corporation law of the state of delaware": "delaware general corporation law",
    "ffdca": "fdca",
    "ucc": "uniform commercial code",
    "fdi act": "federal deposit insurance act",
    "medicare modernization act of 2003": "medicare prescription drug improvement and modernization act of 2003",
    "medicare modernization act": "medicare prescription drug improvement and modernization act of 2003",
}


def _places(_act: str, rows: Iterator[list[str]]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for section, place in rows:
        found.setdefault(section, []).append(place)
    return found


class ActSections:
    """Where the sections of each act are in the Code.

    The lookup order is the one ``tools/build_usc.py`` documents and measures.
    """

    def __init__(self) -> None:
        self.rows = Blocks("act_sections.tsv.gz", _places)
        self.acts = sorted(self.rows)

    def find(self, act: str, number: str, subs: tuple[str, ...]) -> list[str]:
        """Places such as ``15:78j/b`` for section ``10(b)`` of an act."""
        ups = [act]
        while ups[-1].count("/") > (4 if act.startswith(("/us/pl", "/us/act")) else 2):
            ups.append(ups[-1].rsplit("/", 1)[0])
        downs: list[str] = []
        i = bisect_left(self.acts, act + "/")
        while i < len(self.acts) and self.acts[i].startswith(act + "/"):
            downs.append(self.acts[i])
            i += 1
        for look in (self._prefix, self._inside):
            for up in ups:
                if hit := look(up, number, subs):
                    return hit
            if hit := [h for down in downs for h in look(down, number, subs)]:
                return list(dict.fromkeys(hit))
        return []

    def _prefix(self, act: str, number: str, subs: tuple[str, ...]) -> list[str]:
        table = self.rows.get(act)
        if not table:
            return []
        for n in range(len(subs), -1, -1):
            if hit := table.get(number + "".join(f"({s})" for s in subs[:n])):
                rest = "".join(f"/{s}" for s in subs[n:])
                return [_place(h, rest) for h in hit]
        return []

    def _inside(self, act: str, number: str, _subs: tuple[str, ...]) -> list[str]:
        table = self.rows.get(act, {})
        hits = [
            h
            for section, places in table.items()
            if section.startswith(number + "(")
            for h in places
        ]
        return list(dict.fromkeys(h if h.endswith("/note") else h.split("/")[0] for h in hits))


def _place(target: str, rest: str) -> str:
    if target.endswith("/note"):
        return target
    return target[:-1] if target.endswith("/") else target + rest


@lru_cache(maxsize=1)
def act_sections() -> ActSections:
    """Return the index of act sections."""
    return ActSections()


# --- state law --------------------------------------------------------------


class StateCode(NamedTuple):
    """A state code."""

    id: str
    place: str
    name: str
    cite: str
    pattern: re.Pattern[str]
    url: str


@lru_cache(maxsize=1)
def state_codes() -> dict[str, StateCode]:
    """Code id to code."""
    return {
        code: StateCode(code, place, name, cite, re.compile(pattern), url)
        for place, code, name, cite, pattern, url in _rows("state_codes.tsv")
    }


@lru_cache(maxsize=1)
def state_forms() -> dict[str, tuple[str, ...]]:
    """Written form (see ``squash``) to the codes it can mean."""
    acts = {squash(row[0]) for row in _rows("state_acts.tsv")}
    acts -= {"rs"}
    found: dict[str, dict[str, None]] = defaultdict(dict)
    for form, _, code in _rows("state_code_forms.tsv"):
        key = squash(form)
        for ending in ("tit", "art", "ch"):
            if key.endswith(ending) and re.search(rf"\b{ending}\.?$", form):
                key = key[: -len(ending)]
        if key not in acts:
            found[key][code] = None
        if m := re.fullmatch(r"Md\. Code Ann\., (.+)", form):
            for other in (f"Md. {m[1]} Code Ann.", f"Md. {m[1]} Code", f"Md. Ann. Code {m[1]}"):
                found[squash(other)].setdefault(code, None)
    names = {f"us-{code}": name for name, code in STATE_NAMES.items()}
    for form, place, code in _rows("state_code_forms.tsv"):
        if rest := _without_state(form, place):  # "Texas Rev. Civ. Stat."
            found[squash(names[place] + rest)].setdefault(code, None)
    found["rs"] = dict.fromkeys(("us-la-rs", "us-nj-stat"))
    return {key: tuple(codes) for key, codes in found.items()}


def _without_state(form: str, place: str) -> str:
    """``Penal Code`` for ``Cal. Penal Code``; empty when the form does not begin with a state."""
    words = form.split()
    for n in (3, 2, 1):
        if len(words) > n and state_code(" ".join(words[:n])) == place:
            return " ".join(words[n:])
    return ""


@lru_cache(maxsize=64)
def home_forms(place: str) -> dict[str, tuple[str, ...]]:
    """How the courts of a state write its own codes: ``Penal Code``, ``Code Ann.``."""
    found: dict[str, dict[str, None]] = defaultdict(dict)
    for form, where, code in _rows("state_code_forms.tsv"):
        if where == place and (rest := _without_state(form, place)) and rest[0].isupper():
            key = squash(rest)
            if key.startswith("code") or (("code" in key or "law" in key) and len(key) > 6):
                found[key][code] = None
                if m := re.fullmatch(r"Code (.+?)(?: Ann\.)?", rest):  # "Civ. Proc. Code"
                    found[squash(m[1] + " Code")].setdefault(code, None)
    if not any(key == "code" for key in found) and "codeann" in found:
        found["code"] = found["codeann"]
    return {key: tuple(codes) for key, codes in found.items()}


@lru_cache(maxsize=1)
def _ucc() -> dict[tuple[str, str], tuple[str, str]]:
    return {(place, key): (code, target) for place, code, key, target, _ in _rows("ucc_states.tsv")}


def ucc_section(place: str, section: str) -> tuple[str, str] | None:
    """Code and section where a state enacted a section of the Uniform Commercial Code."""
    table = _ucc()
    if (exact := table.get((place, section))) and "{n}" not in exact[1]:
        return exact
    article, _, number = section.partition("-")
    rule = table.get((place, article))
    return (rule[0], rule[1].replace("{n}", number)) if rule else None


def load_small() -> None:
    """Read the tables that every text needs. The large ones wait for a citation that needs them."""
    for table in (
        reporters, reporter_courts, courts, named_rules, laws, laws_at, state_codes, state_forms, _ucc,
    ):  # fmt: skip
        table()


def load_all() -> None:
    """Read every table, all rows included."""
    load_small()
    scotus().volumes  # noqa: B018
    act_sections()
    for table in (usc(), cfr()):
        list(table.values())
