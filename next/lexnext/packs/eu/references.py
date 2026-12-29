# ruff: noqa: E501, RUF001
"""Put it together: which provision of which law, and which case of which court."""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import cache, cached_property, lru_cache, partial
from importlib.resources import files
from typing import Any, Final

from lexnext import ReferenceValue
from lexnext.scanning import AnyPattern

from .abroad import abroad
from .eu_law import Instrument, eu_law, eu_reader
from .eu_tables import act_names
from .provisions import SAME, Chain, Item, reader
from .rules import Law, Names, Rules, Words, any_of, expand, fold, rules
from .scan import Finder, Places, outline, starts_with
from .values import values

_ALIAS: Final = re.compile(
    r"\(\s?[^()\n]{0,40}?[«„“\"'‘]?(?P<alias>[A-ZÄÖÜÁÉÍÓÚÀÈÇ][\w-]{2,14})[»“”\"'’]?\s?\)"
)
_DIGIT: Final = re.compile(r"\d")
_FILL: Final = re.compile(r"\{(\w+)\}")
_OWNER_REACH: Final = 400
_SHORT_NAME: Final = 8
_PART_OF_WORD: Final = re.compile(r"\w-\0|\0-[^\W\d_]")
_ALIAS_REACH: Final = 260
_NAME_ALIAS_REACH: Final = 48
_SAME_REACH: Final = 4000
_BRACKET_REACH: Final = 300
_IN_BRACKETS: Final = re.compile(r"\s{0,3}[(\[][^()\[\]\n]{1,90}[)\]].{0,2}")


@dataclass(frozen=True, slots=True)
class Mention:
    """One reference in the text."""

    start: int
    end: int
    kind: str
    """``legislation``, ``case``, ``treaty``, ``rule``, ``court`` or ``other``."""
    value: ReferenceValue
    raw_score: float
    rule_id: str
    antecedent: int | None = None
    """Index, in the same list, of the mention that a short form points at."""


@dataclass(frozen=True, slots=True)
class Court:
    """A court named in the text."""

    start: int
    end: int
    id: str
    name: str
    chamber: str | None = None


@dataclass(frozen=True, slots=True)
class _Pattern:
    finder: Finder
    more: AnyPattern | None
    options: Mapping[str, Any]


@dataclass(frozen=True)
class _Local:
    """A kind of court that has a seat in many places. Its pattern is made when a text names one."""

    words: frozenset[str]
    make: Callable[[], Finder]
    id: str
    name: str

    @cached_property
    def finder(self) -> Finder:
        return self.make()


def _first_words(names: list[str]) -> frozenset[str]:
    """Return the start of each name, as folded text has it."""
    return frozenset(re.split(r"\W", name.casefold())[0] for name in names)


class ReferenceReader:
    """Finds legal references in one language."""

    def __init__(self, language: Rules) -> None:  # noqa: PLR0915
        self._language = language
        self._lang = language.code
        data = language.data
        self._values = values(language.code)
        self._provisions = reader(language.code)
        self._eu = eu_reader(language.code)
        self._slug_map = data["language"].get("slug", {})
        self._places = {
            fold(s): place for place, same in data.get("places", {}).items() for s in same
        }
        self._laws: Names[Law] = Names(capitals=data["language"].get("capital_names", False))
        self._by_id: dict[str, Law] = {}
        self._cited: dict[str, list[Law]] = {}
        self._countries = {c: language.compile(p) for c, p in data.get("countries", {}).items()}
        self._abroad = abroad(language.code)
        self._home = lru_cache(maxsize=4)(self._count_home)
        self._load_laws(data)
        self._load_courts(data)
        held = {x.jurisdiction.partition("-")[0] for x in self._by_id.values()}
        self._held = frozenset((held | {language.country}) - {"eu", "int", ""})
        link = data["provisions"]
        self._link = language.compile(link.get("link", ""), ignore_case=True)
        self._link_back = language.compile(link.get("link_back", r"[\s,:]{1,4}"), ignore_case=True)
        self._other_after = language.compile(link.get("not_law_after", "(?!)"), ignore_case=True)
        self._other_before = language.compile(
            rf"(?:{link.get('not_law_before', '(?!)')})\Z", ignore_case=True
        )
        self._inner_before = language.compile(rf"(?:{link.get('not_inner_before', '(?!)')}) ?\Z")
        self._link_far = (
            language.compile(rf"(?:{link['link_far']}) ?", ignore_case=True)
            if "link_far" in link
            else None
        )
        self._heading = re.compile(
            r"[^\S\n]*(?:\n|$|\.?[^\S\n]*[-–—:][^\S\n]"
            # A line with a title. "Article 9 is repealed." is a sentence.
            r"|[-–:.]?[^\S\n]*(?:\S[^\n.]{0,90}|[^\sa-zß-öø-ÿ][^\n.]{0,90}\.)[^\S\n]*\n"
            r"|[^\n]{0,120}?(?:\.{4}|(?: \.){4}|…{2}))"  # a line of a table of contents
        )
        # "Article 5. The seller …", "Article 5  The seller …": the provision itself, after a finished sentence
        self._apart = re.compile(r"\.?[^\S\n]{2,8}\S")
        self._opens_provision = re.compile(
            r"(?:[.:][^\S\n]{1,8}|[^\S\n]{2,8})(?:[(„“«]?[^\W\d_a-zß-öø-ÿ]|\(|\d{1,2}\.[^\S\n])"
            r"|[^\S\n][^\W\d_a-zß-öø-ÿ][^\W\d_A-ZÀ-Þ]{2}"
        )
        self._list_number = re.compile(r"(?:\d{1,3}\.[^\S\n]{0,4})?")
        self._acts = self._patterns(data.get("act", []))
        self._cases = self._patterns(data.get("case", []))
        self._others = self._patterns(data.get("other", []))
        self._regions = [
            (region, language.compile(rf"(?<!\w){any_of(words)}", ignore_case=True))
            for region, words in data.get("regions", {}).items()
        ]
        pointing = data.get("pointing", {})
        self._own = Finder(language.compile(pointing.get("own", "(?!)"), ignore_case=True))
        self._same = Finder(language.compile(pointing.get("same", "(?!)"), ignore_case=True))
        self._standing = (
            language.compile(pointing["standing"], ignore_case=True)
            if "standing" in pointing
            else None
        )
        self._same_inside = pointing.get("same_inside", False)
        self._alias_form = language.compile(pointing.get("alias_form", ".*"))
        self._alias_reach: int = pointing.get("alias_reach", _ALIAS_REACH)
        self._alias = language.compile(pointing["alias"]) if "alias" in pointing else None
        self._law_word = language.compile(pointing["law_word"]) if "law_word" in pointing else None
        self._defines = language.compile(pointing["defines"]) if "defines" in pointing else None
        self._founding = language.compile(
            rf"(?:{pointing.get('founding', '(?!)')})\Z", ignore_case=True
        )
        self._amending = language.compile(
            rf"(?:{pointing.get('amending', '(?!)')})\Z", ignore_case=True
        )
        self._unknown = language.compile(link.get("unknown_law", "(?!)"))
        self._owner = (
            language.compile(rf"(?<!\w)(?:{link['owner']}) ", ignore_case=True)
            if "owner" in link
            else None
        )
        self._carry = re.compile(link.get("carry", "(?!)"))
        self._keeps = (
            language.compile(rf"(?:{link['keeps_law']}) ?", ignore_case=True)
            if "keeps_law" in link
            else None
        )
        self._amends = (
            language.compile(link["amends"], ignore_case=True) if "amends" in link else None
        )
        self._amends_end = re.compile(link.get("amends_end", "(?!)"), re.MULTILINE)
        self._foreign_named = language.compile(link.get("foreign_named", "(?!)"))
        self._foreign = Finder(language.compile(link.get("foreign_law", "(?!)")))
        self._said = language.compile(link.get("said", "(?!)"), ignore_case=True)
        self._eu_suffix: dict[str, str] = link.get("eu_suffixes", {})
        ends = "|".join(sorted(self._eu_suffix, key=len, reverse=True))
        self._eu_number = re.compile(rf"(\d+)[\s-]?({ends})") if ends else None
        self._stand_ins = {
            word: tuple(kinds) for word, kinds in pointing.get("stand_ins", {}).items()
        }
        self._ranks = {
            fold(s): rank
            for rank, words in data.get("ranks", {}).items()
            for w in words
            for s in expand(w)
        }

    # ------------------------------------------------------------ set-up

    def _load_laws(self, data: Mapping[str, Any]) -> None:
        country = self._language.country
        rows = {row["id"]: row for row in _table(self._lang)}
        for item in data.get("law", []):
            row = rows.get(item["id"], {})
            law = (
                _eu_act(item["id"], item["names"][0], self._lang)
                if "title" not in item and "title" not in row
                else Law(
                    id=item["id"],
                    title=item["title"] if "title" in item else row["title"],
                    jurisdiction=item.get("jurisdiction", country),
                    kind=item.get("kind", "legislation"),
                    url=item.get("url") or row.get("url") or None,
                    fields=(
                        *item.get("fields", {}).items(),
                        *((("eli", row["eli"]),) if row.get("eli") else ()),
                    ),
                    date=item.get("date") or row.get("date") or None,
                    older=tuple(item.get("older", [])),
                )
            )
            self._by_id[law.id] = law
            for name in item["names"]:
                self._laws.add(name, law)
            for name in item.get("ambiguous", []):
                self._laws.add(name, replace(law, ambiguous=True))
            for name in item.get("same_as", []):
                self._by_id[name] = law
            for way in item.get("cited", []):
                self._cited.setdefault(way, []).append(law)
        for row in rows.values():
            known = self._by_id.get(row["id"])
            if known is None:
                region = row["id"].split(":", 1)[1].split("/", 1)[0]
                law = Law(
                    row["id"],
                    row["title"],
                    row.get("jurisdiction")
                    or (f"{country}-{region}" if region in data.get("regions", {}) else country),
                    url=row["url"] or None,
                    date=row.get("date") or None,
                    fields=(("eli", row["eli"]),) if row.get("eli") else (),
                )
                self._by_id[law.id] = law
            else:
                law = known
            for way in filter(None, row.get("cited", "").split("|")):
                self._cited.setdefault(way, []).append(law)
            for name in filter(None, row["names"].split("|")):
                self._laws.add(name, law)
            for name in filter(None, row["ambiguous"].split("|")):
                self._laws.add(name, replace(law, ambiguous=True))
        self._usual: dict[str, str] = data.get("usual", {})
        for way, laws in self._cited.items():
            # "The Act of 6 January 1978" is another key of the Act that alone bears the date, or is meant by it.
            dated = [x for x in laws if x.id != way and x.date and way.endswith(x.date)]
            usual = next((x for x in dated if x.id == self._usual.get(way)), None)
            if usual or len(dated) == 1:
                self._by_id[way] = usual or dated[0]
        titles: dict[str, Law] = {}
        for name in act_names():
            if name.language != self._lang:
                continue
            celex = name.celex.split("/")[0]
            if celex not in titles:
                titles[celex] = _eu_act(name.celex, name.name, self._lang)
            self._laws.add(name.name, replace(titles[celex], ambiguous=name.ambiguous))

    def _load_courts(self, data: Mapping[str, Any]) -> None:
        self._courts: Names[tuple[str, str]] = Names()
        self._home_courts: Names[tuple[str, str, str]] = Names()
        chambers = data.get("chambers", {})
        compile_ = self._language.compile
        self._chamber_before = (
            compile_(rf"(?<!\w)(?:{chambers['before']})\Z", ignore_case=True)
            if "before" in chambers
            else None
        )
        self._chamber_after = compile_(chambers.get("after", "(?!)(?P<chamber>)"), ignore_case=True)
        self._no_number = compile_(r"\S* ?\{number\}")
        self._local: list[_Local] = []
        with_place: dict[str, list[str]] = {}
        every: list[str] = []
        starts: list[str] = []
        place = self._language.macros["place"]
        self._described: list[tuple[AnyPattern, str]] = []
        for item in data.get("court", []):
            for name in item.get("home_names", []):
                self._home_courts.add(name, (item["id"], item["name"], item["home"]))
            if "pattern" in item:
                self._described.append((self._language.compile(item["pattern"]), item["id"]))
                continue
            spellings = [
                s for n in (*item.get("names", []), *item.get("abbr", [])) for s in expand(n)
            ]
            if not item["id"]:  # looks like a court and is none: "BFH/NV" is a journal
                for name in spellings:
                    self._courts.add(name, ("", ""), exact=True)
                continue
            starts += filter(None, spellings)
            short = [s for n in item.get("abbr", []) for s in expand(n)]
            if item.get("place"):
                link = item.get("link", "")
                where = item.get("places", place)
                names = item.get("names", [])
                head = rf"(?:(?i:{any_of(names)})|{any_of(short)})(?:,? (?i:{link}))?"
                pattern = rf"{head} ?(?P<place>{where})"
                self._local.append(
                    _Local(
                        _first_words(spellings),
                        partial(
                            self._local_finder,
                            pattern,
                            rf"(?<!\w){outline(filter(None, spellings))}",
                        ),
                        item["id"],
                        item["name"],
                    )
                )
                # Courts with one list of places share it here: the pattern is ten times shorter so.
                with_place.setdefault(where, []).append(head)
            else:
                for name in item.get("names", []):
                    self._courts.add(name, (item["id"], item["name"]))
                for name in item.get("abbr", []):
                    self._courts.add(name, (item["id"], item["name"]), exact=True)
                every += [f"(?i:{any_of([s])})" if len(s) > 6 else any_of([s]) for s in spellings]
        for where, heads in with_place.items():
            heads.sort(key=lambda h: len(self._language.fill(h)), reverse=True)
            placed = self._language.fill(f"(?:{'|'.join(heads)}) ?(?:{where})")
            every.append(re.sub(r"\(\?P<\w+>", "(?:", placed))
        every.sort(key=len, reverse=True)
        # The look ahead at the first letters spares the long list at most places of a text.
        self._language.macros["court"] = (
            f"(?:(?={starts_with(starts)})(?:" + "|".join(every) + "))" if every else "(?!)"
        )
        court = self._language.macros["court"]
        self._court_outline = (court, outline(starts, court) if every else court)

    def _local_finder(self, pattern: str, short: str) -> Finder:
        return Finder(self._language.compile(rf"(?<!\w)(?:{pattern})"), short)

    def _patterns(self, items: list[dict[str, Any]]) -> list[_Pattern]:
        out = []
        for item in items:
            loose = item.get("ignore_case", True)
            more = item.get("more")
            pattern = self._language.compile(item["pattern"], ignore_case=loose)
            out.append(
                _Pattern(
                    Finder(pattern, pattern.pattern.replace(*self._court_outline)),
                    self._language.compile(more, ignore_case=loose) if more else None,
                    item,
                )
            )
        return out

    # ------------------------------------------------------------ courts

    def court_value(self, court: Court, text: str = "", region: str = "") -> ReferenceValue:
        """Describe a court as a reference. The text tells whether it is one of another country."""
        above = {"cjeu": "eu", "eugc": "eu", "eucst": "eu", "echr": "int"}
        if court.id not in above:
            meant = self._abroad.beside(text, court.start, court.end) or self._elsewhere(
                text, region
            )
            if meant and meant not in self._held:
                return ReferenceValue(meant, "named", "unresolved", title=court.name)
        return ReferenceValue(
            above.get(court.id, self._language.country),
            "named",
            title=court.name,
            court=court.id,
        )

    def courts(self, text: str, words: Words | None = None) -> list[Court]:
        """List every court named in the text."""
        words = words or Words(text)
        found = [Court(s, e, *entries[0]) for s, e, entries in self._courts.find(text, words)]
        if shared := list(self._home_courts.find(text, words)):
            home = self._home(text)
            at_home = [(s, e, c) for s, e, entries in shared for c in entries if c[2] == home]
            found = [Court(s, e, c[0], c[1]) for s, e, c in at_home] + found
        places = Places(text) if self._local else None
        folded = text.casefold() if self._local else ""
        for local in self._local:
            if not any(word in folded for word in local.words):
                continue
            court, name = local.id, local.name
            for match in local.finder.finditer(places) if places else ():
                place = " ".join(match["place"].split())
                number = match.groupdict().get("number")
                key = f"{court}-{self._slug(self._places.get(fold(place), place))}" + (
                    f"-{number}" if number else ""
                )
                title = name if "{" in name else name + " {place}"
                if "{number}" in name and not number:
                    title = " ".join(self._no_number.sub(" ", name).split())
                found.append(
                    Court(match.start(), match.end(), key, title.format(place=place, number=number))
                )
        described: dict[str, str] = {}
        for pattern, prefix in self._described:
            for match in pattern.finditer(text):
                name = " ".join(match["name"].split())
                described[name] = f"{prefix}{self._slug(name)}"
                found.append(Court(match.start("name"), match.end(), described[name], name))
        if described:
            again: Names[tuple[str, str]] = Names()
            for name, slug in described.items():
                again.add_found(name, (slug, name))
            found += [
                Court(start, end, *entries[0]) for start, end, entries in again.find(text, words)
            ]
        out: list[Court] = []
        for item in sorted(found, key=lambda c: (c.start, -c.end)):
            if text[item.start - 1 : item.start] == ":" == text[item.end : item.end + 1]:
                continue  # part of an ECLI
            if not out or item.start >= out[-1].end:
                out.append(self._with_chamber(text, item, out[-1].end if out else 0))
        return [c for c in out if c.id]

    def _with_chamber(self, text: str, court: Court, floor: int) -> Court:
        """Widen a court to the chamber named before or after it."""
        if self._chamber_before is None:
            return court
        start, end, named = court.start, court.end, []
        low = max(floor, start - 160)
        if match := self._chamber_before.search(text[low:start]):
            start = low + match.start()
            named.append(match["chamber"])
        if match := self._chamber_after.match(text, end):
            end = match.end()
            named.append(match["chamber"])
        return replace(
            court,
            start=start,
            end=end,
            chamber=" ".join(", ".join(n.strip(" ,(-") for n in named).split()) or None,
        )

    def _slug(self, text: str) -> str:
        for old, new in self._slug_map.items():
            text = text.replace(old, new)
        plain = unicodedata.normalize("NFKD", text.casefold())
        return "-".join(
            re.findall(r"[a-z0-9]+", "".join(c for c in plain if not unicodedata.combining(c)))
        )

    # ------------------------------------------------------------ laws

    def _instruments(
        self, text: str, places: Places | None = None, words: Words | None = None
    ) -> list[Instrument]:
        places = places or Places(text)
        words = words or Words(text)
        found = list(self._eu.acts(text, places))
        home = self._home(text)
        for start, end, every in self._laws.find(text, words):
            laws = [
                x for x in every if self._countries and x.jurisdiction.partition("-")[0] == home
            ] or every
            law = laws[0]
            if not law.id:
                continue  # looks like a law and is none: "constitution de partie civile"
            if end - start <= _SHORT_NAME and _PART_OF_WORD.search(
                text[max(0, start - 2) : start] + "\0" + text[end : end + 2]
            ):
                continue  # "BGB-Gesellschaft" and "MüKo-BGB" do not cite the law
            others = tuple(sorted({x.id for x in laws}))
            form = "short" if end - start <= 8 else "named"
            unsure = others if len(others) > 1 else ()
            choices = [
                *laws,
                *(self._by_id[x] for one in laws for x in one.older if x in self._by_id),
            ]
            choices = choices if len({x.id for x in choices}) > 1 else []
            found.append(
                Instrument(
                    start, end, law, form, "name", 0.9, candidates=unsure, choices=tuple(choices)
                )
            )
        for item in self._acts:
            if item.options.get("home") and item.options["jurisdiction"] != home:
                continue  # "wet van 3 juli 1978" is Belgian only in a Belgian text
            for match in item.finder.finditer(places):
                found += self._numbered(match, item)
        found += [
            Instrument(m.start(), m.end(), None, "relative", "own")
            for m in self._own.finditer(places)
        ]
        found += [
            Instrument(m.start(), m.end(), None, "relative", "foreign", 0.5)
            for m in self._foreign.finditer(places)
        ]
        found = _settle(_longest(found))
        found = self._add_aliases(text, found, words)
        return self._add_same(places, found)

    def _count_home(self, text: str) -> str:
        """Say whose laws a name means when countries with one language share it, such as "Grondwet"."""
        counts = {
            country: sum(1 for _ in signs.finditer(text))
            for country, signs in self._countries.items()
        }
        own = self._language.country
        return max(counts, key=lambda c: (counts[c], c == own)) if any(counts.values()) else own

    def _numbered(self, match: re.Match[str], item: _Pattern) -> Iterator[Instrument]:
        current: re.Match[str] | None = match
        while current is not None:
            groups = {**match.groupdict(), **{k: v for k, v in current.groupdict().items() if v}}
            if current is not match:
                groups |= {k: current.groupdict().get(k) for k in ("number", "year", "date")}
            law = self._law_from(groups, item.options)
            if law is None:
                return
            start = current.start() if current is match else current.start("number")
            law, choices = self._which(match.string, current, groups, item.options, law)
            if item.options.get("known") and not choices and law.id not in self._by_id:
                return
            unsure = (
                tuple(sorted({x.id for x in choices})) if not law.id or law not in choices else ()
            )
            score = 0.7 if choices else 1.0
            yield Instrument(
                start,
                current.end(),
                law,
                "full",
                item.options["name"],
                score,
                candidates=unsure if len(unsure) > 1 else (),
                choices=choices,
            )
            current = item.more.match(match.string, current.end()) if item.more else None

    def _law_from(self, groups: dict[str, str | None], options: Mapping[str, Any]) -> Law | None:
        parts = self._fill_parts(groups, options)
        work = _fill(options["id"], parts) if "id" in options else ""
        if work is None:
            return None
        if known := self._by_id.get(work):
            return known
        linked = "url" in options and ("url_if" not in options or groups.get(options["url_if"]))
        url = _fill(options["url"], parts) if linked else None
        title = " ".join(str(groups.get("title") or "").split())
        fields = tuple(
            (key, filled)
            for key, t in options.get("fields", {}).items()
            if (filled := _fill(t, parts))
        )
        return Law(
            work,
            title or options.get("title") or work.partition(":")[2],
            options.get("jurisdiction", self._language.country),
            kind=options.get("kind", "legislation"),
            url=url,
            date=parts["date"] if "day" in parts else None,
            fields=fields,
        )

    def _which(
        self,
        text: str,
        match: re.Match[str],
        groups: dict[str, str | None],
        options: Mapping[str, Any],
        law: Law,
    ) -> tuple[Law, tuple[Law, ...]]:
        """Tell laws with the same number apart by the date or the region named beside them."""
        parts = self._fill_parts(groups, options)
        way = _fill(options.get("cited", options.get("id", "")), parts)
        known = tuple(self._cited.get(way or "", ()))
        if not known:
            return law, ()
        if "day" in parts:
            same = tuple(x for x in known if x.date == parts["date"])
            same = tuple(x for x in same if x.id != way) or same
            if len(same) == 1:
                return same[0], ()
            if usual := next((x for x in same if x.id == self._usual.get(way or "")), None):
                return usual, same
            if same:  # the date is all that the text settles
                dated = way if way and way.endswith(parts["date"]) else ""
                return replace(law, id=dated, title=dated.partition(":")[2], url=None), same
        elif any(x.jurisdiction != law.jurisdiction for x in known):
            after = re.match(r"[^\d.;()]{0,120}", text[match.end() : match.end() + 120])
            near = f"{match[0]} {after[0] if after else ''}"
            here = {region for region, pattern in self._regions if pattern.search(near)}
            same = tuple(x for x in known if x.jurisdiction.partition("-")[2] in here)
            if len(same) == 1:
                return same[0], ()
        if "day" in parts:
            return law, ()  # an act that the table does not have
        if len(known) == 1 and (known[0].id == law.id or options.get("cited")):
            return known[0], ()
        default = next((x for x in known if x.id == law.id), None)
        if default is None and law.id:
            known = (*known, law)
            law = replace(law, id="")
        return default or law, known

    def _fill_parts(
        self, groups: Mapping[str, str | None], options: Mapping[str, Any]
    ) -> dict[str, str]:
        parts = {k: " ".join(v.split()) for k, v in groups.items() if v}
        for key in ("page", "number", "year"):
            # A pattern cannot use one group name twice, so other places have "year_after" and "year_in".
            if other := parts.get(f"{key}_in") or parts.get(f"{key}_after"):
                parts.setdefault(key, other)
        for key in options.get("slugged", []):
            if key in parts:
                parts[key] = self._slug(parts[key])
        for key, found, wanted in options.get("tidy", []):
            if key in parts:
                parts[key] = re.sub(found, wanted, parts[key])
        if "rank" in options:
            parts["rank"] = options["rank"]
        elif "rank" in parts:
            parts["rank"] = self._ranks.get(fold(parts["rank"]), self._slug(parts["rank"]))
        if year := parts.get("year"):
            parts["year"] = _full_year(year)
        if "date" in parts:
            written = parts["date"]
            date = self._values.iso_date(written) or self._values.iso_date(
                f"{written} {parts.get('year', '')}"
            )
            date = date or self._values.iso_date(f"{written} de {parts.get('year', '')}")
            if not date and (mark := re.fullmatch(r"\d{1,2}([./-])\d{1,2}", written)):
                date = self._values.iso_date(f"{written}{mark[1]}{parts.get('year', '')}")
            if date:
                parts["date"] = date
                year, _, rest = date.partition("-")
                parts.setdefault("year", year)
                month, _, day = rest.partition("-")
                parts |= {"month": month, "day": day, "m": month.lstrip("0"), "d": day.lstrip("0")}
            else:
                del parts["date"]
        for key in ("number", "docket"):
            if key in parts:
                parts[key] = parts[key].replace("‑", "-").replace("–", "-").strip(" .,")
                parts[key] = re.sub(r"^(\d{1,3})[ .](\d{3})$", r"\1\2", parts[key])
                parts[key] = re.sub(r"(?<=\.\d) (?=[A-Z]{3})", "", parts[key])  # "15/09.3 TBOVR.C1"
        return parts

    def _add_aliases(
        self, text: str, found: list[Instrument], words: Words | None = None
    ) -> list[Instrument]:
        """Learn abbreviations that the text itself introduces: ``Ley 35/2003 … (LIIC)``."""
        names: dict[str, tuple[int, Instrument]] = {}
        starts = [f.start for f in found]
        if self._defines:
            at = {f.start: f for f in found if f.law is not None}
            for match in self._defines.finditer(text):
                if match.end() in at:
                    names.setdefault(match["alias"], (at[match.end()].end, at[match.end()]))
        base: Instrument | None = None
        found_name: re.Match[str] | None
        for i, item in enumerate(found):
            if item.law is None:
                continue
            if base is None or not self._is_amending(text, item):
                base = item
            after = starts[i + 1] if i + 1 < len(found) else len(text)
            reach = min(item.end + self._alias_reach, after)
            if self._founding.search(text[max(0, item.start - 60) : item.start]):
                continue  # "the Authority established by Regulation 1093/2010 (EBA)"
            if item.rule == "name":
                # A number brings a long title with it, a name does not: "the GDPR and this Agreement (DPA)".
                reach = min(reach, item.end + _NAME_ALIAS_REACH)
            found_name = _ALIAS.search(text, item.end, reach)
            if found_name and item.rule == "name" and found_name.start() > item.end + 3:
                found_name = None
            if (
                found_name
                and sum(c.isupper() for c in found_name["alias"]) > 1
                and self._alias_form.fullmatch(found_name["alias"])
            ):
                if self._is_alias(text[item.end : found_name.start("alias")], found_name["alias"]):
                    names.setdefault(found_name["alias"], (found_name.end(), base))
            elif self._alias and (
                found_name := self._alias.search(
                    text, item.end, min(max(reach, item.end + _ALIAS_REACH), after)
                )
            ):
                # "Decision 2010/87 … under Directive 95/46 (the 'SCC Decision')": the sort of act decides.
                letter = self._eu.letter(found_name["alias"].split()[-1])
                named = [
                    f
                    for f in found[max(0, i - 6) : i + 1]
                    if f.law and _celex_letter(f.law) == letter
                ]
                if letter is None or _celex_letter(base.law) == letter:
                    names.setdefault(found_name["alias"], (found_name.end(), base))
                elif named and item.start - named[-1].end < 2 * _ALIAS_REACH:
                    first = (
                        named[-2]
                        if len(named) > 1 and self._is_amending(text, named[-1])
                        else named[-1]
                    )
                    names.setdefault(found_name["alias"], (found_name.end(), first))
        if not names:
            return found
        aliases: Names[tuple[int, Instrument]] = Names()
        for name, entry in names.items():
            aliases.add_found(name, entry)
        extra = []
        for start, end, entries in aliases.find(text, words):
            known, item = entries[0]
            if start >= known:
                extra.append(
                    replace(
                        item,
                        start=start,
                        end=end,
                        form="short",
                        rule="alias",
                        score=0.85,
                        antecedent=item.start,
                    )
                )
        return _longest(found + extra)

    def _is_amending(self, text: str, item: Instrument) -> bool:
        return self._amending.search(text[max(0, item.start - 60) : item.start]) is not None

    def _is_alias(self, before: str, alias: str) -> bool:
        """Say whether ``(DPA)`` can stand for a law, or only shortens the words in front of it."""
        if self._law_word is None:
            return True
        words = re.findall(r"\w[\w-]*", before[-200:])
        if alias.casefold() in (w.casefold() for w in words[-5:]):
            return False
        # "AVV-X" is the edition X of the terms that AVV stands for.
        letters = [c.casefold() for c in alias.partition("-")[0].rstrip("s") if c.isalpha()]
        first = None
        for word in reversed(words):
            if not letters:
                break
            if word[0].casefold() == letters[-1]:
                letters.pop()
                first = word
            elif not (word.islower() and len(word) < 5):
                break
        if letters or first is None:
            return True
        return any(self._eu.letter(w) or self._law_word.fullmatch(w) for w in (first, words[-1]))

    def _add_same(self, places: Places, found: list[Instrument]) -> list[Instrument]:
        """Resolve ``the same law`` to the last law of that sort."""
        text = places.text
        extra: list[Instrument] = []
        named = [f for f in found if f.law is not None]
        starts = [f.start for f in named]
        every = [f.start for f in found]
        first = next(
            (f for f in named if f.law and f.law.kind == "treaty" and f.law.jurisdiction == "eu"),
            None,
        )
        if self._standing and first is not None:
            for match in self._standing.finditer(text):
                if first.start < match.start():
                    extra.append(
                        replace(
                            first,
                            start=match.start(),
                            end=match.end(),
                            form="supra",
                            rule="same",
                            score=0.7,
                            antecedent=first.start,
                        )
                    )
        for match in self._same.finditer(places):
            what = next((v for k, v in match.groupdict().items() if v and k.startswith("what")), "")
            words = self._stand_ins.get(fold(what)) or tuple(filter(None, (fold(what)[:5],)))
            letter = self._eu.letter(what) if what else None
            until = bisect_right(starts, match.start() - 1)
            before = [
                f for f in named[max(0, until - 40) : until] if match.start() - f.end < _SAME_REACH
            ]
            target = next(
                (
                    f
                    for f in reversed(before)
                    if any(w in fold(text[f.start : f.end]) for w in words)
                ),
                None,
            )
            typed = next(
                (f for f in reversed(before) if letter and _celex_letter(f.law) == letter), None
            )
            if typed is not None and (target is None or typed.start > target.start):
                target = typed
            inside = self._same_inside
            titled = next(
                (
                    f
                    for f in reversed(before)
                    if f.law
                    and any(
                        w in fold(f.law.title) if inside else fold(f.law.title).startswith(w)
                        for w in words
                    )
                ),
                None,
            )
            if titled is not None and (target is None or titled.start > target.start):
                target = titled
            target = target or next(
                (
                    f
                    for f in reversed(before)
                    if f.law and any(w in fold(f.law.title) for w in words)
                ),
                None,
            )
            if target is None and not words and before:
                last = found[bisect_right(every, match.start() - 1) - 1]
                target = last if last.law is not None else None
            if target is not None:
                extra.append(
                    replace(
                        target,
                        start=match.start(),
                        end=match.end(),
                        form="supra",
                        rule="same",
                        score=0.7,
                        antecedent=target.start,
                    )
                )
            else:
                extra.append(Instrument(match.start(), match.end(), None, "relative", "same", 0.4))
        return _longest(found + extra) if extra else found

    # ------------------------------------------------------------ joining provisions to laws

    def find(self, text: str, words: Words | None = None, region: str = "") -> list[Mention]:
        """List every reference, in the order of the text.

        ``region`` is the country of the locale, such as ``sn`` for a French text from Senegal.
        """
        return [self._as_abroad(text, m, region) for m in self._find(text, words)]

    @staticmethod
    def _own_annex(chain: Chain, law: Instrument | None) -> bool:
        """Say whether this is "Annex B" with no law beside it: in a contract, an annex of its own."""
        return law is None and all(item.path[0][0] == "annex" for item in chain.items)

    def _as_abroad(self, text: str, mention: Mention, region: str = "") -> Mention:
        """Take back the law of the own country where another country's is meant."""
        value = mention.value
        country = value.jurisdiction.partition("-")[0]
        if country not in self._held:
            return mention
        meant = self._abroad.beside(text, mention.start, mention.end) or self._elsewhere(
            text, region
        )
        if meant is None or meant in self._held:
            return mention
        return replace(
            mention,
            value=ReferenceValue(
                meant,
                value.form,
                "unresolved",
                pinpoint=value.pinpoint,
                date=value.date,
                fields=tuple(f for f in value.fields if f[0] in ("range_to", "docket")),
            ),
        )

    def _elsewhere(self, text: str, region: str = "") -> str | None:
        """Return the country of the text if the pack does not hold its law."""
        if self._countries:
            return self._home(text)
        country = self._abroad.where(text)
        if country:
            return country.code
        return region if region and region not in self._held else None

    def _find(self, text: str, words: Words | None = None) -> list[Mention]:  # noqa: PLR0915
        places = Places(text)
        instruments = self._instruments(text, places, words)
        starts = {f.start: f for f in instruments}
        ends = {f.end: f for f in instruments}
        ordered_ends = sorted(ends)
        used: set[int] = set()
        drafts: list[tuple[Mention, int | None]] = []
        cases = self._case_mentions(text, places)
        judged = {m.end for m in cases if m.value.pinpoint}
        in_case = _cover([(m.start, m.end) for m in cases])
        chains: list[tuple[Chain, Instrument | None, bool]] = []
        done = 0

        def has_law(chain: Chain) -> bool:
            return (
                self._law_after(text, chain, starts) is not None
                or self._law_before(text, chain, ends, ordered_ends, set()) is not None
            )

        for chain in self._provisions.find(text, has_law):
            if chain.start < done:
                continue
            if in_case(chain.start, chain.start + 1):
                continue  # a report that is ordered by section: "SozR 4-2500 § 106 Nr 26"
            before = text[max(0, chain.start - 8) : chain.start]
            if chain.start - len(before) + len(before.rstrip(" ,()\u00a0\n")) in judged:
                continue  # "§ 63" of a judgment
            law, after = self._law_after(text, chain, starts), True
            if not chain.inner and (law is None or "\n" in text[chain.end : law.start]):
                # "CONSTITUTION: - ARTICLE 59" and, on the next line, "STATUTE …"
                ahead = self._law_before(text, chain, ends, ordered_ends, used)
                if law is None or (ahead and ":" in text[ahead.end : chain.start]):
                    law, after = ahead, False
                    low = bisect_right(ordered_ends, ahead.end) if ahead else 0
                    high = bisect_right(ordered_ends, chain.start) if ahead else 0
                    between = (ends[end].law for end in ordered_ends[low:high])
                    if ahead and any(x and x.id != (ahead.law and ahead.law.id) for x in between):
                        # Other laws stand between them, so they are two references.
                        law, after = _pointer(ahead, chain, "heading", 0.8), True
            if (
                law is not None
                and law.start > chain.start
                and (law.rule == "own" or self._apart.match(text, chain.end))
                and self._is_heading(text, chain)
            ):
                continue
            if law is not None:
                used.add(law.start)
                done = max(done, law.end)
                while after:
                    more = self._provisions.go_on(text, law.end, chain)
                    found = self._law_after(text, more, starts) if more else None
                    if more is None or found is None:
                        break
                    chains.append((chain, law, after))
                    chain, law, done = more, found, found.end  # noqa: PLW2901
                    used.add(law.start)
            elif self._is_heading(text, chain) or self._not_law(text, chain):
                continue
            elif (
                self._owner
                and not chain.inner
                and self._owner.search(text, max(0, chain.start - 8), chain.end)
            ):
                law, after = self._law_owning(text, chain, instruments), True
            chains.append((chain, law, after))
        if self._keeps or self._amends:
            chains = self._kept(text, chains, instruments)
        for chain, law, after in self._pointed_back(text, self._carried(chains)):
            if not self._own_annex(chain, law):
                drafts += self._chain_mentions(chain, law, after=after)
        for i, item in enumerate(instruments):
            if (
                item.rule == "foreign"
                and item.start not in used
                and self._foreign_named.fullmatch(text, item.start, item.end)
            ):
                drafts.append((self._mention(item, item.start, item.end, ()), None))
            if item.start in used or item.law is None or item.law.ambiguous:
                continue
            if (
                item.rule == "same"
                or self._introduces(text, instruments, i)
                or self._defines_name(text, item)
            ):
                continue
            drafts.append((self._mention(item, item.start, item.end, ()), item.antecedent))
        drafts += [(m, None) for m in cases]
        covered = _cover([(m.start, m.end) for m, _ in drafts])
        for pattern in self._others:
            for match in pattern.finder.finditer(places):
                drafts += [
                    (m, None)
                    for m in self._other_list(match, pattern)
                    if not covered(m.start, m.end)
                ]
        return _finish(drafts)

    def _defines_name(self, text: str, item: Instrument) -> bool:
        """Say whether a name stands where the text introduces it: ``… (hereinafter: the Customs Code)``."""
        opens = text.rfind("(", max(0, item.start - 60), item.start)
        if self._alias is None or opens < 0:
            return False
        found = self._alias.match(text, opens)
        return found is not None and found.start("alias") <= item.start < found.end("alias")

    @staticmethod
    def _introduces(text: str, instruments: list[Instrument], i: int) -> bool:
        """Say whether a short name only stands in brackets after the full one: ``Civil Code (CC)``."""
        item, last = instruments[i], instruments[i - 1] if i else None
        return bool(
            last
            and last.law
            and item.law
            and last.law.id == item.law.id
            and item.rule in ("name", "alias")
            and _IN_BRACKETS.fullmatch(text, last.end, item.end + 3)
        )

    def _law_owning(
        self, text: str, chain: Chain, instruments: list[Instrument]
    ) -> Instrument | None:
        """Take the last law before ``its Article 38``, but not one named as changing or approving it."""
        i = bisect_right(instruments, chain.start, key=lambda f: f.start) - 1
        while i > 0 and instruments[i - 1].law and self._is_amending(text, instruments[i]):
            i -= 1
        if i < 0 or instruments[i].law is None or chain.start - instruments[i].end > _OWNER_REACH:
            return None
        last = instruments[i]
        return _pointer(last, chain, "owner", 0.6)

    def _kept(
        self,
        text: str,
        chains: list[tuple[Chain, Instrument | None, bool]],
        instruments: list[Instrument],
    ) -> list[tuple[Chain, Instrument | None, bool]]:
        """Give a bare provision the law of the one just before it, or the law that the text around it amends."""
        amended = self._amended(text, instruments)
        out: list[tuple[Chain, Instrument | None, bool]] = []
        for chain, law, after in chains:
            if law is None and chain.inner:
                out.append((chain, law, after))
                continue
            if law is None and out:
                before, last, behind = out[-1]
                end = last.end if last is not None and behind else before.end
                if (
                    self._keeps
                    and last is not None
                    and last.law is not None
                    and chain.contract == before.contract
                    and chain.items[0].path[0][0] == before.items[-1].path[0][0]
                    and end < chain.start <= end + 240
                    and self._keeps.fullmatch(text, end, chain.start)
                ):
                    out.append((chain, _pointer(last, chain, "kept", 0.6), True))
                    continue
            if law is None and not chain.contract:
                i = bisect_right(amended, chain.start, key=lambda a: a[0]) - 1
                if i >= 0 and chain.start < amended[i][1]:
                    out.append((chain, _pointer(amended[i][2], chain, "amended", 0.6), True))
                    continue
            out.append((chain, law, after))
        return out

    def _amended(
        self, text: str, instruments: list[Instrument]
    ) -> list[tuple[int, int, Instrument]]:
        """List the stretches of text that change another law: ``Regulation … is amended as follows:``."""
        out: list[tuple[int, int, Instrument]] = []
        for match in self._amends.finditer(text) if self._amends else ():
            line = text.rfind("\n", 0, match.start()) + 1
            i = bisect_right(instruments, line - 1, key=lambda f: f.start)
            if i == len(instruments) or instruments[i].start >= match.end():
                continue
            law = instruments[i]
            close = self._amends_end.search(text, match.end())
            if law.law is not None and law.law.id:
                if out and line < out[-1][1]:
                    out[-1] = (out[-1][0], line, out[-1][2])
                out.append((match.end(), close.start() if close else len(text), law))
        return out

    def _carried(
        self, chains: list[tuple[Chain, Instrument | None, bool]]
    ) -> Iterator[tuple[Chain, Instrument | None, bool]]:
        """Give a bare article the law that the text names with the same article, or with the last one of its kind."""
        same: dict[str, dict[str, Instrument]] = {}
        for chain, law, _ in chains:
            if law is not None and law.law is not None and not law.candidates:
                for number in filter(None, map(self._carries, chain.items)):
                    same.setdefault(number, {}).setdefault(law.law.id, law)
        last: dict[str, Instrument] = {}
        for chain, law, after in chains:
            value = self._carries(chain.items[0])
            if value is None:
                yield chain, law, after
                continue
            sort = self._kind(value)
            if law is None:
                known = [*same.get(value, {}).values()]
                found = known[0] if len(known) == 1 else last.get(sort)
                yield chain, _pointer(found, chain, "carried", 0.6) if found else None, True
                continue
            if sort and law.law is not None:
                last[sort] = law
            yield chain, law, after

    def _pointed_back(
        self, text: str, chains: Iterator[tuple[Chain, Instrument | None, bool]]
    ) -> Iterator[tuple[Chain, Instrument | None, bool]]:
        """Fill in "the same article", and give "the said article 56" the law it had before."""
        last: dict[str, tuple[tuple[tuple[str, str], ...], Instrument | None]] = {}
        numbered: dict[tuple[str, str], Instrument] = {}
        for found, law, after in chains:
            chain, source = found, law
            missing = next((u for i in chain.items for u, v in i.path if v == SAME), None)
            if missing is not None:
                if missing not in last:
                    continue
                path, named = last[missing]
                items = tuple(
                    replace(
                        item,
                        path=(
                            *path,
                            *item.path[[v for _, v in item.path].index(SAME) + 1 :],
                        ),
                    )
                    if any(v == SAME for _, v in item.path)
                    else item
                    for item in chain.items
                )
                chain = replace(chain, items=items)
                source = law or (named and _pointer(named, chain, "said", 0.7))
            elif law is None and self._said.search(text, max(0, chain.start - 16), chain.end):
                outer = chain.items[-1].path[0]
                if outer in numbered:
                    source = _pointer(numbered[outer], chain, "said", 0.7)
            for item in chain.items:
                for i, step in enumerate(item.path):
                    last[step[0]] = item.path[: i + 1], source
                if source is not None and source.law is not None:
                    numbered[item.path[0]] = source
            yield chain, source, after or law is None

    @staticmethod
    def _kind(value: str) -> str:
        """Tell which book of a code an article is in: ``L4..`` for L. 425-9. Empty when it has no letter."""
        match = re.match(r"([^\W\d]+)(\d)(\d*)", value)
        return match[1] + match[2] + "." * len(match[3]) if match else ""

    def _carries(self, item: Item) -> str | None:
        value = next((v for u, v in item.path if u == "article"), None)
        return value if value and self._carry.match(value) else None

    def _law_after(
        self, text: str, chain: Chain, starts: Mapping[int, Instrument]
    ) -> Instrument | None:
        match = self._link.match(text, chain.end)
        at = match.end() if match else chain.end
        gap = text[chain.end : at + len(text[at : at + 9]) - len(text[at : at + 9].lstrip())]
        if (
            "\n" in gap
            and not gap.strip()
            and not text[text.rfind("\n", 0, chain.start) + 1 : chain.start].strip()
        ):
            return None  # a heading, with the text that follows it
        if chain.contract and not text[chain.end : at].strip(" ,\n\t\u00a0"):
            return None  # "Clause 9 GDPR" names two things
        while at < len(text) and text[at].isspace():
            at += 1
        for place in range(at, chain.end, -1):
            if (
                place in starts
            ):  # "of the same Regulation": the link may have taken words of the name
                law = starts[place]
                # "of that act: 'This act … Act 75/2014'": the first law named is the one.
                nearer = next((p for p in range(chain.end, place) if p in starts), None)
                return law if nearer is None or starts[nearer].law is None else starts[nearer]
        comma = (
            text[chain.end : at].strip() == ","
        )  # "ARTICLE 84, MUST": not enough for a law not known
        if not comma and (unknown := self._unknown.match(text, at)):
            return Instrument(at, unknown.end(), None, "short", "unknown", 0.6)
        return None

    def _law_before(
        self,
        text: str,
        chain: Chain,
        ends: Mapping[int, Instrument],
        ordered: list[int],
        used: set[int],
    ) -> Instrument | None:
        i = bisect_right(ordered, chain.start) - 1
        if chain.contract or i < 0:
            return None
        law = ends[ordered[i]]
        if chain.start - law.end > 24:
            far = self._link_far and chain.start - law.end < 500
            return law if far and self._link_far.fullmatch(text, law.end, chain.start) else None  # type: ignore[union-attr]
        gap = self._link_back.match(text, law.end)
        if gap is None or gap.end() != chain.start:
            return None
        if text[law.end] == ")":
            opened = text.rfind("(", max(0, law.start - _BRACKET_REACH), law.start)
            near = [ends[end] for end in ordered[max(0, i - 8) : i + 1]]
            named = next((f for f in near if f.end <= opened <= f.end + 3), None)
            if named is not None and named.law is not None:
                if not text[opened + 1 : law.start].strip():
                    used.add(law.start)
                law = named  # "CIVIL CODE (CC): ARTICLES 8 …"
            elif opened >= 0 and ":" in gap[0]:
                # "RULES OF THE HOUSE (ADOPTED BY ACT 1/90, AMENDED BY ACT 2/91): ARTICLE 8"
                law = next(f for f in near if f.start > opened)
        return None if law.start in used else law

    def _not_law(self, text: str, chain: Chain) -> bool:
        """Say whether these are the numbered paragraphs of a pleading, or an entry in a register."""
        if self._other_after.match(text, chain.end):
            return True
        if chain.inner and self._inner_before.search(text[max(0, chain.start - 30) : chain.start]):
            return True
        return self._other_before.search(text[max(0, chain.start - 100) : chain.start]) is not None

    def _is_heading(self, text: str, chain: Chain) -> bool:
        if len(chain.items) != 1:
            return False
        # Text taken from XML can have a run of spaces for the start of a line.
        near = max(0, chain.start - 200)
        line = max(
            text.rfind("\n", near, chain.start) + 1, text.rfind("   ", near, chain.start) + 3, near
        )
        before = text[line : chain.start].strip(' \t«„“"‘')
        if not self._list_number.fullmatch(before):
            return False
        if self._opens_provision.match(text, chain.end):
            above = text[max(0, line - 80) : line].rstrip()
            if not above or above[-1] in '.:;!?)”’"»' or above.rpartition("\n")[2].isupper():
                return True
        titled = not before or text.startswith(":", chain.end)
        return titled and self._heading.match(text, chain.end) is not None

    def _chain_mentions(
        self, chain: Chain, law: Instrument | None, *, after: bool
    ) -> Iterator[tuple[Mention, int | None]]:
        last = len(chain.items) - 1
        for i, item in enumerate(chain.items):
            start, end = item.start, item.end
            if law is not None and after and i == last:
                end = law.end
            if law is not None and not after and i == 0:
                start = law.start
            holder = law or Instrument(item.start, item.end, None, "relative", "provision", 0.3)
            yield self._mention(holder, start, end, item.path, item), holder.antecedent

    def _mention(
        self,
        source: Instrument,
        start: int,
        end: int,
        pinpoint: tuple[tuple[str, str], ...],
        item: Item | None = None,
    ) -> Mention:
        law = source.law
        extra: tuple[tuple[str, str], ...] = ()
        if item and item.until:
            extra = (("range_to", item.until),)
        if law is None:
            country = self._language.country if source.rule == "unknown" else ""
            if source.rule in ("own", "provision"):
                extra += (("internal", "true"),) if source.rule == "own" else ()
            value = ReferenceValue(
                country,
                "relative" if not country else "short",
                "unresolved",
                pinpoint=pinpoint,
                fields=extra,
            )
            return Mention(start, end, "legislation", value, source.score, source.rule)
        real = source.rule != "eu.act.unknown"
        if law.jurisdiction == "eu":
            pinpoint = tuple(
                ("point" if unit == "letter" else unit, self._eu_value(v)) for unit, v in pinpoint
            )
        status = (
            "ambiguous" if source.candidates else "resolved" if real and law.id else "unresolved"
        )
        if source.choices and not source.candidates:
            others = sorted({x.id for x in source.choices} - {law.id})
            extra += (("also", "|".join(others)),)
        target = law.id + _fragment(pinpoint)
        value = ReferenceValue(
            law.jurisdiction,
            source.form,  # type: ignore[arg-type]  # one of the allowed words
            status,  # type: ignore[arg-type]
            id=target if status == "resolved" else None,
            work_id=None if law.id in source.candidates else law.id or None,
            pinpoint=pinpoint,
            candidates=source.candidates,
            title=law.title,
            url=_law_url(law.url, pinpoint),
            fields=(*law.fields, *extra),
        )
        return Mention(start, end, law.kind, value, source.score, source.rule)

    def _eu_value(self, value: str) -> str:
        """Write the number of an EU provision as every language can: ``28 nonies`` is Article 28h."""
        match = self._eu_number.fullmatch(value) if self._eu_number else None
        return match[1] + self._eu_suffix[match[2]] if match else value

    # ------------------------------------------------------------ cases and the rest

    def cites_cases(self, text: str) -> bool:
        """Say whether any case may be cited, which takes far less time than to read every law."""
        return any(x.options.get("kind") == "case" for x in self._others) or bool(
            self._case_mentions(text)
        )

    def _case_mentions(self, text: str, places: Places | None = None) -> list[Mention]:
        places = places or Places(text)
        out = []
        for case in self._eu.cases(text, places):
            value = ReferenceValue(
                case.jurisdiction,
                "id" if case.rule.endswith("ecli") else "full",
                id=case.work_id + _fragment(case.pinpoint),
                work_id=case.work_id,
                pinpoint=case.pinpoint,
                title=case.title,
                court=case.court,
                date=case.date,
                url=case.url,
                fields=case.fields,
            )
            out.append(Mention(case.start, case.end, "case", value, 1.0, case.rule))
        numbered = _DIGIT.search(text) is not None  # no case is cited without a number
        for item in self._cases if numbered else ():
            for match in item.finder.finditer(places):
                current: re.Match[str] | None = match
                while current is not None:
                    out.append(self._case(match, current, item.options))
                    current = item.more.match(text, current.end()) if item.more else None
        return _best_cases(out)

    def _case(
        self, first: re.Match[str], match: re.Match[str], options: Mapping[str, Any]
    ) -> Mention:
        groups = (
            {**first.groupdict(), **match.groupdict()} if match is not first else first.groupdict()
        )
        if match is not first:
            groups["court"] = groups.get("court") or first.groupdict().get("court")
        parts = self._fill_parts(groups, options)
        court = options.get("court")
        if parts.get("court"):
            # "(Paris, 4 juin 2024)" means the court of appeal: the pattern says which court has its seat there.
            named = self.courts(options.get("court_form", "{}").format(parts["court"]))
            court = named[0].id if named else self._slug(parts["court"])
        if not court and "docket" in parts:  # some courts sign their docket numbers
            signs = options.get("docket_court", {}).items()
            court = next((name for sign, name in signs if re.search(sign, parts["docket"])), None)
        parts["court"] = court or ""
        template = options.get("id", "")
        work = _fill(template, parts) if template and (court or "{court}" not in template) else None
        pinpoint = (
            ((options.get("point_unit", "paragraph"), parts["point"]),) if "point" in parts else ()
        )
        start = (
            match.start("cite" if "cite" in match.re.groupindex else 0)
            if match is first
            else match.start("item" if "item" in match.re.groupindex else "docket")
        )
        end = (
            match.start("point_part")
            if "point_part" in match.re.groupindex and match["point_part"]
            else match.end()
        )
        value = ReferenceValue(
            options.get("jurisdiction", self._language.country),
            status="resolved" if work else "unresolved",
            id=work + _fragment(pinpoint) if work else None,
            work_id=work,
            pinpoint=pinpoint,
            title=parts.get("name"),
            court=court,
            date=parts.get("date") or parts.get("year"),
            url=_fill(options["url"], parts) if "url" in options else None,
            fields=tuple((k, parts[k]) for k in ("docket", "ecli", "chamber") if k in parts),
        )
        return Mention(start, end, "case", value, options.get("score", 0.9), options["name"])

    def _other_list(self, first: re.Match[str], pattern: _Pattern) -> list[Mention]:
        """Read one item, or a list of dates of which only the last has its year: ``1 and 5 May 2020``."""
        out = [self._other(first, pattern.options)]
        at = first.end()
        while pattern.more and (match := pattern.more.match(first.string, at)):
            out.append(
                replace(self._other(match, pattern.options, first), start=match.start("item"))
            )
            at = match.end()
        full = ""
        for i in range(len(out) - 1, -1, -1):
            if out[i].value.work_id or len(out) == 1:
                break
            written = (
                first.groupdict().get("date") or ""
                if i == 0
                else first.string[out[i].start : out[i].end]
            )
            date = out[i].value.date
            if not date and full:
                written = " ".join([written, *full.split()[len(written.split()) :]])
                date = self._values.iso_date(written)
            if date:
                full = written
                out[i] = replace(out[i], value=replace(out[i].value, date=date))
        return out

    def _other(
        self, match: re.Match[str], options: Mapping[str, Any], first: re.Match[str] | None = None
    ) -> Mention:
        groups = match.groupdict()
        if first is not None and "series" in first.re.groupindex:
            groups.setdefault("series", first["series"])
        parts = self._fill_parts(groups, options)
        work = _fill(options["id"], parts) if "id" in options else None
        pinpoint = (("page", parts["page"]),) if "page" in parts else ()
        value = ReferenceValue(
            options.get("jurisdiction", self._language.country),
            status="resolved" if work else "unresolved",
            id=work + _fragment(pinpoint) if work else None,
            work_id=work,
            pinpoint=pinpoint,
            court=options.get("court"),
            date=parts.get("date"),
            url=_fill(options["url"], parts) if "url" in options else None,
        )
        return Mention(
            match.start(), match.end(), options.get("kind", "other"), value, 0.9, options["name"]
        )


def _eu_act(celex: str, name: str, lang: str) -> Law:
    """Describe an EU act by its CELEX number alone: title, ELI and address follow from it."""
    celex = celex.removeprefix("celex:")
    treaty = celex[0] == "1"
    return eu_law(
        celex.split("/")[0] if treaty else celex,
        name,
        lang,
        kind="treaty" if treaty else "legislation",
    )


def _table(code: str) -> Iterator[dict[str, str]]:
    """Read the long list of laws that a script made from an official source, if there is one."""
    path = files(__package__) / "data" / "laws" / f"{code}.tsv"
    if path.is_file():
        head, *rows = path.read_text(encoding="utf-8").splitlines()
        for row in rows:
            yield dict(zip(head.split("\t"), row.split("\t"), strict=True))


def _fragment(pinpoint: tuple[tuple[str, str], ...]) -> str:
    return "#" + "/".join(f"{unit}_{value}" for unit, value in pinpoint) if pinpoint else ""


def _fill(template: str, parts: Mapping[str, str]) -> str | None:
    """Fill ``{name}`` gaps, or return ``None`` when a part is missing."""
    if any(not parts.get(name) for name in _FILL.findall(template)):
        return None
    return _FILL.sub(lambda m: parts[m[1]], template)


def _law_url(url: str | None, pinpoint: tuple[tuple[str, str], ...]) -> str | None:
    """Fill a page address, which may hold a part in ``[]`` that needs the article."""
    if url is None or "[" not in url:
        return url
    head, _, rest = url.partition("[")
    inner, _, tail = rest.partition("]")
    return head + (_fill(inner, dict(pinpoint)) or "") + tail


def _celex_letter(law: Law | None) -> str | None:
    """Return the letter in a CELEX number, with framework decisions counted as decisions."""
    if law is None or not law.id.startswith("celex:3"):
        return None
    return {"F": "D", "S": "D"}.get(law.id[11], law.id[11])


def _cover(spans: list[tuple[int, int]]) -> Callable[[int, int], bool]:
    """Return a function that says whether a place overlaps one of the spans."""
    starts: list[int] = []
    reach: list[int] = []
    for start, end in sorted(spans):
        starts.append(start)
        reach.append(max(end, reach[-1] if reach else 0))

    def covered(start: int, end: int) -> bool:
        i = bisect_right(starts, end - 1) - 1
        return i >= 0 and reach[i] > start

    return covered


def _full_year(year: str) -> str:
    return year if len(year) != 2 else ("19" if int(year) > 40 else "20") + year


def _pointer(source: Instrument, chain: Chain, rule: str, score: float) -> Instrument:
    """Describe the law of a provision that leaves it out. It covers no text of its own."""
    end = chain.items[-1].end
    return replace(
        source, start=end, end=end, form="relative", rule=rule, score=score, antecedent=source.start
    )


def _settle(found: list[Instrument]) -> list[Instrument]:
    """Where words may mean several laws, take the one that the text names in full nearby."""
    clear = [f for f in found if f.law is not None and f.form == "full" and not f.choices]
    if not clear:
        return found
    # "the decree of 7 November 2012", when the text also gives its number
    dated: dict[str, set[str]] = {}
    numbered: dict[str, Law] = {}
    for f in clear:
        if f.law and f.law.date and not f.law.id.endswith(f.law.date):
            dated.setdefault(f"{f.law.id.rpartition('/')[0]}/{f.law.date}", set()).add(f.law.id)
            numbered[f.law.id] = f.law
    only = {key: numbered[next(iter(ids))] for key, ids in dated.items() if len(ids) == 1}
    if only:
        found = [replace(f, law=only[f.law.id]) if f.law and f.law.id in only else f for f in found]
    starts = [f.start for f in clear]
    out = []
    for item in found:
        if item.choices:
            wanted = {x.id: x for x in item.choices}
            at = bisect_right(starts, item.start)
            around = [*reversed(clear[max(0, at - 60) : at]), *clear[at : at + 60]]
            law = next((f.law for f in around if f.law and f.law.id in wanted), None)
            if law is not None:
                kept = replace(law, ambiguous=wanted[law.id].ambiguous)
                out.append(replace(item, law=kept, candidates=(), choices=()))
                continue
        out.append(item)
    return out


def _longest(found: list[Instrument]) -> list[Instrument]:
    out: list[Instrument] = []
    for item in sorted(found, key=lambda f: (f.start, -f.end, f.law is not None, -f.score)):
        if out and item.start < out[-1].end:
            if item.end - item.start > out[-1].end - out[-1].start:
                out[-1] = item
            continue
        out.append(item)
    return out


def _best_cases(found: list[Mention]) -> list[Mention]:
    """Of overlapping cases keep the longest, taking an ECLI from the one it covers."""
    out: list[Mention] = []
    for item in sorted(found, key=lambda m: (m.start, -m.end)):
        if out and item.start < out[-1].end:
            last = out[-1]
            extra = {k: v for k, v in item.value.fields if k == "ecli"}
            if item.end - item.start > last.end - last.start:
                out[-1] = item
            elif extra:
                fields = tuple({**extra, **dict(last.value.fields)}.items())
                out[-1] = replace(last, value=replace(last.value, fields=fields))
            continue
        out.append(item)
    return out


def _finish(drafts: list[tuple[Mention, int | None]]) -> list[Mention]:
    drafts.sort(key=lambda d: (d[0].start, -d[0].end, d[0].kind, d[0].rule_id))
    out: list[Mention] = []
    starts = [d[0].start for d in drafts]
    for mention, points_at in drafts:
        antecedent = None
        if points_at is not None:
            at = bisect_right(starts, points_at) - 1
            if 0 <= at < len(out) and out[at].end > points_at:
                antecedent = at
        out.append(replace(mention, antecedent=antecedent))
    return out


@cache
def references(code: str) -> ReferenceReader:
    """Return the reader for a language. Built once."""
    return ReferenceReader(rules(code))
