"""Put it together: which provision of which law, and which case of which court."""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from functools import cache
from typing import Any, Final

from ... import ReferenceValue
from .eu_law import Instrument, eu_law, eu_reader
from .eu_tables import act_names
from .provisions import Chain, Item, reader
from .rules import Law, Names, Rules, any_of, expand, fold, rules
from .values import values

_ALIAS: Final = re.compile(r"\(\s?[^()\n]{0,40}?[«„“\"'‘]?(?P<alias>[A-ZÄÖÜÁÉÍÓÚÀÈÇ][\w-]{2,14})[»“”\"'’]?\s?\)")
_FILL: Final = re.compile(r"\{(\w+)\}")
_ALIAS_REACH: Final = 260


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


@dataclass(frozen=True, slots=True)
class _Pattern:
    pattern: re.Pattern[str]
    more: re.Pattern[str] | None
    options: Mapping[str, Any]


class ReferenceReader:
    """Finds legal references in one language."""

    def __init__(self, language: Rules) -> None:
        self._language = language
        self._lang = language.code
        data = language.data
        self._values = values(language.code)
        self._provisions = reader(language.code)
        self._eu = eu_reader(language.code)
        self._slug_map = data["language"].get("slug", {})
        self._laws: Names[Law] = Names()
        self._by_id: dict[str, Law] = {}
        self._load_laws(data)
        self._load_courts(data)
        link = data["provisions"]
        self._link = language.compile(link.get("link", ""), ignore_case=True)
        self._link_back = language.compile(link.get("link_back", r"[\s,:]{1,4}"), ignore_case=True)
        self._heading = re.compile(r"[ \t]*(?:\n|$|[-–:.]?[ \t]*\S[^\n.;]{0,90}\n)")
        self._acts = self._patterns(data.get("act", []))
        self._cases = self._patterns(data.get("case", []))
        self._others = self._patterns(data.get("other", []))
        pointing = data.get("pointing", {})
        self._own = language.compile(pointing.get("own", "(?!)"), ignore_case=True)
        self._same = language.compile(pointing.get("same", "(?!)"), ignore_case=True)
        self._unknown = language.compile(link.get("unknown_law", "(?!)"))
        self._ranks = {
            fold(s): rank for rank, words in data.get("ranks", {}).items() for w in words for s in expand(w)
        }

    # ------------------------------------------------------------ set-up

    def _load_laws(self, data: Mapping[str, Any]) -> None:
        country = self._language.country
        for item in data.get("law", []):
            law = Law(
                id=item["id"],
                title=item["title"],
                jurisdiction=item.get("jurisdiction", country),
                kind=item.get("kind", "legislation"),
                url=item.get("url"),
                fields=tuple(item.get("fields", {}).items()),
            )
            self._by_id[law.id] = law
            for name in item["names"]:
                self._laws.add(name, law)
            for name in item.get("ambiguous", []):
                self._laws.add(name, replace(law, ambiguous=True))
            for name in item.get("same_as", []):
                self._by_id[name] = law
        titles: dict[str, Law] = {}
        for name in act_names():
            if name.language != self._lang:
                continue
            celex = name.celex.split("/")[0]
            if celex not in titles:
                kind = "treaty" if celex[0] == "1" else "legislation"
                titles[celex] = eu_law(name.celex if kind != "treaty" else celex, name.name, self._lang, kind=kind)
            self._laws.add(name.name, replace(titles[celex], ambiguous=name.ambiguous))

    def _load_courts(self, data: Mapping[str, Any]) -> None:
        self._courts: Names[tuple[str, str]] = Names()
        self._local: list[tuple[re.Pattern[str], str, str]] = []
        every: list[str] = []
        place = self._language.macros["place"]
        for item in data.get("court", []):
            spellings = [s for n in (*item.get("names", []), *item.get("abbr", [])) for s in expand(n)]
            if item.get("place"):
                link = item.get("link", "")
                pattern = rf"(?i:{any_of(spellings)})(?: (?i:{link}))? ?(?P<place>{place})"
                self._local.append(
                    (self._language.compile(rf"(?<!\w){pattern}"), item["id"], item["name"])
                )
                every.append(pattern.replace("(?P<place>", "(?:"))
            else:
                for name in item.get("names", []):
                    self._courts.add(name, (item["id"], item["name"]))
                for name in item.get("abbr", []):
                    self._courts.add(name, (item["id"], item["name"]), exact=True)
                every += [f"(?i:{any_of([s])})" if len(s) > 6 else any_of([s]) for s in spellings]
        every.sort(key=len, reverse=True)
        self._language.macros["court"] = "(?:" + "|".join(every) + ")" if every else "(?!)"

    def _patterns(self, items: list[dict[str, Any]]) -> list[_Pattern]:
        out = []
        for item in items:
            loose = item.get("ignore_case", True)
            more = item.get("more")
            out.append(
                _Pattern(
                    self._language.compile(item["pattern"], ignore_case=loose),
                    self._language.compile(more, ignore_case=loose) if more else None,
                    item,
                )
            )
        return out

    # ------------------------------------------------------------ courts

    def courts(self, text: str) -> list[Court]:
        """List every court named in the text."""
        found = [Court(s, e, *entries[0]) for s, e, entries in self._courts.find(text)]
        for pattern, court, name in self._local:
            for match in pattern.finditer(text):
                place = " ".join(match["place"].split())
                found.append(
                    Court(match.start(), match.end(), f"{court}-{self._slug(place)}", f"{name} {place}")
                )
        out: list[Court] = []
        for item in sorted(found, key=lambda c: (c.start, -c.end)):
            if not out or item.start >= out[-1].end:
                out.append(item)
        return out

    def _slug(self, text: str) -> str:
        for old, new in self._slug_map.items():
            text = text.replace(old, new)
        plain = unicodedata.normalize("NFKD", text.casefold())
        return "-".join(re.findall(r"[a-z0-9]+", "".join(c for c in plain if not unicodedata.combining(c))))

    # ------------------------------------------------------------ laws

    def _instruments(self, text: str) -> list[Instrument]:
        found = list(self._eu.acts(text))
        for start, end, laws in self._laws.find(text):
            law = laws[0]
            others = tuple(sorted({x.id for x in laws}))
            form = "short" if end - start <= 8 else "named"
            unsure = others if len(others) > 1 else ()
            found.append(Instrument(start, end, law, form, "name", 0.9, candidates=unsure))
        for item in self._acts:
            for match in item.pattern.finditer(text):
                found += self._numbered(match, item)
        found += [Instrument(m.start(), m.end(), None, "relative", "own") for m in self._own.finditer(text)]
        found = _longest(found)
        found = self._add_aliases(text, found)
        found = self._add_same(text, found)
        return found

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
            yield Instrument(start, current.end(), law, "full", item.options["name"])
            current = item.more.match(match.string, current.end()) if item.more else None

    def _law_from(self, groups: dict[str, str | None], options: Mapping[str, Any]) -> Law | None:
        parts = self._fill_parts(groups, options)
        work = _fill(options["id"], parts)
        if work is None:
            return None
        if known := self._by_id.get(work):
            return known
        url = _fill(options["url"], parts) if "url" in options else None
        title = " ".join(str(groups.get("title") or "").split())
        fields = tuple(
            (key, filled) for key, t in options.get("fields", {}).items() if (filled := _fill(t, parts))
        )
        return Law(work, title or work.split(":", 1)[1], options.get("jurisdiction", self._language.country), url=url, fields=fields)

    def _fill_parts(self, groups: Mapping[str, str | None], options: Mapping[str, Any]) -> dict[str, str]:
        parts = {k: " ".join(v.split()) for k, v in groups.items() if v}
        if "rank" in options:
            parts["rank"] = options["rank"]
        elif "rank" in parts:
            parts["rank"] = self._ranks.get(fold(parts["rank"]), self._slug(parts["rank"]))
        if year := parts.get("year"):
            parts["year"] = _full_year(year)
        if "date" in parts:
            written = parts["date"]
            date = self._values.iso_date(written) or self._values.iso_date(f"{written} {parts.get('year', '')}")
            date = date or self._values.iso_date(f"{written} de {parts.get('year', '')}")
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
        return parts

    def _add_aliases(self, text: str, found: list[Instrument]) -> list[Instrument]:
        """Learn abbreviations that the text itself introduces: ``Ley 35/2003 … (LIIC)``."""
        names: dict[str, tuple[int, Instrument]] = {}
        starts = [f.start for f in found]
        for i, item in enumerate(found):
            if item.law is None:
                continue
            reach = min(item.end + _ALIAS_REACH, starts[i + 1] if i + 1 < len(found) else len(text))
            match = _ALIAS.search(text, item.end, reach)
            if match and sum(c.isupper() for c in match["alias"]) > 1:
                names.setdefault(match["alias"], (match.end(), item))
        if not names:
            return found
        pattern = re.compile(rf"(?<!\w){any_of(list(names))}")
        extra = []
        for match in pattern.finditer(text):
            known, item = names[match[0]]
            if match.start() >= known:
                extra.append(replace(item, start=match.start(), end=match.end(), form="short", rule="alias", score=0.85, antecedent=item.start))
        return _longest(found + extra)

    def _add_same(self, text: str, found: list[Instrument]) -> list[Instrument]:
        """Resolve ``the same law`` to the last law of that sort."""
        extra: list[Instrument] = []
        named = [f for f in found if f.law is not None]
        starts = [f.start for f in named]
        for match in self._same.finditer(text):
            word = fold(match["what"])[:5] if match["what"] else ""
            before = named[: bisect_right(starts, match.start() - 1)][-40:]
            target = next(
                (f for f in reversed(before) if word and word in fold(text[f.start : f.end])), None
            )
            target = target or next((f for f in reversed(before) if f.law and word and word in fold(f.law.title)), None)
            if target is None and not word and before:
                target = before[-1]
            if target is not None:
                extra.append(replace(target, start=match.start(), end=match.end(), form="supra", rule="same", score=0.7, antecedent=target.start))
            else:
                extra.append(Instrument(match.start(), match.end(), None, "relative", "same", 0.4))
        return _longest(found + extra) if extra else found

    # ------------------------------------------------------------ joining provisions to laws

    def find(self, text: str) -> list[Mention]:
        """List every reference, in the order of the text."""
        instruments = self._instruments(text)
        starts = {f.start: f for f in instruments}
        ends = {f.end: f for f in instruments}
        ordered_ends = sorted(ends)
        used: set[int] = set()
        drafts: list[tuple[Mention, int | None]] = []
        cases = self._case_mentions(text)
        for chain in self._provisions.find(text):
            law, after = self._law_after(text, chain, starts), True
            if law is None:
                law, after = self._law_before(text, chain, ends, ordered_ends, used), False
            if law is not None:
                used.add(law.start)
            elif self._is_heading(text, chain):
                continue
            drafts += self._chain_mentions(chain, law, after=after)
        for item in instruments:
            if item.start in used or item.law is None or item.law.ambiguous:
                continue
            if item.rule == "same":
                continue
            drafts.append((self._mention(item, item.start, item.end, ()), item.antecedent))
        drafts += [(m, None) for m in cases]
        for pattern in self._others:
            for match in pattern.pattern.finditer(text):
                drafts.append((self._other(match, pattern.options), None))
        return _finish(drafts)

    def _law_after(self, text: str, chain: Chain, starts: Mapping[int, Instrument]) -> Instrument | None:
        match = self._link.match(text, chain.end)
        at = match.end() if match else chain.end
        while at < len(text) and text[at].isspace():
            at += 1
        if at in starts:
            return starts[at]
        if unknown := self._unknown.match(text, at):
            return Instrument(at, unknown.end(), None, "short", "unknown", 0.6)
        return None

    def _law_before(
        self, text: str, chain: Chain, ends: Mapping[int, Instrument], ordered: list[int], used: set[int]
    ) -> Instrument | None:
        i = bisect_right(ordered, chain.start) - 1
        if i < 0 or chain.start - ordered[i] > 24:
            return None
        law = ends[ordered[i]]
        gap = text[law.end : chain.start]
        if law.start in used or not self._link_back.fullmatch(gap):
            return None
        return law

    def _is_heading(self, text: str, chain: Chain) -> bool:
        line = text.rfind("\n", 0, chain.start) + 1
        return not text[line : chain.start].strip(" \t«„“\"") and (
            len(chain.items) == 1 and self._heading.match(text, chain.end) is not None
        )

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
        extra = (("range_to", item.until),) if item and item.until else ()
        if law is None:
            country = self._language.country if source.rule == "unknown" else ""
            if source.rule in ("own", "provision"):
                extra += (("internal", "true"),) if source.rule == "own" else ()
            value = ReferenceValue(country, "relative" if not country else "short", "unresolved", pinpoint=pinpoint, fields=extra)
            return Mention(start, end, "legislation", value, source.score, source.rule)
        real = source.rule != "eu.act.unknown"
        if law.jurisdiction == "eu":
            pinpoint = tuple(("point" if unit == "letter" else unit, v) for unit, v in pinpoint)
        status = "ambiguous" if source.candidates else "resolved" if real else "unresolved"
        target = law.id + _fragment(pinpoint)
        value = ReferenceValue(
            law.jurisdiction,
            source.form,  # type: ignore[arg-type]  # one of the allowed words
            status,  # type: ignore[arg-type]
            id=target if status == "resolved" else None,
            work_id=None if status == "ambiguous" else law.id,
            pinpoint=pinpoint,
            candidates=source.candidates,
            title=law.title,
            url=_law_url(law.url, pinpoint),
            fields=(*law.fields, *extra),
        )
        return Mention(start, end, law.kind, value, source.score, source.rule)

    # ------------------------------------------------------------ cases and the rest

    def _case_mentions(self, text: str) -> list[Mention]:
        out = []
        for case in self._eu.cases(text):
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
        for item in self._cases:
            for match in item.pattern.finditer(text):
                current: re.Match[str] | None = match
                while current is not None:
                    out.append(self._case(match, current, item.options))
                    current = item.more.match(text, current.end()) if item.more else None
        return _best_cases(out)

    def _case(self, first: re.Match[str], match: re.Match[str], options: Mapping[str, Any]) -> Mention:
        groups = {**first.groupdict(), **match.groupdict()} if match is not first else first.groupdict()
        if match is not first:
            groups["court"] = groups.get("court") or first.groupdict().get("court")
        parts = self._fill_parts(groups, options)
        court = options.get("court")
        if parts.get("court"):
            named = self.courts(parts["court"])
            court = named[0].id if named else self._slug(parts["court"])
        parts["court"] = court or ""
        work = _fill(options["id"], parts) if court or "{court}" not in options["id"] else None
        pinpoint = ((options.get("point_unit", "paragraph"), parts["point"]),) if "point" in parts else ()
        start = match.start() if match is first else match.start("docket")
        end = match.start("point_part") if "point_part" in match.re.groupindex and match["point_part"] else match.end()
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

    def _other(self, match: re.Match[str], options: Mapping[str, Any]) -> Mention:
        parts = self._fill_parts(match.groupdict(), options)
        work = _fill(options["id"], parts) if "id" in options else None
        pinpoint = (("page", parts["page"]),) if "page" in parts else ()
        value = ReferenceValue(
            options.get("jurisdiction", self._language.country),
            status="resolved" if work else "unresolved",
            id=work + _fragment(pinpoint) if work else None,
            work_id=work,
            pinpoint=pinpoint,
            date=parts.get("date"),
            url=_fill(options["url"], parts) if "url" in options else None,
        )
        return Mention(match.start(), match.end(), options.get("kind", "other"), value, 0.9, options["name"])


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


def _full_year(year: str) -> str:
    return year if len(year) != 2 else ("19" if int(year) > 40 else "20") + year


def _longest(found: list[Instrument]) -> list[Instrument]:
    out: list[Instrument] = []
    for item in sorted(found, key=lambda f: (f.start, -f.end, -f.score)):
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
