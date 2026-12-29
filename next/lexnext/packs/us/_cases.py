# ruff: noqa: E501, RUF001
"""Case citations: finding them, and saying which decision each one means."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

from lexnext.scanning import Scanner

from ._data import (
    Court,
    Decision,
    Edition,
    court_key,
    courts,
    reporter_courts,
    reporter_key,
    scotus,
    state_code,
)
from ._data import reporters as reporter_table
from ._ref import Ref

_VOLUME = re.compile(
    r"(?=[\d])(?<![\w$.\-/§])(?P<volume>\d{1,4}(?:-\d{1,2})?)(?:,?[\s\xa0]{1,3})(?=[A-Z])"
)
_PAGE = re.compile(
    r"(?P<sep>,?\s*\bat\s*(?:pages?\s+|pp?\.\s*)?|,?\s*(?:¶¶?\s*|(?:par|para)\.\s*|No\.\s*)?)"
    r"(?P<page>\*?\d{1,3},\d{3}(?!\d)|\*?\d{1,7}|_{1,}|[—–]{1,3}|-{2,3})(?![\w]|\s?(?:d|th|nd|rd)\b)"
)
_NOMINATIVE = re.compile(
    r"U\.?\s?S\.?\s?\(\d{1,2}\s(?:Dall|Cranch|Wheat|Pet|How|Black|Wall)\b\.?\)\s{0,3}(?P<page>\d{1,4})\b"
)
"""``5 U.S. (1 Cranch) 137`` stands on page 137, not on page 1."""
_FIRST_YEAR = 1700
_BY_NUMBER = frozenset({"state", "state_regional", "federal"})
_WINDOW = 64
_HYPHENED = Scanner(
    r"(?=[12])(?<![\w-])(?P<volume>(?:1[89]|20)\d\d)-(?P<rep>[A-Z][A-Za-z. ]{1,12})-(?P<page>\d{1,7})\b"
)
_DATABASE = Scanner(
    r"(?=[12])(?<![\w-])(?P<volume>(?:19|20)\d\d)\s+(?P<rep>WL|[A-Z][A-Za-z.' ]{1,36}\bLEXIS)\s+(?P<page>\d{1,9})\b"
)

_PIN = re.compile(
    r"\s?(?:,\s*(?:at\s+)?|\s+at\s+)(?:pp?\.\s*)?(?P<pin>\*?\d{1,5}(?:\s?[-–—]\s?\*?\d{1,5})?"
    r"(?:\s?[&,]?\s*(?:nn?|fn)\.\s?\d+(?:[-–]\d+)?)?)(?!\d|\s+(?:[A-Z][A-Za-z]{0,6}\.|[A-Z]\.|U\.?\s?S|S\.?\s?Ct|[A-Z]{2,3}\d?d?\s\d))"
)
_NOTE = re.compile(r",?\s*(?:and\s+)?(?:nn?|fn)\.\s?\d+(?:[-–]\d+)?")
_PAREN = re.compile(r"\s*\((?P<body>[^()]{0,120}?\b(?P<year>(?:1[6-9]|20)\d\d))\s*,?\s*\)")
_COURT_ONLY = re.compile(r"\s*\((?P<body>\d{1,2}(?:st|nd|rd|d|th) Cir\.?|[A-Z][A-Za-z. ]{2,24})\)")
_LEAD_YEAR = re.compile(r"[,\s]*\(?\b(?P<year>(?:1[6-9]|20)\d\d)\)?[,\s]*$")
_BETWEEN = re.compile(r"\s*[,=]?\s*[\[(]?\s*$")
_DATE = re.compile(
    r",?\s*(?:(?:Jan|Feb|Mar|Apr|May|June?|July?|Aug|Sept?|Oct|Nov|Dec)[a-z]*\.?\s*(?:\d{1,2},?)?|\d{1,2}[/-]\d{1,2}[/-])\s*$"
)
_ASIDE = re.compile(
    r",?\s*\b(?:en banc|per curiam|in banc|unpublished|mem\.|table|no writ|writ .*)\b\.?,?", re.I
)
_NESTED = re.compile(
    r"\s*(?:[a-z]+ ){0,3}(?:quoting|citing|cited|quoted|discussing|collecting|relying|overruling)\b",
    re.I,
)


#: Between a decision and what later happened to it.
_HISTORY = re.compile(
    r"[\s,;]*(?:[a-z’']+\s+){0,3}(?:cert(?:iorari|\.)\s*(?:den(?:ied|\.)|granted|dismissed)|aff(?:irmed|[’']?d)|rev(?:ersed|[’']?d)|"
    r"vacated|reh(?:earing|[’']g|\.)\s*(?:den(?:ied|\.))?|appeal\s+(?:dismissed|denied)|modified|remanded|overruled|superseded)\b[^;()]{0,60}?",
    re.I,
)


@dataclass(slots=True, eq=False)
class Case:
    """One decision, with everything the text calls it."""

    keys: list[tuple[str, str, int]] = field(default_factory=list)
    refs: list[Ref] = field(default_factory=list)
    name: str | None = None
    year: str | None = None
    court: str | None = None
    decision: Decision | None = None
    cite: str | None = None
    words: tuple[frozenset[str], ...] = ()


@dataclass(slots=True)
class Hit:
    """A volume, reporter and page as found."""

    start: int
    end: int
    volume: str
    page: int | None
    editions: tuple[Edition, ...]
    short: bool
    plain: bool  # written without periods, and risky for it
    dotted: bool = True


# --- finding ----------------------------------------------------------------


def find_hits(text: str) -> list[Hit]:
    """Every volume, reporter and page, in order."""
    table = reporter_table()
    hits: list[Hit] = []
    last = 0
    for m in _VOLUME.finditer(text):
        if m.start() < last:
            continue
        window = text[m.end() : m.end() + _WINDOW]
        early = _NOMINATIVE.match(window)
        if early and (named := table.get("US")):
            hits.append(
                Hit(
                    m.start(),
                    m.end() + early.end(),
                    m["volume"],
                    int(early["page"]),
                    named,
                    False,
                    False,
                )
            )
            last = hits[-1].end
            continue
        for p in _PAGE.finditer(window):
            written = window[: p.start()]
            if not p.start() or ";" in written:
                if ";" in written:
                    break
                continue
            key = reporter_key(written)
            editions = table.get(key)
            if editions is None:
                editions = table.get(_mend(key))
            if editions is None:
                continue
            if _is_noise(m, written, p["sep"], key, editions):
                break
            page = p["page"]
            digits = page.replace(",", "").lstrip("*")
            if not digits.isdigit() and not re.fullmatch(r"_+|[—–-]+", page):
                break
            hits.append(
                Hit(
                    m.start(),
                    m.end() + p.end(),
                    m["volume"],
                    int(digits) if digits.isdigit() else None,
                    editions,
                    " at" in p["sep"].replace(",", " ") or "at " in p["sep"],
                    "." not in written and _risky(editions, key),
                    "." in written,
                )
            )
            last = hits[-1].end
            break
    for pattern, flag in ((_HYPHENED, "hyphen"), (_DATABASE, "")):
        for m in pattern.finditer(text):
            editions = table.get(reporter_key(m["rep"])) or ()
            if flag:
                editions = tuple(e for e in editions if flag in e.flags or "neutral" in e.flags)
                if not editions:
                    continue
            else:
                name = "WL" if m["rep"] == "WL" else re.sub(r"\s+", " ", m["rep"])
                editions = (
                    Edition(
                        name,
                        "wl" if name == "WL" else reporter_key(name).lower(),
                        "database",
                        0,
                        9999,
                        frozenset(),
                        frozenset(),
                    ),
                )
            hits.append(
                Hit(m.start(), m.end(), m["volume"], int(m["page"]), editions, False, False)
            )
    hits.sort(key=lambda h: (h.start, -h.end))
    kept: list[Hit] = []
    for hit in hits:
        if kept and hit.start < kept[-1].end:
            if hit.editions[0].type == "database":
                kept[-1] = hit
            continue
        kept.append(hit)
    return kept


def _is_noise(
    volume: re.Match[str], written: str, sep: str, key: str, editions: tuple[Edition, ...]
) -> bool:
    """Say whether a number, letters and a number are no volume, reporter and page.

    ``1979 P.A. 12`` is an act of Michigan, ``2001, S.O. 2001`` one of Ontario, and a scan reads
    clause 8.4.2 as ``8 A .2``. No reporter below has come to volume 1700.
    """
    number = volume["volume"]
    if (
        number.isdigit()
        and int(number) >= _FIRST_YEAR
        and (
            key == "PA"
            or all(
                e.type in _BY_NUMBER and not e.flags & {"neutral", "year-volume", "hyphen"}
                for e in editions
            )
        )
    ):
        return True
    return len(key) == 1 and not (written + sep)[-1:].isspace()


def _mend(key: str) -> str:
    """Undo common slips: ``F.2nd``, ``F.3D``, ``S.CT.``, ``F.Zd``."""
    key = re.sub(r"(\d)(?:nd|rd|D)$", r"\1d", key)
    key = re.sub(r"(?<=[A-Za-z])Zd$", "2d", key)
    key = re.sub(r"^Fed(?=[234]d$)", "F", key)
    key = re.sub(r"^Led", "LEd", key)
    return {
        "Mise": "Misc",
        "SCT": "SCt",
        "FSUPP": "FSupp",
        "LEd2D": "LEd2d",
        "US": "US",
        "Us": "",
    }.get(key, key)


def _risky(editions: tuple[Edition, ...], key: str) -> bool:
    if key in ("US", "SCt"):
        return True
    return any(e.flags & {"word", "short", "bare"} for e in editions) or not re.search(r"\d", key)


# --- grouping ---------------------------------------------------------------


@dataclass(slots=True)
class _Group:
    refs: list[Ref]
    hits: list[Hit]
    name: str | None
    year: str | None
    court: str | None
    reach: int
    short: bool


_SUPREME = frozenset({"us", "sct", "led", "led2d"})


class Cases:
    """All case citations of one text, tied to decisions."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.cases: list[Case] = []
        self.by_key: dict[tuple[str, str, int], Case] = {}
        self.by_volume: dict[tuple[str, str], list[tuple[int, Case]]] = defaultdict(list)
        self.of: dict[int, Case] = {}  # id(ref) -> case
        self.refs: list[Ref] = []
        groups = self._groups(find_hits(text))
        for group in groups:
            if not group.short:
                self._add(group)
        self._dockets()
        for group in groups:
            if group.short:
                self._short(group)
        self.refs.sort(key=lambda r: r.start)
        self._starts = [r.start for r in self.refs]
        self.names = [self._name_span(g) for g in groups if g.name]

    def _name_span(self, group: _Group) -> tuple[int, int]:
        """Roughly where the name before a citation stands."""
        name, end = group.name or "", group.refs[0].start
        start = self.text.find(name.split()[0], max(0, end - len(name) - 30), end)
        return (start if start >= 0 else end), end

    # -- groups

    def _groups(self, hits: list[Hit]) -> list[_Group]:
        text = self.text
        groups: list[_Group] = []
        bound = 0
        i = 0
        while i < len(hits):
            first = hits[i]
            members, reach = [first], self._pins(first.end)
            while (
                i + len(members) < len(hits)
                and hits[i + len(members)].start - reach < 8
                and hits[i + len(members)].start >= reach
                and (
                    _BETWEEN.match(text, reach, hits[i + len(members)].start)
                    or (first.plain and text[reach : hits[i + len(members)].start].strip() == ";")
                )
                and hits[i + len(members)].short == first.short
            ):
                members.append(hits[i + len(members)])
                reach = self._pins(members[-1].end)
            i += len(members)
            paren = _PAREN.match(text, reach)
            year = court_text = None
            if paren:
                year, court_text = paren["year"], paren["body"][:-4]
                reach = paren.end()
            elif only := _COURT_ONLY.match(text, reach):
                court_text = only["body"]
                reach = only.end()
            name = name_before(text, first.start, bound)
            if not year and (
                lead := _LEAD_YEAR.search(text, max(bound, first.start - 9), first.start)
            ):
                year = lead["year"]
            if first.plain and not (year or name or len(members) > 1 or first.short):
                continue
            if not self._believable(members, year, name):
                continue
            court = self._court(court_text, year, members) if court_text else None
            group = _Group([], members, name, year, court.id if court else None, reach, first.short)
            for hit in members:
                group.refs.append(self._ref(hit, group, court))
            if groups and _HISTORY.fullmatch(text, groups[-1].reach, first.start):
                for ref in group.refs:
                    ref.history = True
            groups.append(group)
            bound = reach
        return groups

    def _believable(self, hits: list[Hit], year: str | None, name: str | None) -> bool:
        """Drop ordinary words that happen to look like a reporter."""
        hit = hits[0]
        if len(hits) > 1 or name or year or hit.short:
            return True
        return hit.dotted or not any("word" in e.flags for e in hit.editions)

    def _pins(self, pos: int) -> int:
        while m := _PIN.match(self.text, pos) or _NOTE.match(self.text, pos):
            pos = m.end()
        return pos

    def _court(self, body: str, year: str | None, hits: list[Hit]) -> Court | None:
        return find_court(
            body, year, frozenset().union(*(e.places for h in hits for e in h.editions))
        )

    def _ref(self, hit: Hit, group: _Group, court: Court | None) -> Ref:
        edition, others = choose(hit, group.year, court)
        kind = (
            "other"
            if edition.type == "journal"
            or (edition.slug.startswith("alr") and len(group.hits) == 1)
            else "case"
        )
        rule = (
            "case.short"
            if hit.short
            else f"case.{'database' if edition.type == 'database' else 'full'}"
        )
        ref = Ref(hit.start, hit.end, kind, rule, form="short" if hit.short else "full")
        page = str(hit.page) if hit.page is not None else None
        ref.fields = {"volume": hit.volume, "reporter": edition.name}
        if court and court.place != "us":
            ref.jurisdiction = court.place
        elif not others and (place := _reporter_state(edition)):
            ref.jurisdiction = place
        if page:
            ref.fields["pin" if hit.short else "page"] = page
        if hit.short:
            pin_end = re.compile(r"\s?[-–]\s?(\d+)").match(self.text, hit.end)
            if pin_end and page:
                ref.fields["pin"] = f"{page}-{pin_end[1]}"
        elif pins := _PIN.match(self.text, hit.end):
            ref.fields["pin"] = re.sub(r"\s+", " ", pins["pin"])
        ref.reach = group.reach
        ref.nested = is_nested(self.text, hit.start)
        slug = edition.slug
        if page is None:
            ref.status = "unresolved"
        elif not hit.short:
            if others:
                ref.status = "ambiguous"
                ref.candidates = tuple(
                    f"uscase:{e.slug}/{hit.volume}/{page}" for e in (edition, *others)
                )
            else:
                ref.id = ref.work_id = f"uscase:{slug}/{hit.volume}/{page}"
        ref.raw_score = 0.99 if group.year or group.name else 0.9
        if hit.plain:
            ref.raw_score -= 0.1
        return ref

    # -- decisions

    def _keys(self, ref: Ref) -> tuple[str, str, int] | None:
        if ref.status == "unresolved" or "page" not in ref.fields:
            return None
        slug = (ref.work_id or ref.candidates[0]).split(":")[1].split("/")[0]
        return slug, ref.fields["volume"], int(ref.fields["page"])

    def _add(self, group: _Group) -> None:
        keys = [k for r in group.refs if r.kind == "case" and (k := self._keys(r))]
        case = next((self.by_key[k] for k in keys if k in self.by_key), None)
        decision = None
        for key in keys:
            rows = scotus().find(*key) if key[0] in ("us", "sct", "led", "led2d") else []
            if len(rows) > 1 and group.name:
                words = name_words(group.name)
                rows = [d for d in rows if name_words(d.name) & words] or rows
            if len(rows) == 1 or (rows and all(r.page == rows[0].page for r in rows)):
                decision = rows[0]
                break
        if decision and case is None:
            case = self.by_key.get(("us", str(decision.volume), decision.page))
        if case is None:
            case = Case()
            self.cases.append(case)
        self._describe(case, group, decision)
        for key in keys:
            self._index(case, key)
        for ref in group.refs:
            if ref.kind == "case":
                case.refs.append(ref)
                self.of[id(ref)] = case
            self.refs.append(ref)

    def _index(self, case: Case, key: tuple[str, str, int]) -> None:
        if key not in self.by_key:
            self.by_key[key] = case
            case.keys.append(key)
            self.by_volume[key[0], key[1]].append((key[2], case))

    def _describe(self, case: Case, group: _Group, decision: Decision | None) -> None:
        if decision and not case.decision:
            case.decision = decision
            case.year, case.court = decision.year, "scotus"
            self._index(case, ("us", str(decision.volume), decision.page))
            for cite in decision.parallel:
                volume, reporter, page = re.match(r"(\d+) (.+) (\d+)$", cite).groups()  # type: ignore[union-attr]
                self._index(case, (reporter_key(reporter).lower(), volume, int(page)))
        case.year = case.year or group.year
        case.court = case.court or group.court or self._implied(group)
        name = group.name
        if name and (case.name is None or (len(name) > len(case.name) and " v. " in name)):
            case.name = name
        full = [case.name or ""]
        if case.decision:
            full.append(case.decision.name)
        case.words = tuple(name_words(side) for one in full for side in one.split(" v. ") if side)

    @staticmethod
    def _implied(group: _Group) -> str | None:
        table = reporter_courts()
        return next((table[n] for r in group.refs if (n := r.fields["reporter"]) in table), None)

    # -- docket numbers

    def _dockets(self) -> None:
        text = self.text
        taken = [(r.start, r.end) for r in self.refs]
        found = sorted(
            (m for p in _DOCKETS for m in p.finditer(text)), key=lambda m: (m.start(), -m.end())
        )
        last = 0
        for m in found:
            if m.start() < last:
                continue
            i = bisect_left(taken, (m.end(), 0))
            if i and taken[i - 1][1] > m.start():
                continue
            name = name_before(text, m.start(), max(0, m.start() - 220))
            tail = _DOCKET_TAIL.match(text, m.end())
            if not name or not (tail or " v. " in name):
                continue
            last = m.end()
            follower = next((r for r in self.refs if 0 <= r.start - m.end() <= 3), None)
            number = re.sub(r"\s", "", m[0] if m.re is _DOCKETS[1].compiled else m["number"]).strip(
                "."
            )
            paren = _PAREN.match(text, m.end())
            court = find_court(paren["body"][:-4], paren["year"], frozenset()) if paren else None
            ref = Ref(m.start(), m.start() + len(m[0].rstrip(".")), "case", "case.docket")
            ref.fields = {"docket": number}
            ref.raw_score = 0.8
            ref.reach = paren.end() if paren else ref.end
            ref.nested = is_nested(text, m.start())
            case = self.of.get(id(follower)) if follower else None
            if case is None:
                case = Case(name=name)
                case.words = tuple(name_words(side) for side in name.split(" v. "))
                case.year = paren["year"] if paren else None
                case.court = court.id if court else None
                self.cases.append(case)
                case.cite = f"usdocket:{case.court or '-'}/{number.lower()}"
            elif not case.name:
                case.name = name
            case.refs.append(ref)
            self.of[id(ref)] = case
            self.refs.append(ref)

    # -- short forms

    def _short(self, group: _Group) -> None:
        text = self.text
        hint = group.name or hint_before(text, group.refs[0].start)
        found: Case | None = None
        for ref in group.refs:
            slug = next(
                (
                    e.slug
                    for e in group.hits[group.refs.index(ref)].editions
                    if (e.slug, ref.fields["volume"]) in self.by_volume
                ),
                None,
            )
            if slug and not found:
                found = self._pick(self.by_volume[slug, ref.fields["volume"]], ref, hint)
        if not found and hint:
            found = self._by_name(group.refs, hint)
        if not found:
            for ref in group.refs:
                if (
                    ref.fields["reporter"] == "U.S."
                    and "pin" in ref.fields
                    and ref.fields["volume"].isdigit()
                ):
                    rows = scotus().around(
                        int(ref.fields["volume"]), int(ref.fields["pin"].split("-")[0])
                    )
                    words = name_words(hint) if hint else frozenset()
                    rows = [d for d in rows if words & name_words(d.name)] or rows
                    if len(rows) == 1:
                        found = self._from_decision(rows[0])
                        break
        for ref in group.refs:
            self.refs.append(ref)
            if found is None:
                ref.status = "unresolved"
                ref.raw_score = 0.7
                continue
            self._attach(ref, found)

    def _by_name(self, refs: list[Ref], hint: str) -> Case | None:
        """``Alice, 134 S. Ct. at 2351`` when the text cites Alice only by docket number."""
        slugs = {reporter_key(r.fields["reporter"]).lower() for r in refs}
        if slugs & _SUPREME:
            for ref in refs:
                decision = scotus().near(
                    reporter_key(ref.fields["reporter"]).lower(),
                    ref.fields["volume"],
                    ref.fields.get("pin", ""),
                )
                if decision and name_words(hint) & name_words(decision.name):
                    return self._from_decision(decision)
        for case in reversed(self.cases):
            theirs = {k[0] for k in case.keys}
            open_ = (
                not theirs
                or theirs <= {"wl"}
                or bool(slugs & _SUPREME and theirs <= _SUPREME and not theirs & slugs)
            )
            if open_ and case.refs and case.refs[0].start < refs[0].start and matches(case, hint):
                return case
        return None

    def _from_decision(self, decision: Decision) -> Case:
        key = ("us", str(decision.volume), decision.page)
        if key in self.by_key:
            return self.by_key[key]
        words = name_words(decision.name)
        case = next(
            (
                c
                for c in self.cases
                if not c.keys
                and c.name
                and words & name_words(c.name)
                and matches(c, decision.name)
            ),
            None,
        )
        if case is None:
            case = Case()
            self.cases.append(case)
        self._describe(case, _Group([], [], None, None, None, 0, short=False), decision)
        return case

    def _pick(self, options: list[tuple[int, Case]], ref: Ref, hint: str | None) -> Case | None:
        pin = int(ref.fields["pin"].split("-")[0]) if "pin" in ref.fields else None
        fits = [(page, case) for page, case in options if pin is None or page <= pin]
        if hint:
            named = [(page, case) for page, case in fits if matches(case, hint)]
            fits = named or fits
        if not fits:
            return None
        best = max(page for page, _ in fits)
        page, case = next((p, c) for p, c in fits if p == best)
        if pin is not None and pin - page > 400:
            return None
        return case

    def _attach(self, ref: Ref, case: Case) -> None:
        before = [r for r in case.refs if r.start < ref.start]
        ref.antecedent = before[-1] if before else None
        case.refs.append(ref)
        self.of[id(ref)] = case

    # -- supra

    def supra(self, ref: Ref) -> None:
        """Tie ``Brown, supra`` to its case."""
        text = self.text
        i = bisect_left(self._starts, ref.start)
        if i and ref.start - self.refs[i - 1].end >= 0:
            near = self.refs[i - 1]
            gap = text[near.end : ref.start]
            if (
                len(gap) < 24
                and re.fullmatch(r"(?:,?\s*(?:at\s*)?\d+(?:[-–]\d+)?)*\)?[,\s]*", gap)
                and id(near) in self.of
            ):
                self._attach(ref, self.of[id(near)])
                return
        hint = name_before(text, ref.start, max(0, ref.start - 200)) or hint_before(text, ref.start)
        if not hint:
            ref.status = "unresolved"
            return
        fits = [c for c in self.cases if matches(c, hint)]
        if not fits and len(words := hint.split()) > 1:
            fits = [c for c in self.cases if matches(c, words[-1])]
        before = [c for c in fits if c.refs and min(r.start for r in c.refs) < ref.start]
        options = before or fits
        if options:
            case = max(
                options,
                key=lambda c: (
                    _closeness(c, hint),
                    max((r.start for r in c.refs if r.start < ref.start), default=-1),
                ),
            )
            self._attach(ref, case)
        else:
            ref.status = "unresolved"

    def finish(self) -> None:
        """Give every mention of a decision the same id, name, court and year."""
        for case in self.cases:
            decision = case.decision
            if decision:
                main = f"uscase:us/{decision.volume}/{decision.page}"
            else:
                ids = [r.work_id for r in case.refs if r.work_id]
                paged = [i for i in ids if not i.startswith("uscase:wl/") and "lexis" not in i]
                main = (paged or ids or [case.cite or ""])[0]
            for ref in case.refs:
                if ref.status == "ambiguous" and not decision:
                    others = [r.work_id for r in case.refs if r.work_id]
                    if not others:
                        continue
                ref.status, ref.candidates = "resolved", ()
                ref.id = ref.work_id = main
                ref.title = decision.name if decision else case.name
                ref.court = case.court
                ref.date = case.year
                if "pin" in ref.fields:
                    ref.pinpoint = (("page", ref.fields["pin"]),)
                if decision and decision.volume <= 583:
                    ref.url = (
                        f"https://www.govinfo.gov/link/usreports/{decision.volume}/{decision.page}"
                    )
                if main is None:
                    ref.status = "unresolved"


def choose(hit: Hit, year: str | None, court: Court | None) -> tuple[Edition, tuple[Edition, ...]]:
    """Return the edition meant, and the others that fit as well."""
    options = hit.editions
    if len(options) > 1 and hit.volume.isdigit() and len(hit.volume) == 4:
        options = (
            tuple(e for e in options if "year-volume" in e.flags or "neutral" in e.flags) or options
        )
    elif len(options) > 1:
        options = tuple(e for e in options if "neutral" not in e.flags) or options
    if len(options) > 1:
        options = tuple(e for e in options if "edition" in e.flags) or options
    if len(options) > 1 and year:
        y = int(year)
        options = tuple(e for e in options if e.first - 1 <= y <= e.last + 1) or options
    if len(options) > 1 and court and court.place != "us":
        options = tuple(e for e in options if court.place[3:] in e.places) or options
    if len(options) > 1:
        options = tuple(e for e in options if e.type != "journal") or options
    if len(options) > 1:
        options = tuple(e for e in options if e.type == "federal") or options
    return options[0], options[1:]


# --- courts -----------------------------------------------------------------


@lru_cache(maxsize=2048)
def _reporter_state(edition: Edition) -> str | None:
    """Return the one state a reporter covers, from its name where the table lists strays as well."""
    if len(edition.places) == 1:
        return f"us-{next(iter(edition.places))}"
    if edition.type != "state":
        return None
    if re.match(r"(?:A\.D\.|N\.Y\.S\.|Misc\.)", edition.name):
        return "us-ny"
    words = edition.name.split()
    named = (state_code(" ".join(words[:n])) for n in (2, 1))
    return next((p for p in named if p and p[3:] in edition.places), None)


def find_court(body: str, year: str | None, places: frozenset[str]) -> Court | None:
    """Return the court in ``(S.D.N.Y. Mar. 3, 1999)``."""
    body = _ASIDE.sub("", _DATE.sub("", body)).strip(" ,;")
    if not body or len(body) > 90:
        return None
    options = courts().get(court_key(body))
    if not options:
        for cut in (r",.*$", r"\s+(?:Dist|Div|Dep['’]?t|App\. Div)\.?.*$", r"^.*?;\s*"):
            shorter = re.sub(cut, "", body)
            if shorter != body and (options := courts().get(court_key(shorter))):
                break
    if not options:
        return None
    if len(options) > 1 and year:
        y = int(year)
        options = tuple(c for c in options if c.first <= y <= c.last) or options
    if len(options) > 1 and places:
        options = tuple(c for c in options if c.place[3:] in places) or options
    return options[0]


# --- names ------------------------------------------------------------------

_VERSUS = re.compile(r"\s(?:v|vs)\.?\s+|\sv(?=[A-Z])")
_INRE = re.compile(
    r"\b(?P<lead>(?:In\s+re|In\s+the\s+Matter\s+of|Matter\s+of|Ex\s+parte|Ex\s+rel\.|Estate\s+of|Application\s+of|Petition\s+of)\s+[^;]{2,120})$",
    re.I,
)
_LINKS = frozenset(
    [
        "of",
        "the",
        "and",
        "&",
        "for",
        "de",
        "la",
        "du",
        "van",
        "von",
        "der",
        "den",
        "del",
        "di",
        "da",
        "le",
        "el",
        "al",
        "y",
        "ex",
        "rel.",
        "rel",
        "et",
        "al.",
        "in",
        "on",
        "at",
        "to",
        "by",
        "a",
        "an",
        "d/b/a",
        "'n",
        "n/k/a",
        "f/k/a",
        "c/o",
        "or",
    ]
)
_SIGNALS = frozenset(
    [
        "See",
        "see",
        "Cf.",
        "cf.",
        "Accord",
        "accord",
        "But",
        "but",
        "Compare",
        "compare",
        "With",
        "with",
        "Contra",
        "contra",
        "Also",
        "also",
        "E.g.",
        "e.g.",
        "E.g.,",
        "e.g.,",
        "Citing",
        "citing",
        "Quoting",
        "quoting",
        "Under",
        "under",
        "Following",
        "following",
        "In",
        "in",
        "And",
        "and",
        "As",
        "as",
        "That",
        "that",
        "Since",
        "Where",
        "While",
        "When",
        "Thus",
        "Therefore",
        "Moreover",
        "However",
        "Although",
        "Because",
        "If",
        "By",
        "by",
        "From",
        "from",
        "Held",
        "Our",
        "our",
        "Both",
        "After",
        "Before",
        "Unlike",
        "Like",
        "Even",
        "even",
        "To",
        "to",
        "Nor",
        "nor",
        "Or",
        "or",
        "Id.",
        "id.",
        "Similarly",
        "Similarly,",
        "Accordingly",
        "Accordingly,",
        "Indeed",
        "Indeed,",
        "However,",
        "Thus,",
        "Finally,",
        "First,",
        "Second,",
        "Also,",
        "also,",
        "Overruling",
        "overruling",
        "Rule",
        "Relying",
        "relying",
        "Discussing",
        "discussing",
        "Is",
        "is",
        "Then",
        "then",
        "Citing:",
        "Here",
        "Here,",
        "Yet",
        "Yet,",
        "Only",
        "only",
        "Is",
        "Was",
        "Compare,",
        "Generally",
        "generally",
        "On",
        "on",
        "This",
        "this",
        "So",
        "so",
        "At",
        "at",
        "For",
        "for",
        "Of",
        "of",
    ]
)
_ABBREVIATIONS = frozenset(
    [
        "Inc.",
        "Co.",
        "Corp.",
        "Ltd.",
        "Bros.",
        "Ass'n.",
        "Assn.",
        "Assoc.",
        "Assocs.",
        "Mfg.",
        "Ins.",
        "Ry.",
        "R.R.",
        "Dep't.",
        "Dept.",
        "Comm'n.",
        "Comm.",
        "Com.",
        "Bd.",
        "Educ.",
        "Dist.",
        "Sch.",
        "Univ.",
        "Int'l.",
        "Nat'l.",
        "Nat.",
        "Fed.",
        "Hosp.",
        "Mr.",
        "Mrs.",
        "Ms.",
        "Dr.",
        "Jr.",
        "Sr.",
        "St.",
        "Ste.",
        "Mt.",
        "Ft.",
        "No.",
        "Nos.",
        "Elec.",
        "Eng'g.",
        "Gen.",
        "Grp.",
        "Hous.",
        "Indus.",
        "Lab.",
        "Labs.",
        "Mut.",
        "Pac.",
        "Prod.",
        "Prods.",
        "Pub.",
        "Ref.",
        "Sec.",
        "Serv.",
        "Servs.",
        "Sys.",
        "Tel.",
        "Tech.",
        "Techs.",
        "Transp.",
        "Util.",
        "Utils.",
        "Ctr.",
        "Cnty.",
        "Cty.",
        "Dev.",
        "Dir.",
        "Distrib.",
        "Emp.",
        "Fin.",
        "Found.",
        "Gov't.",
        "Mach.",
        "Mem.",
        "Mgmt.",
        "Mkt.",
        "Mun.",
        "Org.",
        "P'ship.",
        "Pers.",
        "Pharm.",
        "Pres.",
        "Prop.",
        "Props.",
        "Prot.",
        "Rd.",
        "Rest.",
        "Ret.",
        "Sav.",
        "So.",
        "Soc.",
        "Tr.",
        "Chem.",
        "Constr.",
        "Cos.",
        "Am.",
        "Atl.",
        "Auth.",
        "Auto.",
        "Ave.",
        "Bldg.",
        "Bus.",
        "Cas.",
        "Cent.",
        "Consol.",
        "Consum.",
        "Coop.",
        "Def.",
        "E.",
        "N.",
        "S.",
        "W.",
        "Enter.",
        "Enters.",
        "Env't.",
        "Equip.",
        "Exch.",
        "Exec.",
        "Exp.",
        "Fid.",
        "Fla.",
        "Cal.",
        "Tex.",
        "Pa.",
        "Ill.",
        "Mich.",
        "Wash.",
        "Va.",
        "Ga.",
        "Ind.",
        "Mo.",
        "Minn.",
        "Wis.",
        "Okla.",
        "Ore.",
        "Conn.",
        "Mass.",
        "Colo.",
        "Ariz.",
        "Ark.",
        "Ala.",
        "La.",
        "Miss.",
        "Ky.",
        "Tenn.",
        "Kan.",
        "Neb.",
        "Nev.",
        "Del.",
        "Md.",
        "Me.",
        "Vt.",
        "Wyo.",
        "Mont.",
        "Bros.,",
        "U.S.",
        "U.",
        "S.",
        "v.",
        "vs.",
        "Savs.",
        "Bancorp.",
        "Mfrs.",
        "Prof'l.",
        "Sup'rs.",
        "Supt.",
        "Atty.",
        "Att'y.",
        "Twp.",
        "Tp.",
        "Wm.",
        "Geo.",
        "Chas.",
        "Jas.",
        "Thos.",
        "Jos.",
        "Robt.",
        "Pen.",
        "Corr.",
        "Stat.",
        "Steam.",
        "Nav.",
        "Lbr.",
        "Lumb.",
        "Tob.",
        "Pipe.",
        "Refin.",
        "Sec'y.",
        "Cir.",
        "Hts.",
        "Vill.",
        "Ent.",
        "Gas.",
        "Exam'rs.",
        "Laby.",
        "Discip.",
    ]
)
_WORD = re.compile(r"\S+")


def name_before(text: str, end: int, bound: int) -> str | None:
    """Return the case name that stands right before a citation."""
    low = max(bound, end - 260)
    segment = text[low:end]
    if lead := _LEAD_YEAR.search(segment):
        segment = segment[: lead.start()]
    segment = segment.rstrip(" ,\n\t(\xa0")
    versus = max(_VERSUS.finditer(segment), key=re.Match.start, default=None)
    if versus:
        right = segment[versus.end() :]
        if 1 < len(right) <= 150 and _is_name(right):
            left = _plaintiff(segment[: versus.start()])
            if left:
                return _tidy(f"{left} v. {right}")
        return None
    if m := _INRE.search(segment):
        while inner := _INRE.search(m["lead"], 4):
            if inner.start() == 0:
                break
            m = inner
        rest = m["lead"]
        if _is_name(
            re.sub(
                r"^(?:In\s+re|Ex\s+parte|In\s+the\s+Matter\s+of|\S+\s+of)\s+", "", rest, flags=re.I
            )
        ):
            return _tidy(rest)
    return None


def _is_name(right: str) -> bool:
    words = right.split()
    for i, word in enumerate(words):
        if ";" in word or (
            word.endswith((".", ".”", '."')) and i + 1 < len(words) and _ends_sentence(word)
        ):
            return False
        head = word.lstrip("(“\"'‘[")
        if not (head[:1].isupper() or head[:1].isdigit() or word.lower().strip(",") in _LINKS):
            return False
    return bool(words)


def _ends_sentence(word: str) -> bool:
    bare = word.replace("’", "'").rstrip("”\"')")
    if bare in _ABBREVIATIONS or re.fullmatch(r"(?:[A-Za-z]\.)+", bare):
        return False
    return len(bare) > 5 or bare[:1].islower()


def _plaintiff(left: str) -> str | None:
    words = _WORD.findall(left)[-28:]
    kept: list[str] = []
    for i, word in enumerate(reversed(words)):
        head = word.lstrip("(“\"'‘[")
        if word in _SIGNALS and not (
            word in ("The",)
            or (
                word.lower() in _LINKS
                and kept
                and i + 1 < len(words)
                and _part_of_name(words[-i - 2], word)
            )
        ):
            break
        if word.endswith((";", ":", ")", "”", "?")) and kept:
            break
        if kept and word.endswith(".") and _ends_sentence(word):
            break
        if not (head[:1].isupper() or head[:1].isdigit() or word.lower().strip(",") in _LINKS):
            break
        kept.append(head)
        if head != word:
            break
    while kept and (
        (kept[-1].lower().strip(",") in _LINKS and kept[-1] not in ("The", "La", "El", "De", "Le"))
        or kept[-1] in _SIGNALS
    ):
        kept.pop()
    return " ".join(reversed(kept)) or None


def _part_of_name(before: str, word: str) -> bool:
    return (
        word.islower()
        and before[:1].isupper()
        and before not in _SIGNALS
        and not before.endswith(",")
    )


def _tidy(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip(' ,;(“"')


_HINT = re.compile(
    r"(?P<hint>[A-Z][\w.’'&-]*(?:\s+(?:(?:of|the|and|&|for|v\.?|de|la|in)\s+)*[A-Z][\w.’'&-]*){0,8})[,\s]*(?:\(\s*)?$"
)
_TRAILING = re.compile(r"\s+(?:case|cases|decision|opinion|court)$")
_LEADING = re.compile(
    r"^(?:(?:See|But|Cf|Accord|Compare|With|And|In|Also|As|The|Under|Citing|Quoting|E\.g|However|Thus|Both|also|see)\.?,?\s+)+"
)


def hint_before(text: str, end: int) -> str | None:
    """Return a short name before ``supra`` or ``347 U.S. at 495``."""
    segment = text[max(0, end - 90) : end].rstrip(" ,(\n\xa0")
    m = _HINT.search(_TRAILING.sub("", segment))
    if not m:
        return None
    hint = m["hint"]
    sentence = [s for s in re.split(r"(?<=[a-z]{4}\.)\s+", hint) if s]
    hint = _LEADING.sub("", sentence[-1])
    return hint if len(hint) > 1 and hint not in _SIGNALS else None


_DULL = frozenset(
    [
        "inc",
        "co",
        "corp",
        "ltd",
        "llc",
        "llp",
        "lp",
        "the",
        "of",
        "and",
        "for",
        "in",
        "re",
        "ex",
        "parte",
        "rel",
        "et",
        "al",
        "matter",
        "company",
        "corporation",
        "united",
        "states",
        "state",
        "us",
        "people",
        "commonwealth",
        "city",
        "county",
        "estate",
        "application",
        "petition",
        "no",
        "assn",
        "association",
        "dept",
        "department",
        "board",
        "v",
        "vs",
        "plc",
        "na",
        "sa",
    ]
)
_TOKEN = re.compile(r"[a-z0-9]+")


def name_words(name: str) -> frozenset[str]:
    """Return the words of a name that tell cases apart."""
    words = _TOKEN.findall(re.sub(r"['’.]", "", name.lower()))
    return frozenset(w for w in words if len(w) > 1 and w not in _DULL)


def matches(case: Case, hint: str) -> bool:
    """Whether a short or full name fits the case."""
    words = name_words(hint)
    if not words or not case.words:
        return False
    both = frozenset().union(*case.words)
    if " v. " in f" {hint} ".replace(" v ", " v. "):
        return len(words & both) * 2 >= len(words)
    return any(all(_near(w, side) for w in words) for side in (*case.words, both))


def _near(word: str, side: frozenset[str]) -> bool:
    return word in side or (
        len(word) > 3
        and any(len(s) > 3 and (s.startswith(word) or word.startswith(s)) for s in side)
    )


def _closeness(case: Case, hint: str) -> float:
    words = name_words(hint)
    return max((len(words & side) / len(words | side) for side in case.words if side), default=0.0)


# --- context ----------------------------------------------------------------


def is_nested(text: str, pos: int) -> bool:
    """Whether a citation stands inside ``(citing ...)`` or ``(quoting ...)``."""
    return nest_start(text, pos) >= 0


def nest_start(text: str, pos: int) -> int:
    """Where the ``(citing`` parenthesis around ``pos`` opens, or -1."""
    low = max(0, pos - 500)
    end = pos
    depth = 0
    while end > low:
        opened, closed = text.rfind("(", low, end), text.rfind(")", low, end)
        if closed > opened:
            depth += 1
            end = closed
            continue
        if opened < 0:
            break
        end = opened
        if depth:
            depth -= 1
        elif _NESTED.match(text, opened + 1, pos):
            return opened
    return -1


#: A docket number, in the three ways courts write one.
_DOCKETS = (
    Scanner(
        r"\bNos?\.\s*(?P<number>(?:\d{1,2}:)?\d{2,4}[-–](?:\s?[A-Za-z]{2,5}[-–]\s?)?\d{1,6}(?:[-–(][A-Za-z)(-]{1,9})?\b)"
    ),
    Scanner(r"\bC(?:V|R|IV|iv)[-. ]\s?(?P<number>\d{2}[-–]\d{1,6}(?:-[A-Z][A-Za-z-]*)?)"),
    Scanner(
        r"(?<![\w.])(?P<number>(?:\d{1,2}:)?\d{2,4}[-–]?\s?(?:cv|cr|mc|md|bk|ml|civ|CV|CR|Civ|CIV)[-.–\s]\s?\d{1,6}(?:[-–(][A-Za-z)(-]{1,9})?)"
    ),
)
_DOCKET_TAIL = re.compile(
    r"[^()]{0,60}\((?:[^()]{0,60}\b(?:1[89]|20)\d\d)\)|\s*,\s*(?:19|20)\d\d\s+(?:WL|U\.\s?S)"
)
