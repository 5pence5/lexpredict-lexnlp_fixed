"""What an assistant can do with contracts. Every answer is plain data with quotes and positions.

Nothing here needs the ``mcp`` package, writes a file or uses the network.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from heapq import nsmallest
from itertools import pairwise
from threading import RLock
from typing import Final, final

from lexnext import Extraction
from lexnext.compare import Comparison
from lexnext.compare.model import Change
from lexnext.compare.report import title
from lexnext.core.model import is_kind
from lexnext.extractors.deadlines.calendars import available_calendars, get_calendar
from lexnext.extractors.deadlines.timeline import TimelineEntry, timeline
from lexnext.extractors.terms import Definition
from lexnext.graph import Consequence, Match, Query, Quote, Span, find
from lexnext.graph.timing import read_length
from lexnext.graph.words import content
from lexnext.review import Point

from .contracts import Contract, Place, Shelf
from .folders import Folders, RefusedError
from .show import (
    Item,
    count_unseen,
    cut,
    lean,
    one_line,
    page,
    paragraphs,
    plain,
    visible,
)

MOST: Final = 100
_READ: Final = 16_000
_QUIET: Final = frozenset(  # found often, and answered better by another tool
    {"term.use", "mention.party", "mention.reference", "clause.numbered", "reference.clause"}
)
_DATES: Final = ("date.agreement", "date.effective", "date.expiry", "date.signature")
_DUTIES: Final = frozenset({"obligation", "prohibition", "permission", "right", "exemption"})
_NOT_SILENT: Final = (
    "Nothing found does not mean that the contract is silent. "
    "Read the passages in look_at, or the clauses themselves, before saying so."
)
_QUOTE_MARKS: Final = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}
)
_MOST_PIECES: Final = 10
_LONGEST_PASSAGE: Final = 3_000
"""Characters from the first piece of a quote to the last."""
_LONGEST_UNNUMBERED: Final = 500
"""The same, where no clause number shows that the pieces belong together."""
_GAP: Final = re.compile(r"\s*(?:\[?\.\.\.\]?|\[?\u2026\]?)\s*")


def _limit(limit: int) -> int:
    return max(1, min(limit, MOST))


def _day(words: str, what: str) -> date:
    """Keep an event's clock time when supplied, for counting hours."""
    try:
        return datetime.fromisoformat(words) if "T" in words else date.fromisoformat(words)
    except (TypeError, ValueError):
        raise RefusedError(
            f"{what} needs a date such as 2026-05-31 or timestamp such as 2026-05-31T14:30"
        ) from None


def _window_day(words: str, what: str) -> date:
    """Use local days for the window, even when a caller includes the time."""
    day = _day(words, what)
    return day.date() if isinstance(day, datetime) else day


def _cutoff(words: str) -> date | None:
    """Require one unambiguous calendar day for the fixed due_by filter."""
    if words == "":
        return None
    try:
        day = date.fromisoformat(words)
    except (TypeError, ValueError):
        day = None
    # fromisoformat also accepts compact dates and ISO week numbers.
    if day is None or day.isoformat() != words:
        raise RefusedError("due_by must be a calendar date in YYYY-MM-DD form")
    return day


@final
class Toolbox:
    """The tools of the server, for the contracts in some folders.

    Every method takes and returns plain data. ``RefusedError`` says what to do instead.
    Threads may share it. They wait for each other.
    """

    def __init__(self, folders: Folders, *, locale: str | None = None) -> None:
        """Take the allowed folders, and a language and country such as ``en-GB`` when known."""
        self._shelf: Final = Shelf(folders, locale)
        self._folders: Final = folders
        region = (locale or "").replace("_", "-").upper().split("-")[1:]
        self._day_first: Final = bool(region) and region[-1] != "US"
        self._lock: Final = RLock()

    def list_contracts(self, name_contains: str = "", offset: int = 0) -> Item:
        """Return the contracts in the allowed folders."""
        words = name_contains.casefold()
        files = [
            {"contract": name, "kb": max(1, path.stat().st_size // 1000)}
            for path in self._folders.files()
            if words in (name := self._folders.name(path)).casefold()
        ]
        return page(files, max(0, offset), 200)

    def open_contract(self, contract: str) -> Item:
        """Return an overview of a contract."""
        with self._lock:
            c = self._shelf.get(contract)
            r = c.result
            counts = Counter(e.kind for e in r if e.kind not in _QUIET)
            top = [p for p in c.places if p.depth == 0]
            marks = Counter(a.kind for a in c.document.annotations)
            changes = sum(n for kind, n in marks.items() if kind.startswith("revision."))
            # Text that a person cannot see comes first, so that no number of other issues hides it.
            issues = sorted(
                (*c.document.issues, *r.issues), key=lambda i: not i.code.endswith(".unseen_text")
            )
            notes = [
                f"{changes} tracked changes. The text is read as if all were accepted. "
                "compare_versions without old lists them."
                if changes
                else "",
                f"{marks['comment']} comments in the file are not part of the text."
                if marks["comment"]
                else "",
                f"{marks['hidden']} pieces of hidden text in the file are not part of the text."
                if marks["hidden"]
                else "",
                f"{n} characters that a person cannot see are shown as \ufffd."
                if (n := count_unseen(c.text))
                else "",
                "Only contracts in English are read fully. Duties, terms, time limits and "
                "comparisons will be missing or wrong."
                if (r.locale or "en").split("-")[0] != "en"
                else "",
                *(one_line(i.message) for i in issues[:10]),
            ]
            return lean(
                contract=c.name,
                version=c.version,
                characters=len(c.text),
                language=r.locale,
                parties=[self._fact(c, e) for e in r.of_kind("party")[:20]],
                dates=[self._fact(c, e) for k in _DATES for e in r.of_kind(k)[:3]],
                clauses=[f"{p.label} {p.heading}".strip() for p in top[:80]],
                more_clauses=len(top) - 80 if len(top) > 80 else None,
                facts=dict(sorted(counts.items())),
                notes=list(filter(None, notes)),
            )

    def get_facts(
        self,
        contract: str,
        kinds: Sequence[str],
        clause: str = "",
        offset: int = 0,
        limit: int = 40,
    ) -> Item:
        """Return facts of some kinds, in the order of the contract."""
        with self._lock:
            c = self._shelf.get(contract)
            asked = [k.strip().lower() for k in kinds]
            if not asked or not all(is_kind(k) for k in asked):
                raise RefusedError(
                    "name at least one kind, such as money; open_contract lists them under facts"
                )
            ids = {e.id for k in asked for e in c.result.of_kind(k)}
            inside = self._places(c, clause) if clause else ()
            found = [
                self._fact(c, e)
                for e in c.result
                if e.id in ids
                and (not clause or any(p.start <= e.start and e.end <= p.end for p in inside))
            ]
            out = {"contract": c.name, "version": c.version}
            out |= page(found, max(0, offset), _limit(limit))
            if not found:
                out["note"] = "None found. That does not mean that the contract has none."
            return out

    def find_clauses(self, contract: str, question: str, limit: int = 6) -> Item:
        """Return the passages that bear most on a question."""
        if not question.strip():
            raise RefusedError("ask a question, such as: how can the Customer end this early?")
        with self._lock:
            c = self._shelf.get(contract)
            limit = max(1, min(limit, 20))
            out: list[Item] = []
            taken: list[tuple[int, int]] = []
            for pick in c.picker.choose(question, most=min(limit, 5)):
                taken.append((pick.start, pick.end))
                out.append(
                    c.quote(pick.start, pick.end, longest=2_000)
                    | lean(says=one_line(pick.says), found_by="facts")
                )
            for hit in c.search.search(c.document, question, limit=3 * limit):
                a, b = hit.span.start, hit.span.end
                if len(out) >= limit:
                    break
                if any(x < b and a < y for x, y in taken):
                    continue
                taken.append((a, b))
                out.append(
                    c.quote(a, b, longest=1_200) | lean(under=one_line(hit.path), found_by="words")
                )
            return lean(
                contract=c.name,
                version=c.version,
                **page(out, 0, limit),
                note="Closest first. These passages may not answer the question, "
                "and others may bear on it too."
                if out
                else "No passage shares a word with the question. "
                "That does not mean that the contract is silent. Try the words a contract uses.",
            )

    def read_clause(
        self,
        contract: str,
        clause: str = "",
        start: int | None = None,
        end: int | None = None,
    ) -> Item:
        """Return the text of a clause or of a stretch, with what it refers to."""
        with self._lock:
            c = self._shelf.get(contract)
            first, last, label, heading = 0, len(c.text), None, None
            others: list[str] = []
            if clause:
                places = self._places(c, clause)
                at = start or 0
                place = next((p for p in places if p.start <= at < p.end), places[0])
                first, last, label, heading = place.start, place.end, place.label, place.heading
                others = [f"{p.label} at {p.start}" for p in places if p is not place]
            if start is not None:
                first = max(first, min(start, len(c.text)))
            if end is not None:
                last = min(last, max(end, 0))
            if first >= last:
                raise RefusedError(
                    f"start must come before end, and both within 0 to {len(c.text)}"
                )
            stop = min(last, first + _READ)
            if stop < last:  # end between words
                space = max(c.text.rfind(" ", first, stop), c.text.rfind("\n", first, stop))
                stop = space + 1 if space > first else stop
            return lean(
                contract=c.name,
                version=c.version,
                clause=label,
                heading=heading,
                at=[first, stop],
                page=c.page(first, stop),
                text=paragraphs(c.text[first:stop]),
                next_start=stop if stop < last else None,
                same_number=others,
                refers_to=self._references(c, first, stop),
                defined_terms=self._terms_in(c, first, stop),
            )

    def look_up_term(self, contract: str, term: str = "", offset: int = 0) -> Item:
        """Return the meaning of a defined term, or the list of all terms."""
        with self._lock:
            c = self._shelf.get(contract)
            head = {"contract": c.name, "version": c.version}
            if not term.strip():
                names: dict[str, str | None] = {}
                for d in c.terms.definitions:
                    place = c.place_of(d.start, d.end)
                    names.setdefault(one_line(d.term), place.label if place else None)
                items = [lean(term=name, clause=where) for name, where in names.items()]
                return head | page(items, max(0, offset), 200)
            found = self._definitions(c, term)
            if not found:
                near = [
                    n for n in {one_line(d.term) for d in c.terms.definitions} if _alike(n, term)
                ]
                return (
                    head
                    | {"term": one_line(term), "definitions": []}
                    | lean(
                        similar=sorted(near)[:10],
                        note="No definition was found. The words may still be defined in a way "
                        "that was missed, or in another document. find_clauses searches the text.",
                    )
                )
            uses = [u for name in {d.term for d in found} for u in c.terms.uses_of(name)]
            where = Counter(
                p.label if (p := c.place_of(u.start, u.end)) else "outside any clause" for u in uses
            )
            return head | lean(
                term=one_line(found[0].term),
                definitions=[self._definition(c, d) for d in found[:10]],
                uses=len(uses),
                used_in=[f"{label} ({n})" if n > 1 else label for label, n in where.items()][:60],
            )

    def work_out_deadlines(
        self,
        contract: str,
        events: Mapping[str, str] | None = None,
        clause: str = "",
        window_start: str = "",
        window_end: str = "",
        calendar: str = "",
        offset: int = 0,
        limit: int = 40,
    ) -> Item:
        """Return the contract's time limits, with a date where one can be worked out.

        The inclusive window uses each endpoint's local calendar day. Events may
        include a time after T. Hourly limits keep the supplied UTC offset.
        """
        given = {name: _day(day, "each entry in events") for name, day in (events or {}).items()}
        if any(not isinstance(name, str) or not name.strip() for name in given):
            raise RefusedError("an event needs a name, in the words of the contract")
        if (window_start == "") != (window_end == ""):
            raise RefusedError("give both window_start and window_end")
        window = None
        if window_start != "":
            window = (
                _window_day(window_start, "window_start"),
                _window_day(window_end, "window_end"),
            )
            if not 0 <= (window[1] - window[0]).days <= 3_700:
                raise RefusedError(
                    "window_end must be on or after window_start, at most 3,700 days later"
                )
        if calendar and calendar.strip().upper() not in available_calendars():
            raise RefusedError(f"calendar must be one of {', '.join(available_calendars())}")
        with self._lock:
            c = self._shelf.get(contract)
            inside = self._places(c, clause) if clause else ()
            days = get_calendar(calendar) if calendar else None

            def work_out(events: Mapping[str, date]) -> tuple[TimelineEntry, ...]:
                return timeline(
                    c.text, events, calendar=days, window=window, day_first=self._day_first
                )

            entries = work_out(given)
            unused = [
                name
                for name in given
                if work_out({k: v for k, v in given.items() if k != name}) == entries
            ]
            measured = c.result.of_kind("period.lookback")  # "fees of the last 12 months": not due
            entries = tuple(
                e
                for e in entries
                if (not clause or any(p.start <= e.start and e.end <= p.end for p in inside))
                and not any(m.start < e.end and e.start < m.end for m in measured)
            )
            needed = Counter(
                one_line(e.trigger)
                for e in entries
                if e.trigger and e.missing_code in ("event_date", "event_time")
            )
            return lean(
                contract=c.name,
                version=c.version,
                **page([self._deadline(c, e) for e in entries], max(0, offset), _limit(limit)),
                dates_needed=[name for name, _ in needed.most_common(30)],
                events_not_matched=unused,
                repeats="Some repeat. Give window_start and window_end to list each date."
                if window is None and any(e.missing_code == "window" for e in entries)
                else None,
                note="Dates are arithmetic, not legal advice. Pass on what is in check. "
                "Some time limits may have been missed.",
            )

    def find_duties(
        self,
        contract: str,
        party: str = "",
        about: str = "",
        kinds: Sequence[str] = (),
        within: str = "",
        clause: str = "",
        only_liability_caps: bool = False,
        if_not_done: bool = False,
        offset: int = 0,
        limit: int = 20,
        due_by: str = "",
    ) -> Item:
        """Return who must, may or must not do what.

        Give due_by as YYYY-MM-DD to include only fixed deadlines on or before that day.
        Both due_by and within apply to time_limits. Check condition_times separately
        for periods mentioned in conditions, exceptions or possible failures.
        """
        wanted = frozenset(k.strip().lower() for k in kinds)
        if wanted - _DUTIES:
            raise RefusedError(f"kinds can be {', '.join(sorted(_DUTIES))}")
        duration = re.sub(r"^(?:within|up to|no more than)\s+", "", one_line(within), flags=re.I)
        duration = duration.removesuffix(".").strip()
        length = read_length(duration, at=0) if within else None
        if within and (length is None or length[1][1] != len(duration)):
            raise RefusedError("within must be a length of time, such as 30 days")
        cutoff = _cutoff(due_by)
        with self._lock:
            c = self._shelf.get(contract)
            places = self._places(c, clause) if clause else ()
            (doc,) = c.graph.documents  # one contract per graph
            answer = find(
                c.graph,
                Query(
                    party=self._party(c, party) if party else None,
                    kinds=wanted or _DUTIES,
                    within=length[0] if length else None,
                    topic=frozenset(content(about)),
                    passages=tuple(Span(doc, p.start, p.end) for p in places),
                    caps=only_liability_caps,
                    consequences=if_not_done,
                    due_by=cutoff,
                ),
            )
            items = [self._duty(c, m) for m in answer.matches]
            items += [self._duty(c, m) | {"who_unclear": True} for m in answer.unnamed]
            return lean(
                contract=c.name,
                version=c.version,
                **page(items, max(0, offset), max(1, min(limit, 50))),
                other_remedies=[self._duty(c, m) for m in answer.check[:5]],
                look_at=[self._quote(c, q) for q in answer.look_at[:5]],
                note=_NOT_SILENT
                if not items
                else "may_follow holds pointers only. Read them before saying that they apply."
                if if_not_done
                else None,
            )

    def review_contract(self, contract: str, offset: int = 0, limit: int = 40) -> Item:
        """Return what is worth a second look: contradictions, one-sided terms, traps, gaps."""
        with self._lock:
            c = self._shelf.get(contract)
            if (c.result.locale or "en").split("-")[0] != "en":
                raise RefusedError("only contracts in English can be reviewed")
            # One list, sure points first, so that one offset goes through both.
            shown = page([self._point(c, p) for p in c.review], max(0, offset), _limit(limit))
            sure = len(c.review.points)
            last = max(0, offset) + len(shown["items"])
            split = max(0, min(sure, last) - max(0, offset))
            return {
                "contract": c.name,
                "version": c.version,
                "sort_of_contract": c.review.kind,
                "total": {"points": sure, "doubtful": len(c.review.doubtful)},
                "points": shown["items"][:split],
                "doubtful": shown["items"][split:],
                "not_checked": [one_line(words) for words in c.review.not_checked],
            } | lean(
                next_offset=shown.get("next_offset"),
                note="This is no legal advice. Some points will be wrong, also sure ones, so "
                "read the clause first. It misses a lot, so an empty list does not mean that the "
                "contract is fine. Doubtful points may well be nothing.",
            )

    def compare_versions(
        self,
        new: str,
        old: str = "",
        party: str = "",
        include_neutral: bool = False,
        offset: int = 0,
        limit: int = 40,
    ) -> Item:
        """Return what changed between two versions, what matters most first."""
        with self._lock:
            shelf = self._shelf
            first, second, result = shelf.compare(old, new) if old else shelf.redline(new)
            groups = list(result.grouped(party or None))
            if include_neutral:
                groups += [(change,) for change in result.neutral]
            items = [self._change(first, second, group) for group in groups]
            return lean(
                old=first.name if old else f"{first.name}, before its tracked changes",
                new=second.name if old else f"{second.name}, after its tracked changes",
                old_version=first.version,
                new_version=second.version,
                counts=self._counts(result),
                **page(items, max(0, offset), _limit(limit)),
                renamed=[f"{one_line(a)} -> {one_line(b)}" for a, b in result.renamed_terms][:30],
                changed_terms=[
                    {
                        "term": one_line(i.term),
                        "affects": [one_line(p.name) for p in i.clauses][:30],
                    }
                    for i in result.impacts[:20]
                ],
                note="About half of the changes listed are only other wording, above all those "
                "marked unexplained. Compare the two quotes before calling one a change.",
            )

    def check_quotes(self, contract: str, quotes: Sequence[str]) -> Item:
        """Return whether each quote stands in the contract word for word, and where."""
        if not quotes or len(quotes) > 50:
            raise RefusedError("give 1 to 50 quotes")
        with self._lock:
            c = self._shelf.get(contract)
            text, places = _bare(c.text)
            return {
                "contract": c.name,
                "version": c.version,
                "items": [self._check(c, quote, text, places) for quote in quotes],
            }

    # -- parts of an answer ---------------------------------------------------------------------

    @staticmethod
    def _places(c: Contract, label: str) -> tuple[Place, ...]:
        found = c.places_named(label)
        if not found:
            some = ", ".join(p.label for p in c.places if p.depth == 0)
            raise RefusedError(
                f"no clause {one_line(label)[:80]} was found; the top ones are: {cut(some)[0]}"
            )
        return found

    @staticmethod
    def _party(c: Contract, name: str) -> str:
        def key(words: str) -> str:
            return one_line(words).casefold().removeprefix("the ").strip(" .,\"'")

        wanted = key(name)
        known = {
            p.id: {key(p.label), *(key(a) for a in p.attrs.get("aliases", ()))}
            for p in c.graph.nodes("party")
        }
        found = [i for i, names in known.items() if wanted in names]
        found = found or [i for i, ns in known.items() if any(n.startswith(wanted) for n in ns)]
        if wanted and len(found) == 1:
            return found[0]
        names = "; ".join(
            " or ".join(one_line(n) for n in (p.label, *p.attrs.get("aliases", ())))
            for p in c.graph.nodes("party")
        )
        if not names:
            raise RefusedError("no parties were found in this contract; leave party out")
        problem = "fits several parties" if found else "is not a party that was found"
        raise RefusedError(f"{one_line(name)[:80]} {problem}; the parties are: {names[:1_000]}")

    @staticmethod
    def _fact(c: Contract, e: Extraction[object]) -> Item:
        value = plain(c.result.codec.encode(e.value))
        if isinstance(value, dict) and len(value) == 1:
            value = next(iter(value.values()))
        out = {"kind": e.kind} | c.quote(e.start, e.end)
        if value != out["quote"]:
            out |= lean(value=value)
        if e.alternatives:
            out["or"] = [plain(c.result.codec.encode(v)) for v in e.alternatives[:3]]
        if e.kind == "term.definition" and (meaning := e.parts_of("meaning")):
            out["meaning"] = cut(one_line(c.text[meaning[0].start : meaning[0].end]))[0]
        return out | lean(confidence=e.confidence)

    @staticmethod
    def _point(c: Contract, point: Point) -> Item:
        # A title can hold the contract's own words, such as the name of a party.
        return lean(
            check=point.check,
            title=one_line(point.title),
            why=one_line(point.why),
            favours=one_line(point.party),
            quotes=[c.quote(q.start, q.end) for q in point.quotes],
        )

    @staticmethod
    def _references(c: Contract, start: int, end: int) -> list[str]:
        out: dict[str, None] = {}
        for r in c.terms.references:
            if start <= r.start < end and not r.this:
                words = one_line(c.text[r.mention[0] : r.mention[1]])
                if r.scope == "external":
                    words += f" (in {one_line(r.instrument)})" if r.instrument else " (elsewhere)"
                elif r.status == "missing":
                    words += " (not found in this contract)"
                out[words] = None
        return list(out)[:40]

    @staticmethod
    def _terms_in(c: Contract, start: int, end: int) -> list[str]:
        names = {d.id: one_line(d.term) for d in c.terms.definitions}
        used = (names[u.definition] for u in c.terms.uses if start <= u.start < end)
        return list(dict.fromkeys(used))[:60]

    @staticmethod
    def _definitions(c: Contract, term: str) -> list[Definition]:
        wanted = one_line(term).casefold().strip("\"'\u201c\u201d")
        found = [d for d in c.terms.definitions if one_line(d.term).casefold() == wanted]
        if found:
            return found
        stems = _stem(wanted)
        return [d for d in c.terms.definitions if _stem(one_line(d.term).casefold()) == stems]

    def _definition(self, c: Contract, d: Definition) -> Item:
        scope = next((k for k in c.terms.clauses if k.id == d.scope), None)
        return c.quote(*d.body, longest=3_000) | lean(
            only_for=scope.full if scope else None,
            defined_in=one_line(d.instrument),
            uses_terms=[t for t in self._terms_in(c, *d.body) if t != one_line(d.term)],
        )

    @staticmethod
    def _deadline(c: Contract, e: TimelineEntry) -> Item:
        out = c.quote(e.start, e.end) | lean(starts_from=one_line(e.trigger) if e.trigger else None)
        if e.due is None:
            return out | lean(no_date=one_line(e.missing or ""))
        return out | lean(
            date=e.due.date.isoformat(),
            date_is=e.meaning,
            range_start=e.window_start.date.isoformat() if e.window_start else None,
            steps=[one_line(s) for s in e.due.steps],
            check=[one_line(d) for d in e.due.doubts],
        )

    @staticmethod
    def _quote(c: Contract, q: Quote) -> Item:
        return c.quote(q.span.start, q.span.end)

    @staticmethod
    def _called(c: Contract, names: Sequence[str]) -> list[str]:
        """Add to each name what the contract calls that party."""
        roles = {p.label: p.attrs.get("aliases", ()) for p in c.graph.nodes("party")}
        return [
            one_line(f"{name} ({roles[name][0]})" if roles.get(name) else name) for name in names
        ]

    def _duty(self, c: Contract, m: Match) -> Item:
        def words(quotes: Sequence[Quote], shortened: list[list[int]] | None = None) -> list[str]:
            result = []
            for quote in quotes:
                text, clipped = cut(one_line(quote.text), 300)
                result.append(text)
                if clipped and shortened is not None:
                    shortened.append([quote.span.start, quote.span.end])
            return result

        shortened: list[list[int]] = []
        amounts = words(m.amounts, shortened)
        return (
            {"kind": m.kind}
            | lean(who=self._called(c, m.who))
            | self._quote(c, m.quote)
            | lean(
                matched_action=self._quote(c, m.matched_action) if m.matched_action else None,
                matched_instalments=[self._quote(c, row) for row in m.matched_instalments],
                price_review=self._quote(c, m.price_review) if m.price_review else None,
                related=[self._quote(c, quote) for quote in m.related],
                time_limits=words(m.deadlines),
                condition_times=[
                    {
                        "kind": period.kind,
                        "time": self._quote(c, period.quote),
                        "context": self._quote(c, period.context),
                    }
                    for period in m.condition_times
                ],
                amounts=amounts,
                shortened_amounts=shortened,
                conditions=words(m.conditions),
                exceptions=words(m.exceptions),
                gives_way_to=[one_line(q.clause) for q in m.gives_way_to if q.clause],
                notes=[one_line(n) for n in m.notes],
                follows=[self._remedy(c, x) for x in m.consequences if x.stated],
                may_follow=[
                    *(self._remedy(c, x) for x in m.consequences if not x.stated),
                    *(self._quote(c, q) for q in m.look_at),
                ][:5],
            )
        )

    def _remedy(self, c: Contract, x: Consequence) -> Item:
        return self._quote(c, x.quote) | lean(who=self._called(c, x.who))

    @staticmethod
    def _counts(result: Comparison) -> Item:
        return {
            "changes": len(result.substantive),
            "of_those_unexplained": len(result.unexplained),
            "neutral": len(result.neutral),
        }

    @staticmethod
    def _change(old: Contract, new: Contract, group: Sequence[Change]) -> Item:
        change = group[0]

        def side(c: Contract, place: object, clause: object) -> Item | None:
            start, end = getattr(place, "start", None), getattr(place, "end", None)
            if start is None or end is None:
                return None
            shown = c.quote(start, end)
            around = getattr(clause, "start", None), getattr(clause, "end", None)
            if len(shown["quote"]) < 60 and around[0] is not None and around[1] is not None:
                # A changed number says little without its sentence.
                before = one_line(c.text[max(around[0], start - 100) : start])
                after = one_line(c.text[end : min(around[1], end + 100)])
                if before or after:
                    shown["around"] = f"{before} [{shown['quote']}] {after}".strip()
            shown.pop("clause", None)
            return shown

        return lean(
            what=title(change.kind),
            summary=cut(one_line(change.summary), 400)[0],
            old_clause=one_line(change.old_clause.name) if change.old_clause else None,
            new_clause=one_line(change.new_clause.name) if change.new_clause else None,
            old=side(old, change.old, change.old_clause),
            new=side(new, change.new, change.new_clause),
            effects=dict(change.effects),
            unexplained=None if change.explained else True,
            neutral=None if change.substantive else True,
            same_change_in=len(group) if len(group) > 1 else None,
        )

    @staticmethod
    def _check(c: Contract, quote: str, text: str, places: Sequence[int]) -> Item:
        pieces = [bare for part in _GAP.split(quote) if (bare := _bare(part)[0].strip())]
        shown = cut(one_line(quote), 200)[0]
        if not pieces:
            return {"asked": shown, "found": False}
        if len(pieces) > _MOST_PIECES:
            raise RefusedError(f'a quote may have at most {_MOST_PIECES} pieces around "..."')
        found = [[m.span() for m in _whole(piece).finditer(text)] for piece in pieces]
        if len(pieces) == 1 and found[0]:
            at, after = found[0][0]
            where = c.quote(places[at], places[after - 1] + 1)
            return {"asked": shown, "found": True} | lean(
                at=where["at"],
                clause=where.get("clause"),
                page=where.get("page"),
                times=len(found[0]) if len(found[0]) > 1 else None,
            )
        ways = [[(places[a], places[b - 1] + 1) for a, b in way] for way in _ways(found)]
        if len(pieces) > 1 and ways:
            together = next((way for way in ways if _one_passage(c, way)), None)
            spans = together or ways[0]
            parts = [c.quote(a, b) for a, b in spans]
            between = (c.text[a[1] : b[0]] for a, b in pairwise(spans))
            return {"asked": shown, "found": True if together else "in pieces"} | lean(
                at=[p["at"] for p in parts],
                clause=", ".join(dict.fromkeys(p["clause"] for p in parts if "clause" in p)),
                page=parts[0].get("page"),
                left_out=[cut(one_line(words), 300)[0] for words in between],
                warning=None
                if together
                else "These pieces are not one passage. Joined, they may say what the contract "
                "does not. Quote them apart, each with its own clause.",
            )
        near = c.search.search(c.document, quote[:2_000], limit=1)
        return {"asked": shown, "found": False} | lean(
            closest=c.quote(near[0].span.start, near[0].span.end) if near else None
        )


def _ways(found: Sequence[Sequence[tuple[int, int]]]) -> list[list[tuple[int, int]]]:
    """Return the closest ways to find pieces one after the other, the closest first."""
    starts = [[a for a, _ in spans] for spans in found]
    ways: list[list[tuple[int, int]]] = []
    for first in found[0]:
        way = [first]
        for spans, begins in zip(found[1:], starts[1:], strict=True):
            index = bisect_left(begins, way[-1][1])
            if index == len(spans):
                break
            way.append(spans[index])
        if len(way) < len(found):
            break  # and later ones end too soon as well
        ways.append(way)
    return nsmallest(20, ways, key=lambda way: way[-1][1] - way[0][0])


def _one_passage(c: Contract, spans: Sequence[tuple[int, int]]) -> bool:
    """Whether pieces stand close together, in one clause or in a clause and its sub-clause."""
    length = spans[-1][1] - spans[0][0]
    whole = c.place_of(spans[0][0], spans[-1][1])
    if length > (_LONGEST_PASSAGE if whole else _LONGEST_UNNUMBERED):
        return False
    return whole in {c.place_of(a, b) for a, b in spans}


def _whole(piece: str) -> re.Pattern[str]:
    """Match whole words and numbers only, so that "10 days" is not found in "110 days"."""
    before = r"(?<!\w)(?<!\d[.,])" if piece[0].isalnum() else ""
    after = r"(?!\w)(?![.,]\d)" if piece[-1].isalnum() else ""
    return re.compile(before + re.escape(piece) + after)


def _bare(text: str) -> tuple[str, list[int]]:
    """Return text with plain quote marks and single spaces, and where each character was."""
    out: list[str] = []
    places: list[int] = []
    for index, char in enumerate(visible(text).translate(_QUOTE_MARKS)):
        if char.isspace():
            if out and out[-1] == " ":
                continue
            char = " "  # noqa: PLW2901
        out.append(char)
        places.append(index)
    return "".join(out), places


def _stem(words: str) -> str:
    return re.sub(r"(?:ies|y|s)\b", "", words)


def _alike(name: str, term: str) -> bool:
    return bool(content(name) & content(term))
