# ruff: noqa: PLC0415, PLR0915, RUF001
"""Puts the parts together: everything in one text, in order, tied to what it means."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter

from lexnext.scanning import Scanner

from ._cases import Cases, is_nested, nest_start
from ._courts import find_courts
from ._laws import Laws
from ._ref import Ref, read_sections, section_pinpoint

#: No reference holds more white space than this in one place.
_GAP = 64
_LONG_GAP = re.compile(rf"\s{{{_GAP + 1},}}")
_ID = Scanner(
    r"(?<![\w.])(?:[Ii]d\s?\.(?!\s{0,2}(?:[Nn]o|[Nn]r|[Nn]umber|[Cc]ard)\b)|[Ii]bid\b\s?\.?)"
)
_PARTY = re.compile(
    r"\b(?:[Pp]laintiff|[Dd]efendant|[Pp]etitioner|[Rr]espondent|[Aa]ppellant|[Aa]ppellee)\b"
)
_SUPRA = Scanner(r"\b[Ss]upra\b(?![-\u2010\u2011][A-Za-z])")
_ID_PIN = re.compile(
    r"\s*,?\s*(?:at\s+)(?:pp?\.\s*)?(?P<page>\*?\d{1,5})(?P<more>\s?[-–]\s?\d{1,5})?"
)
_ID_SECTION = re.compile(r"\s*,?\s*(?:at\s+)?§§?\s*(?=\d)")
_ID_SUB = re.compile(r"\s*,?\s*(?:at\s+)?(?P<subs>(?:\([A-Za-z0-9]{1,4}\))+)")
_RECORD = re.compile(
    r"\((?:[Ss]ee\s+(?:also\s+|id\.;\s+)?)?(?:R|Tr|App|Ex|Dkt|Doc|Compl|Def|Pl|Resp|Pet|JA|J\.A|Aff|Dep|Decl|Br|Mot|ECF|D\.I|Record)[a-z'’]*\.?(?:['’]s\s)?\s?[^()]{0,60}\d"
    r"|\b(?:Tr|App|Compl|Dep|Dkt|Doc|Br)\.\s(?:at\s|¶\s?|No\.\s)?\d|\bDeposition\b|\bECF\s+No|\bSta?te?me?n?t\.\s¶|\b(?:Restatement|Webster)"
)


def find(text: str, *, only_cases: bool = False, locale: str = "") -> list[Ref]:
    """Every US legal reference in ``text``, in order, without overlaps.

    With ``only_cases`` the other references may be missing.
    """
    gaps = [(m.start() + _GAP, m.end()) for m in _LONG_GAP.finditer(text)]
    if not gaps:
        return _find(text, only_cases=only_cases, locale=locale)
    # Patterns that allow white space would try every length of a long run, so runs are shortened.
    pieces, places, removed, last = [], [], [], 0
    gone = 0
    for start, end in gaps:
        pieces.append(text[last:start])
        places.append(start - gone)
        gone += end - start
        removed.append(gone)
        last = end
    refs = _find("".join(pieces) + text[last:], only_cases=only_cases, locale=locale)

    def original(pos: int) -> int:
        i = bisect_left(places, pos)
        return pos + (removed[i - 1] if i else 0)

    for ref in refs:
        ref.start = original(ref.start + 1) - 1
        ref.end, ref.reach = original(ref.end), original(ref.reach)
    return refs


def _find(text: str, *, only_cases: bool = False, locale: str = "") -> list[Ref]:
    cases = Cases(text)
    if only_cases and not cases.refs and not _SUPRA.search(text) and not _ID.search(text):
        return []  # as in most contracts. Otherwise the laws matter: "id." may mean one of them.
    strong = sum(1 for r in cases.refs if r.kind == "case")
    opinion = (
        strong >= 2
        or (strong == 1 and "Agreement" not in text)
        or (
            "Agreement" not in text
            and (("Court" in text and bool(_ID.search(text))) or len(_PARTY.findall(text)) > 1)
        )
        or len(_PARTY.findall(text)) > max(3, text.count("Agreement"))
    )
    places = Counter(
        r.jurisdiction
        for r in cases.refs
        if re.fullmatch(r"us-[a-z]{2}", r.jurisdiction) and not r.history
    )
    home = max(places, key=lambda p: (places[p], p)) if places else ""
    laws = Laws(text, opinion=opinion, home=home, locale=locale)
    supras = []
    for m in _SUPRA.finditer(text):
        ref = Ref(m.start(), m.end(), "case", "supra", form="supra", raw_score=0.9)
        ref.reach = ref.end
        ref.nested = is_nested(text, ref.start)
        cases.supra(ref)
        supras.append(ref)
    laws.refs = [
        r for r in laws.refs if not any(a <= r.start and r.end <= b for a, b in cases.names)
    ]
    for ref in laws.refs:
        ref.nested = is_nested(text, ref.start)
    refs = _merge([*cases.refs, *supras], [*laws.refs, *find_courts(text)])
    _ids(text, refs, cases)
    cases.finish()
    for ref in refs:
        if ref.form == "id" and ref.antecedent is not None and ref.kind == "case":
            _copy_case(ref, ref.antecedent)
    refs.sort(key=lambda r: (r.start, -r.end))
    return refs


def _merge(first: list[Ref], second: list[Ref]) -> list[Ref]:
    """Drop what overlaps something found by a surer rule."""
    first = sorted(first, key=lambda r: r.start)
    starts = [r.start for r in first]
    kept = list(first)
    for ref in second:
        i = bisect_left(starts, ref.end)
        clash = [r for r in first[max(0, i - 3) : i] if r.end > ref.start]
        if not clash:
            kept.append(ref)
        elif all(r.kind == "other" or r.fields.get("reporter") in _LAW_BOOKS for r in clash):
            kept = [r for r in kept if r not in clash]
            kept.append(ref)
    kept.sort(key=lambda r: (r.start, -r.end))
    return kept


_LAW_BOOKS = frozenset({"Stat.", "Fed. Reg.", "C.F.R.", "U.S.C."})


def _ids(text: str, refs: list[Ref], cases: Cases) -> None:
    marks = []
    for m in _ID.finditer(text):
        i = bisect_left(refs, m.start(), key=lambda r: r.start)
        if i and refs[i - 1].end > m.start():
            continue
        ref = Ref(m.start(), m.end(), "case", "id", form="id")
        ref.reach = ref.end
        ref.nested = is_nested(text, m.start())
        marks.append(ref)
    done = refs[:]
    for ref in marks:
        i = bisect_left(done, ref.start, key=lambda r: r.start)
        _resolve_id(text, ref, done[:i], cases)
        done.insert(i, ref)
    refs[:] = done


def _resolve_id(text: str, ref: Ref, before: list[Ref], cases: Cases) -> None:
    ref.status = "unresolved"
    page = _ID_PIN.match(text, ref.end)
    section = _ID_SECTION.match(text, ref.end)
    sub = None if section else _ID_SUB.match(text, ref.end)
    opened = nest_start(text, ref.start) if ref.nested else -1
    target = None
    for other in reversed(before[-60:]):
        if other.kind in ("court", "other") or other.form in ("named", "relative") or other.history:
            continue
        if other.rule_id in ("constitution", "rule.sec") or (
            other.kind == "rule" and ref.start - other.end > 40
        ):
            continue
        if other.nested and not (opened >= 0 and other.start > opened):
            continue
        if section and other.kind != "legislation":
            continue
        if page and other.kind in ("legislation", "rule") and other.form != "id":
            continue
        target = other
        break
    if target is None:
        return
    gap = text[target.end : ref.start]
    if page and text[page.end() : page.end() + 1] in ("a", "b"):  # "at 311a" is an appendix
        return
    if (
        target.status == "unresolved"
        and target.form != "id"
        and target.id is None
        and id(target) not in cases.of
    ):
        return
    if target.form in ("id", "supra") and target.status == "unresolved":
        return
    if len(gap) > 60 and _RECORD.search(gap):
        ref.raw_score = 0.5
        return
    case = cases.of.get(id(target))
    if page and case and case.keys:
        number = int(page["page"].lstrip("*"))
        pages = [p for _, _, p in case.keys]
        if not any(p <= number <= p + 400 for p in pages) and number > 60:
            earlier = next(
                (
                    o
                    for o in reversed(before[-60:])
                    if (c := cases.of.get(id(o)))
                    and c is not case
                    and any(p <= number <= p + 150 for _, _, p in c.keys)
                ),
                None,
            )
            if earlier is None:
                return
            target, case = earlier, cases.of[id(earlier)]
            ref.raw_score = 0.7
    ref.antecedent = target
    ref.status = "resolved"
    ref.raw_score = min(ref.raw_score, 0.95 if len(gap) < 600 else 0.85)
    if page:
        ref.fields["pin"] = page["page"] + (re.sub(r"\s", "", page["more"]) if page["more"] else "")
    if case:
        cases.of[id(ref)] = case
        case.refs.append(ref)
        return
    ref.kind = target.kind
    _copy_law(ref, target)
    if section:
        items = read_sections(text, section.end())
        if items and target.work_id and target.work_id.startswith("uslm:/us/usc/"):
            from ._laws import fill_usc

            fill_usc(ref, target.work_id.rsplit("/t", 1)[1], items[0].number, items[0].subs)
    elif sub and target.id:
        subs = tuple(re.findall(r"\(([^()]+)\)", sub["subs"]))
        base = dict(target.pinpoint).get("section")
        if base and f"/s{base}" in target.id:
            ref.id = target.id.split(f"/s{base}")[0] + f"/s{base}" + "".join(f"/{s}" for s in subs)
            ref.pinpoint = section_pinpoint(base, subs)


def _copy_law(ref: Ref, source: Ref) -> None:
    ref.id, ref.work_id, ref.pinpoint = source.id, source.work_id, source.pinpoint
    ref.jurisdiction, ref.title, ref.url = source.jurisdiction, source.title, source.url
    if ref.id is None:
        ref.status = source.status
        ref.candidates = source.candidates


def _copy_case(ref: Ref, source: Ref) -> None:
    if ref.id is None and ref.status == "resolved":
        ref.id, ref.work_id, ref.title = source.id, source.work_id, source.title
        if ref.id is None:
            ref.status = "unresolved"
