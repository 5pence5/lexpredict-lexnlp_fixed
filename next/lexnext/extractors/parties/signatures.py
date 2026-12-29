# SPDX-License-Identifier: MIT
# ruff: noqa: E501, PLR0915, RUF001 - long patterns, and dashes and quotes as contracts print them
"""Reading who signs for each party.

Filed contracts often lose their column layout, so two signature blocks can
arrive as "ACME, INC. BETA LLC By: /s/ A By: /s/ B Name: A Name: B". The reader
turns the area into a list of events (party heading, signature, name, title) and
deals the n-th event of a kind to the n-th heading of the group. That reads both
stacked and side-by-side blocks.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right, insort
from collections import Counter
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import accumulate, pairwise

from lexnext.scanning import may_have_words

from .identity import CompanyNames
from .introduction import Draft, clean
from .legal_forms import FORM_RE, name_key, strip_form
from .names import PERSON_RE, has_form, looks_organisational, read_name
from .records import Alias, PartyKind, Signatory
from .roles import is_role

_ZONE = re.compile(
    r"(?i:\bin\s+witness\s*,?\s+(?:whereof|hereof)|\bin\s+witness\s+of\s+(?:which|the)|\bas\s+witness\s+the\s+hands|\baccepted\s+and\s+agreed|\bagreed\s+and\s+accepted|\bhave\s+caused\s+this\b"
    r"|\bthe\s+(?:parties|undersigned)\s+(?:hereto\s+)?(?:have|has)\s+(?:duly\s+)?(?:executed|signed|caused)|\bif\s+the\s+foregoing\b)|\b(?:SIGNED|Signed|EXECUTED|Executed|AGREED|Agreed)\s+(?i:for|on\s+behalf|by|as\s+a\s+deed|to|this|and)\b"
    r"|\b(?:By|BY)\s*:(?=[^:]{0,120}\b(?:Name|NAME|Title|TITLE|Its|By|BY)\s*:)"
)
_LABEL = re.compile(
    r"(?P<sign>(?<![\w])(?:By|BY|Per|PER|Signature|SIGNATURE|Signed|Sign)\s*:|(?<![\w])(?:By|BY)(?=\s{2,}|\s*_|\s*/s/|\s*\n)|(?<!\w)/?[sS]/(?=\s*[A-Z])|(?<!\w)/s(?=\s+[A-Z]))"
    r"|(?P<name>(?<![\w])(?:(?:Print(?:ed)?\s+)?Name|NAME|PRINT(?:ED)?\s+NAME)(?:\s*\([^)]{0,20}\))?(?:\s*:|(?=\s{2,})))"
    r"|(?P<title>(?<![\w])(?:Title|TITLE|Tilte|Its|ITS|Position|Capacity)(?:\s*:|(?=\s{3,})))"
    r"|(?P<other>(?<![\w])(?:Date|DATE|Dated|DATED|Address|Witness|WITNESS|Attest|ATTEST|Attention|Fax|Tel|Telephone|Email|E-mail|Phone|Source|SOURCE|(?i:Acceptance(?=\s+by\s)))\b\s*:?)"
)
_TITLE = re.compile(
    r"(?:(?:Senior|Executive|Sr\.?|Exec\.?|Group|Assistant|Asst\.?|Associate|Managing|General|Chief|Corporate|Co-|Regional|Global|Founding|First|Interim|Acting|Deputy|Sole|Authorized|Authorised|Duly\s+Authorized)[\s\-]*)*"
    r"(?:Vice[\s\-]+President|President|V\.?P\.?|S\.?V\.?P\.?|E\.?V\.?P\.?|CEO|C\.E\.O\.|CFO|COO|CTO|Officer|Chairman|Chairwoman|Chair|Director|Manager|Secretary|Treasurer|Partner|Member|Signatory|Counsel|Principal|Owner|Trustee|Representative|Controller|Founder|"
    r"Executive|Head)\b"
    r"(?:(?:\s*[,/&\-–]\s*|\s+(?:and|of|for)\s+|\s+)(?:(?:the|of|and|for)\s+)?[A-Z&][\w&.]*){0,8}",
)
_GARBAGE = re.compile(r"^[\s_\-–—.*:;,\[\]()/]+|[\s_\-–—*:;,\[\](/]+$")
_NOT_NAME = re.compile(
    r"(?i)\b(?:agreement|exhibit|page|signature|company|title|date|schedule|agreed|accepted|authorized|authorised|president|officer|director|chairman|manager|inc|llc|corporation|limited|ltd|secretary|confidential|"
    r"article|section|source|vice|counsel|treasurer|name|address|attachment|witness|parties|party|annex|appendix|seal|chief|executive|general|partner|member|by|acting|regional|divisional|representative)\b"
)


_ANNEX = re.compile(
    r"\n\s*(?:EXHIBIT|SCHEDULE|APPENDIX|ANNEX|ATTACHMENT|Exhibit|Schedule|Appendix|Annex|Attachment)\s+(?:[A-Z]|\d{1,2}|[IVX]+)\b(?!\s*\n?\s*(?:signature|Signature))"
)


# A lawyer who approves the form, or a notary, signs for no party.
_OFFICIAL = re.compile(
    r"(?i)\n\s*(?:approved\s+as\s+to\s+(?:legal\s+)?(?:form|legality)|subscribed\s+and\s+sworn)\b"
)


@dataclass(slots=True)
class _Slip:
    signed: tuple[str, int, int] | None = None
    printed: tuple[str, int, int] | None = None
    title: str | None = None


@dataclass(slots=True)
class _Head:
    party: int
    start: int
    end: int
    full: bool = False
    slips: list[_Slip] = field(default_factory=list)


@lru_cache(2)
def _cues(text: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return where phrases that come with signatures begin, and each "/s/"."""
    return (
        tuple(m.start() for m in _ZONE.finditer(text)),
        tuple(m.start() for m in re.finditer(r"/[sS]/", text)),
    )


def find_zones(text: str, drafts: list[Draft]) -> list[tuple[int, int]]:
    """Find the passages where the parties sign."""
    floor = max((d.end for d in drafts if d.source == "introduction"), default=0)
    zones: list[tuple[int, int]] = []
    phrases, slashes = _cues(text)
    cues = [at for at in phrases if at >= floor]
    for at in slashes:
        near = bisect_left(cues, at - 900) < bisect_right(cues, at)
        if at >= floor + 250 and not near:
            insort(cues, at - 250)
    # The names stand above the signature line.
    cues = [max(floor, c - 160) if text[c : c + 2].lower() == "by" else c for c in cues]
    for start in sorted(cues):
        body = text[start : start + 4000]
        if not re.search(
            r"(?:\b(?:By|BY|Name|NAME|Title|TITLE|Per|Its)\b\s*:?|/[sS]/|_{4,})", body
        ):
            continue
        end = start + len(body)
        # What follows the signatures is usually a schedule, which only looks like more of them.
        if official := _OFFICIAL.search(text, start + 60, end):
            end = official.start()
        for heading in _ANNEX.finditer(text, start + 60, end):
            if re.search(
                r"/[sS]/|\b(?:By|BY|Name|NAME|Title|TITLE)\s*:", text[start : heading.start()]
            ):
                end = heading.start()
                break
        if zones and start <= zones[-1][1]:
            zones[-1] = (zones[-1][0], max(zones[-1][1], end))
        else:
            zones.append((start, end))
    return zones


def _surface_patterns(text: str, drafts: list[Draft]) -> list[tuple[re.Pattern[str], int]]:
    shared = Counter(a.text for d in drafts for a in d.aliases)
    out = []
    for i, draft in enumerate(drafts):
        forms: list[str] = []
        if draft.name:
            forms += [draft.name, strip_form(draft.name)]
        forms += [a.text for a in draft.aliases if shared[a.text] == 1]
        for form in sorted(set(forms), key=len, reverse=True):
            if len(form) < 2:
                continue
            words = re.findall(r"[\w&'’\-]+", form)
            if not words or not may_have_words(text, words):
                continue
            core = r"[\s,.()/]+".join(map(re.escape, words))
            flags = re.I if draft.name and len(form) > 3 else 0
            out.append((re.compile(rf"(?<![\w]){core}(?![\w])", flags), i))
    return out


def _heads(text: str, start: int, end: int, drafts: list[Draft]) -> list[_Head]:
    found: list[_Head] = []
    companies = CompanyNames(drafts)
    for pattern, party in _surface_patterns(text, drafts):
        for match in pattern.finditer(text, start, end):
            a, b = match.span()
            if resolved := companies.resolve(text, a, b):
                if resolved.parties != (party,):
                    continue
                b = resolved.end
            found.append(_Head(party, a, b, full=b > match.end()))
    found.sort(key=lambda h: (h.start, -(h.end)))
    kept: list[_Head] = []
    for head in found:
        if kept and head.start < kept[-1].end:
            continue
        before = text[max(start, head.start - 45) : head.start]
        after = text[head.end : head.end + 60]
        label = text[head.start : head.end]
        draft = drafts[head.party]
        full = head.full or (
            bool(re.match(r"[\s,.]*(?:\([A-Z][a-z]+\)[\s,]*)?" + FORM_RE.pattern, after))
            and draft.kind != "individual"
            and draft.name is not None
        )
        full = full or (
            bool(draft.name)
            and re.sub(r"\W", "", label).lower() == re.sub(r"\W", "", draft.name or "").lower()
        )
        line_start = bool(
            re.search(r"(?:\n|\s{3,}|^)\s*(?:\(?\w\)\s*)?(?:(?:THE|The|FOR|For)\s+)?$", before)
        )
        colon = bool(re.match(r"\s*:", after))
        behalf = bool(
            re.search(r"(?i)\b(?:on\s+behalf\s+of|for|by)\s*:?\s*(?:the\s+)?$", before)
        ) and not re.search(r"(?i)executed\s+by\s*$", before)
        by = bool(
            re.search(
                r"(?:\bBy|\bBY|\bPer|\bName|\bNAME|/[sS]/|\bITS|\bIts)\s*:?[\s_\-]*(?:/[sS]/\s*)?$",
                before,
            )
        )
        person = draft.kind == "individual"
        if by and not person:
            continue
        if by and kept and drafts[kept[-1].party].kind != "individual":
            between = text[kept[-1].end : head.start]
            if len(between) < 40 and re.fullmatch(
                r"[\s,.:_\-]*(?:By:?|BY:?|Name:?)?[\s:]*/[sS]/\s*", between
            ):
                continue  # signs for the company just named
        if re.search(r"(?i)(?:source|to|with|between|of)\s*:?\s*$", before) and not behalf:
            continue
        if re.match(
            r"(?:['’]s\b|\s+(?:shall|will|has|have|is|may|and\s+[A-Z][a-z]+\s+have|agrees?|signature)\b|,?\s+\d{1,2}-[KQ])",
            after,
        ):
            continue
        sentence = re.search(
            r"(?i)\bwitness\b[^.:]*$", text[max(start, head.start - 600) : head.start]
        )
        by_next = bool(
            re.match(
                r"[\s,.:]*(?:\([^)]{0,80}\)\s*)?(?:(?:an?|a)\s[^:]{0,80}?)?(?:By|BY|Per|/[sS]/|Name|Signature|_{3,}|/s)",
                after + text[head.end + 60 : head.end + 120],
            )
        )
        if sentence and not (label.isupper() and full) and not (behalf and by_next):
            continue
        if full or line_start or colon or behalf or by_next or person or label.isupper():
            head.full = full
            kept.append(head)
    return sorted([*kept, *_other_heads(text, start, end, drafts, kept)], key=lambda h: h.start)


def _resemble(a: str, b: str) -> bool:
    """Return whether two names differ by a few letters at most."""
    if a == b:
        return bool(a)
    # The ratio is twice the letters in common for all letters of both, so length settles most.
    if 2.0 * min(len(a), len(b)) / (len(a) + len(b)) < 0.86:
        return False
    return SequenceMatcher(None, a, b).ratio() >= 0.86


def _other_heads(
    text: str, start: int, end: int, drafts: list[Draft], known: list[_Head]
) -> list[_Head]:
    """Find headings with a company name that no party has, to keep the columns in step.

    A name spelled a little differently from the introduction still counts as the party's.
    """
    out: list[_Head] = []
    names = [name_key(d.name or "") for d in drafts]
    for form in FORM_RE.finditer(text, start, end):
        clip = max(
            [start, form.start() - 90, *(h.end for h in [*known, *out] if h.end <= form.start())]
        )
        lead = re.search(
            r"(?:\(?[A-Z0-9][\w.&'’\-]*\)?[ ,]\s?|&\s|of\s){1,7}$", text[clip : form.start()]
        )
        if lead is None:
            continue
        a, b = form.start() - len(lead[0]), form.end()
        label = re.split(
            r"(?:Title|Name|By|Its|Date|WHEREOF|Officer|President|Director|Manager|Secretary|Chairman|CEO|CFO)[:,.]?\s",
            text[a:b],
        )[-1]
        a = b - len(label)
        if (
            any(h.start < b and a < h.end for h in [*known, *out])
            or len(label.split()) < 2
            or re.search(r"(?i)\bsignature\s+page\b|\d\.\d", label)
        ):
            continue
        before = text[max(start, a - 30) : a]
        if re.search(
            r"(?i)(?:\bby|\bper|name|source|/s/|\bits|\bof|\bto|\bwith)\s*:?[\s_\-]*$", before
        ) or re.match(r",?\s+(?:\d{1,2}-[KQ]|S-\d|its\b)", text[b : b + 14]):
            continue
        if (
            re.search(r"[a-z,]\s$", before)
            and not any(h.end >= a - 6 and h.end <= a for h in [*known, *out])
            and not re.search(
                r"(?:Officer|President|Director|Manager|Secretary|Chairman|Counsel|Signatory)\s$",
                before,
            )
        ):
            continue  # part of a sentence
        squashed, ending = name_key(label)
        candidates = []
        for i, (core, legal) in enumerate(names):
            if legal and ending and legal != ending:
                continue
            if _resemble(core, squashed):
                candidates.append(i)
        party = candidates[0] if len(candidates) == 1 else -1
        out.append(_Head(party, a, b, full=True))
    return out


def _tidy_runs(text: str, heads: list[_Head], edges: list[int]) -> list[_Head]:
    """Within each run of headings with no signature between, drop labels that repeat a full name."""
    out: list[_Head] = []
    run: list[_Head] = []

    def close() -> None:
        named = {h.party for h in run if h.full}
        seen: set[int] = set()
        for head in run:
            if (head.party in seen and head.party >= 0) or (
                named and not head.full and (head.party in named or not _is_heading(text, head))
            ):
                continue
            seen.add(head.party)
            out.append(head)

    for head in heads:
        if run and bisect_left(edges, run[-1].end) < bisect_left(edges, head.start):
            close()
            run = []
        run.append(head)
    close()
    return out


def _is_heading(text: str, head: _Head) -> bool:
    return bool(re.match(r"\s*(?::|\n|\s{3})", text[head.end : head.end + 5]))


def _value(text: str, start: int, end: int) -> str:
    raw = text[start:end]
    raw = raw.lstrip(" \t\n_-–—")
    raw = re.split(r"\n|\s{3,}|_{3,}|-{3,}", raw, maxsplit=1)[0]
    return _GARBAGE.sub("", clean(re.sub(r"/[sS]/", "", raw)))


def _person(text: str, start: int, end: int) -> tuple[str, int, int] | None:
    window = text[start:end]
    skip = re.match(r"(?:[\s_\-–—:\"“]|/[sS]/|/s|\[|\()*(?:(?:By|BY)\s*:\s*)?", window)
    offset = start + (skip.end() if skip else 0)
    match = PERSON_RE.match(text, offset, end)
    if not match:
        return None
    value = match[0]
    # Drop a job title that runs on from the name.
    title = _TITLE.search(value)
    if title and title.start() > 0:
        value = value[: title.start()]
    stop = _NOT_NAME.search(value)
    if stop:
        value = value[: stop.start()]
    value = re.split(r"\n|\s{3,}|_{2,}", value)[0].rstrip(" ,-/")
    words = value.split()
    # "Jane Doe Jane Doe": signature followed by the printed name.
    half = len(words) // 2
    if (
        half
        and len(words) % 2 == 0
        and [w.lower() for w in words[:half]] == [w.lower() for w in words[half:]]
    ):
        value = " ".join(words[:half])
    if len(value.split()) < 2 or has_form(value) or len(value) > 48:
        return None
    return clean(value), offset, offset + len(value)


def _titled(value: str) -> str | None:
    value = re.split(
        r"\s+(?:Date|DATE|By|Name|NAME|Source|SOURCE|Exhibit|EXHIBIT|Page|Signature|[Ss]chedule|SCHEDULE)\b|\s*[\[│|]|\s\d",
        value,
    )[0].strip(" ,;:_-")
    value = re.split(
        r"\s+(?:LICENSORS?|LICENSEES?|ACKNOWLEDGED|AGREED|ACCEPTED|WITNESS|SUPPLIER|CUSTOMER|CLIENT|COMPANY|DISTRIBUTOR|Title|TITLE"
        r"|(?:January|February|March|April|May|June|July|August|September|October|November|December)\b)(?!\w)",
        value,
    )[0]
    value = re.sub(r"^(.{4,}?)\s+\1$", r"\1", value)
    if re.fullmatch(r"(?i)individual(?:\s+capacity)?|title(?:/position)?|name|date", value):
        return None
    if not value or len(value) > 90 or not re.search(r"[A-Za-z]{2}", value):
        return None
    return value


def _stop_at_name(value: str, drafts: list[Draft]) -> str:
    """Cut a title where the next party's heading runs on from it."""
    for draft in drafts:
        for form in (draft.name, strip_form(draft.name) if draft.name else None):
            if form and len(form) > 3 and (at := value.lower().find(form.lower())) > 0:
                value = value[:at]
    tail = FORM_RE.search(value)
    if tail and re.search(r"[A-Z]{3,}", value) and not value.isupper():
        caps = re.search(r"\s[A-Z][A-Z&.,]+(?:\s+[A-Z&.,]+)*\s*$", value[: tail.end()])
        if caps:
            value = value[: caps.start()]
    return value.strip(" ,;")


def _read_all_signatures(text: str, drafts: list[Draft]) -> dict[int, list[Signatory]]:
    """Return the signatories of each party, by position in ``drafts``."""
    best: dict[int, list[Signatory]] = {}
    for start, end in find_zones(text, drafts):
        for party, people in _read_zone(text, start, end, drafts).items():
            known = best.setdefault(party, [])
            if not known:
                known.extend(people)
    if not best:
        best = _plain_blocks(text, drafts)
    return best


_JOB_WORD = r"(?:Managing\s|Company\s|Sole\s)?(?:Director|Secretary|President|Manager|Chairman|Partner|Attorney|Trustee)"
_WITNESS = re.compile(
    r"(?i)\b(?:witnessed\s+by|in\s+the\s+presence\s+of)\s*:?[\s._]*(?:name\s*:\s*)?\(?$"
)
# "EXECUTED as a deed by HARBOUR MILLS LIMITED acting by / Hugh Lane, Director"
_ACTING_BY = re.compile(
    rf"\s+acting\s+by\s*:?\s+(?P<who>[A-Z][\w.'’\-]+(?:\s[A-Z][\w.'’\-]*){{1,3}}),\s(?P<job>{_JOB_WORD})"
)


def read_signatures(text: str, drafts: list[Draft]) -> dict[int, list[Signatory]]:
    """Return who signs for each draft, without the witnesses."""
    found = {
        party: [s for s in people if not _WITNESS.search(text[max(0, s.start - 60) : s.start])]
        for party, people in _read_all_signatures(text, drafts).items()
    }
    for index, draft in enumerate(drafts):
        if found.get(index) or not draft.name:
            continue
        for match in re.finditer(re.escape(draft.name), text):
            if acting := _ACTING_BY.match(text, match.end()):
                found[index] = [Signatory(acting["who"], *acting.span("who"), acting["job"])]
    return {party: people for party, people in found.items() if people}


_SIGNING = re.compile(
    r"(?m)^[ \t]*(?:(?:SIGNED|Signed|AGREED|Agreed|EXECUTED|Executed)\b[^\n]{0,60}|(?i:in\s+witness\s+whereof)\b[^\n]*)$"
)
_JOB = re.compile(
    rf"(?:{_TITLE.pattern}|(?:[A-Z][a-z]+\s){{0,3}}(?:Mayor|Minister|Commissioner|Superintendent|Ambassador|Administrator"
    r"|Clerk|Governor|Chancellor|Dean|Rector|Solicitor|Attorney\s+General)\b(?:\s+(?:of|for|and|the|[A-Z][\w,]*)){0,9})"
)


def _plain_blocks(text: str, drafts: list[Draft]) -> dict[int, list[Signatory]]:
    """Read blocks without "By:" or "Name:", as "John Example / Manager / Harbour Mills Ltd".

    The person stands above the party or below it, and the first line tells which.
    """
    start = next((m.end() for m in _SIGNING.finditer(text, max(0, len(text) - 6000))), None)
    if start is None:
        return {}
    names = {clean(d.name).lower(): i for i, d in enumerate(drafts) if d.name}
    # Each line is a party, a person with a job, or something else, which parts two blocks.
    lines: list[int | Signatory | None] = []
    person: tuple[str, int, int] | None = None
    for line in re.finditer(r"[^\n]*\S[^\n]*", text[start:]):
        printed = line[0].strip()
        shown = re.sub(r"^(?i:for\s+the|the|for|by:?)\s+", "", clean(printed)).strip(" ,.:")
        shown = re.sub(r"\s+(?i:date)$", "", shown)
        first, _, rest = shown.partition(", ")
        at = start + line.start() + line[0].index(shown.split(" ")[0]) if shown else 0
        waiting, person = person, None
        if re.search(r"\S\s{3,}\S", printed) or not shown:
            lines.append(None)  # two columns
        elif shown.lower() in names:
            lines.append(names[shown.lower()])
        elif rest and PERSON_RE.fullmatch(first) and _is_job(rest):
            lines.append(Signatory(first, at, at + len(first), rest))
        elif waiting and _is_job(shown):
            lines.append(Signatory(*waiting, shown))
        elif PERSON_RE.fullmatch(shown) and not looks_organisational(shown):
            person = shown, at, at + len(shown)
        else:
            lines.append(None)
    told = [x for x in lines if x is not None]
    if not told:
        return {}
    if isinstance(told[0], int):
        lines.reverse()
    return {
        party: [who]
        for who, party in pairwise(lines)
        if isinstance(who, Signatory) and isinstance(party, int)
    }


def _is_job(words: str) -> bool:
    return len(words.split()) < 11 and words.count(",") < 2 and _JOB.fullmatch(words) is not None


def _read_zone(text: str, start: int, end: int, drafts: list[Draft]) -> dict[int, list[Signatory]]:
    heads = _heads(text, start, end, drafts)
    labels = list(_LABEL.finditer(text, start, end))
    heads = _tidy_runs(text, heads, [m.start() for m in labels if m.lastgroup != "other"])
    events: list[tuple[int, int, str, _Head | None]] = [(h.start, h.end, "head", h) for h in heads]
    ordered = sorted(heads, key=lambda h: h.start)
    starts = [h.start for h in ordered]
    reach = list(accumulate((h.end for h in ordered), max))
    for match in labels:
        before = bisect_right(starts, match.start())
        if before and reach[before - 1] > match.start():
            continue
        events.append((match.start(), match.end(), match.lastgroup or "other", None))
    events.sort(key=lambda e: (e[0], e[1]))
    result: dict[int, list[Signatory]] = {}
    group: list[_Head] = []
    counts = {"sign": 0, "name": 0, "title": 0}
    open_group = False

    def slip(kind: str) -> _Slip | None:
        if not group:
            return None
        index = counts[kind]
        counts[kind] += 1
        head = group[index % len(group)]
        row = index // len(group)
        while len(head.slips) <= row:
            head.slips.append(_Slip())
        return head.slips[row]

    groups: list[list[_Head]] = []
    previous_sign = -10
    early: _Slip | None = None
    witnessed = False
    witness_until = -10
    for i, (a, b, kind, head) in enumerate(events):
        nxt = events[i + 1][0] if i + 1 < len(events) else min(end, b + 200)
        if head is not None:
            individual = drafts[head.party].kind == "individual"
            if (
                individual
                and open_group
                and group
                and all(h.party != head.party for h in group)
                and re.search(r"(?:/[sS]/|Name:|By:)\s*$", text[max(0, a - 8) : a])
            ):
                pass
            if early is not None and head.party >= 0 and not group:
                head.slips.append(early)
            early = None
            if (open_group or not group) and (any(counts.values()) or not group):
                group = []
                groups.append(group)
                counts = {"sign": 0, "name": 0, "title": 0}
                open_group = False
            if all(h.party != head.party for h in group):
                group.append(head)
            # "WITNESS:   Acme, Inc.   By: ...   By: ...": the witness signs in the first column.
            witnessed = bool(re.search(r"(?i)\bwitness\s*:?\s*$", text[max(0, a - 20) : a]))
            continue
        if kind == "other":
            continue
        if kind == "sign" and text[a : a + 2].lower() in {"/s", "s/"} and a < witness_until + 8:
            continue
        open_group = bool(group)
        if kind == "sign":
            if witnessed and i + 1 < len(events):
                witnessed = False
                if any(e[2] == "sign" for e in _until_head(events, i + 1) if e[0] > a + 6):
                    witness_until = nxt
                    continue
            if a < witness_until:
                continue
            if a - previous_sign <= 6 or re.fullmatch(
                r"(?i)(?:by|per|signature|signed|sign)[\s:_\-]*", text[max(0, previous_sign) : a]
            ):
                previous_sign = a
                target = _last(group, counts["sign"])
            else:
                following = read_name(text, b, min(nxt, b + 120))
                split_name = re.match(
                    r"[\s:]*[A-Z][A-Z&.,'\- ]+\s+" + FORM_RE.pattern + r"[\s,]+(?i:its|as)\b",
                    text[b : b + 200],
                )
                if split_name or (following and has_form(text[slice(*following)])):
                    continue  # signs through another entity
                target = slip("sign")
            previous_sign = a
            if target is None:
                person = _person(text, b, nxt)
                if person and events[i + 1 : i + 2] and events[i + 1][3] is not None:
                    early = _Slip(signed=person)
                continue
            person = _person(text, b, nxt)
            if person:
                target.signed = person
                rest = text[person[2] : nxt]
                again = _person(text, person[2], nxt)
                if (again and _same_person(again[0], person[0])) or (
                    re.match(r"[\s_\-–—]*\n[\s_\-–—]*", rest) and again
                ):
                    target.printed = again
                    rest = text[again[2] : nxt]
                title = _TITLE.search(rest[:160])
                if (
                    title
                    and not target.title
                    and re.fullmatch(r"[\s_\-–—,]*", rest[: title.start()])
                ):
                    target.title = _titled(
                        _stop_at_name(clean(re.split(r"\n\s*\n", title[0])[0]), drafts)
                    )
            elif re.match(r"[\s_\-–—]*\n?\s*", text[b:nxt]):
                blank = re.match(r"(?:[\s_\-–—]|/[sS]/)*", text[b:nxt])
                printed = _person(text, b + (blank.end() if blank else 0), nxt)
                if printed:
                    target.printed = printed
        elif kind == "name":
            target = slip("name")
            if target is not None and (person := _person(text, b, nxt)):
                target.printed = person
                rest = text[person[2] : nxt]
                title = _TITLE.search(rest[:120])
                if (
                    title
                    and not target.title
                    and re.fullmatch(r"[\s_\-–—,]*", rest[: title.start()])
                ):
                    target.title = _titled(_stop_at_name(clean(title[0]), drafts))
        else:
            value = _value(text, b, nxt)
            following = read_name(text, b, min(nxt, b + 120))
            if (
                value
                and re.match(
                    r"(?i)(?:general\s+partner|managing\s+member|sole\s+member|investment\s+(?:manager|adviser))\b",
                    value,
                )
                and text[a : a + 3].lower() == "its"
                and following
            ):
                continue
            target = slip("title")
            if target is not None:
                own = _person(text, b, nxt)
                if own and (title := _TITLE.search(value)):  # "Its: Ann Lee CEO"
                    value = value[title.start() :] if title.start() else value
                target.title = _titled(_stop_at_name(value, drafts)) or target.title
    known = {_letters(s.signed[0]) for g in groups for h in g for s in h.slips if s.signed}
    known |= {_letters(s.printed[0]) for g in groups for h in g for s in h.slips if s.printed}
    for members in groups:
        for head in members:
            for item in head.slips:
                item.signed = _first_person(item.signed, known, text[start:end])
                item.printed = _first_person(item.printed, known, text[start:end])
        _fill_columns(text, members, events, end, drafts)
        for head in members:
            if head.party < 0:
                continue
            people: list[Signatory] = []
            for item in head.slips:
                chosen = item.printed or item.signed
                if chosen and not any(_same_person(chosen[0], p.name) for p in people):
                    people.append(Signatory(chosen[0], chosen[1], chosen[2], item.title))
            if people and head.party not in result:
                result[head.party] = people
    marks = [m.start() for m in labels if m.lastgroup == "sign"]
    named = [h.start for h in heads if h.party >= 0]
    if not any(result.values()) or (marks and named and max(marks) < max(named)):
        result.update(_names_above(text, end, heads, labels))
    if not any(result.values()):
        result.update(_names_with_titles(text, end, heads, drafts))
    _find_titles(text, start, end, result, drafts)
    for i, draft in enumerate(drafts):
        if draft.kind == "individual" and draft.name and not result.get(i):
            for match in labels:
                signer = _person(text, match.end(), min(end, match.end() + 60))
                if (
                    match.lastgroup in {"sign", "name"}
                    and signer
                    and _same_person(signer[0], draft.name)
                ):
                    result[i] = [Signatory(*signer)]
    for head in heads:
        draft = drafts[head.party]
        if draft.kind == "individual" and draft.name and head.party not in result:
            result[head.party] = [
                Signatory(clean(text[head.start : head.end]), head.start, head.end)
            ]
    cores = {
        re.sub(r"\W", "", strip_form(d.name)).lower()
        for d in drafts
        if d.name and d.kind != "individual"
    }
    for party, signed in list(result.items()):
        draft = drafts[party]
        people = [
            p
            for p in signed
            if re.sub(r"\W", "", p.name).lower() not in cores and not looks_organisational(p.name)
        ]
        result[party] = people
        if draft.kind == "individual" and draft.name:
            themselves = [p for p in people if _same_person(p.name, draft.name)]
            result[party] = themselves or people
    return result


def _letters(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def _until_head(
    events: list[tuple[int, int, str, _Head | None]], index: int
) -> list[tuple[int, int, str, _Head | None]]:
    out = []
    for event in events[index:]:
        if event[3] is not None:
            break
        out.append(event)
    return out


def _first_person(
    person: tuple[str, int, int] | None, known: set[str], zone: str
) -> tuple[str, int, int] | None:
    """Undo "Ann Lee Bob Ray", where the names of two columns stand side by side."""
    if person is None or len(person[0].split()) < 4:
        return person
    words = person[0].split()
    flat = clean(zone).lower()
    for cut in range(2, len(words) - 1):
        left, right = " ".join(words[:cut]), " ".join(words[cut:])
        if any(len(w.strip(".,")) < 3 or w[0] == "(" for w in (words[cut - 1], words[-1])):
            continue  # an initial or "Jr.", so this is one long name
        if (
            _letters(left) in known
            or _letters(right) in known
            or (flat.count(left.lower()) > 1 and flat.count(right.lower()) > 1)
        ):
            return left, person[1], person[1] + len(left)
    return person


def _names_above(
    text: str, end: int, heads: list[_Head], labels: list[re.Match[str]]
) -> dict[int, list[Signatory]]:
    """Read blocks that print the company under the signature: "/s/ Ann Lee  Acme, Inc."."""
    marks = [m for m in labels if m.lastgroup == "sign"]
    signed = [
        (m.start(), p) for m in marks if (p := _person(text, m.end(), min(end, m.end() + 60)))
    ]
    named = [h for h in heads if h.party >= 0]
    if not signed or not named or signed[0][0] > named[0].start:
        return {}
    out: dict[int, list[Signatory]] = {}
    if named[0].start > signed[-1][0] and len(named) == len(signed):
        for head, (_, person) in zip(named, signed, strict=True):  # side by side
            out.setdefault(head.party, []).append(Signatory(*person))
        return out
    for head in named:
        before = [p for at, p in signed if at < head.start]
        if before and head.start - before[-1][1] < 220 and head.party not in out:
            out[head.party] = [Signatory(*before[-1])]
    return out


def _names_with_titles(
    text: str, end: int, heads: list[_Head], drafts: list[Draft]
) -> dict[int, list[Signatory]]:
    """Read blocks without any labels: the companies, then "Ann Lee  President" for each."""
    named = [h for h in heads if h.party >= 0 and drafts[h.party].kind != "individual"]
    if not named:
        return {}
    people: list[Signatory] = []
    for match in re.finditer(r"(?:^|(?<=\n)|(?<=\s{3}))(?=[A-Z])", text[named[0].end : end]):
        at = named[0].end + match.start()
        person = _person(text, at, min(end, at + 60))
        title = _TITLE.search(text, person[2], min(end, person[2] + 90)) if person else None
        if (
            person
            and title
            and re.fullmatch(r"[\s,_\-]*", text[person[2] : title.start()])
            and not looks_organisational(person[0])
        ):
            people.append(Signatory(*person, _titled(clean(title[0]))))
    order = list(dict.fromkeys(h.party for h in named))
    if len(order) != len(people):
        return {}
    return {party: [person] for party, person in zip(order, people, strict=True)}


def _find_titles(
    text: str, start: int, end: int, result: dict[int, list[Signatory]], drafts: list[Draft]
) -> None:
    """Add titles printed after a signatory's name instead of after "Title:"."""
    for people in result.values():
        for at, person in enumerate(people):
            if person.title:
                continue
            words = r"\s+".join(re.escape(w) for w in person.name.split())
            for match in re.finditer(
                rf"(?i){words}(?:,?\s*(?:Esq|Jr|Sr|Ph\.?D|M\.?D|CPA)\b\.?)?[\s,_\-–—/\"”]*",
                text[start:end],
            ):
                title = _TITLE.match(text, start + match.end(), end)
                if title and (value := _titled(_stop_at_name(clean(title[0]), drafts))):
                    people[at] = replace(person, title=value)
                    break


def _fill_columns(
    text: str,
    group: list[_Head],
    events: list[tuple[int, int, str, _Head | None]],
    end: int,
    drafts: list[Draft],
) -> None:
    """Read names and titles that stand in a row under the signature lines, without labels."""
    if not group:
        return
    after = events[bisect_left(events, group[-1].end, key=lambda e: e[0]) :]
    own = []
    for event in after:
        if event[3] is not None and event[3] not in group:
            break
        own.append(event)
    signs = [e for e in own if e[2] == "sign"]
    if not signs or (any(e[2] == "name" for e in own) and any(e[2] == "title" for e in own)):
        return
    start = signs[-1][1]
    stop = next(
        (e[0] for e in after if e[0] > start and e[2] in {"head", "other", "name"}),
        min(end, start + 500),
    )
    missing = [h for h in group if not any(s.printed or s.signed for s in h.slips)]
    k = len(group)
    if k == 1:
        return
    block = text[start:stop]
    rows = [
        [c for c in re.split(r"\s{3,}|_{3,}|-{3,}", line) if re.search(r"[A-Za-z]{2}", c)]
        for line in re.split(r"\n|(?<=-{8})\s{3,}(?=[A-Z])", block)
    ]
    rows = [r for r in rows if r]
    if missing:
        words = re.search(r"[A-Z][\w.'’\-]*(?:[ \t]+[A-Z][\w.'’\-]*){1,8}", block)
        if words and len(missing) == k:
            parts = _split_people(
                words[0], k, [d.name or "" for d in drafts if d.kind == "individual"]
            )
            for head, name in zip(group, parts, strict=False):
                if not _NOT_NAME.search(name) and PERSON_RE.fullmatch(name):
                    at = start + block.find(name)
                    head.slips[:] = [
                        _Slip(
                            printed=(name, at, at + len(name)),
                            title=head.slips[0].title if head.slips else None,
                        )
                    ]
    # A row of titles, one for each column.
    if any(s.title for h in group for s in h.slips):
        return
    titles = [
        clean(t)
        for t in re.split(r"\n|\s{3,}|_{3,}|-{3,}", block)
        if (m := _TITLE.match(t.strip())) and m.end() >= len(t.strip()) - 3
    ]
    if len(titles) == 1:
        # Two titles on one line: "Chief Executive Officer Chief Executive Officer".
        words2 = titles[0].split()
        if len(words2) % k == 0 and words2[: len(words2) // k] * k == words2:
            titles = [" ".join(words2[: len(words2) // k])] * k
    if len(titles) == k:
        for head, title in zip(group, titles, strict=True):
            if head.slips:
                head.slips[0].title = title


def _split_people(value: str, count: int, known: list[str]) -> list[str]:
    """Split "Ann Lee Bob Ray" into ``count`` names, using names already known."""
    for name in known:
        at = value.lower().find(name.lower())
        if at >= 0 and count == 2:
            rest = (value[:at] + " " + value[at + len(name) :]).strip()
            own = value[at : at + len(name)]
            return [own, rest] if at == 0 else [rest, own]
    words = value.split()
    if len(words) % count:
        return []
    size = len(words) // count
    return [" ".join(words[i * size : (i + 1) * size]) for i in range(count)] if size >= 2 else []


def _last(group: list[_Head], count: int) -> _Slip | None:
    if not group or not count:
        return None
    head = group[(count - 1) % len(group)]
    return head.slips[(count - 1) // len(group)]


def _same_person(a: str, b: str) -> bool:
    left = [
        w
        for w in re.findall(r"[a-z]+", a.lower())
        if len(w) > 1 and w not in {"dr", "mr", "mrs", "ms", "jr", "sr", "phd", "ii", "iii", "ph"}
    ]
    right = [
        w
        for w in re.findall(r"[a-z]+", b.lower())
        if len(w) > 1 and w not in {"dr", "mr", "mrs", "ms", "jr", "sr", "phd", "ii", "iii", "ph"}
    ]
    if not left or not right or left[0][0] != right[0][0]:
        return False
    return left[-1] == right[-1] or SequenceMatcher(None, left[-1], right[-1]).ratio() > 0.8


_ACCEPTANCE = re.compile(r"(?i)\bacceptance\s+by\s+(?:the\s+)?([a-z][a-z-]{1,32})\s*:?\s+")
_SIGNED = re.compile(r"\s+(?:By|BY)\s*:\s*/[sS]/\s*")


def _acceptance(text: str, head: re.Match[str], end: int) -> Draft | None:
    """Read 'Acceptance by Buyer: Pike Ltd. By: /s/ Lee Gray' on one or more lines."""
    if not is_role(head[1]):
        return None
    span = read_name(text, head.end(), min(end, head.end() + 140))
    if not span or span[0] != head.end() or not has_form(name := clean(text[slice(*span)])):
        return None
    signature = _SIGNED.match(text, span[1], end)
    if not signature or not _person(text, signature.end(), min(end, signature.end() + 70)):
        return None
    role = Alias(head[1], *head.span(1), is_role=True)
    return Draft(name, *span, aliases=[role], source="signature", score=2.0)


def accepted_pair(text: str, known: list[Draft]) -> list[Draft]:
    """Recover a pair of signed, role-labelled companies when headings run into prose."""
    if len(known) > 2 or not may_have_words(text, ("acceptance",)):
        return []
    zones = find_zones(text, [])
    if len(zones) != 1:
        return []
    start, end = zones[0]
    heads = list(_ACCEPTANCE.finditer(text, start, end))
    if (
        len(heads) != 2
        or not _ZONE.search(text, start, heads[0].start())
        or len(re.findall(r"/[sS]/", text[start:end])) != 2
    ):
        return []
    first = _acceptance(text, heads[0], heads[1].start())
    second = _acceptance(text, heads[1], end)
    if (
        not first
        or not second
        or first.aliases[0].text.casefold() == second.aliases[0].text.casefold()
        or name_key(first.name or "")[0] == name_key(second.name or "")[0]
    ):
        return []
    pair = [first, second]
    # An opening-name fallback can take the role or even the heading
    # as part of the company name. These are signatures, not introductions.
    if all(
        any(
            head.start() <= d.start <= company.start and d.end == company.end
            for head, company in zip(heads, pair, strict=True)
        )
        for d in known
    ):
        return pair
    if len(known) != 1:
        return []
    # Preserve the original party's name, position and details. A similar
    # name, conflicting role, or unrelated earlier party defeats this reading.
    original = known[0]
    for i, found in enumerate(pair):
        label = found.aliases[0]
        if not original.name or name_key(original.name) != name_key(found.name or ""):
            continue
        other = pair[1 - i].aliases[0].text.casefold()
        if any(
            a.text.casefold() == other or (a.is_role and a.text.casefold() != label.text.casefold())
            for a in original.aliases
        ):
            return []
        if not any(a.text.casefold() == label.text.casefold() for a in original.aliases):
            original = replace(original, aliases=[*original.aliases, label])
        pair[i] = original
        return sorted(pair, key=lambda d: d.start)
    return []


def parties_from_signatures(text: str) -> list[Draft]:
    """Read party names from signature blocks, for contracts without an introduction."""
    drafts: list[Draft] = []
    seen: list[tuple[str, str]] = []

    def add(name: str, start: int, end: int, kind: PartyKind) -> None:
        key = name_key(name)
        # The same name can be misread once, but "Fund II LP" and "Fund II GP LP" are two parties.
        if key[0] and not any(
            (key[1] == k[1] or not key[1] or not k[1])
            and len(key[0]) == len(k[0])
            and SequenceMatcher(None, key[0], k[0]).ratio() > 0.93
            for k in seen
        ):
            seen.append(key)
            drafts.append(Draft(name, start, end, kind=kind, source="signature", score=2.0))

    for start, end in find_zones(text, []):
        for head in _other_heads(text, start, end, [], []):
            label = text[head.start : head.end]
            after = text[head.end : head.end + 260]
            if _NOT_HEAD.search(label) or not re.search(
                r"\b(?:By|BY|Per|Name|NAME|Its)\b\s*:?|/[sS]/|_{4,}", after
            ):
                continue
            lead = re.match(
                r".*\b(?:Officer|President|Director|Manager|Signatory|Esq\.|Secretary|Member|Partner)\s",
                label,
            )
            begin = head.start + (lead.end() if lead else 0)
            digits = re.match(r"[\d/,]+\s+", text[begin : head.end])
            begin += digits.end() if digits else 0
            span = read_name(text, begin, head.end + 12)
            if span and has_form(text[slice(*span)]):
                add(clean(text[slice(*span)]), *span, "company")
        for match in re.finditer(
            r"([A-Z][A-Z.\-']+(?:\s[A-Z][A-Z.\-']*){1,3})\s+(?:By:?\s*)?/[sS]/\s*([A-Z][\w.\-']+(?:\s[A-Z][\w.\-']*){1,3})",
            text[start:end],
        ):
            if _same_person(match[1], match[2]) and not looks_organisational(match[1]):
                add(clean(match[1]), start + match.start(1), start + match.end(1), "individual")
        for match in re.finditer(
            r"(?<!By:)(?<!By: )(?<!BY: )(?<!Name: )/[sS]/\s*(?=[A-Z])", text[start:end]
        ):
            person = _person(text, start + match.end(), min(end, start + match.end() + 60))
            before = text[max(start, start + match.start() - 40) : start + match.start()]
            after = text[start + match.end() : start + match.end() + 110]
            if (
                person
                and _letters(person[0]) not in {_letters(d.name or "") for d in drafts}
                and re.search(
                    r"(?:Officer|Director|Manager|President|Member|\d{4}|Partner)\s*$", before
                )
                and not _TITLE.search(after)
                and not FORM_RE.search(after)
            ):
                add(*person, "individual")
        for match in re.finditer(
            r"([A-Z][A-Z&.\-']+(?:\s[A-Z&][A-Z.\-']*){1,6})\s+(?:By:?\s*)?/[sS]/", text[start:end]
        ):
            if looks_organisational(match[1]) and not has_form(match[1]):
                add(clean(match[1]), start + match.start(1), start + match.end(1), "company")
    drafts.sort(key=lambda d: d.start)
    return drafts[:60]


_NOT_HEAD = re.compile(
    r"(?i)\b(?:agreement|exhibit|witness|page|source|schedule|title|general\s+partner|its|joint\s+venture\s+company)\b"
)
