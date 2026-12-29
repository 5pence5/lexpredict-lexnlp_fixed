# SPDX-License-Identifier: MIT
"""Plugs the key facts of a contract into the core."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from math import exp
from pathlib import Path
from typing import Protocol

from lexnext import (
    Candidate,
    Context,
    DateValue,
    DurationValue,
    ExtractorSpec,
    LazyResource,
    Part,
    RangeValue,
    Registry,
    Span,
    TextValue,
    TextView,
)
from lexnext.models import read_manifest
from lexnext.structure.contents import contents
from lexnext.structure.furniture import without_furniture

from .audit import find_audit
from .challenge import find_no_challenge
from .control import find_change_of_control
from .exclusive import find_exclusivity, find_non_compete
from .finder import RuleFinder, units
from .insurance import find_insurance
from .law import find_laws, is_wider
from .leads import Item, items
from .liability import find_exclusion
from .loosely import READ_LOOSELY, read_loosely
from .notice import NoticeFind, read_notice
from .ownership import find_ownership
from .pointed import read_pointed_end
from .pointer import EndPointer, Pointed
from .refusal import find_first_refusal
from .rights import find_assignment, find_termination
from .scope import is_insurance, specimens
from .solicit import find_non_solicit
from .term import (
    Dated,
    EndFind,
    Lasting,
    RenewalFind,
    Times,
    ends_a_term,
    is_loan,
    own_lengths,
    read_end,
    read_renewal,
)
from .title import find_title
from .values import (
    AssignmentValue,
    AuditValue,
    ChangeOfControlValue,
    EndValue,
    ExclusivityValue,
    FirstRefusalValue,
    InsuranceValue,
    LawValue,
    LiabilityExclusion,
    NoChallengeValue,
    NonCompeteValue,
    NonSolicitValue,
    OwnershipValue,
    RenewalValue,
    TerminationValue,
)
from .warranty import find_warranty

(
    TITLE,
    LAW,
    END,
    RENEWAL,
    NOTICE,
    ASSIGNMENT,
    TERMINATION,
    EXCLUSION,
    EXCLUSIVITY,
    NON_COMPETE,
    AUDIT,
    INSURANCE,
    OWNERSHIP,
    REFUSAL,
    NON_SOLICIT,
    WARRANTY,
    CONTROL,
    NO_CHALLENGE,
) = (
    "contract.title",
    "contract.law",
    "contract.end",
    "contract.renewal",
    "contract.renewal_notice",
    "contract.assignment",
    "contract.termination",
    "liability.exclusion",
    "contract.exclusivity",
    "contract.non_compete",
    "contract.audit",
    "contract.insurance",
    "contract.ip_ownership",
    "contract.first_refusal",
    "contract.non_solicit",
    "contract.warranty_period",
    "contract.change_of_control",
    "contract.no_challenge",
)
_PROMISES = frozenset({INSURANCE, OWNERSHIP, REFUSAL, NON_SOLICIT, WARRANTY})
_TIMED = frozenset(
    {END, RENEWAL, NOTICE, TERMINATION, NON_COMPETE, AUDIT, REFUSAL, NON_SOLICIT, WARRANTY}
)
_OWNERS = frozenset({CONTROL, NO_CHALLENGE})
_LISTED = frozenset({ASSIGNMENT, AUDIT, INSURANCE, CONTROL})
_NEAR = 300
_INCLUDES = re.compile(
    r"\b(?:includ\w+|consist\w*|ways|requirements)\b[^:]{0,60}$|\b(?:events?|defaults?|breach)\b[^:]{0,220}$",
    re.IGNORECASE,
)
_TO_HOLD = re.compile(
    r"\b(?:shall|will|must|agrees?\s+to)\b[^:;.]{0,120}?"
    r"\b(?:maintain|obtain|procure|carry|hold|take\s+out|effect|insure)\b[^:;.]{0,120}$",
    re.IGNORECASE,
)
_RECITAL = re.compile(r"\s*(?:\(?[A-Z0-9]{1,2}[.)]\s*)?WHEREAS\b", re.IGNORECASE)
_GOES_ON = re.compile(r"(?:\b(?:or|and|of)|:|;|,)\s*$", re.IGNORECASE)


MODEL_VERSION = "1.0.1"
ADDS = 1.0
"""What the finder must score above for a sentence that the rules did not choose."""
DROPS = -5.0
"""Below this score of the finder, what the rules found is dropped."""
OVERRULES = 4.0
"""How much better a sentence must score than the one the rules chose, to take its place."""


class Pointer(Protocol):
    """Whatever can say which sentences look like the one that states the end."""

    def point(self, text: str, sentences: tuple[Span, ...], also: tuple[int, ...]) -> list[Pointed]:
        """Return likely sentences with their scores, best first, and those in ``also``."""
        ...


class KeyFactsExtractor:
    """Finds what a contract is called, how it ends, and the rules people look for first."""

    spec = ExtractorSpec(
        id="keyfacts.rules",
        version="1.13.0",
        kinds=frozenset(
            {
                TITLE,
                LAW,
                END,
                RENEWAL,
                NOTICE,
                ASSIGNMENT,
                TERMINATION,
                EXCLUSION,
                EXCLUSIVITY,
                NON_COMPETE,
                AUDIT,
            }
        )
        | _PROMISES
        | _OWNERS,
        locales=frozenset({"en"}),
        layers=frozenset({"sentences"}),
        uses=frozenset({"date", "duration"}),
    )

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield at most one title, end, renewal and notice, and every governing law."""
        yield from self._find(view, context, self._pointer())

    def _find(
        self, view: TextView, context: Context, pointer: Pointer | None
    ) -> Iterator[Candidate]:
        wanted = context.wanted
        if TITLE in wanted and (title := find_title(view.text)):
            start, end, rule = title
            name = " ".join(view.text[start:end].split())
            yield Candidate(kind=TITLE, start=start, end=end, value=TextValue(name), rule_id=rule)
        sentences = context.layer("sentences")
        text = without_furniture(view.text)
        out = [*specimens(text), *(Span(*lines) for lines in contents(text))]
        sentences = tuple(
            s
            for s in sentences
            if not any(f.start <= s.start < f.end for f in out)
            and not text[s.start : s.end].isspace()
        )
        if LAW in wanted:
            yield from _laws(text, sentences)
        lengths, windows = _lengths(context) if not wanted.isdisjoint(_TIMED) else ([], [])
        plain = list(_rules(text, sentences, lengths, wanted))
        if not wanted.isdisjoint((EXCLUSIVITY, NON_COMPETE, AUDIT)):
            plain += _dealings(text, sentences, lengths, wanted)
        if not wanted.isdisjoint(_PROMISES):
            plain += _promises(text, sentences, lengths, wanted)
        if not wanted.isdisjoint(_OWNERS):
            plain += _owners(text, sentences, wanted)
        listed: dict[tuple[str, int], Candidate] = {}
        if not wanted.isdisjoint(_LISTED):
            listed = _in_lists(text, sentences, lengths, wanted)
        for c in plain:
            read = listed.pop((c.kind, c.start), None)
            yield read if read and _says_more(c, read) else c
        yield from listed.values()
        if not wanted.isdisjoint((END, RENEWAL, NOTICE)):
            times = _times(text, context, lengths, windows)
            yield from _term(text, sentences, times, wanted, pointer)

    def _pointer(self) -> Pointer | None:
        return None


class PointedKeyFactsExtractor(KeyFactsExtractor):
    """Finds the same facts, with a small model that helps to find the end.

    The model points at the sentence that states the end, and the rules read it.
    What the rules find alone stays, unless the model is much surer of another
    sentence. Register it instead of ``KeyFactsExtractor``, or every fact is
    reported twice.
    """

    def __init__(self, folder: str | Path) -> None:
        rules = KeyFactsExtractor.spec
        fingerprint = read_manifest(folder).fingerprint
        self.spec = replace(
            rules,
            id="keyfacts.model",
            version=f"{MODEL_VERSION}+{rules.version}.{fingerprint[:8]}",
        )
        self._model: LazyResource[EndPointer] = LazyResource(
            lambda: EndPointer(folder, expected_fingerprint=fingerprint)
        )

    def load(self) -> None:
        """Load the model now instead of on first use."""
        self._model.get()

    def _pointer(self) -> Pointer:
        return self._model.get()


def _rules(
    text: str, sentences: tuple[Span, ...], lengths: list[Lasting], wanted: frozenset[str]
) -> Iterator[Candidate]:
    """Yield each sentence on transfer, on ending without a reason, and on types of loss."""
    for s in sentences:
        if ASSIGNMENT in wanted and (moved := find_assignment(text, s.start, s.end)):
            yield Candidate(
                kind=ASSIGNMENT,
                start=s.start,
                end=s.end,
                value=moved.value,
                rule_id=moved.value.rule,
                parts=(Part("action", moved.start, moved.end),),
            )
        if TERMINATION in wanted and (ended := find_termination(text, s.start, s.end, lengths)):
            yield Candidate(
                kind=TERMINATION,
                start=s.start,
                end=s.end,
                value=ended.value,
                rule_id="without_reason",
                parts=(Part("time", *ended.part),) if ended.part else (),
            )
        if EXCLUSION in wanted and (excluded := find_exclusion(text, s.start, s.end)):
            yield Candidate(
                kind=EXCLUSION,
                start=s.start,
                end=s.end,
                value=excluded.value,
                rule_id="types_of_loss",
                parts=(Part("losses", excluded.start, excluded.end),),
            )


def _dealings(
    text: str, sentences: tuple[Span, ...], lengths: list[Lasting], wanted: frozenset[str]
) -> Iterator[Candidate]:
    """Yield each sentence on exclusivity, on competing, and on audits."""
    for s in sentences:
        if EXCLUSIVITY in wanted and (only := find_exclusivity(text, s.start, s.end)):
            yield Candidate(
                kind=EXCLUSIVITY,
                start=s.start,
                end=s.end,
                value=only.value,
                rule_id=only.value.form,
                parts=(Part("action", only.start, only.end),),
            )
        if NON_COMPETE in wanted and (ban := find_non_compete(text, s.start, s.end, lengths)):
            yield Candidate(
                kind=NON_COMPETE,
                start=s.start,
                end=s.end,
                value=ban.value,
                rule_id="after_end" if ban.value.after_end else "during",
                parts=(
                    Part("action", ban.start, ban.end),
                    *((Part("time", *ban.length),) if ban.length else ()),
                ),
            )
        if AUDIT in wanted and (look := find_audit(text, s.start, s.end, lengths)):
            yield Candidate(
                kind=AUDIT,
                start=s.start,
                end=s.end,
                value=look.value,
                rule_id="right_to_look",
                parts=(
                    Part("action", look.start, look.end),
                    *((Part("time", *look.notice),) if look.notice else ()),
                ),
            )


def _promises(
    text: str, sentences: tuple[Span, ...], lengths: list[Lasting], wanted: frozenset[str]
) -> Iterator[Candidate]:
    """Yield each sentence on insurance, new rights, first refusal, soliciting and warranties."""
    insures = INSURANCE in wanted and not is_insurance(text)
    for s in sentences:
        if insures and (cover := find_insurance(text, s.start, s.end)):
            action = Part("action", cover.start, cover.end)
            yield _whole(INSURANCE, s, cover.value, "must_insure", action)
        if OWNERSHIP in wanted and (owned := find_ownership(text, s.start, s.end)):
            action = Part("action", owned.start, owned.end)
            yield _whole(OWNERSHIP, s, owned.value, owned.value.how, action)
        if REFUSAL in wanted and (right := find_first_refusal(text, s.start, s.end, lengths)):
            action = Part("action", right.start, right.end)
            yield _whole(REFUSAL, s, right.value, right.value.form, action, right.length)
        if NON_SOLICIT in wanted and (ban := find_non_solicit(text, s.start, s.end, lengths)):
            action = Part("action", ban.start, ban.end)
            yield _whole(NON_SOLICIT, s, ban.value, "ban", action, ban.length)
        if WARRANTY in wanted and (lasts := find_warranty(text, s.start, s.end, lengths)):
            time = Part("time", lasts.start, lasts.end)
            yield _whole(WARRANTY, s, lasts.value, "lasts", time)


def _owners(text: str, sentences: tuple[Span, ...], wanted: frozenset[str]) -> Iterator[Candidate]:
    """Yield each sentence on new owners, and on contesting rights or suing."""
    for s in sentences:
        if CONTROL in wanted and (sold := find_change_of_control(text, s.start, s.end)):
            action = Part("action", sold.start, sold.end)
            yield _whole(CONTROL, s, sold.value, sold.value.effect, action)
        if NO_CHALLENGE in wanted and (peace := find_no_challenge(text, s.start, s.end)):
            action = Part("action", peace.start, peace.end)
            yield _whole(NO_CHALLENGE, s, peace.value, peace.value.form, action)


@dataclass(frozen=True, slots=True)
class _Marked:
    """The scores of one text, as a pointer to its end."""

    spans: Sequence[Span]
    scores: Sequence[Mapping[str, float]]

    def at(self, kind: str, start: int, end: int) -> float | None:
        """Return the best score of the units that share more than a few words with a place."""
        return max(
            (
                scores[kind]
                for s, scores in zip(self.spans, self.scores, strict=True)
                if min(end, s.end) - max(start, s.start) > min(10, end - start - 1)
            ),
            default=None,
        )

    def point(
        self,
        text: str,  # noqa: ARG002
        sentences: tuple[Span, ...],
        also: tuple[int, ...],  # noqa: ARG002
    ) -> list[Pointed]:
        """Return the sentence that fills most of each unit with its score, best first."""
        best: dict[int, float] = {}
        ends = [s.end for s in sentences]
        for unit, scores in zip(self.spans, self.scores, strict=True):
            n = bisect_right(ends, unit.start)
            shared = []
            while n < len(sentences) and sentences[n].start < unit.end:
                s = sentences[n]
                shared.append((min(unit.end, s.end) - max(unit.start, s.start), -n))
                n += 1
            if shared:
                n = -max(shared)[1]
                best[n] = max(best.get(n, -99.0), scores[END] - ADDS)
        found = [Pointed(s, best.get(n, -99.0)) for n, s in enumerate(sentences)]
        return sorted(found, key=lambda p: (-p.score, p.span.start))


class FoundKeyFactsExtractor(KeyFactsExtractor):
    """Finds the same facts, with a small model that has read which sentences state them.

    The model takes away what the rules found in a sentence that it is sure says something
    else, and adds sentences that the rules missed. Register it instead of
    ``KeyFactsExtractor``, or every fact is reported twice.
    """

    def __init__(self, folder: str | Path) -> None:
        rules = KeyFactsExtractor.spec
        manifest = read_manifest(folder)
        fingerprint = manifest.fingerprint
        self.spec = replace(
            rules,
            id="keyfacts.finder",
            version=f"{manifest.version}+{rules.version}.{fingerprint[:8]}",
        )
        self._model: LazyResource[RuleFinder] = LazyResource(
            lambda: RuleFinder(folder, expected_fingerprint=fingerprint)
        )

    def load(self) -> None:
        """Load the model now instead of on first use."""
        self._model.get()

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield what the rules and the model find together."""
        wanted = context.wanted
        model = self._model.get()
        if wanted.isdisjoint(model.kinds) or not view.text.strip():
            yield from super().extract(view, context)
            return
        spans = units(view.text)
        marked = _Marked(spans, model.scores(view.text, spans))
        kept: dict[str, list[Candidate]] = {}
        for c in self._find(view, context, marked if END in model.kinds else None):
            score = marked.at(c.kind, c.start, c.end) if c.kind in model.kinds else None
            if score is not None and score < DROPS:
                continue
            kept.setdefault(c.kind, []).append(c)
            yield (
                c
                if score is None or c.raw_score is not None
                else replace(c, raw_score=_chance(score))
            )
        lengths, _ = _lengths(context)
        for kind in sorted(READ_LOOSELY & wanted & {*model.kinds}):
            more = sorted(
                ((scores[kind], s) for s, scores in zip(spans, marked.scores, strict=True)),
                key=lambda item: (-item[0], item[1].start),
            )
            if kind == RENEWAL:
                more = [] if kept.get(kind) else more[:1]
            for score, s in more:
                if score <= ADDS:
                    break
                if any(c.start < s.end and s.start < c.end for c in kept.get(kind, ())):
                    continue
                value = read_loosely(kind, view.text, s.start, s.end, lengths)
                if value is None or (
                    kind == LAW and any(c.value == value for c in kept.get(kind, ()))
                ):
                    continue
                c = Candidate(
                    kind=kind,
                    start=s.start,
                    end=s.end,
                    value=value,
                    rule_id="model",
                    raw_score=_chance(score),
                )
                kept.setdefault(kind, []).append(c)
                yield c


def _chance(score: float) -> float:
    return 1 / (1 + exp(-max(-30.0, min(30.0, score))))


def _says_more(alone: Candidate, read: Candidate) -> bool:
    """Tell whether the opening words of a list add to what its item says alone."""
    if isinstance(alone.value, ChangeOfControlValue):
        return read.rule_id == "ends" != alone.rule_id
    return isinstance(alone.value, InsuranceValue)


def _in_lists(
    text: str, sentences: tuple[Span, ...], lengths: list[Lasting], wanted: frozenset[str]
) -> dict[tuple[str, int], Candidate]:
    """Read the items of lists together with the words that open the list.

    A reading that needs the opening words takes the place of what the item says alone.
    """
    out: dict[tuple[str, int], Candidate] = {}
    insures = INSURANCE in wanted and not is_insurance(text)
    for item in items(text, sentences):
        s = item.sentence
        for kind, value, rule, at in _read_item(item, lengths, wanted, insures=insures):
            if at[1] > item.opening + 2 and (kind, s.start) not in out:
                out[kind, s.start] = _whole(kind, s, value, rule, Part("action", *item.place(*at)))
    return out


def _read_item(
    item: Item, lengths: list[Lasting], wanted: frozenset[str], *, insures: bool
) -> Iterator[tuple[str, object, str, tuple[int, int]]]:
    words, end = item.text, len(item.text)
    if ASSIGNMENT in wanted and (moved := find_assignment(words, 0, end)):
        yield ASSIGNMENT, moved.value, moved.value.rule, (moved.start, moved.end)
    near = min(end, item.opening + _NEAR)
    if (
        AUDIT in wanted
        and _INCLUDES.search(words, 0, item.opening) is None
        and (look := find_audit(words, 0, near, item.lengths(lengths)))
    ):
        yield AUDIT, look.value, "right_to_look", (look.start, look.end)
    if (
        insures
        and _TO_HOLD.search(words, 0, item.opening)
        and (cover := find_insurance(words, 0, end))
    ):
        yield INSURANCE, cover.value, "must_insure", (cover.start, cover.end)
    if CONTROL in wanted and (sold := find_change_of_control(words, 0, end)):
        yield CONTROL, sold.value, sold.value.effect, (sold.start, sold.end)


def _whole(
    kind: str,
    s: Span,
    value: object,
    rule: str,
    part: Part,
    length: tuple[int, int] | None = None,
) -> Candidate:
    parts = (part, Part("time", *length)) if length else (part,)
    return Candidate(kind=kind, start=s.start, end=s.end, value=value, rule_id=rule, parts=parts)


def _lengths(context: Context) -> tuple[list[Lasting], list[Lasting]]:
    """Translate each duration once, in source order, for all the sentence readers."""
    lengths: list[Lasting] = []
    windows: list[Lasting] = []
    for d in sorted(context.results("duration"), key=lambda e: e.start):
        if not (at := context.to_view(d.span)):
            continue
        doubt = None
        if (words := d.attribute("words_say")) is not None:
            if isinstance(d.value, DurationValue):
                doubt = f"the words say {words} and the figures say {d.value.count}"
            else:
                doubt = "the words and figures disagree about the length of time"
        elif d.attribute("choices"):
            doubt = "the text gives alternative lengths of time"
        elif d.attribute("check_limits"):
            doubt = "the two limits do not give a single countable period"
        clear = bool(d.attribute("clear_days"))
        if d.value is None or isinstance(d.value, DurationValue):
            lengths.append(Lasting(at.start, at.end, d.value, doubt, clear))
        elif isinstance(d.value, RangeValue) and isinstance(d.value.low, DurationValue):
            high = d.value.high if isinstance(d.value.high, DurationValue) else None
            low = d.value.low
            if high and (low.unit, low.business) != (high.unit, high.business):
                doubt = "the two limits use different units or calendars"
            windows.append(
                Lasting(
                    at.start,
                    at.end,
                    low,
                    doubt,
                    clear,
                    high,
                    lower_open=not d.value.low_inclusive,
                    upper_open=not d.value.high_inclusive,
                )
            )
    return lengths, windows


def _laws(text: str, sentences: tuple[Span, ...]) -> Iterator[Candidate]:
    found = [(s, law) for s in sentences for law in find_laws(text, s.start, s.end)]
    if any(law.own for _, law in found):
        found = [(s, law) for s, law in found if law.own]
    seen: set[LawValue] = set()
    codes = {law.value.code for _, law in found}
    for sentence, law in found:
        if law.value in seen or is_wider(law.value, codes):
            continue
        seen.add(law.value)
        yield Candidate(
            kind=LAW,
            start=sentence.start,
            end=sentence.end,
            value=law.value,
            rule_id="blank" if law.value.name is None else "governs",
            parts=(Part("place", law.start, law.end),),
        )


def _term(
    text: str,
    sentences: tuple[Span, ...],
    times: Times,
    wanted: frozenset[str],
    pointer: Pointer | None,
) -> Iterator[Candidate]:
    ends: list[tuple[EndFind, Span]] = []
    renewals: list[tuple[RenewalFind, int, int]] = []
    for index, s in enumerate(sentences):
        if found := read_end(text, s.start, s.end, times):
            ends.append((found, s))
        if renews := read_renewal(text, s.start, s.end, times):
            more = read_notice(text, s.start, s.end, times, own=True) is not None
            renewals.append((renews, renews.score + more, index))
    until: DateValue | None = None
    date_doubt: str | None = None
    best = max(
        ends,
        # "WHEREAS, the term is to expire on 1 May" tells what was agreed before this contract.
        key=lambda item: (
            not _RECITAL.match(text, item[1].start),
            item[0].score,
            -item[1].start,
        ),
        default=None,
    )
    pointed: Pointed | None = None
    if pointer is not None and not wanted.isdisjoint((END, NOTICE)):
        best, pointed = _join(text, sentences, times, best, pointer)
    if best is not None:
        chosen, span = best
        if chosen.value.length and (doubt := times.doubt_at(chosen.part)):
            # Keep the original length for review, but do not count from disputed digits.
            value = replace(chosen.value, outcome="length", date=None)
            best = (
                replace(chosen, value=value, doubt=doubt, worked_out=False, alternatives=()),
                span,
            )
        elif date_doubt := chosen.date_doubt:
            best = replace(chosen, doubt=date_doubt), span
        if not date_doubt:
            until = best[0].value.date
    if best is not None and END in wanted:
        find, s = best
        rule = "counted" if find.worked_out else find.value.outcome
        yield Candidate(
            kind=END,
            start=s.start,
            end=s.end,
            value=find.value,
            alternatives=find.alternatives,
            rule_id=f"model-{rule}" if pointed else rule,
            raw_score=1 / (1 + exp(-pointed.score)) if pointed else None,
            parts=(Part("time", *find.part),) if find.part else (),
            attributes={
                **({"worked_out": True} if find.worked_out else {}),
                **({"doubt": find.doubt} if find.doubt else {}),
            },
        )
    if not renewals:
        return
    renewal, _, index = max(renewals, key=lambda item: (item[1], -item[2]))
    s = sentences[index]
    if RENEWAL in wanted:
        doubt = renewal.doubt or times.doubt_at(renewal.part)
        yield Candidate(
            kind=RENEWAL,
            start=s.start,
            end=s.end,
            value=replace(renewal.value, length=None) if doubt else renewal.value,
            rule_id=renewal.value.how,
            parts=(Part("time", *renewal.part),) if renewal.part else (),
            attributes={
                **({"doubt": doubt} if doubt else {}),
                **({"max_renewals": renewal.max_renewals} if renewal.max_renewals else {}),
            },
        )
    if NOTICE not in wanted or renewal.value.how == "none":
        return
    if found_notice := _notice(text, sentences, index, times):
        notice, span = found_notice
        yield Candidate(
            kind=NOTICE,
            start=span.start,
            end=span.end,
            value=notice.value,
            rule_id="notice",
            parts=(Part("time", notice.start, notice.end),),
            attributes={
                **notice.attributes(until, automatic=renewal.value.how == "automatic"),
                **({"date_doubt": date_doubt} if date_doubt else {}),
            },
        )


def _join(
    text: str,
    sentences: tuple[Span, ...],
    times: Times,
    ruled: tuple[EndFind, Span] | None,
    pointer: Pointer,
) -> tuple[tuple[EndFind, Span] | None, Pointed | None]:
    """Choose between the end that the rules found and the sentence the model points at.

    The second value is there when the model decided.
    """
    also = (sentences.index(ruled[1]),) if ruled else ()
    order = pointer.point(text, sentences, also)
    if not order or order[0].score <= 0:
        return ruled, None
    top = order[0]
    if ruled is not None:
        find, chosen = ruled
        same = top.span == chosen
        if same and find.value.outcome != "event":
            return ruled, None
        own = next(p.score for p in order if p.span == chosen)
        if not same and top.score <= own + OVERRULES:
            return ruled, None
    # A list lead-in may point at the next sentence. Stop there, even for a very short date.
    span = top.span
    passage_end = span.end
    if _GOES_ON.search(text, max(span.start, span.end - 12), span.end):
        following = sentences.index(span) + 1
        if following < len(sentences):
            passage_end = sentences[following].end
    read = read_pointed_end(text, span.start, min(passage_end, span.end + 400), times)
    if read is None or (ruled is not None and read.value == ruled[0].value):
        return ruled, None
    if read.part and read.part[1] > span.end:
        span = Span(span.start, passage_end)
    return (read, span), top


def _notice(
    text: str, sentences: tuple[Span, ...], index: int, times: Times
) -> tuple[NoticeFind, Span] | None:
    """Look in the sentence of the renewal, then around it, then in the whole contract."""
    near = range(max(0, index - 2), min(len(sentences), index + 4))
    order = [index, *(i for i in near if i != index)]
    order += [i for i in range(len(sentences)) if i not in near]
    for i in order:
        span = sentences[i]
        if i != index and not ends_a_term(text[span.start : span.end]):
            continue
        if notice := read_notice(text, span.start, span.end, times, own=i == index):
            return notice, span
    return None


def _times(text: str, context: Context, lengths: list[Lasting], windows: list[Lasting]) -> Times:
    dates: list[Dated] = []
    made = starts = both = None
    for e in sorted(context.results("date"), key=lambda e: e.start):
        if isinstance(e.value, DateValue) and (at := context.to_view(e.span)):
            if text[at.start : at.end].isspace():
                continue  # the day on which a page was printed
            others = tuple(v for v in e.alternatives if isinstance(v, DateValue))
            day = Dated(at.start, at.end, e.value, others)
            if not dates or (dates[-1].start, dates[-1].end) != (day.start, day.end):
                dates.append(day)  # the day of a signature can also be the date of the contract
            if e.kind == "date.agreement":
                made = made or day
                if e.attribute("effective"):
                    both = both or day
            elif e.kind == "date.effective":
                starts = starts or day
    if own := own_lengths(text):
        lengths = sorted([*lengths, *own], key=lambda item: item.start)
    return Times(dates, lengths, made, starts or both, is_loan(text), windows)


def register(registry: Registry) -> None:
    """Add the extractor and its values."""
    _add_values(registry)
    registry.add(KeyFactsExtractor())


def register_with(registry: Registry, folder: str | Path) -> None:
    """Add the extractor that has a model, to a registry without the one that has none."""
    _add_values(registry)
    registry.add(PointedKeyFactsExtractor(folder))


def _add_values(registry: Registry) -> None:
    registry.add_value("keyfacts.law", LawValue)
    registry.add_value("keyfacts.end", EndValue)
    registry.add_value("keyfacts.renewal", RenewalValue)
    registry.add_value("keyfacts.assignment", AssignmentValue)
    registry.add_value("keyfacts.termination", TerminationValue)
    registry.add_value("keyfacts.exclusion", LiabilityExclusion)
    registry.add_value("keyfacts.exclusivity", ExclusivityValue)
    registry.add_value("keyfacts.non_compete", NonCompeteValue)
    registry.add_value("keyfacts.audit", AuditValue)
    registry.add_value("keyfacts.insurance", InsuranceValue)
    registry.add_value("keyfacts.ownership", OwnershipValue)
    registry.add_value("keyfacts.first_refusal", FirstRefusalValue)
    registry.add_value("keyfacts.non_solicit", NonSolicitValue)
    registry.add_value("keyfacts.change_of_control", ChangeOfControlValue)
    registry.add_value("keyfacts.no_challenge", NoChallengeValue)


def register_with_finder(registry: Registry, folder: str | Path) -> None:
    """Add the extractor whose model marks the sentences of every kind."""
    _add_values(registry)
    registry.add(FoundKeyFactsExtractor(folder))
