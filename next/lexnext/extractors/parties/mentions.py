# SPDX-License-Identifier: MIT
# ruff: noqa: E501, RUF001 - long patterns, and dashes and quotes as contracts print them
"""Finding every place that refers to a party."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from itertools import pairwise
from operator import attrgetter, itemgetter

from lexnext.scanning import Scanner, has_words

from .identity import CompanyNames
from .introduction import Draft
from .legal_forms import ORG_WORDS, strip_form
from .names import BLANK_RE, longer_name_end
from .places import place_code
from .records import Alias, Mention, MentionKind, Reference
from .roles import is_role, only_role

_DEFINED = Scanner(r"[\"“]\s*(?:(?i:the)\s+)?([A-Z][^\"”“]{2,70}?)\s*,?\s*[\"”]")
_AFTER_OK = frozenset(
    [
        "shall",
        "will",
        "may",
        "must",
        "has",
        "have",
        "is",
        "are",
        "was",
        "and",
        "or",
        "agrees",
        "agree",
        "at",
        "in",
        "of",
        "to",
        "by",
        "for",
        "with",
        "on",
        "under",
        "upon",
        "from",
        "as",
        "hereby",
        "not",
        "be",
        "been",
        "if",
        "the",
        "a",
        "an",
        "that",
        "which",
        "who",
        "when",
        "where",
        "i",
        "ii",
        "iii",
        "iv",
        "v",
        "by",
        "name",
        "title",
        "date",
        "its",
    ]
)


def _flex(form: str) -> str:
    return r"\s+".join(re.escape(w) for w in form.split())


def _signed_stem(text: str, draft: Draft, core: str, taken: set[str]) -> Alias | None:
    """Read 'North Harbour Suppliers' before 'Supplier: NORTH HARBOUR SUPPLIERS, INC.'."""
    if draft.source != "signature" or len(draft.aliases) != 1:
        return None
    label = draft.aliases[0]
    words = core.split()
    if (
        not label.is_role
        or label.end >= draft.start
        or text[label.end : draft.start].strip() not in ("", ":")
        or len(words) < 3
        or core.lower() in taken
        or not is_role(core)
        or only_role(core)
        or words[-1].lower().removesuffix("s") != label.text.lower()
    ):
        return None
    # The complete name without its legal form must appear independently
    # at least twice in the body. A prefix of another company does not count.
    name = core.title() if core.isupper() else core
    if not all(word[0].isupper() for word in name.split()):
        return None
    pattern = re.compile(rf"(?<![\w.@/\-]){_flex(name)}(?=\s+[a-z])")
    hits = pattern.finditer(text, 0, label.start)
    first = next(hits, None)
    if first and next(hits, None):
        return Alias(name, *first.span(), is_role=False, stated=False)
    return None


_AFTER_PLACE = frozenset(
    {"city", "county", "town", "borough", "parish", "district", "council", "tribe"}
)
_OFFICES = frozenset({"office", "secretary", "minister", "ministry", "department", "agency"})


def short_names(text: str, draft: Draft, taken: set[str]) -> list[Alias]:
    """Find short forms of a name that the contract uses without defining them."""
    if not draft.name or BLANK_RE.fullmatch(draft.name):
        return []
    core = strip_form(draft.name)
    options: list[str] = []
    if draft.kind == "individual":
        words = [
            w
            for w in re.findall(r"[\w'’\-]+", core)
            if w.lower() not in {"jr", "sr", "dr", "mr", "ms", "mrs", "ii", "iii", "phd", "md"}
        ]
        if len(words) >= 2:
            options.append(words[-1])
    else:
        words = core.split()
        # "Wire" is the trade of the Wire Makers Union, and not a name for it.
        least = 1 if words[-1:] and words[-1].lower() in {"union", "federation"} else 0
        # "Transport for Leeds" is not "Transport", and "Leeds City Council" is not "Leeds".
        # "The Office" and "the Government" do stand for the longer name.
        second = words[1].lower() if len(words) > 1 else ""
        joined = second == "for" and words[0].lower() not in _OFFICES
        if second in _AFTER_PLACE or joined or (second == "and" and draft.kind == "government"):
            least = 1
        for size in range(len(words) - 1, least, -1):
            options.append(" ".join(words[:size]).rstrip(" ,&"))
        initials = "".join(
            w[0]
            for w in re.findall(r"[A-Za-z][\w.]*", draft.name)
            if w.lower() not in {"of", "and", "the"}
        )
        if len(initials) >= 3:
            options.append(initials.upper())
            core_initials = "".join(
                w[0]
                for w in re.findall(r"[A-Za-z][\w.]*", core)
                if w.lower() not in {"of", "and", "the"}
            )
            if len(core_initials) >= 3:
                options.append(core_initials.upper())
    known = {a.text.lower() for a in draft.aliases}
    out: list[Alias] = []
    if stem := _signed_stem(text, draft, core, taken):
        out.append(stem)
    for option in dict.fromkeys(options):
        low = option.lower()
        if (
            len(option) < 3
            or low in known
            or low in taken
            or low in ORG_WORDS
            or low in _COMMON
            or place_code(low)
            or re.fullmatch(r"[ivx]{2,5}", low)
            or is_role(option)
            or low.split()[-1] in {"of", "and", "the", "for", "in", "&"}
        ):
            continue
        for spelling in dict.fromkeys((option, option.title(), option.upper())):
            if not has_words(text, spelling.split()):
                continue
            pattern = re.compile(rf"(?<![\w.@/]){_flex(spelling)}(?![\w@]|\.\w)")
            for hit in pattern.finditer(text, draft.end):
                if text[max(0, hit.start() - 80) : hit.start()].rstrip().endswith("http://"):
                    continue
                out.append(Alias(spelling, *hit.span(), is_role=False, stated=False))
                break
            else:
                continue
            break
    return out


def used_short_names(
    text: str, ids: list[str], candidates: list[list[Alias]], mentions: list[Mention]
) -> list[list[Alias]]:
    """Keep the first independent use of each inferred name, outside longer party names."""
    if not any(candidates):
        return candidates
    seen: dict[tuple[str, str], Alias] = {}
    for mention in mentions:
        if mention.kind != "short_name" or len(mention.party_ids) != 1:
            continue
        name = " ".join(text[mention.start : mention.end].split())
        key = mention.party_ids[0], name.casefold()
        if key not in seen:
            seen[key] = Alias(name, mention.start, mention.end, is_role=False, stated=False)
    return [
        [used for alias in group if (used := seen.get((party, alias.text.casefold())))]
        for party, group in zip(ids, candidates, strict=True)
    ]


_COMMON = frozenset(
    [
        "homes",
        "the united",
        "general",
        "national",
        "regional",
        "northern",
        "southern",
        "eastern",
        "western",
        "central",
        "royal",
        "institute",
        "society",
        "american",
        "united",
        "first",
        "new",
        "north",
        "south",
        "east",
        "west",
        "global",
        "international",
        "world",
        "the",
        "great",
        "royal",
        "premier",
        "standard",
        "universal",
        "advanced",
        "pacific",
        "atlantic",
        "central",
        "federal",
        "state",
        "city",
        "town",
        "county",
        "digital",
        "modern",
        "master",
        "super",
        "summit",
        "northern",
        "southern",
        "eastern",
        "western",
        "home",
        "total",
        "best",
    ]
)


_OFFICE = re.compile(
    r"(?i)department|ministry|office|agency|commission|minister|secretary(?:\s+of\s+state)?"
)
_OF_ANOTHER = re.compile(r"\s+(?:of|for)\s+(?:the\s+)?[A-Z]\w*")


def _names_a_subject(text: str, title: str) -> bool:
    """'ALDER TOOLS' may use 'Alder shall' later. 'Alder County' alone is no evidence."""
    if not has_words(text, title.split()):
        return False
    return any(
        _SUBJECT_VERB.match(text, m.end()) or text[m.end() : m.end() + 2] in {"'s", "’s"}
        for m in re.finditer(rf"(?<![\w.@/]){_flex(title)}(?![\w@]|\.\w)", text)
    )


def _surfaces(
    text: str, drafts: list[Draft], ids: list[str], extra: list[list[Alias]]
) -> dict[str, tuple[set[str], MentionKind, bool]]:
    """Collect spellings to look for and which parties use them."""
    surfaces: dict[str, tuple[set[str], MentionKind, bool]] = {}
    with_ending: set[str] = set()

    def add(form: str, party: str, kind: MentionKind, role: bool) -> None:
        key = re.sub(r"\s+", " ", form).strip()
        if len(key) < 2:
            return
        entry = surfaces.setdefault(key, (set(), kind, role))
        entry[0].add(party)

    for draft, party, shorts in zip(drafts, ids, extra, strict=True):
        if draft.name:
            for form in {
                draft.name,
                draft.name.upper(),
                draft.name.title() if draft.name.isupper() else draft.name,
            }:
                add(form, party, "name", False)
            core = strip_form(draft.name)
            if (
                core != draft.name
                and len(core) > 2
                and core.lower() not in ORG_WORDS
                and core.lower() not in _COMMON
                and not is_role(core)
            ):
                for form in {core, core.upper(), core.title() if core.isupper() else core}:
                    add(form, party, "short_name", False)
            elif core != draft.name and len(core) >= 2 and " " not in core:
                # "North" alone is too common. "North, Incorporated" is a full name.
                with_ending.update((core, core.upper()))
        for alias in draft.aliases:
            for form in {
                alias.text,
                alias.text.upper(),
                alias.text.title() if alias.text.isupper() and len(alias.text) > 4 else alias.text,
            }:
                add(form, party, "alias", alias.is_role)
            if alias.is_role and not alias.text.lower().endswith("s"):
                add(alias.text[0].upper() + alias.text[1:], party, "alias", True)
        for alias in shorts:
            add(alias.text, party, "short_name", False)
            if len(alias.text) > 4:
                add(alias.text.upper(), party, "short_name", False)
                if alias.text.isupper() and _names_a_subject(text, alias.text.title()):
                    add(alias.text.title(), party, "short_name", False)
    for form in sorted(with_ending):
        surfaces.setdefault(form, (set(), "short_name", False))
    return surfaces


def find_mentions(
    text: str, drafts: list[Draft], ids: list[str], extra: list[list[Alias]]
) -> list[Mention]:
    """Find every use of a party's name or labels, leaving out other defined terms."""
    surfaces = _surfaces(text, drafts, ids, extra)
    order = [s for s in sorted(surfaces, key=len, reverse=True) if has_words(text, s.split())]
    if not order:
        return []
    pattern = re.compile(
        rf"(?<![\w@/])(?<!\w[.\-])(?:{'|'.join(_flex(s) for s in order)})(?!\w)(?!\.(?:com|net|org)\b)(?![\-@]\w)"
    )
    companies = CompanyNames(drafts)
    own_names = " | ".join((d.name or "").lower() for d in drafts)
    blocked = _blocked_terms(text, surfaces)
    term = next(blocked, None)
    order_of = {party: i for i, party in enumerate(ids)}
    out = []
    consumed = 0
    for match in pattern.finditer(text):
        if match.start() < consumed:
            continue
        surface = re.sub(r"\s+", " ", match[0])
        parties, kind, role = surfaces[surface]
        end = match.end()
        if resolved := companies.resolve(text, match.start(), end):
            consumed = resolved.end
            if not resolved.parties:
                continue
            parties = {ids[i] for i in resolved.parties}
            kind = "name" if resolved.is_name else "alias"
            end = resolved.end
        if not parties:
            continue
        while term and term.end() <= match.start():
            term = next(blocked, None)
        if term and term.start() <= match.start() and end <= term.end():
            continue
        if (
            _OFFICE.fullmatch(surface)
            and (other := _OF_ANOTHER.match(text, end))
            and re.sub(r"\s+", " ", surface + other[0]).lower() not in own_names
        ):
            continue  # "the Department of Energy" is not "the Department"
        if role and not _is_reference(text, match.start(), end):
            continue
        if not role and end == match.end() and longer_name_end(text, end, surface):
            continue
        if len(parties) > 1 and re.search(
            r"(?i)\b(?:each|such|any|either|another|no|every|that|one)\s+(?:other\s+)?$",
            text[max(0, match.start() - 16) : match.start()],
        ):
            continue
        out.append(
            Mention(match.start(), end, tuple(sorted(parties, key=order_of.__getitem__)), kind)
        )
    return out


def _blocked_terms(
    text: str, surfaces: dict[str, tuple[set[str], MentionKind, bool]]
) -> Iterator[re.Match[str]]:
    """Find uses of longer defined terms that contain a party label.

    Use the actual extent of each occurrence. "Records of Supplier" may have
    extra spaces before "Supplier" or be printed in capitals where it is used.
    """
    known = {name.casefold() for name, (parties, _, _) in surfaces.items() if parties}
    lengths = sorted({len(name.split()) for name in known})
    terms = set()
    for match in _DEFINED.finditer(text):
        if re.search(r"\n\s*\n", match[1]):
            continue
        term = " ".join(match[1].split()).strip(" .,")
        if term.endswith(")") and "(" not in term:
            term = term[:-1].rstrip()  # a closing quote printed just outside the parentheses
        if term.casefold() in known:
            continue
        words = term.casefold().split()
        if any(
            " ".join(words[i : i + size]) in known
            for size in lengths
            for i in range(len(words) - size + 1)
        ):
            terms.add(term)
    if terms:
        choices = "|".join(_flex(term) for term in sorted(terms, key=lambda s: (-len(s), s)))
        yield from re.finditer(rf"(?<!\w)(?:{choices})(?:s|es)?(?!\w)", text, re.I)


def _is_reference(text: str, start: int, end: int) -> bool:
    """Tell a role label from the same word inside a longer term ("Company Products")."""
    label = text[start:end]
    after = text[end : end + 40]
    before = text[max(0, start - 30) : start]
    upper = label.isupper()
    follow = re.match(r"\s+([A-Z][\w\-]*)", after)
    if (
        follow
        and not upper
        and follow[1].lower() not in _AFTER_OK
        and "\n\n" not in after[: follow.start(1)]
    ):
        return False
    lead = re.search(r"(?:^|[\s(])([A-Za-z][\w\-]*)\s+$", before)
    if lead:
        word = lead[1]
        if (
            word.lower() in {"a", "an", "any", "another", "other", "no", "every", "third-party"}
            and not upper
        ):
            return False
        sentence_start = bool(re.search(r"(?:[.;:!?\n(]|^)\s*[A-Za-z][\w\-]*\s+$", before))
        if (
            word[0].isupper()
            and not word.isupper()
            and not upper
            and not sentence_start
            and word.lower() not in _LEAD_OK
        ):
            return False
    return True


_LEAD_OK = frozenset(
    [
        "the",
        "and",
        "or",
        "if",
        "by",
        "for",
        "to",
        "of",
        "that",
        "such",
        "with",
        "as",
        "between",
        "from",
        "when",
        "upon",
        "unless",
        "should",
        "both",
        "neither",
        "either",
        "each",
        "where",
        "while",
        "but",
        "any",
        "all",
        "provided",
        "whereas",
        "because",
    ]
)

_ALL = re.compile(
    r"(?<!\w)(?:(?:[Bb]oth|[Aa]ll)\s+(?:of\s+)?(?:the\s+)?[Pp]arties|[Nn]either\s+(?:of\s+the\s+)?[Pp]art(?:y|ies)|[Ee]ither\s+(?:of\s+the\s+)?[Pp]art(?:y|ies)|[Ee]ach\s+(?:of\s+the\s+)?[Pp]art(?:y|ies)|"
    r"(?:the|The|THE)\s+(?:[Pp]arties|PARTIES)(?:\s+(?:hereto|to\s+this\s+[Aa]greement))?|Parties(?=['’]?\s))(?!\w)"
)
_OTHER = re.compile(r"(?<!\w)(?:the|The)\s+other\s+[Pp]arty(?!\w)")
_SUCH = re.compile(r"(?<!\w)(?:(?<!any\s)[Ss]uch|[Tt]hat|the\s+said)\s+[Pp]arty(?!\w)")
_PRONOUN = re.compile(r"(?<!\w)(?:it|its|itself|It|Its)(?!\w|['’]s)")
_EITHER_ROLE = re.compile(
    r"(?<!\w)(?:Receiving|Disclosing|Indemnifying|Indemnified|Defaulting|Non-?[Dd]efaulting|Breaching|Non-?[Bb]reaching|Terminating|Non-?[Tt]erminating|Affected|Notifying|Requesting|Prevailing|Recipient|Discloser)(?:\s+Party)?(?!\w)"
)
_SENTENCE = re.compile(r"(?<=[.;:?!])\s+(?=[\"“(A-Z0-9])|\n\s*\n")
_SUBJECT_VERB = re.compile(
    r"\s{0,6}(?:,[^,]{0,80},)?\s{0,6}(?:hereby\s{1,6})?(?:shall|will|may|must|agrees?|represents?|warrants?|acknowledges?|has|is|was|grants?|undertakes?|covenants?|desires?|wishes|owns?|intends?|believes?|becomes?|fails?|does|can|warrants)\b"
)
_NOT_PARTY_IT = re.compile(
    r"(?i)\bit\s+(?:is|was|being|shall\s+be|would\s+be|may\s+be)\s+(?:hereby\s+|mutually\s+|expressly\s+|further\s+)*(?:agreed|understood|acknowledged|intended|necessary|possible|the\s+intent|deemed|determined|impossible|appropriate|reasonable|clear)"
)
_THING = re.compile(
    r"(?i)\b(?:this|the|any|each|such)\s+(?:agreement|product|products|software|section|term|site|license|notice|information|program|article|service|system|territory|provision|event|facility|contract|amendment|content|property|technology|material|network)\b"
)


def find_references(
    text: str, mentions: list[Mention], ids: list[str], defined: set[str]
) -> list[Reference]:
    """Resolve "each party", "the other party", "such party" and safe uses of "it"."""
    if not ids:
        return []
    out: list[Reference] = []
    everyone = tuple(ids)
    edges = [0, *(m.end() for m in _SENTENCE.finditer(text)), len(text)]
    cursor = 0
    for left, right in pairwise(edges):
        start = cursor
        while cursor < len(mentions) and mentions[cursor].start < right:
            cursor += 1
        inside = mentions[start:cursor]
        found = [
            Reference(m.start(), m.end(), everyone, "collective", 0.95)
            for m in _ALL.finditer(text, left, right)
        ]
        for match in _EITHER_ROLE.finditer(text, left, right):
            # The mentions are ordered and do not overlap.
            next_name = bisect_right(inside, match.start(), key=attrgetter("end"))
            if (
                re.sub(r"\s+", " ", match[0]) not in defined
                and (next_name == len(inside) or inside[next_name].start >= match.end())
                and (match[0].endswith("arty") or match[0] in {"Recipient", "Discloser"})
            ):
                found.append(Reference(match.start(), match.end(), everyone, "either_role", 0.6))
        singles = [m for m in inside if len(m.party_ids) == 1]
        shared = sorted(r.end for r in found)
        for match in _OTHER.finditer(text, left, right):
            index = bisect_right(singles, match.start(), key=attrgetter("end")) - 1
            last = bisect_right(shared, match.start()) - 1
            named = (
                index >= 0
                and match.start() - singles[index].end < 220
                and (last < 0 or shared[last] < singles[index].end)
                and len(_joined(text, singles, index)) == 1
            )
            if len(ids) == 2 and named:
                other = tuple(i for i in ids if i != singles[index].party_ids[0])
                found.append(Reference(match.start(), match.end(), other, "other_party", 0.75))
            else:
                # The sole known party cannot be its own counterparty. Among three
                # or more, a singular "other party" after a name is ambiguous.
                possible = everyone if len(ids) > 1 and not named else ()
                found.append(Reference(match.start(), match.end(), possible, "other_party", 0.5))
        # "Such party" refers to the most recent antecedent in the text, regardless
        # of the order in which the different kinds of references were found.
        if _SUCH.search(text, left, right):
            earlier: list[Mention | Reference] = [*inside, *found]
            earlier.sort(key=attrgetter("end"))
            for match in _SUCH.finditer(text, left, right):
                at = bisect_right(earlier, match.start(), key=attrgetter("end"))
                if at:
                    parties = earlier[at - 1].party_ids
                    found.append(Reference(match.start(), match.end(), parties, "such_party", 0.7))
        found.extend(_pronouns(text, left, right, singles, found, everyone))
        out.extend(found)
    out.sort(key=lambda r: (r.start, r.end))
    return out


_BESIDE = re.compile(
    r"(?:['’]s)?,?\s{0,6}(?:\(\s{0,6})?(?:(?:and|or|and/or|as\s{1,6}well\s{1,6}as),?\s{1,6})?(?=(?:(?:any|each|all)\s{1,6}of\s{1,6})?(?P<its>its)\s{1,6}(?:respective\s{1,6}|permitted\s{1,6})?"
    r"(?:successors?|affiliates?|assign(?:s|ees)|officers?|directors?|employees?|agents?|counsel|representatives?|subsidiaries|parent|licensors?|licensees?|contractors?|subcontractors?|shareholders?|heirs|customers?)\b)"
)
_RIVAL_NOUN = re.compile(
    r"(?i)\b(?:any|each|every|third|another|no)\s+(?!party\b)[a-z]|\b(?:affiliates?|customers?|subsidiar(?:y|ies)|compan(?:y|ies)|person|entity|sublicensees?|distributors?)\b"
)
_PROMISE = r"(?:represents?|warrants?|undertakes?|covenants?)"
_ASSURANCE = re.compile(
    rf"\s*(?:hereby\s+)?{_PROMISE}(?:\s+and\s+{_PROMISE})?\s+(?:to|with)\s+(?:the\s+)?"
    r"(?:(?-i:[A-Z])[\w'’.-]*\s+){1,8}(?:as\s+of\s+the\s+date\s+hereof\s+)?that\s+",
    re.I,
)


def _joined(text: str, items: list[Mention], index: int) -> tuple[str, ...]:
    """Return the parties of a mention, with those joined to it by "and" or "or"."""
    ids = set(items[index].party_ids)
    while index > 0 and re.fullmatch(
        r",?\s+(?:and|or|and/or)\s+(?:the\s+)?", text[items[index - 1].end : items[index].start]
    ):
        index -= 1
        ids |= set(items[index].party_ids)
    return tuple(ids)


def _pronouns(
    text: str,
    left: int,
    right: int,
    singles: list[Mention],
    shared: list[Reference],
    everyone: tuple[str, ...],
) -> list[Reference]:
    """Resolve "it" and "its" when one party is the subject and nothing else competes."""
    if not _PRONOUN.search(text, left, right):
        return []
    out = []
    subjects = []
    beside = {}
    for index, mention in enumerate(singles):
        if _SUBJECT_VERB.match(text, mention.end, right):
            joined = _joined(text, singles, index)
            subjects.append((mention.end, tuple(i for i in everyone if i in joined)))
        if match := _BESIDE.match(text, mention.end, right):
            beside[match.start("its")] = mention.party_ids
    subjects += [
        (r.end, everyone)
        for r in shared
        if r.kind == "collective"
        and re.match(r"(?i)(?:each|either|neither)", text[r.start : r.end])
        and _SUBJECT_VERB.match(text, r.end, right)
    ]
    subjects.sort(key=itemgetter(0))
    named: list[Mention | Reference] = [*singles, *shared]
    named.sort(key=attrgetter("start"))
    for match in _PRONOUN.finditer(text, left, right):
        pos = match.start()
        if near := beside.get(pos):
            out.append(Reference(pos, match.end(), near, "pronoun", 0.85))
            continue
        if _NOT_PARTY_IT.match(text, pos):
            continue
        before = bisect_right(subjects, pos, key=itemgetter(0))
        if not before:
            continue
        end, parties = subjects[before - 1]
        if pos - end > 200:
            continue
        between = text[end:pos]
        thing = _THING.search(between)
        if _RIVAL_NOUN.search(between) or (thing and match[0].lower() != "its"):
            continue
        # "Buyer shall tell Seller that it must pay" does not settle who owes payment.
        start = bisect_left(named, end, key=attrgetter("start"))
        stop = bisect_left(named, pos, start, key=attrgetter("start"))
        rivals = any(
            not m.party_ids or not set(m.party_ids) <= set(parties) for m in named[start:stop]
        )
        # In "Buyer warrants to Seller that it ...", Buyer gives the warranty.
        if rivals and not _ASSURANCE.fullmatch(between):
            continue
        score = 0.8 if not rivals and len(between) < 100 and not thing else 0.6
        out.append(Reference(pos, match.end(), parties, "pronoun", score))
    return out
