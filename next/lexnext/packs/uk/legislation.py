# ruff: noqa: E501
"""Finds references to UK Acts, Measures, statutory instruments and court rules."""

from __future__ import annotations

import json
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from importlib.resources import files

from lexnext import (
    Candidate,
    Context,
    ExtractorSpec,
    LazyResource,
    Link,
    ReferenceValue,
    TextView,
)

from .pinpoints import (
    BEFORE_WORK,
    Item,
    Pairs,
    Provision,
    after_work,
    chain_before,
    find_provisions,
    url_path,
)
from .titles import TITLES, TOKEN, TitleTable, normalise

SITE = "https://www.legislation.gov.uk/"
_MAX_TITLE_WORDS = 60
_WINDOW = 500

# -- numbers ------------------------------------------------------------------------------------

_NO = r"(?:/|\s{0,2},?\s{0,2}[Nn]os?\.?\s{0,2})"
_SI = re.compile(
    r"(?<![A-Za-z.])(?P<kind>S\.?\s?S\.?\s?I\.?|W\.?\s?S\.?\s?I\.?|S\.?\s?I\.?|S\.?\s?R\.?\s?(?:&|and)\s?O\.?"
    r"|S\.?\s?R\.?(?:\s?\(N\.?\s?I\.?\))?)"
    r"\s{0,2}(?P<year>(?:19|20)[0-9]{2})\s{0,2}" + _NO + r"\s{0,2}(?P<number>[0-9]{1,4})(?![0-9])"
    r"(?P<series>(?:\s{0,2}\((?:W|C|N\.?\s?I|L|S|Cy)\.?\s?[0-9]{1,4}\)){0,3})"
)
_NEXT_INSTRUMENT = re.compile(
    r"\s{0,2}(?:,(?:\s{1,2}and)?|and|or)\s{1,2}(?:(?P<year>(?:19|20)[0-9]{2})/(?P<number>[0-9]{1,4})(?![0-9/])"
    r"|(?P<bare>[0-9]{2,4})(?=[,;.)]|\s{1,2}and\b|\s*$))"
)
_MEASURE = re.compile(
    r"(?<![0-9])(?P<year>(?:19|20)[0-9]{2})\s{1,2}Measure\s{1,2}No\.?\s{0,2}(?P<number>[0-9]{1,2})(?![0-9])"
)
_LATER_NUMBER = re.compile(
    r"\s{0,2}[(\[]?\s?[Nn]o\.?\s{0,2}(?P<number>[0-9]{1,4})(?![0-9])"
    r"(?:\s{0,2}\((?:N\.?\s?I|W|C)\.?\s?[0-9]{1,3}\))?[)\]]?"
)
_CHAPTER = re.compile(
    r"(?<![0-9/])(?P<year>1[2-9][0-9]{2}|20[0-9]{2})\s{1,2}(?P<kind>c(?:h|ap)?\.?|asp|anaw|asc|nawm|dsc|dccc)"
    r"\s{0,2}(?P<number>[0-9]{1,3})(?![0-9])(?P<ni>\s{0,2}\(N\.?\s?I\.?\))?"
)
_REGNAL = re.compile(
    r"(?<![0-9])(?P<session>[0-9]{1,2}(?:\s?(?:&|and|-|,)\s?[0-9]{1,2}){0,2})\s{1,2}"
    r"(?P<monarch>Vict|Geo|Edw|Eliz|Will(?:iam)?\.?\s?(?:&|and)\s?Mar(?:y)?|Will|Anne?|Cha|Ja|Jac|Hen|Ric)\.?"
    r"\s{0,2}(?P<which>[1-8]|II|IV|VI{0,2}|III|I)?\.?"
    r"(?:,?\s{0,2}(?:sess|st|stat)\.?\s?(?P<part>[1-3]))?"
    r",?\s{0,2}(?:c|ch|cap)\.?\s{0,2}(?P<number>[0-9]{1,3})(?![0-9])"
)
_ROMAN = {"I": "1", "II": "2", "III": "3", "IV": "4", "V": "5", "VI": "6", "VII": "7"}
_LATER_CHAPTER = re.compile(
    r"\s{0,2}[(\[]\s?(?P<kind>c(?:h|ap)?\.?|asp|anaw|asc|nawm)\s{0,2}(?P<number>[0-9]{1,3})"
    r"(?P<ni>\s?\(N\.?\s?I\.?\))?\s?[)\]]"
)
_CHAPTER_TYPES = {
    "asp": "asp",
    "anaw": "anaw",
    "dccc": "anaw",
    "asc": "asc",
    "dsc": "asc",
    "nawm": "mwa",
}

# -- titles -------------------------------------------------------------------------------------

_YEAR = re.compile(r"(?<![0-9A-Za-z/.\-])(?:1[2-9][0-9]{2}|20[0-9]{2})(?![0-9/]|\.[0-9])")
_MORE_YEARS = re.compile(
    r"(?:\s{0,2},\s{0,2}(?:and\s{1,2})?|\s{1,2}(?:and|to|or|&)\s{1,2}|\s?[-\u2013]\s?)"
)
_FALLBACK_WORDS = frozenset({"act", "measure", "regulations", "order", "rules", "scheme"})
_CONNECTORS = frozenset(
    {"and", "of", "the", "for", "to", "in", "on", "etc", "by", "with", "from", "or", "other", "at"}
)
_NOT_FIRST = frozenset(
    [
        "the",
        "this",
        "that",
        "these",
        "those",
        "under",
        "in",
        "by",
        "see",
        "and",
        "or",
        "any",
        "each",
        "such",
        "per",
        "pursuant",
        "section",
        "sections",
        "schedule",
        "part",
        "chapter",
        "regulation",
        "article",
        "rule",
        "paragraph",
        "of",
        "to",
        "for",
        "where",
        "if",
        "when",
        "as",
        "an",
        "a",
        "on",
        "no",
        "said",
        "its",
        "relevant",
        "whereas",
        "although",
        "unless",
        "both",
    ]
)
_FOREIGN = re.compile(
    r"\s{0,2}(?:\((?:Cth|NSW|Vic|Qld|WA|SA|Tas|ACT|NT|NZ|Ir|Ireland|Irl|Singapore|Malaysia|India|"
    r"Canada|Australia|Jersey|Guernsey|Cayman(?: Islands)?|BVI|Bermuda|Hong Kong|Ghana|Kenya|Nigeria|"
    r"South Africa|Isle of Man)\)|of (?:Ireland|Australia|Canada|New Zealand|Singapore|India|Malaysia|"
    r"Bermuda|South Africa|the Cayman Islands|the British Virgin Islands|the Isle of Man|Jersey|Guernsey))"
)
_FOREIGN_BEFORE = re.compile(
    r"\b(?:Irish|Australian|Canadian|Indian|Singapore|Malaysian|Cayman|Bermudian|Jersey|Guernsey|"
    r"BVI|Hong Kong|New Zealand)\b"
)

# -- short forms --------------------------------------------------------------------------------

_CLASS_WORDS = r"Acts?|Measure|Orders?|Regulations|Rules|Scheme|Code"
_QUOTED = re.compile(
    r"""\s{0,2},?\s{0,2}[(\[][^()"\u201c\u2018'\[\]]{0,60}["\u201c\u2018'](?:the\s{1,2})?(?P<name>[^"\u201d\u2019'()]{2,60})["\u201d\u2019'][^()]{0,60}[)\]]"""
)
_BARE = re.compile(
    r"\s{0,2}\((?:the\s{1,2})?(?P<name>[A-Z][A-Za-z]{1,10}(?:\s(?:19|20)[0-9]{2})?)\)"
)
_MEANS = re.compile(
    r"""["\u201c\u2018'](?:the\s{1,2})?(?P<name>[^"\u201d\u2019']{2,60})["\u201d\u2019']\s{0,2}:?\s{0,2}(?:means|refers\sto|is|shall\smean)?\s{0,2}(?:the\s{1,2})?$"""
)
_CLASS_NAME = re.compile(rf"\b(?:{_CLASS_WORDS})\b")
_YEAR_SHORT = re.compile(
    r"\b[Tt]he\s{1,2}(?P<name>(?P<year>(?:1[2-9]|20)[0-9]{2})\s{1,2}(?P<class>Act|Measure|Order|Regulations|Rules))\b"
)
_BACK = re.compile(
    r"\b(?:[Tt]hat|[Tt]hose|(?:[Tt]he\s{1,2})?[Ss]aid)\s{1,2}(?P<class>Act|Measure|Order|Regulations|Rules)\b(?!\s[12])"
)
_PROVISION_OF_ACT = re.compile(
    r"[0-9)A-Z]\s{1,3}(?:of|to|in|under)\s{1,3}the\s{1,3}(?P<act>Act)\b(?!\s{1,2}[12])"
)
_BACK_REACH = 3000
_RELATIVE_REACH = 1500
_RELATIVE_UNITS = frozenset({"section", "subsection", "regulation", "rule", "part"})
_OWN_SECTIONS = re.compile(
    r"\b[Ss]ections?\s{1,3}[0-9][0-9.()a-z]{0,12}\s{1,3}(?:of\s{1,3}(?:this|the)\s{1,3}(?:Agreement|Contract|Deed|Lease|Plan)"
    r"|(?:above|below|hereof))\b"
)
"""Shows that the document calls its own clauses sections."""
_FOLLOWED = re.compile(
    r"\s{0,3}(?:of|to|in|under)\s{1,3}(?:the|this|that|any|each|such|an?|its|[A-Z])\b"
)
_HEADING = re.compile(r"(?:^|\n)\s{0,3}$")
_ACT_TYPES = frozenset(
    [
        "ukpga",
        "asp",
        "nia",
        "anaw",
        "asc",
        "mwa",
        "apni",
        "mnia",
        "ukcm",
        "aep",
        "aosp",
        "aip",
        "apgb",
        "ukla",
        "gbla",
    ]
)
_COURT_RULES = frozenset({"uksi/1998/3132", "uksi/2010/2955"})
_PROCEDURE = re.compile(r"\bProcedure\b.{0,60}\bRules\b|\bRules of the Court\b|\bCourt Rules\b")
_PRACTICE_DIRECTION = re.compile(
    r"\b(?:CPR\s{1,2})?(?:PD|Practice\s{1,2}Direction)\s{1,2}(?P<number>[0-9]{1,2}[A-Z]{1,2})\b"
    r"(?:,?\s{0,2}(?:at\s{1,2})?para(?:graph)?s?\.?\s{0,2}(?P<para>[0-9]{1,2}(?:\.[0-9]{1,2}){0,2}))?"
)

SCORES = {
    "title-and-number": 1.0,
    "title": 0.95,
    "number": 0.95,
    "nickname": 0.85,
    "defined": 0.9,
    "year-short": 0.8,
    "undated": 0.85,
    "relative": 0.5,
    "back-reference": 0.7,
    "practice-direction": 0.9,
    "title-unknown": 0.4,
    "undefined-act": 0.5,
    "year-short-unknown": 0.3,
    "foreign": 0.0,
}
"""Order of trust between rules. These are not probabilities."""


@dataclass(slots=True)
class _Mention:
    """One place where a law is named, before its provisions are attached."""

    start: int
    end: int
    rule: str
    works: tuple[str, ...]
    form: str = "full"
    title: str | None = None
    year: str | None = None
    antecedent: _Mention | None = None
    key: str = ""
    fields: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _Nicknames:
    pattern: re.Pattern[str]
    optional: dict[str, str]
    required: dict[str, str]
    assimilated: dict[str, tuple[str, str]]


def _load_nicknames() -> _Nicknames:
    raw = json.loads(files(__package__).joinpath("data", "nicknames.json").read_text("utf-8"))
    names = sorted(
        (*raw["optional_year"], *raw["assimilated"], *raw["undated"]), key=len, reverse=True
    )
    dated = sorted(raw["required_year"], key=len, reverse=True)
    pattern = re.compile(
        rf"(?<![A-Za-z0-9])(?:(?P<free>{'|'.join(map(re.escape, names))})(?:\s{{1,2}}(?P<year>(?:19|20)[0-9]{{2}}))?"
        rf"|(?P<dated>{'|'.join(map(re.escape, dated))})\s{{1,2}}(?P<must>(?:18|19|20)[0-9]{{2}}))(?![A-Za-z0-9/])"
    )
    return _Nicknames(
        pattern,
        raw["optional_year"],
        raw["required_year"],
        {
            name: (path, title)
            for name, (path, title) in (*raw["assimilated"].items(), *raw["undated"].items())
        },
    )


_NICKNAMES = LazyResource(_load_nicknames)


def jurisdiction_of(path: str) -> str:
    """Return the jurisdiction whose legislature or minister made the law at a path."""
    kind = path.partition("/")[0]
    if kind in {"asp", "ssi", "aosp"}:
        return "gb-sct"
    if kind in {"nia", "apni", "mnia", "nisi", "nisr", "nisro", "aip"}:
        return "gb-nir"
    if kind in {"anaw", "asc", "mwa", "wsi"}:
        return "gb-wls"
    return "gb-eaw" if kind in {"ukcm", "ukci", "aep"} else "gb"


# -- finding works ------------------------------------------------------------------------------


def _si_paths(match: re.Match[str], table: TitleTable) -> tuple[str, ...]:
    letters = re.sub(r"[^A-Z]", "", match["kind"].upper().replace("AND", ""))
    year, number = match["year"], match["number"]
    if letters == "SSI":
        return (f"ssi/{year}/{number}",)
    if letters == "SRO":
        return (f"uksro/{year}/{number}",)
    if letters.startswith("SR"):
        return (f"nisr/{year}/{number}",)
    series = re.sub(r"[^A-Z(]", "", (match["series"] or "").upper())
    if letters == "WSI" or "(W" in series:
        return (f"wsi/{year}/{number}",)
    if "(NI" in series:
        return (f"nisi/{year}/{number}",)
    for kind in ("wsi", "nisi"):
        if table.get(f"{kind}/{year}/{number}"):
            return (f"{kind}/{year}/{number}",)
    return (f"uksi/{year}/{number}",)


def _chapter_paths(
    kind: str, year: str, number: str, ni: bool, table: TitleTable
) -> tuple[str, ...]:
    code = _CHAPTER_TYPES.get(kind)
    if code:
        return (f"{code}/{year}/{number}",)
    if ni:
        return (
            (f"nia/{year}/{number}",)
            if int(year) >= 2000
            else table.by_number("apni", year, number)
        )
    if int(year) >= 1963:
        path = f"ukpga/{year}/{number}"
        # A Northern Ireland Act cited without "(N.I.)" shows when Westminster has no such chapter.
        return (path,) if table.get(path) else table.by_number("apni", year, number) or (path,)
    for code in ("ukpga", "apgb", "aep", "apni"):
        found = table.by_number(code, year, number)
        if found:
            return found
    return ()


def _regnal_paths(match: re.Match[str], table: TitleTable) -> tuple[str, ...]:
    monarch = match["monarch"].rstrip(".")
    if "Mar" in monarch:
        monarch = "WillandMar"
    monarch = {"Anne": "Ann", "Jac": "Ja"}.get(monarch, monarch)
    monarch += _ROMAN.get(match["which"] or "", match["which"] or "")
    endings = [f"{word}{match['part']}" for word in ("Sess", "St", "st")] if match["part"] else [""]
    session = "-".join(re.findall(r"[0-9]+", match["session"]))
    # "12, 13 & 14 Geo. 6" is filed as 12-13-14, and "1 & 2 Vict." as 1-2.
    paths = (
        f"{kind}/{monarch}{ending}/{session}/{match['number']}"
        for kind in ("ukpga", "apgb", "aep")
        for ending in endings
    )
    return tuple(p for p in paths if table.get(p))


def _more_instruments(text: str, first: re.Match[str], table: TitleTable) -> Iterator[_Mention]:
    """Read the rest of "S.I. 2008/2848, 2011/1043, 2053 and 2012/1659"."""
    if first["series"] or "/" not in first[0]:
        return
    series = _si_paths(first, table)[0].partition("/")[0]
    year, end = first["year"], first.end()
    while match := _NEXT_INSTRUMENT.match(text, end):
        year = match["year"] or year
        number = match["number"] or match["bare"]
        path = f"{series}/{year}/{number}"
        if series in {"uksi", "wsi", "nisi"}:
            path = next(
                (p for p in (f"{k}/{year}/{number}" for k in ("wsi", "nisi")) if table.get(p)),
                f"uksi/{year}/{number}",
            )
        start = match.start("year") if match["year"] else match.start("bare")
        yield _Mention(start, match.end(), "number", (path,), year=year)
        end = match.end()


def _numbers(text: str, table: TitleTable) -> Iterator[_Mention]:
    for match in _SI.finditer(text):
        paths = _si_paths(match, table)
        yield _Mention(match.start(), match.end(), "number", paths, year=match["year"])
        yield from _more_instruments(text, match, table)
    for match in _MEASURE.finditer(text):
        path = f"ukcm/{match['year']}/{match['number']}"
        yield _Mention(match.start(), match.end(), "number", (path,), year=match["year"])
    for match in _CHAPTER.finditer(text):
        paths = _chapter_paths(
            match["kind"], match["year"], match["number"], bool(match["ni"]), table
        )
        if paths:
            yield _Mention(match.start(), match.end(), "number", paths, year=match["year"])
    for match in _REGNAL.finditer(text):
        known = _regnal_paths(match, table)
        if known:
            yield _Mention(match.start(), match.end(), "number", known)


def _words_before(text: str, end: int) -> list[tuple[int, str, str]]:
    """Return (position, word, normalised word) for the words before ``end``."""
    low = max(0, end - _WINDOW)
    words = [(m.start(), m[0], normalise(m[0])) for m in TOKEN.finditer(text, low, end)]
    if low and words and not text[low - 1].isspace():
        del words[0]
    return words[-_MAX_TITLE_WORDS:]


def _lookup(
    words: list[tuple[int, str, str]], tail: str, table: TitleTable
) -> tuple[int, tuple[str, ...]] | None:
    """Find the longest title that ends with these words and ``tail``."""
    best = None
    norm = tail
    for start, word, reduced in reversed(words):
        if not reduced:
            continue
        norm = f"{reduced} {norm}"
        bare = word.lstrip("(\"'\u201c\u2018[")
        if bare[:1].isupper() or bare[:1].isdigit():
            paths = table.by_title(norm)
            if paths:
                best = (start + len(word) - len(bare), paths)
    return best


def _guess_start(words: list[tuple[int, str, str]]) -> int | None:
    """Return where a title that is not in the table seems to start."""
    best = None
    depth = 0
    for index in range(len(words) - 2, -1, -1):
        start, word, reduced = words[index]
        depth += word.count(")") - word.count("(")
        bare = word.lstrip("(\"'\u201c\u2018[")
        if word[-1] in ".;:" and reduced not in {"no", "etc"}:
            break
        if depth > 0:
            continue
        if bare[:1].isupper() and reduced not in _NOT_FIRST:
            if not word.startswith("("):
                best = start + len(word) - len(bare)
            if bare != word and not word.startswith("("):
                break
        elif reduced not in _CONNECTORS:
            break
    return best


def _titles(text: str, table: TitleTable) -> Iterator[_Mention]:
    done = 0
    for match in _YEAR.finditer(text):
        if match.start() < done:
            continue
        words = _words_before(text, match.start())
        if not words:
            continue
        last = words[-1][2]
        year = match[0]
        if last == "acts":
            words[-1] = (*words[-1][:2], "act")
            found = _lookup(words, year, table)
            if found:
                yield _Mention(found[0], match.end(), "title", found[1], year=year)
                done = match.end()
                while (gap := _MORE_YEARS.match(text, done)) and (
                    more := _YEAR.match(text, gap.end())
                ):
                    again = _lookup(words, more[0], table)
                    if not again:
                        break
                    yield _Mention(more.start(), more.end(), "title", again[1], year=more[0])
                    done = more.end()
            continue
        if last not in table.last_words and last not in _FALLBACK_WORDS:
            continue
        if text[words[-1][0] :].startswith(('"', "\u201c")):
            continue
        found = _lookup(words, year, table)
        if found:
            foreign = _is_foreign(text, found[0], match)
            rule = "foreign" if foreign else "title"
            yield _Mention(found[0], match.end(), rule, () if foreign else found[1], year=year)
        elif last in _FALLBACK_WORDS and words[-1][1][:1].isupper():
            start = _guess_start(words)
            if start is not None:
                rule = "foreign" if _is_foreign(text, start, match) else "title-unknown"
                yield _Mention(start, match.end(), rule, (), year=year)


def _is_foreign(text: str, start: int, year: re.Match[str]) -> bool:
    return bool(
        _FOREIGN.match(text, year.end())
        or _FOREIGN_BEFORE.search(text, max(0, start - 15), year.start())
    )


def _nicknames(text: str, table: TitleTable) -> Iterator[_Mention]:
    names = _NICKNAMES.get()
    for match in names.pattern.finditer(text):
        name = match["free"]
        if name == "Bill of Rights" and not _REGNAL.match(text, match.end() + 2):
            continue  # other countries have one too
        if name in names.assimilated:
            path, title = names.assimilated[name]
            yield _Mention(match.start(), match.end("free"), "nickname", (path,), "named", title)
            continue
        if name:
            title = names.optional[name]
            end = match.end()
            if match["year"] and match["year"] != title[-4:]:
                end = match.end("free")
        else:
            title = f"{names.required[match['dated']]} {match['must']}"
            end = match.end()
        paths = table.by_title(" ".join(filter(None, map(normalise, TOKEN.findall(title)))))
        if paths:
            yield _Mention(match.start(), end, "nickname", paths, "named", year=title[-4:])


def _merge_number(text: str, title: _Mention, number: _Mention) -> _Mention | None:
    """Join "the X Regulations 1998 (SI 1998/1833)" into one mention."""
    gap = text[title.end : number.start]
    opened = gap.strip(" ,\n\t\r")
    if len(gap) > 4 or opened not in {"", "(", "["}:
        return None
    end = number.end
    if opened:
        closing = re.compile(r"[^()\[\]]{0,40}[)\]]").match(text, end)
        if closing is None:
            return None
        end = closing.end()
    if not title.works:
        works = number.works
    else:
        works = tuple(w for w in title.works if w in number.works)
        if not works:
            works = tuple(dict.fromkeys((*title.works, *number.works)))
    return replace(title, end=end, rule="title-and-number", works=works)


def _full_mentions(text: str, table: TitleTable) -> list[_Mention]:
    """Return the mentions that stand on their own, in order and without overlaps."""
    found = [*_titles(text, table), *_numbers(text, table), *_nicknames(text, table)]
    # Longest first at the same place, so that a title beats a nickname inside it.
    found.sort(key=lambda m: (m.start, -m.end))
    kept: list[_Mention] = []
    for mention in found:
        while kept and mention.start < kept[-1].end and mention.end - mention.start > (
            kept[-1].end - kept[-1].start
        ):  # fmt: skip
            kept.pop()
        if kept and mention.start < kept[-1].end:
            continue
        if (
            kept
            and mention.rule == "number"
            and (kept[-1].rule.startswith("title") or kept[-1].rule == "nickname")
        ):
            merged = _merge_number(text, kept[-1], mention)
            if merged:
                kept[-1] = merged
                continue
        kept.append(mention)
    result = []
    for mention in kept:
        if mention.rule.startswith("title") and mention.year:
            chapter = _LATER_CHAPTER.match(text, mention.end)
            if chapter:
                paths = _chapter_paths(
                    chapter["kind"], mention.year, chapter["number"], bool(chapter["ni"]), table
                )
                works = tuple(w for w in mention.works if w in paths)
                if not works:
                    # "Finance Act 2003 (c. 40)": one of the two is a slip, so offer both.
                    works = tuple(dict.fromkeys((*mention.works, *paths)))
                mention = replace(  # noqa: PLW2901
                    mention, end=chapter.end(), rule="title-and-number", works=works
                )
        later = _LATER_NUMBER.match(text, mention.end)
        if later and mention.rule.startswith("title") and mention.works:
            works = tuple(
                w for w in mention.works if w.endswith(f"/{mention.year}/{later['number']}")
            )
            if works:
                mention = replace(  # noqa: PLW2901
                    mention, end=later.end(), rule="title-and-number", works=works
                )
        # "Purchase Order 2019" is not an instrument unless a number says so.
        if mention.rule == "title-unknown":
            words = text[mention.start : mention.end - 4].split()
            if not words or words[-1].strip(",") not in {"Act", "Measure", "Regulations"}:
                continue
        if mention.title is None:
            work = table.get(mention.works[0]) if len(mention.works) == 1 else None
            if work and work.title:
                mention.title = work.title
            elif mention.rule.startswith(("title", "foreign")):
                spelled = text[mention.start : mention.end].partition("(c")[0]
                cut = spelled.find(mention.year or "\0", 1)
                mention.title = " ".join(spelled[: cut + 4 if cut > 0 else None].split())
        result.append(mention)
    return result


# -- short forms --------------------------------------------------------------------------------


def _initials(title: str) -> str:
    return "".join(w[0] for w in re.findall(r"[A-Za-z]+", title) if w[0].isupper())


def _is_name_for(name: str, mention: _Mention) -> bool:
    """Say whether a defined term names the law itself, not a concept from it."""
    if _CLASS_NAME.search(name):
        return True
    letters = "".join(c for c in name if c.isalpha())
    if sum(c.isupper() for c in letters) < 2 or " " in name.strip(" 0123456789"):
        return False
    return letters[0].upper() == _initials(mention.title or "?")[:1]


def _aliases(text: str, full: list[_Mention]) -> list[tuple[str, int, _Mention]]:
    """Return (name, where it starts to apply, mention) for each defined short name."""
    found = []
    for index, mention in enumerate(full):
        before = _MEANS.search(text, max(0, mention.start - 100), mention.start)
        # "Act" means the Companies Act 2006, but "director" does not mean the Act.
        if before and _is_name_for(before["name"], mention) and "means" in before[0]:
            found.append((before["name"], 0, mention))
            continue
        limit = full[index + 1].start if index + 1 < len(full) else len(text)
        after = _QUOTED.match(text, mention.end)
        bare = None if after else _BARE.match(text, mention.end)
        after = after or bare
        if after and after.end() <= limit and _is_name_for(after["name"], mention):
            found.append((" ".join(after["name"].split()), after.end(), mention))
    return found


def _same_class(mention: _Mention, word: str) -> bool:
    if not mention.works:
        return bool(mention.title and re.search(rf"\b{word}\b", mention.title))
    is_act = mention.works[0].partition("/")[0] in _ACT_TYPES
    if word in {"Act", "Measure"}:
        return is_act
    return not is_act and (mention.title is None or word in mention.title or word == "Order")


def _undated(text: str, full: list[_Mention]) -> Iterator[_Mention]:
    """Find "the Insolvency Act" after "the Insolvency Act 1986"."""
    stems: dict[str, list[_Mention]] = {}
    for mention in full:
        title = mention.title or ""
        if mention.works and mention.year and title.endswith(f" {mention.year}"):
            stem = title[:-5]
            known = stems.setdefault(stem, [])
            if stem.count(" ") and all(m.works != mention.works for m in known):
                known.append(mention)
    names = [re.escape(s).replace(r"\ ", r"\s{1,2}") for s in stems if stems[s]]
    if not names:
        return
    pattern = "|".join(sorted(names, key=len, reverse=True))
    for match in re.finditer(rf"\b(?:{pattern})(?![A-Za-z0-9])(?!,?\s{{1,2}}[12][0-9])", text):
        known = [m for m in stems[" ".join(match[0].split())] if m.start < match.start()]
        if known:
            works = tuple(dict.fromkeys(w for m in known for w in m.works))
            yield _Mention(
                match.start(), match.end(), "undated", works, "short",
                known[-1].title, known[-1].year, known[0] if len(known) == 1 else None,
            )  # fmt: skip


def _short_mentions(text: str, full: list[_Mention]) -> list[_Mention]:
    found: list[_Mention] = list(_undated(text, full))
    aliases = _aliases(text, full)
    by_name: dict[str, list[tuple[int, _Mention]]] = {}
    for name, since, mention in aliases:
        by_name.setdefault(name, []).append((since, mention))
    if by_name:
        names = "|".join(
            re.escape(n).replace(r"\ ", r"\s{1,2}") for n in sorted(by_name, key=len, reverse=True)
        )
        for match in re.finditer(rf"(?<![A-Za-z0-9])(?:{names})(?![A-Za-z0-9])", text):
            name = " ".join(match[0].split())
            choices = [m for since, m in by_name.get(name, ()) if since <= match.start()]
            if not choices:
                continue
            if _CLASS_NAME.fullmatch(name):
                lead = text[max(0, match.start() - 5) : match.start()]
                follow = text[match.end() : match.end() + 6]
                if not re.search(r"\b[Tt]he\s{1,2}$", lead) or re.match(
                    r"\s(?:of\s)?[12]\d", follow
                ):
                    continue
            target = choices[-1]
            found.append(
                _Mention(match.start(), match.end(), "defined", target.works, "short",
                         target.title, target.year, target)
            )  # fmt: skip
    seen: dict[str, dict[tuple[str, ...], _Mention]] = {}
    for mention in full:
        if mention.year and mention.works:
            seen.setdefault(mention.year, {}).setdefault(mention.works, mention)
    for match in _YEAR_SHORT.finditer(text):
        choices = [
            m for m in seen.get(match["year"], {}).values() if _same_class(m, match["class"])
        ]
        earlier = [m for m in choices if m.start < match.start()] or choices
        if not earlier:
            found.append(
                _Mention(match.start("name"), match.end(), "year-short-unknown", (), "short",
                         year=match["year"])
            )  # fmt: skip
            continue
        works = tuple(dict.fromkeys(w for m in earlier for w in m.works))
        only = earlier[0] if len(earlier) == 1 else None
        found.append(
            _Mention(match.start("name"), match.end(), "year-short", works, "short",
                     only.title if only else None, match["year"], only)
        )  # fmt: skip
    return found


def _back_references(text: str, mentions: list[_Mention]) -> list[_Mention]:
    """Resolve "that Act" to the law of that class named last."""
    starts = [m.start for m in mentions]
    found = []
    for match in _BACK.finditer(text):
        for index in range(bisect_left(starts, match.start()) - 1, -1, -1):
            mention = mentions[index]
            if match.start() - mention.end > _BACK_REACH or mention.rule == "foreign":
                break
            if _same_class(mention, match["class"]):
                target = mention.antecedent or mention
                found.append(
                    _Mention(match.start(), match.end(), "back-reference", mention.works, "short",
                             mention.title, mention.year, target)
                )  # fmt: skip
                break
    return found


def _undefined_act(text: str, mentions: list[_Mention]) -> list[_Mention]:
    """Resolve "section 5 of the Act" to the last Act named, if nothing defines "the Act"."""
    if re.search(r"""["\u201c\u2018'](?:the\s{1,2})?Act["\u201d\u2019']""", text):
        return []
    starts = [m.start for m in mentions]
    found = []
    for match in _PROVISION_OF_ACT.finditer(text):
        for index in range(bisect_left(starts, match.start("act")) - 1, -1, -1):
            mention = mentions[index]
            if match.start() - mention.end > _RELATIVE_REACH or mention.rule == "foreign":
                break
            if _same_class(mention, "Act"):
                found.append(
                    _Mention(*match.span("act"), "undefined-act", mention.works, "short",
                             mention.title, mention.year, mention.antecedent or mention)
                )  # fmt: skip
                break
    return found


def _all_mentions(text: str, table: TitleTable) -> list[_Mention]:
    """Return every mention in order, without overlaps. Full references win."""
    mentions = _full_mentions(text, table)
    for step in (_short_mentions, _back_references, _undefined_act):
        taken = [(m.start, m.end) for m in mentions]
        added: list[_Mention] = []
        for mention in sorted(step(text, mentions), key=lambda m: (m.start, -m.end)):
            if not _overlaps(taken, mention) and not (added and mention.start < added[-1].end):
                added.append(mention)
        mentions = sorted((*mentions, *added), key=lambda m: m.start)
    return mentions


# -- putting it together ------------------------------------------------------------------------


def _value(mention: _Mention, item: Item | None, table: TitleTable) -> ReferenceValue:
    path = item.path if item else ()
    works = mention.works
    tail = url_path(path)
    ids = tuple(f"ukleg:{w}/{tail}" if tail else f"ukleg:{w}" for w in works)
    fields = dict(mention.fields)
    if item and item.range_with:
        fields["range_with"] = item.range_with
    if len(works) == 1:
        work = table.get(works[0])
        if work and work.ended:
            fields["ended"] = "true"
        if work and "/" in works[0].partition("/")[2].rpartition("/")[0]:
            fields["calendar_year"] = work.year or ""
        return ReferenceValue(
            jurisdiction=jurisdiction_of(works[0]),
            form=mention.form,  # type: ignore[arg-type]
            id=ids[0],
            work_id=f"ukleg:{works[0]}",
            pinpoint=path,
            title=mention.title,
            date=work.year if work else mention.year,
            url=f"{SITE}{works[0]}/{tail}".rstrip("/"),
            fields=tuple(fields.items()),
        )
    return ReferenceValue(
        jurisdiction="gb",
        form=mention.form,  # type: ignore[arg-type]
        status="ambiguous" if works else "unresolved",
        pinpoint=path,
        candidates=ids,
        title=mention.title,
        date=mention.year,
        fields=tuple(fields.items()),
    )


def _provisions_after(
    text: str, provisions: list[Provision], starts: list[int], mention: _Mention
) -> list[Item]:
    index = bisect_left(starts, mention.end)
    if index == len(provisions):
        return []
    provision = provisions[index]
    gap = text[mention.end : provision.start]
    if len(gap) > 4 or gap.strip(" ,\n\t\r(") or not provision.items:
        return []
    # "under the 2006 Act, section 5 of this Agreement" is a clause of the agreement.
    if re.match(
        r"\s{1,3}(?:of|to|in|above|below|shall|will)\b", text[provision.end : provision.end + 10]
    ):
        return []
    return after_work(provision)


class UKLegislation:
    """Finds UK legislation and links each reference to legislation.gov.uk."""

    spec = ExtractorSpec(
        id="uk.legislation",
        version="1.0.0",
        kinds=frozenset({"citation.legislation", "citation.rule"}),
        locales=frozenset({"en"}),
        relations=frozenset({"citation.antecedent"}),
    )

    def extract(self, view: TextView, context: Context) -> Iterable[Candidate]:  # noqa: ARG002
        """Yield one candidate for each provision, or for each law named without one."""
        text = view.text
        table = TITLES.get()
        mentions = _all_mentions(text, table)
        provisions = _outside(find_provisions(text), mentions)
        starts = [p.start for p in provisions]
        ends = [p.end for p in provisions]
        used = 0
        spans: list[tuple[int, int]] = []
        last: list[Pairs] = []
        for number, mention in enumerate(mentions):
            if mention.rule != "foreign":
                mention.key = f"m{number}"
        for mention in mentions:
            items = self._attached(text, provisions, ends, mention, used)
            start = items[0].start if items else mention.start
            end = mention.end
            if not items:
                items = _provisions_after(text, provisions, starts, mention)
                end = items[-1].end if items else end
                if items:
                    items[0] = replace(items[0], start=start)
            elif items:
                items[-1] = replace(items[-1], end=end)
            used = end
            spans.append((start, end))
            last.append(items[-1].path if items else ())
            if mention.rule != "foreign" and mention.works[:1] != ("",):
                yield from self._emit(mention, items, start, end, table)
        yield from self._relative(text, provisions, mentions, spans, last, table)
        yield from self._practice_directions(text, mentions)

    @staticmethod
    def _attached(
        text: str, provisions: list[Provision], ends: list[int], mention: _Mention, used: int
    ) -> list[Item]:
        index = bisect_right(ends, mention.start) - 1
        if index < 0 or provisions[index].start < used:
            return []
        if not BEFORE_WORK.fullmatch(text, provisions[index].end, mention.start):
            return []
        return chain_before(text, provisions, index, used)

    @staticmethod
    def _emit(
        mention: _Mention, items: list[Item], start: int, end: int, table: TitleTable
    ) -> Iterator[Candidate]:
        links: tuple[Link, ...] = ()
        if mention.antecedent and mention.antecedent.key and mention.antecedent is not mention:
            links = (Link(kind="citation.antecedent", key=mention.antecedent.key),)
        kind = "citation.legislation"
        if mention.works and (
            mention.works[0] in _COURT_RULES or _PROCEDURE.search(mention.title or "")
        ):
            kind = "citation.rule"
        score = SCORES[mention.rule]
        for index, item in enumerate(items or [Item(start, end, ())]):
            yield Candidate(
                kind=kind,
                start=item.start,
                end=item.end,
                value=_value(mention, item, table),
                raw_score=score if len(mention.works) == 1 else min(score, 0.4),
                rule_id=mention.rule,
                key=mention.key or None if index == 0 else None,
                links=links,
            )

    def _relative(
        self,
        text: str,
        provisions: list[Provision],
        mentions: list[_Mention],
        spans: list[tuple[int, int]],
        last: list[Pairs],
        table: TitleTable,
    ) -> Iterator[Candidate]:
        """Attach "section 175" on its own to the law named shortly before it."""
        if _OWN_SECTIONS.search(text):
            return
        starts = [m.start for m in mentions]
        for provision in provisions:
            if provision.unit not in _RELATIVE_UNITS or not provision.items:
                continue
            place = bisect_right(spans, (provision.start, 1 << 60)) - 1
            if place >= 0 and spans[place][1] > provision.start:
                continue
            if place + 1 < len(spans) and spans[place + 1][0] < provision.end:
                continue
            if _FOLLOWED.match(text, provision.end) or _HEADING.search(
                text, max(0, provision.start - 3), provision.start
            ):
                continue
            index = bisect_left(starts, provision.start) - 1
            while index >= 0 and provision.start - mentions[index].end <= _RELATIVE_REACH:
                mention = mentions[index]
                if mention.rule == "foreign":
                    break
                if len(mention.works) == 1 and _unit_fits(provision.unit, mention.works[0]):
                    parent: Pairs = ()
                    if provision.unit == "subsection":
                        parent = last[index][:1]
                        if not parent or parent[0][0] != "section":
                            break
                    target = replace(
                        mention,
                        rule="relative",
                        form="relative",
                        antecedent=mention.antecedent or mention,
                        key="",
                    )
                    items = after_work(provision, parent)
                    last[index] = items[0].path
                    yield from self._emit(target, items, provision.start, provision.end, table)
                    break
                index -= 1

    @staticmethod
    def _practice_directions(text: str, mentions: list[_Mention]) -> Iterator[Candidate]:
        named = any(m.works[:1] == ("uksi/1998/3132",) for m in mentions)
        for match in _PRACTICE_DIRECTION.finditer(text):
            if not named and "CPR" not in match[0]:
                continue
            work = f"ukpd:cpr/{match['number'].lower()}"
            para = match["para"]
            yield Candidate(
                kind="citation.rule",
                start=match.start(),
                end=match.end(),
                value=ReferenceValue(
                    jurisdiction="gb-eaw",
                    id=f"{work}#paragraph_{para}" if para else work,
                    work_id=work,
                    pinpoint=(("paragraph", para),) if para else (),
                    title=f"Practice Direction {match['number']}",
                ),
                raw_score=SCORES["practice-direction"],
                rule_id="practice-direction",
            )


def _unit_fits(unit: str, path: str) -> bool:
    kind = path.partition("/")[0]
    if unit == "part":
        return path in _COURT_RULES
    if unit in {"section", "subsection"}:
        return kind in _ACT_TYPES
    if unit == "rule":
        return path in _COURT_RULES
    return kind not in _ACT_TYPES and kind != "eur" and path not in _COURT_RULES


def _overlaps(taken: list[tuple[int, int]], mention: _Mention) -> bool:
    index = bisect_right(taken, (mention.start, 1 << 60)) - 1
    if index >= 0 and taken[index][1] > mention.start:
        return True
    return index + 1 < len(taken) and taken[index + 1][0] < mention.end


def _outside(provisions: list[Provision], mentions: list[_Mention]) -> list[Provision]:
    """Drop provisions inside a title, such as "Part 2" in an Order's name."""
    spans = [(m.start, m.end) for m in mentions]
    kept = []
    for provision in provisions:
        index = bisect_right(spans, (provision.start, 1 << 60)) - 1
        if index < 0 or spans[index][1] <= provision.start:
            kept.append(provision)
    return kept
