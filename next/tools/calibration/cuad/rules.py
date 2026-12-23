# SPDX-License-Identifier: MIT
"""Extractor 1: plain regular expressions with named patterns and no score."""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable, Iterator
from pathlib import Path

from common import DATE, DATE_RE, Doc, Row, load_docs, segments, write_jsonl

Span = tuple[int, int]
Finder = Callable[[str], Iterator[Span]]

_HEAD = 3000
_NUMBER = r"(?:\d+|one|two|three|four|five|six|seven|ten|twelve|fifteen|thirty|sixty|ninety)"
_PERIOD = rf"{_NUMBER}\W+(?:\(?\d+\)?\W+)?(?:calendar |business |additional )?(?:day|month|year)s?"
_PLACE = (
    r"(?:the )?(?:(?:State|Commonwealth|Province|Republic|Kingdom|People's Republic) of )?"
    r"(?P<v>(?:the )?[A-Z][A-Za-z]+(?: (?:of )?[A-Z][A-Za-z]+){0,3})"
)
_SUFFIX = (
    r"(?:Inc|INC|Corp|CORP|Corporation|CORPORATION|Company|COMPANY|Ltd|LTD|Limited|LIMITED|LLC|"
    r"L\.L\.C|LLP|L\.P|LP|GmbH|S\.A|N\.A|PLC|plc|B\.V|AG)\b\.?"
)
_NAME = r"(?P<v>[A-Z0-9][^()\"“”;:\n]{2,80}?)"
_NAME_END = r"(?= ?(?:\(|,? an? |, (?:with|having|whose|located|organized)|;|\n\n|, and |[\"“]))"


def _compile(pattern: str, flags: int = 0) -> re.Pattern[str]:
    """Compile a pattern in which a plain space means any run of white space."""
    out, in_class = [], False
    for ch in pattern:
        in_class = ch == "[" or (in_class and ch != "]")
        out.append(r"\s+" if ch == " " and not in_class else ch)
    return re.compile("".join(out).replace(r"\s+?", r"\s*"), flags)


def _value(pattern: str, *, head: int | None = None, first: bool = False, flags: int = 0) -> Finder:
    """Find the named group 'v' in the text, or only in its first `head` characters."""
    regex = _compile(pattern, flags)

    def find(text: str) -> Iterator[Span]:
        for match in regex.finditer(text, 0, head or len(text)):
            yield match.span("v")
            if first:
                return

    return find


def _sentence(*patterns: str, unless: str | None = None) -> Finder:
    """Find every segment that matches all the patterns (case ignored)."""
    regexes = [_compile(pattern, re.I) for pattern in patterns]
    veto = _compile(unless, re.I) if unless else None

    def find(text: str) -> Iterator[Span]:
        for start, end in segments(text):
            piece = text[start:end]
            if all(rx.search(piece) for rx in regexes) and not (veto and veto.search(piece)):
                yield start, end

    return find


def _first_date(text: str) -> Iterator[Span]:
    match = DATE_RE.search(text, 0, 2000)
    if match:
        yield match.span()


_V_DATE = f"(?P<v>{DATE})"

RULES: dict[str, dict[str, Finder]] = {
    "governing_law": {
        "governed_by": _value(
            rf"(?i:govern(?:ed|ing)|construed|interpreted)[^.;]{{0,120}}?(?i:laws? of) {_PLACE}"
        ),
        "laws_of": _value(rf"(?i:laws? of) {_PLACE}"),
        "courts_of": _value(rf"(?i:courts?)[^.;]{{0,40}}? (?i:of|in) {_PLACE}"),
    },
    "agreement_date": {
        "dated_as_of": _value(
            rf"(?:dated|made|entered into|executed)(?: and entered into)?(?: effective)?"
            rf"(?: as)?(?: of| on)?(?: this| the)? {_V_DATE}",
            head=5000,
            flags=re.I,
        ),
        "first_date": _first_date,
        "signature_date": _value(rf"\bdated? ?: ?{_V_DATE}", flags=re.I),
    },
    "effective_date": {
        "defined_term": _value(
            rf"{_V_DATE}[^.\"“]{{0,30}}\((?:the )?[\"“]Effective Date", flags=re.I
        ),
        "effective_as_of": _value(rf"\beffective(?: date)?[^.;\d]{{0,40}}? {_V_DATE}", flags=re.I),
        "commencing_on": _value(
            rf"\b(?:commenc|beginn?)(?:e|es|ing|s)?(?: on| as of)?(?: the)? {_V_DATE}", flags=re.I
        ),
    },
    "expiration_date": {
        "expires_on": _value(
            rf"\b(?:expir|terminat|end|conclud)(?:e|es|ing|s)?\b[^.;\d]{{0,40}}? {_V_DATE}",
            flags=re.I,
        ),
        "until_date": _value(rf"\b(?:until|through)(?: and including)? {_V_DATE}", flags=re.I),
        "term_of_period": _sentence(rf"\bterm\b.{{0,200}}\b{_PERIOD}"),
        "continue_until": _sentence(
            r"\b(?:continue|remain)\b.{0,40}\b(?:effect|force)\b.{0,80}\b(?:for|until|unless)\b"
        ),
    },
    "renewal_term": {
        "automatic": _sentence(r"\bautomatic(?:ally)?\b.{0,80}\b(?:renew|exten)"),
        "successive": _sentence(
            r"\b(?:renew|exten)\w*\b.{0,120}\b(?:additional|successive|further)\b.{0,60}"
            r"\b(?:year|month|term|period)"
        ),
        "option": _sentence(r"\b(?:option|right|elect|agree)\w*\b.{0,60}\b(?:renew|extend)\b"),
    },
    "notice_period_to_terminate_renewal": {
        "renewal_notice": _sentence(r"\brenew", r"\bnoti(?:ce|fies|fication)\b", rf"\b{_PERIOD}"),
        "before_expiry": _sentence(
            rf"\b{_PERIOD}.{{0,60}}\b(?:prior to|before)\b.{{0,60}}\b(?:expir|end|terminat)"
        ),
        "termination_notice": _sentence(rf"\bterminat.{{0,120}}\b{_PERIOD}.{{0,30}}\bnotice\b"),
    },
    "parties": {
        "between_first": _value(rf"\b(?i:between|among):? {_NAME}{_NAME_END}", head=_HEAD),
        "and_second": _value(rf"\)?,? \b(?:and|AND):? {_NAME}{_NAME_END}", head=_HEAD),
        "corporate_suffix": _value(
            rf"(?P<v>(?:[A-Z][\w.&'-]*,? ){{1,6}}?{_SUFFIX})", head=2 * _HEAD
        ),
        "quoted_alias": _value(r"\([^()\"“]{0,60}[\"“](?P<v>[A-Z][^\"“”]{1,40})[\"”]", head=_HEAD),
    },
    "document_name": {
        "capital_title": _value(
            r"(?P<v>(?:[A-Z][A-Z&/,-]+ ){1,8}(?:AGREEMENT|CONTRACT|LEASE))\b", head=2000, first=True
        ),
        "this_agreement": _value(
            r"\b(?i:this) (?P<v>(?:[A-Z][\w&/,-]+ ){1,8}(?:Agreement|AGREEMENT|Contract))\b",
            head=6000,
            first=True,
        ),
        "any_agreement": _value(
            r"(?P<v>(?:[A-Z][\w&/-]+ ){1,5}(?:Agreement|AGREEMENT|Contract|Addendum|Amendment))\b",
            head=4000,
        ),
    },
    "cap_on_liability": {
        "not_exceed": _sentence(r"\bliab", r"\b(?:exceed|limited to|in excess of|greater than)\b"),
        "no_consequential": _sentence(
            r"\b(?:no event|not|neither|no)\b.{0,150}\bliab",
            r"\b(?:consequential|indirect|incidental|punitive|special)\b",
        ),
        "keyword": _sentence(r"\blimitations? (?:of|on) (?:\w+ )?liabilit"),
    },
    "anti_assignment": {
        "may_not_assign": _sentence(
            r"\b(?:neither|not|no)\b.{0,100}\bassign", r"\b(?:agreement|rights?|obligations?)\b"
        ),
        "consent": _sentence(r"\bassign", r"\bconsent\b"),
        "keyword": _sentence(r"\bassign(?:ed|able|ment)\b", unless=r"\bconsent\b"),
    },
}

VALUE_KINDS = frozenset(
    {"governing_law", "agreement_date", "effective_date", "parties", "document_name"}
)


def extract(doc: Doc) -> Iterator[Row]:
    """Run every rule on one contract; repeated values of one rule are kept once."""
    for kind, patterns in RULES.items():
        for name, find in patterns.items():
            seen: dict[str, Row] = {}
            for start, last in find(doc.text):
                end = last
                while end > start and doc.text[end - 1] in " \t\r\n\xa0,":
                    end -= 1
                if end <= start:
                    continue
                key = " ".join(doc.text[start:end].lower().split())
                if kind in VALUE_KINDS and key in seen:
                    seen[key]["mentions"] += 1
                    continue
                seen[key if kind in VALUE_KINDS else f"{start}"] = {
                    "doc": doc.title,
                    "kind": kind,
                    "source": f"rule:{kind}/{name}",
                    "score": None,
                    "start": start,
                    "end": end,
                    "mentions": 1,
                }
            yield from seen.values()


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuad", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    args = parser.parse_args()
    docs = load_docs(args.cuad, args.split_csv, (args.split,))
    path = args.out / "raw" / f"rules_{args.split}.jsonl"
    print(path, write_jsonl(path, (row for doc in docs for row in extract(doc))))


if __name__ == "__main__":
    main()
