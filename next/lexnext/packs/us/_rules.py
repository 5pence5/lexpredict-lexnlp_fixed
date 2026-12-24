# ruff: noqa: E501, RUF001
"""How the states write their court rules: ``Civ.R. 56(C)``, ``MCR 2.116(C)(10)``, ``Pa.R.A.P. 1925(b)``."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import NamedTuple

from lexnext.scanning import Scanner


class RuleForm(NamedTuple):
    """A set of court rules named in the text."""

    start: int
    end: int
    places: tuple[str, ...]  # postal codes; more than one when states share the letters
    which: str
    before: bool  # stands before the number: ``Civ.R. 56``; else after it: ``Rule 56, SCRCP``


#: Letters without full stops, to the set and the states that use them.
_LETTERS: dict[str, tuple[str, str]] = {
    "MCR": ("Court", "mi"),
    "MRE": ("Evid", "mi ms"),
    "MRPC": ("Conduct", "mi"),
    "RCr": ("Crim", "ky"),
    "KRE": ("Evid", "ky"),
    "CR": ("Civil", "ky wa"),
    "RAP": ("App", "wa ky"),
    "CrR": ("Crim", "wa"),
    "CrRLJ": ("Crim", "wa"),
    "CRLJ": ("Civil", "wa"),
    "ER": ("Evid", "wa"),
    "GR": ("Court", "wa"),
    "RPC": ("Conduct", "wa nj"),
    "CRCP": ("Civil", "co"),
    "CRE": ("Evid", "co"),
    "CAR": ("App", "co"),
    "IRCP": ("Civil", "id"),
    "IRE": ("Evid", "id"),
    "ICR": ("Crim", "id"),
    "IAR": ("App", "id"),
    "WRCP": ("Civil", "wy"),
    "WRAP": ("App", "wy"),
    "WRE": ("Evid", "wy"),
    "WRCrP": ("Crim", "wy"),
    "NRCP": ("Civil", "nv"),
    "NRAP": ("App", "nv"),
    "DCR": ("Court", "nv"),
    "EDCR": ("Court", "nv"),
    "ORCP": ("Civil", "or"),
    "ORAP": ("App", "or"),
    "OEC": ("Evid", "or"),
    "UTCR": ("Court", "or"),
    "HRCP": ("Civil", "hi"),
    "HRPP": ("Crim", "hi"),
    "HRE": ("Evid", "hi"),
    "HRAP": ("App", "hi"),
    "URCP": ("Civil", "ut"),
    "URCrP": ("Crim", "ut"),
    "URE": ("Evid", "ut"),
    "URAP": ("App", "ut"),
    "SCRCP": ("Civil", "sc"),
    "SCRCrimP": ("Crim", "sc"),
    "SCACR": ("App", "sc"),
    "SCRE": ("Evid", "sc"),
    "TRCP": ("Civil", "tx"),
    "TRE": ("Evid", "tx tn"),
    "TRAP": ("App", "tx tn"),
    "ARCP": ("Civil", "ar al az"),
    "ARAP": ("App", "al"),
    "ARE": ("Evid", "ar al"),
    "MRCP": ("Civil", "ms me"),
    "MRAP": ("App", "ms me"),
    "VRCP": ("Civil", "vt"),
    "VRCrP": ("Crim", "vt"),
    "VRE": ("Evid", "vt"),
    "VRAP": ("App", "vt"),
    "DRE": ("Evid", "de"),
    "NJRE": ("Evid", "nj"),
    "PaRCP": ("Civil", "pa"),
    "PaRAP": ("App", "pa"),
    "PaRE": ("Evid", "pa"),
    "PaRCrimP": ("Crim", "pa"),
    "PaRPC": ("Conduct", "pa"),
    "RCP": ("Civil", ""),
    "RAppP": ("App", ""),
    "NMRA": ("Court", "nm"),
    "KSCR": ("Court", "ks"),
    "WVRCP": ("Civil", "wv"),
    "NDRCivP": ("Civil", "nd"),
    "NDRCrimP": ("Crim", "nd"),
    "NDRAppP": ("App", "nd"),
    "NDREv": ("Evid", "nd"),
}
#: Short words that name a set where no state stands before them.
_WORDS: dict[str, tuple[str, str]] = {
    "Civ": ("Civil", "oh"),
    "App": ("App", "oh in"),
    "Crim": ("Crim", "oh"),
    "Evid": ("Evid", "oh"),
    "Juv": ("Juv", "oh"),
    "T": ("Trial", "in"),
}
_SETS = (
    ("Civil", r"Civ(?:il|\.)?\s*(?:P(?:roc(?:edure|\.)?|rac\.|\.)?)?|C\.\s?P\.?"),
    ("Crim", r"Crim(?:inal|\.)?\s*(?:P(?:roc(?:edure|\.)?|\.)?)?|Cr\.\s*P\.?"),
    ("Evid", r"Evid(?:ence|\.)?|Ev\.|E\."),
    (
        "App",
        r"App(?:ellate|\.)?\s*(?:P(?:roc(?:edure|\.)?|rac\.|\.)?)?|A\.\s?P\.?",
    ),
    ("Juv", r"Juv(?:enile|\.)\s*(?:P(?:roc(?:edure|\.)?|\.)?|Ct\.)?"),
    ("Family", r"Fam(?:ily|\.)\s*(?:L(?:aw|\.)\s*)?(?:P(?:roc(?:edure|\.)?|\.)?|Ct\.)?"),
    ("Prob", r"Prob(?:ate|\.)\s*(?:P(?:roc(?:edure|\.)?|\.)?|Ct\.)?"),
    ("Conduct", r"P\.\s?C\.|Prof(?:essional|['’]l|\.)\s*(?:Conduct|Resp(?:onsibility|\.))"),
)
_SET = "|".join(f"(?P<{name}>{pattern})" for name, pattern in _SETS)
#: ``Tex. R. Civ. P.``, ``Florida Rule of Civil Procedure``, ``Pa.R.C.P.``
_LONG = re.compile(
    rf"(?P<where>(?:(?:\b[A-Z][A-Za-z]{{1,12}}\.?|\b[A-Z]\.)\s?){{1,3}}?)(?P<super>(?:Super(?:ior|\.)|Sup(?:reme|r?\.)|Dist(?:rict|\.)|Ch(?:ancery|\.))\s*(?:Ct\.|Court)\s*)?"
    rf"R(?:ules?|\.)\s*(?:of\s+(?:the\s+)?)?(?:{_SET})(?!\w)"
)
_COURT = re.compile(
    r"(?P<where>(?:(?:\b[A-Z][A-Za-z]{1,12}\.?|\b[A-Z]\.)\s?){1,3}?)"
    r"(?P<court>Sup(?:reme|r?\.)\s*(?:Ct\.|Court)|S\.\s?Ct\.|Super(?:ior|\.)\s*(?:Ct\.|Court)|Ch(?:ancery|\.)\s*(?:Ct\.|Court)|Dist(?:rict|\.)\s*(?:Ct\.|Court)|Ct\.|Trial|Appellate|Court|(?=R))\s*"
    r"(?:(?P<kind>Civ|Crim|App|Prac)(?:il|inal|ellate|\.)?\s*)?R(?:ules?|\.)\s*(?=\d|[A-Z]\d)"
)
#: What each match of the two above holds. Most contracts name no court rules at all.
_LONG_SIGN = re.compile(rf"R(?:ules?|\.)\s*(?:of\s+(?:the\s+)?)?(?:{_SET})(?!\w)")
_COURT_SIGN = re.compile(r"R(?:ules?|\.)\s*(?=\d|[A-Z]\d)")
_CAPS = re.compile(
    r"(?=[A-Z])(?<![\w.])(?:"
    + "|".join(
        r"\.?\s?".join(re.findall(r"[A-Z][a-z]*", word)) + r"(?:\b\.?|(?<=\.))"
        for word in sorted(_LETTERS, key=len, reverse=True)
    )
    + ")"
)
_SHORT = re.compile(r"(?<![\w.])(?<!\bFed\. )(?P<word>Civ|App|Crim|Evid|Juv|T)\.\s?R\.\s*(?=\d)")
NUMBER_NEXT = re.compile(r"\s*,?\s*(?:Rules?\s+|§§?\s*|Nos?\.\s*)?(?=\d|[A-Z]\d{1,3}\b)")
#: Rules that no number of the federal sets looks like: ``2.116``, ``3A:16``, ``1-056``, ``W74``.
NUMBER = re.compile(
    r"(?P<num>[A-Z]?\d{1,4}[A-Z]{0,2}(?:[.:-]\d{1,4}[A-Za-z]?){0,2})(?P<subs>(?:\s?\([A-Za-z0-9]{1,4}\))*)"
)
_CONTEXT = Scanner(r"\b(?:Practice\s+Book|P\.\s?B\.)\s*(?:1978\s*,?\s*)?§§?\s*(?=\d)")


def rule_forms(text: str, state: Callable[[str], str | None], *, opinion: bool) -> list[RuleForm]:
    """Every set of state court rules that ``text`` names. ``state`` turns a name into ``us-xx``."""
    found: list[RuleForm] = []
    if "R" not in text:
        return found
    for m in _CAPS.finditer(text) if opinion else ():
        key = re.sub(r"[.\s]", "", m[0])
        dotted = "." in m[0]
        which, places = _LETTERS.get(key, ("", ""))
        if not which or not places:
            continue
        # Two or three capitals mean many things. Only a number right behind makes them rules.
        before = NUMBER_NEXT.match(text, m.end()) is not None
        after = re.search(
            r"\d\w{0,3}(?:\([A-Za-z0-9]{1,4}\))*,?\s*\(?$", text[max(0, m.start() - 30) : m.start()]
        )
        if not before and not (after and (len(key) > 3 or dotted)):
            continue
        found.append(RuleForm(m.start(), m.end(), tuple(places.split()), which, before))
    for m in _SHORT.finditer(text) if opinion else ():
        which, places = _WORDS[m["word"]]
        found.append(RuleForm(m.start(), m.end(), tuple(places.split()), which, True))
    for pattern, sign in ((_LONG, _LONG_SIGN), (_COURT, _COURT_SIGN)):
        for m in pattern.finditer(text) if sign.search(text) else ():
            words = m["where"].split()
            place = start = None
            for i in range(len(words)):
                if place := state("".join(f"{w} " for w in words[i:]).strip()):
                    start = m.start() + _offset(m["where"], i)
                    break
            if place is None or start is None:
                continue
            if pattern is _LONG:
                which = next(name for name, _ in _SETS if m[name])
            else:
                kind = m["kind"] or ""
                court = re.sub(r"[.\s]", "", m["court"]).lower()
                which = (
                    {"Civ": "Civil", "Crim": "Crim", "App": "App"}.get(kind)
                    or {"trial": "Trial", "appellate": "App"}.get(court)
                    or "Court"
                )
            found.append(
                RuleForm(
                    start,
                    m.end(),
                    (place[3:],),
                    which,
                    NUMBER_NEXT.match(text, m.end()) is not None,
                )
            )
    for m in _CONTEXT.finditer(text):
        found.append(RuleForm(m.start(), m.end(), ("ct",), "PracticeBook", True))
    found.sort(key=lambda f: (f.start, -f.end))
    kept: list[RuleForm] = []
    for form in found:
        if not kept or form.start >= kept[-1].end:
            kept.append(form)
    return kept


def _offset(words: str, index: int) -> int:
    return [m.start() for m in re.finditer(r"\S+", words)][index]
