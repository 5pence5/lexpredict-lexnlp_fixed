# ruff: noqa: RUF001
"""The quick search must find exactly what the plain one finds."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from lexnext.packs.eu.references import references
from lexnext.packs.eu.rules import languages
from lexnext.packs.eu.scan import Anchored, Finder, Places, either_case, starts_with
from lexnext.packs.eu.values import values

GOLD = Path(__file__).parent / "gold"
AWKWARD = "ßtraße SS ſection İstanbul ıx K. ΣΑΣ §§ 1/2 «Art.»5 'n’Ley' _x 12/34/56 C‑1/20 "


def sample(lang: str) -> str:
    """Return real text of a language, with some that has odd letters."""
    lines = (GOLD / f"{lang}.dev.jsonl").read_text(encoding="utf-8").splitlines()
    text = "\n".join(json.loads(line)["text"] for line in lines)[:25_000]
    return AWKWARD + text + "\n" + AWKWARD.upper() + text[:2_000].upper()


def spans(found: object) -> list[tuple[int, int]]:
    return [m.span() for m in found]  # type: ignore[attr-defined]


@pytest.mark.parametrize("lang", languages())
def test_nothing_is_lost(lang: str) -> None:
    text = sample(lang)
    places = Places(text)
    reader = references(lang)
    finders = [p.finder for part in (reader._acts, reader._cases, reader._others) for p in part]
    finders += [local.finder for local in reader._local]
    finders += [*values(lang)._written, reader._eu._act, reader._eu._opinion]
    finders += [reader._own, reader._same, reader._foreign]
    for finder in finders:
        assert spans(finder.finditer(places)) == spans(finder.pattern.finditer(text))
    case = reader._eu._case
    assert spans(case.finditer(text)) == spans(case.pattern.finditer(text))
    provisions = reader._provisions
    for match in provisions._begin.finditer(text):
        assert provisions._near.match(text, match.start())


@pytest.mark.parametrize(
    "pattern",
    [
        r"(?<!\w)(?i:straße|k)\w",
        r"(?i)(?<!\w)[^a-y]\w",
        r"(?<![\w/])(?:x)?\d{1,3}/\d",
        r"(?<!\w)(?:(?!)|Ley|§)",
        r"(?<!\w) ?S",
        r"(?i)(?<!\w)[s-t]\w{1,4}",
        r"(?:traße|[k-l]|K|\d/)\w?",
        r"(?i)[^a-y]\w",
        r"(?i:ley|ss|section)",
        r"(?i)(?:ley|ss|section)",
        r"x*",
    ],
)
def test_kinds_of_start(pattern: str) -> None:
    text = AWKWARD * 9
    compiled = re.compile(pattern)
    assert spans(Finder(compiled).finditer(Places(text))) == spans(compiled.finditer(text))


def test_rare_piece() -> None:
    pattern = re.compile(r"(?:Case )?\d{1,4}/\d\d(?!\d)")
    text = "1/22" + "x" * 900 + "Case 1/22, 3/445 7/88/99" + "y" * 900 + "Case 5/66"
    assert spans(Anchored(pattern, r"\d(?=/\d\d)").finditer(text)) == spans(pattern.finditer(text))
    with pytest.raises(ValueError, match="long"):
        Anchored(re.compile(r"a+/"), "/")


def test_first_letters() -> None:
    pattern = re.compile(starts_with(["Straße", "art.", "§"]))
    assert all(pattern.match(word) for word in ("STRAße", "straße", "ſtraße", "ART", "§ 1"))
    assert not any(pattern.match(word) for word in ("sta", "ab", "x"))
    assert either_case("k") == {"k", "K", "\u212a"}
