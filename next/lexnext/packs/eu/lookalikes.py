# ruff: noqa: E501
"""Leaves out words that look like a law or court of the pack and are something else.

"Chapter VII of the Charter of the United Nations" is no EU law, the International Court of Justice
does not sit in Luxembourg, and "article 12" in a contract with articles of its own is one of them.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Final

from lexnext import ReferenceValue

from ..shorts import other_meanings
from ..world.titles import title_start

if TYPE_CHECKING:
    from .references import Mention

_CHARTER: Final = re.compile(r"(?:Charter|Charte|Carta|Charta)$")
_OUR_CHARTER: Final = re.compile(
    r"\s{1,3}(?:of|des?|de\s{1,3}los|dos|der)\s{1,3}(?:the\s{1,3})?"
    r"(?:Fundamental|EU\b|European\s{1,3}Union|[Dd]roits|Derechos|Direitos|Grundrechte)"
)
_OF: Final = re.compile(r"\s{1,3}(?:of|des?|du|del|do|da|dos|der)\s{1,3}[^\W\d_]")
_UNITED_NATIONS: Final = re.compile(
    r"\b(?:Charter\s{1,3}of\s{1,3}the\s{1,3}United\s{1,3}Nations|(?:UN|U\.N\.|United\s{1,3}Nations)\s{1,3}Charter"
    r"|Charte\s{1,3}des\s{1,3}Nations\s{1,3}[Uu]nies|Carta\s{1,3}de\s{1,3}las\s{1,3}Naciones\s{1,3}Unidas"
    r"|Carta\s{1,3}das\s{1,3}Na\u00e7\u00f5es\s{1,3}Unidas|Charta\s{1,3}der\s{1,3}Vereinten\s{1,3}Nationen)"
)
_OUR_RIGHTS: Final = re.compile(
    r"\b(?:Charter\s{1,3}of\s{1,3}Fundamental|EU\s{1,3}Charter|Charte\s{1,3}des\s{1,3}droits\s{1,3}fondamentaux"
    r"|Carta\s{1,3}d[eo]s\s{1,3}(?:los\s{1,3})?D|Grundrechte)"
)
_CONSTITUTION: Final = re.compile(r"(?:Constituci\u00f3n|Constitui\u00e7\u00e3o)$")
_SETTING_UP: Final = re.compile(
    r"\s{1,3}(?:del?|de\s{1,3}las?|de\s{1,3}los|do|da|dos|das)\s{1,3}(?:la\s{1,3})?"
    r"(?!Estado|Rep\u00fablica|Reino|Espa\u00f1a|Portugal|Uni\u00f3n|[0-9]|[a-z]{4,10}\s{1,3}de\s{1,3}(?:dos\s{1,3})?mil)[^\W\d_]"
)
"""``la Constitución del Tribunal`` is the setting up of a tribunal."""
_CONDITIONS: Final = re.compile(
    r"(?i:normas|condiciones|estipulaciones|disposiciones|conditions|clauses|condi\u00e7\u00f5es|cl\u00e1usulas|disposi\u00e7\u00f5es)"
    r"\s{1,3}(?i:g\u00e9n\u00e9rales|generales|gerais|particuli\u00e8res|particulares|especiales|especiais|sp\u00e9ciales)\b"
)
"""The general conditions that a contract takes in are no law."""
_ARTICLE_HEAD: Final = re.compile(
    r"^[ \t]{0,8}(?i:articles?|art\u00edculo|articulo|artigo|articolo|artikel|cl\u00e1usula|clause)[ \t]{1,3}"
    r"(?P<number>[0-9]{1,3})(?:[.,][0-9]{1,3}){0,2}(?:er|\s?[\u00ba\u00aa\u00b0])?(?=\s{0,3}(?:$|[-:.\u2013\u2014]|[A-Z\u00c0-\u00dd]))",
    re.MULTILINE,
)
_LEAST_ARTICLES: Final = 2
_ACT_NUMBER: Final = re.compile(r"(?P<year>(?:19|20)[0-9]{2})/(?P<number>[0-9])$")
_REST: Final = re.compile(r"[ \u00a0](?P<rest>[0-9]{3})(?![0-9]|[.,][0-9])")
_CELEX: Final = re.compile(r"celex:3(?P<year>[0-9]{4})(?P<letter>[A-Z])(?P<number>[0-9]{4})")
_COURT_OF_JUSTICE: Final = "Court of Justice"
_LONGER_COURT: Final = re.compile(r"(?P<word>[A-Z][a-z]+)\s{1,3}$")
_BEFORE_COURT: Final = frozenset(
    {"The", "This", "Said", "By", "Under", "To", "From", "In", "Before"}
)
_OTHER_SEAT: Final = re.compile(
    r"\s{1,3}(?:of|for)\s{1,3}(?:the\s{1,3})?(?!Europe|EU\b)[A-Z][a-z]+"
)


_CONTRACT: Final = (
    r"(?:convention(?!\s{1,3}de\s{1,3})|contrat|accord|avenant|contrato|acordo|acuerdo|convenio|termo|estatuto"
    r"|contratto|accordo|overeenkomst|vertrag(?:e?s)?)"
)
_OWN_AFTER: Final = re.compile(
    rf"\s{{0,3}}(?:ci-(?:dessus|dessous|apr\u00e8s|avant)\b"
    rf"|[)\s]{{0,3}}(?:[a-z\u00e0-\u00ff']{{1,14}}\s{{1,3}}){{0,3}}(?:pr\u00e9sente?|presente)\s{{1,3}}{_CONTRACT}\b"
    rf"|\s{{0,3}}(?:deste|neste|de\s{{1,3}}este|del\s{{1,3}}presente)\s{{1,3}}{_CONTRACT}\b)",
    re.IGNORECASE,
)
_OWN_INSIDE: Final = re.compile(
    rf"\b(?:pr\u00e9sente?|presente|deste|neste|este|diese[rsm]?|vorliegenden|deze|onderhavige)\s{{1,3}}{_CONTRACT}$",
    re.IGNORECASE,
)
"""``article 6 ci-dessus`` and ``cl\u00e1usula 8 deste contrato`` are clauses of the contract itself."""
_HEADING: Final = re.compile(
    r"[^\Wa-z\u00df-\u00ff]{4,}\s{1,3}[^\Wa-z\u00df-\u00ff]+(?=\s{0,3}(?:$|[.:\n]))"
)
_LINE_START: Final = re.compile(r"(?:^|\n)[ \t]{0,8}(?:[0-9]{1,4}[ \t]{1,8})?$")
_POST_CODE: Final = re.compile(r"\s{0,3}[:n\u00ba\u00b0.]{0,3}\s{0,3}[0-9]{2}\.?[0-9]{3}")
_IN_TABLE: Final = re.compile(r"[ ]?(?:[|\t\n]|$)")
_TITLE_END: Final = re.compile(r"\b(?:Acts?|Regulations?|Rules|Code|Law)$")
_SHORT_NAME: Final = 3
_OURS: Final = frozenset(
    {"EU", "EC", "EEC", "European", "Union", "Community", "Communities", "Commission"}
)


def is_other_court(text: str, start: int, end: int) -> bool:
    """Say whether "Court of Justice" is part of the name of a court outside the EU."""
    if " ".join(text[start:end].split()) != _COURT_OF_JUSTICE:
        return False
    before = _LONGER_COURT.search(text, max(0, start - 30), start)
    longer = before is not None and before["word"] not in _BEFORE_COURT
    return longer or _OTHER_SEAT.match(text, end) is not None


def _tail_of_title(text: str, start: int, end: int) -> bool:
    """Say whether a name is only the end of a longer one: "Cal. Open Data Act"."""
    if len(text[start:end].split()) > _SHORT_NAME:
        return False  # "General Data Protection Regulation" is a whole name
    last = _TITLE_END.search(text, start, end)
    first = title_start(text, last.start()) if last else None
    if first is None or first >= start:
        return False
    before = re.findall(r"[^\W\d_]+", text[first:start])
    return any(w[0].isupper() and w not in _OURS and w.lower() != "new" for w in before)


def _own_or_label(text: str, mention: Mention) -> bool:
    """Say whether a name or number belongs to the contract, or is a label in it."""
    start, end = mention.start, mention.end
    if text[start:end] == "CEP":
        return bool(_POST_CODE.match(text, end) or _IN_TABLE.match(text, end))
    if mention.value.work_id is None and mention.antecedent is None:
        if _OWN_AFTER.match(text, end) or _OWN_INSIDE.search(text, start, end):
            return True
        return bool(
            _HEADING.fullmatch(text, start, end)
            and _LINE_START.search(text, max(0, start - 20), start)
        )
    return False


def without_lookalikes(text: str, mentions: Iterable[Mention]) -> list[tuple[int, Mention]]:
    """Return the mentions that stay, each with its number in the full list."""
    every: Sequence[Mention] = list(mentions)
    own = {int(m["number"]) for m in _ARTICLE_HEAD.finditer(text)}
    if len(own) < _LEAST_ARTICLES:
        own = set()
    other = other_meanings(text)
    united = _UNITED_NATIONS.search(text) is not None and _OUR_RIGHTS.search(text) is None
    gone: set[int] = set()
    kept = []
    for number, mention in enumerate(every):
        if (
            mention.antecedent in gone
            or text[mention.start : mention.end] in other
            or _own_or_label(text, mention)
            or _is_other(text, mention, own, united=united)
        ):
            gone.add(number)
        else:
            kept.append((number, _whole_number(text, mention)))
    return kept


def _is_other(text: str, mention: Mention, own: Collection[int], *, united: bool) -> bool:
    words = text[mention.start : mention.end]
    if mention.rule_id == "provision":
        # An article of the contract itself. A much higher number belongs to a law.
        pinpoint = mention.value.pinpoint
        first = re.match(r"[0-9]{1,3}", pinpoint[0][1]) if pinpoint else None
        inside = bool(pinpoint) and pinpoint[0][0] in {"article", "section"}
        return bool(own and inside and first and int(first[0]) <= 2 * max(own))
    if mention.rule_id == "name" and _tail_of_title(text, mention.start, mention.end):
        return True
    if mention.rule_id == "unknown":
        return _CONDITIONS.search(words) is not None
    if _CHARTER.search(words):
        if _OF.match(text, mention.end) and not _OUR_CHARTER.match(text, mention.end):
            return True
        return united
    return bool(_CONSTITUTION.search(words) and _SETTING_UP.match(text, mention.end))


def _whole_number(text: str, mention: Mention) -> Mention:
    """Give both readings of "2019/2 034", where a scan may have put a blank into the number."""
    if not (_ACT_NUMBER.search(text, mention.start, mention.end) and mention.value.work_id):
        return mention
    rest = _REST.match(text, mention.end)
    celex = _CELEX.fullmatch(mention.value.work_id)
    if rest is None or celex is None:
        return mention
    whole = f"{celex['number'].lstrip('0')}{rest['rest']}"
    other = f"celex:3{celex['year']}{celex['letter']}{whole}"
    value: ReferenceValue = replace(
        mention.value,
        status="ambiguous",
        id=None,
        work_id=None,
        url=None,
        candidates=(other, mention.value.work_id),
        fields=(),
        title=None,
    )
    return replace(mention, end=rest.end(), value=value, raw_score=0.4)
