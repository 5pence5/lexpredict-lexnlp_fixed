# SPDX-License-Identifier: MIT
"""Resolve a company name where its ending matters to which party is meant."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .introduction import Draft
from .legal_forms import FORM_RE, name_key, strip_form

_SEPARATOR = re.compile(r"(?:[ \t]*,[ \t]*|\s+)")
_CONTINUES = re.compile(r"(?i)(?:co(?:mpany)?|p(?:te|ty|vt)|private|proprietary)\.?")


def _ending(text: str, end: int) -> re.Match[str] | None:
    gap = _SEPARATOR.match(text, end)
    return FORM_RE.match(text, gap.end()) if gap else None


@dataclass(frozen=True, slots=True)
class CompanyMatch:
    """The end of the printed name and the drafts it identifies. None may fit."""

    end: int
    parties: tuple[int, ...]
    is_name: bool


class CompanyNames:
    """Tell 'Alder LLC' apart from 'Alder Inc.' even when the spelling of 'Inc.' varies."""

    def __init__(self, drafts: list[Draft]) -> None:
        self._stems: dict[str, list[int]] = {}
        self._labels: dict[str, list[int]] = {}
        self._forms: dict[str, set[str]] = {}
        self._bare: dict[str, list[int]] = {}
        self._names: dict[tuple[str, str], list[int]] = {}
        for i, draft in enumerate(drafts):
            for name in dict.fromkeys(a.text.casefold() for a in draft.aliases):
                self._labels.setdefault(name, []).append(i)
            if draft.name:
                stem = strip_form(draft.name)
                if stem == draft.name:
                    self._bare.setdefault(stem.casefold(), []).append(i)
                else:
                    self._stems.setdefault(stem.casefold(), []).append(i)
                    key = name_key(draft.name)
                    self._names.setdefault(key, []).append(i)
                    for alias in draft.aliases:
                        if not alias.is_role:
                            self._forms.setdefault(alias.text.casefold(), set()).add(key[1])

    def resolve(self, text: str, start: int, end: int) -> CompanyMatch | None:
        """Check a possible short name. Return None if ordinary matching suffices."""
        if not self._stems:
            return None
        stem = " ".join(text[start:end].split()).casefold()
        if stem not in self._stems and stem not in self._forms:
            return None
        # The heading may use 'Alder, Incorporated' even if the opening said 'Alder Inc.'.
        if form := _ending(text, end):
            # "Co., Ltd." and "Pte. Ltd." have two parts.
            if _CONTINUES.fullmatch(form[0]):
                form = _ending(text, form.end()) or form
            key = name_key(text[start : form.end()])
            if stem not in self._stems:
                # A stated nickname with a compatible ending is still an alias.
                if key[1] in self._forms[stem] or form[0].casefold() in self._labels:
                    return None
                return CompanyMatch(form.end(), (), is_name=False)
            return CompanyMatch(form.end(), tuple(self._names.get(key, ())), is_name=True)
        if stem not in self._stems:
            return None
        # An expressly named "Harbor" is a different party from "Harbor AB".
        if stem in self._bare:
            return CompanyMatch(end, tuple(self._bare[stem]), is_name=True)
        # A shared stem alone does not establish a joint label.
        if stem in self._labels:
            return CompanyMatch(end, tuple(self._labels[stem]), is_name=False)
        if len(self._stems[stem]) > 1:
            return CompanyMatch(end, (), is_name=False)
        return None
