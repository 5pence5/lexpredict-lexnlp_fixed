"""Runs the checks and sorts what they find."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator
from types import MappingProxyType
from typing import Final

from lexnext.core.api import extract
from lexnext.core.document import Document
from lexnext.core.engine import Engine
from lexnext.core.result import ExtractionResult

from . import conflicts, dealings, ending, gaps, liability, rights
from .contract import Contract
from .model import Point, Review

type Check = Callable[[Contract], Iterator[Point]]

_CHECKS: Final[tuple[Check, ...]] = (
    conflicts.words_and_figures,
    conflicts.governing_laws,
    conflicts.courts_and_arbitration,
    conflicts.term_dates,
    conflicts.payment_periods,
    liability.limits_for_one,
    liability.unlimited,
    liability.one_indemnity,
    liability.own_fault,
    liability.late_interest,
    liability.sole_remedy,
    ending.renewal,
    ending.ending_for_one,
    ending.silence,
    ending.claims_cut_off,
    ending.bans_after_the_end,
    rights.changes_alone,
    rights.transfer_by_one,
    dealings.exclusivity,
    dealings.competing_now,
    dealings.audit_without_limits,
    dealings.insurance,
    dealings.ownership,
    gaps.blanks,
    gaps.drafting,
)

NEEDS: Final = (
    "party",
    "clause",
    "finding.drafting",
    "date",
    "duration",
    "deadline",
    "contract.renewal",
    "contract.renewal_notice",
    "contract.exclusivity",
    "contract.non_compete",
    "contract.audit",
    "contract.insurance",
    "contract.ip_ownership",
)
"""The kinds a review reads. Extracting only these takes about 60% of the time of all."""

CHECKS: Final = MappingProxyType(
    {
        "words_and_figures": "a number whose words and figures differ",
        "governing_law_conflict": "two governing laws",
        "courts_and_arbitration": "disputes that go only to court and also to arbitration",
        "term_dates": "a period whose length and dates do not fit",
        "payment_periods": "two times to pay an invoice",
        "duplicate_definition": "one term with two meanings",
        "limit_one_sided": "a limit on liability that only one side has",
        "indemnity_one_sided": "an indemnity that only one side gives",
        "termination_one_sided": "a right to leave without a reason that only one side has",
        "change_alone": "a right of one side to change the price or the terms",
        "transfer_one_sided": "one side may pass the contract on and the other may not",
        "unlimited_liability": "liability that is said to have no limit",
        "indemnity_own_fault": "an indemnity that covers the protected side's own negligence",
        "late_interest": "interest on late payment of 18% a year or more",
        "sole_remedy": "failures for which there is one remedy and no other",
        "renewal": "renewal without anyone doing anything",
        "silence": "silence that counts as a yes within a month",
        "claims_cut_off": "a time of two years or less after which claims are lost",
        "ban_after_end": "a ban on competing or hiring for a year or more after the end",
        "exclusivity": "a promise to deal with nobody else, or an exclusive right",
        "competing": "a ban on competing while the contract runs, or for less than a year after",
        "audit_unlimited": "a right to inspect records or premises with no notice or limit",
        "insurance": "a duty of one side to hold named types of insurance",
        "work_ownership": "a rule that what one side makes belongs to the other",
        "blanks": "places that nobody filled in",
        "missing_attachment": "a schedule or exhibit that is not in the text",
        "broken_reference": "a reference to a clause that does not exist",
        "blank_reference": "a clause number left blank",
        "wrong_self_reference": "a clause that gets its own number wrong",
        "reference_title_mismatch": "a reference with one clause's number and another's title",
        "duplicate_number": "two clauses with the same number",
        "circular_definition": "a definition that refers back to itself",
        "missing_clause": "a clause that this sort of contract usually has",
    }
)
"""Every check, with what it looks for. The names go in ``skip`` and in :attr:`Point.check`."""


def review(
    contract: str | Document | ExtractionResult,
    *,
    skip: Collection[str] = (),
    engine: Engine | None = None,
) -> Review:
    """Point out what in a contract is worth a reader's attention.

    Args:
        contract: The text or document, in English, or what was already extracted from it.
            A result must hold every kind in :data:`NEEDS`, because a gap is only a gap if it
            was looked for.
        skip: Names of checks to leave out. :data:`CHECKS` lists them.
        engine: The plug-ins to use. ``None`` means every installed one.

    """
    unknown = set(skip) - CHECKS.keys()
    if unknown:
        raise ValueError(f"no such check: {', '.join(sorted(unknown))}")
    result = (
        contract
        if isinstance(contract, ExtractionResult)
        else extract(contract, locale="en", kinds=None if engine else NEEDS, engine=engine)
    )
    read = Contract(result)
    found = [point for check in _CHECKS for point in check(read)]
    kind = gaps.kind_of(read)
    missing, not_checked = gaps.usual_clauses(read, kind)
    found = [p for p in (*found, *missing) if p.check not in skip]
    found.sort(key=lambda p: (-p.weight, p.quotes[0].start if p.quotes else 0, p.check))
    return Review(
        kind=kind.name if kind else "unknown",
        points=tuple(p for p in found if p.sure),
        doubtful=tuple(p for p in found if not p.sure),
        not_checked=tuple(not_checked),
    )
