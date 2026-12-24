# SPDX-License-Identifier: MIT
"""The values of the ``contract`` kinds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lexnext import DateValue, DurationValue


@dataclass(frozen=True, slots=True)
class LawValue:
    """A law that governs the contract."""

    name: str | None
    """The place as written, such as ``New York``. ``None`` when the contract leaves it blank."""
    code: str | None = None
    """ISO 3166, such as ``US-NY`` or ``GB-ENG``. ``None`` when the place is not in the list."""


@dataclass(frozen=True, slots=True)
class EndValue:
    """When the contract's first term ends."""

    outcome: Literal["date", "open", "event", "length", "blank"]
    """``date``: on a known day. ``open``: it runs until somebody ends it. ``event``: when
    something happens. ``length``: the length is known but not the day it starts. ``blank``: a gap
    in a draft."""
    date: DateValue | None = None
    length: DurationValue | None = None
    start: DateValue | None = None
    """The day the length was counted from."""


@dataclass(frozen=True, slots=True)
class RenewalValue:
    """Whether and how the contract goes on after its first term."""

    how: Literal["automatic", "optional", "agreed", "none"]
    """``automatic``: unless somebody stops it. ``optional``: a party may choose it. ``agreed``:
    both must want it. ``none``: the contract says that it does not renew."""
    length: DurationValue | None = None
    repeats: bool = False
    """Whether it can renew more than once."""


@dataclass(frozen=True, slots=True)
class LiabilityExclusion:
    """Types of loss that cannot be claimed, whatever the amount."""

    losses: tuple[str, ...]
    """Any of ``consequential``, ``indirect``, ``incidental``, ``special``, ``punitive``,
    ``exemplary``, ``multiplied``, ``lost_profits``, ``lost_revenue``, ``lost_business``,
    ``lost_data``, ``lost_goodwill`` and ``other_than_direct``, in the order of the text."""
    scope: Literal["both", "one"]
    """``both``: it protects every party. ``one``: it names only one side."""


@dataclass(frozen=True, slots=True)
class AssignmentValue:
    """Whether the contract, or rights under it, can be passed to somebody else."""

    rule: Literal["consent", "free", "barred"]
    """``consent``: only if the other side agrees. ``free``: without asking. ``barred``: not at
    all, or the sentence names no way to allow it."""
    scope: Literal["both", "one"]
    """``both``: the rule is for every party. ``one``: it names only one side."""
    change_of_control: Literal["allowed", "counts"] | None = None
    """``allowed``: a merger or a sale of the business is an exception. ``counts``: it is treated
    as a transfer. ``None``: the sentence does not speak of it."""


@dataclass(frozen=True, slots=True)
class TerminationValue:
    """A right to end the contract without giving a reason."""

    scope: Literal["both", "one"]
    """``both``: any party has it. ``one``: only one side."""
    notice: DurationValue | None = None
    """How long before the end notice must be given."""


@dataclass(frozen=True, slots=True)
class ExclusivityValue:
    """A promise that somebody will be the only one."""

    form: Literal["rights", "purchase", "others"]
    """``rights``: somebody gets an exclusive right, licence or role. ``purchase``: goods or
    services must come from one source. ``others``: a party may not deal with anybody else."""


@dataclass(frozen=True, slots=True)
class NonCompeteValue:
    """A ban on competing, or on working with competitors."""

    scope: Literal["both", "one"]
    """``both``: it binds every party. ``one``: it names only one side."""
    after_end: bool = False
    """Whether it goes on after the contract, or somebody's part in it, has ended."""
    length: DurationValue | None = None
    """How long it lasts. When ``after_end`` is true, how long after the end."""


@dataclass(frozen=True, slots=True)
class AuditValue:
    """A right to look at the other side's records or premises."""

    scope: Literal["both", "one"]
    """``both``: every party has it. ``one``: only one side."""
    covers: tuple[Literal["records", "premises"], ...] = ()
    """What may be looked at. Empty when the sentence speaks only of an audit."""
    notice: DurationValue | None = None
    """How long before the visit notice must be given."""
    per_year: int | None = None
    """How many times a year it may be used."""


@dataclass(frozen=True, slots=True)
class InsuranceValue:
    """A duty to hold insurance, or a rule about the insurance that must be held."""

    scope: Literal["both", "one"]
    """``both``: every party must. ``one``: it names only one side."""
    covers: tuple[str, ...] = ()
    """Any of ``general_liability``, ``product_liability``, ``professional_liability``,
    ``employers_liability``, ``workers_compensation``, ``automobile``, ``property``, ``umbrella``,
    ``cyber``, ``clinical_trials``, ``business_interruption``, ``cargo``, ``media`` and
    ``directors``, in the order of the text."""
    additional_insured: bool = False
    """Whether somebody else must be named on the policy."""


@dataclass(frozen=True, slots=True)
class OwnershipValue:
    """Who gets the intellectual property that somebody makes."""

    how: Literal["assigned", "promised", "for_hire", "owned"]
    """``assigned``: it passes now ("hereby assigns"). ``promised``: somebody must pass it on
    later. ``for_hire``: it is a work made for hire. ``owned``: the sentence only says whose it
    is."""
    scope: Literal["both", "one"]
    """``both``: the rule is for every party. ``one``: it names only one side."""


@dataclass(frozen=True, slots=True)
class FirstRefusalValue:
    """A right to be asked before anybody else."""

    form: Literal["refusal", "offer", "negotiation", "match"]
    """``refusal``: a right of first refusal. ``offer``: something must be offered first to
    somebody. ``negotiation``: a right to negotiate first. ``match``: a right to match what
    somebody else offers."""
    length: DurationValue | None = None
    """The first length of time after the words of the right: how long there is to answer, or how
    long the right lasts."""


@dataclass(frozen=True, slots=True)
class NonSolicitValue:
    """A ban on hiring away staff or taking customers."""

    whom: tuple[Literal["staff", "customers"], ...]
    scope: Literal["both", "one"]
    """``both``: it binds every party. ``one``: it names only one side."""
    after_end: bool = False
    """Whether it goes on after the contract, or somebody's part in it, has ended."""
    length: DurationValue | None = None
    """How long it lasts. When ``after_end`` is true, how long after the end."""


@dataclass(frozen=True, slots=True)
class ChangeOfControlValue:
    """What happens when a party is sold, merges, or gets a new owner."""

    effect: Literal["ends", "transfer", "allowed", "notice", "payment", "defined", "other"]
    """``ends``: the contract ends, or somebody may end it. ``transfer``: it counts as a transfer
    or needs consent. ``allowed``: the contract may pass to the new owner without consent.
    ``notice``: the other side must be told. ``payment``: something falls due. ``defined``: the
    sentence only says what the term means. ``other``: something else."""
    scope: Literal["both", "one"]
    """``both``: the rule is for every party. ``one``: it names only one side."""


@dataclass(frozen=True, slots=True)
class NoChallengeValue:
    """A promise not to contest somebody's rights, or not to sue."""

    form: Literal["contest", "sue", "release"]
    """``contest``: not to dispute that rights are valid or whose they are. ``sue``: not to bring
    a claim. ``release``: claims are given up."""
    scope: Literal["both", "one"]
    """``both``: it binds every party. ``one``: it names only one side."""
    after_end: bool = False
    """Whether it goes on after the contract has ended."""
