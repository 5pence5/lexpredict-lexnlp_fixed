# ruff: noqa: RUF001 - formulas are shown with real multiplication signs
"""Caps on liability and statutory interest, with or without a figure. All text is invented."""

from __future__ import annotations

import pytest

from lexnext.extractors.money import FoundTerm, analyse


def found(text: str) -> FoundTerm:
    (term,) = analyse(text).terms
    return term


def liable(text: str) -> str | None:
    place = found(text).liable
    return text[slice(*place)] if place else None


@pytest.mark.parametrize(
    ("text", "cap"),
    [
        ("Liability of either party shall not exceed £500,000.", "GBP 500,000"),
        ("Supplier's liability will not exceed the Fee.", "[Fee]"),
        ("The Supplier's liability is limited to 125% of the Charges.", "125% × [Charges]"),
        ("The Supplier's total liability shall not exceed £_____.", "[blank 1]"),
        ("The Supplier's total liability shall not exceed £[figure].", "[blank 1]"),
        ("Our liability shall be limited to [***] Euros.", "[blank 1]"),
        ("The Supplier's liability shall not exceed 12 months' Fees.", "12 × [monthly Fees]"),
        (
            "The Supplier's liability shall not exceed the greater of: a) the sums paid by the "
            "Customer; b) £[ ].",
            "max([sums paid], [blank 1])",
        ),
        (
            "In no event shall either party's aggregate liability exceed the amounts paid by the "
            "Customer in the previous year.",
            "[amounts paid]",
        ),
        ("The Seller's liability, if any, shall in no event exceed the Price.", "[Price]"),
        ("Liability, including but not limited to negligence, shall not exceed £5.", "GBP 5"),
        (
            "The liability shall not exceed the greater of:\na)\tany sum paid by the Customer; or\n"
            "b)\t£[NOTE - figure to be inserted].",
            "max([sum paid], [blank 1])",
        ),
        (
            "The liability shall be limited [to the [greater][lesser of] [(a)][£●] [or] the Fees].",
            "[blank 1]",
        ),
        (
            "The liability of either Party for all Defaults (other than under clause 18.4(i) shall "
            "in no event exceed the greater of One (£1) or fifty percent (50%) of the Price.",
            "max(GBP 1, 50% × [Price])",
        ),
        ("Liability is limited to 125% of the sum paid to the Supplier.", "125% × [sum paid]"),
        ("Sellers' liability is limited to the Price to the extent it has been paid.", "[Price]"),
    ],
)
def test_liability_cap(text: str, cap: str) -> None:
    assert str(found(text).term) == f"liability: ≤ {cap}"


@pytest.mark.parametrize(
    "text",
    [
        "Nothing in this Agreement limits liability for death or personal injury.",
        "Neither party's liability is limited to the extent it arises from fraud.",
        "The Supplier's liability shall not exceed the scope of its insurance.",
        "The parties' liability is not limited to the Fees.",
        "The liability may exceed the Fees.",
        "The liability can be limited to a set amount.",
        "The liability did not exceed the Fees.",
        "The Seller's liability is limited to the repair of the Goods.",
    ],
)
def test_no_cap(text: str) -> None:
    assert analyse(text).terms == ()


@pytest.mark.parametrize(
    "text",
    [
        "The Seller is not liable unless the losses exceed £5,000.",
        "The policy has a limit of liability of not less than £5,000.",
    ],
)
def test_other_limits_near_liability(text: str) -> None:
    assert found(text).term.bound != "at_most"


@pytest.mark.parametrize(
    ("text", "party"),
    [
        ("Liability of either party shall not exceed £5.", "either party"),
        ("The Supplier's total aggregate liability shall not exceed £5.", "The Supplier's"),
        ("In no event shall the Agent be liable for more than £5.", "the Agent"),
        ("Total liability shall not exceed £5.", None),
    ],
)
def test_whose_liability(text: str, party: str | None) -> None:
    assert liable(text) == party


@pytest.mark.parametrize(
    ("text", "reading"),
    [
        ("Interest is due at [one point five per cent (1.5%)] above Base Rate.", "1.5%"),
        ("Interest is due at two point two five per cent above Base Rate.", "2.25%"),
        ("Interest is due at [4]% above Base Rate.", "4%"),
        ("Interest is due at [four] per cent per annum above Base Rate.", "4% per year"),
        ("Interest is due at [4%] per annum above Base Rate.", "4% per year"),
    ],
)
def test_margin_over_base_rate(text: str, reading: str) -> None:
    assert str(found(text).term).endswith(f": [Base Rate] + {reading}")


def test_point_needs_digits() -> None:
    assert str(found("It pays one point five million dollars.").term).endswith("USD 1,500,000")
    assert str(found("The fee is five point ten percent.").term).endswith(" 10%")


def test_statutory_interest() -> None:
    act = "Late Payment of Commercial Debts (Interest) Act 1998"
    text = f"The Buyer shall pay interest on overdue sums under the {act}."
    term = found(text)
    assert text[term.start : term.end] == act
    assert str(term.term) == f"late_charge: [rate set by the {act}]"
    assert not analyse(f"No interest is payable under the {act}.").terms
    remedy = f"Clause 5 on interest is a substantial remedy for the purposes of the {act}."
    assert not analyse(remedy).terms


def test_inflation_is_not_interest() -> None:
    assert found("The model assumes inflation of 3.4% per year.").term.purpose == "other"


def test_reference_rate_with_a_period() -> None:
    term = found("Interest is due at 4% above the 3 month LIBOR rate.").term
    assert str(term) == "interest: [3 month LIBOR rate] + 4%"


def test_maximum_in_a_name_does_not_limit_a_later_rate() -> None:
    text = "Interest accrues on the Maximum Sum at the rate which is 2% above LIBOR."
    assert found(text).term.bound == "exact"


def test_only_one_drafting_option_is_read() -> None:
    text = "Its liability will not exceed in total [the Funding Contribution][its share of it]."
    assert found(text).term.issues == ("part_not_read",)
    assert str(found(text).term) == "liability: ≤ [Funding Contribution]"


def test_a_figure_to_insert_is_a_blank() -> None:
    assert found("The Price is [£insert figure].").mentions[0].quantity is None


def test_bracketed_share() -> None:
    assert str(found("The Fee is [10%] of the Price.").term) == "fee: 10% × [Price]"


def test_a_calculation_inside_a_note_is_kept() -> None:
    text = "The fee is $[insert amount equal to 25% of the Price]."
    assert str(found(text).term).endswith("25% × [Price]")


def test_each_part_of_a_list_is_a_cap_with_its_own_scope() -> None:
    text = (
        "The Supplier's total liability shall be limited to: (i) for property damage, £10; and "
        "(ii) for all other defaults, the greater of £20 or 150% of the Price."
    )
    terms = analyse(text).terms
    assert [str(t.term) for t in terms] == [
        "liability: ≤ GBP 10",
        "liability: ≤ max(GBP 20, 150% × [Price])",
    ]
    assert [text[slice(*(t.scope or (0, 0)))] for t in terms] == [
        "property damage",
        "all other defaults",
    ]


def test_scope_after_the_amount() -> None:
    text = "Liability shall not exceed: (a) £10 for damage to property; (b) £20 in all other cases."
    scopes = [text[slice(*(t.scope or (0, 0)))] for t in analyse(text).terms]
    assert scopes == ["damage to property", "all other cases"]


@pytest.mark.parametrize(
    ("text", "cap"),
    [
        ("Its liability is limited to the total Grant distributed.", "[Grant distributed]"),
        (
            "Its liability is limited to the lower of its insurance level and the Grant.",
            "min([insurance level], [Grant])",
        ),
        ("The claim shall not exceed the total cost of the Contract.", "[cost of the Contract]"),
        ("Its liability is limited to the [greater][lesser] of [£●] or the Fees.", "[blank 1]"),
    ],
)
def test_caps_named_in_other_ways(text: str, cap: str) -> None:
    assert str(found(text).term) == f"liability: ≤ {cap}"


@pytest.mark.parametrize(
    ("text", "is_note"),
    [
        ("[Note: the usual rate of interest is 8% above the base rate.]", True),
        ("[Explanatory Note: a cap of £5 is usual.]", True),
        ("Drafting note: a cap of £5 is usual.\n", True),
        ("The Borrower shall repay the Note of £5.", False),
        ("The fee is £[NOTE - figure to be inserted].", False),
    ],
)
def test_notes_to_the_drafter(text: str, is_note: bool) -> None:
    assert found(text).is_note is is_note


def test_a_note_does_not_reach_the_clause_after_it() -> None:
    terms = analyse("[Note: 8% is usual.] Interest is due at 3% above base rate.").terms
    assert [t.is_note for t in terms] == [True, False]


def test_a_limit_covers_the_list_that_follows() -> None:
    text = "Cover shall be not less than the following: (a) each claim, $5; (b) in total, $9."
    assert [t.term.bound for t in analyse(text).terms] == ["at_least", "at_least"]
