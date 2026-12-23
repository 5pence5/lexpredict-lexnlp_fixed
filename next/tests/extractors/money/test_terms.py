# ruff: noqa: RUF001 - formulas are shown with real multiplication and minus signs
"""Clauses to formulas, limits, purposes and schedules. All clauses are invented."""

from __future__ import annotations

import pytest

from lexnext.extractors.money import MoneyTerm, analyse, money, percent, to_text
from lexnext.extractors.money.expr import Add, Max, Min, Sub


def only(text: str) -> MoneyTerm:
    (found,) = analyse(text).terms
    return found.term


FORMULAS = {
    "The fee is the greater of (a) $5,000,000 and (b) 10% of the Fees.": (
        "max(USD 5,000,000, 10% × [Fees])"
    ),
    "The amount is the greater of $5,000,000, 10% of EBITDA and 3% of Total Assets.": (
        "max(USD 5,000,000, 10% × [EBITDA], 3% × [Total Assets])"
    ),
    "It is the lesser of (a) $5,000,000 and (b) the greater of (i) 15% of the Price and (ii) $2.": (
        "min(USD 5,000,000, max(15% × [Price], USD 2))"
    ),
    "The late charge is 5% of the overdue payment or $50, whichever is greater.": (
        "max(5% × [overdue payment], USD 50)"
    ),
    "The limit is £1m or, if greater, 125% of the Charges.": "max(GBP 1,000,000, 125% × [Charges])",
    "The limit is the total Charges paid before the claim, or £100,000 if greater.": (
        "max([Charges paid], GBP 100,000)"
    ),
    "Interest accrues at Term SOFR plus 2.75%.": "[Term SOFR] + 2.75%",
    "Interest accrues at 4% a year above the Bank of England base rate.": (
        "[Bank of England base rate] + 4% per year"
    ),
    "Interest accrues at 2% below the base rate.": "[base rate] − 2%",
    "Interest accrues at EURIBOR plus the Applicable Margin of 325 basis points.": (
        "[EURIBOR] + 3.25%"
    ),
    "Interest is Term SOFR (subject to a 1.00% floor) plus 5.00%.": "max([Term SOFR], 1%) + 5%",
    "Interest is EURIBOR plus 4%, provided that EURIBOR shall not be less than zero.": (
        "max([EURIBOR], 0%) + 4%"
    ),
    "The Charges shall increase by RPI + 3%.": "[RPI] + 3%",
    "Damages are 1% of the Fees for each day of delay up to a maximum of 10%.": (
        "min(1% × [Fees] × [days of delay], 10% × [Fees])"
    ),
    "Damages are $1,000 per day, not to exceed $50,000 in the aggregate.": (
        "min(USD 1,000 per day × [number of days], USD 50,000)"
    ),
    "The fee is 25% of EBITDA in excess of $10,000,000, not to exceed $5,000,000.": (
        "min(25% × max(0, [EBITDA] − USD 10,000,000), USD 5,000,000)"
    ),
    "The Earn-Out is 20% of the amount by which EBITDA exceeds $8,000,000.": (
        "20% × max(0, [EBITDA] − USD 8,000,000)"
    ),
    "The royalty is the greater of 6% of Net Sales and $0.35 per unit sold.": (
        "max(6% × [Net Sales], USD 0.35 per unit × [number of units])"
    ),
    "The Price is $10,000,000 less the sum of Indebtedness and Transaction Expenses.": (
        "USD 10,000,000 − ([Indebtedness] + [Transaction Expenses])"
    ),
    "The Earnout is 10% of (Gross Profit less $500,000).": "10% × ([Gross Profit] − USD 500,000)",
    "The penalty is 10 000 € per breach.": "EUR 10,000 per breach",
    "The fee is £25 per user per month.": "GBP 25 per user per month",
}


@pytest.mark.parametrize("text", FORMULAS)
def test_formulas(text: str) -> None:
    term = only(text)
    assert to_text(term.formula) == FORMULAS[text]
    assert not term.issues


# One input stays one input, and what belongs to the whole list is added to the whole list.
WIDER_FORMULAS = {
    "The holder owns 50% of the assets or earning power of the Company.": (
        "50% × [assets or earning power of the Company]"
    ),
    "They hold 5% of the issued and outstanding shares of the Company.": (
        "5% × [issued and outstanding shares of the Company]"
    ),
    "The rate is 2% per annum in excess of the interest rate then in effect.": (
        "[interest rate] + 2% per year"
    ),
    "Pay the greater of (a) $100 and (b) 5% of the Fees, plus accrued interest.": (
        "max(USD 100, 5% × [Fees]) + [accrued interest]"
    ),
    "It is $40 million less than the total Storm Costs.": "[Storm Costs] − USD 40,000,000",
    "The Tenant shall pay $96,000 (plus any applicable sales and other taxes).": (
        "USD 96,000 + [applicable sales and other taxes]"
    ),
    "The Tenant shall pay $5,000 or such lesser amount as shall equal the unpaid balance.": (
        "min(USD 5,000, [unpaid balance])"
    ),
    "The fee is the product of (a) 2%, (b) the Balance, and (c) a fraction, the numerator of "
    "which is the number of days elapsed and the denominator of which is 360.": (
        "2% × [Balance] × ([number of days elapsed] ÷ 360)"
    ),
    "The reserve equals LIBOR divided by (ii) one minus the Reserve Percentage.": (
        "[LIBOR] ÷ (1 − [Reserve Percentage])"
    ),
    "The price is the quotient of (1) $275,000 divided by (2) 80% of the Closing Price.": (
        "USD 275,000 ÷ (80% × [Closing Price])"
    ),
    "The Company shall pay 100% of the principal amount plus all interest, fees and costs.": (
        "100% × [principal amount] + [interest] + [fees] + [costs]"
    ),
    "The mark is an 11% return on Invested Capital.": "11% × [Invested Capital]",
}


@pytest.mark.parametrize("text", WIDER_FORMULAS)
def test_wider_formulas(text: str) -> None:
    assert to_text(only(text).formula) == WIDER_FORMULAS[text]


# A wrong formula is worse than none.
NOT_SUPPORTED = [
    "The royalty payable to Acme less $500 is due on the first of May.",
    "All revenues including shipping and handling charges, minus refunds, are shared.",
    "It is the lesser of (a) $28,000 and (b) 55%.",
    "The rent is 2.9 times the Pay earned in the first year, or due to be earned in the second "
    "year of the Term, whichever is greater.",
    "The rate is the greater of (a) $500 and (b) solely for New Loans, 1.5% of the Loan.",
    "The Tenant pays for the additional services plus 10%.",
]


@pytest.mark.parametrize("text", NOT_SUPPORTED)
def test_no_formula_without_support(text: str) -> None:
    kinds = (Add, Sub, Max, Min)
    assert not [t for t in analyse(text).terms if isinstance(t.term.formula, kinds)]


TIERS = {
    "Royalty is 5% of Net Sales up to $1,000,000 and 3% of Net Sales thereafter.": 110_000,
    "Royalty is 5% on the first $1,000,000 of Net Sales, 4% on the next $1,000,000 and 3% on all "
    "Net Sales above $2,000,000.": 120_000,
    "Royalty is 6% of the first $500,000 of the Net Sales and 3% of the balance.": 105_000,
}


@pytest.mark.parametrize("text", TIERS)
def test_tiers(text: str) -> None:
    assert only(text).evaluate({"Net Sales": money(3_000_000, "USD")}).value == TIERS[text]


def test_unit_price_tiers() -> None:
    term = only("The fee is $2.00 per unit for the first 100 units and $1.50 per unit thereafter.")
    assert term.evaluate({"number of units": 150}).value == 275


def test_different_bases_are_not_joined_into_tiers() -> None:
    found = analyse("Pay 5% of Net Sales up to $1,000 and 3% of Service Fees above $1,000.")
    assert "tiered" not in " ".join(to_text(t.term.formula) for t in found.terms)


@pytest.mark.parametrize(
    ("text", "bound"),
    [
        ("Liability shall not exceed £5.", "at_most"),
        (
            "Neither party's total aggregate liability under this agreement shall exceed £5.",
            "at_most",
        ),
        ("The Borrower shall not permit the total of all its debts to exceed $5.", "at_most"),
        ("Seller is not liable for losses in excess of $5.", "at_most"),
        ("Seller is not liable unless the losses exceed $5.", "more_than"),
        ("Seller has no liability until losses exceed $5.", "more_than"),
        ("The insurance shall be not less than $5.", "at_least"),
        ("The fee shall be at least $5.", "at_least"),
        ("A minimum fee of $5 is due.", "at_least"),
        ("The rent is subject to a collar of £5.", "at_least"),
        ("Liability shall not be limited to £5.", "not_a_limit"),
        ("There is no cap of £5 on liability.", "not_a_limit"),
        ("Losses including but not limited to £5 of fees.", "exact"),
        ("The fee is about $5.", "approximately"),
        ("The fee is $5.", "exact"),
        ("The Lender will not charge a Buyer an Establishment Fee exceeding $5.", "at_most"),
        ("This clause shall not apply to a debt or a loan in excess of $5.", "more_than"),
    ],
)
def test_bounds(text: str, bound: str) -> None:
    assert only(text).bound == bound


def test_two_limits_on_one_base() -> None:
    low, high = analyse("The holdback is not less than 5% nor more than 10% of the Price.").terms
    assert (low.term.bound, to_text(low.term.formula)) == ("at_least", "5% × [Price]")
    assert (high.term.bound, to_text(high.term.formula)) == ("at_most", "10% × [Price]")


@pytest.mark.parametrize(
    ("text", "purpose"),
    [
        ("Supplier's liability shall not exceed two times the annual Fees or £1m.", "liability"),
        ("Tenant shall pay rent of £5 per month.", "rent"),
        ("Licensee shall pay a royalty of 5% of Net Sales.", "royalty"),
        ("Supplier shall maintain insurance of £5.", "insurance"),
        ("The salary is £45,000 per annum.", "compensation"),
        ("It is $5.", "other"),
    ],
)
def test_purposes(text: str, purpose: str) -> None:
    assert analyse(text).terms[0].term.purpose == purpose


def test_what_was_not_modelled_is_said() -> None:
    found = analyse("Royalty: 3% of Net Sales, reduced by 50% if no Valid Claim exists.")
    assert "conditional_change_not_applied" in found.terms[0].term.issues
    found = analyse("The credit is 2% of the Charges for each 0.1% below 99.9%.")
    assert "steps_not_modelled" in found.terms[0].term.issues


def test_defined_amounts_feed_later_formulas() -> None:
    text = 'Pay £80,000 (the "Price"). Liability shall not exceed 150% of the Price.'
    found = analyse(text)
    assert [str(q) for q in found.definitions] == ["Price"]
    assert found.evaluate(found.terms[-1]) == money(120_000, "GBP")


def test_schedules() -> None:
    (lines,) = analyse(
        "Pay $5,000 at Closing, $3,000 on 1 May 2027 and $2,000 on 1 June 2027."
    ).schedules
    assert [p.due for p in lines.schedule.payments] == [
        "at Closing",
        "on 1 May 2027",
        "on 1 June 2027",
    ]
    assert str(lines.schedule.total()) == "USD 10,000"
    (shares,) = analyse("The Price is payable 30% on signature and 70% on delivery.").schedules
    assert [p.due for p in shares.schedule.payments] == ["on signature", "on delivery"]
    (parts,) = analyse("Pay $40,000 in eight equal semi-annual instalments of $6,000.").schedules
    assert parts.schedule.payments[0].frequency == "half-year"
    assert parts.schedule.number_of_payments == 8
    assert parts.schedule.issues == ("total_differs",)


def test_rates_need_a_rate() -> None:
    term = only("Interest accrues at SOFR plus 2%.")
    assert term.evaluate({"SOFR": percent("5.3")}).percent == percent("7.3").percent


def test_one_limit_over_a_list() -> None:
    text = (
        "The Lender will advance up to but not exceeding: for Alder, the sum of $15,594.93; "
        "for Birch, the sum of $10,735.25."
    )
    assert [t.term.bound for t in analyse(text).terms] == ["at_most", "at_most"]


def test_british_per_cent_with_a_full_stop() -> None:
    (found,) = analyse("Holders of at least 90 per cent. (90%) of the shares consent.").terms
    assert found.term.bound == "at_least"
    assert len(found.mentions) == 1
    assert str(only("It is 5 per cent. of the Price.")).endswith("5% × [Price]")


@pytest.mark.parametrize(
    ("text", "trigger"),
    [
        ("The Distributor shall notify the Licensor if $10 or more is unpaid.", True),
        ("In the event that at least $10 is unpaid, the Licensor may terminate.", True),
        ("If the Agreement ends, at least $10 is payable.", False),
        ("Licensee shall pay at least $10 per month.", False),
    ],
)
def test_a_trigger_is_not_a_floor(text: str, trigger: bool) -> None:
    assert analyse(text).terms[0].is_trigger is trigger


def test_very_long_figures_are_shown_exactly() -> None:
    assert str(only(f"It is {'9' * 28}%.")).endswith(f"{'9' * 28}%")
    assert str(only(f"It is {'9' * 40}%.")).endswith(f"{'9' * 40}%")


def test_figures_still_to_be_agreed() -> None:
    assert to_text(only("The fee is £[5,000] per month.").formula) == "GBP 5,000 per month"
    assert to_text(only("The fee is [0.50]% of the Price.").formula) == "0.5% × [Price]"


def test_lessor_written_for_lesser() -> None:
    term = only("Liability is limited to the lessor of (i) the Fees or (ii) $5.")
    assert to_text(term.formula) == "min([Fees], USD 5)"
    assert to_text(only("The lessor of the Premises shall pay $5.").formula) == "USD 5"


def test_a_list_after_a_colon() -> None:
    term = only("It is the product of: (i) the price per share, and (ii) the number of shares.")
    assert to_text(term.formula) == "[price per share] × [number of shares]"


@pytest.mark.parametrize(
    "text",
    [
        "The sum is the exposure of the Seller at Review Point less any Amounts paid.",
        "The sum is the total exposure at Final\n\nReview less any Amounts paid.",
    ],
)
def test_half_a_phrase_makes_no_formula(text: str) -> None:
    assert analyse(text).terms == ()


@pytest.mark.parametrize(
    ("text", "formula"),
    [
        (
            "It is found by multiplying the new unit price by the estimated quantity.",
            "[new unit price] × [estimated quantity]",
        ),
        (
            "It is found by dividing the Total Cost by the number of units.",
            "[Total Cost] ÷ [number of units]",
        ),
        ("It is found by multiplying $5 by the number of cars.", "USD 5 × [number of cars]"),
    ],
)
def test_multiplying_and_dividing(text: str, formula: str) -> None:
    assert to_text(only(text).formula) == formula


@pytest.mark.parametrize(
    "text",
    [
        "It is found by multiplying the result by the quantity.",
        "It is found by multiplying the amount set by the Board by the quantity.",
    ],
)
def test_unclear_multiplying_makes_no_formula(text: str) -> None:
    assert analyse(text).terms == ()


def test_a_bond_in_the_sum_of_an_amount() -> None:
    text = "We are bound in the sum of $5,000, for which we bind ourselves, our heirs, and assigns."
    assert to_text(only(text).formula) == "USD 5,000"


def test_mills() -> None:
    assert to_text(only("Energy costs 6.39 Mills per hour.").formula).startswith("USD 0.00639")
