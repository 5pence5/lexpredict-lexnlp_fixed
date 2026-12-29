"""Faults found in a second look at contracts nobody had tuned on. Every sentence is invented."""
# ruff: noqa: RUF001

from __future__ import annotations

import pytest

from lexnext import extract
from lexnext.extractors.money import analyse
from lexnext.extractors.money.expr import to_text
from lexnext.extractors.money.noise import repaired


def read(text: str, locale: str = "en") -> list[str]:
    """Return the kind, purpose, limit and formula of each payment or measure."""
    found = extract(text, locale=locale)
    return [
        f"{e.kind.removeprefix('payment.')} {e.value}"
        for e in found
        if e.kind in {"payment.term", "payment.cap", "payment.floor", "measure.term"}
    ]


def formulas(text: str) -> list[str]:
    return [to_text(t.term.formula) for t in analyse(text).terms]


@pytest.mark.parametrize(
    "text",
    [
        "Tidal Energy Regulation 312/2017 applies to the jetty.",
        "Deliver the crates to Room 14 USD Hall.",
        "See drawing SEK 3307 for the hinge.",
        "Two pumps of type RM 410 are on order.",
        "Harbour Office, 9 Mill Lane, Saltby, DM4 3BQ",
        "9 SUPPLIER DUTIE$\n9.2 shall keep the crane oiled",
        'Signed and sealed this 16¢" day of May, 2023.',
        "INDIA NON JUDICIAL STAMP PAPER Rs. 100\nTHIS DEED is made at Pune.",
        "WATER TREATY SERIES\nSTATIONERY OFFICE\n£3.10 net\nCmnd. 7711",
        "The orchard is the East Half of Lot Number 6 in the Second Concession.",
        "Unit Price [EUR]\tQuantity\nRope\t\nSail\t",
    ],
)
def test_what_is_no_amount(text: str) -> None:
    assert read(text) == []


@pytest.mark.parametrize(
    ("text", "formula"),
    [
        ("The rent is $3O0 a month.", "USD 300 per month"),
        ("Interest at the rate of l4 (fourteen) percent is due.", "14%"),
        ("The bridge costs Rs. 310.51acs.", "INR 31,050,000"),
        ("The levy is R0.4105 (forty one point zero five cents) per litre.", "ZAR 0.4105"),
        ("Prices are in euro. A postcard costs 15 cents.", "EUR 0.15"),
        ("The fee is forty cents, paid in Kenya shillings.", "KES 0.40"),
        ("Fares are in dollars and euro. A stamp costs 15 cents.", "USD 0.15"),
    ],
)
def test_damaged_figures_and_cents(text: str, formula: str) -> None:
    assert formula in formulas(text)


def test_a_repair_keeps_every_position_and_is_reported() -> None:
    text = "The rent is $3O0 a month."
    mended, places = repaired(text)
    assert mended == "The rent is $300 a month."
    assert len(places) == 1
    assert "letter_read_as_digit" in analyse(text).mentions[0].issues


@pytest.mark.parametrize(
    ("text", "formula"),
    [
        (
            "Interest is 4 per cent. above the base rate of Quay Bank.",
            "[base rate of Quay Bank] + 4%",
        ),
        ("Interest is 2% higher than the Prime Rate.", "[Prime Rate] + 2%"),
        ("Interest is 2% per cent over the bank's base rate.", "[bank's base rate] + 2%"),
        ("The bonus is one times the Pilot's Base Salary.", "1x × [Pilot's Base Salary]"),
        (
            "The pension is 3% x his Service (up to 20 years) x his or her Average Pay.",
            "3% × [Service] × [Average Pay]",
        ),
        (
            "The Skipper shall repay the cost of keeping the boat at the Yard plus 10%.",
            "[cost of keeping the boat] + 10%",
        ),
        (
            "Pay 5% of the Monthly Sales together with an amount equal to the Safety Fee.",
            "5% × [Monthly Sales] + [Safety Fee]",
        ),
        ("Invoice one half of the repair cost no later than 30 June.", "50% × [repair cost]"),
        ("2.\tHire: 4% of Basic Fee\n3.\tPosters: free", "4% × [Basic Fee]"),
    ],
)
def test_formulas(text: str, formula: str) -> None:
    assert formula in formulas(text)


def test_formulas_stay_inside_a_cell() -> None:
    text = "Punctuality\tBonus\n98% or more\t+0.6%\nLess than 98% but at least 96%\t+0.3%"
    assert not [f for f in formulas(text) if "+" in f]


def test_a_formula_says_what_it_left_out() -> None:
    (term,) = analyse("The pension is 3% of the Average Pay minus (A + B + C).").terms
    assert "part_not_read" in term.term.issues


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("The Trainer shall bear a maximum total cost (meals and travel) of $640.", "cap"),
        ("The Carrier may limit its liability to $350 per crate.", "cap"),
        ("Cap on travel costs, for each trip, by train or by boat: $640.", "cap"),
        ("The upper limit of the grant for each village, whatever its size, is $64,000.", "cap"),
        ("Item\tMaximum allocated amount\nCrates\t$64,000", "cap"),
        ("Guided walk (minimum 5 persons): $17 per person", "term"),
        ("For families with a minimum of two children: $70 per child", "term"),
        ("The deposit defined above $80 is due.", "term"),
        ("Rating\tFee\nB or higher (but lower than A)\t0.7%", "term"),
        ("Every member hands over 4% of the season's catch money.", "term"),
    ],
)
def test_limits(text: str, want: str) -> None:
    (found,) = read(text)
    assert found.split()[0] == want


@pytest.mark.parametrize(
    "text",
    [
        "Any Sailor assessed at less than 35% disability shall receive full compensation.",
        "The price list applies to grain with a moisture content of 13%.",
        "Working time is reduced by 20%, paid in full.",
        "The Price A applies to 25% of Contract Crates.",
        "Present values use a discount rate of 6 per cent, and interest is ignored.",
        "Service\tAvailability\nPayment portal\t98%",
        "Award criteria\nPrice\t45%\nTotal\t100%",
        "Price\tCost schedule\t40%\nTotal score\t100%",
        "The fee starts once 70% of the crew members have voted.",
    ],
)
def test_percentages_nobody_pays(text: str) -> None:
    found = [e for e in extract(text, locale="en") if e.kind.startswith(("payment", "measure"))]
    assert found
    assert {e.kind for e in found} == {"measure.term"}


@pytest.mark.parametrize(
    "text",
    [
        "One quarter of the sum is payable when the roof is on.",
        "The Publisher remits 7% of all receipts from translations.",
        "The balance falls due in four parts of 25% each.",
        "Order stage\t25% of Order Value",
        "Share\tIncentive\nHigh\t0.4%",
    ],
)
def test_percentages_somebody_pays(text: str) -> None:
    assert {line.split()[0] for line in read(text)} == {"term"}


@pytest.mark.parametrize(
    "text",
    [
        "Families whose yearly income does not exceed $41,000 receive free meals.",
        "Cheques up to $15,000 require the signature of the Treasurer.",
        "Portfolio value\tManagement fee\nUp to $80 million\t1.2%",
        "Order value\tShipping fee\nOver $70\tfree",
    ],
)
def test_who_a_rule_is_for_is_no_limit(text: str) -> None:
    term = analyse(text).terms[0]
    assert term.is_trigger
    assert read(text)[0].startswith("term other")


@pytest.mark.parametrize(
    ("text", "purpose"),
    [
        ("The Mooring Fee shall escalate at 3% per annum.", "adjustment"),
        ("The School shall refund 70% of the Tuition Fee.", "refund"),
        ("The Seller shall hand over a bank guarantee for 10% of the Contract Price.", "security"),
        ("Customer receives a credit of ten percent of the Subscription Fee.", "discount"),
        ("Sales tax at 7% of the Purchase Price is payable.", "tax"),
        ("The Contractor shall pay damages of $7,000 for late work.", "damages"),
        (
            "Lodging expenses are repaid. A guide who leads a walk receives $150.",
            "compensation",
        ),
        ("Phase\tProject Cost\tDeposit\nPier\t$90,000\t$3,000", "expense"),
        ("The deposit is kept until checkout. Final cleaning: $90.", "fee"),
        ("The Company recorded net income of $2 per share.", "price"),
    ],
)
def test_purposes(text: str, purpose: str) -> None:
    assert analyse(text).terms[0].term.purpose == purpose


def test_a_condition_with_its_limit_in_brackets() -> None:
    text = (
        "If the real cost is 40% (or below) of the agreed payment, only the real cost is payable."
    )
    assert read(text)[0].startswith("measure.term")
    term = analyse(text).terms[0]
    assert (term.is_trigger, term.term.bound) == (True, "at_most")


def test_what_a_threshold_is_an_amount_of() -> None:
    text = (
        "If the first $30,000 of costs includes less than $4,000 in Counsel's fees, tell the Board."
    )
    assert analyse(text).terms[-1].term.purpose == "fee"
