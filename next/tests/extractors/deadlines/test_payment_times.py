"""When money is paid, and wordings that failed on whole contracts from the public web."""

import pytest

import lexnext


def _only(text: str, kind: str) -> list[tuple[str, dict[str, object]]]:
    found = lexnext.extract(text, locale="en-GB", kinds={kind}).extractions
    return [(item.text, dict(item.attributes)) for item in found]


@pytest.mark.parametrize(
    ("text", "role"),
    [
        ("The Customer shall pay each invoice within 30 days of receipt.", "payment"),
        ("Within 30 days after the Closing, Buyer shall pay the balance.", "payment"),
        ("Payment shall be made within 30 days of the invoice.", "payment"),
        (
            "Within 3 days of the date said notice is delivered to X, X shall have received "
            "payment of the price.",
            "payment",
        ),
        (
            "The price is payable on the last working day of the calendar month following the "
            "month of delivery.",
            "payment",
        ),
        ("It is effected, if by pre-paid mail, on the second day after posting.", "performance"),
        (
            "The rent shall be payable (by such method as may be notified from time to time) on "
            "the last working day of the month following delivery.",
            "payment",
        ),
        (
            "Holder shall deliver the notice; and, within 3 Trading Days (as defined below) of "
            "the date said notice is delivered to X, X shall have received payment of the price.",
            "payment",
        ),
        ("The bonus shall not be paid until eight days after the release is signed.", "payment"),
        ("He remains employed for 90 days after his notice of resignation.", "notice"),
        ("Payment terms: 30 days from the invoice.", "payment"),
        ("Supplier shall deliver a report and pay the royalty within 30 days of it.", "payment"),
        ("King shall reimburse Depomed within 30 days after receipt of an invoice.", "payment"),
        ("Implementation Fees: Net 30 days from date of the invoice.", "payment"),
        ("The report is due no later than 30 days following each quarter.", "performance"),
        ("The Payer shall send proof of such payment within 30 days of it.", "performance"),
        ("Notice is deemed served on the second working day after posting.", "performance"),
        ("Following payment, you must return the signed copy within 14 days of it.", "performance"),
        ("The Landlord must lodge the deposit within 30 days of payment.", "performance"),
    ],
)
def test_what_a_deadline_is_for(text: str, role: str) -> None:
    (item,) = lexnext.extract(text, locale="en-GB", kinds={"deadline"}).extractions
    assert getattr(item.value, "role", None) == role


@pytest.mark.parametrize(
    ("text", "kind", "words"),
    [
        ("The rent is payable quarterly in advance.", "recurrence", "quarterly"),
        ("Fees are payable monthly in arrears.", "recurrence", "monthly"),
        ("He shall pay rent on the usual quarter days.", "recurrence", "the usual quarter days"),
        ("SALARY SHALL BE PAYABLE MONTHLY IN ARREARS.", "recurrence", "MONTHLY"),
        (
            "At the Closing, Buyer shall deliver the Purchase Price.",
            "period.event",
            "At the Closing",
        ),
        ("Upon the Vesting Date, the units are settled.", "period.event", "Upon the Vesting Date"),
        ("It then occurs. At the Closing, X shall pay.", "period.event", "At the Closing"),
        ("The price shall be paid at the Closing.", "period.event", "at the Closing"),
    ],
)
def test_a_time_with_no_amount_can_be_a_payment_time(text: str, kind: str, words: str) -> None:
    assert _only(text, kind) == [(words, {"role": "payment"})]


@pytest.mark.parametrize(
    "text",
    [
        "The Supplier shall submit monthly reports.",
        "The parties shall meet quarterly.",
        "He pays the annual fee.",
    ],
)
def test_other_recurrences_are_no_payment_time(text: str) -> None:
    assert _only(text, "recurrence")[0][1] == {}


def test_a_choice_of_amounts_has_no_single_value() -> None:
    text = "The Customer shall pay within [30] [60] OR [90] days after invoice."
    (item,) = lexnext.extract(text, locale="en-GB", kinds={"duration"}).extractions
    assert item.text == "[30] [60] OR [90] days"
    assert item.value is None
    assert dict(item.attributes) == {"unit": "day", "choices": "30, 60, 90"}


@pytest.mark.parametrize("mark", ["\u2076", "6", ""])
def test_a_footnote_mark_is_no_digit(mark: str) -> None:
    text = f"The term is [five (5)]{mark} years."
    (item,) = lexnext.extract(text, locale="en-GB", kinds={"duration"}).extractions
    assert str(getattr(item.value, "count", None)) == "5"


@pytest.mark.parametrize(
    "text",
    [
        "Train within the first month of your employment.",
        "Train within the first 6 months of your employment.",
    ],
)
def test_within_the_first_months(text: str) -> None:
    (item,) = lexnext.extract(text, locale="en-GB", kinds={"deadline"}).extractions
    assert item.text.endswith("of your employment")


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("SUPPLY AGREEMENT 23/04/12\nbetween A and B", "23/04/12"),
        ("SUPPLY AGREEMENT 4.5.20\nbetween A and B", "4.5.20"),
        ("It is true. EXECUTED\nthis 29th day of August, 2019, at X.", "29th day of August, 2019"),
        ("The parties agree.\nExecuted this 29th day of August, 2019", "29th day of August, 2019"),
        ("RELEASE\nThis Release and Waiver (this “Release”), dated May 2, 2025, is", "May 2, 2025"),
        (
            "x " * 1600 + "\nThis agreement dated the 2nd day of July, 2003 has been",
            "2nd day of July, 2003",
        ),
    ],
)
def test_the_contracts_own_date(text: str, words: str) -> None:
    assert _only(text, "date.agreement") == [(words, {})]


def test_a_clause_number_is_no_date() -> None:
    assert not _only("See clause 4.5.20 and section 4.5.21.", "date")


def test_the_heading_of_every_page_gives_the_date() -> None:
    page = "Text of the page.\n\nSUPPLY AGREEMENT 23/04/12\n\n"
    assert len(_only("x " * 1200 + "\n" + page * 4, "date.agreement")) == 1


def test_the_date_of_a_deed_that_changes_it_is_another_date() -> None:
    text = (
        "This Agreement, as varied by a Deed of Variation dated 24 March 2015 and a Deed of "
        "Variation dated 14 August 2015, applies."
    )
    assert not _only(text, "date.agreement")


def test_a_footnote_mark_after_a_space() -> None:
    text = "Keep it for [five (5)] 56 years from the date of receipt."
    (item,) = lexnext.extract(text, locale="en-GB", kinds={"duration"}).extractions
    assert str(getattr(item.value, "count", None)) == "5"


@pytest.mark.parametrize(
    ("text", "kind", "words"),
    [
        (
            "This Agreement entered into force on 12 March 2006.\n\n"
            "DONE at London this 24th day of September 2004.",
            "date.agreement",
            "24th day of September 2004",
        ),
        ("The Contract will commence on 1 May 2024.", "date.effective", "1 May 2024"),
        ("Dated 2 May 2024\nThis Agreement starts on 1 June 2024.", "date.agreement", "2 May 2024"),
    ],
)
def test_signing_entry_into_force_and_start(text: str, kind: str, words: str) -> None:
    assert _only(text, kind) == [(words, {})]


@pytest.mark.parametrize(
    "text",
    [
        "CALL-OFF ORDER\nMaster Agreement dated 3 May 2014\n",
        "Dear Sir\nWe refer to our offer letter dated 3 May 2014.",
        "AMENDMENT\n(a) Lease: Agreement of Lease, dated May 3, 2014, between A and B.",
        "RECITALS\nA. By Agreement of Lease, dated as of May 3, 2014, A let the house to B.",
    ],
)
def test_dates_of_other_documents(text: str) -> None:
    assert not _only(text, "date.agreement")


@pytest.mark.parametrize(
    ("text", "role"),
    [
        ("The amount is stated in the annual funding agreement.", "name"),
        ("The Reseller will provide a rolling weekly forecast of demand.", "name"),
        ("The Tenant shall make annual payments of $500.", None),
        ("The Supplier shall send a monthly progress report.", None),
        ("The rent is payable monthly.", "payment"),
        ("The rent is payable monthly in advance.", "payment"),
    ],
)
def test_words_that_only_describe(text: str, role: str | None) -> None:
    found = lexnext.extract(text, extractors=["deadlines.time"], locale="en").extractions
    assert [dict(e.attributes).get("role") for e in found if e.kind == "recurrence"] == [role]


@pytest.mark.parametrize(
    "text",
    [
        "This Agreement is made and entered into as May 5, 2014 by and between A and B.",
        "AGREEMENT effective as of May 5, 2014 between A Company and B.",
        'This Addendum to Supply Agreement (this "Addendum"), dated as of May 5, 2014, is by A.',
    ],
)
def test_a_date_it_gives_itself(text: str) -> None:
    assert _only(text, "date.agreement") == [("May 5, 2014", {"effective": True})]


def test_a_date_above_the_word_date_beside_a_signature() -> None:
    text = "/s/ A. Able     By: /s/ B. Birch\n\n8/20/14    8/20/14\nDate       Date\n"
    assert _only(text, "date.agreement") == [("8/20/14", {"signed": True})]
