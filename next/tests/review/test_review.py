# SPDX-License-Identifier: MIT
# ruff: noqa: RUF001
"""Every check on invented wording: once where it must speak, and where it must keep quiet."""

import json
import time

import pytest

from lexnext import extract
from lexnext.review import CHECKS, GROUPS, NEEDS, review, to_markdown
from lexnext.review.__main__ import main
from lexnext.review.conflicts import read_words

HEAD = (
    "SUPPLY AGREEMENT\n\n"
    'This Supply Agreement (the "Agreement") is made on 3 March 2025 between Alder Mills Limited '
    '(the "Supplier") and Birch Stores Limited (the "Buyer").\n\n'
)


def found(clause, check):
    """Review a contract that has only this clause. Return what one check says."""
    result = review(f"{HEAD}1. {clause}\n")
    for point in result:
        for quote in point.quotes:
            assert quote.text
    return result.of(check)


SPEAKS = [
    ("words_and_figures", "The Buyer shall pay within sixty (30) days of the invoice."),
    (
        "words_and_figures",
        "The Buyer shall pay two hundred thousand dollars ($250,000) on signing.",
    ),
    (
        "governing_law_conflict",
        "This Agreement is governed by the laws of England.\n\n"
        "2. This Agreement shall be construed under the laws of Ireland.",
    ),
    (
        "term_dates",
        "This Agreement runs for a period of three years from 1 January 2020 to 31 December 2021.",
    ),
    ("limit_one_sided", "In no event shall the Supplier’s total liability exceed $10,000."),
    (
        "limit_one_sided",
        "The Supplier shall not be liable for any indirect or consequential damages.",
    ),
    ("limit_one_sided", "The Supplier’s liability for indirect loss is excluded."),
    (
        "limit_one_sided",
        "The Buyer waives any right to recover consequential damages from the Supplier.",
    ),
    (
        "limit_one_sided",
        "Except for liability under clause 9, in no event shall the Supplier’s liability exceed "
        "the price.",
    ),
    (
        "unlimited_liability",
        "The Buyer’s liability for unpaid duties under this Agreement shall be unlimited.",
    ),
    (
        "indemnity_one_sided",
        "The Buyer shall indemnify the Supplier against all claims by its customers.",
    ),
    (
        "indemnity_own_fault",
        "The Buyer shall indemnify the Supplier against every claim, even if caused by the sole "
        "negligence of the Supplier.",
    ),
    ("late_interest", "Late payments bear interest at 2% per month until paid."),
    (
        "renewal",
        "This Agreement shall automatically renew for successive periods of two years unless "
        "either party gives notice at least 90 days before the end of the current term.",
    ),
    (
        "termination_one_sided",
        "The Supplier may terminate this Agreement for convenience on 30 days’ notice.",
    ),
    (
        "silence",
        "If the Buyer does not object within five days, the goods shall be deemed accepted.",
    ),
    (
        "claims_cut_off",
        "No action arising out of this Agreement may be brought more than one year after the "
        "cause of action accrued.",
    ),
    (
        "ban_after_end",
        "The Buyer shall not compete with the Supplier for two years after the termination of "
        "this Agreement.",
    ),
    ("change_alone", "The Supplier may change its prices at any time on ten days’ notice."),
    (
        "transfer_one_sided",
        "The Supplier may assign this Agreement without the consent of the Buyer. The Buyer may "
        "not assign this Agreement.",
    ),
    (
        "transfer_one_sided",
        "The Buyer may not assign this Agreement without the Supplier’s written consent.",
    ),
    (
        "sole_remedy",
        "Repair of the goods is the Buyer’s sole and exclusive remedy for a breach of warranty.",
    ),
    (
        "termination_one_sided",
        "The Supplier may terminate this Agreement on ninety (90) days’ prior written notice.\n\n"
        "2. This Agreement may be terminated by either party at any time for material breach.",
    ),
    (
        "missing_attachment",
        "Exhibit A sets out the goods, and the prices are in the form attached as Exhibit A.",
    ),
    ("blanks", "The Buyer shall order at least ________ units in every calendar year."),
    ("missing_attachment", "The goods are described in Schedule 4, which is attached hereto."),
]


@pytest.mark.parametrize(("check", "clause"), SPEAKS)
def test_speaks(check, clause):
    points = found(clause, check)
    assert len(points) == 1, points
    assert points[0].check == check
    assert points[0].group in GROUPS
    assert points[0].quotes


KEEPS_QUIET = [
    ("words_and_figures", "The Buyer shall pay within sixty (60) days of the invoice."),
    ("words_and_figures", "The fee is one half of one percent (0.5%) of the price."),
    (
        "governing_law_conflict",
        "This Agreement is governed by the laws of England and Wales.\n\n"
        "2. This Agreement shall be construed under English law.",
    ),
    (
        "term_dates",
        "This Agreement runs for a period of two years from 1 January 2020 to 31 December 2021.",
    ),
    ("limit_one_sided", "In no event shall either party’s total liability exceed $10,000."),
    (
        "limit_one_sided",
        "Neither the Supplier nor the Buyer shall be liable for any indirect damages.",
    ),
    (
        "limit_one_sided",
        "The Supplier shall not be liable for indirect damages. The Buyer shall not be liable "
        "for indirect damages.",
    ),
    (
        "limit_one_sided",
        "The Supplier shall take out insurance with a limit of liability of not more than $5,000.",
    ),
    (
        "limit_one_sided",
        "The Supplier shall not be liable for indirect damages. Neither party shall be entitled "
        "to recover punitive damages from the other.",
    ),
    ("unlimited_liability", "Nothing limits liability for death or personal injury."),
    ("indemnity_one_sided", "Each party shall indemnify the other against third-party claims."),
    (
        "indemnity_one_sided",
        "The Buyer shall indemnify the Supplier against all claims. The Supplier shall indemnify "
        "the Buyer against all claims.",
    ),
    ("late_interest", "Late payments bear interest at 4% per annum until paid."),
    ("late_interest", "Late payments, on page 26 of 80 percent per month, bear interest."),
    ("renewal", "This Agreement shall not renew automatically."),
    ("renewal", "The Supplier shall automatically renew its insurance policy every year."),
    ("termination_one_sided", "Either party may terminate this Agreement for convenience."),
    (
        "termination_one_sided",
        "The Supplier or the Buyer may terminate this Agreement for any reason.",
    ),
    (
        "termination_one_sided",
        "The Supplier may terminate this Agreement at any time if the Buyer fails to pay.",
    ),
    (
        "termination_one_sided",
        "The Supplier may terminate this Agreement on ninety days’ notice. The Buyer may "
        "terminate this Agreement on thirty days’ notice.",
    ),
    (
        "termination_one_sided",
        "This Agreement may be terminated by either the Supplier or the Buyer on ninety days’ "
        "notice.",
    ),
    (
        "termination_one_sided",
        "The Supplier may terminate this Agreement on ninety days’ notice if the goods are lost.",
    ),
    (
        "transfer_one_sided",
        "The Buyer may not assign this Agreement. The Supplier may assign its rights under this "
        "Agreement only with the consent of the Buyer.",
    ),
    ("transfer_one_sided", "This Agreement may not be assigned without written consent."),
    (
        "sole_remedy",
        "The right to end this Agreement is not the Buyer’s sole remedy for a breach of it.",
    ),
    (
        "termination_one_sided",
        "Your employment with the Supplier is at will, and the Supplier may terminate your "
        "employment at any time.",
    ),
    (
        "termination_one_sided",
        "Nothing in this Agreement limits the right of the Supplier to terminate the employment "
        "of any person at any time.",
    ),
    (
        "limit_one_sided",
        "The Supplier will not permit the aggregate amount of liabilities of the Supplier for "
        "taxes to exceed £9,000.",
    ),
    (
        "governing_law_conflict",
        "This Agreement is governed by the laws of the State of Ohio.\n\n2. If the Buyer is in "
        "Iowa, the following additional provisions will apply.\n\n3. This Agreement is governed "
        "by the laws of the State of Iowa.",
    ),
    ("blanks", "Check one of these before the Buyer signs this order: [ ] by post [ ] by courier"),
    ("missing_attachment", "The Supplier shall send each member the Schedule K-1 for the year."),
    ("duplicate_number", "Goods.\n\n7. A. Duties of the Supplier\n\n7. B. Duties of the Buyer"),
    ("silence", "The goods shall be deemed accepted when the Buyer signs the delivery note."),
    (
        "ban_after_end",
        "The Buyer shall not compete with the Supplier during the term of this Agreement.",
    ),
    ("change_alone", "The Supplier may change its prices at any time with the Buyer’s consent."),
    ("change_alone", "The Supplier may not change its prices at any time."),
    ("transfer_one_sided", "Neither party may assign this Agreement without consent."),
    ("blanks", "The Buyer shall order at least ____30____ units in every calendar year."),
    ("blanks", "Do you want deliveries on public holidays as well? [ ] Yes [ ] No"),
    (
        "missing_attachment",
        "The goods are described in Schedule 4, which is attached.\n\n"
        "SCHEDULE 4\n\nThe goods are oats and barley.",
    ),
]


@pytest.mark.parametrize(("check", "clause"), KEEPS_QUIET)
def test_keeps_quiet(check, clause):
    assert found(clause, check) == ()


@pytest.mark.parametrize(
    ("clause", "check", "title"),
    [
        (SPEAKS[0][1], "words_and_figures", "The words say sixty, the figures say 30."),
        (
            "Late payments bear interest at 1 1/2% per month.",
            "late_interest",
            "Late payment costs 1.5% a month, which is 18% a year.",
        ),
        (
            "This Agreement shall automatically renew for one (1) year periods unless either "
            "party gives notice at least six (6) months before the end of the term.",
            "renewal",
            "Renews by itself for 1 year at a time unless someone gives notice 6 months before "
            "the end.",
        ),
        (
            "The Supplier may terminate this Agreement without cause on one year’s notice.",
            "termination_one_sided",
            "Only Supplier can end the contract without a reason on 1 year’s notice.",
        ),
        (
            "Each party agrees that it shall not solicit the other’s staff for one year after "
            "the termination of this Agreement.",
            "ban_after_end",
            "Each side may not take on or approach certain people for 1 year after the end.",
        ),
    ],
)
def test_titles(clause, check, title):
    assert [p.title for p in found(clause, check)] == [title]


def test_one_sided_points_name_the_party_they_favour():
    (point,) = found(
        "The Supplier may terminate this Agreement for convenience.", "termination_one_sided"
    )
    assert point.party == "Supplier"


def test_an_award_of_shares_is_not_missing_trade_terms():
    text = "RESTRICTED STOCK AWARD AGREEMENT\n\n" + "1. The Company grants units.\n\n" * 400
    found_here = review(text)
    assert found_here.kind == "award of shares"
    assert not found_here.of("missing_clause")


@pytest.mark.parametrize(
    ("stop", "title"),
    [
        (
            "gives notice of non-renewal at least 90 days before the end of the current term",
            "Renews by itself for 1 year at a time unless someone gives notice 90 days before "
            "the end.",
        ),
        ("gives notice", "Renews by itself for 1 year at a time."),
    ],
)
def test_the_length_of_a_renewal_is_not_its_notice(stop, title):
    (point,) = found(
        "This Agreement renews automatically for successive periods of one year unless either "
        f"party {stop}.",
        "renewal",
    )
    assert point.title == title


def test_interest_that_stops_at_the_legal_rate_says_so():
    clause = "Late payments bear interest at the lower of 2% per month and the maximum legal rate."
    (point,) = found(clause, "late_interest")
    assert "no further than the law allows" in point.why
    (point,) = found("Late payments bear interest at 2% per month.", "late_interest")
    assert "law in some places" in point.why


def test_the_sort_of_contract_has_the_right_article():
    text = "EMPLOYMENT AGREEMENT\n\n" + "1. The Employee shall work with care.\n\n" * 300
    points = review(text).of("missing_clause")
    assert points
    assert all(p.why.startswith("An employment contract") for p in points)


def test_a_filing_label_does_not_make_the_contract_an_attachment():
    text = f"Exhibit 10.22\n\n{HEAD}1. The Supplier may terminate this Agreement at will.\n"
    assert review(text).of("termination_one_sided")


def test_the_notice_named_is_the_notice_of_ending():
    (point,) = found(
        "This Agreement lasts one year, but the Supplier may terminate this Agreement for any "
        "reason on thirty (30) days’ notice.",
        "termination_one_sided",
    )
    assert "30 days’ notice" in point.title


def test_doubtful_points_stand_apart():
    text = (
        f"{HEAD}1. Any dispute under this Agreement shall be settled by arbitration in Leeds.\n\n"
        "2. The courts of England have exclusive jurisdiction over this Agreement.\n"
    )
    result = review(text)
    assert [p.check for p in result.doubtful] == ["courts_and_arbitration"]
    assert not [p for p in result.points if p.check == "courts_and_arbitration"]


FILLER = "The Supplier shall deliver the goods to the Buyer’s warehouse on every working day. "
LONG = HEAD + "".join(f"{n}. {FILLER * 4}\n\n" for n in range(1, 25))


def test_missing_clauses_only_in_a_contract_that_should_have_them():
    result = review(LONG)
    assert result.kind == "commercial contract"
    titles = {p.title for p in result.of("missing_clause")}
    assert "No governing law was found." in titles
    assert "No limit on liability was found." in titles
    complete = review(LONG + "25. This Agreement is governed by the laws of England.\n")
    assert "No governing law was found." not in {p.title for p in complete}


EMPLOYED = (
    "EMPLOYMENT AGREEMENT\n\n"
    'This Agreement is made on 3 March 2025 between Alder Mills Limited (the "Company") and '
    'Robin Vale (the "Executive").\n\n'
    "1. The Company may terminate the Executive’s employment at any time without cause.\n\n"
)


@pytest.mark.parametrize(
    "leaving",
    [
        "The Executive may resign on 90 days’ notice.",
        "The Executive may end this Agreement without Good Reason on 90 days’ notice.",
        "On a voluntary resignation no bonus is due.",
    ],
)
def test_an_employee_who_may_resign_can_leave_too(leaving):
    assert review(EMPLOYED).of("termination_one_sided")
    assert not review(f"{EMPLOYED}2. {leaving}\n").of("termination_one_sided")


@pytest.mark.parametrize(
    "clause",
    [
        "Both you and the Supplier may terminate this Agreement at any time for any reason.",
        "The Supplier may terminate this Agreement at any time, with “Cause”.",
        "This Agreement gives no right to continued employment, nor does it limit the right of "
        "the Supplier to terminate the employment of the Buyer at any time.",
    ],
)
def test_not_a_right_that_only_one_side_has(clause):
    assert not found(clause, "termination_one_sided")


@pytest.mark.parametrize(
    "clause",
    [
        "The Buyer may meet its withholding liability with goods having a value equal to such "
        "withholding liability, and its liability shall be limited to that amount.",
        "The Supplier shall not be liable for the Buyer’s delivery costs that exceed $5,000.",
    ],
)
def test_a_tax_or_a_share_of_costs_is_no_limit_on_liability(clause):
    assert not found(clause, "limit_one_sided")


def test_an_attachment_of_another_document_is_not_missing():
    assert found("Notice is given in the form attached as Exhibit A.", "missing_attachment")
    clause = "Notice is given in the form attached as Exhibit A to the Debenture."
    assert not found(clause, "missing_attachment")


def test_running_text_is_not_a_title():
    filler = "The holder keeps the shares in good order. " * 200
    running = "service conditions and the other terms set forth in this Award\nAgreement apply.\n"
    assert not review(f"Dear Robin\n\n{running}{filler}").of("missing_clause")
    form = "Form of Nonstatutory Stock Option\n\nThe holder may purchase on these terms\n"
    assert not review(form + filler).of("missing_clause")
    assert review(f"SERVICES AGREEMENT\n\n{filler}").of("missing_clause")


@pytest.mark.parametrize(
    ("check", "clause", "title"),
    [
        (
            "exclusivity",
            "The Buyer shall not purchase flour from any source other than the Supplier.",
            "Buyer must buy from one source only.",
        ),
        (
            "exclusivity",
            "The Supplier agrees not to grant the right to sell the Goods to anyone other than "
            "the Buyer.",
            "Supplier may not deal with others on this subject.",
        ),
        (
            "exclusivity",
            "The Supplier hereby appoints the Buyer as its exclusive distributor of the Goods.",
            "Buyer gets an exclusive right.",
        ),
        (
            "competing",
            "During the term, the Buyer shall not sell any product that competes with the Goods.",
            "Buyer must accept limits on competing or working with competitors.",
        ),
        (
            "audit_unlimited",
            "The Supplier may inspect the books and records of the Buyer.",
            "Supplier may inspect records, and no notice or limit was found.",
        ),
        (
            "insurance",
            "The Supplier shall maintain general liability insurance and product liability "
            "insurance of $1,000,000.",
            "Supplier must hold insurance (general liability, product liability).",
        ),
        (
            "work_ownership",
            "All inventions made by the Supplier under this Agreement shall be the sole property "
            "of the Buyer.",
            "What Supplier makes under this contract belongs to Buyer.",
        ),
        (
            "work_ownership",
            "The Supplier agrees that all Work Product shall be the sole property of the Buyer.",
            "New work under this contract belongs to Buyer.",
        ),
    ],
)
def test_what_a_side_ties_itself_to(check, clause, title):
    (point,) = found(clause, check)
    assert (point.title, point.sure) == (title, True)


@pytest.mark.parametrize(
    ("check", "clause"),
    [
        (
            "exclusivity",
            "The Buyer shall not make any contract with any other person that is inconsistent "
            "with this Agreement.",
        ),
        (
            "exclusivity",
            "The Supplier shall have the exclusive right to defend and settle any claim.",
        ),
        ("exclusivity", "The Supplier grants the Buyer a non-exclusive licence to sell the Goods."),
        (
            "competing",
            "The Supplier agrees to sell the Goods, including but not limited to flour, and to "
            "provide competitive and timely delivery.",
        ),
        (
            "audit_unlimited",
            "The Supplier may inspect the books and records of the Buyer on ten days’ notice.",
        ),
        (
            "audit_unlimited",
            "The Supplier may inspect the books and records of the Buyer. Such inspections may "
            "take place no more than once a year.",
        ),
        (
            "insurance",
            "Each party shall maintain general liability insurance of $1,000,000.",
        ),
        (
            "work_ownership",
            "All inventions made by the Supplier shall be the sole property of the Supplier.",
        ),
        (
            "work_ownership",
            "The Supplier hereby assigns to the Buyer all inventions based on the Buyer’s designs, "
            "and the Buyer hereby assigns to the Supplier all inventions based on the Supplier’s "
            "designs.",
        ),
    ],
)
def test_ties_that_are_not_worth_a_point(check, clause):
    assert not found(clause, check)


def test_a_sale_to_any_third_party_is_only_perhaps_exclusive():
    clause = "The Buyer shall not offer or distribute the Goods to any third party."
    assert all(not point.sure for point in found(clause, "exclusivity"))


def test_a_result_without_the_newer_facts_still_works():
    kinds = {k for k in NEEDS if not k.startswith("contract.")}
    text = f"{HEAD}1. The Buyer shall not purchase flour from any source other than the Supplier.\n"
    assert not review(extract(text, locale="en", kinds=kinds)).of("exclusivity")


@pytest.mark.parametrize(
    ("check", "clause"),
    [
        (
            "termination_one_sided",
            "The Buyer may terminate this Agreement at any time on the basis that the estimate is "
            "too high.",
        ),
        (
            "termination_one_sided",
            "The Buyer may terminate this Agreement at any time on 30 days’ notice.\n\n2. The "
            "Supplier shall give the Buyer written notice of the termination 60 days before.",
        ),
        (
            "limit_one_sided",
            "The Buyer shall not be liable to pay any sum which exceeds the approved budget.",
        ),
        (
            "indemnity_own_fault",
            "The Buyer releases every claim, with any right to be indemnified, even if caused by "
            "the negligence of any Released Person.",
        ),
        (
            "missing_attachment",
            "The Supplier shall follow Annexes 4.1 and 4.2 of Handling Public Stock (as amended).",
        ),
        ("blank_reference", "The forms are below.\n\nAppendix ___: Form of Order"),
        ("blanks", "The rules say “a record of any order, invoice [ ], or other paper” of sale."),
        (
            "work_ownership",
            "The Buyer shall not own any inventions created by the Supplier under this Agreement.",
        ),
        (
            "insurance",
            "The Buyer will provide the Supplier with coverage under its general liability "
            "insurance.",
        ),
    ],
)
def test_faults_seen_in_the_fourth_run(check, clause):
    assert not [p for p in found(clause, check) if p.sure]


def test_a_renewal_that_happens_once():
    text = "This Agreement shall automatically renew for an additional period of two (2) years."
    (point,) = found(text, "renewal")
    assert point.title == "Renews by itself once, for 2 years."


def test_two_lengths_in_one_sentence_leave_the_time_open():
    (point,) = found(
        "If the Buyer does not reply within ten (10) days of the first copy, or within five "
        "(5) days of a second copy, the Buyer shall be deemed to have accepted the goods.",
        "silence",
    )
    assert point.title == "Missing a deadline counts as acceptance."


def test_the_same_rate_twice_is_one_point():
    clause = "Any overdue sum bears interest at the rate of 20% per annum."
    assert len(found(f"{clause}\n\n2. {clause}", "late_interest")) == 1


def test_the_sale_of_a_company_and_a_job_are_no_trade_contracts():
    sale = HEAD.replace("SUPPLY AGREEMENT", "MEMBERSHIP INTEREST PURCHASE AGREEMENT")
    assert review(sale).kind == "sale of a company or assets"
    job = HEAD.replace("SUPPLY AGREEMENT", "SERVICE AGREEMENT").replace("Supplier", "Executive")
    assert review(job).kind == "employment contract"


def test_says_what_was_not_checked():
    short = review(HEAD + "1. The Supplier shall deliver.\n")
    assert not short.of("missing_clause")
    assert any("too short" in note for note in short.not_checked)
    amended = LONG.replace("SUPPLY AGREEMENT", "FIRST AMENDMENT TO SUPPLY AGREEMENT", 1)
    assert review(amended).kind == "amendment"
    assert not review(amended).of("missing_clause")


ALL = HEAD + "".join(f"{n}. {clause}\n\n" for n, (_, clause) in enumerate(SPEAKS, start=1))


def test_quotes_are_the_words_of_the_contract():
    points = list(review("\U0001f33e " + ALL))
    assert len(points) > 8
    for point in points:
        for quote in point.quotes:
            assert ("\U0001f33e " + ALL)[quote.start : quote.end] == quote.text


def test_the_same_from_text_and_result_and_every_time():
    first = review(ALL)
    assert review(ALL) == first
    assert review(extract(ALL, locale="en")) == first
    assert review(extract(ALL, locale="en", kinds=NEEDS)) == first
    weights = [p.weight for p in first.points]
    assert weights == sorted(weights, reverse=True)


def test_every_check_is_listed_and_can_be_skipped():
    seen = {p.check for p in review(ALL)}
    assert seen <= CHECKS.keys()
    assert not list(review(ALL, skip=seen))
    with pytest.raises(ValueError, match="no such check: nonsense"):
        review(ALL, skip=["nonsense"])


def test_empty_and_strange_text():
    for text in ("", " \n", "(", "Schedule", "\x00 [ ] ____"):
        assert not review(text).points


def test_text_cut_off_anywhere():
    for cut in range(0, len(ALL), 211):
        review(ALL[:cut])
        review(ALL[cut:])


@pytest.mark.parametrize(
    "unit",
    [
        "not liable ",
        "one ",
        "[ ] ",
        "____ ",
        "( ",
        "The Supplier shall not be liable to the Buyer. ",
        "This Agreement shall automatically renew unless notice ",
        "the Supplier and the Buyer or ",
    ],
)
def test_repetitive_text_is_not_slow(unit):
    def seconds(size):
        result = extract((HEAD + unit * (size // len(unit)))[:size], locale="en")
        best = float("inf")
        for _ in range(3):
            begin = time.perf_counter()
            review(result)
            best = min(best, time.perf_counter() - begin)
        return best

    seconds(2_000)
    small, large = seconds(8_000), seconds(32_000)
    assert large < 0.5 or large < 10 * small


def test_markdown_shows_everything_and_hides_nothing_as_markup():
    text = HEAD + "1. The *Buyer* shall pay <b>sixty</b> (30) sixty (30) days after delivery.\n"
    page = to_markdown(review(text), "a_b.txt")
    assert page.startswith("# Worth a look: a\\_b.txt\n")
    assert "&lt;b\\>" in page
    assert "no legal advice" in page
    assert "Nothing was found" in to_markdown(review("Hello."))


def test_command_line(tmp_path, capsys):
    path = tmp_path / "contract.txt"
    path.write_text(ALL, encoding="utf-8")
    assert main([str(path)]) == 0
    assert "## One-sided terms" in capsys.readouterr().out
    assert main([str(path), "--format", "json", "--skip", "renewal"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["schema"] == "review/1"
    assert "renewal" not in {p["check"] for p in data["points"] + data["doubtful"]}
    assert main([str(tmp_path / "absent.txt")]) == 2
    assert "Cannot read" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("words", "number"),
    [
        ("sixty", 60),
        ("two hundred and fifty thousand", 250_000),
        ("one million two hundred thousand and five", 1_200_005),
        ("five six", None),
        ("hundred", None),
        ("twenty eleven", None),
    ],
)
def test_reading_number_words(words, number):
    assert read_words(words) == number
