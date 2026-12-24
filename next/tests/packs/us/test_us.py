# ruff: noqa: E501, RUF001
"""US legal references, through the pack and through the engine."""

from __future__ import annotations

import subprocess
import sys

import pytest

from lexnext import ReferenceValue, extract
from lexnext.packs.us import find_references
from lexnext.packs.us._data import act_sections, cfr, load_all, scotus, state_codes, usc
from lexnext.packs.us.plugin import UsLawExtractor
from lexnext.testing import check_extractor, check_hostile, check_scaling
from tests.clock import least_seconds

OPINION = (
    "In Brown v. Board of Education, 347 U.S. 483, 495, 74 S. Ct. 686 (1954), the Court held it. "
    "See also Smith v. Jones, 123 F.3d 456, 460 (2d Cir. 1999) (quoting Roe v. Wade, 410 U.S. 113 (1973)). "
    "Id. at 459. Brown, 347 U.S. at 490. Smith, supra, at 458. He sued under 42 U.S.C. § 1983 and "
    "15 U.S.C. §§ 78j(b), 78t(a). Section 1983 is broad. The Fourteenth Amendment and Fed. R. Civ. P. 12(b)(6) apply."
)
CONTRACT = (
    "“Exchange Act” means the Securities Exchange Act of 1934, as amended. Each filing under Section 13(d) "
    "or 14(d) of the Exchange Act and Rule 144A under the Securities Act of 1933 (the “Securities Act”) is "
    "made. Payments comply with Section 409A of the Code. Holders waive California Civil Code Section 1542 "
    "and 8 Del. C. § 262. Disputes go to the Court of Chancery of the State of Delaware."
)


@pytest.fixture(scope="module", autouse=True)
def _tables() -> None:
    """Read the tables first, so that timed checks measure the pack and not the disk."""
    load_all()


def meanings(text: str) -> dict[str, ReferenceValue]:
    """Quoted text to meaning."""
    return {text[start:end]: value for start, end, _, value in find_references(text)}


def ids(text: str) -> dict[str, str | None]:
    return {quote: value.id for quote, value in meanings(text).items()}


def one(text: str) -> str | None:
    """The id of the only reference in a text."""
    found = find_references(text)
    assert len(found) == 1, found
    return found[0][3].id


def test_opinion() -> None:
    assert ids(OPINION) == {
        "347 U.S. 483": "uscase:us/347/483",
        "74 S. Ct. 686": "uscase:us/347/483",
        "123 F.3d 456": "uscase:f3d/123/456",
        "410 U.S. 113": "uscase:us/410/113",
        "Id.": "uscase:f3d/123/456",
        "347 U.S. at 490": "uscase:us/347/483",
        "supra": "uscase:f3d/123/456",
        "42 U.S.C. § 1983": "uslm:/us/usc/t42/s1983",
        "15 U.S.C. §§ 78j(b)": "uslm:/us/usc/t15/s78j/b",
        "78t(a)": "uslm:/us/usc/t15/s78t/a",
        "Section 1983": "uslm:/us/usc/t42/s1983",
        "Fourteenth Amendment": "uslm:/us/const/amendment/14",
        "Fed. R. Civ. P. 12(b)(6)": "uslm:/us/usc/t28a/courtRules/Civil/rule12/b/6",
    }


def test_contract() -> None:
    found = ids(CONTRACT)
    assert found["Section 13(d)"] == "uslm:/us/usc/t15/s78m/d"
    assert found["14(d) of the Exchange Act"] == "uslm:/us/usc/t15/s78n/d"
    rule = "Rule 144A under the Securities Act of 1933"
    assert found[rule] == "uslm:/us/cfr/t17/s230.144A"
    assert found["Section 409A of the Code"] == "uslm:/us/usc/t26/s409A"
    assert found["California Civil Code Section 1542"] == "usstate:us-ca-civ/s1542"
    assert found["8 Del. C. § 262"] == "usstate:us-de-code/t8/s262"
    assert found["Court of Chancery of the State of Delaware"] == "uscourt:delch"
    assert "Exchange Act" not in found, "the headword of its own definition is not a reference"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Section 4(a)(2) of the Securities Act of 1933", "t15/s77d/a/2"),
        ("Section 10(b) of the Securities Exchange Act of 1934", "t15/s78j/b"),
        ("Section 3(c)(7) of the Investment Company Act of 1940", "t15/s80a-3/c/7"),
        ("Section 206 of the Investment Advisers Act of 1940", "t15/s80b-6"),
        ("Section 4001(a)(3) of ERISA", "t29/s1301/a/3"),
        ("ERISA § 406", "t29/s1106"),
        ("Section 365(n) of the Bankruptcy Code", "t11/s365/n"),
        ("Section 7 of the Clayton Act", "t15/s18"),
        ("section 505(j) of the Federal Food, Drug, and Cosmetic Act", "t21/s355/j"),
        ("section 853 of title 21, United States Code", "t21/s853"),
        ("section 1862 of title XVIII of the Social Security Act", "t42/s1395y"),
    ],
)
def test_acts_lead_to_the_code(text: str, expected: str) -> None:
    assert one(f"This falls under {text}, as noted.") == f"uslm:/us/usc/{expected}"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("17 C.F.R. § 240.10b-5(b)", "uslm:/us/cfr/t17/s240.10b-5/b"),
        ("Rule 10b-5", "uslm:/us/cfr/t17/s240.10b-5"),
        ("Item 404(a) of Regulation S-K", "uslm:/us/cfr/t17/s229.404/a"),
        ("Treasury Regulations Section 1.409A-1", "uslm:/us/cfr/t26/s1.409A-1"),
        ("FAR 52.227-14", "uslm:/us/cfr/t48/s52.227-14"),
        ("Public Law 111-203", "uslm:/us/pl/111/203"),
        ("124 Stat. 1376", "uslm:/us/stat/124/1376"),
        ("88 Fed. Reg. 1234", "uslm:/us/fr/88/1234"),
        ("Executive Order 13224", "uslm:/us/eo/13224"),
        ("RCW 7.56.010", "usstate:us-wa-rcw/s7.56.010"),
        ("35 ILCS 200/21-75", "usstate:us-il-ilcs/t35/s200/21-75"),
        ("Section 1542 of the California Civil Code", "usstate:us-ca-civ/s1542"),
    ],
)
def test_forms(text: str, expected: str) -> None:
    assert one(f"This falls under {text}, as noted.") == expected


def test_a_page_alone_finds_the_supreme_court_case() -> None:
    (found,) = find_references("The warnings, 384 U.S. at 440, are required.")
    assert found[3].id == "uscase:us/384/436"
    assert found[3].title == "Miranda v. Arizona"


def test_id_skips_a_quoted_case_and_a_later_history() -> None:
    text = (
        "United States v. Hare, 49 F.3d 447 (8th Cir.), cert. denied, 116 S. Ct. 211 (1995). "
        "The court agreed. Id. at 449."
    )
    assert ids(text)["Id."] == "uscase:f3d/49/447"


def test_unknown_supra_stays_unresolved() -> None:
    value = meanings("Prosser, supra, at 12. Smith v. Jones, 123 F.3d 456 (2d Cir. 1999).")["supra"]
    assert (value.status, value.id) == ("unresolved", None)


def test_transferred_section_says_where_it_went() -> None:
    value = meanings("the claim under 42 U.S.C. § 1973 fails")["42 U.S.C. § 1973"]
    assert dict(value.fields)["now"] == "uslm:/us/usc/t52/s10301"


@pytest.mark.parametrize(
    "text",
    [
        "Section 5.1 of this Agreement and Article III apply. See Section 12(b).",
        "This First Amendment to Credit Agreement amends Section 9-102 of the Lease.",
        "Payment of 500 U.S. dollars is due in 30 days. In 3 Business Days we act.",
        "The ERISA Affiliate and the Code of Conduct.",
        "Rule 5 of the club. Item 7. Part 12.",
    ],
)
def test_look_alikes(text: str) -> None:
    assert find_references(text) == []


@pytest.mark.parametrize("text", [OPINION, CONTRACT])
def test_text_cut_off_anywhere(text: str) -> None:
    for end in range(0, len(text), 3):
        for start, stop, _, _ in find_references(text[:end]):
            assert 0 <= start < stop <= end


def test_through_the_engine() -> None:
    result = extract(OPINION, locale="en", extractors={"us.law"})
    supra = next(x for x in result if x.text == "supra")
    link = next(r for r in result.relations if r.source_id == supra.id)
    assert next(x for x in result if x.id == link.target_id).text == "123 F.3d 456"


def test_contract_of_the_core() -> None:
    check_extractor(UsLawExtractor(), [OPINION, CONTRACT, "", "§", "Id.", "1 U.S."], "en")


def test_scaling() -> None:
    check_scaling(UsLawExtractor(), OPINION)


def test_hostile() -> None:
    check_hostile(UsLawExtractor())


@pytest.mark.parametrize(
    "piece",
    [
        "1, ",
        "§ 1",
        "(a)",
        "A. ",
        "A v. ",
        "12 F.3d 1, ",
        "(",
        "In re ",
        "the Act ",
        "1-",
        "Section 1 of ",
        "Id. ",
        "(citing ",
        "1 U.S.C. ",
        "§ 1, 2, 3; ",
        "CPLR 3211 ",
        "Penal Code, ",
        "Section 1 or Title IV or ",
        "Rule 7.1 Stat",
    ],
)
def test_repeated_pieces_stay_quick(piece: str) -> None:
    find_references(piece * (20_000 // len(piece)))


def test_tables() -> None:
    assert usc()["15"]["78j"][2] == "Manipulative and deceptive devices"
    assert "240.10b-5" in cfr()["17"]
    assert act_sections().find("/us/act/1934-06-06/ch404", "10", ("b",)) == ["15:78j/b"]
    assert scotus().find("us", "347", 483)[0].name == "Brown v. Board of Education"
    assert len(state_codes()) > 300


COURT = "The Court ruled for the plaintiff. The defendant appealed. "
INDIANA = "Doe v. Roe, 200 Ind. 100 (1928). "
CALIFORNIA = "People v. Roe, 12 Cal.3d 100 (1974); Doe v. Roe, 5 Cal.App.4th 6 (1992). "


@pytest.mark.parametrize(
    ("text", "quote", "found"),
    [
        (COURT + "Under Civ.R. 56(C)", "Civ.R. 56(C)", "usrules:us-oh/civil/rule56/C"),
        (
            COURT + "Under MCR 2.116(C)(10)",
            "MCR 2.116(C)(10)",
            "usrules:us-mi/court/rule2.116/C/10",
        ),
        ("see Fla.R.Civ.P. 1.420(e)", "Fla.R.Civ.P. 1.420(e)", "usrules:us-fl/civil/rule1.420/e"),
        (COURT + "See C.R.C.P. 28", "C.R.C.P. 28", "usrules:us-co/civil/rule28"),
        (INDIANA + "Under Trial Rule 59.", "Trial Rule 59", "usrules:us-in/trial/rule59"),
        (INDIANA + "Evidence Rule 403.", "Evidence Rule 403", "usrules:us-in/evid/rule403"),
        (CALIFORNIA + "Penal Code section 187", "Penal Code section 187", "usstate:us-ca-pen/s187"),
        (CALIFORNIA + "Evid. Code, § 352", "Evid. Code, § 352", "usstate:us-ca-evid/s352"),
        (
            CALIFORNIA + "Code Civ. Proc., § 1021.5; section 1942 of the Civil Code",
            "section 1942 of the Civil Code",
            "usstate:us-ca-civ/s1942",
        ),
        ("Doe, 200 Va. 100. Code § 18.2-95", "Code § 18.2-95", "usstate:us-va-code/s18.2-95"),
        ("Doe, 88 Ga. App. 12. Code, § 110-310", "Code, § 110-310", "usstate:us-ga-1933/s110-310"),
        ("CPLR 3211 (a) (7)", "CPLR 3211 (a) (7)", "usstate:us-ny-cvp/s3211/a/7"),
        ("N.Y. Laws 1990, ch. 12", "N.Y. Laws 1990, ch. 12", "usstate:us-ny-laws/1990/ch12"),
        ("U.S.S.G. § 2D1.1(b)(1)", "U.S.S.G. § 2D1.1(b)(1)", "uslm:/us/ussg/s2D1.1/b/1"),
        (
            "Article 5069-1.04 Texas Rev. Civ. Stat.",
            "Article 5069-1.04 Texas Rev. Civ. Stat.",
            "usstate:us-tx-rcs/s5069-1.04",
        ),
    ],
)
def test_state_rules_and_codes(text: str, quote: str, found: str) -> None:
    assert ids(text)[quote] == found


def test_state_codes_need_a_state_court() -> None:
    assert "Code § 18.2-95" not in ids("The tenant shall comply with Code § 18.2-95 at all times.")


def test_rule_filings_are_not_rules() -> None:
    text = "Doe v. Roe, 12 F.3d 1 (2d Cir. 1994). Fed. R. Civ. P. 56. Pl.’s Rule 7.1 Stat. ¶ 10."
    assert not any("7.1" in quote for quote in ids(text))


@pytest.mark.parametrize(
    ("text", "quote", "found"),
    [
        (
            "exempt under Section856(c) of the Code",
            "Section856(c) of the Code",
            "uslm:/us/usc/t26/s856/c",
        ),
        ("comply with Code Section 409A", "Code Section 409A", "uslm:/us/usc/t26/s409A"),
        ("Section 302 or Title IV of ERISA", "Section 302", "uslm:/us/usc/t29/s1082"),
        (
            "the Latham Act (15 U.S.C. 1051), and Section 1(c) of said Act",
            "Section 1(c) of said Act",
            "uslm:/us/usc/t15/s1051/c",
        ),
        ("Item 6(e) of Schedule 14A", "Item 6(e) of Schedule 14A", "uslm:/us/cfr/t17/s240.14a-101"),
        (
            "Rule 501(a) of Regulation D",
            "Rule 501(a) of Regulation D",
            "uslm:/us/cfr/t17/s230.501/a",
        ),
        (
            "Section 365(n) of the Federal Bankruptcy Act",
            "Section 365(n) of the Federal Bankruptcy Act",
            "uslm:/us/usc/t11/s365/n",
        ),
        (
            "Section 34 of the Bankruptcy Act",
            "Section 34 of the Bankruptcy Act",
            "uslm:/us/act/1898-07-01/ch541/s34",
        ),
        ("the DFARS clauses", "DFARS", "uslm:/us/cfr/t48/ch2"),
    ],
)
def test_naming_the_law_in_contracts(text: str, quote: str, found: str) -> None:
    assert ids(text)[quote] == found


def test_british_acts_are_left_alone() -> None:
    assert (
        ids("The Freedom of Information Act 2000 (“FOIA”) applies. Requests under the FOIA.") == {}
    )
    assert (
        one("disclosed by the SEC under the Freedom of Information Act") == "uslm:/us/usc/t5/s552"
    )


def test_span_never_ends_in_a_space() -> None:
    text = "under FederalRuleof Evidence "
    assert all(not text[start:end].endswith(" ") for start, end, *_ in find_references(text))


def test_defined_code_can_be_a_state_code() -> None:
    text = (
        "“Code” means the Uniform Commercial Code of California. Section 9102 of the Code applies."
    )
    value = meanings(text)["Section 9102 of the Code"]
    assert (value.id or "").startswith("usstate:")


@pytest.mark.parametrize("space", [" ", "\t", "\n", "\xa0"])
@pytest.mark.parametrize(
    "words", ["See Regulation S-K", "Section 1", "the Exchange Act", "Rule 56", "Doe v. Roe", "Id."]
)
def test_long_white_space_costs_little(words: str, space: str) -> None:
    # The first use loads data and compiles patterns, which is not measured here.
    find_references("")
    text = f"{words}{space * 100_000}and"
    assert least_seconds(lambda: find_references(text), 1) < 1


def test_places_after_long_white_space() -> None:
    text = (
        " " * 500
        + "42 U.S.C. § 1983"
        + " " * 300
        + "\n"
        + "Rule 10b-5 and"
        + "\t" * 90
        + "347 U.S. 483"
    )
    quotes = [text[start:end] for start, end, *_ in find_references(text)]
    assert quotes == ["42 U.S.C. § 1983", "Rule 10b-5", "347 U.S. 483"]


ENGLISH = "This Agreement is governed by the laws of England and Wales. "


def test_names_that_both_countries_use() -> None:
    assert (
        ids(ENGLISH + "It is subject to the Freedom of Information Act and the Copyright Act.")
        == {}
    )
    assert ids(ENGLISH + "The Freedom of Information Act (5 U.S.C. § 552) applies.") != {}
    assert "ERISA" in ids(ENGLISH + "Each plan complies with ERISA.")
    texas = (
        "This Agreement is governed by the laws of the State of Texas. The UK office answers FOIA."
    )
    assert ids(texas)["FOIA"] == "uslm:/us/usc/t5/s552"


def test_unclear_country_gives_both_acts() -> None:
    value = meanings("Requests under FOIA shall be passed on within five days.")["FOIA"]
    assert value.status == "ambiguous"
    assert value.candidates == ("uslm:/us/usc/t5/s552", "ukleg:ukpga/2000/36")


def test_article_is_not_given_to_the_next_code() -> None:
    found = ids(
        "the Texas Deceptive Trade Practices Act, art. 17.41, Louisiana Civil Code art. 2520"
    )
    assert found["Louisiana Civil Code art. 2520"] == "usstate:us-la-cc/s2520"
    assert "usstate:us-la-cc/s17.41" not in found.values()


def test_loading_leaves_the_large_tables_for_later() -> None:
    code = (
        "from lexnext.packs.us import _data; from lexnext.packs.us.plugin import UsLawExtractor;"
        "UsLawExtractor().load();"
        "large = [_data.scotus, _data.usc, _data.cfr, _data.act_sections];"
        "assert not any(table.cache_info().currsize for table in large)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_large_tables_read_one_key_at_a_time() -> None:
    assert "15" in usc()
    assert "999" not in usc()
    assert usc().get("999", {}) == {}
    assert scotus().find("sct", "74", 686) == scotus().find("us", "347", 483)
    assert scotus().find("us", "347", 484) == []
    assert len(cfr()) == len(list(cfr()))
