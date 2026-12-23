import re
import time

import pytest

pytest.importorskip("eyecite")

from lexnlp.extract.en import case_citations, citations
from lexnlp.extract.en.case_citations import get_case_citation_list, get_case_citations
from lexnlp.extract.en.citations import get_citation_annotation_list, get_citation_list

ROE = "Roe v. Wade, 410 U.S. 113 (1973)."


def links(text):
    """Get kind and antecedent text of each citation."""
    found = get_case_citation_list(text)
    for citation in found:
        assert text[slice(*citation.coords)] == citation.text
        assert citation.full_coords[0] <= citation.coords[0] < citation.coords[1] <= citation.full_coords[1]
        assert (citation.authority is None) == (citation.unresolved_reason is not None)
    return [(c.kind, None if c.antecedent is None else found[c.antecedent].citation) for c in found]


def test_full_citation():
    text = 'See Smith v. Jones Co., 100 F.3d 200, 205-06 (9th Cir. 1996) (en banc) (Doe, J.). "Next."'
    (found,) = get_case_citations(text)
    assert (found.kind, found.source_type) == ("full", "case")
    assert (found.citation, found.volume, found.reporter, found.page) == ("100 F.3d 200", "100", "F.3d", "200")
    assert (found.case_name, found.plaintiff, found.defendant) == ("Smith v. Jones Co.", "Smith", "Jones Co.")
    assert (found.pin_cite, found.court, found.court_id, found.year) == ("205-06", "9th Cir.", "ca9", 1996)
    assert found.parenthetical == "en banc"
    assert found.text == "100 F.3d 200, 205-06"
    assert text[slice(*found.full_coords)] == text[4 : text.index(" (Doe")]
    assert found.to_dictionary()["tags"]["Extracted Entity Case Name"] == "Smith v. Jones Co."


@pytest.mark.parametrize(
    ("written", "court", "court_id", "year"),
    [
        ("(6th Cir.2003)", "6th Cir.", "ca6", 2003),
        ("(3d Cir. 2003)", "3d Cir.", "ca3", 2003),
        ("(2 Cir. 1950)", "2 Cir.", "ca2", 1950),
        ("(CA5 1950)", "CA5", "ca5", 1950),
        ("(CADC 1950)", "CADC", "cadc", 1950),
        ("(S.D.N.Y. Nov. 19, 2013)", "S.D.N.Y.", "nysd", 2013),
        ("(S.D.N.Y.Nov. 19, 2013)", "S.D.N.Y.", "nysd", 2013),
        ("(2003)", None, None, 2003),
        ("(foo)", None, None, None),
        ("(citing 2003)", None, None, None),
    ],
)
def test_court_and_date(written, court, court_id, year):
    (found,) = get_case_citation_list(f"Smith v. Jones, 100 F.3d 200 {written}.")
    assert (found.court, found.court_id, found.year) == (court, court_id, year)


def test_date_of_a_later_case_is_not_taken():
    text = "Illinois v. Wardlow, 528 U.S. 119, 125 (2000), the dress, Doe v. Maguire, 359 F.3d 71, 77 (1st Cir. 2004)."
    assert [(c.year, c.court_id) for c in get_case_citation_list(text)] == [(2000, "scotus"), (2004, "ca1")]
    text = "Illinois v. Wardlow, 528 U.S. 119, the dress, Doe v. Maguire, 359 F.3d 71, 77 (1st Cir. 2004)."
    assert [(c.year, c.court_id) for c in get_case_citation_list(text)] == [(None, "scotus"), (2004, "ca1")]


@pytest.mark.parametrize(
    "text",
    [
        "Roe v. Wade, 410 U.S. 113, 120, 93 S. Ct. 705, 35 L. Ed. 2d 147 (1973)",
        "Roe v. Wade (1973) 410 U.S. 113, 120 [93 S. Ct. 705, 35 L. Ed. 2d 147]",
    ],
)
def test_parallel_citations_are_one_authority(text):
    found = get_case_citation_list(text + ". Doe v. Poe, 1 F.3d 2 (1st Cir. 1993).")
    assert [c.authority for c in found] == [0, 0, 0, 1]
    assert {(c.case_name, c.year) for c in found[:3]} == {("Roe v. Wade", 1973)}


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("In In re Gault, 387 U.S. 1 (1967)", "In re Gault"),
        ("See, e.g., Matter of Smith, 1 A.D.2d 3 (1956)", "Matter of Smith"),
        ("But see Bank of America, N.A. v. Lee, 1 F.3d 2 (1993)", "Bank of America, N.A. v. Lee"),
        ("(People v. Morse (1964) 60 Cal.2d 631)", "People v. Morse"),
        ("under Title VII of the Civil Rights Act. 422 U.S. 405", None),
        ("410 U.S. 113", None),
    ],
)
def test_case_name(text, name):
    assert get_case_citation_list(text)[0].case_name == name


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"{ROE} Id. at 120.", ("id", "410 U.S. 113")),
        (f"{ROE} Ibid.", ("id", "410 U.S. 113")),
        (f"{ROE} See 410 U.S. at 120.", ("short", "410 U.S. 113")),
        (f"{ROE} Roe, supra, at 120.", ("supra", "410 U.S. 113")),
        (f"{ROE} In Roe at 120, it said so.", ("reference", "410 U.S. 113")),
        # history belongs to the case before it
        ("A v. Bee, 1 F.3d 5 (1st Cir. 1990), cert. denied, 499 U.S. 10 (1991). Id. at 7.", ("id", "1 F.3d 5")),
        ("The Act, 42 U.S.C. § 1983, applies. Id. § 1988.", ("id", "42 U.S.C. § 1983")),
    ],
)
def test_link(text, expected):
    assert links(text)[-1] == expected


@pytest.mark.parametrize("signal", ["citing", "quoting"])
@pytest.mark.parametrize("before", [ROE[:-1], f"{ROE} Id. at 120", f"{ROE} See 410 U.S. at 120"])
def test_id_does_not_refer_into_a_parenthetical(before, signal):
    # https://github.com/freelawproject/eyecite/issues/348
    text = f"{before} ({signal} Doe v. Poe, 405 U.S. 100, 118 (1972) (citing A v. B, 1 F.3d 2 (1993)))"
    assert links(f"{text}. Id. at 121.")[-1] == ("id", "410 U.S. 113")
    assert [c.embedded for c in get_case_citation_list(text)][-2:] == [True, True]
    # inside, it refers to what is cited there
    assert links(f"{ROE[:-1]} ({signal} Doe v. Poe, 405 U.S. 100 (1972); id. at 118).")[-1] == ("id", "405 U.S. 100")


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Id. at 5.", "nothing is cited before it"),
        (f"{ROE} Id. at 5.", "the page isn't in the case before it"),
        (f"{ROE} Id. at 900.", "the page isn't in the case before it"),
        (f"{ROE} Id. § 5.", "the page isn't in the case before it"),
        (f"{ROE} Id. Count 4.", "it refers to the record"),
        (f"{ROE} Smith said so (Tr. 45). Id. at 120.", "a source which isn't a case stands before it"),
        (f"{ROE} Jones, supra, at 12. Id. at 120.", "the citation before it isn't linked"),
        ("See A v. Bee, 1 F.3d 5; C v. Dee, 2 F.3d 5. Id. at 7.", "several authorities are cited together before it"),
        ("He said “under 18 U.S.C. § 2518.” Id.", "the citation before it stands in a quotation"),
        (f"{ROE} See 411 U.S. at 120.", "no earlier case of this volume"),
        (f"{ROE} See 410 U.S. at 5.", "the page isn't in an earlier case of this volume"),
        ("410 U.S. 113 (1973). 410 U.S. 115 (1973). See 410 U.S. at 120.", "several cases fit"),
        (f"{ROE} Roe v. Poe, 5 F.3d 6 (1993). Roe, supra.", "several cases fit"),
        (f"{ROE} Smith, supra.", "no earlier case of this name"),
    ],
)
def test_no_link_when_unclear(text, reason):
    last = get_case_citation_list(text)[-1]
    assert last.kind != "full"
    assert (last.authority, last.antecedent, last.unresolved_reason) == (None, None, reason)


def test_coordinates_in_wrapped_text():
    text = "As in Roe\n  v. Wade, 410\u00a0U.S.\n113,  153–54\t(9th Cir.1973),\r\n\r\nso   too. Id.\nat  155."
    full, short = get_case_citation_list(text)
    assert text[slice(*full.coords)] == full.text == "410\u00a0U.S.\n113,  153–54"
    assert (full.case_name, full.pin_cite, full.year) == ("Roe v. Wade", "153-54", 1973)
    assert text[slice(*short.coords)] == "Id.\nat  155"
    assert short.antecedent == 0
    (legacy,) = get_citation_annotation_list(text, engine="eyecite")
    assert text[slice(*legacy.coords)] == legacy.source == "410\u00a0U.S.\n113,  153–54\t(9th Cir.1973)"


def test_kinds():
    text = f"{ROE} Id. at 120. 42 U.S.C. § 1983."
    assert [c.kind for c in get_case_citation_list(text, ["id"])] == ["id"]
    assert [c.source_type for c in get_case_citation_list(text)] == ["case", "case", "law"]
    assert get_case_citation_list("") == []


@pytest.mark.parametrize("engine", ["auto", "eyecite", "regex"])
def test_engines_give_the_same_shape(engine):
    text = "Smith v. Jones, 100 F.3d 200, 205 (9th Cir. 1996)."
    source = "100 F.3d 200, 205 (9th Cir. 1996)"
    expected = (100, "F.3d", "Federal Reporter", 200, "205", "9th Cir.", 1996)
    assert get_citation_list(text, engine=engine) == [expected]
    assert get_citation_list(text, return_source=True, engine=engine) == [(*expected, source)]
    (as_dict,) = get_citation_list(text, as_dict=True, engine=engine)
    assert set(as_dict) == set(get_citation_list(text, as_dict=True, engine="regex")[0])


def test_auto_engine(monkeypatch):
    text = "See 14 Atl. 649, and 5 F.3d 6."
    assert [c[1] for c in get_citation_list(text)] == ["A.", "F.3d"]
    monkeypatch.setattr(citations, "EYECITE_INSTALLED", False)
    monkeypatch.setattr(case_citations, "EYECITE_INSTALLED", False)
    assert [c[1] for c in get_citation_list(text)] == ["F.3d"]
    with pytest.raises(ImportError, match=re.escape("lexnlp[citations]")):
        get_citation_list(text, engine="eyecite")
    with pytest.raises(ValueError, match="Unknown citation engine"):
        get_citation_list(text, engine="other")


@pytest.mark.parametrize(
    "unit",
    [
        "1 U.S. ",
        "1 U.S." + " " * 50,
        " ",
        "\n",
        "§",
        "Id. ",
        "Smith, supra, ",
        "(",
        "Smith v. Smith ",
        "1 F.3d 2 (",
        "1 U.S. 1, ",
        "A v. Bee, 1 F.3d 2. Bee, supra. ",
        "1 F.3d 2; ",
        "Aa ",
        "1 F.3d 2 (1990) (citing ",
        "”",
        "1 ",
        "\ud800\x00 1 U.S. 2 ",
    ],
)
def test_odd_text(unit):
    def measure(length):
        text = unit * (length // len(unit))
        started = time.perf_counter()
        for citation in get_case_citation_list(text):
            assert text[slice(*citation.coords)] == citation.text
        return time.perf_counter() - started

    measure(100)
    # quadratic time would be 64 times as long
    assert measure(64_000) < 25 * measure(8_000) + 0.5
