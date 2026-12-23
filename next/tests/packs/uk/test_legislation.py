from __future__ import annotations

import pytest

from lexnext import extract
from lexnext.packs.uk.legislation import UKLegislation
from lexnext.packs.uk.titles import TITLES
from lexnext.testing import check_extractor, check_hostile, check_scaling


def found(text: str) -> list[tuple[str, str | None]]:
    kinds = ["citation.legislation", "citation.rule"]
    return [
        (e.text, e.value.id and e.value.id.removeprefix("ukleg:"))
        for e in extract(text, locale="en", kinds=kinds)
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("the Companies Act 2006", "ukpga/2006/46"),
        ("the Companies Act, 2006", "ukpga/2006/46"),
        ("the Companies\nAct\u00a02006 (c. 46)", "ukpga/2006/46"),
        ("section 172(1)(a) of the Companies Act 2006", "ukpga/2006/46/section/172/1/a"),
        ("Companies Act 2006, s. 172", "ukpga/2006/46/section/172"),
        ("s.15 Equality Act 2010", "ukpga/2010/15/section/15"),
        ("section 1 of the Law of Property Act 1925", "ukpga/Geo5/15-16/20/section/1"),
        ("paragraph 26 of Schedule B1 to the Insolvency Act 1986",
         "ukpga/1986/45/schedule/B1/paragraph/26"),
        ("the Schedule to the Theft Act 1968", "ukpga/1968/60/schedule"),
        ("Chapter 2 of Part 10 of the Companies Act 2006", "ukpga/2006/46/part/10/chapter/2"),
        ("paragraph (a) of section 5(1) of the Theft Act 1968", "ukpga/1968/60/section/5/1/a"),
        ("Part I, section 1 of the Employment Rights Act 1996", "ukpga/1996/18/section/1"),
        ("1965 c. 57", "ukpga/1965/57"),
        ("8 & 9 Eliz. 2 c. 25", "ukpga/Eliz2/8-9/25"),
        ("12, 13 & 14 Geo. 6 c. 25", "ukpga/Geo6/12-13-14/25"),
        ("1 Will. & Mar. sess. 2 c. 2", "aep/WillandMarSess2/1/2"),
        ("2016 asp 5", "asp/2016/5"),
        ("S.S.I. 2012/88", "ssi/2012/88"),
        ("S.R. 2005 No. 123", "nisr/2005/123"),
        ("S.I. 1986/1032 (N.I. 6)", "nisi/1986/1032"),
        ("S.I. 1998/1833", "uksi/1998/1833"),
        ("SI 2019 No. 419", "uksi/2019/419"),
        ("UK GDPR Article 6(1)(f)", "eur/2016/679/article/6/1/f"),
        ("section 19 of FSMA", "ukpga/2000/8/section/19"),
        ("s. 994 CA 2006", None),
        ("section 4 of the Statute of Frauds", "aep/Cha2/29/3/section/4"),
    ],
)  # fmt: skip
def test_one_reference(text: str, expected: str | None) -> None:
    results = found(text)
    assert len(results) == 1
    assert results[0][1] == (expected or "ukpga/2006/46/section/994")


def test_each_provision_has_its_own_span() -> None:
    assert found("sections 171 to 174 and 177 of the Companies Act 2006") == [
        ("sections 171", "ukpga/2006/46/section/171"),
        ("174", "ukpga/2006/46/section/174"),
        ("177 of the Companies Act 2006", "ukpga/2006/46/section/177"),
    ]


def test_lists_continue_at_the_right_level() -> None:
    ids = [i for _, i in found("section 172(1)(a), (b) and (2) of the Companies Act 2006")]
    assert [i.rpartition("section/")[2] for i in ids if i] == ["172/1/a", "172/1/b", "172/2"]


def test_mixed_provisions_of_one_act() -> None:
    text = "section 5 of, and paragraphs 1 and 2(3) of Schedule 3 to, the Law of Property Act 1925"
    assert [i.partition("/20/")[2] for _, i in found(text) if i] == [
        "section/5",
        "schedule/3/paragraph/1",
        "schedule/3/paragraph/2/3",
    ]


def test_short_forms_point_at_the_full_reference() -> None:
    text = (
        'The Human Rights Act 1998 (the "HRA") and the Employment Rights Act 1996 apply. '
        "See HRA section 6, section 98 of the 1996 Act, section 99 of that Act "
        "and Part X of the Employment Rights Act."
    )
    result = extract(text, locale="en", kinds=["citation.legislation"])
    ids = [e.value.id.removeprefix("ukleg:") for e in result]
    assert ids[2:] == [
        "ukpga/1998/42/section/6",
        "ukpga/1996/18/section/98",
        "ukpga/1996/18/section/99",
        "ukpga/1996/18/part/X",
    ]
    targets = [r.target_id for r in result.relations if r.kind == "citation.antecedent"]
    assert targets == [result[0].id, result[1].id, result[1].id, result[1].id]


def test_a_defined_concept_is_not_a_name_for_the_act() -> None:
    text = 'section 1159 of the Companies Act 2006 ("Subsidiary"). Each Subsidiary shall pay.'
    assert len(found(text)) == 1


@pytest.mark.parametrize(
    "text",
    [
        "section 5 of this Agreement",
        "the Corporations Act 2001 (Cth)",
        "the Securities Act of 1933",
        "Purchase Order 2019",
        "on 1 January 2006",
        "filed form SH01 at London SE1 3XF",
        "The Order of 2019 was late.",
    ],
)
def test_not_uk_legislation(text: str) -> None:
    assert found(text) == []


def test_that_act_never_jumps_over_a_foreign_act() -> None:
    text = "The Theft Act 1968 differs from the Crimes Act 1914 (Cth). See section 3 of that Act."
    assert [i for _, i in found(text)] == ["ukpga/1968/60"]


def test_an_unknown_act_is_reported_as_unresolved() -> None:
    (only,) = extract("the Widget Safety Act 2031", locale="en", kinds=["citation.legislation"])
    assert only.text == "Widget Safety Act 2031"
    assert only.value.status == "unresolved"
    assert only.value.id is None


def test_a_title_and_number_that_disagree_give_both() -> None:
    (only,) = extract("the Finance Act 2003 (c. 40)", locale="en", kinds=["citation.legislation"])
    assert only.value.status == "ambiguous"
    assert only.value.candidates == ("ukleg:ukpga/2003/14", "ukleg:ukpga/2003/40")


def test_a_list_of_instruments() -> None:
    text = "amended by S.I. 2008/2848, 2011/1043, 2053 and 2012/1659; there are others"
    assert [i for _, i in found(text)] == [
        "uksi/2008/2848",
        "uksi/2011/1043",
        "uksi/2011/2053",
        "uksi/2012/1659",
    ]


def test_repealed_acts_are_marked() -> None:
    (only,) = extract("the Army Act 1955", locale="en", kinds=["citation.legislation"])
    assert ("ended", "true") in only.value.fields


def test_links_are_official() -> None:
    (only,) = extract("section 1 of the Companies Act 2006", locale="en", kinds=["citation"])
    assert only.value.url == "https://www.legislation.gov.uk/ukpga/2006/46/section/1"
    assert only.value.jurisdiction == "gb"


def test_every_nickname_names_a_known_act() -> None:
    from lexnext.packs.uk import legislation
    from lexnext.packs.uk.titles import normalise_title

    names, table = legislation._NICKNAMES.get(), TITLES.get()
    missing = [t for t in names.optional.values() if not table.by_title(normalise_title(t))]
    assert missing == []


SAMPLES = [
    'Under section 5(1)(a) and (b) of the Companies Act 2006 (the "Act"), and s 9 of the Act.',
    "S.I. 2008/2848, 2011/1043; 1965 c. 57; 8 & 9 Eliz. 2 c. 25; that Act; the 2006 Act",
    "",
]


def test_contract() -> None:
    check_extractor(UKLegislation(), SAMPLES, "en")
    check_scaling(UKLegislation(), SAMPLES[0] + " " + SAMPLES[1] + "\n")
    check_hostile(UKLegislation())
