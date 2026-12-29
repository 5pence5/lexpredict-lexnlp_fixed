# ruff: noqa: E501  # the examples read best on one line
"""Laws of countries that the library has no list of. The texts are invented."""

from __future__ import annotations

import pytest

import lexnext
from lexnext.packs.world.plugin import LocalLaws, WorldLaws, register
from lexnext.testing import check_extractor, check_fragments, check_hostile, check_scaling

CASES = [
    ("en-NZ", "Notice is given under section 12 of the Boat Sheds Act 2003.", "section 12 of the Boat Sheds Act 2003", "nz", "Boat Sheds Act"),
    ("en-IN", "It is registered under the Orchards Act, 1987 at Surat.", "Orchards Act, 1987", "in", "Orchards Act"),
    ("en-AU", "The Lessee follows the Jetties and Wharves Act 1991 (NSW).", "Jetties and Wharves Act 1991 (NSW)", "au-nsw", "Jetties and Wharves Act"),
    ("en-ZA", "It is made in terms of the Quarries Act 17 of 1974.", "Quarries Act 17 of 1974", "za", "Quarries Act"),
    ("en-KY", "It is exempt from the Pilots Law (2011 Revision).", "Pilots Law (2011 Revision)", "ky", "Pilots Law"),
    ("en-CA", "It acts under the Ferries Act, R.S.O. 1990, c. F.12, for the town.", "Ferries Act, R.S.O. 1990, c. F.12", "ca-on", "Ferries Act"),
    ("en-FI", "Leave follows the Seasonal Work Act.", "Seasonal Work Act", "fi", "Seasonal Work Act"),
    ("en-SE", "Money is held under the Swedish Lighthouse Dues Act (Sw. fyravgiftslag (1971:77)).", "Swedish Lighthouse Dues Act (Sw. fyravgiftslag (1971:77))", "se", "Swedish Lighthouse Dues Act"),
    ("en-PH", "Pay follows Republic Act No. 9988.", "Republic Act No. 9988", "ph", "Republic Act No. 9988"),
    ("en-VN", "Work follows Decree No. 77/2018/ND-CP.", "Decree No. 77/2018/ND-CP", "vn", "Decree No. 77/2018/ND-CP"),
    ("en-CZ", "The site follows Act No. 112/2010 Coll., on Beekeeping, in Brno.", "Act No. 112/2010 Coll., on Beekeeping", "cz", "Act No. 112/2010"),
    ("en-KE", "Land is held subject to article 9 of the Constitution of Kenya.", "article 9 of the Constitution of Kenya", "ke", "Constitution of Kenya"),
    ("en-DZ", "It was set up by Law No. 91-12, dated March 4, 1991.", "Law No. 91-12, dated March 4, 1991", "dz", "Law No. 91-12"),
    ("en-RW", "It follows Law N\u00b0 21/2016 of 03/07/2016 on fishing.", "Law N\u00b0 21/2016 of 03/07/2016", "rw", "Law No. 21/2016"),
    ("en-FI", "It is covered by the Finnish Harbour Act (312/1973).", "Finnish Harbour Act (312/1973)", "fi", "Finnish Harbour Act"),
    ("en-CA", "It is as defined in the Bridges Act, S.O. 1999, as amended.", "Bridges Act, S.O. 1999", "ca-on", "Bridges Act"),
    ("en-KE", "Under the Constitution 2010 Article 60 land is held fairly.", "Constitution 2010 Article 60", "ke", "Constitution 2010"),
    ("en-AU", "Leave follows the Public Wharves (Long Service Leave) Regulations.", "Public Wharves (Long Service Leave) Regulations", "au", "Public Wharves (Long Service Leave) Regulations"),
    ("en-US", "Hangars follow the Pine Lake County Code Title 7.", "Pine Lake County Code Title 7", "us", "Pine Lake County Code"),
    ("en-US", "Work follows the Indian Orchards and Wells Act.", "Indian Orchards and Wells Act", "us", "Indian Orchards and Wells Act"),
    ("en-CA", "Land is held under the Indian Act, on the reserve.", "Indian Act", "ca", "Indian Act"),
    ("en", "The laws of the State of Montana apply. Work follows the Indian Orchards Act of 1951.", "Indian Orchards Act of 1951", "us", "Indian Orchards Act"),
    ("en-NZ", "It cites the American Indian Orchards Act 1950.", "American Indian Orchards Act 1950", "us", "American Indian Orchards Act"),
    ("en-US", "It is void under the Indian Contract Act, 1872.", "Indian Contract Act, 1872", "in", "Indian Contract Act"),
    ("en-US", "Its office in India follows the Indian Orchards Act of 1951.", "Indian Orchards Act of 1951", "in", "Indian Orchards Act"),
    ("en-IN", "It is under the Indian Orchards Act.", "Indian Orchards Act", "in", "Indian Orchards Act"),
    ("en-US", "Wells follow the New Mexico Orchards Act of 1951.", "New Mexico Orchards Act of 1951", "us", "New Mexico Orchards Act"),
    ("en-US", "It was paid for by the Department of the Harbors Appropriations Act of 1979.", "Department of the Harbors Appropriations Act of 1979", "us", "Department of the Harbors Appropriations Act"),
    ("en-US", "Under the Pilots Act, Limited Partners pay a fee.", "Pilots Act", "us", "Pilots Act"),
]  # fmt: skip


def _laws(text: str, locale: str) -> list[lexnext.Extraction[lexnext.ReferenceValue]]:
    return list(lexnext.extract(text, locale=locale, kinds=["citation.legislation"]).extractions)


@pytest.mark.parametrize(("locale", "text", "span", "country", "title"), CASES)
def test_a_law_is_found_and_not_resolved(
    locale: str, text: str, span: str, country: str, title: str
) -> None:
    (found,) = _laws(text, locale)
    assert found.text == span
    assert (found.value.jurisdiction, found.value.status) == (country, "unresolved")
    assert found.value.title == title
    assert found.value.id is None


@pytest.mark.parametrize(
    ("locale", "text"),
    [
        ("en-NZ", "The parties signed the Members' Deed 2009 and the Club Rules 2011 in Nelson."),
        ("en-IN", "Delay by an Act of God or a wrongful act of the Lessor is excused."),
        ("en-CZ", "Invoice No. 112/2010 and Order No. 14/2012 were paid in Brno."),
        ("en-ZA", "Lot No 17 of 1974 was sold, and Act 2 of the play begins at eight."),
        ("en-AU", "The Harvest Festival 2004 (NSW) paid $300."),
        ("en-US", "The First Amendment to the Lease adds a garage."),
        (
            "en-US",
            'It is made between Pilot Act Ltd HK ("PILOT"), a Nevada Corporation, and Bo Reed.',
        ),
        ("en-HK", "It is made by Harbour Act Holdings Limited. The rent of Harbour Act is late."),
        ("en-US", "Harbor Act, Inc. and Orchard Act L.L.C. sell boats."),
    ],
)
def test_what_only_looks_like_a_law(locale: str, text: str) -> None:
    assert _laws(text, locale) == []


def test_a_short_name_points_at_the_law() -> None:
    text = 'It holds a permit under the Quarries Act 17 of 1974 ("the Quarries Act"). Section 4 of the Quarries Act applies.'
    result = lexnext.extract(text, locale="en-ZA", kinds=["citation.legislation"])
    first, given, second = result.extractions
    assert given.text == "Quarries Act"
    assert second.text == "Section 4 of the Quarries Act"
    assert second.value.form == "short"
    assert second.value.fields == first.value.fields == (("number", "17"),)
    assert [(r.source_id, r.target_id) for r in result.relations] == [
        (given.id, first.id),
        (second.id, first.id),
    ]


@pytest.mark.parametrize(
    ("locale", "text", "span", "country"),
    [
        ("cs-CZ", "Platí § 21 zákona č. 77/2004 Sb. v plném znění.", "§ 21 zákona č. 77/2004 Sb.", "cz"),
        ("sv-SE", "Det sker enligt lagen (1974:55) om hamnavgifter.", "lagen (1974:55) om hamnavgifter", "se"),
        ("sv-SE", "Enligt jordabalken 9 kap. 3 \u00a7 g\u00e4ller avtalet.", "jordabalken 9 kap. 3 \u00a7", "se"),
        ("pt-BR", "Aplica-se o artigo 9 da Lei nº 11.222/2005.", "artigo 9 da Lei nº 11.222/2005", "br"),
        ("fr-CA", "Elle suit la Loi sur les quais, RLRQ, c. Q-2.1.", "Loi sur les quais, RLRQ, c. Q-2.1", "ca-qc"),
    ],
)  # fmt: skip
def test_laws_in_other_languages(locale: str, text: str, span: str, country: str) -> None:
    (found,) = _laws(text, locale)
    assert (found.text, found.value.jurisdiction) == (span, country)
    assert found.value.status == "unresolved"


def test_the_laws_the_library_knows_win() -> None:
    (found,) = _laws("It is a company under the Companies Act 2006.", "en-GB")
    assert found.value.status == "resolved"
    assert found.provenance.extractor_id == "uk.legislation"


SAMPLES = [text for _, text, *_ in CASES]


def test_rules_for_plug_ins() -> None:
    check_extractor(WorldLaws(), SAMPLES, "en", setup=register)
    check_fragments(WorldLaws(), SAMPLES, setup=register, cuts=40)
    check_scaling(WorldLaws(), " ".join(SAMPLES), setup=register)


def test_hostile_text() -> None:
    check_hostile(
        WorldLaws(),
        setup=register,
        samples=[SAMPLES[0], SAMPLES[7], SAMPLES[10]],
        extra=[
            "Act ",
            "Law (",
            "the Swedish ",
            "Code of ",
            "of 1990 ",
            "Constitution of ",
            "S.O. ",
        ],
    )
    check_hostile(
        LocalLaws(), setup=register, extra=["Lei n\u00ba ", "z\u00e1kona \u010d. ", "Loi sur les "]
    )
