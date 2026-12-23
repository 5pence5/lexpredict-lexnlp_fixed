"""Tests for the postal address finder. People, streets and house numbers are invented."""

import time

import pytest

from lexnlp.extract.en.addresses.postal_addresses import find_postal_addresses

ADDRESSES = [
    # text, street, city, region, postcode, country code
    ("12 Sample Road, Springfield, IL 62701", "12 Sample Road", "Springfield", "IL", "62701", "US"),
    ("One Example Plaza\nSuite 400\nBoston, Massachusetts 02199-0001", "One Example Plaza\nSuite 400", "Boston", "Massachusetts", "02199-0001", "US"),
    ("P.O. Box 9999, Omaha, NE 68101", "P.O. Box 9999", "Omaha", "NE", "68101", "US"),
    ("1 Bank Plaza, Wheeling, West Virginia", "1 Bank Plaza", "Wheeling", "West Virginia", None, "US"),
    ("5850 San Ejemplo, Suite 450, Houston, Texas", "5850 San Ejemplo, Suite 450", "Houston", "Texas", None, "US"),
    ("Suite 9, 77 Specimen Street West, Toronto, Ontario M5V 1A1, Canada", "Suite 9, 77 Specimen Street West", "Toronto", "Ontario", "M5V 1A1", "CA"),
    ("4500, 99-2nd Street SW\nCalgary, Alberta T2P 1A1", "4500, 99-2nd Street SW", "Calgary", "Alberta", "T2P 1A1", "CA"),
    ("Level 3, 88 Invented Street, Sydney NSW 2000", "Level 3, 88 Invented Street", "Sydney", "NSW", "2000", "AU"),
    ("Example House, 7 Sample Lane, London EC1A 1AA", "Example House, 7 Sample Lane", "London", None, "EC1A 1AA", "GB"),
    ("22 Specimen Way, Botley, Oxfordshire, OX2 9ZZ", "22 Specimen Way", "Botley", "Oxfordshire", "OX2 9ZZ", "GB"),
    ("Unit 4/5, Example Park, Dublin 17, Ireland", "Unit 4/5, Example Park", "Dublin", None, "17", "IE"),
    ("3 Example Street, Shannon, Co. Clare, Ireland", "3 Example Street", "Shannon", "Co. Clare", None, "IE"),
    ("Musterstraße 12, 60323 Frankfurt am Main, Germany", "Musterstraße 12", "Frankfurt am Main", None, "60323", "DE"),
    ("99, rue de l'Exemple, 75008 Paris, France", "99, rue de l'Exemple", "Paris", None, "75008", "FR"),
    ("Via Esempio 86, 20121 Milan, Italy", "Via Esempio 86", "Milan", None, "20121", "IT"),
    ("Voorbeeldweg 238, 1101 CM Amsterdam, The Netherlands", "Voorbeeldweg 238", "Amsterdam", None, "1101 CM", "NL"),
    ("1211 Avenue of the Americas New York, NY 10036", "1211 Avenue of the Americas", "New York", "NY", "10036", "US"),
    ("8000 Specimen Crescent Drive (Suite 260)\nVienna, Virginia 22182", "8000 Specimen Crescent Drive (Suite 260)", "Vienna", "Virginia", "22182", "US"),
    ("Suite 160, 12 Example Street, 80241 Thornton CO", "Suite 160, 12 Example Street", "Thornton", "CO", "80241", "US"),
    ("12 Example Street, Miami, Florida", "12 Example Street", "Miami", "Florida", None, "US"),
    ("12 Example Street, San Juan, Puerto Rico 00901", "12 Example Street", "San Juan", "Puerto Rico", "00901", "PR"),
    ("Eksempels gate 2, 0160 Oslo", "Eksempels gate 2", "Oslo", None, "0160", "NO"),
    ("Quai de l'Exemple, 48 – 1000 Brussels – Belgium", "Quai de l'Exemple, 48", "Brussels", None, "1000", "BE"),
    ("99 rue de l'Exemple, 92088 Paris Cedex 08, France", "99 rue de l'Exemple", "Paris", None, "92088", "FR"),
    ("99 rue de l'Exemple, Paris", "99 rue de l'Exemple", "Paris", None, None, "FR"),
    ("Via Esempio 8, Milan (MI)", "Via Esempio 8", "Milan", "MI", None, "IT"),
    ("Via Esempio 8, 20121 Milan, Lombardy", "Via Esempio 8", "Milan", "Lombardy", "20121", "IT"),
    ("Madrid, calle Ejemplo 6", "calle Ejemplo 6", "Madrid", None, None, "ES"),
    ("Ejemplo 60, Santiago, Chile", "Ejemplo 60", "Santiago", None, None, "CL"),
    ("4 Example Sample, Tel Aviv, Israel", "4 Example Sample", "Tel Aviv", None, None, "IL"),
    ("P.O. Box 544 Migdal Ha’emek 2309999 Israel", "P.O. Box 544", "Migdal Ha’emek", None, "2309999", "IL"),
    ("Level 9, Example Tower, 1 Sample Road, Central, Hong Kong", "Level 9, Example Tower, 1 Sample Road", "Central", None, None, "HK"),
    ("1 Example Avenue,\nSt Peter Port, Guernsey GY1 9ZZ, The Channel Islands", "1 Example Avenue", "St Peter Port", None, "GY1 9ZZ", "GG"),
    ("12 Example Road, Edinburgh, Scotland", "12 Example Road", "Edinburgh", None, None, "GB"),
    ("99 Example Street, 12\nNew York, NY 10036", "99 Example Street, 12", "New York", "NY", "10036", "US"),
    ("Example House, 9 Sample Road, Oldtown, Nassau, Bahamas", "Example House, 9 Sample Road, Oldtown", "Nassau", None, None, "BS"),
    ("12 Example Road, Oldtown, Jakarta, Indonesia 12940", "12 Example Road, Oldtown", "Jakarta", None, "12940", "ID"),
    ("12 Example Road, Boston, MA (USA)", "12 Example Road", "Boston", "MA", None, "US"),
    ("9, rue de l'Exemple, Luxembourg", "9, rue de l'Exemple", "Luxembourg", None, None, "LU"),
    ("9, rue de l'Exemple, L-1273 Luxembourg", "9, rue de l'Exemple", "Luxembourg", None, "L-1273", "LU"),
]  # fmt: skip


@pytest.mark.parametrize(("text", "street", "city", "region", "postcode", "country"), ADDRESSES)
def test_address_and_its_parts(text, street, city, region, postcode, country):
    document = f"Notices go to Acme Ltd. at {text}.\nAttention: Legal"
    (address,) = find_postal_addresses(document)
    assert address.text == text == document[address.start : address.end]
    assert (address.street, address.city, address.region, address.postcode, address.country_code) == (
        street,
        city,
        region,
        postcode,
        country,
    )


def test_two_addresses_in_the_order_of_the_text():
    text = "between A Ltd, 1 Sample Road, London N1 9ZZ and B Inc., 2 Example Avenue, Denver, CO 80202."
    assert [address.city for address in find_postal_addresses(text)] == ["London", "Denver"]


def test_the_town_of_the_next_address_is_not_taken_for_a_country():
    (address, *_) = find_postal_addresses("1 Example Street, Jersey City, NJ 07302 Jersey City")
    assert (address.city, address.country, address.country_code) == ("Jersey City", None, "US")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "There is no address in this sentence.",
        "Section 12 Payment, New York law applies.",
        "On May 12, 2020 the 2019 Annual Report was filed in Boston.",
        "The parties signed 45 Agreements, each worth $12,000.",
        "12 Example Street, Inc. Magazine",
        "Musterweg 12, 2020 March Report",
        "12 Example Street, 1234 Agreement Way",
        "4 Example Sample, Nowhereville, Israel",
        "Nowhereville, calle Ejemplo 6",
        "12 Example Street\n\n\n\n\nx\n\n\n\nBoston, MA 02199",
        "Orla Hartmann House, Hartmann Partners, Box 7, Boston",
        "Suite 12, Boston, MA",
        "Suite 12, France",
        "Level 3 in Dublin 2",
        "12 Example Street, Texas",
        "12 Example Street, Nowhereville",
        "12 Example Street and nothing else",
        "12 Example Road, 1234 Nowhereville",
        "The building is in Central Park, New York, USA.",
    ],
)
def test_text_without_an_address(text):
    assert list(find_postal_addresses(text)) == []


def test_a_day_is_not_a_house_number_but_a_number_after_a_month_may_be():
    assert not list(find_postal_addresses("on 4 May 12 Example Avenue, Chicago, Illinois was sold"))
    (address,) = find_postal_addresses("until 4 May 900 N. Example Avenue, Chicago, Illinois was sold")
    assert address.street == "900 N. Example Avenue"


@pytest.mark.parametrize(
    "piece", ["Aa ", "A ", "ACME CORP ", "John Smith ", "Aa-", "Aa'", "Aa, ", "Aa\n", "1 Aa Street "]
)
def test_repeated_capitals_do_not_hang(piece):
    """Such text, as in tables, once took seconds for 2,000 characters; 8,000 now take a fraction of one."""
    text = (piece * 8000)[:8000]
    started = time.perf_counter()
    list(find_postal_addresses(text))
    assert time.perf_counter() - started < 5
