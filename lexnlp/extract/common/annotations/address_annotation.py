__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from lexnlp.extract.common.annotations.text_annotation import TextAnnotation


class AddressAnnotation(TextAnnotation):
    """
    create an object of AddressAnnotation like
    AddressAnnotation(coords=(0, 34), text="1 Example Street, Springfield, IL", city="Springfield", region="IL")
    """

    record_type = "address"

    def __init__(
        self,
        coords: tuple[int, int],
        locale: str = "en",
        text: str = "",
        street: str | None = None,
        city: str | None = None,
        region: str | None = None,
        postcode: str | None = None,
        country: str | None = None,
        country_code: str | None = None,
    ):
        """
        Initialize an AddressAnnotation with its span, locale, and extracted text.

        Parameters:
            coords (tuple[int, int]): Pair of integer coordinates (start, end) indicating the annotated span.
            locale (str): Language/locale code for the annotation (default 'en').
            text (str): Extracted address text for the annotation (default '').
            street (str | None): Everything in front of the town: building, street, number, floor or P.O. box.
            city (str | None): Town.
            region (str | None): State, province or county, as written.
            postcode (str | None): Postcode or ZIP code.
            country (str | None): Country, as written; None if the address does not name one.
            country_code (str | None): ISO 3166-1 alpha-2 code of the country, also if only the form of the address shows it.
        """
        super().__init__(name="", locale=locale, coords=coords, text=text)
        self.street = street
        self.city = city
        self.region = region
        self.postcode = postcode
        self.country = country
        self.country_code = country_code

    def get_cite_value_parts(self) -> list[str]:
        return [self.text]

    def get_dictionary_values(self) -> dict:
        parts = {
            "Extracted Entity Street": self.street,
            "Extracted Entity City": self.city,
            "Extracted Entity Region": self.region,
            "Extracted Entity Postcode": self.postcode,
            "Extracted Entity Country": self.country_code,
        }
        return {"tags": {"Extracted Entity Text": self.text, **{name: value for name, value in parts.items() if value}}}
