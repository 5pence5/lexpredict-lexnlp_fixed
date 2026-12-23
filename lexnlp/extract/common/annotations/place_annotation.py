from lexnlp.extract.common.annotations.text_annotation import TextAnnotation


class PlaceAnnotation(TextAnnotation):
    """
    A country, region or city, with its position and what the document uses it for.

    ``kind`` is country, region or city. ``country`` is the ISO 3166-1 alpha-2 code. ``region`` is the state or
    province code where one is known. ``role`` is governing_law, incorporation, address, court or other.
    """

    record_type = "place"

    def __init__(
        self,
        coords: tuple[int, int],
        locale: str = "en",
        text: str = "",
        name: str = "",
        kind: str | None = None,
        country: str | None = None,
        region: str | None = None,
        role: str | None = None,
    ) -> None:
        super().__init__(name=name, locale=locale, coords=coords, text=text)
        self.kind = kind
        self.country = country
        self.region = region
        self.role = role

    def get_cite_value_parts(self) -> list[str]:
        return [self.name, self.country or ""]

    def get_dictionary_values(self) -> dict:
        return {
            "tags": {
                "Extracted Entity Name": self.name,
                "Extracted Entity Text": self.text,
                "Extracted Entity Kind": self.kind,
                "Extracted Entity Country": self.country,
                "Extracted Entity Role": self.role,
            }
        }
