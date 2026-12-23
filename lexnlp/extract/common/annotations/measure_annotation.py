__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"

from decimal import Decimal

from lexnlp.extract.common.annotations.text_annotation import TextAnnotation


class MeasureAnnotation(TextAnnotation):
    """A length, area, volume, mass, energy or power, such as "500 square feet"."""

    record_type = "measure"

    def __init__(
        self,
        coords: tuple[int, int],
        locale: str = "en",
        text: str | None = None,
        amount: Decimal | None = None,
        unit: str | None = None,
        kind: str | None = None,
    ) -> None:
        """
        :param unit: singular English name, such as "square_foot"
        :param kind: "length", "area", "volume", "mass", "energy" or "power"
        """
        super().__init__(name="", locale=locale, coords=coords, text=text)
        self.amount: Decimal = amount
        self.unit: str = unit
        self.kind: str = kind

    def get_cite_value_parts(self) -> list[str]:
        return [str(self.amount or ""), self.unit or ""]

    def get_dictionary_values(self) -> dict:
        return {"tags": {"Extracted Entity Value": str(self.amount or ""), "Extracted Entity Text": self.text}}
