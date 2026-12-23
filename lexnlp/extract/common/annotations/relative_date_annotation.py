"""A date given by its distance from another date, such as "30 days after the Effective Date"."""

import datetime

from lexnlp.extract.common.annotations.text_annotation import TextAnnotation


class RelativeDateAnnotation(TextAnnotation):
    record_type = "relative_date"

    def __init__(
        self,
        coords: tuple[int, int],
        locale: str = "en",
        text: str | None = None,
        offset: dict[str, int] | None = None,
        direction: str | None = None,
        anchor_text: str | None = None,
        anchor_coords: tuple[int, int] | None = None,
        anchor_date: datetime.date | None = None,
        date: datetime.date | None = None,
    ) -> None:
        """
        Parameters:
            offset (dict[str, int] | None): The distance by its units, such as {"year": 1, "month": 6}.
            direction (str | None): "after" or "before" the anchor.
            anchor_text (str | None): The words for the date or the event from which the distance is counted.
            anchor_coords (tuple[int, int] | None): Where these words are.
            anchor_date (datetime.date | None): The date of the anchor. None if the text does not give it.
            date (datetime.date | None): The resulting date. None without ``anchor_date``.
        """
        super().__init__(name="", locale=locale, coords=coords, text=text)
        self.offset = offset or {}
        self.direction = direction
        self.anchor_text = anchor_text
        self.anchor_coords = anchor_coords
        self.anchor_date = anchor_date
        self.date = date

    @property
    def is_estimate(self) -> bool:
        """
        Whether ``date`` may be off by some days: business days are counted without public holidays.
        """
        return self.date is not None and "business day" in self.offset

    def get_cite_value_parts(self) -> list[str]:
        distance = " ".join(f"{amount} {unit}" for unit, amount in self.offset.items())
        return [distance, self.direction or "", self.anchor_text or ""]

    def get_dictionary_values(self) -> dict:
        return {
            "tags": {
                "Extracted Entity Date": str(self.date or ""),
                "Extracted Entity Anchor": self.anchor_text or "",
                "Extracted Entity Text": self.text,
            }
        }
