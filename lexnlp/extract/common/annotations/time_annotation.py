"""A time of day, such as "5:00 p.m., New York City time"."""

import datetime

from lexnlp.extract.common.annotations.text_annotation import TextAnnotation


class TimeAnnotation(TextAnnotation):
    record_type = "time"

    def __init__(
        self,
        coords: tuple[int, int],
        locale: str = "en",
        text: str | None = None,
        time: datetime.time | None = None,
        time_zone: str | None = None,
        time_zone_text: str | None = None,
    ) -> None:
        """
        Parameters:
            time (datetime.time | None): The time as the text states it, without a zone.
            time_zone (str | None): IANA name of the zone, such as "America/New_York". None if the text
                states no zone, or one which is not known.
            time_zone_text (str | None): The words of the text which state the zone.
        """
        super().__init__(name="", locale=locale, coords=coords, text=text)
        self.time = time
        self.time_zone = time_zone
        self.time_zone_text = time_zone_text

    def get_cite_value_parts(self) -> list[str]:
        return [str(self.time or ""), self.time_zone or self.time_zone_text or ""]

    def get_dictionary_values(self) -> dict:
        return {
            "tags": {
                "Extracted Entity Time": str(self.time or ""),
                "Extracted Entity Time Zone": self.time_zone or self.time_zone_text or "",
                "Extracted Entity Text": self.text,
            }
        }
