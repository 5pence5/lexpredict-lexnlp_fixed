from lexnlp.extract.common.annotations.text_annotation import TextAnnotation


class PersonAnnotation(TextAnnotation):
    """
    A person's name and its position. ``title`` holds "Mr." and the like, which lie outside ``coords``.
    """

    record_type = "person"

    def __init__(
        self,
        coords: tuple[int, int],
        locale: str = "en",
        text: str = "",
        name: str = "",
        title: str | None = None,
    ) -> None:
        super().__init__(name=name, locale=locale, coords=coords, text=text)
        self.title = title

    def get_cite_value_parts(self) -> list[str]:
        return [self.name]

    def get_dictionary_values(self) -> dict:
        values = {"tags": {"Extracted Entity Name": self.name, "Extracted Entity Text": self.text}}
        if self.title:
            values["tags"]["Extracted Entity Title"] = self.title
        return values
