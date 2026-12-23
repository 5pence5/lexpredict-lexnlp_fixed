__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from lexnlp.extract.common.annotations.text_annotation import TextAnnotation


class DefinitionAnnotation(TextAnnotation):
    """
    create an object of DefinitionAnnotation like
    cp = DefinitionAnnotation(name='name', coords=(0, 100), text='text text')
    """

    record_type = "definition"

    def __init__(
        self,
        coords: tuple[int, int],
        locale: str = "en",
        name: str = "",
        text: str | None = None,
        kind: str | None = None,
        definition: str | None = None,
        definition_coords: tuple[int, int] | None = None,
        aliases: tuple[str, ...] = (),
        scope: str | None = None,
    ):
        """
        Initialize a DefinitionAnnotation with a character-span, locale, name, and optional extracted text.

        Parameters:
            coords (tuple[int, int]): (start, end) character offsets for the annotation span.
            locale (str): Locale code for the annotation (e.g., 'en').
            name (str): Label or name of the definition.
            text (str | None): Extracted text for the definition; when falsy, the `name` is used as a fallback.
            kind (str | None): "means" when the meaning follows the term, "reference" when it is in another
                place, "inline" when the term is a label for the words before it. None when it is not known.
            definition (str | None): What the term means, or the place which says so for a "reference".
            definition_coords (tuple[int, int] | None): (start, end) character offsets of ``definition``.
            aliases (tuple[str, ...]): Other terms which are given a meaning in the same breath.
            scope (str | None): Where the definition applies, "this Section 5", if the text limits it.
        """
        super().__init__(name=name, locale=locale, coords=coords, text=text)
        self.kind = kind
        self.definition = definition
        self.definition_coords = definition_coords
        self.aliases = aliases
        self.scope = scope

    def get_cite_value_parts(self) -> list[str]:
        return [self.name]

    # pylint: disable=unused-argument
    def get_extracted_text(self, full_text: str) -> str:
        return self.text

    def get_dictionary_values(self) -> dict:
        tags = {"Extracted Entity Definition Name": self.name, "Extracted Entity Text": self.text or self.name}
        if self.kind:
            tags["Extracted Entity Definition Kind"] = self.kind
        if self.definition:
            tags["Extracted Entity Definition"] = self.definition
        if self.scope:
            tags["Extracted Entity Definition Scope"] = self.scope
        return {"tags": tags}
