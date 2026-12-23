__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from lexnlp.extract.common.annotations.text_annotation import TextAnnotation


class ConstraintAnnotation(TextAnnotation):
    """
    create an object of ConstraintAnnotation like
    cp = ConstraintAnnotation(name='name', coords=(0, 100), text='text text')
    """

    record_type = "constraint"

    def __init__(
        self,
        coords: tuple[int, int],
        locale: str = "en",
        constraint: str | None = None,
        pre: str | None = None,
        post: str | None = None,
        text: str | None = None,
        cue_coords: tuple[int, int] | None = None,
        operator: str | None = None,
        value: str | None = None,
        value_coords: tuple[int, int] | None = None,
        value_type: str | None = None,
    ):
        """
        Create a ConstraintAnnotation with character offsets, locale, and optional constraint components.

        Parameters:
            coords (tuple[int, int]): Start and end character offsets of the annotation.
            locale (str): Language locale identifier (default 'en').
            constraint (str | None): Extracted constraint text for the annotation, if any.
            pre (str | None): Text immediately preceding the constraint, if available.
            post (str | None): Text immediately following the constraint, if available.
            text (str | None): Full annotated text fragment assigned to the annotation's text attribute.
            cue_coords (tuple[int, int] | None): Position of the constraint phrase alone.
            operator (str | None): ">=", "<=", ">", "<" or "==". None when the phrase limits nothing.
            value (str | None): The limit as written, "thirty (30) days".
            value_coords (tuple[int, int] | None): Position of ``value``.
            value_type (str | None): "duration", "money", "percent", "date", "number", "event" or "other".
        """
        super().__init__(name="", locale=locale, coords=coords, text=text)
        self.constraint = constraint
        self.pre = pre
        self.post = post
        self.cue_coords = cue_coords
        self.operator = operator
        self.value = value
        self.value_coords = value_coords
        self.value_type = value_type

    def get_cite_value_parts(self) -> list[str]:
        parts = [self.constraint or "", self.pre or "", self.post or ""]
        return parts

    def get_dictionary_values(self) -> dict:
        tags = {
            "Extracted Entity Constraint": self.constraint,
            "Extracted Entity Pre": self.pre,
            "Extracted Entity Post": self.post,
        }
        if self.operator:
            tags["Extracted Entity Operator"] = self.operator
            tags["Extracted Entity Value"] = self.value
            tags["Extracted Entity Value Type"] = self.value_type
        return {"tags": tags}
