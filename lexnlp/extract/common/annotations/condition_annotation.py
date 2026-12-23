__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from lexnlp.extract.common.annotations.text_annotation import TextAnnotation


class ConditionAnnotation(TextAnnotation):
    """
    create an object of ConditionAnnotation like
    cp = ConditionAnnotation(name='name', coords=(0, 100), text='text text')
    """

    record_type = "condition"

    def __init__(
        self,
        coords: tuple[int, int],
        locale: str = "en",
        text: str | None = None,
        condition: str | None = None,
        pre: str | None = None,
        post: str | None = None,
        kind: str | None = None,
        cue_coords: tuple[int, int] | None = None,
        clause: str | None = None,
        clause_coords: tuple[int, int] | None = None,
        governed: str | None = None,
        governed_coords: tuple[int, int] | None = None,
    ):
        """
        Initialize a ConditionAnnotation for a text span with an associated condition and optional surrounding text.

        Parameters:
            coords (tuple[int, int]): Start and end character indices of the annotated span.
            locale (str): Locale identifier for the annotation (default 'en').
            text (str | None): Text covered by the annotation, if available.
            condition (str | None): Extracted condition associated with the span.
            pre (str | None): Text immediately preceding the condition, if any.
            post (str | None): Text immediately following the condition, if any.
            kind (str | None): "condition", "exception", "override" or "temporal".
            cue_coords (tuple[int, int] | None): Position of the trigger phrase alone.
            clause (str | None): What the trigger introduces, "the Tenant fails to pay" for "if".
            clause_coords (tuple[int, int] | None): Position of ``clause``.
            governed (str | None): What depends on the clause, "the Landlord may terminate".
            governed_coords (tuple[int, int] | None): Position of ``governed``.
        """
        super().__init__(name="", locale=locale, coords=coords, text=text)
        self.condition = condition
        self.pre = pre
        self.post = post
        self.kind = kind
        self.cue_coords = cue_coords
        self.clause = clause
        self.clause_coords = clause_coords
        self.governed = governed
        self.governed_coords = governed_coords

    def get_cite_value_parts(self) -> list[str]:
        parts = [self.condition or "", self.pre or "", self.post or ""]
        return parts

    def get_dictionary_values(self) -> dict:
        tags = {
            "Extracted Entity Condition": self.condition,
            "Extracted Entity Pre": self.pre,
            "Extracted Entity Post": self.post,
        }
        for name in ("kind", "clause", "governed"):
            value = getattr(self, name)
            if value:
                tags[f"Extracted Entity {name.title()}"] = value
        return {"tags": tags}
