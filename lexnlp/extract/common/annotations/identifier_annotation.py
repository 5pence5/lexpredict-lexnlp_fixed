__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from typing import Any

from lexnlp.extract.common.annotations.text_annotation import TextAnnotation


class IdentifierAnnotation(TextAnnotation):
    """
    create an object of IdentifierAnnotation like
    cp = IdentifierAnnotation(coords=(6, 15), identifier_type='cusip', text='037833100', value='037833100')
    """

    record_type = "identifier"

    def __init__(
        self,
        coords: tuple[int, int],
        locale: str = "en",
        text: str | None = None,
        identifier_type: str = "",
        value: str | None = None,
        check: str = "none",
        context: str = "",
        confidence: str = "low",
        reason: str = "",
    ):
        """
        Create an IdentifierAnnotation for a number or code that names a person, account, security or filing.

        Parameters:
            coords (tuple[int, int]): Start and end character offsets within the source text.
            locale (str): Locale code for the annotation (default 'en').
            text (str | None): The identifier as written.
            identifier_type (str): One of lexnlp.extract.en.identifiers.IDENTIFIER_TYPES.
            value (str | None): The identifier in its normal form.
            check (str): 'passed', 'failed', or 'none' if this type has no check digit.
            context (str): The label that supports the type, as written, or an empty string.
            confidence (str): 'high', 'medium' or 'low'; see lexnlp.extract.en.identifiers.
            reason (str): Why the identifier was accepted.
        """
        super().__init__(name=identifier_type, locale=locale, coords=coords, text=text)
        self.identifier_type = identifier_type
        self.value = value
        self.check = check
        self.context = context
        self.confidence = confidence
        self.reason = reason

    def get_cite_value_parts(self) -> list[str]:
        return [self.identifier_type, self.value or ""]

    def get_dictionary_values(self) -> dict:
        return {
            "tags": {
                "Extracted Entity Identifier Type": self.identifier_type,
                "Extracted Entity Value": self.value or "",
                "Extracted Entity Text": self.text,
                "Extracted Entity Check": self.check,
                "Extracted Entity Context": self.context,
                "Extracted Entity Confidence": self.confidence,
                "Extracted Entity Reason": self.reason,
            }
        }

    def to_dictionary_legacy(self) -> dict[str, Any]:
        return {
            "location_start": self.coords[0],
            "location_end": self.coords[1],
            "type": self.identifier_type,
            "text": self.text,
            "value": self.value,
            "check": self.check,
            "context": self.context,
            "confidence": self.confidence,
            "reason": self.reason,
        }
