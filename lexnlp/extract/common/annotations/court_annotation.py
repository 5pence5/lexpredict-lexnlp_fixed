__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Sequence

from lexnlp.extract.common.annotations.text_annotation import TextAnnotation


class CourtAnnotation(TextAnnotation):
    """
    create an object of CourtAnnotation like
    cp = CourtAnnotation(name='name', coords=(0, 100), text='text text')
    """

    record_type = "court"

    def __init__(
        self,
        coords: tuple[int, int],
        locale: str = "en",
        name: str = "",
        text: str = "",
        jurisdiction: str = "",
        court_type: str = "",
        entity_id: int = 0,
        court_id: str = "",
        citation: str = "",
        start_date: str | None = None,
        end_date: str | None = None,
        candidate_ids: Sequence[str] = (),
    ):
        super().__init__(locale=locale, coords=coords, name=name, text=text)
        self.jurisdiction = jurisdiction
        self.court_type = court_type
        self.entity_id = entity_id  # reference to the dictionary of courts
        self.court_id = court_id  # stable id of the court, empty if the text doesn't identify one
        self.citation = citation  # abbreviation of the court in citations
        self.start_date = start_date  # ISO dates between which the court existed, as far as they are known
        self.end_date = end_date
        self.candidate_ids = tuple(candidate_ids)  # ids of the courts that the text may mean

    @property
    def is_ambiguous(self) -> bool:
        """Tell whether courts are known which fit the text, but the text doesn't decide between them."""
        return not self.court_id and bool(self.candidate_ids)

    def get_cite_value_parts(self) -> list[str]:
        parts = [self.name, self.jurisdiction or "", self.court_type or ""]
        return parts

    def get_dictionary_values(self) -> dict:
        ant = dict(
            tags={
                "Extracted Entity Court Name": self.name,
                "Extracted Entity Text": self.text,
                "Extracted Entity Court Type": self.court_type,
                "Extracted Entity Court Jurisdiction": self.jurisdiction,
            }
        )
        return ant

    def get_identity_values(self) -> dict[str, str | bool | list[str] | None]:
        """Get the values which identify the court; get_dictionary_values doesn't include them."""
        return {
            "Extracted Entity Court ID": self.court_id,
            "Extracted Entity Court Citation": self.citation,
            "Extracted Entity Court Start Date": self.start_date,
            "Extracted Entity Court End Date": self.end_date,
            "Extracted Entity Court Is Ambiguous": self.is_ambiguous,
            "Extracted Entity Court Candidate IDs": list(self.candidate_ids),
        }
