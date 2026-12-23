__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from typing import Any

from lexnlp.extract.common.annotations.text_annotation import TextAnnotation


class CaseCitationAnnotation(TextAnnotation):
    """
    A citation in any form, with what it refers to.

    Attributes:
        kind: "full" (410 U.S. 113), "short" (410 U.S. at 120), "supra", "id" or "reference" (Roe at 120).
        source_type: "case", "law" or "journal", as far as the citation or its antecedent tells.
        full_coords: Position with the case name, court, year and parenthetical. ``coords`` covers the citation itself
            and its pin cite.
        citation: The citation with the usual spelling of its reporter, "410 U.S. 113".
        court: How the court is written, "9th Cir.".
        court_id: The court's id at CourtListener, "ca9".
        authority: Number of the cited document within the text. Parallel and later citations of it share the number.
            None if the citation could not be linked.
        antecedent: Index, in the same list, of the full citation that this one refers back to.
        unresolved_reason: Why a citation that refers back was not linked.
        embedded: Whether the citation stands in a parenthetical of another one, as in "(citing ...)".
    """

    record_type = "case_citation"

    def __init__(
        self,
        coords: tuple[int, int],
        locale: str = "en",
        text: str = "",
        kind: str = "full",
        source_type: str | None = "case",
        full_coords: tuple[int, int] | None = None,
        citation: str | None = None,
        volume: str | None = None,
        reporter: str | None = None,
        reporter_full_name: str | None = None,
        page: str | None = None,
        pin_cite: str | None = None,
        case_name: str | None = None,
        plaintiff: str | None = None,
        defendant: str | None = None,
        court: str | None = None,
        court_id: str | None = None,
        year: int | None = None,
        parenthetical: str | None = None,
        authority: int | None = None,
        antecedent: int | None = None,
        unresolved_reason: str | None = None,
        embedded: bool = False,
    ):
        super().__init__(name=case_name or "", locale=locale, coords=coords, text=text)
        self.kind = kind
        self.source_type = source_type
        self.full_coords = full_coords or coords
        self.citation = citation
        self.volume = volume
        self.reporter = reporter
        self.reporter_full_name = reporter_full_name
        self.page = page
        self.pin_cite = pin_cite
        self.case_name = case_name
        self.plaintiff = plaintiff
        self.defendant = defendant
        self.court = court
        self.court_id = court_id
        self.year = year
        self.parenthetical = parenthetical
        self.authority = authority
        self.antecedent = antecedent
        self.unresolved_reason = unresolved_reason
        self.embedded = embedded

    def get_cite_value_parts(self) -> list[str]:
        return [self.kind, self.citation or self.text or "", self.pin_cite or ""]

    def get_dictionary_values(self) -> dict[str, Any]:
        tags = {
            "Extracted Entity Text": self.text,
            "Extracted Entity Citation Kind": self.kind,
            "Extracted Entity Source Type": self.source_type,
            "Extracted Entity Citation": self.citation,
            "Extracted Entity Case Name": self.case_name,
            "Extracted Entity Pin Cite": self.pin_cite,
            "Extracted Entity Court": self.court,
            "Extracted Entity Court ID": self.court_id,
            "Extracted Entity Year": self.year,
            "Extracted Entity Parenthetical": self.parenthetical,
            "Extracted Entity Authority": self.authority,
            "Extracted Entity Antecedent": self.antecedent,
            "Extracted Entity Unresolved Reason": self.unresolved_reason,
        }
        return {"tags": {name: value for name, value in tags.items() if value is not None}}
