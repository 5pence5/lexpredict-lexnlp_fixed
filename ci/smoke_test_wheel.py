"""Extract real text with an installed LexNLP, using only what its wheel contains.

Run it with the Python of a clean environment, from outside the repository, so
that a missing data file or a dependency release that breaks the bundled models
fails here and not on a user's machine. Nothing here needs downloaded NLTK data.
"""

import datetime
import pathlib

import lexnlp
from lexnlp.extract.de.dates import get_date_list as get_german_dates
from lexnlp.extract.en.citations import get_citation_list
from lexnlp.extract.en.conditions import get_condition_list
from lexnlp.extract.en.contracts.predictors import ProbabilityPredictorIsContract
from lexnlp.extract.en.dates import get_dates_list
from lexnlp.extract.en.entities.person_names import find_person_names
from lexnlp.extract.en.places import find_places
from lexnlp.nlp.en.segments.pages import get_pages
from lexnlp.nlp.en.segments.paragraphs import get_paragraphs
from lexnlp.nlp.en.segments.sections import get_sections
from lexnlp.nlp.en.segments.sentences import get_sentence_list
from lexnlp.nlp.en.segments.titles import get_titles

TEXT = """CREDIT AGREEMENT

This Agreement is made on June 1, 2024 between the parties.

ARTICLE 1. DEFINITIONS

The Borrower shall pay $5,000 if the Closing occurs. Interest accrues at 5.5 percent per year.

ARTICLE 2. TERM

This Agreement ends on May 31, 2029.
"""


def main() -> None:
    package = pathlib.Path(lexnlp.__file__).resolve()
    if package.parent == pathlib.Path(__file__).resolve().parents[1] / "lexnlp":
        raise SystemExit(f"Not testing the installed wheel: lexnlp was imported from {package}")

    assert datetime.date(2024, 6, 1) in get_dates_list(TEXT)
    assert [d["value"].date() for d in get_german_dates("Der Vertrag endet am 31. Mai 2029.", None)] == [
        datetime.date(2029, 5, 31)
    ]
    assert [c[0] for c in get_citation_list("See Roe v. Wade, 410 U.S. 113 (1973).")] == [410]
    # These read the bundled name and place lists.
    assert [p.text for p in find_person_names('and Orla Hartmann (the "Executive")')] == ["Orla Hartmann"]
    assert [p.country for p in find_places("The plant is in Goshen, Indiana.")] == ["US", "US"]
    assert len(get_condition_list(TEXT)) == 1
    assert len(get_sentence_list(TEXT)) >= 4
    assert ProbabilityPredictorIsContract().is_contract(TEXT * 3) in {True, False}
    # These run the bundled tree models. ``list`` surfaces a model that cannot be read.
    assert list(get_paragraphs(TEXT))
    assert list(get_titles(TEXT)) == ["CREDIT AGREEMENT"]
    # So short a text may rightly have no page break or section to report.
    list(get_pages(TEXT))
    list(get_sections(TEXT))
    print(f"LexNLP {lexnlp.__version__} works from {package.parent}")


if __name__ == "__main__":
    main()
