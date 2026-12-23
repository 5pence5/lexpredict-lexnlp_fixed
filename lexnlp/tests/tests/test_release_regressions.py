"""Problems found while preparing the last release of the 2.x line."""

import nltk
import pytest

from lexnlp.extract.all_locales.identifiers import get_identifier_annotations
from lexnlp.extract.en.utils import NPExtractor
from lexnlp.utils.decorators import safe_failure


def test_phrase_extractor_leaves_nltk_unchanged():
    before = list(nltk.tokenize.TreebankWordTokenizer.PUNCTUATION)
    tokenize = NPExtractor().get_tokenizer()

    assert tokenize("Sold by LexNLP(TM) & Co.") == ["Sold", "by", "LexNLP", "(", "TM", ")", "&", "Co."]
    assert before == nltk.tokenize.TreebankWordTokenizer.PUNCTUATION


def test_safe_failure_hides_errors_but_not_interrupts():
    @safe_failure
    def fail(error):
        yield 1
        raise error

    assert list(fail(ValueError())) == [1]
    # Timeouts in servers are often raised as a BaseException, so that nothing swallows them.
    with pytest.raises(KeyboardInterrupt):
        list(fail(KeyboardInterrupt()))


def test_identifiers_can_be_found_by_locale() -> None:
    text = "Employer Identification Number: 12-3456789"
    assert [a.text for a in get_identifier_annotations("en-US", text)] == ["12-3456789"]
