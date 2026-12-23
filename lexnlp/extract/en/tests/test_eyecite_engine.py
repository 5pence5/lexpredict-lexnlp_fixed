"""The windowed tokenizer must find what eyecite's own finds."""

import time

import pytest

pytest.importorskip("eyecite")

import eyecite
from eyecite.tokenizers import EXTRACTORS, AhocorasickTokenizer

from lexnlp.extract.en import eyecite_engine
from lexnlp.extract.en.eyecite_engine import WindowedTokenizer, find_citations

TEXTS = [
    "",
    "No citation here, only § 5 and Id. alone.",
    "Roe v. Wade, 410 U.S. 113, 153, 93 S. Ct. 705 (1973) (holding that ...). Id. at 155. See Roe, 410 U. S. at 160.",
    "See United States v. Smith, 100 F.Supp.2d 200, 205 n.3 (S.D.N.Y. 2000), aff'd, 5 F.3d 1 (2d Cir. 2001); 17 C.F.R. "
    "§ 240.10b-5; 42 U.S.C. §§ 1981-1983 & 1985; Mass. Gen. Laws ch. 93A, § 2; 114 Harv. L. Rev. 1024, 1030 (2001).",
    "Smith, supra, at 201; Adarand, 515 U.S., at 241; Bush v. Gore, 531 U.S. ___, 121 S. Ct. ____ (2000) ibid.",
    "In Foo v. Bar, 1 Wheat. 2, the Court, 22 U. S. (9 Wheat.) 1, held. 2010 WL 12345, at *3; 2020 IL App (1st) 1234-U.",
    "Smith v. Jones, 1 F.2d 3 (1st Cir. 1925).\nSmith at 5. Jones at 6. The Smith court said 2 Cal.4th 3 [4 Cal.Rptr.2d 5].",
    "vol. 12 F.3d 45§78 §§ §12-3 ¶ 7 id., at 5, IBID. ID. at 3 SUPRA note 5",
    "410" + " " * 300 + "U.S." + " " * 300 + "113 and 1 U.S." + "\n" * 200 + "3",
    "é — 410 U.S. 113 “quoted” 5 F.3d 6 🙂 7 F.3d 8",
]


class _ListOrderTokenizer(AhocorasickTokenizer):
    """eyecite collects extractors in a set, so its choice between equal tokens differs from run to run."""

    order = {id(extractor): number for number, extractor in enumerate(EXTRACTORS)}

    def get_extractors(self, text):
        return sorted(super().get_extractors(text), key=lambda extractor: self.order[id(extractor)])


def _describe_tokens(tokenizer, text):
    return [
        (index, type(token), token.data, token.start, token.end, token.groups)
        for index, token in tokenizer.tokenize(text)[1]
    ]


def _describe_citations(citations):
    return sorted(
        (citation.span(), citation.full_span(), citation.corrected_citation_full(), repr(citation.metadata))
        for citation in citations
    )


@pytest.mark.parametrize("text", TEXTS)
def test_tokens_equal_eyecite(text):
    assert _describe_tokens(WindowedTokenizer(), text) == _describe_tokens(_ListOrderTokenizer(), text)


@pytest.mark.parametrize("text", [*TEXTS[1:], " ".join(TEXTS)])
def test_citations_equal_eyecite(text):
    expected = eyecite.get_citations(text, tokenizer=_ListOrderTokenizer())
    assert _describe_citations(find_citations(text)) == _describe_citations(expected)


def test_empty_text():
    # eyecite raises
    assert find_citations("") == []


def test_comparison_can_fail(monkeypatch):
    text = "Roe v. Wade, 410 U.S. 113 (1973)"
    monkeypatch.setattr(eyecite_engine, "find_citations", lambda text: [])
    assert _describe_citations(eyecite_engine.find_citations(text)) != _describe_citations(eyecite.get_citations(text))


@pytest.mark.parametrize(
    "unit",
    [
        "1 U.S. ",
        "§",
        "§ ",
        "Id. ",
        "supra ",
        "(",
        "1 U.S. 1, ",
        "Smith v. Smith ",
        "_ ",
        "1 F.3d 2 (",
        "A v. B, 1 F.3d 2. ",
    ],
)
def test_time_grows_with_length(unit):
    def measure(count):
        times = []
        for _ in range(2):
            started = time.perf_counter()
            find_citations(unit * count)
            times.append(time.perf_counter() - started)
        return min(times)

    size = 1500
    measure(1)
    # quadratic time would be 64 times as long
    assert measure(size * 8) < 25 * measure(size) + 0.5
