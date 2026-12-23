"""Copyright extraction for Spanish."""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

import regex as re

from lexnlp.extract.common.annotations.copyright_annotation import CopyrightAnnotation
from lexnlp.extract.common.copyrights.copyright_en_style_parser import CopyrightEnStyleParser
from lexnlp.extract.es.trademarks import ENTITY_SUFFIX_RE, LEGAL_FORM_PTN


class CopyrightEsParser(CopyrightEnStyleParser):
    # a phrase ends at a full stop or a wide gap, but not at those of "Telefónica S.L.U." or "Ed. Aranzadi"
    phrase_re = re.compile(
        rf"(?:(?<![\p{{L}}\p{{N}}]){LEGAL_FORM_PTN}(?=[\s,;)]|$)|(?<!\w)(?:Ed|Cía|Hnos|Dr|Dra|Inc|Corp|Ltd)\.(?=\s\p{{Lu}})"
        r"|(?!\s{50})[^\n.;!?]|\.(?=\w))++"
    )
    ends_in_legal_form_re = re.compile(rf"(?<![\p{{L}}\p{{N}}]){LEGAL_FORM_PTN}(?=\s++(?!de\s)\p{{L}})")
    rights_re = re.compile(
        r"[\s.,;]*+\b(?:todos\s++los\s++derechos(?:\s++reservados)?|reservados\s++todos\s++los\s++derechos)\W*+$",
        re.IGNORECASE,
    )

    @classmethod
    def extract_phrases_with_coords(cls, sentence: str) -> list[tuple[str, int, int]]:
        phrases: list[tuple[str, int, int]] = []
        for match in cls.phrase_re.finditer(sentence):
            start, end = match.span()
            if "©" in match.group() or "(" in match.group() or "opyright" in match.group():
                # "© 2020 Iberia S.A. es una empresa": the name ends with its legal form
                legal_form = cls.ends_in_legal_form_re.search(sentence, start, end)
                if legal_form and legal_form.group().endswith("."):
                    phrases.append((sentence[start : legal_form.end()], start, legal_form.end()))
                    start = legal_form.end()
                elif rights := cls.rights_re.search(sentence, start, end):
                    end = rights.start()
            phrases.append((sentence[start:end], start, end))
        return phrases

    @classmethod
    def derive_company_name(cls, ant: CopyrightAnnotation, phrase: str) -> None:
        company = ENTITY_SUFFIX_RE.match(ant.name)
        if company:
            ant.company = company.group("full")
            return
        super().derive_company_name(ant, phrase)


def get_copyright_annotations(text: str, return_sources=False) -> Generator[CopyrightAnnotation]:
    for ant in CopyrightEsParser.get_copyright_annotations(text, return_sources):
        ant.locale = "es"
        yield ant


def get_copyright_annotation_list(text: str, return_sources=False) -> list[CopyrightAnnotation]:
    return list(get_copyright_annotations(text, return_sources))


def get_copyrights(text: str, return_sources=False) -> Generator[dict]:
    for ant in get_copyright_annotations(text, return_sources):
        yield ant.to_dictionary()


def get_copyright_list(text: str, return_sources=False) -> list[dict]:
    return list(get_copyrights(text, return_sources))
