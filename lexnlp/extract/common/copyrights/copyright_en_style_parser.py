"""Copyright extraction for English using NLTK and NLTK pre-trained maximum entropy classifier.

This module implements basic Copyright extraction functionality in English relying on the pre-trained
NLTK functionality, including POS tagger and NE (fuzzy) chunkers.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import string
from collections.abc import Generator

import regex as re

from lexnlp.extract.common.annotations.copyright_annotation import CopyrightAnnotation


class CopyrightEnStyleParser:
    reg_company_name = re.compile(r"[\p{Lu}]+[\p{L}\s]*(?:(?<=(?<!\p{L})\p{Lu})(?:\.\p{Lu})+\.?)?", re.UNICODE)

    reg_valid_company_name = re.compile(r"\p{L}[\p{L}\s,]+", re.UNICODE)

    year_ptn = r"(\d{4}(?:\s*[-,–]\s*\d{4})?)"
    year_ptn_re = re.compile(year_ptn + "$")

    copyright_ptn = rf"((Copyright\W\s*|\(\s*[Cc]\s*\)\s*|©)+\s*{year_ptn}?\s*(.+))"
    copyright_ptn_re = re.compile(copyright_ptn)

    # "Foo Corp. All rights reserved.": the first word of the next sentence is not a part of the name
    all_rights_re = re.compile(r"[\s.,;]*\bAll(?:\s+rights(?:\s+reserved)?)?\W*$", re.IGNORECASE)
    rights_reserved_re = re.compile(r"\s*(?:rights\b|reserved\b|$|\W+$)", re.IGNORECASE)
    dotted_initials_re = re.compile(r"(?<!\p{L})\p{L}(?:\.\s?\p{L})+$")

    copyright_dates_re = re.compile(r"\d{2,}")

    @staticmethod
    def get_copyrights(text: str, return_sources: bool = False) -> Generator[CopyrightAnnotation]:
        for ant in CopyrightEnStyleParser.get_copyright_annotations(text, return_sources):
            if return_sources:
                yield ant.sign, ant.date, ant.name, ant.text
            else:
                yield ant.sign, ant.date, ant.name

    @classmethod
    def extract_phrases_with_coords(cls, sentence: str) -> list[tuple[str, int, int]]:
        raise NotImplementedError()

    @classmethod
    def get_copyright_annotations(cls, text: str, return_sources=False) -> Generator[CopyrightAnnotation]:
        """
        Find copyright in text.
        :param text:
        :param return_sources:
        :return:
        """
        # Iterate through sentences
        if not cls.copyright_ptn_re.search(text):
            return

        tagged_phrases = cls.extract_phrases_with_coords(text)

        for phrase, phrase_start, phrase_end in tagged_phrases:
            for match in cls.copyright_ptn_re.finditer(phrase):  # type: re.Match
                cp_text, cp_sign, cp_date, cp_name = match.groups()

                # TODO: catch in the general regex
                if not cp_date:
                    cp_date_at_end = cls.year_ptn_re.search(cp_name)
                    if cp_date_at_end:
                        cp_date = cp_date_at_end.group()
                        cp_name = re.sub(rf"{cp_date}$", "", cp_name)

                start, end = match.span()
                all_rights = cls.all_rights_re.search(cp_name)
                if all_rights and cls.rights_reserved_re.match(text, min(phrase_end, phrase_start + end)):
                    removed = len(cp_name) - all_rights.start()
                    # keep the full stop of "Corp." within the found text
                    if cp_name[all_rights.start()] == ".":
                        removed -= 1
                    cp_name = cp_name[: len(cp_name) - removed]
                    cp_text = cp_text[: len(cp_text) - removed]
                    end -= removed
                if end > (phrase_end - phrase_start):
                    end = phrase_end - phrase_start
                start += phrase_start
                end += phrase_start
                ant = CopyrightAnnotation(
                    coords=(start, end),
                    sign=cp_sign.strip(),
                    date=cp_date,
                    name=cls.clean_name(cp_name),
                )

                if return_sources:
                    ant.text = cp_text.strip()
                cls.split_copyright_date(ant)
                cls.derive_company_name(ant, phrase)
                yield ant

    @classmethod
    def clean_name(cls, name: str) -> str:
        """Strip the punctuation around a name, but not the last full stop of "Acme S.A."."""
        cleaned = name.strip(string.punctuation + string.whitespace)
        if cls.dotted_initials_re.search(cleaned) and f"{cleaned}." in name:
            cleaned += "."
        return cleaned

    @classmethod
    def derive_company_name(cls, ant: CopyrightAnnotation, phrase: str) -> None:
        if ant.company:
            ant.company = ant.company.strip(" ,;-(:")
            if cls.reg_valid_company_name.search(ant.company):
                return
            ant.company = ""
        possible_names = [n.group(0) for n in cls.reg_company_name.finditer(ant.name)]
        if not possible_names:
            possible_names = [n.group(0) for n in cls.reg_company_name.finditer(phrase)]
        if possible_names:
            ant.company = cls.take_best_company_name(possible_names)
            ant.company = ant.company.strip(" ,;-(:")

    @classmethod
    def take_best_company_name(cls, names: list[str]) -> str:
        # e.g., ['Huawei', 'permiten que más']
        for name in names:
            if cls.reg_company_name.search(name):
                return name
        return names[0]

    @classmethod
    def split_copyright_date(cls, ant: CopyrightAnnotation) -> None:
        if not ant.date:
            return
        years = [int(y.group()) for y in cls.copyright_dates_re.finditer(ant.date)]
        if len(years) == 2:
            if 10000 > years[0] > 100 and years[1] >= years[0]:
                ant.year_start = years[0]
                ant.year_end = years[1]
                return

        if len(years) == 1 and 10000 > years[0] > 100:
            ant.year_start = years[0]
