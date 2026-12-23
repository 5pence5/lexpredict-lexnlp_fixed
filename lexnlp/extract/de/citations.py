"""References to gazettes and parliamentary papers in German text.

* Germany: "BGBl. I S. 2477", "BGBl. 2002 I S. 738", "BGBl I 2021, 3436", "BGBl. 2023 I Nr. 45", "RGBl.", the gazettes of
  the states, "BAnz AT 12.03.2019 B1", "BT-Drs. 19/1234", "BR-Drs. 123/20" and the short form of the federal statute
  database, "v. 22.12.2023 I Nr. 411". Since 2023 the Federal Law Gazette is published electronically and quoted by its
  number instead of a page.
* Austria: "BGBl. I Nr. 100/2018", "BGBl. Nr. 194/1961", "BGBl I 2018/100", "LGBl. Nr. 12/2019", "RGBl. Nr. 142/1867",
  "JGS Nr. 946/1811".
* Switzerland: "SR 220", "AS 2011 725", "BBl 2017 1234".
* European Union: "ABl. L 119 vom 4.5.2016, S. 1", "ABl. 2014, L 78, S. 6", "ABl. L, 2024/1689, 12.7.2024".
* ECLI, which ``court_citations`` reports too.

The provision and the date before a German gazette belong to the reference: "Artikel 2 des Gesetzes vom 20. Juli 2017
(BGBl. I S. 2789)". Decisions are in ``court_citations``.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator

import regex as re

from lexnlp.extract.common.annotations.citation_annotation import CitationAnnotation
from lexnlp.extract.common.annotations.text_annotation import TextAnnotation


class DeCitationParser:
    # Gazettes whose references have the parts of BGBl
    GAZETTES = {
        "BGBl": "Bundesgesetzblatt",
        "RGBl": "Reichsgesetzblatt",
        "StGBl": "Staatsgesetzblatt",
        "JGS": "Justizgesetzsammlung",
        "LGBl": "Landesgesetzblatt",
        "GVBl": "Gesetz- und Verordnungsblatt",
        "GVOBl": "Gesetz- und Verordnungsblatt",
        "GV": "Gesetz- und Verordnungsblatt",
        "GBl": "Gesetzblatt",
        "GMBl": "Gemeinsames Ministerialblatt",
        "BAnz": "Bundesanzeiger",
        "SR": "Systematische Sammlung des Bundesrechts",
        "AS": "Amtliche Sammlung des Bundesrechts",
        "BBl": "Bundesblatt",
        "ABl": "Amtsblatt der Europäischen Union",
        "BT-Drs": "Bundestagsdrucksache",
        "BR-Drs": "Bundesratsdrucksache",
        "ECLI": "European Case Law Identifier",
    }

    DATE_PTN = r"\d{1,2}\.\s{0,2}(?:\d{1,2}\.|\p{L}{3,9}\.?)\s{0,2}\d{4}"
    YEAR_PTN = r"(?:18|19|20)\d\d"

    # "Artikel 2 Absatz 1 Satz 1 Nr. 1 bis 3 Buchstabe b und c des Gesetzes vom 2. Januar 2002, "
    LEAD_PTN = rf"""
    (?:
    (?:
    (?:Artikel|Art\.)\s(?P<article>\d+)[a-z]?
    (?:
    \sSatz\s(?P<sentence>\d+)
    |\s(?:Nummer|Nr\.)\s(?P<number>\d+(?:\s?(?:und|bis|,)\s\d+)*)
    |\s(?:Absatz(?:es)?|Abs\.)\s(?P<paragraph>\d+(?:\s(?:und|bis)\s\d+)*)
    |\sUnterabsatz(?:es)?\s(?P<subparagraph>\d+(?:\sund\s\d+)*)
    |\s(?:Buchstabe|Buchst\.)\s(?P<letter>\w{{1,2}}(?:\s(?:und|bis)\s\w{{1,2}}(?!\w))*)
    ){{0,8}}
    \s(?:des\sGesetzes|der\sVerordnung|des\sBundesgesetzes|G|V)\s
    )?
    (?:vom|v\.)\s(?P<date>{DATE_PTN}),?\s
    )
    """

    PAGES_PTN = rf"(?P<page>\d{{1,5}}(?:\s?[—–-]\s?\d{{1,5}})?)(?:\s\((?P<year>{YEAR_PTN})\))?(?:,\s(?P<page>\d{{1,5}})(?!\d|\.\d|/|\.\s?\p{{Lu}}))*"

    # What follows the name of the gazette
    PLACE_PTN = rf"""
    (?:
      (?:(?P<part>I{{1,3}})\s?)?(?:Nr\.\s?)?(?P<issue>\d{{1,3}})/(?P<year>{YEAR_PTN})
    | (?:(?P<part>I{{1,3}})\s?)?(?:Nr\.\s?)?(?P<year>{YEAR_PTN})/(?P<issue>\d{{1,3}})
    | (?P<part>I{{1,3}})\s?,?\s(?P<year>{YEAR_PTN}),?\s(?:Nr\.\s(?P<issue>\d{{1,4}})(?:,?\sS\.\s{PAGES_PTN})?|(?:S\.\s?)?{PAGES_PTN})
    | (?P<year>{YEAR_PTN}),?\s?(?:(?P<part>I{{1,3}})\s?,?\s?)?
        (?:(?:Nr\.|Nummer)\s(?P<issue>\d{{1,4}})(?:,?\sS\.\s?{PAGES_PTN})?|S\.\s?{PAGES_PTN})
    | (?P<year>{YEAR_PTN}),\s{PAGES_PTN}
    | (?P<year>{YEAR_PTN})\s(?P<part>I{{1,3}}),?\s{PAGES_PTN}
    | S\.\s?(?P<page>\d{{1,5}})/(?P<year>{YEAR_PTN})
    | (?:(?P<part>I{{1,3}})\s)?(?:Nr\.\s(?P<issue>\d{{1,4}}),?\s)?S\.\s?{PAGES_PTN}
    )
    """

    CITATION_PTN = rf"""
    (?<!\w)
    {LEAD_PTN}?
    (?P<open>\()?
    (?:(?:Nds\.|Hess\.|Sächs\.|Thür\.|Bay\.|Brem\.|Hmb\.|d)\s?)?
    (?P<reporter>(?i:BGBl)|RGBl|StGBl|JGS|LGBl|(?:Hmb|Sächs|Bay|Nds|Thür)?GVBl|GVOBl|GBl|GMBl|GV)(?!\w)\.?
    (?:\s(?:NRW|NW|M-V|Schl\.-H\.|LSA|BW|Bln|für\sBerlin|(?:für\s)?(?:Tirol|Wien|Kärnten|Salzburg|Vorarlberg|Burgenland|Steiermark)|
        (?:für\s)?(?:Ober|Nieder)österreich|Stmk|OÖ|NÖ|Bgld|Tir|Vlbg|Sbg))?\.?
    (?:,\s|\s){PLACE_PTN}
    (?P<close>\))?
    (?![\w/]|\.\d)
    """
    # "BGBl. I S. 42, 2909; 2003 I S. 738": the gazette is not named again
    SECOND_CITATION_PTN = rf"(?P<gap>;\s)(?P<text>(?P<year>{YEAR_PTN})\s(?P<part>I{{1,3}})\s(?:S\.\s{PAGES_PTN}|Nr\.\s(?P<issue>\d{{1,4}})))(?![\w/])"
    # "Zuletzt geändert durch Art. 1 G v. 22.12.2023 I Nr. 411"
    SHORT_CITATION_PTN = (
        rf"(?<!\w){LEAD_PTN}(?P<part>I{{1,3}})\s(?:Nr\.\s(?P<issue>\d{{1,4}})|(?P<page>\d{{1,5}})(?!/))(?![\w]|[.,]\d)"
    )
    EU_PTN = rf"""
    (?<!\w)(?P<reporter>ABl)\.?\s?(?:\s?(?:der\s)?(?:EU|EG|EWG|EGKS|Europäischen\s(?:Union|Gemeinschaften))\.?,?\s)?
    (?:(?:Nr\.\s)?(?:(?P<year>{YEAR_PTN}),?\s)?(?:Nr\.\s)?(?P<part>[LC])
        (?:\s?(?P<issue>\d{{1,3}})(?:[A-Z](?![\w.]))?(?!\d|/\d{{4}})
            (?:/(?P<page>\d{{1,5}})|,?\s(?:vom|v\.)\s(?P<date>{DATE_PTN})(?:,?\sS\.\s?(?P<page>\d{{1,5}}(?:[-–]\d{{1,5}})?))?
            |\s?\((?P<year>{YEAR_PTN})\)(?:,?\sS\.\s?(?P<page>\d{{1,5}}))?|,?\sS\.\s?(?P<page>\d{{1,5}}(?:[-–]\d{{1,5}})?))?
        |,?\s(?P<year>{YEAR_PTN})/(?P<issue>\d{{1,5}})(?:,?\s(?:vom\s)?(?P<date>{DATE_PTN}))?)
    )(?![\w/]|\.\d)
    """
    OTHER_PTN = rf"""
    (?<![\w-])(?:
      (?P<reporter>SR)\s(?P<issue>\d{{1,3}}(?:\.\d{{1,4}}){{1,5}}|\d{{3}})
    | (?P<reporter>AS|BBl)\s(?P<year>{YEAR_PTN})\s(?P<part>I{{1,3}}\s)?(?P<page>\d{{1,5}})
    | (?P<reporter>BAnz)\.?\s(?:AT\s(?P<date>\d\d\.\d\d\.\d{{4}})\s(?P<issue>[BVT]\d{{1,3}})|(?:Nr\.\s(?P<issue>\d{{1,3}}[a-z]?)
        (?:\s(?:vom|v\.)\s(?P<date>{DATE_PTN}))?,?\s)?(?:(?P<year>{YEAR_PTN}),?\s)?S\.\s?(?P<page>\d{{1,5}}))
    | (?P<reporter>(?:BT|BR)-(?:Drucksachen?|Drucks\.?|Drs\.?|Dr\.)|Bundes(?:tags|rats)-?[Dd]rucksachen?)\s(?:Nr\.\s)?
        (?P<issue>\d{{1,4}}/\d{{1,5}})
        (?:\s\(neu\))?(?:,?\sS\.\s?(?P<page>\d{{1,4}}))?
    | (?P<reporter>ECLI):[A-Z]{{2}}:[A-Z0-9]{{1,7}}:(?P<year>\d{{4}}):[A-Z0-9](?:[A-Z0-9.]{{0,23}}[A-Z0-9])?
    )(?![\w/]|\.\d)
    """

    CITATION_PTN_RE = re.compile(CITATION_PTN, re.VERBOSE)
    SECOND_CITATION_PTN_RE = re.compile(SECOND_CITATION_PTN)
    SHORT_CITATION_PTN_RE = re.compile(SHORT_CITATION_PTN, re.VERBOSE)
    EU_PTN_RE = re.compile(EU_PTN, re.VERBOSE)
    OTHER_PTN_RE = re.compile(OTHER_PTN, re.VERBOSE)

    @classmethod
    def get_citation_annotations(cls, text: str) -> Generator[CitationAnnotation]:
        """Yield the references in the order of the text; they don't overlap."""
        found = []
        for match in cls.CITATION_PTN_RE.finditer(text):
            start, end = match.span()
            reporter = match.group("reporter")
            if match.group("open") and not match.group("date"):
                # the brackets are around the reference and not a part of it
                start = match.end("open")
                end -= bool(match.group("close"))
            elif match.group("close") and not match.group("open"):
                end -= 1
            if reporter == "GV" and not re.match(r"GV\.?\s(?:NRW|NW|S\.|I)", text[match.start("reporter") :]):
                continue
            found.append((start, end, match, reporter))
            position = match.end()
            while second := cls.SECOND_CITATION_PTN_RE.match(text, position):
                position = second.end()
                found.append((*second.span("text"), second, reporter))
        found += [(*match.span(), match, "BGBl") for match in cls.SHORT_CITATION_PTN_RE.finditer(text)]
        for pattern in (cls.EU_PTN_RE, cls.OTHER_PTN_RE):
            found += [(*match.span(), match, match.group("reporter")) for match in pattern.finditer(text)]
        found.sort(key=lambda f: (f[0], -f[1]))
        end = 0
        for item in found:
            if item[0] >= end:
                end = item[1]
                yield cls._get_annotation(text, *item)

    @classmethod
    def _get_annotation(cls, text: str, start: int, end: int, match: re.Match, reporter: str) -> CitationAnnotation:
        capture = match.capturesdict()

        def get(name: str) -> str:
            return ", ".join(capture.get(name, ()))

        if reporter.startswith(("BT", "Bundestag")):
            reporter = "BT-Drs"
        elif reporter.startswith(("BR", "Bundesrat")):
            reporter = "BR-Drs"
        elif reporter.lower() == "bgbl":
            reporter = "BGBl"
        annotation = CitationAnnotation(
            coords=(start, end),
            text=text[start:end],
            paragraph=get("paragraph"),
            subparagraph=get("subparagraph"),
            letter=get("letter"),
            date=get("date"),
            part=get("part").strip(),
            reporter=reporter,
            reporter_full_name=cls.GAZETTES[reporter if reporter in cls.GAZETTES else "GVBl"],
            locale="de",
        )
        annotation.article = TextAnnotation.get_int_value(get("article"))
        annotation.number = TextAnnotation.get_int_value(get("number"))
        annotation.sentence = TextAnnotation.get_int_value(get("sentence"))
        annotation.issue = get("issue")
        for name, text_name, value in (
            ("page", "page_range", get("page")),
            ("volume", "volume_str", get("number") or get("issue")),
            ("year", "year_str", get("year")),
        ):
            number = TextAnnotation.get_int_value(value)
            if number:
                setattr(annotation, name, number)
            else:
                setattr(annotation, text_name, value)
        return annotation


def get_citation_annotations(text: str) -> Generator[CitationAnnotation]:
    """
    Yield references to gazettes. ``reporter`` is the abbreviation of the gazette without its period, ``part`` its part or
    series ("I", "L"), ``page`` or ``page_range``, ``year`` and ``issue``, the number as text ("45", "19/1234", "831.10").
    """
    yield from DeCitationParser.get_citation_annotations(text)


def get_citation_annotation_list(text: str) -> list[CitationAnnotation]:
    return list(get_citation_annotations(text))


def get_citations(text: str) -> Generator[dict]:
    """
    Yield the references as dictionaries. ``number`` is the number of a provision ("Nr. 1 bis 3") or, if there is none,
    the number of the gazette ("BGBl. 2023 I Nr. 45").
    """
    for ant in get_citation_annotations(text):
        yield dict(
            location_start=ant.coords[0],
            location_end=ant.coords[1],
            text=ant.text,
            article=str(ant.article) if ant.article else "",
            number=str(ant.volume) if ant.volume else ant.volume_str,
            sentence=str(ant.sentence) if ant.sentence else "",
            date=ant.date,
            page=str(ant.page) if ant.page else ant.page_range,
            year=str(ant.year) if ant.year else ant.year_str,
            letter=ant.letter,
            paragraph=ant.paragraph,
            subparagraph=ant.subparagraph,
            part=ant.part,
        )


def get_citation_list(text) -> list[dict]:
    return list(get_citations(text))
