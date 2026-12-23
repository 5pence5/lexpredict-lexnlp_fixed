"""References to legislation in German legal text (Germany, Austria, Switzerland, European Union).

Finds, without any outside data:

- provisions with their law: "§ 5 Abs. 2 Satz 1 Nr. 3 lit. a BGB", "§§ 280, 281 BGB", "Art. 6 Abs. 1 DSGVO",
  "§ 823 I BGB", "§ 312g Abs. 1 i.V.m. § 355 BGB", "§ 3 des Gesetzes gegen den unlauteren Wettbewerb",
  "BGB §§ 133, 157";
- laws which are named without a provision: "BGB", "Bürgerliches Gesetzbuch", "des Aktiengesetzes";
- acts of the European Union: "Verordnung (EU) 2016/679", "Richtlinie 95/46/EG";
- numbers of the Swiss Systematische Rechtssammlung: "SR 101".

Provisions with a mark of their own are references of their own: "Art. 2 Abs. 1 i.V.m. Art. 20 Abs. 3 GG" gives
"Art. 2 Abs. 1" and "Art. 20 Abs. 3 GG", both with the law "GG".

A provision without a law ("§ 5 Abs. 2") or with a contract behind it ("§ 5 dieses Vertrages") refers to
the document itself, so it is not reported.

``lexnlp/config/de/de_laws.csv`` holds abbreviations, titles and countries. It was compiled from

- Germany: official abbreviations and titles as published on https://www.gesetze-im-internet.de, taken from
  the public domain copy at https://github.com/bundestag/gesetze (state of March 2022), and a few newer or
  customary abbreviations added by hand;
- Austria: https://data.bka.gv.at/ris/api/v2.6/Bundesrecht (Rechtsinformationssystem des Bundes, CC BY 4.0);
- Switzerland: https://fedlex.data.admin.ch/sparqlendpoint (Fedlex, Bundeskanzlei).

The country "EU" stands for the law of the European Union and "INT" for a treaty.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import csv
import os
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import regex as re

LAWS_PATH = os.path.join(os.path.dirname(__file__), "../../config/de/de_laws.csv")

# Laws which are cited so often that their bare abbreviation is a reference, although it has upper case
# letters only. Other abbreviations of this kind ("AG", "BAG", "KIT") mean something else more often.
_BARE_UPPERCASE = frozenset(
    [
        "ABGB",
        "AEUV",
        "AGG",
        "AMG",
        "AO",
        "ASVG",
        "AVG",
        "AWG",
        "AWV",
        "BAO",
        "BDSG",
        "BGB",
        "BRAO",
        "BVFG",
        "BVG",
        "BWG",
        "B-VG",
        "DDG",
        "DSG",
        "DSGVO",
        "DS-GVO",
        "EEG",
        "EGBGB",
        "EGV",
        "EGZPO",
        "EGGVG",
        "EGHGB",
        "EMRK",
        "EPÜ",
        "EUV",
        "EFZG",
        "FGG",
        "FGO",
        "GBO",
        "GEG",
        "GG",
        "GKG",
        "GNG",
        "GOZ",
        "GRCh",
        "GVG",
        "GWB",
        "HGB",
        "HOAI",
        "IFG",
        "IPRG",
        "JGG",
        "JVEG",
        "KAGB",
        "KSVG",
        "KUG",
        "KWG",
        "KWKG",
        "MPG",
        "OEG",
        "OWiG",
        "RVG",
        "RVO",
        "SGG",
        "SGB",
        "TDDDG",
        "TKG",
        "TMG",
        "TTDSG",
        "TVG",
        "UGB",
        "UIG",
        "URG",
        "USG",
        "UVPG",
        "UWG",
        "VAG",
        "VBVG",
        "VDG",
        "VSBG",
        "VVG",
        "VwVG",
        "WEG",
        "WHG",
        "WPO",
        "ZAG",
        "ZGB",
        "ZPO",
        "ZVG",
        "AÜG",
        "CISG",
        "EUGVVO",
        "MRG",
        "IO",
        "SchKG",
        "BGG",
        "AHVG",
        "MWSTG",
    ]
)
# Abbreviations which look like those of a law
_NOT_A_LAW = frozenset(
    [
        "AG",
        "AGB",
        "ALB",
        "AVB",
        "AGBs",
        "AKB",
        "ARB",
        "BAG",
        "BFH",
        "BGH",
        "BSG",
        "BV",
        "BMF",
        "BMJ",
        "BPatG",
        "BVerfG",
        "BVerwG",
        "BayObLG",
        "DIS",
        "DM",
        "EG",
        "EU",
        "EUR",
        "EuG",
        "EuGH",
        "FG",
        "GbR",
        "GmbH",
        "HRA",
        "HRB",
        "KG",
        "KGaA",
        "LAG",
        "LG",
        "LSG",
        "MwSt",
        "NJW",
        "NRW",
        "OGH",
        "OHG",
        "OLG",
        "OVG",
        "PartG",
        "RG",
        "SG",
        "StA",
        "USA",
        "UStID",
        "UStId",
        "UG",
        "USt",
        "VG",
        "VGH",
        "VK",
        "VfGH",
        "VwGH",
        "GrS",
        "StR",
        "ZR",
        "ZB",
        "BvR",
        "BvL",
        "BvF",
        "DDR",
        "BRD",
        "PDF",
        "NZB",
        "CHF",
        "USD",
        "GBP",
        "BGHZ",
        "BGHSt",
        "BVerfGE",
        "Rn",
        "Rz",
        "Rdnr",
        "MüKo",
        "AT",
        "CH",
        "DE",
    ]
)
# Words with the ending of a law which mean none
_NOT_A_NAMED_LAW = re.compile(
    r"(?:Natur|Bundes|Landes|Änderungs|Rahmen|Ausführungs|Zustimmungs|Einzelfall|Parlaments|Spezial|Sonder|Artikel|"
    r"Durchführungs|Umsetzungs|Einführungs|Begleit|Maßnahme|Reform|Neuregelungs|Neuordnungs|Mantel|Fach|Vertrags|"
    r"Stamm|Haupt|Gegen|Kinder|Sitten|Kausal|Ausgangs|Ursprungs|Vorschalt|Ausnahme|Ermächtigungs|Eingriffs)gesetz.*|"
    r"(?:Rechts|Geschäfts|Haus|Tages|Größen|Rang|Gemeinschafts|Teilungs|Wert|Grund|Unter|Neu|Wirtschafts|Markt|"
    r"Gesellschafts|Schieds|Schiedsgerichts|Schlichtungs|Prüfungs|Studien|Bade|Kleider|Sitz|Verfahrens|Satzungs|"
    r"Beitrags|Gebühren|Benutzungs|Park|Haupt|Vereins|Spiel|Wettkampf|An|Ab|Bei|Über|Zu|Ein|Um|Ver|Fort|Vor|Heraus|"
    r"Dienst|Betriebs|Friedhofs|Heim|Lebens|Welt|Zivilrechts|Mitglieds|Promotions|Berufungs|Wahl|Werte|Verfassungs|"
    r"Eigentums|Nutzungs|Bau|Regel|Durchführungsver|Ausführungsver|Rechtsver|Landesver|Bundesver|Ministerver|"
    r"Änderungsver|Umsetzungsver|Kassen|Zahn|Nach|Vertrags|Landschafts|Raum|Stadt|Rück|Ehren|Kinder)ordnung(?:en)?"
)

_ROMAN = r"[IVX]{1,5}(?![\w-])"
# "5", "312g", "15 a", "5a-c"
_NUM = r"\d{1,4}(?:(?:[a-z]{1,2}|\s[a-z])(?![\w.]|\s?\)))?"
_LEVEL = (
    r"(?:Abs(?:[aä]tz(?:e[sn]?)?|\.)?|Unterabs(?:[aä]tz(?:e[sn]?)?|\.)|UAbs\.?|S[aä]tz(?:e[sn]?)?|S\.?|"
    r"Nummern?|Nrn?\.?|Ziffern?|Ziff\.?|Z\.?|Buchstaben?|Buchst\.?|Bst\.?|lit(?:era|\.)?|Halbs[aä]tz(?:es)?|Halbs\.?|Hs\.?|HS|"
    r"Alternativen?|Alt\.?|Variante|Var\.?|Fall|Spiegelstrich|sublit\.?|Teil(?:satz|s\.)?)"
)
_ORDINAL = (
    r"(?:(?:erst|zweit|dritt|viert|fünft|sechst|siebt|acht|neunt|zehnt|elft|zwölft|letzt|vorletzt)e[rnsm]?|\d{1,2}\.)"
)
# "erster Satz", "zweiter und dritter Fall", "1. Alt."
_ORDINAL_LEVEL = (
    rf"(?:{_ORDINAL}(?:\s?(?:,|und|oder|bis|bzw\.)\s{_ORDINAL}){{0,4}}\s"
    r"(?:S[aä]tz(?:e[sn]?)?|Halbs[aä]tz(?:es)?|Halbs\.|HS|Hs\.|Fall(?:es)?|Fälle|Alternative|Alt\.|Spiegelstrich|TS|"
    r"Teilstrich|Variante|Var\.|Unterabsatz|Absatz|Abs\.)(?!\w))"
)
# The heading of a provision: "Art. 4 („Umweltziele“) der Richtlinie 2000/60"
_HEADING = r"(?:\s?\([„“\"»«][^()]{1,150}[“”\"«»]\))"
_LEVEL_VALUE = (
    r"(?:\d{1,3}(?:(?:[a-z]{1,2}|\s[a-z])(?![\w.]))?|[a-z]{1,2}(?!\w)\)?|[IVX]{1,5}(?![\w-])|"
    r"(?:eins|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn)(?!\w))"
)
_AND = r"(?:\s?,\s?|\s?[-–—]\s?|\s?/\s?|\s(?:und|u\.|oder|bis|sowie|bzw\.|beziehungsweise)\s)"
_LEVELS = (
    rf"(?:(?:\s?,)?(?:\s(?:und|oder|sowie|bzw\.|i\.?\s?V\.?\s?m\.?|in\sVerbindung\smit))?\s{{0,12}}(?:{_LEVEL}\s?{_LEVEL_VALUE}"
    rf"(?:{_AND}{_LEVEL_VALUE}(?!\w|\s?{_LEVEL}\s?\d)){{0,12}}|{_ORDINAL_LEVEL}))"
)
_FOLLOWING = r"(?:\s?(?:ff?\.?|fortfolgende)(?![\w]))"
# "Abs. 2 Satz 1 Nr. 3 lit. a", "I 1 Nr. 2", "Abs. 1 S. 1, Abs. 2"
_DETAIL = rf"(?:\s{_ROMAN}(?:\s\d{{1,2}}(?![\w.]))?)?{_HEADING}?{_LEVELS}{{0,10}}{_FOLLOWING}?{_HEADING}?"
_ITEM = rf"{_NUM}{_DETAIL}"
_MARK = r"(?:§\s?§|§|Paragra(?:ph|f)(?:en|s)?|Art(?:ikeln?|ikels|\.)?)"
_PROVISION = rf"{_MARK}\s?{_ITEM}(?:{_AND}{_ITEM}){{0,15}}"
_CONNECT = (
    r"(?:\s?,\s|,?\s(?:und|oder|sowie|bzw\.|beziehungsweise|bis|i\.?\s?V\.?\s?m\.?|iVm|"
    r"in\sVerbindung\smit|mit|gemäß|analog)\s)"
)
_CHAIN = rf"(?P<provision>{_PROVISION}(?:{_CONNECT}{_PROVISION}){{0,8}})"

# An abbreviation has at least two upper case letters: "BGB", "GmbHG", "B-VG", "SGB V", "BauO NRW"
_ABBREVIATION = (
    r"(?:\d{1,2}\.\s?)?(?=[\w./-]{0,14}[A-ZÄÖÜ][\w./-]{0,14}[A-ZÄÖÜ])[A-ZÄÖÜ](?:[A-Za-zÄÖÜäöüß]|(?<=\w)[-/](?=\w)){1,20}"
    r"(?:\s(?:(?:X?(?:IX|IV|V?I{1,3}|V|X)|1?\d)(?![\w.,]\w|\w|\.\d)|(?:19|20)\d\d(?![\w/]|[.,]\d)))?(?![\w])"
)
_LAND = r"(?:\s(?:NRW|NW|BW|Bln|Bbg|Hbg|HE|LSA|MV|M-V|Nds|RhPf|RP|Saar|SH|Bay|Brem|Thür|Sachs))?(?!\w)"

_EU_KIND = (
    r"(?:(?:Durchführungs|Delegierten?\s|Durchführungs-|Rahmen|Grund)?(?:[Vv]erordnung(?:en)?|[Rr]ichtlinien?|[Bb]eschl(?:uss|uß|usses|üsse)|"
    r"[Ee]ntscheidung|[Ee]mpfehlung)|VO|RL|[A-ZÄÖÜ][\wäöüß-]{3,40}(?:richtlinie|verordnung|-Richtlinie|-Verordnung))"
)
_EU_BODY = r"(?:EU|EG|EWG|EGKS|Euratom|EAG|GASP|JI)"
_EU_ACT = (
    rf"(?:{_EU_KIND}\s(?:Nr\.\s)?(?:\({_EU_BODY}(?:,\s?{_EU_BODY}){{0,2}}\)\s?(?:Nr\.\s?)?\d{{1,4}}/\d{{1,4}}|"
    rf"(?:Nr\.\s?)?\d{{2,4}}/\d{{1,4}}/{_EU_BODY})|"
    # The short form of decisions: "Richtlinie 2000/60", "Verordnung Nr. 269/2014"
    r"(?:(?:Durchführungs|Rahmen)?(?:Verordnung(?:en)?|Richtlinien?)|(?<=\bde[rs]\s)Beschlusses)\s"
    r"(?:Nr\.\s?)?(?:(?:19|20)\d\d/\d{1,4}|\d{1,4}/(?:19|20)\d\d))(?![\w/])"
)

_ADJECTIVE = (
    r"(?:(?:(?:[Aa]llgemein|[Bb]ürgerlich|[Bb]ayerisch|[Ss]chweizerisch|[Öö]sterreichisch|[Dd]eutsch|[Hh]essisch|"
    r"[Ss]ächsisch|[Nn]iedersächsisch|[Hh]amburgisch|[Bb]remisch|[Bb]randenburgisch|[Ee]uropäisch|[Ee]rst|[Zz]weit|"
    r"[Dd]ritt|[Vv]iert|[Ff]ünft|[Ss]echst|[Ss]iebt|[Aa]cht|[Nn]eunt|[Zz]ehnt|[Ee]lft|[Zz]wölft|[A-ZÄÖÜ][a-zäöüß]{2,25}(?:isch|lich))"
    r"e[rsnm]?|(?:Berlin|Thüring|Wien|Tirol|Salzburg|Vorarlberg|Kärntn|Graz|Zürch|Bern|Basl|Luzern|Bund)er|"
    r"(?:Stmk|Slbg|Sbg|Vlbg|Krnt|Bgld|Tir|Oö|Nö|OÖ|NÖ|Wr)\.|OÖ|NÖ|Oö|Nö)\s)"
)
_YEAR = r"(?:\s(?:19|20)\d\d(?![\w/]|[.,]\d))?"
_NAMED = (
    rf"{_ADJECTIVE}{{0,2}}"
    r"(?:[A-ZÄÖÜ][a-zäöüß]{2,40}-\s(?:und|oder)\s)?"
    rf"(?:(?:Einführungsgesetz(?:es?)?\s(?:zum|zur)\s(?:Bürgerlichen\s)?[A-ZÄÖÜ][a-zäöüß]+)|"
    r"(?:Erst|Zweit|Dritt|Viert|Fünft|Sechst|Siebt|Siebent|Acht|Neunt|Zehnt|Elft|Zwölft|Vierzehnt)e[ns]?\sBuch(?:es)?"
    r"\s(?:des\s)?Sozialgesetzbuch(?:e?s)?|"
    r"(?:Bürgerliche[ns]?\s)?(?:Handels|Straf|Zivil|Sozial|Bau|Arbeits|Unternehmens|Lebensmittel|Umwelt|Zoll|Kapitalanlage)?"
    r"[Gg]esetzbuch(?:e[s]?|s)?|"
    r"[A-ZÄÖÜ][a-zäöüß-]{2,60}(?:-[A-ZÄÖÜ][a-zäöüß]{2,40}){0,4}?(?:gesetz(?:es?|buch(?:e?s|e)?)?|-Gesetz(?:es)?|"
    r"(?<!ver)ordnung|verordnung|-Verordnung)|"
    r"(?:Bundes|Landes|Reichs|Weimarer\sReichs|Weimarer\s)?[Vv]erfassung(?=\s(?:der\sSchweiz|des\s(?:Freistaat|Land))|\b)|"
    rf"Obligationenrechts?)(?!\w){_YEAR}"
)
_TREATY = (
    r"(?:Vertr[aä]g(?:e?s)?\süber\sdie\s(?:Arbeitsweise\sder\sEuropäischen\sUnion|Europäische\sUnion)|"
    r"Charta\sder\sGrundrechte(?:\sder\sEuropäischen\sUnion)?|(?:EU-)?Grundrechtecharta|"
    r"(?:Europäischen?\sMenschenrechtskonvention)|UN-Kaufrechts?|Datenschutz-?[Gg]rundverordnung|"
    r"(?:Satzung|Verfahrensordnung)\sdes\sGericht(?:shof)?s(?:\sder\sEuropäischen\sUnion)?|"
    r"(?:Brüssel|Rom|Dublin)[\s-](?:I{1,3}|IV)\s?[ab]?[\s-](?:VO|Verordnung))(?!\w)"
)
_LONG_TITLE = r"(?:Gesetz(?:es?)?|Verordnung|Bundesgesetz(?:es)?)\s(?:über|gegen|zur|zum|betreffend|für)\s"
_DATED = r"(?:Gesetz(?:es)?|Bundesgesetz(?:es)?|Verordnung)\s(?:vom|v\.)\s\d{1,2}\.\s?(?:\d{1,2}\.|[A-ZÄÖÜ][a-zäöü]{2,8}\.?)\s?\d{4}(?!\d)"


def _loose(pattern: str) -> str:
    """Accept a line break with an indent wherever the pattern has a blank."""
    pattern = pattern.replace(r"\s?", r"\s{0,12}")
    return re.sub(r"(?<!\\)\\s(?![?*+{])", lambda _: r"\s{1,12}", pattern)


_ARTICLE = r"(?:\s(?:der|des|dem|den|im|zum|zur|vom)(?:\s(?:geltenden|jeweils\sgeltenden|neuen|alten|österreichischen|deutschen|schweizerischen))?)"
_PROVISION_RE = re.compile(_loose(rf"(?<![\w§]){_CHAIN},?(?P<article>{_ARTICLE})?\s{{0,12}}"))
_CHAINED_RE = re.compile(_loose(rf"{_PROVISION}"))
# "Ziffer 1.6.2 des Anhang 1 der 4. BImSchV"
_ANNEX_RE = re.compile(
    _loose(
        r"(?<!\w)(?P<provision>(?:(?:Ziffer|Ziff\.|Nummer|Nr\.|Teil|Abschnitt)\s[\w.]{1,10}\s(?:des|der|zu|von)\s)?"
        r"(?:Anhang(?:e?s)?|Anlage)\s(?:[IVX]{1,5}|\d{1,2}[a-z]?))\s(?:der|des|zu[rm]?)\s"
    )
)
# Classified compilation of the federal law of Switzerland: "SR 101"
_SR_RE = re.compile(r"(?<![\w.])SR\s(?P<number>0?\.?\d{3}(?:\.\d{1,4}){0,5})(?![\w]|\.\d)")
_ABBREVIATION_RE = re.compile(_loose(rf"(?P<abbreviation>{_ABBREVIATION})(?P<land>{_LAND})"))
_EU_ACT_RE = re.compile(_loose(_EU_ACT))
_NAMED_RE = re.compile(_loose(_NAMED))
_TREATY_RE = re.compile(_loose(_TREATY))
_LONG_TITLE_RE = re.compile(_loose(rf"(?<!\w){_ADJECTIVE}?{_LONG_TITLE}"))
_DATED_RE = re.compile(_loose(_DATED))
# "BGB § 823", "BGB §§ 133, 157 B": headings of decisions and commentaries
_REVERSED_RE = re.compile(_loose(rf"\s{{1,2}}(?P<provision>{_PROVISION})"))
_BARE_ABBREVIATION_RE = re.compile(_loose(rf"(?<![\w§/.-]){_ABBREVIATION}{_LAND}"))
_BARE_NAME_RE = re.compile(_loose(rf"(?<![\w-])(?:{_EU_ACT}|{_TREATY}|{_NAMED})"))
_REPEATED_RE = re.compile(r"\s{1,12}(?:[-–]\s{1,3}|\()(?:im\sFolgenden:?\s|nachfolgend:?\s)?[„\"“»]?")
_YEAR_RE = re.compile(r"\s(?:19|20)\d\d$")
_WORD_RE = re.compile(r"\w+")


@dataclass(slots=True, frozen=True)
class StatuteReference:
    """A reference to legislation.

    Attributes:
        coords: position in the text.
        provision: the cited provisions as written ("§ 5 Abs. 2 Nr. 1"), empty for a bare law.
        law: the law as written ("BGB", "Bürgerlichen Gesetzbuches").
        title: title of the law, when it is known and the same in every country which has it.
        country: "DE", "AT", "CH", "EU", "INT" (treaty) or None when it isn't certain.
        name: the whole reference with normalized blanks.
    """

    coords: tuple[int, int]
    provision: str
    law: str
    title: str
    country: str | None
    name: str


@dataclass(slots=True, frozen=True)
class _Laws:
    by_abbreviation: dict[str, dict[str, str]]
    by_title: dict[str, dict[str, str]]  # lower case title: {country: title}
    long_titles: dict[str, tuple[str, ...]]  # first words behind "Gesetz": titles without that word


def _strip_ending(word: str) -> str:
    """ "Aktiengesetzes" and "Aktiengesetz" are the same law."""
    word = word.replace("ß", "ss")
    for ending in ("gesetzbuches", "gesetzbuche", "gesetzbuchs", "gesetzes", "gesetze", "rechts"):
        if word.endswith(ending):
            return word[: len(word) - len(ending)] + {"r": "recht"}.get(
                ending[0], "gesetzbuch" if "buch" in ending else "gesetz"
            )
    return word


_ADJECTIVE_ENDING_RE = re.compile(r"(?<=[a-zäöüß]{4})(?:e[rsnm]?)$")


def _title_key(name: str) -> str:
    words = _YEAR_RE.sub("", name).lower().split()
    return " ".join([*(_ADJECTIVE_ENDING_RE.sub("", w) for w in words[:-1]), _strip_ending(words[-1])]) if words else ""


@lru_cache(maxsize=1)
def _load_laws() -> _Laws:
    by_abbreviation: dict[str, dict[str, str]] = {}
    by_title: dict[str, dict[str, str]] = {}
    long_titles: dict[str, list[str]] = {}
    with open(LAWS_PATH, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            abbreviation, title, country = row["Abbreviation"], row["Title"], row["Country"]
            by_abbreviation.setdefault(abbreviation, {})[country] = title
            # "Fernmeldegesetz vom 30. April 1997 (FMG)", "Bundesgesetz vom 30. März 1911 betreffend ..."
            name = re.sub(r"\s(?:vom|v\.)\s\d.*?\d{4}(?!\d)|\s\([^()]*\)?$", "", title)
            by_title.setdefault(_title_key(name), {}).setdefault(country, title)
            for alias in re.findall(r"\(([A-ZÄÖÜ][\w-]+(?:gesetz|gesetzbuch|ordnung))[,)]", title):
                by_title.setdefault(_title_key(alias), {}).setdefault(country, title)
            match = _LONG_TITLE_RE.match(name)
            if match:
                words = _WORD_RE.findall(name[match.end() :])
                if len(words) > 1:
                    long_titles.setdefault(" ".join(words[:2]), []).append(name)
    return _Laws(
        by_abbreviation,
        by_title,
        {k: tuple(sorted(set(v), key=len, reverse=True)) for k, v in long_titles.items()},
    )


def _choose_country(countries: dict[str, str], region: str | None) -> tuple[str | None, str]:
    """Return the country and the title of a law, given the countries which have a law of this name."""
    if region and region.upper() in countries:
        return region.upper(), countries[region.upper()]
    if len(countries) == 1:
        return next(iter(countries.items()))
    return None, next(iter(countries.values())) if len(set(countries.values())) == 1 else ""


def _describe_abbreviation(abbreviation: str, region: str | None) -> tuple[str | None, str]:
    abbreviation = " ".join(abbreviation.split())
    laws = _load_laws().by_abbreviation
    # "SGB V", "BauO NRW"
    countries = laws.get(abbreviation) or laws.get(abbreviation.split(" ")[0])
    return _choose_country(countries, region) if countries else (None, "")


def _match_long_title(text: str, start: int) -> int | None:
    """Return the end of a title such as "Gesetz gegen den unlauteren Wettbewerb" which starts at ``start``."""
    match = _LONG_TITLE_RE.match(text, start)
    if not match:
        return None
    rest = text[match.end() : match.end() + 300]
    words = _WORD_RE.findall(rest)[:2]
    for title in _load_laws().long_titles.get(" ".join(words), ()):
        wanted = title[_LONG_TITLE_RE.match(title).end() :].split()
        position = 0
        for word in wanted:
            while position < len(rest) and rest[position].isspace():
                position += 1
            if not rest.startswith(word, position):
                break
            position += len(word)
        else:
            if not rest[position : position + 1].isalnum():
                return match.end() + position
    return None


def _describe_name(name: str, region: str | None) -> tuple[str | None, str]:
    countries = _load_laws().by_title.get(_title_key(name))
    return _choose_country(countries, region) if countries else (None, "")


def _is_named_law(name: str) -> bool:
    last_word = _YEAR_RE.sub("", name).split()[-1]
    if _NOT_A_NAMED_LAW.fullmatch(last_word):
        return False
    if last_word.lower() in (
        "gesetz",
        "gesetzes",
        "verordnung",
        "ordnung",
        "gesetzbuch",
        "gesetzbuches",
        "gesetzbuchs",
    ):
        return _title_key(name) in _load_laws().by_title
    return True


def _find_law(text: str, start: int, has_article: bool, region: str | None) -> tuple[int, str | None, str] | None:
    """Find the law which follows a provision; return its end, country and title."""
    match = _EU_ACT_RE.match(text, start)
    if match:
        return match.end(), "EU", ""
    match = _TREATY_RE.match(text, start)
    if match:
        return match.end(), "INT" if "Menschen" in match.group() or "UN-" in match.group() else "EU", ""
    end = _match_long_title(text, start)
    if end:
        return (end, *_describe_name(text[start:end], region))
    match = _DATED_RE.match(text, start)
    if match:
        return match.end(), None, ""
    match = _NAMED_RE.match(text, start)
    if (
        match
        and _is_named_law(match.group())
        and ("gesetz" in match.group().lower() or has_article or _describe_name(match.group(), region) != (None, ""))
    ):
        return (match.end(), *_describe_name(match.group(), region))
    match = _ABBREVIATION_RE.match(text, start)
    if match and match.group("abbreviation") not in _NOT_A_LAW:
        abbreviation = match.group("abbreviation")
        known = abbreviation in _load_laws().by_abbreviation
        # After "der" and "des" an unknown abbreviation can be a contract: "§ 5 der AVB-X"
        if known or not has_article or abbreviation.split()[0] in _load_laws().by_abbreviation:
            return (match.end(), *_describe_abbreviation(match.group(), region))
    return None


def _find_provisions(text: str, region: str | None) -> Iterator[StatuteReference]:
    position = 0
    while match := _PROVISION_RE.search(text, position):
        position = match.end("provision")
        found = _find_law(text, match.end(), bool(match.group("article")), region)
        if not found:
            continue
        end, country, title = found
        law = text[match.end() : end]
        # Each provision with a mark of its own is a reference: "Art. 2 Abs. 1 i. V. m. Art. 20 Abs. 3 GG"
        parts = list(_CHAINED_RE.finditer(text, match.start("provision"), position))
        for part in parts[:-1]:
            coords = (part.start(), part.start() + len(part.group().rstrip(" ,")))
            provision = text[slice(*coords)]
            yield StatuteReference(coords, provision, law, title, country, _normalize(f"{provision} {law}"))
        start = parts[-1].start() if parts else match.start("provision")
        yield StatuteReference(
            coords=(start, end),
            provision=text[start:position],
            law=law,
            title=title,
            country=country,
            name=_normalize(text[start:end]),
        )
        position = end
    for match in _ANNEX_RE.finditer(text):
        found = _find_law(text, match.end(), True, region)
        if found and (found[1] or found[2]):
            end, country, title = found
            yield StatuteReference(
                (match.start(), end),
                match.group("provision"),
                text[match.end() : end],
                title,
                country,
                _normalize(text[match.start() : end]),
            )


def _find_bare_laws(text: str, region: str | None) -> Iterator[StatuteReference]:
    laws = _load_laws()
    for match in _BARE_ABBREVIATION_RE.finditer(text):
        law = match.group()
        first_word = law.split()[0]
        if first_word in _NOT_A_LAW:
            continue
        if first_word.isupper() or not first_word.isalpha():
            known = first_word in _BARE_UPPERCASE or ((region or "").upper() == "CH" and first_word in ("OR", "BV"))
        else:
            known = first_word in laws.by_abbreviation and first_word.endswith(("G", "V", "O", "B"))
        if not known:
            reversed_match = _REVERSED_RE.match(text, match.end())
            if not (reversed_match and (law in laws.by_abbreviation or first_word in laws.by_abbreviation)):
                continue
        country, title = _describe_abbreviation(law, region)
        end, provision = match.end(), ""
        reversed_match = _REVERSED_RE.match(text, match.end())
        if reversed_match and not _find_law(text, _skip_blanks(text, reversed_match.end()), False, region):
            end, provision = reversed_match.end("provision"), reversed_match.group("provision")
        yield StatuteReference(
            (match.start(), end), provision, law, title, country, _normalize(text[match.start() : end])
        )
    for match in _BARE_NAME_RE.finditer(text):
        name = match.group()
        if _EU_ACT_RE.fullmatch(name):
            yield StatuteReference(match.span(), "", name, "", "EU", _normalize(name))
        elif _TREATY_RE.fullmatch(name):
            yield StatuteReference(match.span(), "", name, "", _find_law(name, 0, True, region)[1], _normalize(name))
        else:
            country, title = _describe_name(name, region)
            last_word = _YEAR_RE.sub("", name).split()[-1]
            # A word which only looks like the name of a law has to be in the list
            if title or country or (re.search(r"gesetz(?:es|buch(?:e?s)?)?$", last_word) and _is_named_law(name)):
                yield StatuteReference(match.span(), "", name, title, country, _normalize(name))
    for match in _SR_RE.finditer(text):
        yield StatuteReference(match.span(), "", match.group(), "", "CH", _normalize(match.group()))
    for match in _LONG_TITLE_RE.finditer(text):
        end = _match_long_title(text, match.start())
        if end:
            name = text[match.start() : end]
            country, title = _describe_name(name, region)
            yield StatuteReference(
                (match.start(), end), "", name, title, country, _normalize(text[match.start() : end])
            )


def _normalize(name: str) -> str:
    return " ".join(name.split())


def _skip_blanks(text: str, position: int) -> int:
    while position < len(text) and text[position].isspace():
        position += 1
    return position


def find_statutes(text: str, region: str | None = None) -> list[StatuteReference]:
    """
    Find references to legislation, in the order of the text.

    :param text: text to search
    :param region: ISO code of the country the text comes from: "DE", "AT" or "CH". It decides which law is
        meant by a name that several countries use ("StGB", "UWG"). Without it such a law has no country.
        With "CH" the bare abbreviations "OR" and "BV" are laws too.
    """
    found = list(_find_provisions(text, region))
    found.extend(_find_bare_laws(text, region))
    # A law that belongs to a provision isn't reported a second time
    found.sort(key=lambda r: (r.coords[0], -r.coords[1]))
    result: list[StatuteReference] = []
    last_end = 0
    for reference in found:
        start = reference.coords[0]
        # "des Kreditwesengesetzes (KWG)": the abbreviation names the same law again
        repeated = result and not reference.provision and last_end and _REPEATED_RE.fullmatch(text, last_end, start)
        if start >= last_end and not repeated:
            result.append(reference)
            last_end = reference.coords[1]
    return result
