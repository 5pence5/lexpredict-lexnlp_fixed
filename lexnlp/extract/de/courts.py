"""Courts and arbitral bodies in German text.

Found are

* the courts of ``lexnlp/config/de/de_courts.csv`` by name and abbreviation, also in inflected forms: "Bundesgerichtshofs",
  "BVerfG", "Bayerischen Verwaltungsgerichtshof", "OVG NRW", "OGH", "Schweizerisches Bundesgericht", "EuGH", "DIS";
* courts of a place or a state: "Amtsgericht Mannheim", "OLG Köln", "Landgericht München I", "Handelsgericht des Kantons
  Bern", "Landesgericht für Zivilrechtssachen Wien".

A court that is named only by its type ("das Amtsgericht") is not reported. Short forms that are words of their own ("AG",
"KG", "DIS") need a context which shows that a court is meant: "Muster AG Köln" is a company.

The names, seats and abbreviations of the list are those which the courts themselves use on their web sites and in their
decisions.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import csv
import os
from collections.abc import Generator
from dataclasses import dataclass
from functools import lru_cache

import regex as re

from lexnlp.extract.common.annotations.court_annotation import CourtAnnotation

COURTS_PATH = os.path.join(os.path.dirname(__file__), "../../config/de/de_courts.csv")

# Type of court: (abbreviations, type as in the list of courts, country)
_TYPES: dict[str, tuple[tuple[str, ...], str, str | None]] = {
    "Amtsgericht": (("AG",), "Amtsgerichte", "DE"),
    "Landgericht": (("LG",), "Landgerichte", "DE"),
    "Oberlandesgericht": (("OLG",), "Obere Landesgerichte", None),
    "Arbeitsgericht": (("ArbG",), "Arbeitsgericht", None),
    "Landesarbeitsgericht": (("LAG",), "Landesarbeitsgericht", "DE"),
    "Sozialgericht": (("SG",), "Sozialgericht", "DE"),
    "Landessozialgericht": (("LSG",), "Landessozialgericht", "DE"),
    "Verwaltungsgericht": (("VG", "VGer"), "Verwaltungsgericht", None),
    "Oberverwaltungsgericht": (("OVG",), "Verwaltungsgerichtshof", "DE"),
    "Verwaltungsgerichtshof": (("VGH",), "Verwaltungsgerichtshof", "DE"),
    "Finanzgericht": (("FG",), "Finanzgericht", "DE"),
    "Verfassungsgericht": (("VerfG",), "Verfassungsgericht", "DE"),
    "Verfassungsgerichtshof": (("VerfGH",), "Verfassungsgericht", "DE"),
    "Landesverfassungsgericht": (("LVerfG",), "Verfassungsgericht", "DE"),
    "Staatsgerichtshof": (("StGH",), "Verfassungsgericht", None),
    "Truppendienstgericht": (("TDG",), "Truppendienstgericht", "DE"),
    "Vergabekammer": ((), "Vergabekammer", "DE"),
    "Schifffahrtsgericht": ((), "Schifffahrtsgericht", "DE"),
    "Schifffahrtsobergericht": ((), "Schifffahrtsobergericht", "DE"),
    "Rheinschifffahrtsgericht": ((), "Schifffahrtsgericht", "DE"),
    "Rheinschifffahrtsobergericht": ((), "Schifffahrtsobergericht", "DE"),
    "Anwaltsgericht": ((), "Anwaltsgericht", "DE"),
    "Anwaltsgerichtshof": (("AGH",), "Anwaltsgerichtshof", "DE"),
    "Landesgericht": ((), "Landesgericht", "AT"),
    "Landesverwaltungsgericht": (("LVwG",), "Landesverwaltungsgericht", "AT"),
    "Arbeits- und Sozialgericht": (("ASG",), "Arbeits- und Sozialgericht", "AT"),
    "Handelsgericht": (("HG", "HGer"), "Handelsgericht", None),
    "Bezirksgericht": (("BG", "BezGer"), "Bezirksgericht", None),
    "Obergericht": (("OGer",), "Obergericht", "CH"),
    "Kantonsgericht": (("KGer",), "Kantonsgericht", "CH"),
    "Kreisgericht": ((), "Kreisgericht", "CH"),
    "Regionalgericht": ((), "Regionalgericht", "CH"),
    "Zivilgericht": ((), "Zivilgericht", "CH"),
    "Strafgericht": ((), "Strafgericht", "CH"),
    "Appellationsgericht": ((), "Appellationsgericht", "CH"),
    "Kassationsgericht": ((), "Kassationsgericht", "CH"),
    "Sozialversicherungsgericht": (("SozVersGer",), "Sozialversicherungsgericht", "CH"),
    "Versicherungsgericht": (("VersGer",), "Versicherungsgericht", "CH"),
}
_FULL_NAMES = {short: name for name, (shorts, _, _) in _TYPES.items() for short in shorts}
# Abbreviations which mean something else too: Aktiengesellschaft, Sportgemeinschaft, Verwertungsgesellschaft ...
_DOUBTFUL = ("AG", "SG", "FG", "VG", "HG", "BG", "ASG", "AGH", "TDG")
_SINGLE_DOUBTFUL = ("KG", "RG", "RAG", "BFG", "DIS", "ICC", "CAS", "TAS", "EPG", "UPC", "BAG", "EVG")

_AUSTRIAN_SEATS = [
    "Wien",
    "Linz",
    "Graz",
    "Innsbruck",
    "Salzburg",
    "Klagenfurt",
    "Feldkirch",
    "Eisenstadt",
    "Wels",
    "Steyr",
    "Ried",
    "Leoben",
    "Krems",
    "Korneuburg",
    "Wiener",
    "Neustadt",
    "Pölten",
    "Bregenz",
    "Dornbirn",
    "Villach",
]
_SWISS_PLACES = [
    "Zürich",
    "Bern",
    "Luzern",
    "Uri",
    "Schwyz",
    "Obwalden",
    "Nidwalden",
    "Glarus",
    "Zug",
    "Freiburg",
    "Solothurn",
    "Basel",
    "Basel-Stadt",
    "Basel-Landschaft",
    "Schaffhausen",
    "Appenzell",
    "Gallen",
    "Graubünden",
    "Aargau",
    "Thurgau",
    "Tessin",
    "Waadt",
    "Wallis",
    "Neuenburg",
    "Genf",
    "Jura",
    "Winterthur",
    "Aarau",
    "Chur",
    "Oberland",
    "Dietikon",
    "Meilen",
    "Horgen",
    "Uster",
    "Bülach",
    "Dielsdorf",
    "Hinwil",
    "Pfäffikon",
    "Affoltern",
    "Baden",
    "Zofingen",
    "Lenzburg",
]

_LARGE_CITIES = [
    "Berlin",
    "Hamburg",
    "Bremen",
    "München",
    "Köln",
    "Frankfurt",
    "Stuttgart",
    "Düsseldorf",
    "Leipzig",
    "Dortmund",
    "Essen",
    "Dresden",
    "Hannover",
    "Nürnberg",
    "Duisburg",
    "Bochum",
    "Wuppertal",
    "Bielefeld",
    "Bonn",
    "Münster",
    "Karlsruhe",
    "Mannheim",
    "Augsburg",
    "Wiesbaden",
    "Gelsenkirchen",
    "Mönchengladbach",
    "Braunschweig",
    "Chemnitz",
    "Kiel",
    "Aachen",
    "Halle",
    "Magdeburg",
    "Freiburg",
    "Krefeld",
    "Lübeck",
    "Mainz",
    "Erfurt",
    "Rostock",
    "Kassel",
    "Potsdam",
    "Saarbrücken",
    "Oldenburg",
    "Osnabrück",
    "Heidelberg",
    "Darmstadt",
    "Regensburg",
    "Würzburg",
    "Ingolstadt",
    "Göttingen",
    "Koblenz",
    "Trier",
    "Jena",
    "Schwerin",
    "Cottbus",
    "Minden",
    "Arnsberg",
    "Sigmaringen",
    "Ansbach",
    "Bayreuth",
    "Greifswald",
    "Gießen",
    "Lüneburg",
    "Stade",
    "Schleswig",
    "Weimar",
    "Gera",
    "Meiningen",
]

_STATE = (
    r"(?:Baden-Württemberg|Bayern|Berlin-Brandenburg|Mecklenburg-Vorpommern|M-V|Niedersachsen-Bremen|Niedersachsen|"
    r"Nordrhein-Westfalen|NRW|NW|Rheinland-Pfalz|Sachsen-Anhalt|Schleswig-Holstein|BW|"
    r"Oberösterreich|Niederösterreich|Burgenland|Kärnten|Steiermark|Tirol|Vorarlberg)"
)
_NAME = r"\p{Lu}\p{Ll}[\p{L}]{1,30}(?:[-–/](?:Bad\s|St\.\s?)?\p{Lu}\p{Ll}[\p{L}]{1,30}){0,2}"
_PLACE = (
    rf"(?:{_STATE}|(?:(?:Bad|St\.|Sankt|Heilbad|Bergisch|Neu|Alt|Hann\.|Wiener|Freiburg|Halle|Berner|Zürcher|Markt|Burg|Schwäbisch|Groß|"
    rf"Königs|Clausthal|Innere\s+Stadt)\s+)?{_NAME}"
    r"(?:\s+(?:am\s+(?:Main|Rhein|Neckar|Harz|See|Inn|Lech|Rubenberge|Bodensee|Hohentwiel|Rübenberge|Kocher|Ammersee|Donau)|a\.\s?M\.|a\.\s?Main|\((?:Oder|Main|Saale|Westf\.?|Westfalen|"
    r"Leine|Dill|Odenwald|Spree|Schwarzwald|Ilm|Holst\.?|Donau|Eifel|Harz|Hessen|Sieg|Lahn|Aller|Altmark|Mark|Eder|Westerwald|Unterweser|Elbe|Jagst|Pfalz|Allgäu|Ostfriesland|Bodensee|Ems|Spreewald|Weser|Holstein|"
    r"Oldenburg|Oldb\.?|Wümme|Hunsrück|Müritz|Deister|Luhe|Taunus)\)|"
    r"an\s+der\s+(?:Saale|Oder|Donau|Ruhr|Havel|Weinstraße|Aller|Weser|Lahn|Brenz|Spree|Ilm|Fulda|Aisch|Jagst|Enz|Thaya|Krems)|"
    r"a\.\s?d\.\s?\p{Lu}[\p{L}]{2,12}\.?|im\s+(?:Breisgau|Taunus|Schwarzwald|Odenwald|Innkreis|Allgäu|Pongau|Mühlkreis|Emmental)|i\.\s?(?:Br|OB|B)\.|"
    r"ob\s+der\s+Tauber|in\s+der\s+(?:Oberpfalz|Pfalz)|unter\s+Teck|bei\s+Berlin|i\.d\.OPf\.|vor\s+der\s+Höhe|v\.\s?d\.\s?H\.|unter\s+Wümme|(?:Nord|Süd|Mitte|West|Ost)(?!\w)))?)"
)
_LINK = (
    r"(?:(?:in|für\s+(?:das\s+Land|den\s+Kanton|Zivilrechtssachen|Strafsachen)|f\.\s?(?:ZRS|Strafs\.)|"
    r"des\s+(?:Kantons|Landes|Freistaat(?:e?s)?|Saarlandes(?=\W))|der\s+Freien\s+(?:und\s+)?Hansestadt|"
    r"im\s+Kanton|von|des\s+Bezirks|der\s+Stadt)\s+)"
)
_COUNTY = r"(?:\s+(?:II|I)(?![\w.]))?"

# The first word behind "Amtsgericht" is a noun more often than a place
_NO_PLACE_RE = re.compile(
    r"""(?!Melsungen|Freyung)(?:\p{L}{2,}(?:ung(?:en)?|heit|keit|schaft|tion|ment|schluss|schlusses|urteil|urteils|klage|gericht\w*|antrag|anträge|satz|recht|rechts
    |verfahren\w*|instanz|sache|sachen|senat\w*|kammer|akte|akten|datum|termin|frist|kosten|partei\w*|beweis|gerichtshof|weise|nahme|gabe|spruch|innen|bezirk\w*)
    |Urt|Beschl|Az|Aktenzeichen|Urteile?s?|Klagen?|Beweise?|Berufung|Antrag|Anträge|Kosten|Kläger\w*|Beklagt\w*|Richter\w*
    |Zeugen?|Akten|Frist|Termin|Recht|Rechte|Fall|Falle|Gründe|Schaden\w*|Rechts\w*|Report|Wort|Bild\w*|Verlag|Seite
    |Dynamo|Präsident\w*|Direktor\w*|Einspruch|Widerspruch|Insolvenz\w*|Familien\w*|Straf\w*|Zivil\w*|Register\w*|Handels\w*|Vereins\w*
    |Verfügung|Beschwerde|Revision|Ansprüche?|Schutz|Bezug|Folgendes|Stellung|Kaution|Sicherheit|Haft|Untersuchung\w*|Die|Der|Das|Dies\w*|Ein\w{0,2}
    |Es|Er|Sie|Im|In|Mit|Nach|Zu|Zur|Zum|Bei|Auf|Für|Als|Am|An|Auch|Aus|Da|Nach\w*|Nicht|So|Soweit|Und|Wenn|Wie|Wird|Zeit|Zwar|Jahr\w*|Januar|Februar|März|April|Mai|Juni
    |Juli|August|September|Oktober|November|Dezember|Jänner|Rn|Rz|Nr|Abs|Art|Vertrag\w*|Firma|Herrn?|Frau|Euro|Geld|Gelder|Teil|Gutachten|Sachverständige\w*|Zahlung\w*|Schuldner\w*|Gläubiger\w*)""",
    re.VERBOSE,
)
_COURT_NOUN = r"(?:gerichtshof(?:s|es|e)?|gericht(?:s|es|e|en)?)"


def _inflect(name: str) -> str:
    """Turn the name of a court into a pattern that matches its inflected forms too."""
    words = []
    for word in name.split():
        if match := re.fullmatch(
            r"(\p{Lu}[\p{L}-]*(?:isch|lich|ständig|oberst|Oberst|gemeinsam|national|einheitlich))e[rsnm]?|(Oberst|Gemeinsam|International)e[rsn]",
            word,
        ):
            words.append(re.escape(match.group(1) or match.group(2)) + "e[rsnm]?")
        elif match := re.fullmatch(r"(.*(?:gericht|hof|[Ss]enat|zentrum))", word):
            words.append(re.escape(word) + "(?:e?s|e)?")
        else:
            words.append(re.escape(word))
    return r"\s{1,10}".join(words)


@dataclass(slots=True, frozen=True)
class _Court:
    entity_id: int
    name: str
    court_type: str
    jurisdiction: str
    country: str


@dataclass(slots=True, frozen=True)
class _Courts:
    by_key: dict[str, tuple[_Court, ...]]
    seats: frozenset[str]
    names_re: re.Pattern
    doubtful_re: re.Pattern


_ABBREVIATED_STATES = {
    **{"nrw": "nordrhein-westfalen", "nw": "nordrhein-westfalen", "bw": "baden-württemberg"},
    **{"m-v": "mecklenburg-vorpommern"},
}


def _get_key(name: str) -> str:
    """Make different ways to write the name of a court equal."""
    words = []
    for word in re.sub(r"[()]", " ", name).split():
        word = _FULL_NAMES.get(word, word).lower()
        word = re.sub(r"(gerichtshof|gericht|hof|senat)(?:e?s|en?)$", r"\1", word)
        word = re.sub(r"(isch|lich|ständig|oberst|gemeinsam|international|einheitlich)e[rsnm]?$", r"\1", word)
        words.append(_ABBREVIATED_STATES.get(word, word))
    key = " ".join(words)
    key = re.sub(
        r"\s(?:in|für das land|für das|des landes|des freistaate?s|der freien hansestadt|des|für den kanton|von)\s",
        " ",
        key,
    )
    return re.sub(r"(?<=saarland|kanton)e?s$", "", key)


@lru_cache(maxsize=1)
def _load_courts() -> _Courts:
    by_key: dict[str, list[_Court]] = {}
    patterns: set[str] = set()
    seats = {*_AUSTRIAN_SEATS, *_SWISS_PLACES, *_LARGE_CITIES}
    generic = re.compile(rf"(?:{'|'.join(sorted([*_TYPES, *_FULL_NAMES], key=len, reverse=True))})\s.*")
    with open(COURTS_PATH, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            court = _Court(
                int(row["Court ID"]),
                row["Court Name (de-DE)"],
                row["Court Type (de-DE)"],
                row["Jurisdiction"],
                row["Country"],
            )
            if court.country in ("DE", "AT", "CH") and court.jurisdiction:
                seats.add(court.jurisdiction.split()[0])
            aliases = [a.strip() for a in row["Alias (de-DE)"].split(";") if a.strip()]
            for name in (court.name, *aliases):
                courts = by_key.setdefault(_get_key(name), [])
                if court not in courts:
                    courts.append(court)
                if name not in _SINGLE_DOUBTFUL and not (generic.fullmatch(name) and re.search(rf"\s{_PLACE}$", name)):
                    patterns.add(_inflect(name))
    names = "|".join(sorted(patterns, key=lambda p: (-len(p), p)))
    return _Courts(
        {key: tuple(courts) for key, courts in by_key.items()},
        frozenset(seats),
        re.compile(rf"(?<![\w-])(?:{names})(?![\w])(?!-\w)"),
        re.compile(rf"(?<![\w.&-])(?:{'|'.join(_SINGLE_DOUBTFUL)})(?![\w&])"),
    )


_STATE_ADJECTIVE = (
    r"(?:(?:Baden-Württembergisch|Bayerisch|Hessisch|Sächsisch|Niedersächsisch|Hamburgisch|Hanseatisch|Brandenburgisch|"
    r"Pfälzisch|Saarländisch|Schleswig-Holsteinisch|Schweizerisch|Eidgenössisch|Fürstlich|Bremisch|Rheinisch|Mecklenburgisch)e[rsnm]?|"
    r"Thüringer|Berliner|Zürcher|Berner|Hamburger|Kölner|Münchner|Münchener|Wiener|Frankfurter|Düsseldorfer|Stuttgarter|Bremer|"
    r"(?:Hess|Bay|Nds|Schl\.-Holst|Thür|Sächs|Hamb|Brandenb)\.)"
)
_TYPE_NAMES = "|".join(sorted(map(re.escape, _TYPES), key=len, reverse=True))
_SHORT_TYPES = "|".join(sorted((s for s in _FULL_NAMES if s not in _DOUBTFUL), key=len, reverse=True))
_LOCAL_RE = re.compile(
    rf"""
    (?<![\w-])
    (?:(?P<adjective>{_STATE_ADJECTIVE})\s{{1,10}})?
    (?:
        (?P<type>{_TYPE_NAMES})(?:s|es|e|en)?(?!\w)
        | (?P<short>{_SHORT_TYPES})(?![\w-])
        | (?P<doubtful>{"|".join(_DOUBTFUL)})(?![\w-])
    )
    (?:\s{{1,10}}(?P<link>{_LINK})?(?P<place>{_PLACE})(?P<county>{_COUNTY})(?!\w))?
    """,
    re.VERBOSE,
)
_SAARLAND_RE = re.compile(r"\s{1,10}(?:des\s+Saarlandes|für\s+das\s+Saarland)(?!\w)")

# Words before "AG Köln" which show that a court is meant
_BEFORE_DOUBTFUL_RE = re.compile(
    r"(?:^|[(\[;:,–„\"/]|\n|(?<!\w)(?:das|dem|des|vom|beim|am|im|zum|ans|vor|und|oder|sowie|durch|auch|vgl\.|siehe|s\.|etwa|so|z\.\s?B\.|"
    r"Az\.?|a\.\s?A\.|aA|ebenso|dagegen|anders|Handelsregister|Vereinsregister|Registergericht|HR|zuletzt|zuständiges))\s*$"
)
_DECISION_AFTER = (
    r"(?:Urt|Beschl|Verf|Hinweis|Az\b|HRA|HRB|VR\s\d|\d{1,3}\s\p{Lu}|NJW|BeckRS|GRUR|NZ|ZIP|WM|MMR|v\.|vom\s\d)"
)
_KG_AFTER_RE = re.compile(rf"\s+Berlin(?!\w)|\s?[,(]?\s?{_DECISION_AFTER}|[/,]\s?(?:OLG|LG|BGH)")
_KG_BEFORE_RE = re.compile(r"(?:^|[(;,/]|(?<!\w)(?:das|dem|des|vom|beim|vgl\.|so|OLG|auch))\s*$")
_ARBITRATION_RE = re.compile(r"[Ss]chied|[Aa]rbitra")
_PATENT_RE = re.compile(r"[Pp]atent")
_CHAMBER_RE = re.compile(
    r"(?P<chamber>(?:\d{1,2}[a-z]?\.|[IVX]{1,5}[a-z]?\.|(?:Erst|Zweit|Dritt|Viert|Fünft|Sechst|Siebt|Acht|Neunt|Zehnt|Elft|Zwölft|"
    r"Groß|Klein|Vereinigt)e[rsnm]?)\s{1,3}(?:\p{L}+e[rsnm]?\s)?(?:\p{Lu}\p{L}{2,20}?)?(?:[Ss]enat(?:s|es|e)?|[Kk]ammer|Abteilung))"
    r"\s{1,3}(?:des|beim|der|am)\s{1,3}(?:\p{Lu}\p{L}+e[ns]\s)?$"
)


def _has_context(pattern: re.Pattern, text: str, start: int, end: int, size: int = 200) -> bool:
    return bool(pattern.search(text, max(0, start - size), min(len(text), end + size)))


def _find_doubtful(text: str) -> Generator[tuple[int, int, str]]:
    """Find the abbreviations which stand for something else more often."""
    for match in _load_courts().doubtful_re.finditer(text):
        short, (start, end) = match.group(), match.span()
        before = text[max(0, start - 30) : start]
        if short in ("DIS", "ICC", "CAS", "TAS"):
            found = _has_context(_ARBITRATION_RE, text, start, end)
        elif short in ("EPG", "UPC"):
            found = _has_context(_PATENT_RE, text, start, end)
        elif short in ("BAG", "EVG"):
            found = not re.search(r"\p{Lu}[\p{L}-]+\s$", before) or bool(_KG_AFTER_RE.match(text, end))
        else:
            found = bool(_KG_AFTER_RE.match(text, end) and _KG_BEFORE_RE.search(before))
        if found:
            if short == "KG" and (berlin := re.compile(r"\s+Berlin(?!\w)").match(text, end)):
                end = berlin.end()
            yield start, end, text[start:end]


def _choose(courts: tuple[_Court, ...], region: str | None) -> tuple[_Court, str | None]:
    """Return the court and its country, which is None if several countries have a court of this name."""
    for court in courts:
        if region and court.country == region.upper():
            return court, court.country
    # In Germany these are courts of a state which the text doesn't name
    ambiguous = len(courts) > 1 or courts[0].name in ("Verwaltungsgerichtshof", "Verfassungsgerichtshof")
    return courts[0], None if ambiguous else courts[0].country


def _is_plausible(type_name: str, link: str, place: str) -> bool:
    """Tell a place from any other noun where a noun is as likely: "der Verwaltungsgerichtshof Bedenken hat"."""
    seat = place.split()[0] in _load_courts().seats
    if type_name.endswith("hof"):
        return seat or bool(re.match(_STATE, place)) or "Land" in link or "Freist" in link or "Freien" in link
    return seat or not re.match(r"in\s|von\s", link)


def _get_country(type_name: str, place: str, link: str) -> str | None:
    last_word = place.split()[-1]
    if "Kanton" in link:
        return "CH"
    country = _TYPES[type_name][2]
    austrian, swiss = last_word in _AUSTRIAN_SEATS, last_word in _SWISS_PLACES
    if type_name == "Oberlandesgericht":
        return "DE"  # the four Austrian ones are in the list
    if type_name in ("Verwaltungsgericht", "Arbeitsgericht"):
        if last_word == "Wien":
            return "AT"
        known = place.split()[0] in _load_courts().seats or re.match(_STATE, place)
        return "DE" if known and not swiss else None
    if type_name == "Landesgericht" and last_word in ("Bozen", "Trient"):
        return None
    if type_name in ("Handelsgericht", "Bezirksgericht"):
        return None if austrian == swiss else "AT" if austrian else "CH"
    if country == "CH" and not swiss:
        return None  # "Obergericht Madrid"
    if country == "DE" and swiss and type_name == "Amtsgericht" and last_word not in ("Freiburg", "Baden", "Oberland"):
        return None
    return country


def _find_courts(text: str, region: str | None) -> Generator[tuple[tuple[int, int], str, str, str, int, str | None]]:
    """Yield (coords, name, type, jurisdiction, id, country)."""
    known = _load_courts()
    exact = {}
    for match in known.names_re.finditer(text):
        exact[match.start()] = (match.end(), match.group())
    for start, end, surface in _find_doubtful(text):
        exact.setdefault(start, (end, surface))
    for start, (end, surface) in exact.items():
        surface = re.sub(r"^(\S+gericht)e\b", r"\1", " ".join(surface.split()))
        courts = known.by_key.get(_get_key(surface))
        if not courts:
            continue
        if courts[0].name in ("Verwaltungsgerichtshof", "Verfassungsgerichtshof") and surface not in ("VwGH", "VfGH"):
            if (region or "").upper() == "DE":
                continue
            court, country = _choose(courts, region)
        elif len(courts) == 1:
            court, country = courts[0], courts[0].country
        else:
            court, country = _choose(courts, region)
        # "Reichsgerichte" and the like mean no single court
        if re.search(r"gerichte$|gerichtshöfe$", surface.split()[0]) and " " not in surface:
            continue
        yield (start, end), court.name, court.court_type, court.jurisdiction, court.entity_id, country

    for match in _LOCAL_RE.finditer(text):
        type_name = match.group("type") or _FULL_NAMES[match.group("short") or match.group("doubtful")]
        place, link = match.group("place"), match.group("link") or ""
        adjective, (start, end) = match.group("adjective"), match.span()
        head_end = match.end("type") if match.group("type") else max(match.end("short"), match.end("doubtful"))
        if place and not re.fullmatch(_STATE, place):
            # "Amtsgericht Klage", "Landgericht in Zivilsachen"; the first part of "Innere Stadt Wien" is no place either
            if _NO_PLACE_RE.fullmatch(re.split(r"[\s/–-]", place)[0]) and not place.startswith(
                ("Innere", "St.", "Bad")
            ):
                place = None
        if place and adjective and link and _get_key(" ".join(text[start:end].split())) not in known.by_key:
            place = None  # "des Bayerischen Verwaltungsgerichtshofs in München"
        if place and not _is_plausible(type_name, link, place):
            place = None
        if place is None:
            saarland = _SAARLAND_RE.match(text, head_end if match.group("place") is None else match.end("type"))
            if saarland:
                place, link, end = "Saarland", "", saarland.end()
            elif not adjective:
                continue
            else:
                end = head_end if head_end > 0 else match.end()
                while text[end : end + 1].islower():
                    end += 1
        if (
            match.group("doubtful")
            and not adjective
            and not _BEFORE_DOUBTFUL_RE.search(text[max(0, start - 30) : start])
        ):
            continue
        name = _get_name(text[start:end], type_name, adjective, match)
        courts = known.by_key.get(_get_key(" ".join(text[start:end].split()))) or known.by_key.get(_get_key(name))
        if courts:
            court, country = _choose(courts, region)
            yield (start, end), court.name, court.court_type, court.jurisdiction, court.entity_id, country
        elif place:
            country = _get_country(type_name, place, link) or (region.upper() if region else None)
            yield (start, end), name, _TYPES[type_name][1], " ".join(place.split()), 0, country
        elif re.match(r"\p{Lu}[\p{L}-]+isch|Thüringer", adjective) and "Schweizerisch" not in adjective:
            yield (start, end), name, _TYPES[type_name][1], "", 0, region.upper() if region else None


def _get_name(surface: str, type_name: str, adjective: str | None, match: re.Match) -> str:
    """Return the name in the nominative with the abbreviations written out."""
    head = match.group("type") or match.group("short") or match.group("doubtful")
    rest = surface[surface.index(head) + len(head) :]
    rest = re.sub(r"^(?:s|es|e|en)(?!\w)", "", rest)
    rest = re.sub(r"\s+(?:a\.\s?M\.|a\.\s?Main|/Main|\(Main\))$", " am Main", rest)
    if adjective:
        ending = "er" if type_name.endswith("hof") else "es"
        adjective = re.sub(r"(?<=isch|lich)e[rsnm]?$", ending, adjective) + " "
    return " ".join(f"{adjective or ''}{type_name}{rest}".split())


def get_court_annotations(text: str, language: str = "de", region: str | None = None) -> Generator[CourtAnnotation]:
    """
    Yield courts in the order of the text. ``name`` is the full name in the nominative and ``entity_id`` the number in the
    list of courts, 0 for a court which isn't in it. The attribute ``country`` is an ISO code, "EU", "INT" or None if
    several countries have a court of this name, and ``chamber`` the division before the name ("VII. Zivilsenat").

    :param language: value for ``locale`` of the annotations
    :param region: ISO code of the country the text comes from. It decides between courts of the same name, such as the
        three called "Bundesverwaltungsgericht", and with "DE" the bare word "Verwaltungsgerichtshof" is no court,
        because the German ones belong to a state.
    """
    end = 0
    found = sorted(_find_courts(text, region), key=lambda c: (c[0][0], -c[0][1]))
    for coords, name, court_type, jurisdiction, entity_id, country in found:
        if coords[0] < end:
            continue
        end = coords[1]
        annotation = CourtAnnotation(
            coords=coords,
            locale=language,
            name=name,
            text=text[slice(*coords)],
            jurisdiction=jurisdiction,
            court_type=court_type,
            entity_id=entity_id,
        )
        annotation.country = country
        chamber = _CHAMBER_RE.search(text[max(0, coords[0] - 80) : coords[0]])
        annotation.chamber = " ".join(chamber.group("chamber").split()) if chamber else ""
        yield annotation


def get_court_annotation_list(text: str, language: str = "de", region: str | None = None) -> list[CourtAnnotation]:
    return list(get_court_annotations(text, language, region))


def get_courts(text: str, language: str = "de", region: str | None = None) -> Generator[dict]:
    for court_annotation in get_court_annotations(text, language, region):
        yield court_annotation.to_dictionary()


def get_court_list(text: str, language: str = "de", region: str | None = None) -> list[dict]:
    return list(get_courts(text, language, region))
