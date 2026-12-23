"""References to decisions of courts in German text.

Each reference is one annotation without the name of the court. Found are

* docket numbers of courts in Germany ("VII ZR 171/15", "1 BvR 2656/18", "B 12 R 6/18 R", "6 C 12.19", "2-13 S 12/19"),
  Austria ("4 Ob 123/20x", "Ra 2019/01/0123", "E 3869/2018"), Switzerland ("4A_123/2020", "A-1234/2019") and the
  European Union ("C-311/18"), and the numbers of the Austrian legal maxims ("RS0021480");
* reporters by volume ("BGHZ 37, 79, 81", "BGE 145 III 72", "VfSlg. 18.448/2008") and by year ("NJW 2019, 1234",
  "BStBl II 2015, 293", "BeckRS 2019, 12345", "Slg. 2003, I-5659");
* ECLI, also without the prefix ("EU:C:2013:775").

Numbers which only a court gives a meaning, such as "E 3869/2018", need the name of that court before them. Marginal numbers
and considerations ("Rn. 12", "E. 3") don't belong to the reference.

The register signs of the Federal Court of Justice are those of its file-keeping instructions, as listed in
https://zenodo.org/records/7699032 (chapter 6).
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


from collections.abc import Generator
from dataclasses import dataclass

import regex as re

from lexnlp.extract.common import year_parser
from lexnlp.extract.common.annotations.court_annotation import CourtAnnotation
from lexnlp.extract.common.annotations.court_citation_annotation import CourtCitationAnnotation
from lexnlp.extract.de.courts import get_court_annotation_list
from lexnlp.extract.de.dates import get_dates

# Reporters by volume. BStBl, BFHE and the entries behind them keep the names of earlier versions.
_VOLUME_REPORTERS = {
    "BFHE": "Sammlung der Entscheidungen des BFH",
    "BVerwGE": "Entscheidungen des Bundesverwaltungsgerichts",
    "BGHZ": "Entscheidungen des Bundesgerichtshofs in Zivilsachen",
    "BGHSt": "Entscheidungen des Bundesgerichtshofs in Strafsachen",
    "RGZ": "Entscheidungen des Reichsgerichts in Zivilsachen",
    "RGSt": "Entscheidungen des Reichsgerichts in Strafsachen",
    "BVerfGE": "Entscheidungen des Bundesverfassungsgerichts",
    "BVerfGK": "Kammerentscheidungen des Bundesverfassungsgerichts",
    "BAGE": "Entscheidungen des Bundesarbeitsgerichts",
    "BSGE": "Entscheidungen des Bundessozialgerichts",
    "BPatGE": "Entscheidungen des Bundespatentgerichts",
    "BayObLGZ": "Entscheidungen des Bayerischen Obersten Landesgerichts in Zivilsachen",
    "BayVerfGHE": "Entscheidungen des Bayerischen Verfassungsgerichtshofs",
    "OVGE": "Entscheidungen der Oberverwaltungsgerichte Münster und Lüneburg",
    "ESVGH": "Entscheidungssammlung des Hessischen und des Baden-Württembergischen Verwaltungsgerichtshofs",
    "LVerfGE": "Entscheidungen der Verfassungsgerichte der Länder",
    "VRS": "Verkehrsrechts-Sammlung",
    "SZ": "Entscheidungen des österreichischen Obersten Gerichtshofes in Zivilsachen",
    "SSt": "Entscheidungen des österreichischen Obersten Gerichtshofes in Strafsachen",
    "MietSlg": "Mietrechtliche Entscheidungen",
    "VfSlg": "Sammlung der Erkenntnisse und Beschlüsse des Verfassungsgerichtshofes",
    "VwSlg": "Erkenntnisse und Beschlüsse des Verwaltungsgerichtshofes",
}

# Reporters and journals by year
_YEAR_REPORTERS = {
    "BStBl": "Bundessteuerblatt (sonstige gebräuchliche Verwendung)",
    "DStR": "Deutsches Steuerrecht - DStR",
    "DstR": "Deutsches Steuerrecht - DStR",
    "Slg": "Sammlung der Rechtsprechung des Gerichtshofes und des Gerichts Erster Instanz",
    "BeckRS": "beck-online.RECHTSPRECHUNG",
    "openJur": "openJur",
    "NJW-RR": "NJW-Rechtsprechungs-Report Zivilrecht",
    "NJW-Spezial": "NJW-Spezial",
    "NJW": "Neue Juristische Wochenschrift",
    "NJOZ": "Neue Juristische Online-Zeitschrift",
    "NZG": "Neue Zeitschrift für Gesellschaftsrecht",
    "NZA-RR": "NZA-Rechtsprechungs-Report Arbeitsrecht",
    "NZA": "Neue Zeitschrift für Arbeitsrecht",
    "NZBau": "Neue Zeitschrift für Baurecht und Vergaberecht",
    "NZI": "Neue Zeitschrift für Insolvenz- und Sanierungsrecht",
    "NZKart": "Neue Zeitschrift für Kartellrecht",
    "NZM": "Neue Zeitschrift für Miet- und Wohnungsrecht",
    "NZS": "Neue Zeitschrift für Sozialrecht",
    "NZV": "Neue Zeitschrift für Verkehrsrecht",
    "NStZ-RR": "NStZ-Rechtsprechungs-Report Strafrecht",
    "NStZ": "Neue Zeitschrift für Strafrecht",
    "NVwZ-RR": "NVwZ-Rechtsprechungs-Report Verwaltungsrecht",
    "NVwZ": "Neue Zeitschrift für Verwaltungsrecht",
    "NuR": "Natur und Recht",
    "WM": "Wertpapier-Mitteilungen",
    "ZIP": "Zeitschrift für Wirtschaftsrecht",
    "BB": "Betriebs-Berater",
    "DB": "Der Betrieb",
    "AG": "Die Aktiengesellschaft",
    "GmbHR": "GmbH-Rundschau",
    "GWR": "Gesellschafts- und Wirtschaftsrecht",
    "BKR": "Zeitschrift für Bank- und Kapitalmarktrecht",
    "GRUR-RR": "GRUR-Rechtsprechungs-Report",
    "GRUR-RS": "GRUR-Rechtsprechungssammlung",
    "GRUR Int": "GRUR International",
    "GRUR": "Gewerblicher Rechtsschutz und Urheberrecht",
    "MMR": "Zeitschrift für IT-Recht und Recht der Digitalisierung",
    "CR": "Computer und Recht",
    "K&R": "Kommunikation & Recht",
    "ZUM-RD": "ZUM-Rechtsprechungsdienst",
    "ZUM": "Zeitschrift für Urheber- und Medienrecht",
    "ZD": "Zeitschrift für Datenschutz",
    "WRP": "Wettbewerb in Recht und Praxis",
    "WuW": "Wirtschaft und Wettbewerb",
    "MDR": "Monatsschrift für Deutsches Recht",
    "JZ": "JuristenZeitung",
    "JR": "Juristische Rundschau",
    "JuS": "Juristische Schulung",
    "JA": "Juristische Arbeitsblätter",
    "DÖV": "Die Öffentliche Verwaltung",
    "DVBl": "Deutsches Verwaltungsblatt",
    "BayVBl": "Bayerische Verwaltungsblätter",
    "NWVBl": "Nordrhein-Westfälische Verwaltungsblätter",
    "VBlBW": "Verwaltungsblätter für Baden-Württemberg",
    "LKV": "Landes- und Kommunalverwaltung",
    "NordÖR": "Zeitschrift für Öffentliches Recht in Norddeutschland",
    "BauR": "baurecht",
    "ZfBR": "Zeitschrift für deutsches und internationales Bau- und Vergaberecht",
    "UPR": "Umwelt- und Planungsrecht",
    "InfAuslR": "Informationsbrief Ausländerrecht",
    "ZMR": "Zeitschrift für Miet- und Raumrecht",
    "WuM": "Wohnungswirtschaft und Mietrecht",
    "FamRZ": "Zeitschrift für das gesamte Familienrecht",
    "FamRB": "Familien-Rechts-Berater",
    "FPR": "Familie, Partnerschaft, Recht",
    "FGPrax": "Praxis der Freiwilligen Gerichtsbarkeit",
    "ZEV": "Zeitschrift für Erbrecht und Vermögensnachfolge",
    "ErbR": "Zeitschrift für die gesamte erbrechtliche Praxis",
    "DNotZ": "Deutsche Notar-Zeitschrift",
    "RNotZ": "Rheinische Notar-Zeitschrift",
    "MittBayNot": "Mitteilungen des Bayerischen Notarvereins",
    "Rpfleger": "Der Deutsche Rechtspfleger",
    "VersR": "Versicherungsrecht",
    "r+s": "recht und schaden",
    "zfs": "Zeitschrift für Schadensrecht",
    "DAR": "Deutsches Autorecht",
    "TranspR": "Transportrecht",
    "RdTW": "Recht der Transportwirtschaft",
    "MedR": "Medizinrecht",
    "PharmR": "Pharma Recht",
    "SGb": "Die Sozialgerichtsbarkeit",
    "StV": "Strafverteidiger",
    "wistra": "Zeitschrift für Wirtschafts- und Steuerstrafrecht",
    "StraFo": "Strafverteidiger Forum",
    "AP": "Arbeitsrechtliche Praxis",
    "ArbRB": "Arbeits-Rechtsberater",
    "AuR": "Arbeit und Recht",
    "AuA": "Arbeit und Arbeitsrecht",
    "RdA": "Recht der Arbeit",
    "ZInsO": "Zeitschrift für das gesamte Insolvenz- und Sanierungsrecht",
    "ZVI": "Zeitschrift für Verbraucher- und Privat-Insolvenzrecht",
    "VuR": "Verbraucher und Recht",
    "RIW": "Recht der Internationalen Wirtschaft",
    "IPRax": "Praxis des Internationalen Privat- und Verfahrensrechts",
    "EuZW": "Europäische Zeitschrift für Wirtschaftsrecht",
    "EuGRZ": "Europäische Grundrechte-Zeitschrift",
    "EuR": "Europarecht",
    "EWiR": "Entscheidungen zum Wirtschaftsrecht",
    "SchiedsVZ": "Zeitschrift für Schiedsverfahren",
    "VergabeR": "Vergaberecht",
    "BFH/NV": "Sammlung der Entscheidungen des Bundesfinanzhofs, nicht amtlich veröffentlicht",
    "EFG": "Entscheidungen der Finanzgerichte",
    "HFR": "Höchstrichterliche Finanzrechtsprechung",
    "DStRE": "DStR-Entscheidungsdienst",
    "UR": "Umsatzsteuer-Rundschau",
    "OLGZ": "Entscheidungen der Oberlandesgerichte in Zivilsachen",
    "OLGR": "OLG-Report",
    "JBl": "Juristische Blätter",
    "ÖJZ": "Österreichische Juristen-Zeitung",
    "EvBl-LS": "Evidenzblatt der Rechtsmittelentscheidungen, Leitsätze",
    "EvBl": "Evidenzblatt der Rechtsmittelentscheidungen",
    "RdW": "Recht der Wirtschaft",
    "ecolex": "ecolex",
    "wobl": "Wohnrechtliche Blätter",
    "immolex": "immolex",
    "ÖBA": "BankArchiv",
    "ÖBl": "Österreichische Blätter für gewerblichen Rechtsschutz und Urheberrecht",
    "GesRZ": "Der Gesellschafter",
    "ZVR": "Zeitschrift für Verkehrsrecht",
    "bbl": "Baurechtliche Blätter",
    "MR": "Medien und Recht",
    "Zak": "Zivilrecht aktuell",
    "BVGE": "Entscheide des Schweizerischen Bundesverwaltungsgerichts",
    "Pra": "Die Praxis",
    "SJZ": "Schweizerische Juristen-Zeitung",
    "AJP": "Aktuelle Juristische Praxis",
    "sic!": "Zeitschrift für Immaterialgüter-, Informations- und Wettbewerbsrecht",
}
# These are ordinary abbreviations or endings of company names as well
_DOUBTFUL_REPORTERS = ("AG", "AP", "BB", "CR", "DB", "JA", "MR", "SZ", "UR", "WM", "ZD")


def _alternatives(names) -> str:
    return "|".join(re.escape(name).replace(r"\ ", r"\s") for name in sorted(names, key=lambda n: (-len(n), n)))


_YEAR = r"(?:18|19|20)\d\d"
_PAGES = r"\d{1,6}(?:\s?[-–]\s?\d{1,6}(?!\d))?"
# A second page is the place in the decision: "BGHZ 37, 79, 81" or "BGHZ 37, 79 (81)"
_PINPOINT = (
    r"(?:,\s{1,3}(?P<pinpoint>\d{1,6})(?![\w/]|\.\d|\s(?:\p{Lu}|Ob))|\s\((?P<pinpoint>\d{1,6})(?:\s?f{1,2}\.)?\))?"
)

_VOLUME_RE = re.compile(
    rf"(?<![\w.&/-])(?P<reporter>{_alternatives(_VOLUME_REPORTERS)})\.?\s{{1,3}}(?:"
    rf"(?:NF\s)?\d{{1,3}},\s{{1,3}}(?:S\.\s)?(?P<page>{_PAGES}){_PINPOINT}"
    r"|(?:NF\s)?\d{1,3}\.?/\d{1,4}(?:\s\([^()\n]{1,20}\))?"  # SZ 71/123, SSt 64/12
    r"|\d{1,2}\.?\d{3}(?:\s?[AF])?(?:/(?:18|19|20)\d\d)?)(?![\w]|[/.]\d)"  # VfSlg. 18.448/2008, VwSlg. 18.448 A/2012
)
# "VfSlg. 7376/1974, 16.929/2003"
_MORE_NUMBERS_RE = re.compile(
    r"(?:[,;]|\s(?:und|sowie))\s(?P<number>\d{1,2}\.?\d{3}(?:\s?[AF])?/(?:19|20)\d\d)(?![\w]|[/.]\d)"
)
_BGE_RE = re.compile(r"(?<![\w-])BGE\s\d{1,3}\s(?:Ia|Ib|IV|V|III|II|I)\s\d{1,4}(?!\w)(?:,\s\d{1,4}(?![\w/]))?")
_YEAR_RE = re.compile(
    rf"""
    (?<![\w.&/-])(?P<reporter>{_alternatives(_YEAR_REPORTERS)})\.?,?\s{{1,3}}
    (?:
        (?P<year>{_YEAR})\s?
        (?:,\s{{0,3}}|/|\s?\((?:Heft|H\.)\s\d{{1,2}}\),?\s|\s?Nr\.\s|\s(?=S\.\s))(?:S\.\s|Nr\.\s|Rn\.\s)?
        (?P<page>(?:I{{1,3}}-(?:A-)?(?:\d-)?)?{_PAGES}){_PINPOINT}
      | \d{{1,2}}/(?P<year>{_YEAR}),\s(?P<page>{_PAGES})
      | (?P<year>\d\d),\s(?P<page>\d{{1,4}})(?!\.\d|/)
      | (?P<part>I{{1,3}})\s(?P<year>{_YEAR})\s?,?\s(?:S\.\s)?(?P<page>{_PAGES}){_PINPOINT}
      | (?P<year>{_YEAR}),?\s(?P<part>I{{1,3}})\s?,?\s(?:S\.\s)?(?P<page>{_PAGES}){_PINPOINT}
      | (?P<part>I{{1,3}})\sS\.\s(?P<page>{_PAGES}){_PINPOINT}
    )
    (?![\w]|[/.]\d)
    """,
    re.VERBOSE,
)
_ECLI_RE = re.compile(
    r"(?<![\w:])(?:ECLI:[A-Z]{2}:[A-Z0-9]{1,7}:\d{4}:[A-Z0-9](?:[A-Z0-9.]{0,23}[A-Z0-9])?|EU:[CTF]:\d{4}:\d{1,5})(?!\w)",
    re.IGNORECASE,
)

# Register signs: German federal courts, then other German courts, then Austrian ones
_FEDERAL_SIGNS = {
    "Bundesverfassungsgericht": "BvR BvL BvE BvF BvN BvQ BvG BvB BvC BvM BvH BvK BvT PBvU PBvV",
    "Bundesgerichtshof": (
        "ZR ZB ZA ARZ StR ARs StB BJs BGs AK GSZ GSSt AnwZ AnwSt NotZ NotSt PatAnwZ RiZ RiSt StbSt WpSt KZR KZB KVR KVZ "
        "KRB EnVR EnVZ EnRB EnZR EnZB BLw LwZR LwZB LwZA EnZA KZA VRG VGS PatAnwSt"
    ),
    "Bundesarbeitsgericht": "AZR ABR AZB AZN ABN AZA ABA",
}
_STATE_SIGNS = (
    (
        "A AktG AktE AR AS B BA BV BVBl BVGa BVL C CE CN CS Ca D Ds DGH E EK ES F FF FH FK FamFG GA Ga GmS-OGB GS Gs GrS H HK HKO "
        "IE IK IN Js K KA KE KF KLs KN KR KS Kap Kart Ks L LB LA LP Ls M MB ME MK MN MR N NB NC NE Ni O OA OB OE OG OH OJs OVG Ols "
        "Owi OWi P PA PS Qs R RE-Miet RB RBs RVs Rs S SA SF SN SO SV Sa SaGa Sch SchH Ss SsBs SsOWi SsRs StE StVK StO T TaBV "
        "TaBVGa Ta U UE UF UFH UKl V VA VB VK VerfGH Verg W WF WG WLw WRP Wi Wlw Wx Ws X XIV XVII ZB ZK ZU ZKO Zs BO LW Lw EnWG "
        "AY SB SO KG VE U_EG VG VS VU VJ EG AL P LS R/P LO VH KN"
    )
    .replace("U_EG ", "")
    .split()
)
_AUSTRIAN_SIGNS = [
    "Ob",
    "ObA",
    "ObS",
    "ObM",
    "Os",
    "Ok",
    "OCg",
    "Ns",
    "Nc",
    "Nd",
    "Ds",
    "Bkd",
    "Bkv",
    "Präs",
    "Cg",
    "Cgs",
    "Cga",
    "Hv",
    "Bs",
    "Ra",
    "Rs",
    "Fsc",
    "Fam",
    "Ps",
    "Pu",
    "Msch",
    "Kt",
    "Bl",
    "Ur",
]

_NUMBER = r"\d{1,6}/\d{2}(?:\d{2})?(?!\d)"
_CHAMBER = r"(?:(?:[IVX]{1,5}|\d{1,4})[a-z]?(?:[-/]\d{1,2})?)"
_APPENDIX = (  # what courts add to the number
    r"(?:\.(?:A|NE|AK|F|WI|KS|GI|DA|Z|N|T|D|PVL|PVB|TR|KO|NW|MZ|OVG|HAL|MD|G|R|B|E|TK|BDG)(?!\w)"
    r"|(?:\s(?:B\sER|ER(?:-B)?|WEG|PKH|NZB|RG|KfH|EU|(?:R|B|BH|C|KL|S|GS)(?=[\s,.;:)\]]|$)))"
    r"|\s?\((?:A|B|C|F|EP|EU|PKH|Kart|EnWG|pat|PfB|KfH|BSch|Bsch|Baul|Hs|L|V|E|G|RG|Lw|Verg|Vfg|Verw)\)"
    r"|\s(?:[EFGHKLU]|Erb|AO|Kg|Z|VBR|AdV|PF|Zw|InvZul|KFZ)(?:,\s?(?:[EFGHKLU]|Erb|AO|Kg|Z|F))*(?=[\s,.;:)\]]|$)(?!\s\p{Lu}\p{Ll}))?"
)
_FEDERAL_NAMES = {sign: name for name, signs in _FEDERAL_SIGNS.items() for sign in signs.split()}
_GERMAN_RE = re.compile(
    rf"""
    (?<![\w/.§-])(?<!§\s|Abs\.\s|Art\.\s)
    (?:
        (?P<social>[BLS]\s\d{{1,2}}[a-z]?(?:/\d{{1,2}}[a-z]?)?\s
            (?:[A-Z]{{1,3}}|Kn|Kg|EG|RA|RJ|Ar|KNR|VSG|ÄR|KA)(?:\s\(?(?:Vs|AL|P|U|KR|R|SO|ER)\)?)?\s{_NUMBER}
            (?:\s(?:B\sER|KL\sER|R|B|BH|C|S|GS|KL|WA|NZB|RG|PKH|ZVW|ER(?:-B)?|D|BK|NK|SF|AR|U)(?![\w]))?)
      | (?:{_CHAMBER}\s{{0,3}})?(?P<federal>{_alternatives(_FEDERAL_NAMES)})\s?(?:\((?:Brfg|R|B|P|Ü|Überl\.|Üb)\)\s?)?{_NUMBER}(?:\s\([A-Z]\))?
      | (?P<tax>(?:[IVX]{{1,4}}\s(?:R|B|S|K|ER-S|E|GrS)|GrS|GmS-OGB|GS)\s{_NUMBER}(?:\s\([A-Z]{{1,3}}\))?)
      | (?P<patent>\d{{1,2}}\s(?:W\s\(pat\)|Ni|ZA\s\(pat\)|Li)\s{_NUMBER}(?:\s\((?:EP|EU|KoF)\))?)
      | (?P<state>(?:M|B|W|RN|RO|AN|Au|I|VI|[IVX]{{1,4}})?[\s-]?{_CHAMBER}(?:\s\d{{1,2}})?[\s-](?:HK\s)?(?:{_alternatives(_STATE_SIGNS)})(?:\s?\([\p{{L}}.\s]{{1,12}}\))?\s
            (?:{_NUMBER}|\d{{1,5}}\.\d{{1,6}}(?:/\d\d)?(?![\d.]|,\d)|\d{{1,6}}/\d{{2}}\.\p{{Lu}}{{1,3}}\b){_APPENDIX})
      | (?P<bavaria>Vf\.\s\d{{1,3}}-[IVX]{{1,4}}a?-\d{{2}})
      | (?P<named>(?:VK|VfGBbg|VGH|StGH|LVG|VerfGH)\s(?:\d{{1,2}}\s?[-–]\s?)?{_NUMBER})
    )
    (?![\w]|[/.]\d)
    """,
    re.VERBOSE,
)
_AUSTRIAN_RE = re.compile(
    rf"""
    (?<![\w/.§-])
    (?:
        (?P<ogh>\d{{1,3}}\s?(?:{_alternatives(_AUSTRIAN_SIGNS)})\s?\d{{1,5}}/\d\d\s?[a-z](?:-\d{{1,3}})?)
      | (?P<ogh>\d{{1,2}}\s?(?:Ob|ObA|ObS|Os|OCg|Ok)\s?\d{{1,4}}/\d\d)
      | (?P<first>\d{{1,3}}\s(?:C|R|E|S|P|A|U|Cg|Hv|Bs|Ra|Rs|Fam|St|Se|Nc|Cga|Cgs)\s\d{{1,5}}/\d\d[a-z](?:-\d{{1,3}})?)
      | (?P<maxim>RS\d{{7}})
      | (?P<vwgh>(?:R[ao]|F[re]|Ko|So|Fu|AW|EU)\s\d{{4}}/\d\d/\d{{4}}|(?:19|20)\d\d/\d\d/0\d{{3}})
      | (?P<vfgh>(?:G|V|B|E|UA|A|K|KI|KII|KR|SV|W|WI|WII|WIII|WIV|U|AB)\s?(?:I-\d)?\s?\d{{1,5}}(?:[-–]\d{{1,5}})?/(?:\d{{4}}|\d\d))
      | (?P<bvwg>[GILW]\d{{3}}\s\d{{7}}-\d/\d{{1,3}}\p{{Lu}})
      | (?P<bfg>R[VSM]/\d{{7}}/\d{{4}})
      | (?P<lvwg>(?:LVwG|VGW|KLVwG)-[\w./-]{{2,40}}\d(?:-\d+)?)
    )
    (?![\w]|[/.]\d)
    """,
    re.VERBOSE,
)
_SWISS_RE = re.compile(
    r"""
    (?<![\w/.§-])
    (?:
        (?P<bger>\d[A-Z](?:_|\.)\d{1,4}/\d{4})
      | (?P<bvger>[A-F]-\d{1,5}/\d{4})
      | (?P<bstger>(?:BB|RR|SK|BG|BV|BP|BH|BE|BK|CA|CN|CR|RP|RH)\.\d{4}\.\d{1,4})
      | (?P<canton>[A-Z]{2,4}\.\d{4}\.\d{3,5}|(?:HG|HE|LB|LA|LF|NG|NP|PQ|PS|PP|RB|RT|SB|SU|UE|UH|VO)\d{6}(?:-[A-Z])?)
    )
    (?![\w]|[/.]\d)
    """,
    re.VERBOSE,
)
_EUROPEAN_RE = re.compile(
    r"(?<![\w/.§-])(?:(?P<sign>[CTF])[-‑‐–]\d{1,4}/\d\d(?:\s(?:P\(R\)|P(?:-[A-Z]+)?|PPU|R|RENV|AJ|SA|DEP|REV)(?![\w]))?"
    r"|(?<=(?:Rs\.|Rechtssachen?|Rechtssachen|verb\.\sRs\.)\s)(?P<old>\d{1,3}/\d\d))(?![\w]|[/.]\d)"
)
_STRASBOURG_RE = re.compile(r"(?<=(?:Nr\.|Beschwerde|Appl\.|Bsw\.?|no\.)\s)\d{3,5}/\d\d(?![\w/])")
_STRASBOURG_COURT_RE = re.compile(r"EGMR|Gerichtshof(?:e?s)?\sfür\sMenschenrechte|EKMR")

_COURT_OF_GROUP = {
    "tax": "Bundesfinanzhof",
    "patent": "Bundespatentgericht",
    "bavaria": "Bayerischer Verfassungsgerichtshof",
    "maxim": "Oberster Gerichtshof",
    "vfgh": "Verfassungsgerichtshof",
    "bger": "Bundesgericht",
    "bvger": "Bundesverwaltungsgericht",
    "bstger": "Bundesstrafgericht",
    "bvwg": "Bundesverwaltungsgericht",
    "bfg": "Bundesfinanzgericht",
    "vwgh": "Verwaltungsgerichtshof",
}
_COUNTRY_OF_GROUP = {
    **dict.fromkeys(("social", "federal", "tax", "patent", "state", "bavaria", "named"), "DE"),
    **dict.fromkeys(("ogh", "first", "maxim", "vwgh", "vfgh", "bvwg", "bfg", "lvwg"), "AT"),
    **dict.fromkeys(("bger", "bvger", "bstger", "canton"), "CH"),
}
_VFGH_RE = re.compile(r"VfGH|Verfassungsgerichtshof|VfSlg|(?:G|E|V|B)\s?\d{1,5}/\d{4}\sua")
_CANTON_RE = re.compile(
    r"Kanton|(?:Ober|Kantons|Handels|Verwaltungs|Sozialversicherungs|Versicherungs|Appellations)gericht|BGE|OGer|VGer|HGer|KGer"
)
_AUSTRIAN_SUFFIX_RE = re.compile(r"\d[a-z](?:-\d+)?$")
# What may stand between a court and its docket number: "BGH, Urteil vom 12. Mai 2016 - "
_GAP_RE = re.compile(
    r"(?:[\s,.:–—\d-]|\p{Lu}[\p{L}]*|(?:vom|v|des|der|unter|zu|auch|am|zur|und|dem|den|mit|zum)(?!\w)|\[GK\])*+(?:\()?"
)
_DATE_BEFORE_RE = re.compile(r"\d{4}|/\d\d|\d\.\d{1,2}\.\d\d")
_DATE_LINK_RE = re.compile(r"\s*[,:–—-]*\s*(?:\(?(?:Az|AZ|Aktenzeichen|GZ|Zl|Rs|Rechtssache|Nr)\.?:?\s*)?")
_DATE_AFTER_RE = re.compile(r",?\s(?:vom|v\.)\s")


@dataclass(slots=True)
class _Reference:
    start: int
    end: int
    kind: str
    name: str = ""
    short_name: str = ""
    country: str | None = None
    year: int | None = None


class PossibleToken:
    def __init__(self, token_type: str, value: str, coords: tuple[int, int], prob: int):
        self.token_type = token_type
        self.value = value
        self.coords = coords
        self.prob = prob

    def __repr__(self):
        return "%s [%s] at (%d, %d), prob: %d" % (
            self.value,
            self.token_type,
            self.coords[0],
            self.coords[1],
            self.prob,
        )


class CourtCitationsParser:
    """Finds references to decisions. It keeps nothing between calls, so one parser serves several threads."""

    reg_token_end = re.compile(r"[;,]")

    registries = {
        "BStBl": "Bundessteuerblatt (sonstige gebräuchliche Verwendung)",
        "BFH": "Deutschland, Rechtswesen: Bundesfinanzhof",
        "BFHE": "Sammlung der Entscheidungen des BFH",
        "GmS-OGB": "Beschluss des Gemeinsamen Senats der obersten Gerichtshöfe des Bundes",
        "BVerwGE": "Entscheidungen des Bundesverwaltungsgerichts",
        "GrS": "Beschluss des Großen Senats des BFH",
        "BFH-Urteile": "Bundesfinanzhof Urteile",
        "BFH-Beschlüsse": "Bundesfinanzhof Beschlüsse",
        "DstR": "Deutsches Steuerrecht - DStR",
        "KStG": "Körperschaftsteuergesetz",
    }
    reg_split_by_registry = re.compile("|".join(registries))

    def parse(self, text: str, language: str = "de") -> list[CourtCitationAnnotation]:
        """Return the references in the order of the text; see ``get_court_citation_annotations``."""
        references = self._get_references(text)
        if not references:
            return []
        courts = get_court_annotation_list(text)
        annotations = []
        court_index, previous_end = 0, 0
        for reference in references:
            while court_index < len(courts) and courts[court_index].coords[1] <= reference.start:
                court_index += 1
            court = courts[court_index - 1] if court_index else None
            annotations.append(self._get_annotation(text, reference, court, previous_end, language))
            previous_end = reference.end
        return annotations

    def _get_annotation(
        self, text: str, reference: _Reference, court: CourtAnnotation | None, previous_end: int, language: str
    ) -> CourtCitationAnnotation:
        surface = text[reference.start : reference.end]
        annotation = CourtCitationAnnotation(
            coords=(reference.start, reference.end),
            locale=language,
            name=reference.name,
            short_name=reference.short_name or surface,
            text=surface,
        )
        annotation.kind = reference.kind
        annotation.year = reference.year
        annotation.country = reference.country
        annotation.court = ""
        annotation.date = None
        if reference.kind != "docket":
            return annotation
        annotation.court = reference.name
        # "BGH, Urteil vom 12.05.2016 - VII ZR 171/15": the court stands before the number and nothing separates them
        if court and court.coords[0] >= previous_end and reference.start - court.coords[1] <= 70:
            if _GAP_RE.fullmatch(text, court.coords[1], reference.start):
                annotation.court = court.name
                annotation.country = court.country or reference.country
        annotation.name = annotation.court
        annotation.date = self._get_date(text, reference, previous_end)
        if annotation.date:
            annotation.year = annotation.date.year
        return annotation

    def _get_date(self, text: str, reference: _Reference, previous_end: int):
        before_start = max(previous_end, reference.start - 45)
        before = text[before_start : reference.start]
        if _DATE_BEFORE_RE.search(before):
            for token in reversed(self.get_dates_from_text(before)):
                if token.prob == 100 and _DATE_LINK_RE.fullmatch(before, token.coords[1]):
                    return token.value
        if after := _DATE_AFTER_RE.match(text, reference.end):
            for token in self.get_dates_from_text(text[after.end() : after.end() + 25]):
                if token.prob == 100 and token.coords[0] == 0:
                    return token.value
        return None

    def _get_references(self, text: str) -> list[_Reference]:
        found = [*_get_eclis(text), *_get_reporters(text), *_get_dockets(text)]
        found.sort(key=lambda r: (r.start, -r.end))
        references: list[_Reference] = []
        for reference in found:
            if not references or reference.start >= references[-1].end:
                references.append(reference)
        return references

    def get_dates_from_text(self, text: str) -> list[PossibleToken]:
        try:
            date_ents = list(get_dates(text))
        except TypeError:
            date_ents = []
        date_ents.sort(key=lambda d: d["location_start"])

        tokens = []
        for d in date_ents:
            tok = PossibleToken("date", d["value"], (d["location_start"], d["location_end"]), 100)
            tokens.append(tok)
        if len(tokens) > 0:
            return tokens

        # try only getting years
        for year in year_parser.year_parser.get_years_with_coords_from_string(text):
            tokens.append(PossibleToken("date", str(year[0]), (year[1], year[2]), 50))
        return tokens

    @staticmethod
    def split_text_by_keywords(text: str) -> list[tuple[str, int]]:
        # noinspection PyTypeChecker
        """
        Split text into slices anchored at recognized registry keywords and return each slice with its start position.

        Parameters:
            text (str): The input string to scan for registry keywords.

        Returns:
            list[tuple[str, int]]: A list of (chunk_text, start_index) tuples where `chunk_text` begins at a detected registry keyword and extends up to the next registry occurrence or a phrase-breaking delimiter (comma or semicolon), and `start_index` is the index of `chunk_text` in the original `text`.
        """
        matches: tuple[re.Match, ...] = tuple(CourtCitationsParser.reg_split_by_registry.finditer(text))
        chunks = []
        for i, match in enumerate(matches):
            ending = -1
            if i < len(matches) - 1:
                ending = matches[i + 1].start() - 1
            phrase_break = CourtCitationsParser.reg_token_end.search(text[match.end() : ending])
            if phrase_break:
                ending = min(ending, phrase_break.start())
            chunks.append((text[match.start() : ending], match.start()))
        return chunks


def _get_eclis(text: str) -> Generator[_Reference]:
    for match in _ECLI_RE.finditer(text):
        parts = match.group().upper().removeprefix("ECLI:").split(":")
        yield _Reference(*match.span(), "ecli", "European Case Law Identifier", match.group(), parts[0], int(parts[2]))


def _get_reporters(text: str) -> Generator[_Reference]:
    for match in _BGE_RE.finditer(text):
        yield _Reference(*match.span(), "reporter", "Entscheidungen des Schweizerischen Bundesgerichts", "", "CH")
    for pattern, names in ((_VOLUME_RE, _VOLUME_REPORTERS), (_YEAR_RE, _YEAR_REPORTERS)):
        for match in pattern.finditer(text):
            reporter = " ".join(match.group("reporter").split())
            start, end = match.span()
            if reporter in _DOUBTFUL_REPORTERS:
                # "Muster AG 2010, 12" and "3 DB 2016, 12"
                if not re.search(r"(?:^|[(\[;,=]|[Vv]gl\.|in|siehe|auch|und)\s*$", text[max(0, start - 10) : start]):
                    continue
                if re.fullmatch(r"\w+\s\d\d,.*", match.group()) or (reporter == "SZ" and "," in match.group()):
                    continue
            groups = match.groupdict()
            pinpoint = groups.get("pinpoint")
            if pinpoint and text[match.start("pinpoint") - 1] != "(":
                page = re.search(r"\d+", groups["page"])
                if not page or int(pinpoint) < int(page.group()):  # the next number of a list, not a page
                    end = match.start("pinpoint") - 2
            if reporter in ("VfSlg", "VwSlg"):
                rest = end
                while more := _MORE_NUMBERS_RE.match(text, rest):
                    rest = more.end()
                    yield _Reference(*more.span("number"), "reporter", names[reporter], more.group("number"))
            year = groups.get("year")
            short_name = re.split(r"[;,]", text[start:end])[0].strip()
            yield _Reference(
                start,
                end,
                "reporter",
                names[reporter],
                short_name,
                None,
                int(year) if year and len(year) == 4 else None,
            )


def _get_dockets(text: str) -> Generator[_Reference]:
    for pattern in (_GERMAN_RE, _AUSTRIAN_RE, _SWISS_RE):
        for match in pattern.finditer(text):
            group = next(name for name, value in match.groupdict().items() if value)
            start, end = match.span()
            while text[start].isspace() or text[start] == "-":
                start += 1
            if group == "vfgh" and not _VFGH_RE.search(text, max(0, start - 400), min(len(text), end + 60)):
                continue
            if group == "canton" and not _CANTON_RE.search(text, max(0, start - 200), min(len(text), end + 60)):
                continue
            name = _COURT_OF_GROUP.get(group, "")
            if group == "federal":
                name = _FEDERAL_NAMES[match.group("federal")]
            elif group == "social" and match.group().startswith("B"):
                name = "Bundessozialgericht"
            elif group == "ogh" and re.match(r"\d+\s?(?:Ob|Os|OCg|Ok)", match.group()):
                name = "Oberster Gerichtshof"
            elif group == "tax" and re.match("GmS|GS", match.group()):
                name = "Gemeinsamer Senat der obersten Gerichtshöfe des Bundes" if match.group()[1] == "m" else ""
            yield _Reference(start, end, "docket", name, "", _COUNTRY_OF_GROUP[group])
    for match in _EUROPEAN_RE.finditer(text):
        name = "Gericht der Europäischen Union" if match.group("sign") == "T" else "Gerichtshof der Europäischen Union"
        yield _Reference(*match.span(), "docket", "" if match.group("sign") == "F" else name, "", "EU")
    for match in _STRASBOURG_RE.finditer(text):
        if _STRASBOURG_COURT_RE.search(text, max(0, match.start() - 200), match.start()):
            yield _Reference(*match.span(), "docket", "Europäischer Gerichtshof für Menschenrechte", "", "INT")


parser = CourtCitationsParser()


def get_court_citation_annotations(
    text: str,
    language: str = "de",
) -> Generator[CourtCitationAnnotation]:
    """
    Yield references to decisions. ``name`` is the reporter's full name or the court of a docket number and ``short_name``
    the reference without its page. More attributes: ``kind`` ("docket", "reporter" or "ecli"), ``court``, ``country``,
    ``year`` and ``date``, the date of the decision if it stands next to the docket number.
    """
    yield from parser.parse(text, language)


def get_court_citation_annotation_list(
    text: str,
    language: str = "de",
) -> list[CourtCitationAnnotation]:
    return parser.parse(text, language)


def get_court_citations(text: str, language: str = "de") -> Generator[dict]:
    for citation in parser.parse(text, language):
        yield citation.to_dictionary()


def get_court_citation_list(text: str, language: str = "de") -> list[CourtCitationAnnotation]:
    return parser.parse(text, language)
