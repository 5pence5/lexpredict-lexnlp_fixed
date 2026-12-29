# ruff: noqa: E501, SIM102
"""Finds treaties: well-known ones by any of their names, others by their full title.

"the Convention on International Civil Aviation, signed at Chicago on 7 December 1944",
"ILO Conventions Nos. 87 and 98", "SOLAS Chapter VI Regulation 2".
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Final

from lexnext.scanning import Scanner

from ..uk.pinpoints import Pairs, chain_before, find_provisions
from .laws import iso_date

__all__ = ["Treaty", "find_treaties"]

_KNOWN: Final = (
    # id, title, date, names
    ("mlc", "Maritime Labour Convention, 2006", "2006-02-23", r"(?:ILO\s)?Maritime\sLabou?r\sConvention|MLC(?=,?\s\(?2006|\s(?:Convention|requirements|Regulations?|Standards?|Title)\b)"),
    ("solas", "International Convention for the Safety of Life at Sea", "1974-11-01", r"(?:International\s)?Convention\s(?:for|on)\s(?:the\s)?Safety\sof\sLife\sat\sSea|SOLAS(?!\s[A-Z][a-z]+\s(?:[A-Z][a-z]+\s)?(?:Ltd|Limited|Inc|LLC|GmbH|AS|SA|BV)\b)(?=\s(?:Convention|Chapter|regulations?|Regulations?|\(?1974|74|requirements?|[IVX]+[-/ ]|as\samended)|,|\.\s|;|\)|\sand\b|\sor\b)"),
    ("marpol", "International Convention for the Prevention of Pollution from Ships", "1973-11-02", r"(?:International\s)?Convention\sfor\sthe\sPrevention\sof\sPollution\sfrom\sShips|MARPOL(?:\s(?:Convention|73/78|73-78))?"),
    ("stcw", "International Convention on Standards of Training, Certification and Watchkeeping for Seafarers", "1978-07-07", r"(?:International\s)?Convention\son\sStandards\sof\sTraining,?\sCertification\sand\sWatch-?keeping\sfor\sSeafarers|STCW(?:\s(?:Convention|Code|78/95|95|78|F))?"),
    ("load-lines", "International Convention on Load Lines", "1966-04-05", r"(?:International\s)?(?:Convention\son\sLoad\sLines|Load\sLines?\sConvention)"),
    ("imdg", "International Maritime Dangerous Goods Code", None, r"International\sMaritime\sDangerous\sGoods\s(?:\(IMDG\)\s)?Code|IMDG(?:[-\s]Code)?"),
    ("ism", "International Safety Management Code", None, r"International\s(?:Ship\s)?Safety\sManagement\s(?:\(ISM\)\s)?Code|ISM\sCode"),
    ("isps", "International Ship and Port Facility Security Code", None, r"International\s(?:Code\sfor\sthe\sSecurity\sof\sShips\sand\s(?:of\s)?Port\sFacilities|Ship\sand\sPort\sFacility\sSecurity\s(?:\(ISPS\)\s)?Code)|ISPS\sCode"),
    ("york-antwerp", "York-Antwerp Rules", None, r"York[-/\s]Antwerp\sRules"),
    ("hague-rules", "Hague Rules", "1924-08-25", r"Hague\sRules"),
    ("hague-visby", "Hague-Visby Rules", "1968-02-23", r"Hague[-/\s]Visby\sRules"),
    ("hamburg", "United Nations Convention on the Carriage of Goods by Sea", "1978-03-31", r"Hamburg\sRules"),
    ("rotterdam", "Rotterdam Rules", "2008-12-11", r"Rotterdam\sRules"),
    ("athens", "Athens Convention relating to the Carriage of Passengers and their Luggage by Sea", "1974-12-13", r"Athens\sConvention(?:\srelating\sto\sthe\sCarriage\sof\sPassengers\sand\s(?:their|Their)\sLuggage\sby\sSea)?"),
    ("llmc", "Convention on Limitation of Liability for Maritime Claims", "1976-11-19", r"(?:International\s)?Convention\son\s(?:the\s)?Limitation\sof\sLiability\sfor\sMaritime\sClaims|LLMC(?=\s(?:Convention|19|Protocol))(?:\sConvention)?"),
    ("clc", "International Convention on Civil Liability for Oil Pollution Damage", "1969-11-29", r"(?:International\s)?Convention\son\sCivil\sLiability\sfor\sOil\sPollution\sDamage"),
    ("salvage", "International Convention on Salvage", "1989-04-28", r"(?:International\s(?:Convention\son\sSalvage|Salvage\sConvention)|Salvage\sConvention)"),
    ("unclos", "United Nations Convention on the Law of the Sea", "1982-12-10", r"(?:United\sNations\s|UN\s)?Convention\son\sthe\sLaw\sof\sthe\sSea|UNCLOS|LOSC(?=\sArticle)"),
    ("chicago", "Convention on International Civil Aviation", "1944-12-07", r"Convention\son\sInternational\sCivil\sAviation|Chicago\sConvention"),
    ("warsaw", "Convention for the Unification of Certain Rules Relating to International Carriage by Air", "1929-10-12", r"Warsaw\sConvention"),
    ("montreal", "Convention for the Unification of Certain Rules for International Carriage by Air", "1999-05-28", r"Montreal\sConvention"),
    ("montreal-protocol", "Montreal Protocol on Substances that Deplete the Ozone Layer", "1987-09-16", r"Montreal\sProtocol(?:\son\sSubstances\s(?:that|That)\sDeplete\sthe\sOzone\sLayer)?"),
    ("cape-town", "Convention on International Interests in Mobile Equipment", "2001-11-16", r"Cape\sTown\sConvention|Convention\son\sInternational\sInterests\sin\sMobile\sEquipment"),
    ("cmr", "Convention on the Contract for the International Carriage of Goods by Road", "1956-05-19", r"Convention\son\sthe\sContracts?\sfor\sthe\sInternational\sCarriage\sof\sGoods\sby\sRoad|CMR(?=\s(?:Convention|Article|terms|conditions))(?:\sConvention)?"),
    ("cim", "Uniform Rules concerning the Contract of International Carriage of Goods by Rail", None, r"CIM(?=\s(?:Convention|Rules))(?:\s(?:Convention|Rules))"),
    ("cotif", "Convention concerning International Carriage by Rail", "1980-05-09", r"Convention\sconcerning\sInternational\sCarriage\sby\sRail|COTIF"),
    ("unfccc", "United Nations Framework Convention on Climate Change", "1992-05-09", r"(?:United\sNations|UN|U\.N\.)\sFramework\sConvention\son\sClimate\sChange|UNFCCC"),
    ("kyoto", "Kyoto Protocol to the United Nations Framework Convention on Climate Change", "1997-12-11", r"Kyoto\sProtocol(?:\sto\sthe\sUnited\sNations\sFramework\sConvention\son\sClimate\sChange)?"),
    ("paris", "Paris Agreement", "2015-12-12", r"Paris\sAgreement(?=[^.\n]{0,80}\b(?:[Cc]limate|emissions?|UNFCCC|greenhouse|Article\s6))"),
    ("basel", "Basel Convention on the Control of Transboundary Movements of Hazardous Wastes and their Disposal", "1989-03-22", r"Basel\sConvention(?:\son\sthe\sControl\sof\sTransboundary\sMovements\sof\sHazardous\sWastes(?:\sand\s(?:their|Their)\sDisposal)?)?"),
    ("stockholm", "Stockholm Convention on Persistent Organic Pollutants", "2001-05-22", r"Stockholm\sConvention(?:\son\sPersistent\sOrganic\sPollutants)?"),
    ("minamata", "Minamata Convention on Mercury", "2013-10-10", r"Minamata\sConvention(?:\son\sMercury)?"),
    ("cbd", "Convention on Biological Diversity", "1992-06-05", r"(?:United\sNations\s|UN\s)?Convention\son\sBiological\sDiversity"),
    ("nagoya", "Nagoya Protocol", "2010-10-29", r"Nagoya\sProtocol"),
    ("cites", "Convention on International Trade in Endangered Species of Wild Fauna and Flora", "1973-03-03", r"Convention\son\sInternational\sTrade\sin\sEndangered\sSpecies(?:\sof\sWild\sFauna\sand\sFlora)?|CITES"),
    ("ramsar", "Convention on Wetlands of International Importance", "1971-02-02", r"Ramsar\sConvention"),
    ("cisg", "United Nations Convention on Contracts for the International Sale of Goods", "1980-04-11", r"(?:(?:United\sNations|UN|U\.N\.|Vienna)\s)?Convention\s(?:on|for)\s(?:Contracts\sfor\sthe\s)?International\sSale\sof\sGoods|CISG|UN\sSales\sConvention"),
    ("limitation-sale", "Convention on the Limitation Period in the International Sale of Goods", "1974-06-14", r"Convention\son\sthe\sLimitation\sPeriod\sin\sthe\sInternational\sSale\sof\sGoods"),
    ("new-york", "Convention on the Recognition and Enforcement of Foreign Arbitral Awards", "1958-06-10", r"(?:United\sNations\s|UN\s|New\sYork\s)?Convention\son\s(?:the\s)?Recognition\sand\sEnforcement\sof\sForeign\sArbitral\sAwards|New\sYork\sConvention"),
    ("icsid", "Convention on the Settlement of Investment Disputes between States and Nationals of Other States", "1965-03-18", r"Convention\son\sthe\sSettlement\sof\sInvestment\sDisputes(?:\s(?:between|Between)\sStates\sand\sNationals\sof\s(?:other|Other)\sStates)?|(?:ICSID|Washington)\sConvention"),
    ("hague-service", "Convention on the Service Abroad of Judicial and Extrajudicial Documents in Civil or Commercial Matters", "1965-11-15", r"(?:Hague\s)?Convention\son\sthe\sService\sAbroad\sof\sJudicial\sand\sExtrajudicial\sDocuments(?:\sin\sCivil\s(?:or|and)\sCommercial\sMatters)?|Hague\sService\sConvention"),
    ("hague-apostille", "Convention Abolishing the Requirement of Legalisation for Foreign Public Documents", "1961-10-05", r"(?:Hague\s)?Convention\s[Aa]bolishing\sthe\sRequirement\sof\sLegali[sz]ation(?:\sfor\sForeign\sPublic\sDocuments)?|Apostille\sConvention"),
    ("hague-securities", "Convention on the Law Applicable to Certain Rights in Respect of Securities Held with an Intermediary", "2006-07-05", r"Hague\sSecurities\sConvention"),
    ("haccc", "Convention on Choice of Court Agreements", "2005-06-30", r"(?:Hague\s)?Convention\son\sChoice\sof\sCourt\sAgreements"),
    ("vclt", "Vienna Convention on the Law of Treaties", "1969-05-23", r"Vienna\sConvention\son\sthe\sLaw\sof\sTreaties"),
    ("vcdr", "Vienna Convention on Diplomatic Relations", "1961-04-18", r"Vienna\sConvention\son\sDiplomatic\sRelations"),
    ("vccr", "Vienna Convention on Consular Relations", "1963-04-24", r"Vienna\sConvention\son\sConsular\sRelations"),
    ("un-privileges", "Convention on the Privileges and Immunities of the United Nations", "1946-02-13", r"Convention\son\sthe\sPrivileges\sand\sImmunities\sof\sthe\sUnited\sNations"),
    ("agencies-privileges", "Convention on the Privileges and Immunities of the Specialized Agencies", "1947-11-21", r"Convention\son\sthe\sPrivileges\sand\sImmunities\sof\sthe\sSpeciali[sz]ed\sAgencies"),
    ("un-charter", "Charter of the United Nations", "1945-06-26", r"Charter\sof\sthe\sUnited\sNations|(?:United\sNations|UN|U\.N\.)\sCharter"),
    ("udhr", "Universal Declaration of Human Rights", "1948-12-10", r"Universal\sDeclaration\sof\sHuman\sRights"),
    ("iccpr", "International Covenant on Civil and Political Rights", "1966-12-16", r"International\sCovenant\son\sCivil\sand\sPolitical\sRights|ICCPR"),
    ("icescr", "International Covenant on Economic, Social and Cultural Rights", "1966-12-16", r"International\sCovenant\son\sEconomic,?\sSocial\sand\sCultural\sRights|ICESCR"),
    ("crc", "Convention on the Rights of the Child", "1989-11-20", r"(?:United\sNations\s|UN\s)?Convention\son\sthe\sRights\sof\sthe\sChild"),
    ("crpd", "Convention on the Rights of Persons with Disabilities", "2006-12-13", r"(?:United\sNations\s|UN\s)?Convention\son\sthe\sRights\sof\sPersons\swith\sDisabilities"),
    ("uncac", "United Nations Convention against Corruption", "2003-10-31", r"(?:United\sNations|UN)\sConvention\s[Aa]gainst\sCorruption|UNCAC"),
    ("oecd-bribery", "Convention on Combating Bribery of Foreign Public Officials in International Business Transactions", "1997-12-17", r"(?:OECD\s)?Convention\son\sCombat(?:t)?ing\sBribery\sof\sForeign\sPublic\sOfficials(?:\sin\sInternational\sBusiness\sTransactions)?|OECD\s(?:Anti-Bribery|Bribery)\sConvention"),
    ("berne", "Berne Convention for the Protection of Literary and Artistic Works", "1886-09-09", r"Berne\sConvention(?:\sfor\sthe\sProtection\sof\sLiterary\sand\sArtistic\sWorks)?"),
    ("paris-ip", "Paris Convention for the Protection of Industrial Property", "1883-03-20", r"Paris\sConvention(?:\sfor\sthe\sProtection\sof\sIndustrial\sProperty)?"),
    ("trips", "Agreement on Trade-Related Aspects of Intellectual Property Rights", "1994-04-15", r"(?:TRIPS\s)?Agreement\son\sTrade[-\s]Related\sAspects\sof\sIntellectual\sProperty(?:\sRights)?|TRIPS(?:\sAgreement)?"),
    ("pct", "Patent Cooperation Treaty", "1970-06-19", r"Patent\sCo-?operation\sTreaty"),
    ("sar", "International Convention on Maritime Search and Rescue", "1979-04-27", r"(?:International\s)?Convention\son\sMaritime\sSearch\sand\sRescue"),
    ("colreg", "Convention on the International Regulations for Preventing Collisions at Sea", "1972-10-20", r"(?:Convention\son\sthe\s)?International\sRegulations\sfor\sPreventing\sCollisions\sat\sSea(?:,?\s1972)?|COLREGS?"),
    ("tir", "Customs Convention on the International Transport of Goods under Cover of TIR Carnets", "1975-11-14", r"TIR\sConvention"),
)  # fmt: skip
"""Treaties and the codes made under them. Names use one blank; the text may have more."""

_BLANK = r"(?:\s{1,3})"
_ONE = {row[0]: row for row in _KNOWN}
_KNOWN_NAME = Scanner(
    r"(?<![\w/-])(?:"
    + "|".join(rf"(?P<{key.replace('-', '_')}>{names})" for key, _, _, names in _KNOWN).replace(
        r"\s", _BLANK
    )
    + r")(?![\w/-])"
)
_BY_GROUP: Final = {key.replace("-", "_"): key for key in _ONE}
_ROAD = Scanner(r"(?<![\w-])(?P<name>ADR|RID|ADN|IATA[-\s]DGR)(?![\w-])")
_ROAD_TITLES: Final = {
    "ADR": ("adr", "Agreement concerning the International Carriage of Dangerous Goods by Road", "1957-09-30"),
    "RID": ("rid", "Regulation concerning the International Carriage of Dangerous Goods by Rail", None),
    "ADN": ("adn", "European Agreement concerning the International Carriage of Dangerous Goods by Inland Waterways", "2000-05-26"),
}  # fmt: skip
_DANGEROUS = re.compile(
    r"(?i:dangerous|hazardous|\bclass\s{1,2}[1-9]\b|\bby\s{1,2}road\b|\bby\s{1,2}rail\b|inland\s{1,2}waterway|\bIMDG\b|\bRID\b[^\n]{0,60}\bADR\b|\bADR\b[^\n]{0,60}\bRID\b|UN\s{1,2}number)"
)
_DISPUTES = re.compile(r"(?i:dispute|arbitrat|mediat|depositary|receipt|securit|shares?\b)")

_ILO = Scanner(
    r"(?=[ICNT])(?<![\w-])(?:(?:ILO|International\s{1,2}Labou?r\s{1,2}(?:Organi[sz]ation(?:\s{1,2}\(ILO\))?|Office))(?:['\u2019]s)?\s{1,2}(?:Core\s{1,2}|Fundamental\s{1,2})?(?P<before>(?:[A-Z][\w()-]*\s{1,2}(?:(?:and|of|in|to|for|the)\s{1,2}){0,2}){0,10})"
    r"Conventions?|(?<=\bof\s)(?!C)C)"
    r"(?P<title>\s{1,2}(?:on|concerning)\s{1,2}(?:[^.;:()\n]{3,90}?))?(?P<year>,?\s{1,2}(?:19|20)[0-9]{2})?,?\s{0,2}"
    r"\(?\s?(?:C|[Nn]os?\.?|[Nn]umbers?|#)\s{0,2}(?P<first>[0-9]{1,3})(?![0-9])(?P<year2>\s{1,2}of\s{1,2}(?:19|20)[0-9]{2})?"
    r"(?P<more>(?:\s{0,2}(?:,|and|&|or|,\s{0,2}and)\s{1,2}(?:[Nn]o\.?\s{0,2}|C)?[0-9]{1,3}(?![0-9/]|\s{0,2}(?:%|days)))*+)(?:\s?\))?"
)
_ILO_MOST = 192
_ILO_TITLE = re.compile(r"\s{1,2}(?P<title>\([^()\n]{3,80}\)|[A-Z][\w ,()-]{3,80}\))?")

# -- by full title ---------------------------------------------------------------------------------------

_LINK = r"(?:(?:relating|related|with\s{1,2}regard)\s{1,2}to|concerning|regarding|on|for|against|between|of)"
_PLACE = r"[A-Z][\w'\u2019.-]*(?:\s{1,2}(?:de\s{1,2}|of\s{1,2})?[A-Z][\w'\u2019.-]*){0,3}"
_MONTH = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
)
_DATE = rf"(?:[0-9]{{1,2}}(?:st|nd|rd|th)?\s{{1,2}}(?:day\s{{1,2}}of\s{{1,2}}|of\s{{1,2}})?{_MONTH},?\s{{1,2}}[12][0-9]{{3}}|{_MONTH}\s{{1,2}}[0-9]{{1,2}},?\s{{1,2}}[12][0-9]{{3}})"
_SIGNED = re.compile(
    rf"\s{{0,2}},?\s{{1,2}}\(?(?:which\s{{1,2}}was\s{{1,2}})?(?i:signed|done|made|adopted|concluded|opened\s{{1,2}}for\s{{1,2}}signature|open\s{{1,2}}for\s{{1,2}}signature)(?:\s{{1,2}}(?:at|in)\s{{1,2}}(?P<place>(?:the\s{{1,2}}|The\s{{1,2}})?{_PLACE}))?"
    rf",?(?:\s{{1,2}}(?:on\s{{1,2}})?(?:the\s{{1,2}})?(?P<date>{_DATE}))?\)?"
    rf"|\s{{0,2}},?\s{{0,2}}(?:\(\s?(?:{_PLACE},?\s{{1,2}})?(?P<date2>{_DATE})\s?\)|(?:of|dated)\s{{1,2}}(?P<date3>{_DATE}))"
    r"|,?\s{1,2}(?:of\s{1,2}|\(LL\)\s{1,2}|\()?(?P<year>1[89][0-9]{2}|20[0-9]{2})(?![0-9/-])\)?"
)
_TITLE = Scanner(
    r"(?=[A-Z])(?<![\w-])(?P<lead>(?:(?:United\s{1,2}Nations|UN|International|European|Inter-American|African|Regional|Multilateral|Bilateral|Framework|Single|Customs|Double\s{1,2}Tax(?:ation)?|Vienna|Geneva|Hague|Brussels|London|Paris|Rome|New\s{1,2}York|Washington|Lisbon|Lugano|Tokyo|Montreal|Nairobi|Bonn|Bern|Berne|Barcelona|Bamako|Lom\u00e9|Cotonou|Ottawa|Oslo|Budapest|Palau|Nauru|Wellington|Noumea|Apia|Universal|Optional|Additional|Supplementary)\s{1,2}){0,3})"
    rf"(?P<kind>Convention|Treaty|Protocol|Covenant|Arrangement|Agreement)(?P<link>\s{{1,2}}{_LINK})\s{{1,2}}(?:the\s{{1,2}})?(?=[A-Z])"
)
_NAMED = Scanner(
    r"(?=[A-Z])(?<![\w-])(?P<title>[A-Z][\w'\u2019-]*\s{1,2}(?:(?:[A-Z][\w'\u2019-]*|and|of|on|the)\s{1,2}){0,5}(?:Convention|Treaty|Protocol|Covenant))(?![\w-])"
)
_NEXT = re.compile(
    r"(?P<gap>,?\s{1,2}(?:(?:and|of|the|for|to|in|on|or|by|with|from|at|against|between|relating|their|certain|its|respect|as|other|under|into),?\s{1,2}){0,4})"
    r"(?P<word>\([A-Z][^()\n]{1,40}\)|[A-Z][\w'\u2019-]*)"
)
_FIRST = re.compile(r"[A-Z][\w'\u2019-]*")
_EVENT = re.compile(
    r"\s{0,3}(?:,\s{1,2})?(?:(?:was|is|will\s{1,2}be|to\s{1,2}be)\s{1,2}(?:held|hosted|organi[sz]ed)|(?:held|taking\s{1,2}place|takes\s{1,2}place|took\s{1,2}place|starts?|opens)\b)"
)
_ANNUAL = re.compile(r"(?i:\b(?:annual|national|party|trade|yearly|next|this|our)\s{1,2})$")
_STATES = re.compile(
    rf"\s{{1,2}}of\s{{1,2}}(?P<date>{_DATE})\s{{1,2}}between\s{{1,2}}(?:the\s{{1,2}})?(?:Governments?|Republic|Kingdom|States?)\b[^.;\n]{{0,120}}"
)
_STATE_AGREEMENT = Scanner(
    rf"(?=[A-Z])(?<![\w-])(?P<title>(?:[A-Z][\w-]*\s{{1,2}}(?:and\s{{1,2}})?){{1,5}}Agreement)\s{{1,2}}of\s{{1,2}}(?P<date>{_DATE})\s{{1,2}}(?:between|among)\s{{1,2}}(?:the\s{{1,2}})?(?P<who>Governments?\s{{1,2}}of|(?:[A-Z][a-z]+\s{{1,2}}){{0,3}}(?:Republic|Kingdom)\s{{1,2}}of)"
)
_FRENCH = Scanner(
    r"(?<!\w)(?P<title>(?:Convention|Trait\u00e9|Protocole|Accord|Pacte)\s{1,2}(?:internationale?\s{1,2}|multilat\u00e9ral\s{1,2}|europ\u00e9enne\s{1,2})?(?:relati(?:ve|f)\s{1,2}(?:\u00e0|aux?)|sur|pour|concernant|contre)\s{1,2}[^.;:()\n]{4,140}?)"
    r",?\s{1,2}\(?(?:sign\u00e9e?|faite?|conclue?|adopt\u00e9e?|ouverte?\s{1,2}\u00e0\s{1,2}la\s{1,2}signature)\s{1,2}(?:\u00e0|au|aux)\s{1,2}(?P<place>[A-Z\u00c0-\u00dd][\w'\u2019 -]{2,30}?),?\s{1,2}(?:le\s{1,2})?(?P<day>[0-9]{1,2})(?:er)?\s{1,2}(?P<month>janvier|f\u00e9vrier|mars|avril|mai|juin|juillet|ao\u00fbt|septembre|octobre|novembre|d\u00e9cembre)\s{1,2}(?P<year>[12][0-9]{3})"
)
_FR_MONTHS = [
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
]
_KIND_ONLY = frozenset({"the", "this", "that", "and", "of", "on", "said", "convention", "treaty", "protocol", "under", "such", "communication", "coordination", "security", "test", "clinical", "study", "trial", "safety", "network", "internet", "transfer", "communications", "testing", "quality", "site", "consent", "decree", "constitutional", "democratic", "republican", "party", "national", "annual", "definitive", "present", "original", "amended", "final", "draft", "to", "in", "by", "for", "with", "all", "research", "treatment", "validation", "each", "any", "no", "applicable", "relevant", "data", "standard", "operating", "naming", "accounting", "drug", "business"})  # fmt: skip
_GRID = re.compile(r"\s{0,2}\(?(?:Sponsor|Study|v\.|version|Number|No\.?\s[0-9A-Z]|\u00ae)")
_SHORT = re.compile(
    r"""\s{0,3},?\s{0,2}\((?:(?i:hereinafter|hereafter|herein|the|referred\s{1,2}to\s{1,2}as|called|as|amended|or|,)\s{1,2}){0,6}(?P<open>["\u201c\u2018']?)(?:[Tt]he\s{1,2})?(?P<name>[A-Z][\w /-]{1,48})["\u201d\u2019']?\s?\)"""
)
_FITS = re.compile(
    r"(?:[A-Z][A-Za-z&]*[A-Z]{1,8}|.*\b(?:Convention|Treaty|Protocol|Agreement|Covenant|Arrangement|Charter))\Z"
)
_AFTER_LAW = re.compile(
    r"(?P<head>\s{1,2}(?:Chapter|Ch\.|Annex|Title)\s{1,2}(?P<group>[IVXLC]{1,6}|[0-9]{1,3})(?:[-/][0-9A-Z]{1,3})?(?![\w]))?(?P<tail>,?\s{1,2}(?:Regulation|Reg\.|Article|Art\.|Rule|Standard)\s{1,2}(?P<unit>[A-Z]?(?:[IVX]{1,5}|[0-9]{1,4})(?:[-/.][0-9]{1,3}){0,3})(?![\w]))?"
)
_TO_TREATY = re.compile(r"\s{1,3}(?:of|to|in|under)\s{1,3}(?:the\s{1,3}|that\s{1,3})?$")


@dataclass(slots=True)
class Treaty:
    """A treaty named in the text, or one provision of it."""

    start: int
    end: int
    title: str
    work_id: str | None = None
    date: str | None = None
    rule: str = "treaty-title"
    form: str = "full"
    pinpoint: Pairs = ()
    fields: dict[str, str] = field(default_factory=dict)
    antecedent: int | None = None
    source: int = -1
    score: float = 0.8


def _take_date(text: str, treaty: Treaty) -> None:
    """Take in where and when a treaty was signed."""
    for _ in range(2):
        m = _SIGNED.match(text, treaty.end)
        if m is None or m.end() == treaty.end:
            return
        spelled = m["date"] or m["date2"] or m["date3"]
        if not (spelled or m["year"] or m["place"]):
            return
        if spelled:
            treaty.date = iso_date(spelled) or treaty.date
        elif m["year"] and treaty.work_id is None:
            treaty.date = treaty.date or m["year"]
        elif m["year"]:
            treaty.fields["version"] = m["year"]
        if m["place"]:
            treaty.fields["place"] = " ".join(m["place"].split())
        treaty.end = m.end()
        if text[treaty.end - 1] == ")" and "(" not in m[0]:
            treaty.end -= 1


def _known(text: str) -> Iterator[Treaty]:
    for m in _KNOWN_NAME.finditer(text):
        key, title, date, _ = _ONE[_BY_GROUP[m.lastgroup or ""]]
        treaty = Treaty(m.start(), m.end(), title, f"int:{key}", date, "treaty-known", score=0.95)
        treaty.form = "short" if len(m[0]) < 12 else "full"
        _take_date(text, treaty)
        treaty.date = date or treaty.date
        yield treaty
    roads = list(_ROAD.finditer(text))
    for m in roads:
        near = text[max(0, m.start() - 200) : m.end() + 120]
        if m["name"] not in _ROAD_TITLES or not _DANGEROUS.search(near) or _DISPUTES.search(near):
            continue
        key, title, date = _ROAD_TITLES[m["name"]]
        yield Treaty(
            m.start(), m.end(), title, f"int:{key}", date, "treaty-known", "short", score=0.7
        )


def _labour(text: str) -> Iterator[Treaty]:
    for m in _ILO.finditer(text):
        numbers = [(m.start("first"), m["first"])]
        numbers += [(m.start("more") + n.start(), n[0]) for n in re.finditer(r"[0-9]+", m["more"])]
        numbers = [(at, n) for at, n in numbers if 1 <= int(n) <= _ILO_MOST]
        named = " ".join(((m["before"] or "") + "Convention" + (m["title"] or "")).split())
        for index, (at, number) in enumerate(numbers):
            last = index == len(numbers) - 1
            end = (m.end() if last else at + len(number)) if index or not last else m.end()
            title = (
                named
                if len(numbers) == 1 and named != "Convention"
                else f"ILO Convention No. {number}"
            )
            yield Treaty(
                m.start() if index == 0 else at, end, title, f"int:ilo-c{int(number):03}",
                rule="treaty-ilo", fields={"number": number}, score=0.95,
            )  # fmt: skip


def _titled(text: str) -> Iterator[Treaty]:
    for m in _TITLE.finditer(text):
        first = _FIRST.match(text, m.end())
        end = first.end() if first else m.end()
        words = 1
        for _ in range(28):
            more = _NEXT.match(text, end)
            if more is None:
                break
            end, words = more.end(), words + 1
        if _EVENT.match(text, end) or _ANNUAL.search(text, max(0, m.start() - 12), m.start()):
            continue
        treaty = Treaty(m.start(), end, " ".join(text[m.start() : end].split()))
        _take_date(text, treaty)
        placed = treaty.date is not None or "place" in treaty.fields
        kind = m["kind"]
        if kind in ("Agreement", "Arrangement"):
            # Private parties make agreements too. States sign theirs at a place.
            ours = m["lead"].strip() or (
                m["link"].split()[0] in ("on", "concerning", "for") and "place" in treaty.fields
            )
            if (
                not ours
                or (kind == "Agreement" and not placed and words < 4)
                or re.match(
                    r"(?:Framework|Supplementary|Additional|Single|London|Paris|New\s+York|International|Regional|Washington)\s+Agreement",
                    text[m.start() :],
                )
            ):
                continue
            if m["link"].split()[0] in ("between", "of") and not placed:
                continue
        elif (kind == "Protocol" and not (placed or m["lead"].strip())) or (
            words < 2 and not placed and not m["lead"].strip()
        ):
            continue
        yield treaty
    for m in _STATE_AGREEMENT.finditer(text):
        yield Treaty(
            m.start("title"),
            m.end("date"),
            " ".join(m["title"].split()),
            date=iso_date(m["date"]),
            score=0.85,
        )
    for m in _NAMED.finditer(text):
        start = m.start("title")
        words_ = list(re.finditer(r"\S+", m["title"]))
        while words_ and (
            words_[0][0][0].islower()
            or words_[0][0].lower()
            in {
                "the",
                "this",
                "that",
                "under",
                "of",
                "such",
                "each",
                "all",
                "in",
                "to",
                "recalling",
                "article",
                "both",
            }
        ):
            words_.pop(0)
        plain = [w[0].lower() for w in words_[:-1]]
        if (
            not plain
            or all(w in _KIND_ONLY for w in plain)
            or "the" in plain
            or _GRID.match(text, m.end())
        ):
            continue
        kind = words_[-1][0]
        treaty = Treaty(
            start + words_[0].start(),
            m.end(),
            " ".join(text[start + words_[0].start() : m.end()].split()),
            score=0.6,
        )
        _take_date(text, treaty)
        if kind != "Treaty" and not (treaty.date or "place" in treaty.fields):
            continue
        yield treaty


def _french(text: str) -> Iterator[Treaty]:
    for m in _FRENCH.finditer(text):
        month = _FR_MONTHS.index(m["month"]) + 1
        yield Treaty(
            m.start(),
            m.end(),
            " ".join(m["title"].split()),
            date=f"{m['year']}-{month:02}-{int(m['day']):02}",
            fields={"place": " ".join(m["place"].split())},
            score=0.9,
        )


def _longest(found: list[Treaty]) -> list[Treaty]:
    # A known treaty beats a longer reading of its title.
    found.sort(key=lambda t: (t.start, t.work_id is None, -t.end))
    kept: list[Treaty] = []
    for item in found:
        last = kept[-1] if kept else None
        if last is None or item.start >= last.end:
            kept.append(item)
        elif item.work_id and not last.work_id and item.end <= last.end:
            if last.end - item.end < 12 or item.start - last.start < 12:
                item.start, item.end = last.start, last.end
                kept[-1] = item
        elif item.work_id == last.work_id and item.end > last.end:
            last.end = item.end
    return kept


_ARTICLE_LEAD = re.compile(r"\bArt(?:icle|\.)\s{1,2}(?P<number>[IVX]{1,5}|[0-9]{1,2}),?\s{1,2}$")


def find_treaties(text: str, locale: str = "") -> list[Treaty]:
    """List the treaties and the provisions of them that a text names."""
    if locale.lower().startswith("fr"):
        found = _longest(list(_french(text)))
    else:
        found = _longest([*_known(text), *_labour(text), *_titled(text)])
        found = _with_short(text, found)
    out: list[Treaty] = []
    provisions = find_provisions(text) if found else []
    ends = [p.end for p in provisions]
    stop = 0
    for item in found:
        item.source = item.start
        at = bisect_right(ends, item.start) - 1
        items = []
        if (
            at >= 0
            and provisions[at].start >= stop
            and _TO_TREATY.fullmatch(text[ends[at] : item.start])
        ):
            items = chain_before(text, provisions, at, stop)
        if items and items[0].path[0][0] == "rule":
            # "Article III rule 6 of the Hague-Visby Rules"
            lead = _ARTICLE_LEAD.search(text, max(stop, items[0].start - 20), items[0].start)
            if lead:
                path = (("article", lead["number"]), *items[0].path)
                items[0] = replace(items[0], start=lead.start(), path=path)
        after = _AFTER_LAW.match(text, item.end) if item.work_id and not items else None
        if after and after.end() > item.end and (after["group"] or after["unit"]):
            head = (after["head"] or "").split()
            if head:
                unit = {"Ch.": "chapter"}.get(head[0], head[0].lower())
                item.pinpoint += ((unit, after["group"]),)
            if after["unit"]:
                word = (after["tail"] or "").strip(" ,").split()[0].lower().rstrip(".")
                item.pinpoint += (
                    ({"reg": "regulation", "art": "article"}.get(word, word), after["unit"]),
                )
            item.end = after.end()
        stop = item.end
        if not items:
            out.append(item)
            continue
        for number, part in enumerate(items):
            last = number == len(items) - 1
            fields = dict(item.fields) | (
                {"range_with": part.range_with} if part.range_with else {}
            )
            out.append(
                Treaty(part.start, item.end if last else part.end, item.title, item.work_id, item.date, item.rule, item.form,
                       tuple(p for p in part.path if p[1]), fields, item.antecedent, item.source, item.score)
            )  # fmt: skip
    return out


def _with_short(text: str, found: list[Treaty]) -> list[Treaty]:
    names: dict[str, Treaty] = {}
    given: list[tuple[int, int]] = []
    for item in found:
        if m := _SHORT.match(text, item.end):
            name = m["name"].strip()
            given.append(m.span())
            if _FITS.match(name) and (m["open"] or name.isupper()):
                names.setdefault(name, item)
        if m := re.compile(
            r"[\"\u201c\u2018](?:the\s{1,2})?(?P<name>[A-Z][^\"\u201d\u2019\n]{1,48})[\"\u201d\u2019]\s{1,2}(?:shall\s{1,2})?means?\s{1,2}(?:the\s{1,2})?$"
        ).search(text, max(0, item.start - 80), item.start):
            if _FITS.match(m["name"]) or re.fullmatch(
                r"[A-Z]{2,6},?\s?(?:19|20)[0-9]{2}", m["name"]
            ):
                names.setdefault(m["name"], item)
    if not names:
        return found
    spelled = "|".join(
        re.escape(n).replace(r"\ ", r"\s{1,3}")
        for n in sorted(names, key=lambda n: (-len(n), n))[:40]
    )
    pattern = re.compile(rf"(?<![\w-])(?:{spelled})(?![\w-])")
    starts = [t.start for t in found]
    more = []
    for m in pattern.finditer(text):
        source = names.get(" ".join(m[0].split()))
        at = bisect_right(starts, m.start())
        if source is None or m.start() < source.end or (at and found[at - 1].end > m.start()):
            continue
        if any(a <= m.start() < b for a, b in given) or (at < len(starts) and starts[at] < m.end()):
            continue
        more.append(
            Treaty(
                m.start(),
                m.end(),
                source.title,
                source.work_id,
                source.date,
                "treaty-short",
                "short",
                fields=dict(source.fields),
                antecedent=source.start,
            )
        )
    return sorted([*found, *more], key=lambda t: t.start)
