# SPDX-License-Identifier: MIT
# ruff: noqa: E501, RUF001 - long patterns, and dashes and quotes as contracts print them
"""Places where companies are formed, with ISO 3166 codes."""

from __future__ import annotations

import re

_US = """AL Alabama;AK Alaska;AZ Arizona;AR Arkansas;CA California;CO Colorado;CT Connecticut;DE Delaware;DC District of Columbia;FL Florida;GA Georgia;HI Hawaii
ID Idaho;IL Illinois;IN Indiana;IA Iowa;KS Kansas;KY Kentucky;LA Louisiana;ME Maine;MD Maryland;MA Massachusetts;MI Michigan;MN Minnesota;MS Mississippi;MO Missouri
MT Montana;NE Nebraska;NV Nevada;NH New Hampshire;NJ New Jersey;NM New Mexico;NY New York;NC North Carolina;ND North Dakota;OH Ohio;OK Oklahoma;OR Oregon;PA Pennsylvania
PR Puerto Rico;RI Rhode Island;SC South Carolina;SD South Dakota;TN Tennessee;TX Texas;UT Utah;VT Vermont;VA Virginia;WA Washington;WV West Virginia;WI Wisconsin;WY Wyoming"""
_CA = """AB Alberta;BC British Columbia;MB Manitoba;NB New Brunswick;NL Newfoundland;NS Nova Scotia;ON Ontario;PE Prince Edward Island;QC Quebec;SK Saskatchewan;YT Yukon"""
_AU = """NSW New South Wales;VIC Victoria;QLD Queensland;WA Western Australia;SA South Australia;TAS Tasmania"""
_COUNTRIES = """AR Argentina;AU Australia;AT Austria;BS Bahamas;BH Bahrain;BB Barbados;BE Belgium;BZ Belize;BM Bermuda;BR Brazil;VG British Virgin Islands;BG Bulgaria;CA Canada
KY Cayman Islands;CL Chile;CN People's Republic of China;CN PRC;CN P.R.C.;CN P.R. China;TW Republic of China;TW R.O.C.;CN China;CO Colombia;CR Costa Rica;HR Croatia;CY Cyprus;CZ Czech Republic;DK Denmark;EG Egypt;GB-EAW England and Wales
GB-ENG England;GB-WLS Wales;GB-SCT Scotland;GB-NIR Northern Ireland;GB United Kingdom;GB Great Britain;GB U.K.;GB UK;EE Estonia;FI Finland;FR France;DE Federal Republic of Germany;DE Germany;GI Gibraltar;GR Greece
GG Guernsey;HK Hong Kong;HU Hungary;IS Iceland;IN India;ID Indonesia;IE Republic of Ireland;IE Ireland;IM Isle of Man;IL Israel;IT Italy;JP Japan;JE Jersey;JO Jordan;KE Kenya;KR Republic of Korea
KR South Korea;KR Korea;KW Kuwait;LV Latvia;LI Liechtenstein;LT Lithuania;LU Luxembourg;MY Malaysia;MT Malta;MH Marshall Islands;MU Mauritius;MX Mexico;MC Monaco;NL Netherlands;NZ New Zealand;NG Nigeria
NO Norway;PK Pakistan;PA Panama;PE Peru;PH Philippines;PL Poland;PT Portugal;QA Qatar;RO Romania;RU Russian Federation;RU Russia;SA Saudi Arabia;SG Singapore;SK Slovakia;SI Slovenia;ZA South Africa
ES Spain;SE Sweden;CH Switzerland;TW Taiwan;TH Thailand;TR Turkey;UA Ukraine;AE United Arab Emirates;AE Dubai;UY Uruguay;US United States of America;US United States;VU Vanuatu;VE Venezuela;VN Vietnam"""
_ADJECTIVES = """AU Australian;AT Austrian;BE Belgian;BM Bermudian;BR Brazilian;VG BVI;CA Canadian;KY Cayman;CN Chinese;DK Danish;NL Dutch;GB-ENG English;FI Finnish;FR French;DE German;GR Greek;IN Indian;IE Irish
IL Israeli;IT Italian;JP Japanese;KR Korean;LU Luxembourgish;MX Mexican;NO Norwegian;PL Polish;PT Portuguese;RU Russian;GB-SCT Scottish;SG Singaporean;ZA South African;ES Spanish;SE Swedish;CH Swiss;TW Taiwanese;TR Turkish;GB British"""


def _load() -> dict[str, str]:
    codes: dict[str, str] = {}
    for prefix, block in (
        ("AU-", _AU),
        ("CA-", _CA),
        ("US-", _US),
        ("", _COUNTRIES),
        ("", _ADJECTIVES),
    ):
        for item in re.split(r"[;\n]", block):
            code, name = item.split(" ", 1)
            codes[name.lower()] = prefix + code
    return codes


PLACE_CODES = _load()
COUNTRIES = frozenset(i.split(" ", 1)[1].lower() for i in re.split(r"[;\n]", _COUNTRIES))
PLACE = (
    "(?:"
    + "|".join(
        re.escape(name).replace(r"\ ", r"\s+").replace("'", "['’]")
        for name in sorted(PLACE_CODES, key=len, reverse=True)
    )
    + r")(?!\w)"
)


def place_code(name: str) -> str | None:
    """Return the ISO 3166 code for a place as written in a contract."""
    key = re.sub(r"\s+", " ", name).replace("’", "'").lower().strip()
    key = re.sub(
        r"^(?:the\s+)?(?:(?:state|commonwealth|province|laws)\s+of\s+)?(?:the\s+)?", "", key
    )
    return PLACE_CODES.get(key)
