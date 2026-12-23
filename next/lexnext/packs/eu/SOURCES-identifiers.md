# Sources of the numbers that need no language

Retrieved 2026-12-23. This covers `data/identifiers.toml` and `checks.py`.

Shapes, lengths and check digit rules are facts. They were written down afresh for this pack, no table or code was
copied, and no source code of another library was opened. (Two web searches showed summaries of third-party validators
that repeat the Polish, Swiss and Norwegian weights. Those weights are published facts and the data below confirms them.)

## Read this first

There is no single public page of the European Commission with the check digit rules of all member states: the VIES pages
only offer the look-up. So most rules rest on this evidence instead of on an official text:

1. Each rule was run over every number of that kind in Wikidata and in a sample of GLEIF records (table below).
2. Of the VAT numbers that did not pass, 25 were looked up in VIES. It calls 22 of them invalid, so the data was wrong and
   not the rule. The other three were Czech group numbers (699...), for which a rule was then added.
3. 208 VAT numbers of all 27 states and Northern Ireland that VIES calls valid pass. The tests hold five for each.

VIES look-up: https://ec.europa.eu/taxation_customs/vies/

## Rules with an official text that was opened

| Number | Source | What it says |
|---|---|---|
| Norwegian organisation number | https://www.brreg.no/?p=36889 | "The organisation number consists of 9 digits whereof the last digit is a check digit based on a special weighted code, modulus 11. The weighted codes 3, 2, 7, 6, 5, 4, 3 and 2 are used from the first digit onwards." |
| Finnish business id | https://www.vero.fi/globalassets/tietoa-verohallinnosta/ohjelmistokehittajille/yritys--ja-yhteis%C3%B6tunnuksen-ja-henkil%C3%B6tunnuksen-tarkistusmerkin-tarkistuslaskenta.pdf | Weights 2, 4, 8, 5, 10, 9, 7 from the right, sum modulo 11, 0 gives 0, 1 is not used, otherwise 11 minus the rest |
| EUID | Annex to Implementing Regulation (EU) 2021/1042, https://publications.europa.eu/resource/celex/32021R1042 | "The structure of the EUID shall be compliant with ISO 6523": country code, register identifier, registration number, optional verification digit |
| IBAN | IBAN Registry of June 2012, by SWIFT for ISO 13616, on the site of the Bank of Guatemala: https://www.banguat.gob.gt/sites/default/files/banguat/publica/spagos/IBAN_Registry_June_2012_GT1.pdf | Length and structure of the countries registered by then. All 59 examples in it pass, but for Costa Rica, which has since gone from 21 to 22 characters |
| ISIN prefixes XA to XD | https://anna-web.org/faq-page/ | "ISINs with a two-letter prefix of XA, XB, XC and XD are assigned by substitute numbering agencies" |

Not opened, known only through a search summary: Statistics Denmark on the CVR number (modulus 11), Swedish Customs on
EORI (country code and up to 15 characters), CNMV on the ISIN prefix XS, ANNA's member list on EZ. The prefix EU is there because
Wikidata has such ISINs.

## IBAN countries added after 2012

SWIFT's own site refused our script (HTTP 403), so the current registry was not read. The lengths of the newer
countries (BR, BY, BI, DJ, EG, FK, HN, IQ, JO, LC, LY, MN, NI, OM, PS, QA, RU, SC, SD, SO, ST, SV, TL, UA, VA, XK, YE, and the
new length of CR) were compared with the examples at https://www.iban.com/structure. Their inner layout (digits or letters) comes
from general knowledge and was only checked against those examples. Compare it with the registry when someone can open it.

## Data used to try the rules

| Source | Licence, in its own words |
|---|---|
| GLEIF, https://api.gleif.org/api/v1/lei-records | "The data available through the Access Service are provided under the CC0 licence, see CC0 1.0 Universal (CC0 1.0)" (https://www.gleif.org/en/meta/lei-data-terms-of-use) |
| Wikidata, properties P3608, P1059, P2333, P6460, P4829, P4156, P946, P1278, P13790 | "All structured data from the main, Property, Lexeme, and EntitySchema namespaces is available under the Creative Commons CC0 License" (https://www.wikidata.org/wiki/Wikidata:Licensing) |
| Bioregistry, record `euid`, https://bioregistry.io/api/registry/euid: register codes of the EUID | Its README puts the data under the "CC0 1.0 Universal License" (https://github.com/biopragmatics/bioregistry) |

The repository holds about 230 of these numbers, in the tests.

## Results

Right means the check passes. The numbers that fail are nearly all typing errors or numbers of another kind in Wikidata.

VAT numbers (Wikidata), right of all with the right shape: AT 337/338, BE 424/425, BG 57/57, CY 22/22, CZ 729/732 (one has no check
digit), DE 4541/4550, DK 124/124, EE 129/130, EL 654/654, ES 3221/3230, FI 1253/1254, FR 2223/2246 (six with letters, no check), HR 102/103,
HU 143/143, IE 54/55, IT 1479/1479, LT 107/108, LU 44/44, LV 142/142, MT 14/14, NL 270/271, NO 13/13, PL 791/799, PT 919/919,
RO 323/325, SE 295/297, SI 85/85, SK 78/79, CH 12/12. XI: no list, but all 358 British numbers pass the same rule.

Register numbers (GLEIF, some with Wikidata): AT 374/374, BE 395/395, BG 339/339, CH 3767/3769, CZ 20335/20336, DK 6566/6569, EE 400/400,
FI 399/399, IS 386/386, IT 366/366 and 10/10 with 16 characters, LT 392/392, LV 395/395, NO 12141/12141, PL REGON 142/142, PT 386/386,
RO 238/238, SE 4273/4276, SI 400/400, SK 385/385. LEI: all 12,400 from GLEIF. ISIN 10203/10249. EUID: all 3,000 have a known shape.

No public list was found to try these on: the Dutch RSIN rule by itself (it is the base of the VAT number, which was tried),
the branch forms of the Bulgarian (13 digits) and Polish (14 digits) numbers, and the old Irish form 1A23456T.

One changed digit is caught in all but 1 to 5 of 100 cases for most rules. The last two digits of Dutch and Swedish VAT
numbers and the last three of Slovenian register numbers are not covered by any check digit.

## Numbers with no check digit

Their check is unknown or does not exist, so `valid` is `None` and most need their label: KvK, KRS, CRO, RCS Luxembourg, REA, HE, C (Malta),
ΓΕΜΗ, MBS, cégjegyzékszám, J40/..., FL-..., EORI, ELF, BIC, EUID.
