# Sources of the UK pack

Gathered on 2026-12-23. The code and the data files were written for this pack. Apart from the two sources in the first
section, only facts were taken: names, dates, number formats and check-digit weights.

## Data taken from a source

### legislation.gov.uk: `data/titles.tsv.gz` and its lookup file `data/titles.index.gz`

Titles, years, numbers and repeal marks of UK legislation, from the site's lists (`/ukpga/data.csv` and so on).

> Contains public sector information licensed under the
> [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

`robots.txt` asks for five seconds between requests, and the download script keeps to it.

### The National Archives, ds-caselaw-utils: `data/courts.json`

The codes and names of courts in England and Wales and of UK tribunals start from `court_names.yaml` and
`neutral_citation_regex.yaml` in https://github.com/nationalarchives/ds-caselaw-utils, under this licence:

```
Copyright (C) 2022 Crown Copyright (The National Archives)

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Judgments were not used

No judgment was copied, and nothing was run over Find Case Law or BAILII. The
[Open Justice Licence](https://caselaw.nationalarchives.gov.uk/open-justice-licence) does not cover computational analysis of
its judgments, and BAILII's terms reserve all rights. Links to both are built from the citation alone. Anyone who wants to
run this pack over Find Case Law in bulk needs a separate licence from The National Archives.

## Courts and law reports: sources of facts

| Source | Licence / terms |
|---|---|
| https://github.com/nationalarchives/ds-caselaw-utils, court_names.yaml, neutral_citation_regex.yaml | MIT, (c) 2022 Crown Copyright (The National Archives) |
| https://caselaw.nationalarchives.gov.uk/courts-and-tribunals | Crown copyright, site terms; one index page, facts only |
| https://www.bailii.org/bailii/citation.html ; /databases.html ; /recent-decisions-{ew,scot,nie,uk}.html | BAILII terms, all rights reserved; index/help pages, facts only |
| https://www.judiciary.uk/guidance-and-resources/practice-note-for-business-and-property-division-ce-file-title-of-proceedings-and-neutral-citation-of-judgments/ | Crown copyright; OGL v3 assumed, licence statement not checked |
| https://www.judiciary.uk/wp-content/uploads/JCO/Documents/Practice+Directions/Tribunals/Form+of+Decisions+and+Neutral+Citation.pdf | as above |
| https://www.judiciary.uk/guidance-and-resources/practice-direction-issued-by-the-senior-president-of-tribunals-employment-appeal-tribunal/ (via search extract) | as above |
| https://www.innertemplelibrary.org.uk/research-and-training/guide-to-neutral-citations/ | (c) Inner Temple Library; facts only |
| https://ecclesiasticallawassociation.org.uk/pdfs/neutralcitations2015.pdf and neutralcitations2016.pdf | (c) Ecclesiastical Law Association site; code facts only |
| https://lawandreligionuk.com/2015/12/28/neutral-citations-for-consistory-court-judgments/ | copyright; cross-check only |
| https://www.scotcourts.gov.uk/ (Court of Session PN 5/2004; judgment headings seen in search extracts) | SCTS copyright; facts only |
| http://www.scottish-land-court.org.uk/decisions | SLC copyright; facts only |
| https://www.judiciaryni.uk/judicial-decisions | Crown copyright; facts only |
| https://libguides.bodleian.ox.ac.uk/law-ni/cases ; /law-scots/cases ; /lawecases/scotland | (c) University of Oxford; facts only |
| https://guides.lib.strath.ac.uk/case-law/citations | (c) University of Strathclyde; facts only |
| https://unimelb.libguides.com/c.php?g=925964&p=6688475 | (c) University of Melbourne; facts only |
| https://www.lincolnsinn.org.uk/wp-content/uploads/2026/03/Green-Guide-law-reports-Jan-2026.pdf | (c) Lincoln's Inn Library; date checks only |
| https://www.middletemple.org.uk/ (Law reports & journals list, April 2019 PDF) | (c) Middle Temple; title checks only |
| https://en.wikisource.org/wiki/Portal:The_English_Reports | CC BY-SA (as stated on the page); date checks only, table not reproduced |
| https://pincite.co.uk/abbreviations ; https://legalabbrevs.cardiff.ac.uk/ | copyright; cross-check only |
| https://vlex.co.uk/ headings seen in search extracts | copyright; citation form only |

### Verified
- E&W codes and suffixes: TNA registry; Inner Temple guide; 2001 and 2002 Practice Directions as quoted there.
- (BP): judiciary.uk Practice Note of 28 Sept 2026; division replaced Chancery on 1 Oct 2026; (Admlty)(Comm)(IPEC)(Pat)(TCC) continue.
- UKUT AAC and UKFTT HESC/SEC/WPAFCC: Practice Statement of 31 Oct 2008. EAT: Practice Direction from 1 Jan 2022.
- ECC diocesan codes, EACC, ECCY, ECECR: Faculty Jurisdiction Practice Notes 1/2015 and 1/2016. (One blog prints EACY; the official note says ECCY.)
- CSIH/CSOH from 1 Jan 2005: Court of Session Practice Note 5/2004. HCJAC/HCJT: BAILII help page.
- Sheriff tokens EDIN, GLA, AIR, DUN, FAL, HAM, DUM from SCTS judgment headings; DUMB from a vLex heading; ABE, AYR, JED, KDY, PER, STI from BAILII index (KDY/JED/STI place names inferred).
- NICA, NIKB, NIQB, NICh, NIFam, NIMaster, NICoroner, NICty, NIMag, NICC, NIDiv, NICom: judiciaryni.uk, Bodleian guide, BAILII index.

### NOT verified, or uncertain
- Sheriff tokens for Inverness, Kilmarnock, Paisley, Livingston, Dunfermline, Greenock, Forfar, Elgin and others: not found, so omitted.
- SLC (Scottish Land Court) and Lands Tribunal for Scotland: no neutral citation evidence; the Land Court's own page uses SLCR reports. Code null.
- First-tier Tribunal for Scotland: uses case references (FTS/HPC/EV/22/1099); code null. NIVT likewise uses references (NIVT 4/26).
- HCJ as a citation code; EWMC (FPC) and EWCC (Fam) forms (BAILII directories exist, citation form not seen); [2010] FAI n (seen as "2010 FAI 44").
- Start years from memory or approximate: SC/* and SAC 2015, UT 2017, FAI 2010, NI codes 2000/2002, NIDiv 2023 (earliest seen), CAT 2001, UKIPTrib 2004,
  UKIAT 2000, UKSIAC 1998, PBRA 2019, UKEAT 1976, EWPCC 1990, UKIT/UKSPC/UKVAT/UKFSM, Costs 2000, and founding years of name-only courts.
- UKFTT HESC 1985 follows FCL (older care-standards decisions given that form); the chamber itself dates from 2008.
- UKUT IAC: 2010 used (chamber creation); TNA registry says 2007. UKAIT: 2005 used; TNA says 2003. UKUT LC/TCC: 2009 used; TNA's later years are its holdings.
- EWCOP tiers and EWFC (B): tiers introduced 2024 and some older decisions re-issued. 2009 is TNA's value for the tiers; 2014 for (B) because the Family Court began then.
- EAT start 2021 is TNA's; the Practice Direction says 2022. (Costs) end year unknown.
- Bracket/volume conventions in reports.json are from general knowledge for most series; they were smoke-tested on 26 sample citations, not audited series by series.
- Report start year unknown, left null: WLR (D), All ER (D), NLJR, CompAR, UKCLR, CTLC, Tr LR, CCLR (Consumer Credit), EPOR, ITCLR, Masons CLR, MHLR, Inquest LR.
- Report dates from memory, not found in the lists read: SCLR, SCCR, GWD, Rep LR, Fam LR, Hous LR, BTC, HRLR, UKHRR, ECDR, L & TR, CILL, Const LJ, Admin LR, CP Rep, WTLR, Arb LR, ECC, justiciary nominates, Irish series, LJ sub-series, FCR 1987, WR, SJ, EG.
- Sources conflict: FSR (1963 start, renamed 1978), Lloyd's Rep Bank (library list 1998-2001; 2003 used), OPLR (library list 1995; 1992 used), BCC (1983 used).
- Official-site links not confirmed from here: Scottish Land Court and parliament.uk (HTTP 403 to scripts); employmenttribunalsni.co.uk and lands-tribunal-scotland.org.uk (no response).


## Identifiers, company prefixes and company types: sources of facts

"Search only" means that the page was seen through a search tool's summary and was not opened.

| Identifier | Source | Licence | Check digit |
|---|---|---|---|
| Company number | Companies House URI guide https://assets.publishing.service.gov.uk/media/5d08c0f340f0b6094a379078/uniformResourceIdentifiersCustomerGuide.pdf ; forum https://forum.companieshouse.gov.uk/t/company-registrationnumber-format/1883 ; suffixes https://chguide.co.uk/general/company-number | Crown copyright (no OGL line in the PDF); forum and chguide: none stated | None exists |
| VAT, original scheme | https://www.taxationweb.co.uk/tax-articles/vat-a-excise-duties/vat-points-of-practice.html | Copyright | Mod 97 |
| VAT, +55 scheme | https://freevatcalculator.co.uk/uk-vat-number-checker/ | Copyright | Mod 97. Not published by HMRC |
| VAT GD and 888 8 | https://www.gov.uk/hmrc-internal-manuals/vat-government-and-public-bodies/vatgpb9400 | OGL v3 | Left out: HMRC says "two check digits" but not how |
| UTR | https://help.sbc.sage.com/en-gb/control-centre-dt/D/CCentreUnique_Taxpayer_Reference.html ; K suffix https://www.gov.uk/pay-self-assessment-tax-bill/bank-details | Sage copyright; OGL v3 | Mod 11. Not published by HMRC. Remainders 0 and 1 return None |
| National Insurance | https://www.gov.uk/hmrc-internal-manuals/national-insurance-manual/nim39110 | OGL v3 | None exists |
| PAYE and Accounts Office | https://assets.publishing.service.gov.uk/media/5a7595b0ed915d506ee7ff3c/MIG_for_RTI_NVREQ_Version_1_v4.2.pdf ; https://assets.publishing.service.gov.uk/media/5f5766a0e90e070997bc8f04/RTI_Data_Item_Guide_21-22_v1-0.pdf | OGL v3 (GOV.UK default) | Accounts Office check letter left out: unpublished |
| NHS number | https://v3.datadictionary.nhs.uk/data_dictionary/attributes/n/nhs/nhs_number_de.asp@shownav=0.html (archived; the live site refused the request) | Crown/NHS copyright | Mod 11 |
| H&C number | https://www.datadictionary.wales.nhs.uk/worddocuments/nhsnumber.htm ; range https://closer.ac.uk/wp-content/uploads/2026/01/CLOSER-resource-NHS-Numbers-and-their-management-systems.pdf (search only) | NHS Wales copyright; not checked | Mod 11 |
| CHI number | https://code.publichealthscotland.scot/phsmethods/articles/chi-operations.html | GPL-2 or later package documentation: prose read, source not opened | Mod 11, or Mod 10 (Luhn) from August 2026 |
| Luhn | https://en.wikipedia.org/wiki/Luhn_algorithm (search only) | CC BY-SA 4.0 | |
| Charity numbers | https://www.gov.uk/government/publications/register-of-merged-charities/mergers-registered-during-2021 ; https://gist.github.com/drkane/22d62e07346084fafdcc7d9f5e1cd661 ; https://findthatcharity.uk/charity/NIC100012 (all search only) | OGL v3; none stated; not checked | None known |
| FCA FRN | https://www.fca.org.uk/news/news-stories/changes-fca-firm-reference-numbers-frns-and-product-reference-numbers-prns | FCA copyright | None known |
| ICO | Register entries, for example https://ico.org.uk/ESDWebPages/Entry/ZA570518 (search only) | OGL v3 | None known |
| SIC 2007 | https://resources.companieshouse.gov.uk/sic/ ; https://github.com/companieshouse/api-enumerations | OGL v3; repository licence not found | None exists |
| SEDOL | https://www.lseg.com/content/dam/lseg/en_us/documents/sedol/sedol-masterfile-service-and-technical-guide-v8.8.pdf | LSEG copyright | Weighted mod 10 |
| ISIN | https://commons.apache.org/validator/apidocs/org/apache/commons/validator/routines/checkdigit/ISINCheckDigit.html (search only) | Apache-2.0 | Luhn over expanded letters |
| LEI | https://cdn.standards.iteh.ai/samples/59771/b4526b6c9dc04897b014c659ed70ad27/ISO-17442-2012.pdf ; 02 to 98 rule https://docs.rs/lei (search only) | ISO copyright; not checked | MOD 97-10 |
| IBAN | https://www.iban.com/country/united-kingdom ; https://rosettacode.org/wiki/IBAN (search only) | Copyright; GFDL | MOD 97-10 |
| Sort code and account | https://www.vocalink.com/media/irllndih/validating-account-numbers-uk-modulus-checking-v870.pdf | Vocalink copyright | Left out: needs Vocalink's weight table, both numbers together |
| EORI | https://www.gov.uk/guidance/economic-operators-registration-and-identification-eori/introduction | OGL v3 | None for all numbers. First nine digits equal the VAT number only for VAT-registered traders |
| UPRN | https://alphagov.github.io/data-standards-authority/standards/UPRN | OGL v3 | None exists |
| HMLR title | https://landregistry.github.io/bgtechdoc/documents/online_owner_verification/OOV_Interface_Spec.pdf ; https://www.whatdotheyknow.com/request/format_of_title_numbers (search only) | Crown copyright | None known |
| Scottish title | https://assets.publishing.service.gov.uk/media/65844baced3c34000d3bfd58/Annex-C-Field-Classifications-and-Explanations-RoS.pdf | OGL v3 (GOV.UK default) | None known |
| SRA | https://www.sra.org.uk/consumers/register/ (entries, search only) | SRA copyright | None known |
| Driving licence | https://www.aph.com/community/holidays/characters-driving-licence-number-really-mean/ ; https://dvcheck.co.uk/guides/driving-licence-number-format (search only) | Copyright | Left out: DVLA does not publish it |
| Postcode | https://assets.publishing.service.gov.uk/media/5a815802e5274a2e8ab537ab/ILRSpecification_2016_17_Appendix_C_Mar2016_v1.pdf ; https://www.gov.uk/government/publications/bulk-data-transfer-for-sponsors-xml-schema | OGL v3 | None exists |
| Patent | https://www.wipo.int/en/web/standards/surveys/ipo-practices/current-num-sys/gb-001 ; https://clarivate.com/intellectual-property/download/dwpi-coverage-united-kingdom/ (search only) | WIPO terms not checked; Clarivate copyright | Left out: the IPO calls the digit internal |
| Trade mark | https://www.citma.org.uk/resources/numbering-for-cloned-eu-trade-marks-in-the-uk.html ; https://citma.org.uk/resources/numbering-for-post-brexit-community-designs-and-international-registrations.html | CITMA copyright | None known |
| D-U-N-S | https://en.wikipedia.org/wiki/Data_Universal_Numbering_System (search only) | CC BY-SA 4.0 | Left out: dropped about 2006 |
| UPN | https://assets.publishing.service.gov.uk/media/5cfa739a40f0b663fd865a6a/UPN_Guide_1.2.pdf | OGL v3 | Mod 23 letter |

Where the licence cell says OGL v3 for a GOV.UK or public body page, that is the site's default. I confirmed it in the document itself only for the UPN guide and the UPRN/USRN standard page.

### Prefixes

- 2012 guide: most prefixes. EN and NR are in the guide.
- CE, CS, FE, OE, PC, SG: https://forum.companieshouse.gov.uk/t/missing-prefixes-in-companies-house-document/10257 and https://www.experian.co.uk/blogs/latest-thinking/guide/company-registration-number/ . PC and SG "added 07/04/17": https://forum.companieshouse.gov.uk/t/company-registrationnumber-format/1883
- BR: https://www.gov.uk/government/publications/overseas-companies-in-the-uk-registration-filing-and-disclosure-obligations/overseas-companies-registered-in-the-uk
- RS and society suffixes: https://mutuals.fca.org.uk/Home/Glossary
- NO as "Other Northern Ireland Company": https://wck2.companieshouse.gov.uk/goWCK/help/en/stdwc/excl_ch.html (search only)
- No new UKEIGs: https://www.lexisnexis.com/en-gb/legal/glossary/uk-economic-interest-grouping-ukeig (search only)
- `current` is my reading of these sources. Companies House publishes no such flag.

### Company types

Name endings were read on legislation.gov.uk (OGL v3): Companies Act 2006 ss 58 to 60; C(AICE) Act 2004 s 33; LLP Act 2000 Sch; Limited Partnerships Act 1907 s 8B; Charities Act 2011 s 212; Charities and Trustee Investment (Scotland) Act 2005 s 52; Co-operative and Community Benefit Societies Act 2014 s 10; the 1969 Northern Ireland Act s 5; Credit Unions Act 1979 s 3; Friendly Societies Act 1992 Sch 3; SI 2001/1228 reg 19; SI 2004/1829 reg 12; SI 2009/2767; SI 2017/1212 reg 17; SI 2018/1298; SI 2018/1299; retained Regulations 2137/85 art 5 and 2157/2001 art 11. Type names: https://github.com/companieshouse/api-enumerations .

Cited from general knowledge and not opened: Companies Act 2006 ss 3, 4, 1043 and Part 34; the 2014 Act s 2; Building Societies Act 1986; Friendly Societies Act 1974; Credit Unions (NI) Order 1985; Further and Higher Education Act 1992; the 1965 Act; the royal charter entry. SLP, PFLP and SPFLP are Companies House labels, not statutory name endings.

## Nicknames

`data/nicknames.json` was written from general knowledge. A test checks that every entry names a law in the title table.
