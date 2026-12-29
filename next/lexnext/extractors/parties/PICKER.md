# Party picker 1.0.0

The weights in `picker.json`: 300 small decision trees that tell which names in an English contract are its
parties. They hold numbers only, and no words of any contract. [How it is used, and how well it works](README.md#the-party-picker).

- SHA-256: `936b31a7779fbe9f345c9ed1a0ee12e80b2408f73cc4cecf68d89bf86201f723`
- Licence: MIT, as the package
- Trained with LightGBM by `tools/parties/train_picker.py`. LightGBM is not needed to use it.

## What it was trained on

671 contracts. None of the 30, 122 or 84 contracts in the README's table was used.

- 438 public contracts and agreements: 401 from [KL3M's dotgov collection](https://huggingface.co/datasets/alea-institute/kl3m-data-dotgov) by the ALEA Institute (CC BY 4.0) and 37 from GOV.UK (Open Government Licence v3.0). Gemma 4 E4B (Apache-2.0) wrote their party lists, and no person checked them.
- 138 contracts from [CUAD v1](https://www.atticusprojectai.org/cuad) by The Atticus Project (CC BY 4.0), with the parties that people marked.
- 95 public contracts, listed below, labelled by Claude.

Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). CC BY 4.0 is at <https://creativecommons.org/licenses/by/4.0/>. The package holds none of these contracts. The picker learned from figures worked out from them.

- [ASB Bank settlement agreement with the Commerce Commission (variation disclosure)](https://comcom.govt.nz/assets/pdf_file/0019/254080/Commerce-Commission-v-ASB-Bank-Limited-Settlement-agreement-23-February-2021.pdf), CC BY 4.0
- [Access Starter Grants - Terms and Conditions](https://www.publications.qld.gov.au/dataset/access-starter-grant-terms-and-conditions), CC BY 4.0
- [Agreement between the British Government and the Government of the Irish Free State in respect of Double Income Tax (14 April 1926)](https://www.irishstatutebook.ie/eli/1926/act/35/schedule/1/enacted/en/html), CC BY 4.0
- [Alumina Refinery (Mitchell Plateau) Second Variation Agreement (1985)](https://www.legislation.wa.gov.au/legislation/statutes.nsf/RedirectURL?OpenAgent&query=mrdoc_28225.docx), CC BY 4.0
- [Casino (Burswood Island) Thirteenth Supplementary Agreement (2015)](https://www.legislation.wa.gov.au/legislation/statutes.nsf/RedirectURL?OpenAgent&query=mrdoc_47998.docx), CC BY 4.0
- [Common Paper Service Level Agreement, Standard Terms v2.0](https://github.com/CommonPaper/SLA), CC BY 4.0
- [Deed of indemnity in favour of Airways Corporation (runway condition reporting)](https://www.treasury.govt.nz/sites/default/files/2025-10/oia-20250610.pdf), CC BY 4.0
- [Diamond (Ashton Joint Venture) First Supplementary Agreement (1983)](https://www.legislation.wa.gov.au/legislation/statutes.nsf/RedirectURL?OpenAgent&query=mrdoc_21058.docx), CC BY 4.0
- [Eastland Network court-enforceable undertaking under s 74A Commerce Act (rebates by tariff code)](https://comcom.govt.nz/assets/pdf_file/0022/267520/Eastland-Network-Limited-Court-enforceable-undertakings-29-September-2021.pdf), CC BY 4.0
- [Oil Refinery (Kwinana) variation agreement, State and BP Refinery (Kwinana) (1985)](https://www.legislation.wa.gov.au/legislation/statutes.nsf/RedirectURL?OpenAgent&query=mrdoc_29360.docx), CC BY 4.0
- [Publishing Agreement and Author Attestation, Journal of the Mississippi State Medical Association](https://zenodo.org/records/25401937), CC BY 4.0
- [Purchase Order schedule: Local Jobs First clauses](https://howqua.content.vic.gov.au/sites/default/files/2022-05/Professional-Advisory-Services-contract-Purchase-order-template.docx), CC BY 4.0
- [Standing Offer Arrangement Order Form - Legal Services](https://www.publications.qld.gov.au/dataset/legal-services-coordination-unit), CC BY 4.0
- [Victorian Common Funding Agreement - Short Form](https://www.vic.gov.au/sites/default/files/2025-10/VCFA-Template-Short-Form-V2.0-Dec2015-%28Locked%29.docx), CC BY 4.0
- [Waka Kotahi NZ Transport Agency - Notice of Facility (NLTP loan 2021-2024)](https://www.treasury.govt.nz/sites/default/files/2022-07/oia-20220075.pdf), CC BY 4.0
- [Balanced Employee Intellectual Property Agreement 2.0.0](https://github.com/github/balanced-employee-ip-agreement/blob/HEAD/Balanced_Employee_IP_Agreement.md), CC0
- [Agency agreement form, Health and Safety Commission and a chief officer of police, 2004](https://www.hse.gov.uk/agency-agreements-memoranda-of-understanding-concordats/2001-to-date.htm), OGL v3.0
- [Agreement between the Culture Secretary and the BBC amending the 2016 Framework Agreement (CP 682)](https://www.gov.uk/government/publications/bbc-charter-and-framework-agreement), OGL v3.0
- [Agreement between the Culture Secretary and the BBC further amending the 2016 Framework Agreement (CP 1460)](https://www.gov.uk/government/publications/bbc-charter-and-framework-agreement), OGL v3.0
- [BDUK New Procurement Pipeline template: Schedule 5.1, Milestone Payments and Claims Procedure (v1.0)](https://www.gov.uk/government/publications/schedule-51-milestone-payments-and-claims-procedure), OGL v3.0
- [Bridon Ropes guarantee payments agreement (Schedules to SI 1990/2330)](https://www.legislation.gov.uk/uksi/1990/2330/made), OGL v3.0
- [Brighton & Hove Libraries room hire terms and conditions](https://www.brighton-hove.gov.uk/libraries-leisure-and-arts/libraries/libraries-room-hire-terms-and-conditions), OGL v3.0
- [Catholic academies: church supplemental agreement (deed)](https://www.gov.uk/government/publications/church-academies-model-documents), OGL v3.0
- [Ceremony booking terms and conditions](https://www.devon.gov.uk/registration-service/terms-and-conditions/), OGL v3.0
- [Civil Service People Survey: joint data controller memorandum](https://www.gov.uk/government/publications/people-survey-privacy-information-notice), OGL v3.0
- [Cladding Safety Scheme: duty of care agreement from cost consultant](https://www.gov.uk/government/publications/cladding-safety-scheme-grant-funding-agreement-and-associated-legal-documents), OGL v3.0
- [DWP and Atos government gateway contract, Schedule 16: invoicing and payment procedures](https://www.gov.uk/government/publications/contract-schedules), OGL v3.0
- [Deed of variation: shared ownership flat lease (2010 model lease)](https://www.gov.uk/guidance/capital-funding-guide/1-shared-ownership), OGL v3.0
- [Draft affordable housing schedule for full planning permission (section 106)](https://www.gov.uk/government/consultations/standard-planning-agreements-for-medium-sized-sites), OGL v3.0
- [EMFF Standard Costs Scheme, Added Value: contract terms and conditions](https://www.gov.wales/copyright-statement), OGL v3.0
- [Educational Recording Agency licensing scheme (Schedule to SI 1990/879)](https://www.legislation.gov.uk/uksi/1990/879/made), OGL v3.0
- [Electricity boards and unions redundancy payments agreement, 20 January 1970 (Schedule to SI 1970/354)](https://www.legislation.gov.uk/uksi/1970/354/schedule/made), OGL v3.0
- [Environment Agency Conditional Licence](https://www.gov.uk/government/publications/environment-agency-conditional-licence), OGL v3.0
- [Example licence to place a beach hut on a council site](https://www.brighton-hove.gov.uk/libraries-leisure-and-arts/seafront/example-beach-hut-licence-terms-and-conditions), OGL v3.0
- [GOTT Model Agreement: Confirmatory Assignment of Intellectual Property Rights](https://www.gov.uk/government/publications/model-agreement-confirmatory-assignment), OGL v3.0
- [HS2 Early Access Agreement renewal letter, Phase 2a (2018)](https://www.gov.uk/government/publications/hs2-phase-two-land-access-agreements), OGL v3.0
- [HS2 licence agreement for sound and vibration monitoring, Phase 2b](https://www.gov.uk/government/publications/hs2-phase-two-land-access-agreements), OGL v3.0
- [HSE training and events booking terms and conditions](https://training.hse.gov.uk/standard-booking-terms/), OGL v3.0
- [Health Service Agreement between the Treasury and the Ministry of Finance for Northern Ireland, 14 April 1971 (Schedule 13 to the Finance Act 1971)](https://www.legislation.gov.uk/ukpga/1971/68/schedule/13/enacted), OGL v3.0
- [Help to Buy: Equity Mortgage 2013-2021 (standard mortgage deed)](https://www.gov.uk/government/publications/help-to-buy-equity-mortgage-example), OGL v3.0
- [Homes England template grazing licence (released under RFI3709)](https://www.gov.uk/government/publications/homes-england-rfi-releases-for-january-2022), OGL v3.0
- [Housing supply delivery agreement letter (example)](https://www.gov.uk/guidance/capital-funding-guide/4-housing-for-rent), OGL v3.0
- [Individual case contract (high cost case) 2018, civil legal aid](https://www.gov.uk/guidance/civil-high-cost-cases-family), OGL v3.0
- [Memorandum of understanding between DCLG and NHBC on housing data](https://www.gov.uk/government/publications/memorandum-of-understanding-between-dclg-and-nhbc--2), OGL v3.0
- [Memorandum of understanding between HSE, the Maritime and Coastguard Agency and MAIB, July 2024](https://www.gov.uk/government/publications/memorandum-of-understanding-between-mca-hse-and-maib), OGL v3.0
- [Memorandum of understanding: insolvency practitioner complaints gateway](https://www.gov.uk/government/publications/insolvency-practitioners-the-provision-of-a-complaints-gateway), OGL v3.0
- [Memorandum on Great British Energy funding for community energy in Wales, January 2026](https://www.gov.wales/memorandum-of-understanding-use-of-uk-government-funding-for-local-and-community-energy-in-wales-html), OGL v3.0
- [Memorandum on ORR duties under the HS1 concession agreement (Schedule 11)](https://www.orr.gov.uk/about/who-we-work-with/agency-agreements-mous), OGL v3.0
- [Model Tenancy Agreement (Northern Ireland)](https://www.communities-ni.gov.uk/articles/crown-copyright-communities), OGL v3.0
- [Model clauses for petroleum exploration licences (Schedule 1 to SI 2004/352)](https://www.legislation.gov.uk/uksi/2004/352/schedule/1/made), OGL v3.0
- [National Records of Scotland: Terms and Conditions for Filming, Recording and Photography](https://www.nrscotland.gov.uk/media/lxfoofaq/nrs-filming-terms-and-conditions.docx), OGL v3.0
- [National partnership agreement on health and wellbeing of people seeking asylum in England, 2025 to 2028](https://www.gov.uk/government/publications/national-partnership-agreement-on-asylum-seeker-health-in-england), OGL v3.0
- [Nauru Island Agreement, 2 July 1919 (Schedule to the Nauru Island Agreement Act 1920)](https://www.legislation.gov.uk/ukpga/Geo5/10-11/27/schedule/enacted), OGL v3.0
- [Open University off-air recording licence scheme and terms (Schedule to SI 1990/2008)](https://www.legislation.gov.uk/uksi/1990/2008/made), OGL v3.0
- [PACE software end user licence agreement (version 4)](https://www.gov.uk/guidance/probabilistic-accident-consequence-evaluation-pace-software), OGL v3.0
- [Public Sector Contract: Call-Off Schedule 14, Performance Levels (v1.0 PA, 2025)](https://www.gov.uk/government/publications/the-public-sector-contract-call-off-schedules), OGL v3.0
- [Revised funding allocation letter to the British Film Institute, 2011-12 (August 2011)](https://www.gov.uk/government/publications/revised-dcms-allocation-letters-2011-12-issued-august-2011), OGL v3.0
- [Sample service level agreement with an independent financial adviser](https://www.gov.uk/guidance/capital-funding-guide/1-shared-ownership), OGL v3.0
- [Skip licence terms and conditions](https://www.devon.gov.uk/roads-and-transport/document/skip-licence-terms-and-conditions/), OGL v3.0
- [Statutory conditions of a croft tenancy (Schedule 2 to the Crofters (Scotland) Act 1993, as enacted)](https://www.legislation.gov.uk/ukpga/1993/44/enacted), OGL v3.0
- [Terms and conditions of use for library exhibitions](https://www.brighton-hove.gov.uk/libraries-leisure-and-arts/libraries/terms-and-conditions-use-library-exhibitions), OGL v3.0
- [UK/Argentina Debt Agreement No.6 (2014), exchange of notes, Treaty Series No. 20 (2016)](https://www.gov.uk/government/publications/ts-no202016-ukargentina-exchange-of-notes-concerning-the-clearance-of-arrears-the-united-kingdomargentina-debt-agreement-no6-2014), OGL v3.0
- [Undertaking given by FDQ to Ofqual, August 2018](https://www.gov.uk/government/publications/fdq-undertaking-august-2018), OGL v3.0
- [Wales and Borders rail franchise 2018: funding and outputs agreement](https://www.gov.uk/government/publications/wales-and-borders-rail-franchise-2018-devolution-agreements), OGL v3.0
- [Agreement establishing an Alliance: OSHA and seven trade bodies and unions, trenching and excavation (June 22, 2023)](https://www.osha.gov/alliances/national/safe-trenching-excavation_agreement_20230622), US government work
- [BLM Form 3600-9, Contract for the Sale of Mineral Materials (June 2025)](https://www.blm.gov/sites/blm.gov/files/3600-009.pdf), US government work
- [Bond for deferral of duty on large yachts imported for sale at boat shows, 19 CFR part 113 appendix C](https://www.govinfo.gov/content/pkg/CFR-2025-title19-vol1/xml/CFR-2025-title19-vol1-part113.xml), US government work
- [Construction contract changes supplement, 48 CFR 852.243-70](https://www.govinfo.gov/content/pkg/CFR-2025-title48-vol5/xml/CFR-2025-title48-vol5-part852.xml), US government work
- [Construction wage rate requirements, price adjustment (actual method), 48 CFR 52.222-32](https://www.govinfo.gov/content/pkg/CFR-2025-title48-vol2/xml/CFR-2025-title48-vol2-part52.xml), US government work
- [Department of the Army permit form, 33 CFR part 325 appendix A](https://www.govinfo.gov/content/pkg/CFR-2024-title33-vol3/xml/CFR-2024-title33-vol3-part325.xml), US government work
- [Economic price adjustment of contract prices based on a price index, 48 CFR 852.216-71](https://www.govinfo.gov/content/pkg/CFR-2025-title48-vol5/xml/CFR-2025-title48-vol5-part852.xml), US government work
- [Financial Assistance/Subsidy Arrangement with Write Your Own flood insurers, 44 CFR part 62 appendix A (2016 edition)](https://www.govinfo.gov/about/policies), US government work
- [HUD-92442M, Construction Contract](https://www.hud.gov/sites/default/files/documents/webpubstandards.pdf), US government work
- [HUD-92452M, Performance Bond - Dual Obligee](https://www.hud.gov/sites/default/files/documents/webpubstandards.pdf), US government work
- [Lunar Sample Display Agreement (Johnson Space Center)](https://www.nasa.gov/wp-content/uploads/2015/09/192355main_short_term_lunar_sample_loan_agreement_package.pdf), US government work
- [Memorandum of Agreement among the General Services Administration, the National Park Service and the National Capital Planning Commission (Pennsylvania Avenue Plan, July 1996)](https://www.govinfo.gov/about/policies), US government work
- [Memorandum of understanding and blanket commodity lien waiver, Commodity Credit Corporation and Farmers Home Administration (July 1980), 7 CFR part 1962 subpart A exhibit B](https://www.govinfo.gov/content/pkg/CFR-2025-title7-vol14/xml/CFR-2025-title7-vol14-part1962.xml), US government work
- [Model self-determination contract, Indian Self-Determination and Education Assistance Act section 108(c), 25 U.S.C. 5329(c)](https://www.govinfo.gov/about/policies), US government work
- [NCCoE Consortium Cooperative Research and Development Agreement (example)](https://www.nist.gov/copyrights-disclaimers), US government work
- [NIH Loan Repayment Program Contract (NIH 2674-12, rev. 10-2019)](https://grants.nih.gov/sites/default/files/LRP-Contract_0.pdf), US government work
- [Offered Lease, Charlestown Navy Yard Food Truck Location (2024)](https://www.nps.gov/aboutus/disclaimer.htm), US government work
- [Relinquishment contract for Southeast Alaska salmon purse seine permit holders, 50 CFR 600.1107 appendix B](https://www.govinfo.gov/about/policies), US government work
- [Ruth L. Kirschstein National Research Service Award Payback Agreement, PHS 6031 (rev. 07/2023)](https://grants.nih.gov/grants/funding/416/phs6031.pdf), US government work
- [SBA Form 1059, Security Agreement](https://www.sba.gov/about-sba/open-government/about-the-sba-gov-website/), US government work
- [SBA Form 147, Note](https://www.sba.gov/about-sba/open-government/about-the-sba-gov-website/), US government work
- [SBA Form 148, Unconditional Guarantee](https://www.sba.gov/about-sba/open-government/about-the-sba-gov-website/), US government work
- [Sample Capital Construction Fund Agreement, 46 CFR part 390 appendix II](https://www.govinfo.gov/about/policies), US government work
- [Sample Student Loan Repayment Program Service Agreement (Attachment 1)](https://piv.opm.gov/policy-data-oversight/pay-leave/student-loan-repayment/sample-agency-plans/attachment1.pdf), US government work
- [Sample letter of agreement for temporary civil aircraft operations at an air force base, 32 CFR part 855 attachment 5](https://www.govinfo.gov/content/pkg/CFR-2025-title32-vol6/xml/CFR-2025-title32-vol6-part855.xml), US government work
- [Self-Help Technical Assistance Grant Agreement, 7 CFR part 1944 subpart I exhibit A](https://www.govinfo.gov/about/policies), US government work
- [Settlement Agreement between the United States and the owners and operators of Marriott at Metro Center Hotel (ADA, 2004)](https://archive.ada.gov/marriottmetro.htm), US government work
- [Settlement Agreement, Unified Care Services, LLC and fifteen other defendants (Paycheck Protection Program loans, January 2025)](https://www.justice.gov/legalpolicies), US government work
- [Settlement Agreement, United Parcel Service, Inc. and DOJ Immigrant and Employee Rights Section (2023)](https://www.justice.gov/legalpolicies), US government work
- [Settlement Agreement, Wise Services, Inc. (False Claims Act, MOX project, 2022)](https://www.justice.gov/legalpolicies), US government work
- [Wholesale power rate schedule SOCO-1-A (2002)](https://www.govinfo.gov/content/pkg/FR-2002-08-08/html/02-20060.htm), US government work
