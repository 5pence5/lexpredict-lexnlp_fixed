# Sources of the US pack

All retrieved on 2026-12-23. The code was written without opening LexNLP or its data.

| Table in `data/` | Source | Terms |
|---|---|---|
| `usc.tsv.gz` | United States Code in USLM XML, Office of the Law Revision Counsel, https://uscode.house.gov/ | US government work, public domain (17 U.S.C. § 105) |
| `acts.tsv.gz`, `act_sections.tsv.gz` | The same XML; Popular Name Tool `/popularnames/popularnames.html`; Table III `/table3/`; Tables I and II `/tables/usctable1.html`, `/tables/usctable2.html` | Public domain |
| | eCFR XML, https://www.govinfo.gov/bulkdata/ECFR, and fourteen Federal Register documents, for short names of acts | Public domain |
| | 23 volumes of the Caselaw Access Project, https://static.case.law/, for short names of acts | CC0 1.0 |
| `cfr.tsv.gz`, `cfr_dates.tsv`, `cfr_named.tsv` | eCFR versioner API, https://www.ecfr.gov/api/versioner/v1/ | Public domain |
| `scotus.tsv.gz` | Case Citation Finder of the Supreme Court, https://www.supremecourt.gov/opinions/casefinder.aspx | Public domain |
| | Caselaw Access Project metadata for U.S. and S. Ct., https://static.case.law/ | CC0 1.0 |
| `reporters.tsv.gz`, `reporter_court.tsv` | reporters-db 3.2.70, Free Law Project, https://github.com/freelawproject/reporters-db | BSD-2-Clause, `data/licenses/reporters_db-LICENSE.txt` |
| | Caselaw Access Project metadata, for the courts each reporter covers | CC0 1.0 |
| `courts.tsv.gz` | courts-db 0.10.29, Free Law Project, https://github.com/freelawproject/courts-db | BSD-2-Clause, `data/licenses/courts_db-LICENSE.txt` |
| `state_codes.tsv`, `state_code_forms.tsv`, `state_acts.tsv` | Indigo Book 2.0, table T3, https://indigobook.github.io/versions/indigobook-2.0.html | CC0 1.0 |
| | reporters-db `laws.json` | BSD-2-Clause |
| | Official legislature and agency sites, named in the web addresses of `state_codes.tsv` | Government edicts |
| `ucc_states.tsv` | Official code tables of Nebraska, Florida, Ohio, North Dakota, Michigan, Montana, Idaho and Oregon. Section numbers only; no headings or text are kept | Government edicts |

BSD-2-Clause fits an MIT package as long as the two licence texts stay with the data, which is why they are in `data/licenses/`.

Written by hand, from common usage and the sources above: spoken names of laws in `_data.py` (Stark Law, Anti-Kickback
Statute, FCPA and others), the patterns in `_cases.py`, `_laws.py` and `_ref.py`, and the lists in `tools/build_states.py`.

eyecite (BSD-2-Clause) was run as a rival in the benchmark. Its code is not used or copied.
