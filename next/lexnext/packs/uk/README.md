# United Kingdom pack

Finds legal references and registered numbers from England and Wales, Scotland and Northern Ireland, and links them to
official pages. It works offline: links are built from the reference and are never fetched.

```python
from lexnext import extract

for item in extract("See section 172(1)(a) of the Companies Act 2006.", locale="en"):
    print(item.text, item.value.id, item.value.url)
```

## What it finds

| Kind | What | Extractor |
|---|---|---|
| `citation.legislation` | Acts of every UK parliament and assembly, statutory instruments, Church Measures and retained EU law, down to the exact provision | `uk.legislation` |
| `citation.rule` | Court rules (CPR, FPR, Criminal Procedure Rules, Rules of the Court of Session) and CPR Practice Directions | `uk.legislation` |
| `citation.case` | Neutral citations and about 300 series of law reports, with the case name in `title` | `uk.cases` |
| `citation.court` | Courts and tribunals named in the text, and phrases such as "the courts of England and Wales" | `uk.courts` |
| `identifier.*` | The numbers below | `uk.numbers` |

Relations: `citation.antecedent` joins a short form to the full reference, and `citation.parallel` joins two citations of one
decision.

### Identifier schemes

| Kind | Schemes |
|---|---|
| `identifier.company` | `gb.company`, `duns` |
| `identifier.tax` | `gb.vat`, `gb.utr`, `gb.paye`, `gb.accounts_office`, `gb.eori` |
| `identifier.bank` | `gb.sort_code`, `gb.bank_account` |
| `identifier.security` | `gb.sedol` |
| `identifier.person` | `gb.nino`, `gb.nhs`, `gb.chi` (Scotland), `gb.hsc` (Northern Ireland), `gb.driver`, `gb.upn` |
| `identifier.other` | `gb.charity`, `gb.fca_frn`, `gb.ico`, `gb.sra`, `gb.title_number`, `gb.uprn`, `gb.sic`, `gb.patent`, `gb.trade_mark`, `gb.postcode` |

`valid` is `True` or `False` only where a check digit exists and its method is known: VAT, UTR, NHS, CHI, H&C, SEDOL
and UPN. It is `None` for the rest. HM Revenue and Customs does not publish the VAT and UTR methods, so for those
`False` is a strong warning, not proof. `gb.company` values carry the kind of entity and a Companies House link in `fields`.

`companies.company_types("Acme Ltd")` returns the types a name ending can show, with the law behind each.
`identifiers` holds every check as a plain function.

## Identifiers of laws and cases

| Scheme | Example | Meaning |
|---|---|---|
| `ukleg:` | `ukleg:ukpga/2006/46/section/172/1/a` | The path on legislation.gov.uk |
| `ukncn:` | `ukncn:uksc/2020/5`, `ukncn:ewca/civ/2013/1146` | Neutral citation |
| `ukrep:` | `ukrep:ac/1932/562`, `ukrep:sc/1964/hl/28` | Law report: series, year or volume, page |
| `ukcourt:` | `ukcourt:ewhc/ch` | One court |
| `ukcourts:` | `ukcourts:gb-eaw` | All the courts of a jurisdiction |
| `ukpd:` | `ukpd:cpr/7a#paragraph_4.2` | Practice Direction |

High Court numbers from 2002 are shared by all divisions, so `[2012] EWHC 10 (Ch)` and `[2012] EWHC 10` have one id.

## Choices

- **Never a guess.** Where two laws fit, `status` is `ambiguous` and `candidates` lists them. Where the pack does not know an
  Act, it reports nothing, and it does not attach "that Act" or "section 5" to an earlier law across it.
- **One result for each provision.** "sections 171 and 172 of the Companies Act 2006" gives two. A range gives its two
  written ends, and each has `range_with`.
- **Repealed laws** have the field `ended`. The link still opens the site's page for them.
- **Old Acts** of the parliaments before 1801 link to the Act and not to the section, because the site numbers those in
  several ways.
- **Foreign law stays out.** Titles shared with other countries need the exact UK year, and "of Bermuda", "(Cth)" and the
  like rule a match out. A court name used in many countries needs a sign of the UK nearby.
- **Slips in a title.** "Contract (Right of Third Parties) Act 1999" finds the 1999 Act, with a lower score. Only small words
  and plurals may differ, and the year must be right.
- **FOIA** counts as the UK Act where the document names other UK law and nothing American.
- **EU legislation, EU cases, ECLI, IBAN, LEI and ISIN** belong to the EU pack. This pack covers the retained versions, such as UK GDPR.

## Known gaps

- Court rules are the weakest part: about a third of those in the held-back passages were missed.
- Lower-case titles ("companies act 2006"), titles split by a hyphen at a line end, and "SI 1833 of 1998".
- The FCA Handbook, the Takeover Code, Rules of the Supreme Court orders and institutional arbitration rules.
- Foreign Acts that share title and year with a UK Act, when nothing nearby names the country.
- Local Acts, and private Acts before 1801.
- Sort codes and account numbers are checked for shape only. The industry's check needs a licensed table.

## Results

Measured on 2026-12-23. The passages were written and labelled by an AI and no person has checked them, so the first table is
agreement with those labels, not accuracy. The held-back half was scored once, after all tuning was finished. A separate check
is harder: on 40 excerpts of real UK contracts, labelled by an AI that did not see this pack, it found 84% of the laws and
86% of its answers were right. Titles added after these scores are not counted in them.

| 30 held-back passages | Labels | Found with the exact span | Right law, case or number | Extra results |
|---|---|---|---|---|
| Legislation | 103 | 96 | 95 | 3 |
| Court rules | 14 | 7 | 9 | 0 |
| Cases | 46 | 46 | 46 | 0 |
| Courts | 18 | 18 | 18 | 0 |
| Identifiers | 38 | 31 | 31 | 0 |

IBAN, LEI and ISIN are left out, because the European pack finds those.

| Other checks | Result |
|---|---|
| Citations marked up by the editors of legislation.gov.uk, documents used for tuning | 4,880 of 4,916 found (99%) |
| The same, documents held back and scored once | 891 of 966 found (92%) |
| 600 contracts, nearly all American (16.6 million characters) | 58 results, nearly all of them real UK references |

A "right" result can have a span that is slightly off, which is why court rules have more right than exact.

## Updating the titles

```
python lexnext/packs/uk/tools/fetch_legislation_titles.py CACHE
python lexnext/packs/uk/tools/build_titles.py CACHE
```

The site asks for five seconds between requests, so a full download takes about three hours. It can be stopped and resumed. The build stops if a year is missing or a list ends too early. The file holds 178,000 titles.

## Tests

`tests/packs/uk/labels` holds 60 passages with labels made by an AI. `test_answer_key.py` checks that scores on the
development half do not drop.
