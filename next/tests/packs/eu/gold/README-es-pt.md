# Spanish and Portuguese gold passages

176 real passages: 85 Spanish (`es.dev` 55, `es.test` 30) and 91 European
Portuguese (`pt.dev` 56, `pt.test` 35). The test passages were labelled later,
for the second measurement, together with the 30 of `nl.test`; the first test
half is now part of the development files. `alt_ids` in the Dutch and Portuguese
test files hold the official id where the labeller had made up a short one. Labels were assigned by an AI model
(Claude) reading each passage, without seeing the extractor or its data. No
human lawyer has reviewed them. A script only turned the chosen labels into
offsets and normalised values. All passages were re-read once after labelling,
and errors found were fixed.

No document is in both splits.

## Sources

| Source | Licence recorded |
|---|---|
| BOE and BORME (statutes, court notices, tenders, registry resolutions, company notices, Constitutional Court rulings) | official texts, TRLPI art. 13; BOE reuse terms |
| EU acts and CJEU judgments (publications.europa.eu) | Decision 2011/833/EU, CC BY 4.0 |
| Diário da República and Tribunal Constitucional | official texts, CDADC art. 8 |
| Portuguese court rulings (dgsi.pt) | official texts, CDADC art. 8 |

dgsi.pt was not reachable, so its rulings were read from the Hugging Face copy
`hugosousa/dgsi`. `source_url` names the dataset row and `source_note` the court
and case number. A row may include the publisher's summary and keyword headings.

Names of private people, their addresses and personal tax numbers were replaced
with invented ones. The invented tax numbers are 111111110, 222222220 and
123456789. In pt-046 the company "A. R. Valente" and its number 509999993 are
also invented, because the real name was a person's name. In those passages the
text differs from the source.

## Extra keys

- `ignore`: spans where labelling is debatable, each with a `why`. A scorer
  should count an extractor hit there neither right nor wrong.
- `internal: true`: a reference to the document's own provisions; `work_id` is null.
- `alt_work_id`: the ECLI, when the text gives one beside a case number.
- `source_note`: see above.

Treat a null `work_id` without `internal` as "a reference, but no id in FORMAT.md fits".

## Reference spans

- A singular "artículo", "art." or "artigo" is inside the span. A plural header
  ("artículos", "arts.", "n.os", "SSTS", "Acórdãos de") is outside it. If the code
  name comes before the list, the first item runs from the code name.
- The official date ("de 1 de octubre") is inside the span. The title is not.
- "aprobado por el Real Decreto Legislativo ..." is a separate reference.
- In a range ("12 a 15") only the two endpoints are labelled.
- "citado real decreto" and "da mesma lei" get the id of the act they point back
  to if it is named in the passage.
- An act named without a provision is labelled, with an empty pinpoint.
- Not references, so in `ignore`: article headings, an act naming itself, gazette
  citations, docket numbers, clauses of contracts and company statutes,
  registry entries, notices and rulings of the proceedings being announced.
- A source typo is labelled as written: "Diretiva 95/45/CE" (for 95/46) is
  `celex:31995L0045`.

## Pinpoints

- Lettered items are `letter` in national law and `point` in EU acts.
- Numbered paragraphs of a judgment, and Spanish "FJ", are `paragraph`.
- "párrafo segundo" and "primeira parte" are `subparagraph`.
- 149.1.18 of the Constitution is article 149, paragraph 1, point 18.
- "Disposición adicional/final" has no unit in FORMAT.md. It uses unit `other`
  with the full name as value.

## Cases and other references

- Ids: `escase:ts/376/2017`, `escase:tc/147/2020`, `escase:tc/auto/159/2016`,
  `ptcase:stj/<case number>`, `cjeu:C-209/78` (the C- is added to old numbers).
- A ruling cited only by court and date, or by a lower court, has a null id.
- Joined CJEU cases give one reference per number. The last one carries the ECLI
  and the paragraph.
- Registry (DGRN/DGSJFP) and other administrative resolutions are kind `other`, null id.
- Treaties: `celex:12012E/TXT` (TFEU), `12012M/TXT` (TEU), `12012P/TXT` (Charter).
  The Montreal and Hague Conventions have a null id.

## Entities

- `company` needs a legal form. The form is in the span; "en liquidación" is not.
  Trade names without a form and public institutes ("I. P.") are in `ignore`.
- `identifier` covers the number only. The scheme is the word used in the text
  (CIF, NIF, NIPC, IBAN, BIC). Treat CIF and NIF as equal.
- `money`: digits and words for the same sum are two labels. Pesetas are ESP and
  escudos PTE. In "de 100 a 1.000 euros" the 100 is in `ignore`.
- `date`: full dates, and month plus year as `2021-04`. Bare years are not
  labelled. A date inside a citation is labelled if it has a year and is in
  `ignore` if it does not.
- `court`: every named court, with its chamber. `name` writes acronyms out.

## Slugs

A scorer should accept the slug or the numbered id. Both columns name the same act.
Old and new versions of a code share one slug.

| Slug | Same act as |
|---|---|
| `esleg:ce` | Constitución Española |
| `esleg:cp` | lo/10/1995 |
| `esleg:ccom` | Código de Comercio |
| `esleg:et` | rdleg/2/2015 |
| `esleg:lsc` | rdleg/1/2010 |
| `esleg:lc` | Ley Concursal: ley/22/2003, later rdleg/1/2020 |
| `esleg:lcsp` | ley/9/2017 |
| `esleg:lbrl` | ley/7/1985 |
| `esleg:lgtel` | ley/11/2022 |
| `esleg:lh`, `esleg:rh` | Ley Hipotecaria, Reglamento Hipotecario |
| `esleg:ln`, `esleg:rn` | Ley del Notariado, Reglamento Notarial |
| `esleg:rrm` | rd/1784/1996 |
| `esleg:litpajd`, `esleg:ritpajd` | rdleg/1/1993, rd/828/1995 |
| `ptleg:crp` | Constituição da República Portuguesa |
| `ptleg:cc` | dl/47344 (Código Civil) |
| `ptleg:cp` | Código Penal |
| `ptleg:cpc` | Código de Processo Civil: old code, then lei/41/2013 |
| `ptleg:cpp` | dl/78/87 |
| `ptleg:ccom` | Código Comercial |
| `ptleg:crc` | Código do Registo Civil |
| `ptleg:ct` | lei/7/2009 (the 2003 code is labelled lei/99/2003) |
| `ptleg:ccj` | Código das Custas Judiciais |
| `ptleg:rcp` | dl/34/2008 |
| `ptleg:cire` | dl/53/2004 |
| `ptleg:ltc` | lei/28/82 |
| `ptleg:ea` | dl/498/72 |
| `ptleg:ebf` | dl/215/89 |
| `ptleg:eparaa` | Estatuto Político-Administrativo da Região Autónoma dos Açores |

All other acts are numbered: `ley`, `lo`, `rd`, `rdl`, `rdleg`, `orden/<ministry>`,
`ar/ley` for Spain; `lei`, `dl`, `decreto`, `decreto-ar`, `portaria` for Portugal.
The CPEREF is `ptleg:dl/132/93`. The Ley de Instituciones de Inversión Colectiva is
`esleg:ley/35/2003`.

## Limits

- Percentages (3 Spanish, 5 Portuguese) and identifiers (7 and 9) are few. Scores
  for those types are not reliable.
- pt-051 to pt-056 come from one gazette issue and are all in dev.
