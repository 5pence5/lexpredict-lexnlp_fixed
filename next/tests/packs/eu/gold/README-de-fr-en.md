# Gold test set: German, French, English with EU citations

269 passages (de 87, fr 95, en 87), labelled by AI models without looking at any extractor code or output.
`{de,fr,en}.dev.jsonl` and `.test.jsonl`; a document is never in both halves of a language. The 90 test passages (30 each) were labelled later for the second measurement; the first test half is now part of the development files.
The candidate passages were picked for having many numbers, so label density is higher than in average text.
A second full read was not done by another person, so expect a few mistakes. Fix the file when you find one.

## Fields beyond the plain ones

- `optional: true`: a sensible extractor may or may not report this. Count it neither as a hit, a miss nor a mistake.
- `internal: true`: the reference points inside its own text ("Article 6 of this Regulation", "paragraph 1", or "§ 34" inside the statute itself). `work_id` is null.
- `alt_ids`: a second identifier in the same citation, such as the ECLI beside a CJEU case number.
- `rendered: true` (8 passages): award notices or company register lines that I laid out from official data fields. The names, numbers, amounts and dates are real; the sentences are mine. Leave them out if you want only original prose.
- `names_replaced: true`: a private person's or a lawyer's name was swapped for an invented one.
- `doc`: the source document key used for the split.

## Law and case references

1. One entry per provision. The first item keeps its marker ("§§ 280", "Articles 7"), the last one keeps the instrument name ("8 of the Charter"), middle items are the bare item. "§ 113 Abs. 1 iVm. Abs. 3 BetrVG" is two entries.
2. A list item inherits the levels it leaves out: "Abs. 1 Satz 1 Nr. 1 und 2" gives a second item with paragraph 1, sentence 1, number 2.
3. Ranges ("Articles 56 to 58", "Abs. 1 bis 3") give the two end points only. The middle is not listed.
4. "ff.", "et suivants" stay outside the pinpoint. They are inside the span only when they sit between the number and the instrument name.
5. The span stops at the act's number. The issuer, date and long title are outside ("Verordnung (EU) Nr. 1215/2012" only). A French or Belgian act keeps the date that follows ("loi n° 78-17 du 6 janvier 1978").
6. An act named without a provision is still a reference. "This Regulation" and "the Charter" as a bare defined term are optional.
7. A provision with no act named takes the act from the passage if the passage makes it plain; otherwise `work_id` is null.
8. Case span: from the first of court, decision type, date or party names to the last of docket number or ECLI. `Rn.`, `paragraph`, `point` go in `pinpoint` (first number only) and are outside the span. Later items under one court start at their date.
9. Joined cases are one reference with the first case number as `work_id`.
10. Parallel reporter citations (NJW, BGHZ, Bull.), Official Journal citations, parliamentary papers, commentary citations and French decisions named only by court and date are optional. BVerfGE cited on its own is required, with `work_id` null.
11. `work_id` for "Senat" decisions is filled only when a reporter in the passage shows the court (BFHE, BGHZ).
12. Contract clauses are `kind: other`, internal and optional. Numbered headings of a judgment's operative part ("Article 2 : La requête est rejetée") are not references.
13. Names of agreements between unions and employers are not labelled.

### work_id forms where FORMAT.md gives no example

- `frleg:code/<name>`: words after "code", without the first "de/du/des/de la", lower case, no accents, hyphens: `frleg:code/travail`, `frleg:code/justice-administrative`, `frleg:code/procedure-civile`, `frleg:code/securite-sociale`. Constitution: `frleg:constitution`.
- `frleg:loi/78-17`, `frleg:ordonnance/58-1067`, `frleg:decret/2012-1246`; when only the date is given, `frleg:loi/1991-07-10`.
- `frcase:<court>/<number>`: `cass/22-15.404` (no pourvoi letter), `ce/8189`, `ta-montreuil/2314322`, `ca-paris/24/00575`, `caa-douai/24DA02367` (the DA in the number means Douai).
- `decase:<court>/<docket>`: courts in lower case, umlauts as ae/oe/ue: `bgh`, `lag-koeln`, `vg-sigmaringen`, `ovg-schleswig-holstein`.
- `deleg:<abbreviation>`; SGB VII is `deleg:sgb-7`, GlüStV 2012 is `deleg:gluestv-2012`. Austrian, Irish, Estonian and Belgian national law has no scheme, so null.
- Treaties, `kind: treaty`: TFEU `celex:12016E`, Charter `celex:12016P`. Other treaties are null.
- French article numbers drop dots and spaces in the pinpoint: `L761-1`, `R40-38-1`. "alinéa" is `subparagraph`; "I", "II" are `paragraph`; "1°" is `number`; "a" is `letter`. In EU acts, `(a)`, "Buchstabe a", "sous a)" are `point`. "Clause"/"Klausel" is `section`. Irish "Regulation 4" is `rule`.

If the packs settle on other keys, map these; the pinpoints and spans still hold.

## Entities

- `date`: full dates, also inside citations and act names, in words or figures. Month and year only is optional (`2025-07`). A day without a year, a bare year and masked dates are not labelled. In "12 février, 13 mars et 24 mars 2026" only the last one is.
- `money`: number, scale word and currency. "1,5 Mio. EUR" gives the full amount. Amounts with no currency beside them (table figures) are not labelled. "FRF" for old francs.
- `percent`: "5 Prozentpunkte" is optional.
- `company`: name with its legal form. "société X" is labelled as X only, with `form` null, even when the form is stated later in the sentence. Well-known names without a form (Apple, Google) are optional. Public bodies, associations and unions are not companies.
- `court`: named courts, also as abbreviations inside citations (BGH, BAG). "The Court", "Gerichtshof", "Senat", "cour d'appel" with no place, and chamber abbreviations (Soc., Crim.) are not labelled. `name` puts German genitives back in the base form and otherwise copies the text. A bracketed translation right after the name is part of the span.
- `identifier` schemes: `de.vat fr.vat lu.vat ie.vat de.hrb de.hra at.fn fr.siren fr.siret lu.rcs ie.cro mt.crn gb.crn lei`, plus one optional `fr.op`. The span is the number, with HRB, HRA or FN when present. There is no IBAN in these passages: I found no real one in openly licensed text.

## Sources and licences

Every line has its own `source_url` and `licence`.

- German court decisions and statutes: official works, public domain (section 5 UrhG), read through Open Legal Data and the bundestag/gesetze repository. The Open Legal Data database as a whole is ODbL; only 27 single decisions are quoted here.
- French decisions, codes, CNIL texts, BALO notices, company agreements: DILA open data, Licence Ouverte 2.0. Attribution: DILA.
- CJEU judgments, EU acts, TED notices: © European Union, reuse with attribution (Decision 2011/833/EU, CC BY 4.0). Only the published versions are authentic.
- Irish acts and statutory instruments: Irish Statute Book, CC BY 4.0.
- LEI data: GLEIF, CC0.

Case names published by the Court of Justice, judges and public office holders keep their names.
