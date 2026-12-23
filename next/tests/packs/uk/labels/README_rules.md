# UK rules and identifiers test set

72 original passages: `rules_dev.jsonl` (36, tune on it) and `rules_test.jsonl` (36, report totals only). Written 2026-12-23
without looking at any extractor or at the earlier test split. Same format and rules as `README.md`; only what
that file does not cover is below. MIT, original text; people, disputes and numbers are invented (numbers may match real ones by chance).

**Labelled by `ai`** (Claude), proofread once, not checked by a person. Instrument numbers of most rules were confirmed by web search
(CPR and FPR were given; SI 1993/1956, SI 2016/1024 and most Acts are from memory). Rule, paragraph and FCA/PRA/Code pinpoints
are mostly from memory: treat them as text to extract, not as legal advice.

Passages: 28 procedure-rules, 12 regulator-rules, 8 undated-laws, 18 identifiers-layout, 6 hard-negative; split evenly.
`hard_negative` is also true for the American and unknown-country contracts.

## Span decisions

- The rule-book name is in the span with its number: `CPR 3.4(2)(a)`, `CPR r. 31.16(3)`, `Part 3A FPR 2010`, `RSC Ord. 14, r. 4`,
  `COBS 9.4.1 R`, `Rule 2.7 of the Code`. "r.", "rr." and "paragraphs" are in the span of the first item of a list.
- In a list each item is one label. `CPR 3.4(2)(a) and (b)` gives `CPR 3.4(2)(a)` and `(b)`; the value of `(b)` is complete.
- Order and rule, or Practice Direction and paragraph, are one label in either order, also across a comma
  (`PD 9A, para 3`; `Employment Tribunal Procedure Rules 2024, rule 74`).
- `Part 36 offer`: only `Part 36` is labelled. `Order 53 statement`: only `Order 53`.
- `form`: `full` if the quote names the rule book, standard abbreviations included (CPR, FPR, CrimPR, IR 2016, RCS, OCR, RSC, PD + number,
  COBS); `short` for "the 2016 Rules", "that Practice Direction", "the Code"; `relative` for a bare "rule 24.3" or "Principle 6".
- FCA suffixes (R, G, E) and a sub-paragraph after them are in the span. A bare chapter (`SYSC 8`) or a bare name ("FCA Handbook",
  "Takeover Code", "Listing Rules") is labelled. Supervisory statements, forms (N316, TR-1) and statutory codes of guidance are not.
- Pre-action protocols, the Insolvency Practice Direction and the Criminal Practice Directions are `citation.rule`, `work_id` null.
- Laws named without a year are labelled `form: short`, `undated: true`, with the `work_id` of the Act meant by the context and
  date of the document. "Companies Acts" has `work_id` null and value "Companies Acts". American ones are not labelled.
  The passage whose country cannot be told has no labels and a `note`; do not penalise an extractor there.
- Courts: "at PLACE" is in the span (`County Court at Leeds`). Each line of a court heading is its own label. A judge's title
  ("First-tier Tribunal Judge Osei") and "Court" inside the name of a rule book or a statute are not labels.
- Identifiers: spaced or lower-case numbers are labelled as written; `value` is normalised. Claim and case numbers, card, VIN, plate,
  hospital, customer and mutual-society numbers outside the scheme list are not labelled. An `XI` EORI is `gb.eori`.

## Values

- `value` for a statutory rule is `work_id` plus the path: `.../rule/3.4/2/a`, `.../order/14/rule/1`, `.../part/36`.
- Plain values: `Practice Direction 7A paragraph 5.1`, `FPR Practice Direction 12J`, `COBS 4.2.1R(1)`, `Takeover Code rule 2.6(a)`,
  `PRA Rulebook Outsourcing 2.1`, `PRIN 2.1.1R Principle 6`. "Listing Rules" today is `UKLR`.
- UK MAR is `ukleg:eur/2014/596`. The Rules of the Supreme Court are `ukleg:uksi/1965/1776`.
- `valid` also has true or false for CHI, HSC and UPN. PAYE, accounts office, UPRN, DUNS, driver, EORI, sort code and account
  numbers are null. Patent and trade mark values keep the office prefix (`GB2561907`, `UK00002418836`).

