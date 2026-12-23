# UK legal reference test set

60 original passages: `uk_dev.jsonl` (30, tune on it) and `uk_test.jsonl` (30, report totals only).
Written on 2026-12-23 without looking at any extractor. Format: `scoreboard/LABEL_FORMAT.md`, with extra fields below.

**Licence.** All passages are original text, released under MIT. No judgment or contract was copied. Statutes, cases and
the named organisations are real; the disputes, contracts and people are invented. Footers that name real companies use their
published numbers, and the surrounding text is made up. Every other number is invented and may by chance match a real one.

**Labelled by `ai`.** Claude wrote the passages and the labels, and reread them once. No person has checked them, so scores are
"agreement with AI labels". Case citations come from memory and were not looked up. Legislation was looked up (see Checks).

## Types (all five are exhaustive in every passage)

`citation.legislation`, `citation.rule`, `citation.case`, `citation.court`, `identifier`.
Scope is the UK only. US, Irish, Australian, New Zealand and other foreign or Crown dependency references are left
unlabelled on purpose. Score only an extractor's UK output against this set.

## Span rules

- One label per provision. "sections 171 and 172 of the X Act" gives "sections 171" and "172 of the X Act".
  For a range ("24 to 28") only the two written ends are labelled.
- A leading "the" is never in the span ("Act", "2006 Act"), but "that Act", "that Order" and "those Rules" are kept whole.
  Consider ignoring a leading "the" when scoring exact edges.
- A year-and-number tail is in the span: "(c. 46)", "(SI 2005/1529)", "(15 & 16 Geo. 5 c. 20)", "(asp 3)".
- Short names, bare Act mentions and bare provisions ("section 175" where the Act is clear) are labelled. `form` is
  `full`, `short` or `relative`. List items take the form of the whole list.
- Where a short name is being defined (`(the "2006 Act")`) the label has `ignore: true` and `defines: true`.
- Internal references ("section 5 of this Agreement") are not labelled.
- Case labels cover the citation only, never the name or the pinpoint. One label per parallel citation. A division such as
  "(Comm)" is part of a neutral citation. A paragraph pinpoint is recorded on the neutral citation if there is one, else on
  the citation just before it; a page pinpoint is recorded on the citation just before it. Later short mentions ("at [32]") are not labels.
- Courts: named UK courts and tribunals, including divisions and "EAT". "the court", "the Tribunal", "the Scottish courts"
  and arbitral bodies are not labelled.
- Identifiers cover the number, not its caption. A written "GB" before a VAT number is in the span.

## Values

- Legislation and rules: `work_id` is the Act (`ukleg:...`); `value` adds the provision path; `pinpoint` is a list of
  unit and number pairs, outermost first. Numbers are kept as written, so `section/4` of the Statute of Frauds is
  `section/IV` on legislation.gov.uk, `article/9` of the Bill of Rights and `chapter/47` of the Court of Session Rules have
  no page of their own there, and section 111 of the 1996 Construction Act is `section/111n1` there.
- Practice Directions, the Takeover Code and COBS have `work_id: null` and a plain-text `value`.
- UK GDPR is `ukleg:eur/2016/679`.
- Cases: `value` is the citation without dots or odd spaces; `work_id` is `ukncn:court/[division/]year/number` for neutral
  citations and null for law reports; `case_name` and `pinpoint` are separate.
- Identifiers: company numbers padded to 8; VAT is 9 digits without GB; EORI keeps GB; postcodes have one space.
  `valid` is true or false where a check digit exists (VAT, UTR, NHS, IBAN, LEI, ISIN, SEDOL), false where the published
  shape is broken (the NINO specimen with prefix QQ), and null otherwise, including EORI and bank accounts.

## Extra fields

Per passage: `category`, `hard_negative` (12 passages, 6 per split; some also hold one or two real references), `jurisdiction`.
Dev and test alternate within each category. They share many Acts, so this tests wording, not unseen Acts.

## Rebuild and checks

`src/passages_*.txt` holds the text with inline markup; `python3 src/build.py` strips it, computes offsets, and asserts
`text[start:end] == quote`, that each value agrees with its text, and that each `valid` agrees with `src/checkdigits.py`.
`src/check.py` fetched the contents page of each Act from legislation.gov.uk and compared title and provision; results in
`src/checked.tsv`. Subsections were not checked. The Proceeds of Crime Act 2002 page would not load (HTTP 202 each time): its number was confirmed from the 2002 list of Acts, its Part 7 was not.
