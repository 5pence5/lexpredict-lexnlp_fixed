# Linked contract dataset

34 US and UK contracts, labelled with who must do what, when, for how much, on what conditions, and what follows if they don't. The labels are linked, so a duty points at its party, deadline, amount and consequence.

**Every label here was made by AI. No person has checked any of them yet.** Each file says so in `labelled_by`. Treat scores against this set as agreement with AI labels, not as accuracy.

| | |
| --- | --- |
| Contracts | 23 US, 11 UK. 27 signed, 7 templates or standard terms. About 57,000 words |
| Records | 4,027, joined by 4,717 links |
| Norms (duties, bans, rights, exemptions) | 1,050 |
| Clauses, conditions, dates and durations | 1,172, 330 and 374 |
| Definitions, deadlines, references | 328, 321 and 208 |
| Parties, consequences, amounts | 97 (2,453 mentions), 80 and 67 |
| Split | 17 for development, 17 for testing |

## Use it

```bash
python -m next.dataset check                      # every quote and link is sound
python -m next.dataset review uk-c2c-extension-notice page.html   # check labels by hand
python -m next.dataset scoreboard set.jsonl       # flat spans, in the scoreboard's format
```

Run these from the repository root with Python 3.12 or later. Nothing needs installing.

- `texts/<id>.txt` is the contract. `labels/<id>.json` is its labels. `GUIDE.md` defines every field.
- Positions count Unicode code points from 0, end excluded. Every span carries its exact words.
- `found_by` is `ab` if both labellers found a record, `a` or `b` if one did, and `settling` if it was added later.
- `disputed` gives the reason when the third check questioned a record.
- `mentions` and `uses` are found by matching words, not by reading.
- `compare.py` scores a program's output against these files, links included.

## How the labels were made

1. Two AI models, Claude Opus 5.6 and Claude Sonnet 5.6, each labelled every contract from the same guide without seeing the other's work. Their drafts are in `passes/`.
2. Claude Opus 5.6 settled every difference against the text and reread each contract. The guide gained a section of rulings before this step.
3. A fresh Claude Sonnet 5.6 then checked every label except the clauses, as described below.
4. Code checked that every quote is in the text and every link leads somewhere.

How far the two agreed before settling, on the 32 contracts not used to try out the guide. Two records match if they share at least half their joined length. Clauses match on where they start, and parties on a shared name.

| Layer | F1 | Link | F1 |
| --- | --: | --- | --: |
| Clauses | 99.9 | Norm to who must act | 90.0 |
| Dates and durations | 99.0 | Norm to who it is owed to | 86.8 |
| Definitions | 96.7 | Norm to condition | 86.6 |
| Parties | 93.8 | Norm to deadline | 84.3 |
| References | 92.8 | Norm to amount | 60.2 |
| Norms | 93.0 | Consequence to duty | 92.3 |
| Conditions | 91.7 | Consequence to what follows | 80.9 |
| Deadlines | 90.2 | | |
| Amounts | 79.7 | | |
| Consequences | 80.9 | | |

Both models come from one company, so they can share the same mistakes. Expect two lawyers to agree less often. Amounts and consequences are the weakest layers.

### The third check

The checkers saw each contract and its labels, but not who had made them or where the first two had differed. Before they started, 200 of the 2,856 labels were swapped for deliberate mistakes, such as the wrong party or the wrong number.

- They caught 198 of the 200 mistakes. These were clear-cut, so expect subtler ones to get past them.
- Of the other 2,656 labels, they called 4 wrong and 22 doubtful, about 1 in 100. They also named 4 labels they thought were missing.
- We fixed 6 of those 26 and added 1 of the 4. The other 20 are kept and marked `disputed`, with the reason.
- The 200 labels that were swapped out did not get this check. `passes/<id>.check.json` lists them.

### Against people's labels

The one outside check is CUAD, whose labels were made by people under lawyers' supervision. For the 16 contracts taken from it, our labels touch 70 of 70 party names, 16 of 16 agreement dates and 8 of 8 effective dates. This shows little was missed. It doesn't show that links are right.

## Have a person check it

**In a few minutes:** `python -m next.dataset quick page.html` makes a page for a phone. It shows 20 of the most doubtful labels, then 20 picked at random, each in plain words beside the contract's text. Only the random ones say how good the rest of the set is, and 20 gives a rough idea at best. Save the answers as `reviews/quick.<name>.json` and run `finish`.

**A whole contract:** `review` makes a page that works offline. The reviewer marks each record right or wrong, notes anything missing, and downloads their answers. Put that file in `reviews/` and run `finish`.

A contract becomes `ai+human` only when named people have marked every record right and one of them has confirmed reading it all with nothing missed. If a record changes afterwards, it needs checking again. `OPEN_QUESTIONS.md` lists the labels most worth a lawyer's time.

To correct a label, edit `passes/<id>.final.json` and run `finish`.

## Sources and terms

| Source | Contracts | Terms |
| --- | --: | --- |
| GOV.UK | 11 | [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) |
| US Department of Justice, Americans with Disabilities Act settlements | 7 | Public domain unless marked otherwise, under the [department's policy](https://www.justice.gov/legalpolicies) |
| [CUAD v1](https://zenodo.org/records/4595826), The Atticus Project | 16 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

`sources.toml` gives the page, file, licence and date for each contract. See `LICENCES.md` for what to credit.

Two sources were left out. Attachments on Contracts Finder can hold suppliers' own text. The Lambert toolkit agreements may only be reused for collaborative research.

One named person's email and phone number, and two addresses that could be homes, are covered with X's. The covered text keeps its length, so positions match the source. `mask` in `sources.toml` lists where.

## Limits

- It is small, and leans towards government contracts and US filings from before 2021. The longest contract is about 25,000 characters, so big commercial agreements are missing.
- Templates have blanks, so some parties, dates and sums have no value.
- PDF and web pages were cleaned: page headers, footers and link text were removed and broken lines joined. CUAD text is unchanged apart from the covered details.
- The texts are public, so a language model may have seen them in training.
- Names of officials and signatories stay as published.
