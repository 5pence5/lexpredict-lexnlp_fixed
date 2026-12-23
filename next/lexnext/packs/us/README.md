# US legal references

Finds references to US law in English text and says exactly what each one points at.

```python
from lexnext import extract

text = "Holders may sue under Section 10(b) of the Securities Exchange Act of 1934. See Basic Inc. v. Levinson, 485 U.S. 224 (1988). Id. at 232."
for found in extract(text, locale="en", extractors={"us.law"}):
    print(found.text, found.value.id)

# Section 10(b) of the Securities Exchange Act of 1934 uslm:/us/usc/t15/s78j/b
# 485 U.S. 224 uscase:us/485/224
# Id. uscase:us/485/224
```

Everything is offline: the tables are in `data/`, and the web addresses are built, never fetched.
Call `lexnext.packs.us.find_references(text)` for the same results without the engine.

## What it finds

| Kind | Examples |
|---|---|
| `citation.case` | `347 U.S. 483`, `2019 WL 12345`, docket numbers, `Smith, 123 F.3d at 460`, `Smith, supra`, `Id.` |
| `citation.legislation` | `15 U.S.C. § 78j(b)`, `17 C.F.R. § 240.10b-5`, `Section 409A of the Code`, `Rule 144A`, `Cal. Civ. Code § 1542`, `Section 1542 of the California Civil Code`, `Section 9-102 of the UCC`, public laws, executive orders, constitutions |
| `citation.rule` | `Fed. R. Civ. P. 12(b)(6)` |
| `citation.court` | `Court of Chancery of the State of Delaware` |
| `citation.other` | articles in law journals: `12 Harv. L. Rev. 34` |

- A list or range gives one reference for each item: `15 U.S.C. §§ 78j(b), 78t(a)` is two.
- Short forms (`Id.`, `supra`, `347 U.S. at 490`) carry the id of the case they mean, and link to the earlier
  mention with `citation.antecedent`.
- Names that a contract defines are followed: after `the Securities Exchange Act of 1934 (the "1934 Act")`,
  `Section 13(d) of the 1934 Act` resolves.
- Parallel citations of one decision get one id. A decision of the Supreme Court gets its U.S. Reports id
  whichever reporter is cited.
- `status` is `ambiguous` with `candidates` when two laws or reporters fit, and `unresolved` with no id when
  nothing does. An id is never a guess.
- A section that moved keeps the id that was cited, and `fields["now"]` says where it is today:
  42 U.S.C. § 1973 is now 52 U.S.C. § 10301.
- `fields["exists"]` is `"false"` when the title is known and the section is not in it. This finds typing errors.

## Ids

| Scheme | Example |
|---|---|
| US Code | `uslm:/us/usc/t15/s78j/b` |
| Code of Federal Regulations | `uslm:/us/cfr/t17/s240.10b-5/b`, `uslm:/us/cfr/t12/pt225` |
| Federal court rules | `uslm:/us/usc/t28a/courtRules/Civil/rule12/b/6` |
| Public law, act before 1957 | `uslm:/us/pl/111/203/s619`, `uslm:/us/act/1934-06-06/ch404` |
| Constitution | `uslm:/us/const/amendment/14` |
| Executive order, Statutes at Large, Federal Register | `uslm:/us/eo/13224`, `uslm:/us/stat/124/1376`, `uslm:/us/fr/88/1234` |
| Case | `uscase:us/347/483`, `uscase:f3d/123/456` (reporter, volume, page) |
| Case known by number only | `usdocket:…` |
| State code | `usstate:us-ca-civ/s1542`, `usstate:us-de-code/t8/s262` |
| State court rules | `usrules:us-in/…` |
| Court | `uscourt:delch` (the ids of courts-db) |

`uslm:` paths follow the United States Legislative Markup of the Government Publishing Office. The others are ours.

## Accuracy

Labels: 48 opinion excerpts with 978 references, 75 contract excerpts with 266. They were read and labelled by
an AI model, without a second reader, so these figures are agreement with those labels. The rules were tuned on
one half. The other half was measured once, on 2026-12-23, and its errors were not read.

| Held-back half | This pack | eyecite 2.7.8 |
|---|---|---|
| Opinions, references found | 478 of 504 (94.8%) | 418 of 504 (82.9%) |
| Opinions, precision | 99.0% | 98.1% |
| Opinions, cases only, found | 384 of 386 | 378 of 386 |
| Short forms tied to the right case | 49 of 53 | 36 of 53 |
| Contracts, references found | 117 of 130 (90.0%) | 10 of 130 |
| Contracts, right law named | 102 of 130 (78.5%) | 0 of 130 |
| Contracts, precision | 98.3% | 100% |

eyecite is made for court opinions and does not link acts to code sections, so the contract rows show what this
pack adds and not a fault in eyecite.

The tuned half scored higher (99.6% found in opinions, 93.4% right law in contracts). The gap is the honest
measure of how far the rules were fitted to it. Court rules (8 of 18), bare sections and state codes are the weakest.

### A second check, by someone else

Another project thread compared the two on 64 fresh opinion excerpts from 50 courts, 1850 to 2019, labelled by two
AI readers. It set eyecite up itself.

| Fresh excerpts | This pack | eyecite 2.7.8 |
|---|---|---|
| Full case citations found | 387 of 403 | 386 of 403 |
| Precision | 99.2% | 98.7% |
| Short forms found | 89 of 90 | 79 of 90 |
| Short forms tied to the right case | 70 of 71 | 45 of 71 |
| Statutes and regulations found | 70 of 80 | 30 of 80 |

So the pack is level with eyecite on full case citations, and clearly better at linking short forms and at statutes.

### After the work on court rules, state codes and named laws

The tables above are from the first version. These are from other excerpts, labelled later by an AI model and
measured once, with the first version run on the same excerpts for comparison.

| New held-back excerpts | First version | This version | eyecite 2.7.8 |
|---|---|---|---|
| Opinions, references found | 284 of 323 (87.9%) | 295 of 323 (91.3%) | 244 of 323 (75.5%) |
| Opinions, precision | 97.9% | 98.3% | 97.2% |
| Court rules found | 19 of 43 | 26 of 43 | 0 of 43 |
| State codes found | 25 of 32 | 29 of 32 | 12 of 32 |
| Short forms tied to the right source | 24 of 29 | 24 of 29 | 16 of 29 |
| Contracts, references found | 138 of 165 (83.6%) | 143 of 165 (86.7%) | not measured |
| Contracts, right law named | 118 of 165 (71.5%) | 122 of 165 (73.9%) | not measured |

On the excerpts used for tuning, the right law rose to 147 of 166 (88.6%), so most of that gain does not carry over
to new contracts.

Speed on 5.1 million characters of opinions, one core: 0.78 million characters a second, against 0.24 for eyecite
with Hyperscan and 0.09 with its default tokenizer. The second check also found it about 3 times
as fast as eyecite with Hyperscan. The first call takes about a third of a second to read the small tables;
`load()` does that ahead of time. Rows of the large tables are read when a citation needs them, which adds about
0.1 seconds to the first such text.

The labels and scoring scripts are not in the repository, because the labels hold passages of contracts whose
republication has not been agreed yet.

## Limits

- Text may be cut anywhere, but `Id.` can only be tied to a case that is in the text.
- Section headings are given for the US Code. For a section of the CFR, `title` is the heading of its part.
- 235 of 369 state codes have no official page that could be checked, so their references have no `url`.
- An act section that was never placed in the Code keeps its public law id.
- When a state is not named, `Section 9-102 of the UCC` gives the uniform section and not a state's version.
- Federal Register, public law and state regulation citations are supported, but the label sets have few of
  them, so their accuracy is not known.
- Not legal advice, and no check that a case is still good law.

## Refreshing the tables

`tools/` holds one script for each source, and each says how to run it. Then run
`python tools/check_tables.py`. The sources and their terms are in `SOURCES.md`.
