# Parties

One record for each party found in a contract, with links from later mentions.

```python
from lexnext.extractors.parties import extract_parties

result = extract_parties(text)
for party in result.parties:
    print(party.name, party.role, [a.text for a in party.aliases])
    print(party.jurisdiction_code, party.address, party.signatories)
    print(len(result.mentions_of(party.id)), "mentions")
```

Each record has the legal name, role ("Supplier"), other aliases, what the party does (`capacity`),
entity type, place of formation with its ISO 3166 code, address, registration number, former names
and signatories. Values carry their position in the text. Through the engine the kinds are `party`,
`mention.party` and `mention.reference`.

Some forms give each side a choice between a person and a company. If both names are blank,
the reader can keep two parties with different IDs and `name=None`. Each record points to its
own field. A later clause that calls either side the recipient when it receives something
does not give the second party a permanent alias.

- `mentions`: names, labels and short names. A joint label ("the Parties") points to several records.
- `references`: "it", "such party", "neither party", "the Supplier's affiliates". When it is not clear
  who is meant, `party_ids` is empty.
- `capacity_source` says whether the role word gives the capacity. If it is `text` or `title`, the
  capacity was worked out, and is often wrong (see below).

## How to read the links

If a contract names both Alder LLC and South Alder LLC, the label after South Alder LLC belongs
to the longer name. If it names Alder Labs LLC and Alder Labs Inc., "Alder Labs, Incorporated"
identifies the second company. "Alder Labs" alone needs an explicit label to tell them apart.
This distinction also matters when reading signatures and notices.

Check `alias.stated` to tell a label in the contract from a short name the reader inferred.
An inferred name points to its first independent use. Repeating the full company name on
a signature page is insufficient. A longer defined term such as "Buyer Records" can contain a
role word without referring to the party.

An address with `source == "notices"` is a mailing destination. The contract can name an
affiliate as the contact. A blank or redacted field should stay empty when the only address
belongs to the next recipient or to someone receiving a copy. Check side-by-side columns
against the original document when the text has lost its layout.

## Choose how to find the parties

If you can run a language model on your own machine, use `read_parties`. It finds far more parties than
the rules, and more of what it returns is right. Gemma 4 E4B is the best choice you can download today. A
smaller model, trained for this one task, comes close to it at under half the size. It is not published yet.

| On 122 public contracts, tested once | Parties found | Right of those returned | Every party right | Needs |
| --- | --: | --: | --: | --- |
| `read_parties` with **Gemma 4 E4B** | 315 of 391 (81%) | 94% | 96 of 122 | 5 GB file, 6 to 8 GB of memory, about 40 seconds a contract |
| `read_parties` with the small party model 1.0.0 (not published yet) | 297 of 391 (76%) | 91% | 90 of 122 | 1.8 GB file, about 3.5 GB of memory, about 23 seconds a contract |
| Rules plus the [contract facts model](../facts/README.md) (not published yet) | 197 of 391 (50%) | 77% | 43 of 122 | 37 MB file, under a second a contract |
| `extract_parties`: rules and the [party picker](#the-party-picker). Scored more than once, see below | 197 of 391 (50%) | 76% | 55 of 122 | nothing |
| `extract_parties(text, picker=False)`, rules alone | 138 of 391 (35%) | 77% | 33 of 122 | nothing |

Times are for 4 cores of a server with fast matrix instructions (AMX). On one without them the small
model took about 60 seconds a contract. Five of the contracts have nine or more parties and hold 90 of the
391. The small model found 24 of those 90, so check long lists yourself.

The labels were made by AI and no person has checked them, so this is agreement, not accuracy. The rules
do much better on US company contracts, the kind they were written for (see below), and much worse on
forms, templates and agreements between public bodies.

On US company contracts, which the rules were written for, the gain is smaller. These are the 283 test
contracts of [CUAD](https://www.atticusprojectai.org/cuad), scored once against the parties that people wrote down:

| On 283 CUAD test contracts | Named parties found | Returned names that are parties | Every party right |
| --- | --: | --: | --: |
| `read_parties` with the small party model 1.0.0 | 608 of 758 (80%) | 95% | 217 of 283 |
| `extract_parties(text, picker=False)`, rules alone | 570 of 758 (75%) | 92% | 195 of 283 |

F1 is .869 against .827. The difference is between 0.6 and 8.4 points when the contracts are drawn again,
so the gain may be small. A name counts as found when it is the same without its legal form, or when one name is
inside the other. This half was read for other work on the rules before, and Qwen3's makers may have trained on CUAD,
which is public. Where five or more parties were named, both miss about half of them or more.

The small party model is Qwen3 1.7B, trained further on 670 contracts: 437 public ones with lists that Gemma
wrote, 138 from CUAD with the parties that people marked, and 95 labelled by Claude. None of the 122 shares
more than a fifth of its wording with any of them. It learned a shorter request, so pass `trained=True`:
`read_parties(text, model=model, trained=True)`. With any other model, leave that out.

Small tagging models of 32 and 150 million weights did not close the gap, even when they learned from
parties that Gemma had listed.

An earlier test on 110 other public contracts gave Gemma 276 of 304 parties (91%) with 84 contracts fully
right, the rules with the contract facts model 207 and 59, and the rules alone 172 and 48.

```python
from lexnext.ai import Ollama
from lexnext.extractors.parties import read_parties

found = read_parties(text, model=Ollama("gemma4:e4b"))  # after: ollama pull gemma4:e4b
to_check = [party for party in found.parties if not party.rules_agree]
```

[More about this reader](#letting-a-small-model-list-the-parties), with the settings that make it twice as fast.

## The party picker

`extract_parties` has a second reader for contracts whose opening the rules can't read in full. It looks at
every name in the contract, about 120 of them, and 300 small decision trees give each a chance of being a
party. The weights are in `picker.json` (100 KB). There is nothing to download or install, and it adds about 25
thousandths of a second.

The rules' list is kept when each side has its own label, when two parties have a company ending, when it has
eight or more parties, and when the text is shorter than 1,500 characters. It is also kept when the text begins with the
exhibit heading of a US company filing ("EXHIBIT 10.12"), since the rules do better there. Otherwise the picker decides, and the rules add addresses, signatories
and mentions. For the picker's lists `party.rules_agree` says whether the rules found a party too.

| Contracts | Rules alone, every party right | With the picker | F1, rules alone | F1, with the picker |
| --- | --: | --: | --: | --: |
| 30 unused ones: loans, union agreements, settlements and others. Scored once | 12 | 13 | 56.9 | 59.5 |
| 122 varied ones, mostly public. Looked at several times during the work | 33 | 55 | 48.3 | 60.6 |
| 84 filings of US companies. Looked at several times during the work | 51 | 50 | 87.6 | 87.4 |

**The only fair test, the first row, shows no clear gain**: with the contracts drawn again the change in F1 lies between -0.3
and +6.0. The large gain in the second row comes from forms, terms and agreements between public bodies, and
part of it may be luck in choosing between versions. The first row was scored before the exhibit heading and a few filters for
misread names were added, and those contracts were not scored again. Without its exhibit heading a US company contract is
not recognised, so use `picker=False` if yours have lost it. All labels in this table were
made by AI and no person has checked them.

[What it learned from, and credits](PICKER.md). To train it on your own contracts, see `tools/parties/train_picker.py`.

## Layouts the rules can read

Besides "This agreement is between A and B", the rules read:

- a role on the line above or before a name ("Seller: Mara Quill"), and numbered lists of parties
- the countries or provinces of a treaty, listed one after another
- "herein called the Grantor", and openings in German, French, Spanish and Portuguese
- a side that is described and not named, such as "the several banks party hereto (the "Lenders")". It has
  `name=None`, and its place is taken by the companies that sign as lenders

People and ministries that only act for a party ("represented by the Minister of Roads") are left out. By-laws,
codes of conduct and guidance speak to anyone, so a lone role in them ("the Owner") is not a party.

## Links to public registers

`registers.link_party(party, [Gleif(), CompaniesHouse(key)])` looks a company up in the register of
legal entity identifiers or at UK Companies House. Nothing uses the network unless you call it. Only
the company's name is sent, and individuals are never looked up. A match needs the same name and
ending and other agreeing facts, listed in `reasons`. Similar names come back as candidates.

`registers.Edgar(lines)` looks companies up in the list of filers that the US Securities and Exchange
Commission publishes (`cik-lookup-data.txt`). You download the file once and it uses no network.

## Paired acceptance signatures

In a flattened signature block, "Acceptance by Supplier North Harbour Suppliers, Inc. By: /s/ Lee Hart"
can identify the company and its role. The reader requires an execution statement and two signed
company headings with distinct names and roles. If the opening has already named one of the companies,
the reader keeps its original name and position. A conflicting role prevents this reading.
Two earlier uses of "North Harbour Suppliers" can then identify the same supplier by its full name
without the legal ending.

A block can also have no labels at all: a person, their job and the party, each on its own line. The
reader takes these after a line such as "SIGNED", when the three lines stand together and the party's name is
printed in full. The first line tells whether people stand above or below their party.

## Parties named only on signature pages

A loan may say "the lenders party hereto" and name them only where they sign. `signing.py` reads those
blocks and adds the companies as parties. They have `in_introduction` set to false.

`read_parties` does the same when the model lists only the group ("the Lenders"), or when the opening gives
such a group a label: the signers take the place of the group's name. This was checked once on 84 of the 100
SEC filings described below that were kept back from the rules (the other 16 could not be fetched again),
with the small party model 1.0.0, against labels made by AI:

| On 84 kept-back SEC filings | Parties found | Returned names that are right | Every party right |
| --- | --: | --: | --: |
| `read_parties` before this step | 159 of 242 | 159 of 203 | 47 of 84 |
| `read_parties` with it | 181 of 242 | 181 of 228 | 47 of 84 |
| `extract_parties(text, picker=False)`, rules alone | 212 of 242 | 212 of 242 | 51 of 84 |

Four filings changed: 35 of their 45 parties are found instead of 13. No party found before was lost. On the 122 varied contracts above it changed
no total. **On US company filings like these the rules alone still do better than the small model, so use
`extract_parties(text, picker=False)` there.** The model is ahead on other kinds of contract. Adding the parties that only the rules
found to the model's list was tried on the tuning contracts and did not help.

## How well it works

The scores in this part are for the rules alone, before the picker was added.

"Agreement" below means agreement with labels made by AI models, which no person has checked. It is
not accuracy.

### Commercial contracts (CUAD, our labels)

Rules were tuned on 118 contracts. The other 159 were kept back in two groups. Each group was scored
once before the rules for letters and notes were written, and once after, on this version. Only totals
guided the work, apart from two error lines printed by accident with the last totals, after which no
rule changed.

F1. The kept-back columns were measured before signature pages were read:

| | Tuned on (118) | Kept back A (80) | Kept back B (79) |
| --- | --- | --- | --- |
| Party | 0.96 | 0.82 | 0.73 |
| Party, precision / recall | 0.97 / 0.94 | 0.87 / 0.78 | 0.86 / 0.63 |
| Alias | 0.91 | 0.82 | 0.63 |
| Role | 0.88 | 0.68 | 0.61 |
| Entity type | 0.95 | 0.88 | 0.80 |
| Place of formation | 0.96 | 0.87 | 0.81 |
| Address | 0.88 | 0.67 | 0.69 |
| Signatory | 0.85 | 0.73 | 0.66 |
| Mention | 0.93 | 0.86 | 0.79 |
| Capacity | 0.56 | 0.46 | 0.50 |
| Contracts with every party right | 88% | 65% | 63% |

The first runs gave party F1 of 0.80 (A) and 0.74 (B).

References, on contracts kept back (first run; precision / coverage): "both parties" 0.73 / 0.67,
"such party" 0.66 / 0.56, pronouns 0.81 / 0.23.

### Long and varied SEC contracts (our labels)

380 contracts of many kinds, among them loans with long lists of lenders. 280 were used for tuning
(256 of them have parties). Of these, 120 were first kept back and scored twice, then opened to find
the causes of the mistakes. A new group of 100 (85 with parties), from other companies, was labelled
for the final measurement and scored once before and once after that work. Two labellers agreed on all
46 parties of the 20 contracts that both read.

| | Tuned on, group 1 | Tuned on, group 2 | Kept back, before | Kept back, after |
| --- | --- | --- | --- | --- |
| Party F1 | 0.93 | 0.90 | 0.74 | 0.83 |
| Party recall over all parties | 0.89 | 0.85 | 0.65 | 0.77 |
| Party precision | 0.98 | 0.96 | 0.88 | 0.91 |
| Contracts with every party right | 83% | 76% | 61% | 65% |

The kept-back contracts with every party right rose by three of 85, which chance could explain. The
gain in parties found is larger.

A small open tagging model (Ettin, 32M parameters) was tried as a helper, twice. Alone it reached a
party F1 of 0.64 and 0.59 on the two tuning groups. Combined with the rules it changed the share of
contracts with every party right by two of 111 at best and by none of 145, so it is not included.

### Forms, templates and public contracts

33 government forms, templates and other contracts from this project's linked dataset, 23 for tuning
and 10 kept back. The kept-back group was scored once with and once without the rules for forms
(`forms.py`) and public bodies. The labels also count bodies that only have duties or rights in
passing, such as an architect or a regulator, which this extractor mostly leaves out.

| | Tuned on, before | Tuned on, after | Kept back, before | Kept back, after |
| --- | --- | --- | --- | --- |
| Parties found | 27 of 83 | 38 of 83 | 7 of 35 | 10 of 35 |
| Party precision | 0.87 | 0.95 | 0.78 | 0.83 |
| Mention F1 | 0.63 | 0.83 | 0.54 | 0.69 |

A second set of 35, mostly public contracts from the United Kingdom and the United States, came later:
23 for tuning and 12 kept back. It was scored once with and once without the rules for lists of
bodies, appendices and definitions (`bodies.py`). Its labels were made by AI and nobody has checked
them, so these are rates of agreement.

| | Tuned on, before | Tuned on, after | Kept back, before | Kept back, after |
| --- | --- | --- | --- | --- |
| Parties found | 41 of 131 | 98 of 131 | 18 of 85 | 21 of 85 |
| Party precision | 0.85 | 0.99 | 0.95 | 0.91 |
| Mention F1 | 0.39 | 0.71 | 0.53 | 0.60 |
| Every party right | 3 of 23 | 6 of 23 | 2 of 12 | 1 of 12 |

The gain is far smaller on the kept-back contracts, so these rules mostly fit the documents that
they were written for. Do not expect most parties of an unseen public contract to be found.

The labels now tell the parties that make the contract from bodies that only have duties in passing.
Counting only the first kind, on groups kept back from tuning. The version before is the first one,
without signature pages, forms or public bodies. The third group was new; the first two had been
scored before.

| | Parties found, before | Parties found, after | Precision, after | Every party right, after |
| --- | --- | --- | --- | --- |
| First set, 10 contracts | 7 of 22 | 10 of 22 | 0.83 | 4 of 10 |
| Second set, 12 contracts | 13 of 70 | 20 of 70 | 0.91 | 4 of 12 |
| Third set, 10 contracts | 14 of 30 | 18 of 30 | 0.95 | 5 of 10 |

On the matching tuning contracts 87% to 95% are found, so the rules still fit those far better. In the
third set mention F1 fell from 0.71 to 0.67: more mentions are returned and fewer of them are right.

This is the weakest kind of document. A form that never names a party gives a record with a role and
no name.

### Newer SEC exhibits (letters, notes, awards, employment and loan agreements)

A public set names up to two parties for each document, using a model. 603 documents were used for
tuning. On the 201 kept back, 87% of the named parties are found, and all of them in 78% of
documents. Before the rules in `openings.py` it was 72% and 63%. Some labels are placeholders such
as "Purchasers", so 100% is not possible. Extra parties are not measured here.

### Known gaps

- Recall is much lower on unseen contracts than on the ones used for tuning.
- Contracts with long lists of parties, or parties named only in a schedule, often lose some. About
  a quarter of the parties are missed in the long, varied set above.
- `capacity` is right about half the time unless the role word gives it.
- Only English is read. Scanned text with broken words is not repaired.

To repeat the measurements, see `tests/extractors/parties/evaluation/`.

### Forms, clauses, letters and lists of public bodies

72 more short public contracts from 59 publishers (28 for tuning, 44 kept back; AI labels, not
checked by a person; not published here). Contracting parties only. The kept-back half was
scored once, after the rules were finished, so it is spent for parties.

| Kept-back half, 106 parties | Found | Returned | Right of those returned | Every party right |
| --- | --: | --: | --: | --: |
| First release | 19 | 27 | 70% | 4 of 44 |
| Before this step | 39 | 49 | 80% | 10 of 44 |
| Now | 63 (59%) | 75 | 84% | 13 of 44 |

On the tuning half it finds 60 of 69 (87%), so the rules still fit the contracts they were
written on better than new ones. Company contracts score the same as before. The new reading
(`actors.py`) runs only when nothing else gives two parties. In 1,300 company contracts and
other documents nothing crashed. A pension or share plan can still show an extra side such
as "Participant".

### Whole contracts, from the file to the answer

Another part of the project asked questions of 32 whole contracts and traced each wrong answer to
its first mistake. 36 of 231 began with a party. The causes that were fixed: blank names on
numbered lines (`template.py`), every seller in "A, B, C and D (each a "Seller")", labels broken over a line or
after a dash, names cut at "Re" or "All", an authority named only in a definitions table, and
headings read as names. These contracts were used to write the rules, so they show no score for
new ones. The other tuning scores stayed the same or changed by one party.

A second set of 24 contracts, new to both sides, gave a truer picture: every party was right in 11,
against 8 with the version before these fixes. Its mistakes were then fixed too, so it is spent as well.

A sixth set of public contracts showed most plainly how little such fixes carry over. Half of it was
used to fix causes and half set aside. On the first half the rules went from 60 to 80 of 89 parties; on
the half set aside, from 50 to 51 of 76. Over 110 public contracts that were never used for tuning,
the rules find 172 of 304 parties (57%), and 86% of what they return is right. All labels are AI-made.

## Letting a small model list the parties

Optional. For contracts in shapes the rules do not know, a language model on your own machine reads the
list of parties far better. `read_parties` asks it, finds every name it gives in the text, drops those
that are not there, and lets the rules add addresses, legal forms, signatories and mentions.

```python
from lexnext.ai import Ollama
from lexnext.extractors.parties import read_parties

found = read_parties(text, model=Ollama("gemma4:e4b"))
```

To use it through `extract()`, call `register_with_model(registry, model)` from `plugin.py` in the place of
the usual extractor ([recipe](../../../docs/recipes.md)). Its results say `parties.model`. Nothing is sent to another machine unless the model names that machine in
`allow_send_to`. The model sees the first 14,000 and the last 4,000 characters.

The scores are in the table [at the top](#choose-how-to-find-the-parties). Gemma 4 E4B is licensed under
Apache 2.0 and was not trained further. The 110 contracts were new to the rules and to the question.

It took 49 seconds a contract on four processor cores. All labels are AI-made and no person has
checked them. The model answered once. A fault in this code first lost some of the names it gave (241
found, 67 contracts right). It was found on other contracts and fixed, and the same answers were then
scored again.

`party.rules_agree` says whether the rules found a party too. Of those both found, 134 of 138 were
right, and of those only the model found, 136 of 168. So check the second kind first. Parties that
only the rules find are left out, because few of them are right.

The code also tidies what a model says. "N/A" is no name, "insert full legal Supplier name" is a blank for the
supplier, and "Alder Housing Agency (AHA)" is a name with a label. When the model gives only a group and the
contract lists its members ("the States, being: ..." or "Prize Organizers means A, B and C"), the
members take its place (`members.py`). On saved answers of the small model for 122 varied contracts,
these steps gave 19 more right parties and lost none. All 19 were in the 60 contracts that we had read while
writing them, so expect less on yours.

### Faster with llama.cpp

A file in another format and a helper model that guesses the next words cut the time from about 50 to 32
seconds a contract on the same four cores. Both files are in unsloth's GGUF release of Gemma 4 E4B. On 12
tuning contracts the setup below found 32 of 34 parties, against 31 with the slower one, so quality is about level.

```sh
llama-server -m gemma-4-E4B-it-Q4_0.gguf -md mtp-gemma-4-E4B-it.gguf --spec-type draft-mtp \
    --spec-draft-n-max 6 --swa-full --load-mode none -t 4 -c 8192 -np 1 --jinja \
    --reasoning-budget 0 --cache-ram 0 --port 8099
```

```python
from lexnext.ai import OpenAICompatible

model = OpenAICompatible("gemma", base_url="http://localhost:8099/v1", context_tokens=8192)
```

Those four cores have special instructions for this work (AMX). A laptop without them is two to three
times slower. A smaller model is an option if memory is short: in another test, on 35 contracts, Qwen3.5
4B (2.7 GB) reached a party F1 of 86 against 91 for Gemma and 69 for the rules. Models of 2 GB and less
did no better than the rules.
