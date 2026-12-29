# Moving from LexNLP 2.x to 3.0

3.0 is a new package with one main function, `extract()`, in place of the separate `get_*` functions. It has another import name, so both can be installed side by side, and you can move one extractor at a time.

This is a guide to a version that is not released. Names may still change.

## Should you move?

**Move** if you want typed values with exact positions, links between results, Word, PDF and HTML files, one JSON format, or the MIT licence.

**Stay on 2.x for now** if you need something that [has no replacement](#what-has-no-replacement), or definitions, durations or duties in a language other than English.

## The same task in both

2.x:

<!-- no-run: needs LexNLP 2.x -->
```python
from lexnlp.extract.en.money import get_money, get_money_annotations

text = "The Supplier shall pay £1.5 million within 30 days."
list(get_money(text))  # [(Decimal('1500000.0'), 'GBP')]
annotation = next(get_money_annotations(text))
annotation.coords, annotation.amount, annotation.currency
```

3.0:

```python
from lexnext import extract

text = "The Supplier shall pay £1.5 million within 30 days."
(money,) = extract(text, locale="en-GB", kinds=["money"])
print(money.start, money.end, money.text)
print(money.value.amount, money.value.currency)
```

<!-- output -->
```text
23 35 £1.5 million
1500000.0 GBP
```

Ask for several kinds in one call: it is faster than one call for each.

## Which kind replaces which function

`get_money` also stands here for `get_money_annotations`, `get_money_list` and the other forms of the name. "Seven languages" means English, German, French, Spanish, Italian, Dutch and Portuguese.

| 2.x | 3.0 kind | Languages in 3.0 |
|---|---|---|
| `get_money` | `money`. What it is for: `payment.term`, `payment.cap`, `payment.floor` | Seven. Meaning in English |
| `get_percents` | `percent` | Seven |
| `get_dates` | `date`, with `date.agreement`, `date.effective` and `date.signature` | Seven. Sub-kinds in English |
| `get_durations` | `duration`. When something is due: `deadline` | English |
| `get_ratios` | `ratio`, and `number.multiple` for "3.5x" | English |
| `get_definitions` | `term.definition`. Each use: `term.use` | English |
| `get_companies` | `party` for those who sign, in English. `organization` in the other six | Seven |
| `get_acts`, `get_laws`, `get_regulations` | `citation.legislation`, `citation.rule` | Seven, for UK, US and EU law and that of some EU countries |
| `get_citations` | `citation.case` | Seven, the same |
| `get_courts` | `citation.court` | Seven, the same |
| `get_conditions` | The part `condition` of `obligation`, `permission` and `prohibition` | English |
| `get_constraints` | `payment.cap` and `payment.floor` for money. `deadline` for time. Nothing for the rest | English |
| `get_sections`, `get_titles` | `outline(document)`, or the kind `clause.numbered` | Any numbered text |
| `get_sentence_list` | `sentences(document)` | Made for English |

```python
from lexnext import Document, supported
from lexnext.structure import outline, sentences

kinds = {item.kind for item in supported()}
assert {"money", "payment.cap", "percent", "date.effective", "duration", "deadline"} <= kinds
assert {"ratio", "term.definition", "party", "organization", "citation.case"} <= kinds
assert {"citation.legislation", "citation.rule", "citation.court", "obligation"} <= kinds

document = Document(
    "1. Price. The Buyer shall pay £5. It is due now.\n2. Law. English law applies."
)
for clause in outline(document).blocks_of("clause"):
    print(clause.label.full, clause.start, clause.end)
for span in sentences(document):
    print(document.text[span.start : span.end])
```

<!-- output -->
```text
1 0 48
2 49 77
Price
The Buyer shall pay £5.
It is due now.
Law
English law applies.
```

## What has no replacement

- Plain amounts ("fifty workers"), distances, people who are not parties, postal addresses and place names
- US social security numbers, CUSIP numbers and phone numbers. `identifier.person`, `identifier.security` and others cover UK and European numbers
- Web addresses, copyright notices and trade marks
- `is_contract` and the contract type. For the type of each clause, see `clause.<type>`
- Tokens, stems, lemmas and parts of speech. A general library such as spaCy does these

## What works differently

| | 2.x | 3.0 |
|---|---|---|
| Language | Picked by the module, or a `locale` | `locale=`, or worked out from the text. An unsupported one is an error |
| Results | Tuples, dictionaries or annotations | Always an `Extraction` |
| Position | `annotation.coords` | `start` and `end`, and `text[start:end]` is always exactly `found.text` |
| Percentages | The number and its fraction | `value.percent` is 5.5 for "5.5%", `value.fraction` is 0.055 |
| Durations | Also turned into days | Count and unit as written. A month is not 30 days |
| Incomplete dates | The missing day or year is filled in | The missing part is `None` |
| Unclear values | One reading | One in `value`, the others in `alternatives` |
| Confidence | A model score, or nothing | A measured probability, or `None` |
| A failing extractor | Often hidden: you get fewer results | An `ExtractorError`. With `on_error="collect"` it is in `result.issues` |
| Many documents | `extract_batch` | `extract_many` |
| Saving | Your own code | `to_json()` and `ExtractionResult.from_dict()` |

```python
half = extract("Interest is 5.5% for the month of May.", locale="en", kinds=["percent"])[0].value
print(half.percent, half.fraction)
month = extract("It lasts one month.", locale="en", kinds=["duration"])[0].value
print(month.count, month.unit)
```

<!-- output -->
```text
5.5 0.055
1 month
```

## Step by step

1. [Install 3.0](quick-start.md) beside 2.x. It needs Python 3.13 or later.
2. For one extractor, run both on some of your own documents and compare positions and values. Expect differences: 3.0 shares no code with 2.x.
3. Replace those calls, and store the new JSON. Saved 2.x results cannot be converted, because they lack what 3.0 records.
4. Repeat for the next one. Remove 2.x when nothing imports `lexnlp`.

## Licences

3.0 is under the MIT licence and contains no 2.x code. LexNLP 2.x stays under the AGPL, so a program that uses both must still follow the AGPL.
