# Worked examples

Each one answers a question people ask about a contract. They all use [the same made-up contract](../examples/supply-agreement.txt), and the results shown are checked by the tests. Put your own file in its place.

<!-- file: supply-agreement.txt -->
```python
from lexnext import extract, open_document, summarize

contract = open_document("supply-agreement.txt")
result = extract(contract, locale="en-GB")
```

## Who must do what?

A duty is an `obligation`, a `prohibition` or a `permission`. Its parts say who, what and when.

```python
for duty in result.of_kind("obligation"):
    who = duty.value.actor
    what, when = (
        " ".join(contract.text[part.start : part.end] for part in duty.parts_of(role))
        for role in ("action", "timing")
    )
    print(f"{who}: {what} | {when or 'no time given'}")
```

<!-- output -->
```text
The Supplier: deliver the Goods | within 10 Business Days after each order
The Buyer: pay the Supplier £12,500 per month | no time given
The Buyer: pay each invoice | within 30 days after receipt of the invoice
```

`duty.value.actor` is `None` when the text names nobody, as in "payment shall be made monthly".

## When is it due?

Tell it the day something happened, in the contract's own words, and it counts. It uses the contract's definition of a Business Day, with public holidays.

```python
from datetime import date

from lexnext.extractors.deadlines.timeline import timeline

events = {"order": date(2027, 4, 28), "receipt of the invoice": date(2027, 5, 3)}
for entry in timeline(contract.text, events):
    words = contract.text[entry.start : entry.end]
    print(words, "->", entry.due.date if entry.due else entry.missing)
```

<!-- output -->
```text
10 Business Days after each order -> 2027-05-13
30 days after receipt of the invoice -> 2027-06-02
90 days' written notice -> the date of the event is not known
```

`entry.due.steps` shows how it counted, and `entry.certain` is false when something about the date is doubtful. This is arithmetic, not legal advice.

## What is the most the Supplier could have to pay?

A cap can be a calculation. Give it the amounts it needs, by the names the contract uses.

```python
from lexnext.extractors.money import money

(cap,) = result.of_kind("payment.cap")
print(cap.value)
print(cap.value.evaluate({"Fees": money(200_000, "GBP")}))
```

<!-- output -->
```text
liability: ≤ max(GBP 150,000, 120% × [Fees])
GBP 240,000.00
```

## What does this word mean here?

Links join each use of a defined term to its definition, and each reference to its clause.

```python
from lexnext.structure import outline

use = next(found for found in result.of_kind("term.use") if found.text == "Fees")
(link,) = result.relations_from(use.id, "term.refers_to")
definition = result.get(link.target_id)

clause = outline(contract).block_at(definition.start, definition.end)
print(contract.text[clause.start : clause.end])
```

<!-- output -->
```text
"Fees" means the sums payable under clause 3.
```

`outline` gives the clauses of any document, with their numbers in `label`.

## Is anything wrong with the draft?

```python
for problem in result.of_kind("finding"):
    print(problem.value.severity, "|", problem.value.message)
```

<!-- output -->
```text
warning | Schedule 1 is referred to but is not included in this document.
error | Clause 7.4 does not exist in this document.
```

## What changed between two versions?

```python
from lexnext.compare import compare

new_text = contract.text.replace("within 30 days after receipt", "within 14 days after receipt")
new_text = new_text.replace("£150,000", "£100,000")

for change in compare(contract.text, new_text).ranked("Buyer"):
    print(change.new_clause.label, "|", change.summary, "|", dict(change.effects))
```

<!-- output -->
```text
3.2 | Payment period shortened from 30 days to 14 days. | {'Buyer': 'worse', 'Supplier': 'better'}
4 | Liability cap lowered from £150,000 to £100,000. | {}
```

What is worse for the party you name comes first. `effects` stays empty unless the words make it plain. For a report to read, use `python -m lexnext.compare old.docx new.docx --format html -o report.html`.

## Where does it deal with this?

Ask in everyday words. This finds passages. It does not write an answer.

```python
from lexnext.graph import choose_facts

for fact in choose_facts(result, "How do we end the contract early?", most=2):
    print(fact.clause, "|", contract.text[fact.start : fact.end])
```

<!-- output -->
```text
5.2 | 5.2 Either party may terminate this Agreement by giving 90 days' written notice.
```

For a written answer with checked quotes, see [Optional models](models.md#ask-questions-in-your-own-words).

## Which laws does it name?

```python
for law in result.of_kind("citation"):
    print(law.value.title, law.value.url)
```

<!-- output -->
```text
Unfair Contract Terms Act 1977 https://www.legislation.gov.uk/ukpga/1977/50
```

No web page is opened. The address comes from a list of laws in the package.
