# Money terms

Finds amounts, percentages, multiples and ratios, says what each one is for, and turns the calculation around it into a formula that can be worked out.

```python
from lexnext.extractors.money import analyse, money

text = """Licensee shall pay a royalty of 5% of Net Sales up to $1,000,000 and 3% of Net Sales
thereafter. Liability shall not exceed the greater of $500,000 and 10% of the Fees."""

found = analyse(text)
for item in found.terms:
    print(item.term)
# royalty: tiered([Net Sales], slice by slice: 5% above 0 up to USD 1,000,000; 3% above USD 1,000,000)
# liability: ≤ max(USD 500,000, 10% × [Fees])

print(found.terms[0].term.evaluate({"Net Sales": money(3_000_000, "USD")}))  # USD 110,000.00
```

## Reading an amount

Since version 1.12.0 the reader keeps an attached minus or the word `negative` in the reported span and applies it to the value, alternatives and formula. For example, `-$500`, `$-500` and `USD -500` all have a value of −500. Older versions could flag the sign and leave a positive value. If you used `minus_sign_before` to negate a value yourself, remove that step when upgrading.

In `$5-$10` the hyphen separates the endpoints. In `- $5` a separated hyphen can be a list marker. Parentheses around an amount in a sentence do not change its sign. Check ambiguous punctuation, especially in scanned tables.

In a recognised money or percentage column, parentheses enclosing a complete figure are read as accounting negatives. For example, `($1,234)` under `Amount (CAD)` is CAD −1,234. The heading settles an ambiguous `$`. An explicit `USD` beside a figure still names US dollars. Check the table legend when parentheses stand for a different convention.

Spaces between digit groups can belong to one amount, as in `1 234,50 €` or `$1 000.00`. A tab or line break between groups ends the amount. A nearby count such as the 500 shares in `$5 500 shares` stays separate.

## What a term holds

- `formula`: a tree of exact numbers and named inputs. `term.inputs` lists what must be supplied.
- `bound`: `at_most` (cap), `at_least` (floor), `more_than`, `less_than`, `approximately`, `range_low` and `range_high` (the ends of "$5 to $10"), `not_a_limit` or `exact`.
- `is_trigger`, on the found term: the amount sets something off, as in "if 10% or more are returned". It keeps its `bound`, but it is not reported as a cap or a floor.
  Since version 1.16.0 the same goes for an amount that says who or what a rule is for ("families whose yearly income does not exceed $41,000") and for the bands in the first column of a table ("Up to $80 million | 1.2%").
- `is_note`, on the found term: the amount stands in a note to the drafter, such as "[Explanatory Note: ...]", in a sample form, or in a worked example ("For example, if the rent is $900 ..."). It is not reported as a cap or a floor either.
- `purpose`: liability, rent, royalty and so on, or `other`. A small word model decides, except as described under caps below. `purpose_words` on the found term shows what decided it, and `purpose_probability` how sure the model is. Since version 1.14.0 the words beside the amount decide first in a few plain cases, and three purposes come only from them: `penalty` ("a civil penalty of $75,000", while a contract's own penalties stay `damages`), `grant` ("a grant of $5,000,000") and `contribution` ("3% of salary into the pension fund"). Version 1.16.0 adds two more: `refund` ("shall refund 80% of the Tuition Fee") and `security` ("a bank guarantee for 10% of the Contract Price"). The 95% probability given for those five is a guess that has not been measured. Loans, rent, royalties, commission, tax, insurance, audits, deposits and interest are named only when the document has a word for them.
- `defined_as`: the name the document gives the amount. `found.evaluate(term)` uses these to fill inputs.
- `issues`: what to check by hand.

| Issue | Meaning |
|---|---|
| `words_and_figures_differ`, `currencies_differ` | The document contradicts itself. The first reading is used, and the other is in `alternatives` |
| `point_read_as_thousands` | "€1.500" was read as 1,500 |
| `minus_sign_before` | A sign or the word "negative" was read. The value already includes the sign |
| `accounting_parentheses` | The figure in a table is enclosed in parentheses. Its value has been read as negative |
| `letter_read_as_digit` | A scan has a letter in place of a digit, such as "$3O0". The figure was read as 300 |
| `scale_from_heading` | "In thousands" or "£m" stands over the table, not beside the figure |
| `irregular_digit_grouping` | Commas or points in odd places, such as "$80.000.00" |
| `part_not_read`, `too_deeply_nested` | The formula leaves something out |
| `left_side_may_be_longer` | The first part may be the end of a longer list |
| `conditional_change_not_applied`, `steps_not_modelled` | "reduced by 50% if ...", "for each 0.1% below ..." |
| `tier_method_not_stated` | The text does not say whether a higher rate applies to the whole amount or only the slice. The slice is assumed |
| `currency_assumed` | The document does not say which country's dollar it means, so USD was assumed. The same goes for other shared signs, such as "¥" |
| `total_differs` | Instalments do not add up to the stated total |

## Payment schedules

Since version 1.13.0, each payment and the stated total keep the units given in the text. In two monthly instalments of £5 per user per month, each payment has a frequency of `month` and a price of £5 per user per month. `schedule.total()` gives £10 per user. A price per share or per hour also keeps its unit when the payments are added. To find the amount due, you still need the number of shares or hours.

Check `schedule.issues` before using the sum. If currencies or units differ between payments or disagree with the stated total, the reader reports `currencies_differ` or `units_differ` and `total()` returns `None`. It also returns `None` for blanks, formulas and conflicting intervals such as annual instalments priced per month. When amounts in compatible units disagree by more than a cent per payment, `total_differs` flags the discrepancy and `total()` gives the sum of the payments.

## Caps on liability, and interest set by law

"The Supplier's liability shall not exceed the Fees" is a cap although it prints no figure. The reader starts from "liability" or "liable", finds the words that limit it, and returns what follows: an amount, a formula, a name (`[Fees]`), a blank (`£[figure]`, `[***]`) or "12 months' Fees" (`12 × [monthly Fees]`). Such a term has the purpose `liability` and the bound `at_most`, whatever the word model thinks, and `liable` on the found term gives the words that say whose liability it is, when they are plain. Limits such as "limited to repair or replacement" name no sum and are not reported, and neither are the exceptions to a cap.

A list of caps gives one term for each part, and `scope` on the found term says what that part covers: "damage to property", "all other defaults".

Where a draft offers options in square brackets, one of them is read and the term has the issue `part_not_read`.

Interest "under the Late Payment of Commercial Debts (Interest) Act 1998" is returned as a named rate. The figure is not filled in, because the law sets it and it changes.

These rules were written while reading contracts, so their accuracy on unseen ones has not been measured.

## Tables

In a payment table the currency often stands only beside the first figure, in a column heading ("Total ($)") or in the caption ("in thousands"). Bare figures in such a table are read as money, with `currency_basis` `table`. A figure scaled by its caption has the issue `scale_from_heading`. Columns the table does not show to be money, such as hours or percentages, are left out. Percentages work the same way under a heading such as "(% of Arrears)". A sentence above the table that says "in US dollars" counts as its caption.

Tables that lost their lines are read too. When every cell stands on a line of its own, the columns are found again by counting: the figures must stand in the same places in at least two rows. A table that was run together on one line is read when its column headings name the currency ("Price (£) Total (£) Chairs 12 45.00 540.00 Desks 5 120.00 600.00"), or when labelled figures follow an amount ("Year 1 $10,000 Year 2 11,000 Year 3 12,100").

The less common currency codes need a reason, because their letters often stand for something else ("SHP2" is a protein, "SIT 7" a room). They are read as money when the document shows an amount such as "KES 5,000" or "KES 3 million", names the currency, or has a word such as "fee" just before the code.

When a document uses one currency throughout, that currency also holds for a column headed "Price", "Fee" or the like, and for figures printed as money is printed ("1,250.00"), unless they count something else, such as acres or shares.

When bars or tabs mark the columns, each column is judged on its own. A price is then found although words follow it ("45.00 | per hour"), and a quantity between two prices is left alone. If neither the column nor a figure in it names a currency, a heading such as "Price" or "Fee" is enough when a line just above the table says which currency is used ("All prices are in US dollars").

An amount or a percentage that is a rate has the attribute `per`, such as `month` in "£500 per month", and a part `rate` that covers the whole phrase. The result itself covers only "£500". Not read: a unit of several words ("per series of survey"), "for each item sold", and "in any month". "For each year" and other periods are read.

## Which dollar

A bare "$" is the currency the document names ("all amounts are in Australian dollars"). Failing that it follows the locale: `en-AU` gives AUD, `en-NZ` NZD, `en-CA` CAD. Pass the country when you know it.

Plain `en` looks for the country in the document. The governing law comes first, so "the laws of New South Wales" gives AUD. The law a company was founded under does not count. If no law is named, the places, public bodies, web addresses and business numbers decide, such as "Wellington, New Zealand" or an ABN. One country needs at least three such signs, and four times as many as any other. In a document under 3,000 characters one sign is enough if no other country has any.

`currency_basis` and the rule id say what the currency rests on: `country` (the locale), `law`, `places` or `assumed`. `assumed` means that the document does not tell, or that its signs disagree. The amount is then read as USD, with the issue `currency_assumed` and the other dollars in `alternatives`. Ask someone before relying on it. When calling `analyse` directly, pass `dollar="AUD"`. The issue is added by the extractor, so with `analyse` check `currency_basis`.

## A better reader of purpose, if you have the model

The built-in purpose model is small and needs nothing. `PurposeEncoder` uses a language model instead, through [`lexnext.models`](../../models/README.md). **The model is not published**, so this is only useful if you have a copy or train your own.

```python
from lexnext import Engine, Registry
from lexnext.extractors.money.plugin import register_with_model

registry = Registry()
register_with_model(registry, "/models/money-purpose")  # instead of register(registry)
result = Engine(registry).extract(text, locale="en")
```

Without a folder it looks for `money-purpose` in the folder `LEXNEXT_MODELS` gives. Results carry the extractor id `money.model` and the version of the model. Only the purpose and its probability change. Amounts, limits and formulas are read as before, and the wording of a liability cap still decides its purpose. `purpose_words` is there only when both models agree.

Version 3.0.0 also reads the title of the document, the headings above the amount and the words that open its list. A model says that it wants them with `context=title,headings,lead` in the labels of its `model.json`. Models without that line work as before.

A local language model can give a second opinion on the amounts the small model is unsure of. It is asked about those only, and its answer is a vote, not the last word:

```python
from lexnext.ai import Ollama
from lexnext.extractors.money.ai_purpose import register_with_second_opinion

register_with_second_opinion(registry, Ollama("gemma4:e4b"), "/models/money-purpose")
```

On 264 amounts from 57 varied contracts in six countries. The labels are those on which two AI readers agreed, and no person has checked them. These amounts were also used to choose between models, so expect less on new contracts:

| | Purpose is right |
| --- | --: |
| Built-in model | 56% |
| Version 2.0.0, 77 MB | 71% |
| Version 3.0.0, 162 MB | 74% |
| Version 3.0.0, with Gemma 4 E4B asked about 80 of the 264 | 77% |

On 76 contracts that were not used for training, 135 amounts have a purpose that can be compared. The built-in model gets 65 right, version 2.0.0 gets 66 and version 3.0.0 gets 75. The reader found 96 of the 135, so 75 of 96 is what the model did with the amounts it saw. The 12 contracts of one group went the other way: 8 of 17 right against 11 for the built-in model.

Version 3.0.0 takes about a tenth of a second for each amount on four processor cores, and Gemma about six seconds for each amount it is asked about.

**The probability is worth using.** Treat a low one as "not known".

## Payments given only in words

"The balance of the Licence Fee", "interest at the maximum rate permitted by law" and "at the Supplier's then current charges" have no figure. A few such wordings are read as a `payment.term` whose formula is one named input. The purpose comes from the wording, and its probability of 0.8 is a guess. In a sample of 70 finds from contracts not used to write the rules, about 63 looked right, and a few wordings that failed were then removed. Longer descriptions, such as "the average of the closing prices over thirty days", are mostly missed.

## More caps, with a local model

Liability caps are worded in more ways than rules can list: "in excess in the aggregate of", "limited to the proceeds of its insurance". `register_with_caps` asks a language model about every sentence that names both a liability and a limit. The model copies the words of the limit, code finds them in that sentence, and words that are not there are dropped. The formula reader then reads them as usual.

```python
from lexnext import Engine, Registry
from lexnext.ai import Ollama
from lexnext.extractors.money.ai_caps import register_with_caps

registry = Registry()
register_with_caps(registry, Ollama("gemma4:e4b"))  # instead of register(registry)
result = Engine(registry).extract(text, locale="en")
```

Where both find a cap, the rules' version stays. The model's have the rule id `model` and the attribute `model`. A limit that cannot be read as a formula is kept as a name, in its own words. `CapReader(model).requests(text)` shows what would be sent. If the model fails, the extractor fails: it does not quietly return only the rules' caps. A model on another machine must be named first (see [`lexnext.ai`](../../ai/README.md)).

60 CUAD contracts, none used to write the prompt, with 21 caps on liability. An AI read the passages to say what is a cap, and no person has checked it:

| | Caps found | Returned caps that are right |
| --- | --: | --: |
| Rules (version 1.6.1) | 11 of 21 | 92% |
| Gemma 4 E4B (4-bit, llama.cpp) | **18 of 21** | 75% |

The model finds more and is wrong more often, mostly on other limits near a liability, such as insurance. So check a cap that only the model found: 7 of those 12 were right, against 11 of the 12 that both found. The check for "not less than" was added after this measurement. On 35 other contracts with only three caps, both found all three. The model took about 8 seconds a contract on four cores of a cloud server and up to 8 GB of memory.

That server's processor has special instructions for this work (AMX), which most laptops lack. In a small test without them, one request took about 8 seconds, and a contract can need several. These llama.cpp settings were faster on the server (222 seconds for the 60 contracts instead of 499) and used 6 GB, with level scores (17 of 21 found, 17 of 21 returned right). Both files are in unsloth's GGUF release of Gemma 4 E4B:

    llama-server -m gemma-4-E4B-it-Q4_0.gguf -md mtp-gemma-4-E4B-it.gguf --spec-type draft-mtp \
        --spec-draft-n-max 6 --swa-full --load-mode none -t 4 -c 8192 -np 1 --jinja \
        --reasoning-budget 0 --cache-ram 0

### A second opinion

In the tests below, no cap that both the rules and Gemma found was clearly wrong, so the ones to check are those that only the model finds. A second model can sort them. It is shown the sentence of each such cap, without being told what the first model found, and the attribute `second_opinion` says `agrees` or `differs`. Nothing is dropped, so you decide.

```python
register_with_caps(registry, Ollama("gemma4:e4b"), second=Ollama("qwen3.5:4b"))
```

Caps that only Gemma 4 E4B found, checked by Qwen3.5 4B. An AI judged each cap before either check was run, and no person has checked it. Doubtful caps are left out: 3 in practice and 2 in the final test.

| | Wrong caps marked `differs` | Right caps marked `agrees` |
| --- | --: | --: |
| 103 practice contracts, used to choose the method | 9 of 9 | 7 of 9 |
| 116 other CUAD contracts, once | **3 of 4** | **6 of 8** |

The numbers are small, so read this as a guide to what to check first. The two right caps it doubted in the final test were both blanks (`[*]`). On the same 116 contracts, 22 more caps were found by both the rules and Gemma, all 22 right. Asking Gemma itself again caught all 4 wrong ones but kept only 4 of the 8 right ones.

It took about 7 seconds for each cap checked, or under a second a contract on average, on the server described above. The second model needs about 6 GB more memory while both are loaded.

Exceptions to a cap ("except for fraud") are not read.

## When there is no formula

A wrong formula is worse than none. Nothing is returned when the left side is only the end of a longer phrase ("the royalty payable to Acme less 5%"), when one member of a sum or a choice cannot be read, or when a sum of money is compared with a bare percentage. The amounts inside are still reported.

## Working things out

Values are `Decimal`. Unlike things are refused rather than guessed: two currencies without an exchange rate (`fx=`), a sum per month against a one-off sum, or a bare number where a rate is needed (use `percent("5.3")`).

## Known limits

- English only.
- Calculations that run over several sentences, or are set out in tables, are not joined into one.
- A percentage is a `measure.term` when it is a share of people, a target, a score, a tolerance or a quantity, and a `payment.term` when the text says that it is paid. Wordings that the rules do not know can still land on the wrong side.
- Outside a liability cap, formulas with no figure or share in them are not read: "twelve months' base salary", "the average of the high and low prices".
- The purpose is right about three times in four on US company filings, and only about 55% of the time on more varied contracts (145 of 264 amounts from 57 contracts in six countries, where two AI readers agreed). Check it before relying on it. The probability given with it was measured on the filings, so it is too sure elsewhere.

## How well it works

Agreement with labels made by AI readers, on 140 passages from contracts that were not used for tuning, scored once. No lawyer has checked the labels. The ranges are 95% intervals.

| Part | Found and right | Of those returned, right | F1 |
| --- | --- | --- | --- |
| Amount, with the right value | 223 of 233 | 96% | 96 (90 to 99) |
| Limit (cap, floor, range and so on) | 218 of 233 | 94% | 94 (90 to 97) |
| Purpose | 172 of 233 | 74% | 74 (65 to 82) |
| Formula, matching in full | 77 of 98 | 79% | 79 (71 to 87) |

Two AI readers gave the same purpose 90.5% of the time, so about 90 is the most to expect there.

Version 1.11.0 was tuned on 124 newer contracts, mostly public agreements and some from before 1980, with AI-made labels. On the first 65, amounts found went from 236 to 406 of 478, nearly all of it in three contracts with large tables. On the other 59, scored before anything was changed for them, the same table rules changed nothing: 233 of 258. So a new table layout is still likely to be missed. Mistakes seen in those 59 were fixed afterwards (236 of 258), so neither figure says how well it does on new contracts. Tables in pounds, shillings and pence are mostly missed.

On 76 whole contracts kept unseen and scored once, amounts printed with a figure reached 98% precision and 86% recall (F1 91, 81 to 99). The table reading described above changed nothing there: it was built on a few layouts, and tables set out in other ways are still missed.

One score on 31 contracts that nobody had tuned on gave amounts an F1 of 69 (40 to 91), for version 1.7.0. It is lower than the other figures here for two reasons. Its labels take "per month" as part of an amount, and this reader does not, so a rate counts as one miss and one false find. And one contract held almost half of all the errors. On the 162 contracts open for tuning, 1.7.0 scores 90 with the labels as they are and 98 when "per month" is left out of them. Version 1.8.0 scores 91 and 99 there. It was improved on those same contracts, so that gain is not evidence for new ones.
