# Kinds

A kind is a lowercase dotted name. Asking for `date` also returns `date.effective`.
Use a name from this table when one fits. If you add a kind in a pull request of its own, describe it in
your folder's README. Rows are added here when it is merged, so that pull requests do not clash in this file.

| Kind | Meaning | Usual value |
|---|---|---|
| `number`, `ratio`, `distance` | Plain quantities | `NumberValue`, own type |
| `money` | Amounts of money. For a rate, the attribute `per` says "month" and the part `rate` covers "£500 per month" | `MoneyValue`, `RangeValue` |
| `percent` | Percentages, with `per` and `rate` as for `money` | `PercentValue`, `RangeValue` |
| `number.multiple` | Multiples, such as "two times" and "3.5x" | `NumberValue` |
| `payment.term`, `payment.cap`, `payment.floor` | What an amount means: its formula, purpose and limit. A cap is the most, a floor the least | `payment.term_value` |
| `measure.term` | The same for percentages that are not payments, such as shares of votes and uptime | `payment.term_value` |
| `payment.schedule` | Instalments and dated payments | `payment.schedule_value` |
| `date`, `date.effective`, `date.expiry`, `date.signature`, `date.agreement` | Calendar dates. `date.agreement` is the date a contract gives for itself ("is made on 17 December 2004"), `date.signature` the one next to a signature | `DateValue`, `RangeValue` |
| `duration` | Lengths of time | `DurationValue`, `RangeValue` |
| `deadline` | A date or period by which something is due, with the parts `offset` and `trigger`. A period with both dates written out can also have an `end`. | `DeadlineRule` |
| `period.lookback` | A period that is measured and not due, such as "the 12 months before the claim" | `DeadlineRule` |
| `period.event` | A time tied to an event with no amount, such as "during the Term" or "until the Closing". Not a deadline | `EventPeriod` |
| `recurrence` | A time that repeats: "each calendar quarter" | `RecurrenceValue` |
| `contract.title` | What the contract calls itself | `TextValue` |
| `contract.law` | The law that governs it, with its ISO 3166 code. One for each law | `keyfacts.law` |
| `contract.end` | When its first term ends: on a day, on an event, or only when somebody ends it | `keyfacts.end` |
| `contract.renewal` | Whether and how it goes on after that | `keyfacts.renewal` |
| `contract.renewal_notice` | How long before the end a party must say that it does not want a renewal, or that it wants one where that is its choice | `DurationValue` |
| `contract.assignment` | Whether it can be passed to somebody else | `keyfacts.assignment` |
| `contract.termination` | A right to end it without giving a reason | `keyfacts.termination` |
| `contract.exclusivity` | A promise that somebody is the only supplier, buyer or licensee | `keyfacts.exclusivity` |
| `contract.non_compete` | A ban on competing | `keyfacts.non_compete` |
| `contract.audit` | A right to look at the other side's records or premises | `keyfacts.audit` |
| `contract.insurance` | What insurance somebody must hold | `keyfacts.insurance` |
| `contract.ip_ownership` | Who gets the inventions and works that somebody makes | `keyfacts.ownership` |
| `contract.first_refusal` | A right to be asked first, or to match an offer | `keyfacts.first_refusal` |
| `contract.non_solicit` | A ban on hiring away staff or taking customers | `keyfacts.non_solicit` |
| `contract.warranty_period` | How long goods, software or work are under warranty | `DurationValue` |
| `contract.change_of_control` | What happens when a party is sold, merges or gets a new owner | `keyfacts.change_of_control` |
| `contract.no_challenge` | A promise not to contest somebody's rights or not to sue, or a release of claims | `keyfacts.no_challenge` |
| `liability.exclusion` | Types of loss that cannot be claimed, without an amount. A limit with an amount is `payment.cap` | `keyfacts.exclusion` |
| `calendar.business_day` | The contract's definition of Business Day | `BusinessDayValue` |
| `calendar.roll` | What happens to a due date that is not a Business Day | `RollValue` |
| `party`, `mention.party`, `mention.reference`, `person`, `organization` | Who | `TextValue`, own type |
| `address`, `place` | Where | own type |
| `term.definition`, `term.use` | Defined terms | `TextValue` |
| `reference.clause` | A reference inside the same document | `TextValue` |
| `citation.case`, `citation.legislation`, `citation.treaty`, `citation.rule`, `citation.court`, `citation.other` | Legal references | `ReferenceValue` |
| `identifier.<what>`: `company`, `tax`, `bank`, `security`, `person`, `other` | Registered numbers. The exact scheme is in the value | `IdentifierValue` |
| `obligation`, `permission`, `prohibition` | Who must, may or must not do what | own type, with parts |
| `exemption` | Who need not do something, or is not liable for it | own type, with parts |
| `consequence` | What follows from a failure when nobody is told to act, such as default interest | `TextValue` |
| `clause`, `clause.<type>` | Clauses by type | own type |
| `passage.<name>` | The words that answer one of [CUAD's 41 questions](lexnext/extractors/passages/questions.py), such as `passage.cap_on_liability`. Only with the optional model `contract-passages` | `TextValue`, with CUAD's name for the question |
| `clause.numbered` | A numbered clause or an attachment, with its sub-clauses inside it | `terms.clause` |
| `finding` | A drafting problem | own type |
| `finding.drafting` | Undefined, unused or doubly defined terms, and broken references | `terms.fault` |

Relation kinds have their own names: `clause.part_of`, `term.refers_to`, `mention.refers_to`, `reference.points_to`,
`citation.antecedent`, `citation.parallel` (two citations of one case), `payment.based_on` (a formula uses an amount the document defines) and
`anchored_to` (a deadline starts from a date).

Overlaps are settled within one exact kind. Use sub-kinds for things that should not compete.

Parts in common use: `actor`, `counterparty`, `action`, `object`, `condition`, `exception`, `offset`, `subject`, `timing`, `trigger`.
Payment terms use `input`, `bound`, `purpose` and `name`, and schedules use `payment`.

Layers in the package: `sentences`, `segments`.

Value types that are not in the core use a tag with a dot, such as `obligation.duty`.

## Blocks

Readers and `lexnext.structure.outline()` describe every document with these.

| Block | What it covers |
| --- | --- |
| `clause`, `clause.article`, `clause.part` | Anything numbered, at any level, from its number to the end of its last sub-clause. Its `Label` has the printed number in `text` and the number with its parents in `full` |
| `attachment` | A schedule, exhibit, annex or appendix |
| `heading` | A title. The title of a clause is inside the clause |
| `paragraph` | Running text. A clause's own words are a paragraph inside it, next to its heading |
| `table`, `table.row`, `table.cell` | Tables |
| `header`, `footer`, `footnote`, `endnote`, `textbox`, `contents`, `signature`, `stamp` | Text outside the body. `stamp` is sideways text or a watermark. `contents` is a table of contents |

## Annotations

Readers mark what a file says about its text with these. The README of each reader lists the attributes.

| Annotation | What it marks | Reader |
| --- | --- | --- |
| `revision.insert`, `revision.delete`, `revision.move_from`, `revision.move_to` | Tracked changes | Word |
| `revision.format` | A tracked change to a run's visibility, strike or underline | Word |
| `comment`, `ref`, `link`, `control`, `placeholder`, `hidden` | Comments, cross-references, links, form fields, blanks and hidden text | Word |
| `emphasis.bold`, `emphasis.italic`, `emphasis.underline` | How words are printed | Word, web page |
| `emphasis.double_underline` | Words underlined twice. They get `emphasis.underline` as well | Word, web page |
| `emphasis.strike` | Struck-out words. They stay in the text, and extractors read them | Word, web page |
| `footnote.ref` | A note's number in the running text | PDF |
| `reading.doubtful` | Words of a scan that were probably misread | PDF |
| `reading.gap` | Break in the body between two nonconsecutive pages. The attributes `before` and `after` give their page numbers | PDF |
