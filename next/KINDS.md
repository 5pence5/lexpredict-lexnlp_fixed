# Kinds

A kind is a lowercase dotted name. Asking for `date` also returns `date.effective`.
Use a name from this table when one fits. Add a row when you add a kind.

| Kind | Meaning | Usual value |
|---|---|---|
| `number`, `ratio`, `distance` | Plain quantities | `NumberValue`, own type |
| `money` | Amounts of money | `MoneyValue`, `RangeValue` |
| `percent` | Percentages | `PercentValue`, `RangeValue` |
| `date`, `date.effective`, `date.expiry`, `date.signature` | Calendar dates | `DateValue`, `RangeValue` |
| `duration` | Lengths of time | `DurationValue`, `RangeValue` |
| `deadline` | A date or period by which something is due | own type |
| `party`, `mention.party`, `mention.reference`, `person`, `organization` | Who | `TextValue`, own type |
| `address`, `place` | Where | own type |
| `term.definition`, `term.use` | Defined terms | `TextValue` |
| `reference.clause` | A reference inside the same document | `TextValue` |
| `citation.case`, `citation.legislation`, `citation.treaty`, `citation.rule`, `citation.court`, `citation.other` | Legal references | `ReferenceValue` |
| `identifier.<what>`: `company`, `tax`, `bank`, `security`, `person`, `other` | Registered numbers. The exact scheme is in the value | `IdentifierValue` |
| `obligation`, `permission`, `prohibition` | Who must, may or must not do what | own type, with parts |
| `clause`, `clause.<type>` | Clauses by type | own type |
| `finding` | A drafting problem | own type |

Relation kinds have their own names: `term.refers_to`, `mention.refers_to`, `reference.points_to`, `citation.antecedent`.

Overlaps are settled within one exact kind. Use sub-kinds for things that should not compete.

Parts in common use: `actor`, `counterparty`, `action`, `object`, `condition`, `exception`, `trigger`.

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
| `header`, `footer`, `footnote`, `endnote`, `textbox`, `contents`, `signature` | Text outside the body. `contents` is a table of contents |
