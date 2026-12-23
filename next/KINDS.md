# Kinds

A kind is a lowercase dotted name. Asking for `date` also returns `date.effective`.
Use a name from this table when one fits. Add a row when you add a kind.

| Kind | Meaning | Usual value |
|---|---|---|
| `number`, `ratio`, `distance` | Plain quantities | `NumberValue`, own type |
| `money` | Amounts of money | `MoneyValue`, `RangeValue` |
| `percent` | Percentages | `PercentValue`, `RangeValue` |
| `number.multiple` | Multiples, such as "two times" and "3.5x" | `NumberValue` |
| `payment.term`, `payment.cap`, `payment.floor` | What an amount means: its formula, purpose and limit. A cap is the most, a floor the least | `payment.term_value` |
| `measure.term` | The same for percentages that are not payments, such as shares of votes and uptime | `payment.term_value` |
| `payment.schedule` | Instalments and dated payments | `payment.schedule_value` |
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

Relation kinds have their own names: `term.refers_to`, `mention.refers_to`, `reference.points_to`, `citation.antecedent`, `payment.based_on` (a formula uses an amount the document defines).

Overlaps are settled within one exact kind. Use sub-kinds for things that should not compete.

Parts in common use: `actor`, `counterparty`, `action`, `object`, `condition`, `exception`, `trigger`. Payment terms use `input`, `bound`, `purpose` and `name`; schedules use `payment`.

Layers in common use: `sentences`, `tokens`.

Value types that are not in the core use a tag with a dot, such as `obligation.duty`.
