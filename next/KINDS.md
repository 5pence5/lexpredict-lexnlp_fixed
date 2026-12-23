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
| `exemption` | Who need not do something, or is not liable for it | own type, with parts |
| `consequence` | What follows from a failure when nobody is told to act, such as default interest | `TextValue` |
| `clause`, `clause.<type>` | Clauses by type | own type |
| `finding` | A drafting problem | own type |

Relation kinds have their own names: `term.refers_to`, `mention.refers_to`, `reference.points_to`, `citation.antecedent`.

Overlaps are settled within one exact kind. Use sub-kinds for things that should not compete.

Parts in common use: `actor`, `counterparty`, `action`, `object`, `condition`, `exception`, `subject`, `timing`, `trigger`.

Layers in common use: `sentences`, `tokens`.

Value types that are not in the core use a tag with a dot, such as `obligation.duty`.
