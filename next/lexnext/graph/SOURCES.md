# Sources

The rules and word lists here were written for this project, without opening the source of LexNLP. They use no outside word list, model or table.

The phrases for pricing schedules, payment failures, payer and recipient questions, breach exceptions, actor questions and calendar limits were written here on 2026-12-26 under the MIT licence. The inflections and everyday expressions for topic searches have the same origin. The checks used original examples and the development split of the [linked contracts](../../dataset/README.md). See the [source manifest](../../dataset/sources.toml) and [reuse terms](../../dataset/LICENCES.md) for the text licences and the CC BY 4.0 labels.

The expressions for reciprocal defaults, possessives identifying a party in breach, injunctions enforcing a named party’s restriction, assessments of performance, findings about product standards, expert referrals, refunds for defined services, grant recovery after denied access or missed information deadlines, repairs for damage caused by a party, reconnection charges, applications refused for missing documents, underpayments identified by audits, service charges assessed on late payments, late fees, named debts, invoice payments, remittance of money and records, missed actions, notice requirements, defect remedies, insurance lapses, deadlines and quantities in delay charges, literal performance targets and warranty claims were written here on 2026-12-27 under the MIT licence. We checked them with invented examples and the development split of the linked contracts.

Used to develop and measure them, and not shipped in the package:

- `tests/graph/gold` and `gold2`: 14 invented contracts, written and labelled by an AI.
- [CUAD v1](https://www.atticusprojectai.org/cuad), The Atticus Project, CC BY 4.0: 35 amendments. Only positions and AI-made labels are kept in `tests/graph/gold_amendments`, not the text, which names real people.
- 20 amendments from SEC filings, by way of the `chenghao/sec-material-contracts` dataset. Neither text nor labels are kept here.
- The project's own linked contract dataset in `next/dataset`.
