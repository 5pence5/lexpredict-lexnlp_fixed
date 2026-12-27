# Sources

The rules and word lists here were written for this project, without opening the source of LexNLP. They use no outside word list, model or table.

The phrases for pricing schedules, payment failures, payer and recipient questions, breach exceptions, actor questions and calendar limits were written here on 2026-12-26 under the MIT licence. The inflections and everyday expressions for topic searches have the same origin. The checks used original examples and the development split of the [linked contracts](../../dataset/README.md). See the [source manifest](../../dataset/sources.toml) and [reuse terms](../../dataset/LICENCES.md) for the text licences and the CC BY 4.0 labels.

The expressions for reciprocal defaults, possessives identifying a party in breach, injunctions enforcing a named party’s restriction, assessments of performance, findings about product standards, expert referrals, refunds for defined services, service charges assessed on late payments, late fees, named debts, invoice payments, remittance of money and records, missed actions, notice requirements, defect remedies, insurance lapses, deadlines and quantities in delay charges, literal performance targets and warranty claims were written here on 2026-12-27 under the MIT licence. We checked them with invented examples and the development split of the linked contracts.

The wording for questions about failures, remedies, attendance, frequency, insurance, replies to requests and leaving an agreement was written for this project on 2026-12-27 under the MIT licence. The tests use invented contracts and the development split of the graph questions.

The expressions for one-line instalment schedules, remittances and settling invoices, and the examples in the local question command were written here on 2026-12-27 under the MIT licence. They use invented agreements.

The wording for yes/no questions about obligations, rights, required approvals and receipt in `query.py` and for uncured defects and explicit failures to act in `failure_questions.py` was written here on 2026-12-27 under the MIT licence. The checks use invented agreements.

The expressions in `who.py` for joint declarations, paired role definitions, roles in attached agreements, legal forms, separators between party names, first-person statements by a partnership, definitions of the contracting parties, references to the opposite side and references to outsiders were written for this project on 2026-12-27 under the MIT licence. The checks use invented examples and the development split of the linked contracts.

The patterns for labelled fees, defined percentages and limits in `price_lists.py` were written here on 2026-12-27 under the MIT licence. We checked them on invented examples and the development split of the linked contract dataset.

The expressions in `who.py` for possessives and explicit assignments of responsibility were written for this project on 2026-12-27 under the MIT licence. We checked them with invented agreements and the development split of the linked contracts.

The direct address and reader identification checks in `who.py` were written for this project on 2026-12-27 under the MIT licence. We checked them with invented agreements and the development split of the linked contracts.

The checks for a speaker named in parentheses in `who.py` and `build.py` were written for this project on 2026-12-27 under the MIT licence. We checked them with invented agreements and the development split of the linked contracts.

The checks for counted institutions and repeated lists of formal names in `who.py` and `build.py` were written for this project on 2026-12-27 under the MIT licence. We checked them with invented agreements and the development split of the linked contracts.

The expressions for active subjects after headings and conditions in `who.py` were written for this project on 2026-12-27 under the MIT licence. We checked them with invented agreements and the development split of the linked contracts.

The expressions for passive agents in relative clauses and other modifiers in `who.py` were written for this project on 2026-12-27 under the MIT licence. We checked them with invented agreements and the development split of the linked contracts.

The checks for a shared actor in consecutively numbered instructions in `who.py` and `build.py` were written for this project on 2026-12-27 under the MIT licence. We checked them with invented agreements and the development split of the linked contracts.

The expressions in `agencies.py` for public bodies, representation, government office names and regulatory responsibilities were written here on 2026-12-27 under the MIT licence. The checks use invented agreements and the development split of the linked contracts.

Used to develop and measure them, and not shipped in the package:

- `tests/graph/gold` and `gold2`: 14 invented contracts, written and labelled by an AI.
- [CUAD v1](https://www.atticusprojectai.org/cuad), The Atticus Project, CC BY 4.0: 35 amendments. Only positions and AI-made labels are kept in `tests/graph/gold_amendments`, not the text, which names real people.
- 20 amendments from SEC filings, by way of the `chenghao/sec-material-contracts` dataset. Neither text nor labels are kept here.
- The project's own linked contract dataset in `next/dataset`.
