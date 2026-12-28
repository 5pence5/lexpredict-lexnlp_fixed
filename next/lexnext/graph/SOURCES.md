# Sources

The rules and word lists here were written for this project, without opening the source of LexNLP. They use no outside word list, model or table.

Used to develop and measure them, and not shipped in the package:

- `tests/graph/gold` and `gold2`: 14 invented contracts, written and labelled by an AI.
- [CUAD v1](https://www.atticusprojectai.org/cuad), The Atticus Project, CC BY 4.0: 35 amendments. Only positions and AI-made labels are kept in `tests/graph/gold_amendments`, not the text, which names real people.
- 20 amendments from SEC filings, by way of the `chenghao/sec-material-contracts` dataset. Neither text nor labels are kept here.
- The project's own linked contract dataset in `next/dataset`.

The list of input kinds and relations in `graph_kinds` was derived on 2026-12-27 from this project’s [graph reader](read_result.py) and [kind catalogue](../../KINDS.md), both under the MIT licence. The examples are original.

The checks for unnamed parties and roles that pass between the parties in `read_result.py` and `who.py` were written here on 2026-12-27 under the MIT licence. We used original examples and the development split of the [linked contracts](../../dataset/README.md). See the [source manifest](../../dataset/sources.toml) and [reuse terms](../../dataset/LICENCES.md) for the text licences and CC BY 4.0 labels.

The checks in `fit.py` for periods covered by a payment, refunded fees and recurring payments were written here on 2026-12-27 under the MIT licence. We used invented examples and the development split of the [linked contracts](../../dataset/README.md). See the [source manifest](../../dataset/sources.toml) and [reuse terms](../../dataset/LICENCES.md) for text licences and the CC BY 4.0 labels.

The checks on requests, demands and names of on-demand services in `condition_times.py` and `fit.py` were written for this project on 2026-12-27 under the MIT licence. We used original examples and the development split of the [linked contracts](../../dataset/README.md). See the [source manifest](../../dataset/sources.toml) and [reuse terms](../../dataset/LICENCES.md) for the text licences and CC BY 4.0 labels.

The payment headings, percentage bases and checks on numbered payment terms in `price_lists.py` were written for this project on 2026-12-27 under the MIT licence. The checks use invented clauses and the development split of the [linked contracts](../../dataset/README.md). See the [source manifest](../../dataset/sources.toml) and [reuse terms](../../dataset/LICENCES.md) for the text licences and CC BY 4.0 labels.

The time phrases, failure verbs and checks on list boundaries in `condition_times.py` were written here on 2026-12-27 under the MIT licence. We checked them with original examples and the development split of the [linked contracts](../../dataset/README.md). See the [source manifest](../../dataset/sources.toml) and [reuse terms](../../dataset/LICENCES.md) for the contract licences and the CC BY 4.0 labels.

The expressions in `who.py` for joint declarations, paired role definitions, roles in attached agreements, legal forms, separators between party names, first-person statements by a partnership, definitions of the contracting parties, references to the opposite side and references to outsiders were written for this project on 2026-12-27 under the MIT licence. The checks use invented examples and the development split of the linked contracts.

The patterns for labelled fees, defined percentages and limits in `price_lists.py` were written here on 2026-12-27 under the MIT licence. We checked them on invented examples and the development split of the linked contract dataset.

The checks in `who.py` for office holders named by employer and title were written here on 2026-12-27 under the MIT licence. We checked them with invented examples and the development split of the [linked contracts](../../dataset/README.md). See the [source manifest](../../dataset/sources.toml) and [reuse terms](../../dataset/LICENCES.md) for text licences and CC BY 4.0 labels.

The expressions in `who.py` for possessives and explicit assignments of responsibility were written for this project on 2026-12-27 under the MIT licence. We checked them with invented agreements and the development split of the linked contracts.

The direct address and reader identification checks in `who.py` were written for this project on 2026-12-27 under the MIT licence. We checked them with invented agreements and the development split of the linked contracts.

The checks for a speaker named in parentheses in `who.py` and `build.py` were written for this project on 2026-12-27 under the MIT licence. We checked them with invented agreements and the development split of the linked contracts.

The checks for counted institutions and repeated lists of formal names in `who.py` and `build.py` were written for this project on 2026-12-27 under the MIT licence. We checked them with invented agreements and the development split of the linked contracts.

The expressions for active subjects after headings and conditions in `who.py` were written for this project on 2026-12-27 under the MIT licence. We checked them with invented agreements and the development split of the linked contracts.

The expressions for passive agents in relative clauses and other modifiers in `who.py` were written for this project on 2026-12-27 under the MIT licence. We checked them with invented agreements and the development split of the linked contracts.

The checks for a shared actor in consecutively numbered instructions in `who.py` and `build.py` were written for this project on 2026-12-27 under the MIT licence. We checked them with invented agreements and the development split of the linked contracts.

The expressions in `agencies.py` for public bodies, representation, government office names and regulatory responsibilities were written here on 2026-12-27 under the MIT licence. The checks use invented agreements and the development split of the linked contracts.

The appointment phrases, office titles and checks for changes of role in [appointments.py](appointments.py) were written for this project on 2026-12-27 and 2026-12-28 under the MIT licence. We tested them with [invented agreements](../../tests/graph/test_appointments.py) written here on 2026-12-28 under the same licence.
