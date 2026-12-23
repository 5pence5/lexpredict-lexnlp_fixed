# Sources

The rules and word lists here were written for this project, without opening the source of LexNLP. They use no outside word list, model or table.

Used to develop and measure them, and not shipped in the package:

- `tests/graph/gold` and `gold2`: 14 invented contracts, written and labelled by an AI.
- [CUAD v1](https://www.atticusprojectai.org/cuad), The Atticus Project, CC BY 4.0: 35 amendments. Only positions and AI-made labels are kept in `tests/graph/gold_amendments`, not the text, which names real people.
- 20 amendments from SEC filings, by way of the `chenghao/sec-material-contracts` dataset. Neither text nor labels are kept here.
- The project's own linked contract dataset in `next/dataset`.
