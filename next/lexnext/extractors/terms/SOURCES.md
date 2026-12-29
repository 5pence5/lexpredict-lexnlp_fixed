# Sources

No table, word list or dataset was copied. The word lists and patterns in this folder were
written by hand for this package on 2026-12-23, MIT licence.

Real contracts were read to tune and to measure it. None of their text ships in the package:

| What | Address | Licence | Date | Used for |
|---|---|---|---|---|
| CUAD v1, 510 contracts | https://huggingface.co/datasets/theatticusproject/cuad | CC BY 4.0 | 2026-12-23 | 227 development contracts for tuning; 20 test contracts for totals only |
| Model contracts of the UK government (7) | https://www.gov.uk | Open Government Licence 3.0 | 2026-12-23 | Tuning on UK numbering |

The lists in `doubts.py` (bodies, common nouns, kinds of paper) were written by hand on
2026-12-29. 703 public contracts, none of them stored here, were used to count findings
and to read samples.

The cross-reference scope rules also use examples from the development split of
the [linked contracts](../../../dataset/LICENCES.md). They were written here
under the MIT licence. The text in the tests is invented.
