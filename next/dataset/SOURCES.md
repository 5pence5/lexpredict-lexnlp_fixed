# Sources

## Quote recovery and test examples

The word, date, comparison and currency patterns used by the optional quote hints in
[`spans.py`](spans.py) were written for this project by Codex on 2026-12-27.
They are original MIT-licensed rules for deciding which excerpts to show.
They cover a limited set of English expressions.

The new examples in [quote recovery tests](tests/test_quote_recovery.py),
[numeric export tests](tests/test_numeric_exports.py), [offline browser
checks](tests/browser_check.js) and [resume tests](tests/resume.test.js) were
invented for this project on 2026-12-27 and are licensed under MIT. The same
applies to the new review and export scenarios in
[`test_finish.py`](tests/test_finish.py). These examples use fictional text,
amounts and reviewer responses.

## Existing contracts, labels and reviews

[`sources.toml`](sources.toml) lists the publisher, source address, retrieval
date and licence for each contract. [Licences and credits](LICENCES.md) explains
the terms for the contract texts, the MIT code and the CC BY 4.0 labels and
[guide](GUIDE.md).

See [how the labels were made](README.md#how-the-labels-were-made) for the
origin of the drafts and settled records. [Review instructions](README.md#have-a-person-check-it)
and [the review folder guide](reviews/README.md) explain how separate human
submissions are recorded and checked.
