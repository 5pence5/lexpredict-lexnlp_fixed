# Defined terms and cross-references

Finds the clauses of an English contract, every defined term and its uses, and every reference to a clause. It ties each use to its definition and each reference to the clause it means, and points out likely drafting faults.

```python
from lexnext.extractors.terms import analyze

result = analyze(text)  # or a document, which also uses its layout
result.definitions, result.uses, result.references, result.clauses
result.likely_findings  # the faults to show first
```

`lexnext.extract` gives the same as `clause.numbered`, `term.definition`, `term.use`, `reference.clause` and `finding.drafting`.

If a sentence gives every undefined term the meaning it has in another document, `analyze` also records that sentence in `result.imports`. Each record gives the other document's name, the positions of the sentence and the surrounding clause when known. `result.get(record.id)` and iteration include these records. The `terms/1` export from `result.to_dict()` includes them under `imports`. It leaves out the contract text.

When a number appears twice, a title can tell the clauses apart. For example, “Section 2 (Payment Terms)” and “Section 2 (Delivery Terms)” can point to different paragraphs even from the same sentence. An untitled citation may still be ambiguous. Check the target and any `duplicate_number` finding.

## With the small model

The rules find a term by its quotation marks or by set words such as "means". Contracts that use neither lose terms. An optional model, an Ettin 32M encoder, reads the sentence instead. It also sees references described in words, and tells references to another document or a law from references inside the contract.

```python
from lexnext.extractors.terms.reader import OnnxReader

result = analyze(text, OnnxReader("/models/terms"))
```

`TermsExtractor("/models/terms")` in `plugin.py` does the same for a registry of your own. Its id is then `terms.model`, so that stored results say a model took part, and its version ends in the start of the model's fingerprint, so that each model has its own confidence table.

The model only points. The rules still decide what a term means and which clause a reference is about. It adds what it scores at 0.85 or more, and drops a term without quotation marks that it scores below 0.2. `Settings` changes both.

No model comes with the package, and the trained one is not published yet. `lexnext.models` says what a folder needs and how it is checked. The network is called `tagger`. It takes `ids` and gives, for each token, seven scores: nothing, then first and later token of a term, of a reference inside the contract, and of a reference to something else.

## Figures

35 contracts from six countries that neither the rules nor the model had been tuned on. AI made the labels and nobody has checked them, so this is agreement, not accuracy.

| | Rules | Rules and model |
| --- | --: | --: |
| Defined terms found | 78.1% | 87.6% |
| Definitions given that are right | 93.0% | 92.3% |
| References found, of 284 | 239 | 254 |
| References to another document or a law seen as such, of 119 | 80 | 101 |
| References tied to the right clause, of 149 | 93 | 95 |

The model hardly helps with the last row. Most of those failures come from headings that the outline misses or places at the wrong level.

The model is 38 MB. It reads 100,000 characters in about 1.3 seconds on a 4-core Intel Xeon. With the newest processor instructions hidden, to imitate an older laptop, it takes about twice as long and gives 98% of the same answers. When making the file, leave the two layers of the head unrounded: rounding them made some full stops look like defined terms.

## Drafting findings

Look at `likely` first: it marks the findings that are worth showing. The others are possible faults, and many are none.

Version 1.6.0 looks for a plain explanation before it reports something: a number that belongs to a law or another agreement, a clause under a heading that the outline missed, a term explained after a colon or a tab, a name of a body, or two agreements in one file. On 703 public contracts it gives, together with the changes since version 1.2.0, 586 broken references instead of 1,222, 941 undefined terms instead of 2,911, 213 unused terms instead of 828 and 107 double definitions instead of 245. Those marked likely hardly change: 89 missing attachments instead of 95, and the same for the rest. These are counts and no measure of accuracy. In the samples that were read, most of the findings that went were wrong, and many of those that stay without `likely` still are.

## Weak spots

- Outlines of PDFs whose numbers were torn off their text, and lists inside sentences.
- A number that belongs to another document can still be shown as a missing clause of this one.
- A term defined twice gets the right meaning for about 87% of its uses.
- English only.
