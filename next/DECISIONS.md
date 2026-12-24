# Decisions

What was decided where the specification was silent, or where this package differs from it.

## Different from the specification

1. **Documents carry structure.** `Document` also takes `blocks`, `annotations`, `origins`, `issues` and `metadata`, so that file readers and extractors share one model. Only the text counts for the hash.
2. **Extractions have parts.** `parts` are named child spans, each with an optional value. They count towards the id, because two results can differ only in their parts.
3. **Extractors can link.** A candidate can link to another candidate of the same extractor, to an earlier extraction, or to a block. `Relation.target_type` says which.
4. **Three more spec fields.** `uses` and `optional_layers` name what helps but is not needed. `nested` exempts an extractor's results from longest-wins.
5. **Two more core values.** `ReferenceValue` and `IdentifierValue` are shared by all law packs.
6. **Asking for a relation returns its ends.** Otherwise every such relation would lose its ends and be dropped.
7. **Batches have a time limit.** A crash or timeout costs only the document being worked on.
8. **Bundled plug-ins need no list.** Any sub-package of `extractors` or `packs` with a `plugin` module is loaded.
9. **The locale is optional.** Without it, very common words settle the language, or the call fails and says so. A language that no extractor covers gives an issue, not a quiet empty result.
10. **The package ships two layers and an outline.** The specification left layers to plug-ins. Three plug-ins then each wrote their own sentence splitter, so `lexnext.structure` does it once. Extractors import `outline()` instead of asking the engine for it, so the plug-in interface did not change.
11. **`context.wanted` tells a plug-in which of its kinds are used.** The engine only runs the plug-ins that a request needs, but one that makes several kinds did all of its work for any of them.

## Where the specification was silent

- **Confidence as a tie-break** applies only when every extraction of that kind in the document has one. Comparing some pairs and not others gives no consistent order.
- **Equal length, confidence, priority and extractor:** the earlier start wins, then the lower id.
- **`und` extractors always run**, next to the ones for the closest locale. If `en` replaced `und`, an English company-number finder would silently switch off a language-free IBAN finder of the same kind.
- **A closer locale only wins if it can run.** When the `en-GB` extractor lacks a dependency, the `en` one is used.
- **Reading a parent kind.** An extractor that emits `date.effective` and reads `date` gets plain dates only. Otherwise every such pair would wait for each other.
- **`uses` counts for cycles.** Breaking a cycle quietly would make results depend on what else was asked for. The error names the whole circle.
- **Naming extractors** with `extractors=` overrides the choice by locale and also returns the relations they make, with both ends. Dependencies still come from every installed extractor.
- **A request that matches extraction kinds never means relations.** `term` does not pull in what `term.refers_to` points to.
- **`nested` exempts only that extractor's own results.**
- **Value classes are checked when they are registered.** A field called `type`, floats, and unions that look alike in JSON are refused.
- **`load()` is optional.** Batch workers call it before they take documents, so slow loading is not a timeout.
- **`min_confidence` also applies to relations.**
- **`context.results()` follows the caller's `overlaps` option**, so a dependent extractor sees what the caller would see.
- **Links whose target lost an overlap** disappear without an issue. A link to a key that never existed is an error.
- **A result says how it was made.** `result.settings` holds the extractors, `overlaps` and `min_confidence`, because an accuracy promise only holds for results made the way it was measured.
- **Durations** also allow `quarter`.
- **Numbers** also accept `int`, which is exact.
- **Argument errors in a batch** always raise, also with `on_error="collect"`.
- **Python's own exception chain** still holds the original error of a failed extractor, which may quote the document. Our messages, issues and logs do not.
- **Clauses that are worked out from plain text stay out of the result.** Links by `block_id` point only at blocks the caller's document has. Link to a `clause.numbered` extraction instead.
