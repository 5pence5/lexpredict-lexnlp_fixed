# Decisions

What was decided where the specification was silent, or where this package differs from it.

## Different from the specification

1. **Documents carry structure.** `Document` also takes `blocks`, `annotations`, `origins`, `issues` and `metadata`, so that file readers and extractors share one model. Only the text counts for the hash.
2. **Extractions have parts.** `parts` are named child spans, each with an optional value. They count towards the id, because two results can differ only in their parts.
3. **Extractors can link.** A candidate can link to another candidate of the same extractor, to an earlier extraction, or to a block. `Relation.target_type` says which.
4. **Two more spec fields.** `uses` names kinds that help but are not needed. `nested` exempts an extractor's kinds from longest-wins.
5. **Two more core values.** `ReferenceValue` and `IdentifierValue` are shared by all law packs.
6. **Asking for a relation returns its ends.** Otherwise every such relation would lose its ends and be dropped.
7. **Batches have a time limit.** A crash or timeout costs only the document being worked on.
8. **Bundled plug-ins need no list.** Any sub-package of `extractors` or `packs` with a `plugin` module is loaded.

## Where the specification was silent

- **Confidence as a tie-break** applies only when every extraction of that kind in the document has one. Comparing some pairs and not others gives no consistent order.
- **Equal length, confidence, priority and extractor:** the earlier start wins, then the lower id.
- **`und` is the last step of the locale fallback**, so an `en` extractor replaces an `und` one for the same exact kind.
- **`min_confidence` also applies to relations.**
- **`context.results()` follows the caller's `overlaps` option**, so a dependent extractor sees what the caller would see.
- **Links whose target lost an overlap** disappear without an issue. A link to a key that never existed is an error.
- **Durations** also allow `quarter`.
- **Numbers** also accept `int`, which is exact.
- **Argument errors in a batch** always raise, also with `on_error="collect"`.
- **Python's own exception chain** still holds the original error of a failed extractor, which may quote the document. Our messages, issues and logs do not.
