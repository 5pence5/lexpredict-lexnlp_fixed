Save human reviews here. Keep the downloaded name, `<id>.<reviewer>.json` for a whole contract or `quick.<reviewer>.<page>.json` for a quick check. Older `quick.<reviewer>.json` files still work. Keep AI proposals and draft labels separate.

Run `python -m dataset finish` from `next/` to rebuild checks from the current submissions. See [reviewing the labels](../README.md) for instructions on pausing and resuming.

From `next/`, run `python -m dataset finish --split dev --dry-run` to check the development batch and list changed files without saving. Remove `--split dev` to include all contracts.
