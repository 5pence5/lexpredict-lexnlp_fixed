# Second gold test set for the contract graph

Six contracts of other types and in other drafting voices than those in `../gold`.

They were kept back for one test of the linker on contracts it had not seen. That
test is done: it found 51 of the 145 links from a specific duty to what follows
when it is not performed (recall 0.35, precision 0.94). The misses were then used
to write more rules, so **this set is now for development, and a score on it says
nothing about new contracts.** `split.json` still files all six under `holdout`.

**The contracts, labels, links and questions were written by an AI (Claude). No
lawyer has checked them.** The companies and people are invented.

The files, the build step and the labelling rules are those of
[`../gold/README.md`](../gold/README.md). In `../gold`, run
`python build.py --folder gold2`, and add `--check` to change nothing.

`questions.json` has one extra key, `style`: `direct` for a plain, exact question
and `loose` for ordinary business wording.

## Choices the rules left open

- **"We" and "you"**, where the contract defines them, are role names, so every
  form of them outside a heading is a mention and a use.
- **Tables**: in a table of service levels each row is two norms, the standard and
  its credit. The bearer is in the sentence above the table.
- **`limits`** includes a permanent cut in a price or fee, but not money held back
  for a time, and not interest.
- **Interest on late sums** links from every norm that makes a party pay a sum,
  even with no date of its own, but not from an indemnity.
- **A default clause or a guarantee for "any payment"** links from all of them,
  indemnities included.
- **A term defined by pointing at a clause** has its Term record in that clause.
- **An option that lapses** if it is not used in time has no `on_breach` link,
  because nobody had a duty to use it.
