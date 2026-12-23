# Gold test set for the contract graph

Eight contracts with their facts, the links a careful lawyer would draw, and
questions a business user might ask.

**The contracts, labels, links and questions were written by an AI (Claude). No
lawyer has checked them.** The companies are invented. Scores against this set
show agreement with those labels, not legal correctness.

| File | Holds |
|---|---|
| `<name>.txt` | the contract |
| `labels/<name>.json` | hand labels, as exact quotes within a clause, no offsets |
| `<name>.facts.json` | built from the labels by `build.py`, do not edit |
| `links.json` | the true links, by contract |
| `questions.json` | questions and the norms that answer them |
| `split.json` | which four contracts are `dev` and which are `holdout` |

`links.json` and `questions.json` hold both sides of the split, so read only the
`dev` entries while building. `python build.py --only dev` rebuilds one side and
`--check` fails if a facts file is out of date.

## Rules for the facts

- **Ids** give kind and clause: `n-5.1(a)-1` is the first norm in 5.1(a).
- **Clauses** run to the end of their last sub-clause. A label is the number as
  cited. The words "Clause", "Section" and "paragraph" are left out of it, while
  "ARTICLE 4", "Schedule 1" and "Part A" are kept. Items of a schedule are
  `Schedule 1.2`. Lists inside one sentence, (i) to (iv), are not clauses.
- **Parties**: a mention is a full name or role name. "It", "each party" and
  relational roles such as Receiving Party are not mentions. A role name is also
  a term. Headings hold no mentions and no uses.
- **Norms**: one per act required, forbidden or allowed, so "shall A and shall B"
  is two. The second may start at its own verb, with the bearer range pointing
  back. In a list, each item is a norm and the bearer is in the opening words.
- **Kinds**: "may" is `permission`, "is entitled to" and "has the right to" are
  `right`, "shall not", "may not" and "is not entitled to" are `prohibition`.
  "Is not liable", "is not required to" and liability caps are `exemption`.
  A warranty is an `obligation`.
- **Automatic effects** ("is deemed accepted", "the credit is lost") are
  `obligation` with no bearer, because no kind fits them.
- **Bearer** leaves out "the". It is None when the text names no one. "Shall be
  paid by the Borrower" does name someone.
- **Conditions** hold the full wording, failure wording included. "Unless",
  "except" and "without consent" are exceptions, but "Unless the notice is given"
  in front of a loss of rights is a condition.
- **Deadlines** need a number, a date or a stated event ("before the work
  starts"). "Promptly" and "monthly" are only `timing`. A period of notice is
  `at_least_before`. "Not later than 5 days after" is `within`.
- **A limit reached through a term** ("within the Payment Period") is `timing` on
  the norm, and the Deadline record sits in the definition.
- **Amounts**: money per day or week of default is a `rate`, a yearly or monthly
  price is `fixed` with `per`. A percentage cap is a `cap` with no currency.
- **Not norms**: definitions, governing law, how long the contract lasts, "nothing
  limits liability for fraud", "clause 8.1 does not apply to". The last two
  still give an `overrides` link.

## Rules for the links

- `bound` is empty when the text names no bearer. The party a lawyer would infer
  is in `implied_bound`, which need not be scored. One agentless norm has none,
  because the contract does not say who must act.
- A relational role is bound to every party that can hold it.
- `due` includes notice the bearer must give and how long a duty lasts. A period
  that only tests someone else's default ("unpaid for 45 days", "not cured in 30
  days") is a Deadline fact but not a `due` link.
- `on_breach` scope: `duty` when the consequence is aimed at that failure or that
  kind of failure, such as any late payment. `clause` when it is aimed at breach
  of the clause holding the duty. `agreement` when any (material) breach will do.
  Where two apply, the narrower is given.
- General breach clauses link from every obligation and prohibition of the party,
  implied bearers included, and from duties that are themselves consequences.
  Automatic effects cannot be breached.
- A remedy for failing to perform a remedy links from that remedy only. Where one
  clause gives "may do the work" and "shall repay the cost", both are linked.
- Duties that follow termination are not consequences of the original breach.
- `overrides` needs words of priority, or a clause that says another does not
  apply. `limits` lists the money consequences under a cap, without carve-outs.

## Rules for the questions

- `duties` holds every norm that should come back, permissions and caps included.
- "Within N days" is every obligation of the party with a `within` or `by` limit
  of a stated length up to N calendar days. 5 business days count as 7, 10 as 14,
  a month as 30. Fixed calendar dates and notice periods are left out.
- `consequences` holds the `duty` and `clause` links of those norms. The
  `agreement` ones are in `general_consequences`: right to show, not required.
  When a norm has only general consequences, they move to `consequences`.
- `consequences` is null when the question does not ask, and empty when it asks
  and the contract states none.
- `implied` marks duties whose bearer is inferred.
- Unanswerable questions cover missing topics and parties that are not in the
  contract, some with names close to a real party.
