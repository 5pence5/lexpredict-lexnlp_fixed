# Key facts of a contract

Short answers that people ask of every contract. English only.

| Kind | Value | What it says |
|---|---|---|
| `contract.title` | `TextValue` | What the contract calls itself |
| `contract.law` | `LawValue(name, code)` | The governing law, with its ISO 3166 code (`US-NY`). One result for each law. `name` is `None` when it is left blank |
| `contract.end` | `EndValue(outcome, date, length, start)` | When the first term ends |
| `contract.renewal` | `RenewalValue(how, length, repeats)` | Whether and how it goes on after that |
| `contract.renewal_notice` | `DurationValue` | How long before the end of a term a party must say that it does not want a renewal, or, where the renewal is `optional`, that it wants one |
| `contract.assignment` | `AssignmentValue(rule, scope, change_of_control)` | Whether it can be passed to somebody else: `consent`, `free` or `barred` |
| `contract.termination` | `TerminationValue(scope, notice)` | A right to end it without giving a reason, and the notice it takes |
| `contract.exclusivity` | `ExclusivityValue(form)` | A promise that somebody is the only one: `rights` (an exclusive right, licence or role), `purchase` (goods must come from one source) or `others` (no dealing with anybody else) |
| `contract.non_compete` | `NonCompeteValue(scope, after_end, length)` | A ban on competing: whom it binds, whether it goes on after the contract ends, and for how long |
| `contract.audit` | `AuditValue(scope, covers, notice, per_year)` | A right to look at the other side's `records` or `premises`, the notice it takes, and how many times a year it may be used |
| `contract.insurance` | `InsuranceValue(scope, covers, additional_insured)` | A duty to hold insurance, or a rule about it: the types it must cover, and whether somebody else must be named on the policy |
| `contract.ip_ownership` | `OwnershipValue(how, scope)` | Who gets the inventions and works that somebody makes: `assigned` ("hereby assigns"), `promised` ("shall assign"), `for_hire` or `owned` |
| `contract.first_refusal` | `FirstRefusalValue(form, length)` | A right to be asked first: `refusal`, `offer`, `negotiation` or `match` |
| `contract.non_solicit` | `NonSolicitValue(whom, scope, after_end, length)` | A ban on hiring away `staff` or taking `customers`, and how long it lasts |
| `contract.warranty_period` | `DurationValue` | How long goods, software or work are under warranty |
| `contract.change_of_control` | `ChangeOfControlValue(effect, scope)` | What happens when a party is sold, merges or gets a new owner: the contract `ends`, it counts as a `transfer`, it is `allowed`, `notice` or `payment` is due, the term is only `defined`, or `other` |
| `contract.no_challenge` | `NoChallengeValue(form, scope, after_end)` | A promise not to `contest` somebody's rights, not to `sue`, or a `release` of claims |
| `liability.exclusion` | `LiabilityExclusion(losses, scope)` | Types of loss that cannot be claimed, such as `consequential` and `lost_profits`. Limits with an amount are `payment.cap`, from the money extractor |

The first five give one answer for the contract, or one for each law. The others give a result for every sentence that has a rule, so "neither party may assign" and "but Alder may assign to a subsidiary" can be two results. `scope` is `both` or `one`: whether the rule is for every party or names one side.

```python
from lexnext import extract

result = extract(text, locale="en", kinds={"contract.end", "contract.renewal"})
for fact in result:
    print(fact.kind, fact.value, fact.text)
```

The start of the contract is `date.agreement` and `date.effective`, from the [deadlines extractor](../deadlines/README.md).

## Reading the results

- **The span** is the whole sentence. The part `place` or `time` marks the words that hold the answer.
- **`EndValue.outcome`** keeps apart what a missing date would hide: `date`; `open` (it runs until somebody ends it); `event` (when something happens); `length` (the length is known, but not the day it starts); `blank` (a gap in a draft). No result means that nothing was found, not that the contract has no end.
- **`worked_out`** is true when the date was counted from a length. `doubt` then says what is uncertain. "Three years from 1 March 2020" gives 28 February 2023, and the doubt says that it can also be read as 1 March 2023.
- If the day and month could be swapped, `contract.end` keeps both readings in the value and `alternatives`, including when that date starts a counted term. Check `doubt` before relying on either. The notice still gives the required length, with `date_doubt` explaining why no cutoff was set. The portfolio calendar leaves out the disputed end and dependent reminders.
- Check **`doubt`** on lengths, renewals and notices before using them. With “sixty (30) days” the notice keeps the stated digits, the warning gives both readings and there is no calculated deadline. A disputed first term cannot set a derived end or notice date. A disputed renewal length cannot schedule another term. Explicit dates can still stand on their own.
- A notice marked **`clear_days`** excludes both the day of notice and the day of expiry. For a term ending 31 December, 30 clear days gives 30 November. Business days still need the correct calendar.
- A window such as “at least 30 days but no more than 90 days” keeps its minimum in the value and its maximum in `maximum_count`, a decimal string in the same unit. A strict bound sets `more_than` or `less_than`. The calculation uses whole calendar dates. “More than 30 days” allows a full extra day.
- When both dates can be calculated, **`first_day`** through **`last_day`** gives the inclusive window to stop renewal. For an option, use `first_day_to_renew` through `last_day_to_renew`. In “between 30 days and 90 days before the end”, the window opens 90 days before expiry and closes 30 days before it. A lone “no earlier than” gives no deadline. Conflicting limits, alternatives and mixed units need review.
- **`last_day`** on a renewal notice is the last day to give it, for an automatic renewal whose first term has a known end. Where a party has to ask for the renewal instead, it is called **`last_day_to_renew`**: the last day to ask. Check it against the contract: notice clauses often say when a notice counts as received.
- **`RenewalValue.how`** is `automatic`, `optional` (a party may choose it), `agreed` (both must want it) or `none` (the contract rules it out).
- “Will renew unless either party gives notice” is automatic. “Will renew only by mutual agreement” requires consent. A notice saying a lease will end does not, by itself, establish a general ban on renewal.
- For “up to two successive one-year terms”, **`max_renewals`** is the integer 2 and **`length`** is one year. An absent count gives no known ceiling. A limit on a choice to renew still requires that choice. Check **`doubt`** for conflicting counts or a separate choice about later renewals.

An amendment is read as a paper of its own. Its answers do not replace those of the contract that it changes.

## The model for all contract-wide rules

Rules miss many sentences because each contract words them its own way. A second optional model, `contract-rules`, reads the whole contract once and gives every sentence a score for 16 kinds: governing law, end, renewal, ending without a reason, assignment, change of control, exclusivity, bans on competing and on hiring, first refusal, audit, insurance, ownership of inventions, warranty period, promises not to sue, and excluded losses.

- A sentence that the model is sure of and the rules missed is added. The rules then read its details as well as they can. A detail that cannot be read stays empty.
- What the rules found is dropped when the model is very sure that the sentence says something else.
- For an added sentence `rule_id` is `model`. `raw_score` says how sure the model was, from 0 to 1. It is not a measured chance of being right. The extractor is called `keyfacts.finder`.
- It also does the work of the model for the end below, so only this one is used when a folder holds both.

Tested once, on 58 varied contracts that nobody had read, with the plan written first. Two AI readers listed the sentences and judged the facts without knowing which version gave them, and a third settled differences. No person has checked them, so this is agreement, not accuracy. The ranges come from drawing whole contracts again.

| Contract-wide rules | Rules alone | With the model |
|---|--:|--:|
| Sentences found, of 372 | 185 (50%) | 219 (59%), +4 to +15 points |
| Facts right, of those judged | 203 of 269 | 226 of 295 |
| Share wrong | 25% | 23%, -6 to +3 points: no clear change |

About four in ten such sentences are still missed. So "nothing found" does not mean that the contract is silent.

**The model file is not published.** It is 37 MB and adds about 0.65 seconds for a contract of 35,000 characters on four cores. With a copy, use [one folder for all models](../../../docs/models.md).

## The model for the end

Rules need to know the words in which an end is told, and new contracts keep using others. An optional small model points at the sentence that states the end. The rules then read the date, length or event in it. The model never writes an answer of its own.

- What the rules find stays, unless the model is much surer of another sentence, or the rules saw only an event in the one it points at.
- Where the model decided, `rule_id` begins with `model-`, and `raw_score` says how sure the model was, from 0 to 1. It is not a measured chance of being right.
- The last day for a renewal notice follows from the end, so it can change too. All other facts come from the rules alone.
- The extractor is called `keyfacts.model` then, instead of `keyfacts.rules`.

Scored once, on 90 US filings that nobody who worked on this had read, with answers written by an AI reader. So this is agreement, not accuracy. Half of the filings were picked because they speak of renewal.

| End of the contract | 1.6.0 | 1.7.0, rules alone | 1.7.0 with the model |
|---|--:|--:|--:|
| Right, of 56 that state one | 35 | 35 | 42 |
| Partly right | 5 | 6 | 7 |
| Wrong | 6 | 5 | 4 |
| Missing | 10 | 10 | 3 |
| Given, of 34 that state none | 4 | 4 | 7 |

So the model finds most of the ends that the rules miss, and gives a few more where there is none. It lost no end that the rules had right.

**The model file is not published.** With a copy, or one made with `tools/keyfacts/train_pointer.py`, use [one folder for all models](../../../docs/models.md). It is 37 MB and adds about 0.12 seconds for a contract of 35,000 characters on four cores.

## How good it is

Scored against the answers that people wrote for CUAD v1. The wording was tuned on 146 contracts. The other 283 are the shared test half, scored once: the first table with version 1.0.0, the second with 1.1.0 for its first three rows 1.2.0 for the next three, 1.3.0 for the five after them and 1.5.0 for the last two. The authors of this project had read that half before, for other work, so it is not a blind test. For the rules from exclusivity down, except types of loss, the [clause type labels](../clauses/README.md) had been scored on it at least six times. The contract review had also looked at 60 of the 283, once for bans on competing and once for renewals and missing clauses, and its rules were changed afterwards.

| Question | Right, tuned on (146) | Right, test half (283) | Wrong or not asked for, test half |
|---|---|---|---|
| Title | 123 of 146 | 235 of 283, and 22 more nearly the same | 17 wrong |
| Governing law | 113 of 117 | 222 of 250 | 7 wrong or with one law too many |
| End date | 57 of 71 | 74 of 130 | 6 wrong, 6 given where people gave no date |
| Renewal | 47 of 49 found | 95 of 103 found, 76 with the length people wrote | 2 wrong lengths, 19 given where people marked none |
| Renewal notice | 26 of 30 | 44 of 67 | 5 wrong, 15 given where people marked none |

Found means that a result lies in a passage that people marked. Whether the value is right was not marked by anybody.

| Rule | Found, tuned on (146) | Found, test half (283) | Given where people marked none, test half |
|---|---|---|---|
| Assignment | 96 of 106 contracts | 181 of 207 contracts | 7 of 76 contracts |
| Ending without a reason | 28 of 41 contracts | 79 of 114 contracts | 21 of 169 contracts |
| Exclusivity | 52 of 57 contracts | 72 of 99 contracts | 34 of 184 contracts |
| Ban on competing | 24 of 36 contracts | 43 of 62 contracts | 13 of 221 contracts |
| Audit rights | 57 of 62 contracts | 101 of 118 contracts | 13 of 165 contracts |
| Types of loss excluded | 90 of 93 passages | 197 of 211 passages | 29 of 184 results |
| Insurance | 42 of 44 contracts | 86 of 96 contracts | 9 of 187 contracts |
| Who owns what is made | 27 of 32 contracts | 55 of 72 contracts | 26 of 211 contracts |
| First refusal | 15 of 22 contracts | 23 of 46 contracts | 4 of 237 contracts |
| Ban on soliciting | 14 of 18 contracts | 36 of 46 contracts | 7 of 237 contracts |
| Warranty period | 9 of 18 contracts | 14 of 44 contracts | 5 of 239 contracts |
| New owner | 30 of 37 contracts | 44 of 70 contracts | 24 of 213 contracts |
| Not contesting or suing | 20 of 26 contracts | 28 of 52 contracts | 20 of 231 contracts |

- Version 1.1.0 reports fewer renewals of other things. The pattern was found on 703 other public contracts, and the test half was not scored again for it.
- People marked liability caps and exclusions together. The row on types of loss counts the marked passages that name a type of loss, chosen by a word search. Some of the 29 are real exclusions that nobody marked, such as what an arbitrator may award.
- Bans on competing are weak. On 81 more contracts that were kept back, the rules found them in only 7 of the 21 where people marked one. No result does not mean that there is no ban.
- First refusal and warranty periods are often missed: no result does not mean that there is none. On the 146 tuning contracts, most of the missed warranty marks speak of the time to inspect or reject goods, which this library does not count as a warranty period. A first refusal told without the usual words, as in "shall notify Birch, which may then buy", is missed too.
- People were asked only for intellectual property that passes from its maker to the other side. The library also gives sentences that say that each side keeps its own, so some results count as wrong here that answer a wider question.
- On the 81 contracts that were kept back: insurance 24 of 26, who owns what is made 13 of 20, first refusal 10 of 17, soliciting 7 of 11, warranty period 7 of 13.
- The wording for these rules, bans on competing and audits was checked and widened with 122,572 clauses from public SEC filings (KL3M, CC BY 4.0), after leaving out those that share text with CUAD.
- Version 1.2.1 looks for the same words as 1.2.0 for exclusivity, bans and audits, but faster. On 16,232 public texts, 8 of about 1,170 results differ. The test half was not scored again for it.
- An end date counts as right within one day, because people wrote the anniversary and this library gives the day before.
- For 30 more of the 130 end dates a sentence about the end was found, but no day was worked out.
- New owners and promises not to contest are the least reliable of these rules after warranty periods and first refusal. On the 81 contracts kept back they were found in 8 of 14 and 16 of 22. An exception for a merger inside a rule on transfer is given by `contract.assignment`, not again here, though people sometimes marked it.
- A rule for promises of the best price or terms was written, found 4 of the 16 marked in the test half with 6 of its 10 results wrong, and was left out.
- Version 1.4.0 reads more ends: when something happens ("terminated upon completion of the Works"), "unless terminated", leases and employment "for a term of", and the day that a loan falls due, which counts only when the opening words are those of a loan. The faults came from contracts outside CUAD. On CUAD's 146 tuning contracts the counts for end dates did not change, and on the 81 kept back they went from 29 to 30 right, with 2 dates instead of 1 given where people gave none. The test half was not scored again for it. On 68 other contracts that its author did not see, with answers written by an AI reader, 13 ends were right instead of 11 and 13 were missed instead of 15, with 6 wrong before and after.
- Version 1.5.0 reads more ends, renewals and notice days from faults on 133 public contracts outside CUAD, with answers written by an AI reader, and from US clauses about the term. On those 133, which are now practice and no test, the ends that are right went from 35 to 55, renewals from 19 to 23, notice periods from 14 to 16 and last days for notice from 4 to 9. Expect less on new contracts: 1.4.0 gained 9 on the contracts its faults came from and 2 on others. On CUAD's 146 tuning contracts 58 end dates are right instead of 57, and on the 81 kept back 31 instead of 30, with 3 dates instead of 2 given where people gave none. The test half was not scored again.
- Version 1.6.0 learns from 89 more US filings, with answers written by an AI reader. Before that they were used once as a test: ends right 22 of 56 with 1.4.0 and 28 with 1.5.0, renewals 15 and 16 of 26, notice periods 11 and 11 of 17, last days for notice 3 and 5 of 10. Now they are practice: 47 ends, 20 renewals, 13 notice periods and 7 last days are right on them, which says little about new contracts. Then 1.6.0 was scored once on 90 further filings that nobody had read, against 1.5.0: ends right 29 and 29 of 56 (wrong 8 and 9), renewals 15 and 15 of 24, notice periods 6 and 6 of 9, last days 5 and 5 of 9, contract dates 61 and 62 of 74, and renewals given where there are none 4 and 2. So the wording learned from 89 contracts did not carry over to new ones. Expect about half of the ends to be right. On CUAD's 227 development contracts the counts stay the same. `contract.change_of_control` gives fewer finds that only name a paper or speak of a job that ends. The two test-half rows for version 1.5.0 were not scored again.
- A small model that marks the dates on which contracts end was tried where the wording finds nothing. On the 133 contracts it added no right end and two wrong ones, so it is not used here.
- A death, an illness, a breach or a notice that cuts a contract short is not given as its end.
- A renewal that needs both sides to agree is outside CUAD's question. The 17 found in the test half are not counted as errors.
- The gap between the two columns is the usual one for rules: expect the test figures on new contracts, and look at the sentence.

- Version 1.11.0 gives fewer facts that a passing word set off, such as an audit right from "employees may inspect their time sheets", and does not read footers, website menus, contents lists or specimen forms. On CUAD's 227 development contracts no contract with a marked right lost it, and one or two false finds went for audits, insurance, warranties and new owners. The test half was not scored again. CUAD holds few contracts of the kinds that this is about, such as collective agreements, loans and mining.
- Version 1.12.0 gives fewer false audit rights: a company's own audit, a look at a site before a bid, a definition, or what a law says. On 703 public contracts 217 are given instead of 240, and nearly all of those that went were wrong. On CUAD's 227 development contracts the same contracts have one, and three passages fewer are given, two of which people had marked. The rule is still weak: on 30 contracts that nobody had read, AI readers found 18 of 32 audit rights of version 1.11.0 wrong, and 1.12.0 was not scored there.
- Version 1.13.0 finds more rights to look, such as entering a place to see its condition, records handed over on request and checks by others, and reads the items of a list together with the words that open it ("Birch shall: (a) ..."). It gives fewer facts that are about something else: another contract's length, longer opening hours, ownership of a yacht, a law that one duty must follow. It learned from 285 invented examples written after AI readers checked 119 real contracts. 74 of those were set aside and tried once at the end: 17 were right with 1.12.0 and 30 with this version, against 55 and 179 of the 211 that it was tuned on, so the wording carries over only in part. Those 74 were then used too. On 703 public contracts 259 audit rights are given instead of 217. On CUAD's 227 development contracts none with a marked right or rule of seven kinds checked lost it, 60 instead of 59 of 62 have their audit right on the 146 for tuning, and false audit rights went from 6 contracts to 8. It was not scored on contracts that nobody had read. Audit rights in other languages, and an end date told only in a schedule, are still missed.

The wording was learned from CUAD: see [SOURCES.md](SOURCES.md).
- Version 1.7.0 prefers any other end to one told in a recital ("WHEREAS, the term is to expire on 30 June"), which is often that of an earlier agreement.
