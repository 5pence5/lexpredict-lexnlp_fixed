# Obligations, rights and prohibitions

Finds who must, may or must not do what, for whom, when, and with which conditions and exceptions. Every part is an exact span of the text.

```python
from lexnext.extractors.obligations import extract

text = "Unless Buyer objects, Supplier shall deliver the Goods to Buyer within 30 days."
norm = extract(text).norms[0]
norm.kind  # 'obligation'
norm.bearer.text  # 'Supplier'
norm.action.text  # 'deliver the Goods to Buyer'
norm.exceptions[0].text  # 'Unless Buyer objects'
norm.timing[0].text  # 'within 30 days'
```

Through the core, the kinds are `obligation`, `prohibition`, `permission`, `exemption` and `consequence`.

## What to expect

- In “If the Buyer fails, within ten days, to supply an invoice, the Seller may terminate within 90 days”, the ten days belong to the failure condition. Only the 90 days are a time for terminating.
- In “Parking is forbidden in the courtyard”, the action is “Parking” and the quote keeps “in the courtyard”. No actor is named. “Parking may be prohibited” expresses a possibility, and “Parking is not expressly permitted” leaves the rule unresolved. Neither is read as a ban.
- `bearer` is empty when the text does not say who: "All invoices shall be paid in euro." The optional model works it out.
- “A rebate shall be given to Orla by Pike” and “Orla shall be given a rebate by Pike” both name Pike as the giver and Orla as the recipient. A date or payment method such as “by bank transfer” supplies no actor. “No written notice need be given” is an exemption. A clause that only says when notice is deemed given does not itself require delivery.
- In “Notice shall be sent to Cedar & Vale AG by Shore Services SA”, the reader keeps both full company names. An ampersand alone does not establish a company name. Short forms such as “SA” and “NV” must directly follow the name so that an address such as “Reno, NV” stays separate.
- In “After that date Orla may raise the price twice a year”, Orla holds the permission. The timing preserves both the reference to the date and the frequency. An opening date need not end with a comma.
- “A public invitation is not a breach of this covenant” gives an exemption. The invitation is the condition. The reader keeps the negated wording and leaves the actor empty. “May not be a breach” leaves the outcome open, and “not a material breach” addresses only severity.
- In “The Vendor warrants that the filters will be free from defects for six months”, the Vendor gives one warranty lasting six months. In “The parts must be free from defects”, the standard has no named bearer. Two standards for the same goods can share a warrantor, a stated period and a common exception. A denial or a forecast alone creates no warranty.
- In “The Seller agrees to keep a register and, if asked, forward a copy”, each act has its own object. Only the second depends on a request. “The Seller has the right to inspect the register and to upload a scan” gives two rights. A shared object, a choice or a possible change of actor can keep acts together.
- “The Dealer may take any of the following steps” can give separate rights. “The Dealer must take one of the following steps” preserves a single choice. Repeated middle dots can label duties. A complete opening such as “If an invoice is approved” can qualify every item even without a comma. An amount after taxes is a net amount, while “after taxes are deducted” can mark a time.
- In “The files will be held by the Agent for two years, at which point retention will be reviewed”, the Agent keeps the files. The review has its own time and no named actor. A requirement to hold a deposit in escrow also identifies a custodian. A statement of ownership, a legal finding or the deletion of a clause does not establish a record-keeping duty.
- In “If the price is not agreed the dispute shall be referred to an expert”, the disagreement is a condition and the expert is the recipient. Only a directly named agent such as “by the Buyer” identifies the person making the referral. For “may be referred” the rules also require a named agent or an express reference to authority such as “under clause 8”.
- In “4. Duties of the Buyer 4.1 The Seller shall send notice”, the duty belongs to the Seller. The reader recognises headings followed by a matching subsection, inserted paragraph numbers such as “(3A)” and short lead-ins such as “As a result”. In “Depending on the length of the lease the Tenant must give notice”, it keeps the criterion with that duty even if an unpunctuated table comes first.
- In “The River Service (acting on behalf of the Treasury)”, that statement lets the reader recognise a later promise by the River Service itself. A repeated role in lower case can also draw on an earlier undertaking. Compound subjects such as “the Council and participating organisations” keep both members, including after a titled citation or a page number. In a duty to discuss what “will or will not” happen, the alternatives stay in the discussion.
- In “Each report prepared by the Seller shall include a summary”, the report is the subject and the Seller bears the duty. An express performer can likewise be responsible for meeting standards for the work. Review and approval do not establish authorship. A reference ending in a full stop such as “paragraph I.D.” can also end the preceding sentence.
- Each item of a labelled list is its own norm, with the shared opening's actor and conditions. In “The Tenant is not permitted without consent to (a) sublet the flat or (b) alter the roof”, both prohibitions carry the same consent exception.
- A new lead-in or a restart of the numbering on a later line can end a long list. In “The Dealer commits to the following”, the dealer takes on the listed duties. An item beginning “at the Dealer’s discretion, to …” gives that dealer a choice. Discretion assigned to a different person stays a condition.
- A numbered promise can resume after a parenthesis. In “To maintain the pump (allowing the Inspector to inspect it) and will pay the costs”, the original promisor pays. An actor expressly named outside the parenthesis keeps their own duty. Paired modifiers such as “duly and punctually” or “directly or indirectly” leave the action verb with its clause.
- In “The fee shall be paid by Orla on demand by Pike”, Orla is the payer and “on demand by Pike” is a condition. Without the first “by” phrase, the requester alone does not identify the payer.
- In “The Dealer has no duty to replace: (a) glass and (b) hinges”, each object has its own exemption. The shared trigger includes “replace” and the verb field holds the head noun of the item. A qualification such as “other than brass” stays with the object it follows. If the items contain their own clauses, inspect the full quotation to check who has each duty.
- In “If the Client signs Annex A, the Operator may grant access”, the condition includes the letter A. A period after “Annex B” can end a sentence before the next numbered duty or condition. In a separate object such as “a revised invoice”, the article stays with the object.
- In “Subject to section 3.1 the Buyer may cancel”, the clause reference qualifies the right. The reader can also separate a short opening such as “Unless otherwise agreed” from the actor without a comma. More complex openings can still be ambiguous.
- The rules recognise consecutive labels such as “2.a.1” and “2.a.2” below a colon when the entries begin with recognisable actions or qualifiers. A condition at the start of one item applies to that item. A decimal figure or a single citation alone does not establish a list.
- In “appoint an officer who shall sign the report”, the officer is both the object of the appointment and the person who signs. Both quotes can include the same words. For marked lines, check the full quote, including any checkbox. The reader does not determine which boxes a party selected.
- A heading can run into the first numbered promise, as in “3. DELIVERY 3.1 Orla shall deliver the crates”. The rules skip a matching heading and section number when reading the actor. Check the source if the layout or numbering is unclear.
- An item can contain several actions. “Agrees not to sell and to insure” yields a ban on selling and a duty to insure. “Not to sell or to lease” keeps both verbs under the ban. When the scope is ambiguous, check the whole item. The trigger alone can be shared by a duty and a ban.
- A shared “shall”, “must”, “will” or “may” can cover several actions. “Shall notify the Buyer within five days and reimburse the Agent within thirty days” gives each action its own recipient and deadline. “Inspect and repair the Goods” shares an object and stays together. Alternatives, nested instructions and ambiguous conditions can also stay together. Read the full quote before deciding which qualifications apply.
- Not every "shall not" is a ban. “Shall not be prevented from selling” is a right, “no toll shall be payable” is an exemption, and “if the goods cannot be delivered”, “the date cannot be confirmed yet”, “a waiver shall not be taken as consent” and “signing this lease will not breach any law” give no norm. “Shall not be used except by the Landlord” has no bearer, because the Landlord is the only one who may. In “may, at its option, not rebuild”, the action keeps the “not”. A table row or a remark that only describes things can still be taken for a ban.
- A carve-out after a ban is an exception as a whole, as in “except that: (a) the Clerk may teach; and (b) the Clerk may write”. What it allows is also a right of its own.
- `subject` is what the sentence is about, whoever has to act: "All invoices".
- `timing` is the raw phrase. Working out due dates is the deadlines extractor's job.
- In “may withdraw by giving the Tenant thirty days' notice”, `counterparties` includes “the Tenant” and `timing` keeps the full notice requirement. A phrase like “upon receipt of notice to the Tenant” does not identify the sender of that notice.
- In “the fee shall be paid by the Buyer by 7 May”, the bearer is “the Buyer” and the timing is “by 7 May”. “Shall not later than 7 May pay” imposes a duty. “Shall not pay until 7 May” is a ban.
- A `Consequence` is what follows from a failure when nobody is told to act: "Overdue sums bear interest at 5%."
- Definitions, facts, predictions and "shall be deemed" clauses are left out on purpose.

Keep the trigger with the action. “Is never permitted to sell” is a prohibition and “is never required to sell” is an exemption. “Has the right not to renew” grants a right to refrain. The trigger includes “not to” and the action starts at “renew”. Reading the action alone can reverse the meaning.

## How it works

`tokens.py` splits the text and finds list labels. `triggers.py` finds the words that give force ("shall not", "hereby grants"). `subjects.py` finds who they apply to, with the help of `people.py`. `judge.py` turns away definitions, facts and predictions, and `bans.py` does so for bans. `phrases.py` finds conditions, exceptions and timing. `engine.py` runs these and builds the records. `lists.py` reads lists that run over many sentences. There is no model and no randomness, unless you add the optional model below.

## Measured agreement

Against labels written by an AI and not checked by a person, on passages from CUAD contracts:

| F1 | Tuning half | Held-out half |
| --- | --- | --- |
| Finds the norm | 0.943 | 0.868 (precision 0.937, recall 0.808) |
| ... with the right kind | 0.937 | 0.860 |
| ... and the right actor | 0.908 | 0.793 |
| ... and the right action | 0.827 | 0.708 |
| Counterparties | 0.701 | 0.638 |
| Conditions | 0.731 | 0.759 |
| Exceptions | 0.883 | 0.797 |
| Timing | 0.771 | 0.627 |

The held-out half was measured twice, totals only, both times before the changes described next. Use the right-hand column for what to expect on a new contract.

A second check uses the linked contract dataset, which other sessions labelled with other rules (it counts "deliver the Goods and issue an invoice" as two norms, for example). Its development half was used to find misses. Its test half was only measured, before and after:

| 17 contracts, test half | Before | After |
| --- | --- | --- |
| Labelled norms that were found | 72.6% | 74.3% |
| Found norms that are labelled | 90.3% | 91.1% |
| Right actor, when one is given | 93.5% | 92.5% |

On its development half the first row went from 65.2% to 83.1%, so most of that gain came from the wording of those contracts and does not carry over.

```
uv run python -m scripts.score_obligations dev
```

Speed: about 0.5 million characters a second on one core.

## Reading the score of a prohibition

"Is not entitled to compensation" is reported as a prohibition with a low score (0.6), because people differ on whether it bans anything. "Is not entitled to assign" bans an act and keeps a high score.

## With the optional model

A small language model finds many of the norms that the rules miss. It is not part of the package. It needs a folder with its files and three more packages. [lexnext/models](../../models/README.md) loads it and checks its files.

When the text names a party, the full name or role takes precedence over a shorter alias inside it. A role used for two parties leaves the list empty even if one party scores highly. With either wording, the original actor remains available in the text.

```
pip install onnxruntime numpy "tokenizers<1"
```

```python
from lexnext.extractors.obligations.neural import OnnxModel, extract
from lexnext.extractors.obligations.plugin import ObligationExtractor

result = extract(text, OnnxModel("path/to/folder"))
extractor = ObligationExtractor("path/to/folder")  # the same, for a registry of your own
```

`GuessExtractor` in `plugin.py` gives the model's guesses on their own, unsure ones included, for code that weighs several sources.

The model leads. It decides what is a norm and where the words are. What the rules found needs a lower score to stay (0.3 instead of 0.35), and items of a list need hardly any. The rules also name the actor, because they look back through lists and sentences, and they find the consequences. Norms that only the model found have the rule `model`. The rules alone are far faster.

For a repeated prediction at the same verb, the combined reader takes the highest score. On a match it keeps negative wording from the rules and can restore a time limit that the model shortened or omitted. Other conditions can still be missed. Review the surrounding clause before relying on a duty or permission. Invalid probabilities, incompatible score dimensions and spans outside the text raise errors.

The version ends in the first eight signs of the model's fingerprint, such as `3.2.0+1a2b3c4d`, because a confidence table fits one model only. The raw score is far too sure of itself, so do not show it as a confidence.

### Which party it falls on

Contracts often do not say who has to act: "you shall", "payment shall be made", "each party". From version 3.0 a second network reads the list of parties in front of the text and says which of them each norm falls on.

```python
norm.value.parties  # ('Birch plc',)
norm.value.parties_named  # False: the text did not name it, so it was worked out
norm.value.owed_to  # ('Acme Ltd',): the other side
norm.value.actor  # 'Birch plc' where the text says "you", "it" or nothing. Otherwise the text's own words
```

- Where the text names one party, its words decide. So do "the party of the second part", "all parties" and two names joined by "and". Otherwise the network does.
- A person whom the text names but the list lacks, such as "the Harbour Inspector", is given in the text's own words. "You" and "we" are given as they stand if nobody in the list fits.
- `owed_to` is the party that the words name as the one who benefits. If they name none, it is the other one of two parties, or among more the ones with the most duties and rights. That is a rule of thumb, right for about six in ten of the norms that are found.
- "You" and "we" are the same party all through a contract, so all places where they are used are weighed together.
- The parties come from the extractor in your registry that finds kind `party`, or else from the rules in `extractors/parties`. If that gives fewer than two, the actors that the norms themselves name join the list, such as the hirer in "the hirer must". A better party reader helps most.
- `parties` and `owed_to` are empty with the rules alone, and with a model folder that lacks the files `bearers.onnx` and `pairs.onnx`.

### Agreement with AI labels

No person has checked these labels, so none of this is accuracy.

**Which party, version 3.20 against 3.18.** The 124 varied contracts described below, 4,045 labelled norms, read by copies of the networks that had not seen them. Norms that were missed count as wrong. Some of these contracts were used to choose the rules, so expect a little less.

| Exactly the labelled parties, of all norms | 3.18 | 3.20 | 3.20, of the norms found |
| --- | --: | --: | --: |
| With the list that the party rules find | 38.4% | 41.9% | 55.4% |
| With the list from a trained party reader | 47.6% | 51.2% | 67.7% |
| With the labelled list of parties | 55.8% | 55.9% | 73.9% |
| To whom it is owed, trained party reader | not given | 46.4% | 61.4% |

With a perfect list the new rules change nothing, so they make up for gaps in the list. The lower thresholds find more norms (75.6% instead of 73.6%), and slightly fewer of those given are labelled (83.9% instead of 84.9%).

**Which party, versions 3.0 and 3.1.** Every contract was read by copies of the networks that had not been trained on it. These are the norms that were found and whose labels name a party. The settings were chosen on some of these contracts, so expect a little less.

| Exactly the labelled parties | 138 contracts, 3,800 norms | 124 more varied contracts, 2,930 norms |
| --- | --: | --: |
| Rules and network, with the list that the party rules find | 73% | 52% |
| Rules and network, with the list from a trained party reader (not published) | | 65% |
| Rules and network, with the labelled list of parties | 82% | 77% |

- The varied contracts are treaties, letters, consent orders, council terms and the like. The party rules often find nobody there, or the wrong bodies, so a better party reader helps most.
- On the 138 contracts the rules' words alone, matched to the labelled names, are right for 62%.
- With the list that the rules find, 90% are right on the 138 contracts where the text names the party, and 56% where it had to be worked out. For 14% every party given is wrong.
- Where the labels name nobody, the network nearly always names a party all the same.
- Counting norms that were missed as wrong, 38% of all labelled norms in the varied contracts are found with exactly the right parties, 48% with the trained party reader, and 29% with the rules alone.

**Norms, versions 3.0 and 3.1.** The same 124 varied contracts, 4,045 labelled norms, again read by copies that had not seen them:

| | Rules 1.9 | Model 3.1 with rules |
| --- | --: | --: |
| Labelled norms that were found | 57.3% | 73.4% |
| Found norms that are labelled | 78.3% | 84.7% |
| F1 | 0.662 | 0.787 |
| F1 with the right kind too | 0.609 | 0.730 |

By kind, the model finds and names correctly 70% of duties, 68% of permissions, 67% of prohibitions and 39% of exemptions. These contracts are harder than those below. On one fifth of the 138 contracts, training with these 124 took F1 with the right kind only from 0.788 to 0.796, and exemptions did not improve.

**Norms, version 2.0.** 35 short public contracts from several countries with 1,398 labelled norms. They were kept out of all training and tuning, and scored once with the final model:

| | Rules 1.7 | Model 1.7 with rules | Model 2.0 with rules |
| --- | --: | --: | --: |
| Labelled norms that were found | 67.5% | 80.0% | 81.0% |
| Found norms that are labelled | 82.9% | 82.2% | 85.1% |
| F1 | 0.744 | 0.811 | 0.830 |
| F1 with the right kind too | 0.701 | 0.762 | 0.785 |
| Same action words | 85.4% | 85.9% | 90.5% |
| Actor named, when the labels have one | 78.7% | 78.6% | 80.1% |
| Right actor, when one is named | 82.1% | 81.0% | 80.4% |
| Labelled conditions and exceptions found | 63.2% | 72.7% | 78.1% |
| Found conditions and exceptions that are labelled | 74.6% | 80.7% | 82.0% |

The older model had been trained on text that some of these contracts share, so its column is a little flattering. The new one had not.

"Same action words" means at least half in common. "You" and "we" count as a wrong actor here, because version 2.0 did not match them to a party.

By kind, version 2.0 finds and names correctly 80% of duties, 74% of permissions, 84% of prohibitions and 45% of exemptions.

On 138 other contracts, each read by a copy of the model that had not been trained on it, the result was the same: F1 0.764 for the rules and 0.838 with the model. The way of combining was chosen on these.

Older versions, on other contracts seen for the first time: version 1.4 with the older model found 82.2% of the norms in 42 short public contracts, and 79.5% of its finds were labelled (rules alone 69.2% and 79.1%). Version 1.3 found 89.0% in ten mostly commercial contracts, and 83.2% were labelled (77.3% and 81.8%).

[MODEL_CARD.md](MODEL_CARD.md) says what the model was trained on, and under which licences.

## Known gaps

- The rules miss a fifth to a third of norms, mostly in long sentences with unusual wording.
- With the model, about a fifth of norms and of conditions in short public contracts are still missed, a quarter of norms in unusual ones, and more than half of the exemptions.
- The rules leave the actor empty when the text names nobody ("payment shall be made monthly"). The model fills it in, and is wrong about a third of the time there.
- Norms that fall on several parties, but not on all, are the hardest for the model.
- English only.
- Counterparties and timing buried inside long objects are often missed.
- "It", "such party" and similar are resolved only when the same sentence or list makes it clear.
