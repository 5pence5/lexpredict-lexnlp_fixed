# Contract passages model

An optional network that marks the words answering CUAD's 41 questions. The weights are not in this repository or in the package.

- **Base model:** [Ettin encoder, 32M](https://huggingface.co/jhu-clsp/ettin-encoder-32m), MIT.
- **Shape:** the encoder reads windows of 2,048 tokens that overlap by a quarter. One linear layer gives each token a score for each question.
- **Files:** `encoder.onnx`, `marks.onnx`, `tokenizer.json` and `model.json`, 37 MB together, rounded to 7 bits.
- **Made with:** `tools/passages/train.py` and `pack.py`. The training itself ran with a faster version of the same attention on a processor.

## Training

Version 1.0.0, 24 December 2026: six rounds over 363 of the 408 contracts in CUAD's official training file, with the answers that people marked. Nothing else was used. The other 45 contracts chose the limit of 0.6 and how marked words are joined.

**Never score it on CUAD contracts from the official training file.** Some other splits of CUAD, such as the one of this project's scoreboard, put some of those in their test part.

## Figures

CUAD's official test: 102 contracts, 2,643 answers marked by people. Matching is that of CUAD's own `evaluate.py`.

| | Found | Right | F1 |
|---|--:|--:|--:|
| 45 practice contracts, at 0.6 | 59% | 81% | 68.6 |
| Official test, at 0.6 | 60% | 80% | 68.6 |
| Official test, parties matched like all others | 51% | 73% | 60.3 |

Over all limits, the area under precision and recall (AUPR) on the official test is 62.2. This extractor drops passages with very low scores, so it never reaches 80% recall, and CUAD's "precision at 80% recall" is 0.

Read these with care:

- This project had read contracts of CUAD's test before, for other work. The network never learned from them, and nothing was chosen on them.
- The test had been scored once before, with a pair of networks: this one and one of 150M, read twice, reached an AUPR of 68.1 and a precision of 27% at 80% recall. The best published figures found are 52.3 and 45.5 ([PeerDA](https://arxiv.org/abs/2210.08855), Table 5). Part of the difference in AUPR comes from how answers are ranked: on 20 test contracts, the CUAD authors' RoBERTa-base went from 37.6 to 51.7 when its answers were ranked by how far they beat "no answer". The pair had 65.8 there. So do not read these figures as a clean win. At high recall the published model is clearly better.
- 3 of the 102 test contracts share more than half of their wording with a training contract.

| Question | Kind | Answers | Found | Right |
|---|---|--:|--:|--:|
| Affiliate License-Licensee | `passage.affiliate_license_licensee` | 27 | 33% | 100% |
| Affiliate License-Licensor | `passage.affiliate_license_licensor` | 20 | 0% |  |
| Agreement Date | `passage.agreement_date` | 93 | 86% | 82% |
| Anti-Assignment | `passage.anti_assignment` | 137 | 69% | 85% |
| Audit Rights | `passage.audit_rights` | 105 | 59% | 86% |
| Cap On Liability | `passage.cap_on_liability` | 118 | 64% | 87% |
| Change Of Control | `passage.change_of_control` | 62 | 15% | 53% |
| Competitive Restriction Exception | `passage.competitive_restriction_exception` | 27 | 7% | 50% |
| Covenant Not To Sue | `passage.covenant_not_to_sue` | 44 | 45% | 95% |
| Document Name | `passage.document_name` | 102 | 83% | 83% |
| Effective Date | `passage.effective_date` | 84 | 64% | 47% |
| Exclusivity | `passage.exclusivity` | 78 | 45% | 69% |
| Expiration Date | `passage.expiration_date` | 83 | 83% | 83% |
| Governing Law | `passage.governing_law` | 90 | 92% | 90% |
| Insurance | `passage.insurance` | 117 | 38% | 75% |
| Ip Ownership Assignment | `passage.ip_ownership_assignment` | 61 | 43% | 74% |
| Irrevocable Or Perpetual License | `passage.irrevocable_or_perpetual_license` | 23 | 91% | 100% |
| Joint Ip Ownership | `passage.joint_ip_ownership` | 14 | 50% | 78% |
| License Grant | `passage.license_grant` | 135 | 64% | 77% |
| Liquidated Damages | `passage.liquidated_damages` | 23 | 39% | 75% |
| Minimum Commitment | `passage.minimum_commitment` | 88 | 38% | 72% |
| Most Favored Nation | `passage.most_favored_nation` | 3 | 33% | 100% |
| No-Solicit Of Customers | `passage.no_solicit_of_customers` | 15 | 0% |  |
| No-Solicit Of Employees | `passage.no_solicit_of_employees` | 18 | 67% | 100% |
| Non-Compete | `passage.non_compete` | 59 | 61% | 68% |
| Non-Disparagement | `passage.non_disparagement` | 12 | 8% | 100% |
| Non-Transferable License | `passage.non_transferable_license` | 43 | 56% | 77% |
| Notice Period To Terminate Renewal | `passage.notice_period_to_terminate_renewal` | 18 | 67% | 63% |
| Parties | `passage.parties` | 543 | 79% | 91% |
| Post-Termination Services | `passage.post_termination_services` | 82 | 28% | 61% |
| Price Restrictions | `passage.price_restrictions` | 0 |  |  |
| Renewal Term | `passage.renewal_term` | 31 | 71% | 73% |
| Revenue/Profit Sharing | `passage.revenue_profit_sharing` | 87 | 52% | 71% |
| Rofr/Rofo/Rofn | `passage.rofr_rofo_rofn` | 68 | 35% | 69% |
| Source Code Escrow | `passage.source_code_escrow` | 5 | 0% |  |
| Termination For Convenience | `passage.termination_for_convenience` | 41 | 66% | 82% |
| Third Party Beneficiary | `passage.third_party_beneficiary` | 11 | 27% | 50% |
| Uncapped Liability | `passage.uncapped_liability` | 16 | 56% | 41% |
| Unlimited/All-You-Can-Eat-License | `passage.unlimited_all_you_can_eat_license` | 6 | 33% | 100% |
| Volume Restriction | `passage.volume_restriction` | 35 | 23% | 50% |
| Warranty Duration | `passage.warranty_duration` | 19 | 42% | 100% |
