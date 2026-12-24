# Clause types model

An optional neural network that says what each clause of a contract is about. It works together with the word model in the package. The weights are not in this repository or in the package.

- **Base model:** [Ettin encoder, 68M](https://huggingface.co/jhu-clsp/ettin-encoder-68m), MIT.
- **Shape:** the encoder reads each clause once. The average of its output over the clause, and over each sentence, goes through a small network with one score for each of the 120 types. The final score is 60% network and 40% word model. The word model also gives the evidence.
- **Files:** `encoder.onnx`, `types.onnx`, `tokenizer.json` and `model.json`, 76 MB together. The encoder is rounded to 7 bits, so that it works on older processors too.

## Training

1. 29,315 clauses from agreements filed with the SEC, labelled by the headings their drafters gave them, with a few paragraphs of public domain books as examples of no clause.
2. Then three passes over these together:
   - 16,243 clauses labelled by AI readers from a written guide, 11,438 from US filings and 4,805 from 71 UK public contracts. Of these, 7,257 were chosen mostly for types that are rare or were found badly
   - 3,548 passages that lawyers marked in the development half of CUAD. Only the types they judged count

No person has checked the AI labels. `SOURCES.md` lists the sources and their licences. All are open: CC BY 4.0, the Open Government Licence v3.0 and MIT. The training clauses are not published.

## Figures

**800 fresh clauses, scored once with the finished model.** 400 come from 181 US agreements and 400 from 34 UK public contracts. None was used for training or tuning. Two AI readers labelled each one without seeing any model's answers, and agree on a main type for 96%. So the figures are agreement with AI readers, not accuracy. The word model read the same clauses.

| | Labels | Right | Main types found | Word model: labels | Word model: right | Word model: found |
|---|--:|--:|--:|--:|--:|--:|
| Any confidence | 802 | 77.9% | 76.0% | 747 | 73.1% | 68.1% |
| 0.7 or more | 559 | 88.4% | 65.0% | 471 | 87.5% | 55.3% |
| 0.9 or more | 385 | 94.5% | 52.4% | 276 | 93.8% | 39.1% |
| US contracts, any confidence | 511 | 76.9% | 79.8% | 455 | 76.5% | 73.1% |
| US contracts, 0.7 or more | 361 | 87.0% | 69.8% | 297 | 87.2% | 60.4% |
| UK contracts, any confidence | 291 | 79.7% | 70.9% | 292 | 67.8% | 61.1% |
| UK contracts, 0.7 or more | 198 | 90.9% | 58.5% | 174 | 87.9% | 48.3% |

The table is against the first reader. Against the second, no figure for all 800 differs by more than 1.1 points. Drawing the contracts again at random 2,000 times, the network adds 5 to 11 points to the main types found, and 2 to 8 points to the labels that are right (95% intervals). Confidence is off by 4 points on average (expected calibration error 0.040).

These clauses were drawn at random, so rare types hardly occur in them. For those, see the next test.

**Passages marked by lawyers in CUAD's test half.** 86% lie in a clause with the matching label, against 79% for the word model. This says nothing about wrong labels.

| Type | Word model | With the network |
|---|--:|--:|
| Exclusivity | 55% | 80% |
| Non-disparagement | 36% | 67% |
| First refusal | 45% | 71% |
| Change of control | 50% | 70% |
| Third-party beneficiaries | 62% | 75% |
| Non-compete | 64% | 73% |
| Intellectual property ownership | 84% | 92% |
| Services after termination | 65% | 71% |
| Non-solicitation | 78% | 84% |
| Audit rights | 90% | 95% |
| Warranty duration | 72% | 77% |
| Cap on liability | 86% | 90% |
| License grant | 95% | 98% |
| Assignment | 87% | 90% |
| Insurance | 93% | 95% |
| Renewal term | 98% | 99% |
| Governing law | 97% | 97% |
| Termination for convenience | 96% | 95% |

CUAD's "covenant not to sue" matches our `release` in only 9% of cases with either, because it is mostly about not contesting intellectual property.

These contracts were never used for training, but earlier versions were measured on them several times, and the results decided which types got more labels. So these figures flatter the model somewhat.

**Before the test**, networks that had not seen the contract were scored on 1,812 clauses. Those scores set the thresholds and the confidence. Together with the word model, 77% of all types were found and 81% of the labels were right, against 68% and 78% for the word model alone.

**Text that is no contract.** Of 2,000 paragraphs from public domain books, 3.6% got a type and 1.4% got one with a confidence of 0.7 or more (word model: 4.1% and 0.9%). Some of these books were in the training of both.

**Rounding to 7 bits.** On 400 tuning clauses, 96% of the labels are the same as with full precision.

## Speed

About 20,000 characters a second on four processor cores without a graphics card, so a contract of 30 pages takes about 5 seconds. The word model alone is more than 50 times faster.

## Limits

- English only.
- Mostly US filings and UK public contracts. UK private contracts were not tested.
- It learned from AI labels, so it repeats their mistakes.
- The confidence of labels that rest on one sentence comes from 73 examples, so it is rough. The values for clauses with only a heading and for lines of a form were taken over from the word model.
