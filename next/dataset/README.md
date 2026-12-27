# Linked contract dataset

130 US and UK contracts, labelled with who must do what, when, for how much, on what conditions, and what follows if they don't. The labels are linked, so a duty points at its party, deadline, amount and consequence.

**Every label here was made by AI. No person has checked any of them yet.** Each file says so in `labelled_by`. Treat scores against this set as agreement with AI labels, not as accuracy.

| | |
| --- | --- |
| Contracts | 83 US, 47 UK. 80 signed, 50 templates or standard terms. About 326,000 words |
| Records | 22,739, joined by 28,346 links |
| Norms (duties, bans, rights, exemptions) | 5,614 |
| Clauses, conditions, dates and durations | 6,672, 2,090 and 1,787 |
| Definitions, deadlines, references | 1,582, 1,505 and 1,633 |
| Parties, consequences, amounts | 528 (12,556 mentions), 384 and 944 |
| Split | 81 for development, 49 for testing |

## Use it

```bash
python -m next.dataset check                      # every quote and link is sound
python -m next.dataset check --split dev          # only the development contracts
python -m next.dataset finish --split dev --dry-run  # preview the rebuild without writing
python -m next.dataset review uk-c2c-extension-notice page.html   # check labels by hand
python -m next.dataset scoreboard dev.jsonl --split dev  # flat spans for development
```

Run these from the repository root with Python 3.12 or later. Nothing needs installing.

Omit `--split` from `scoreboard` to export both splits. It checks each selected label file against its text and writes one UTF-8 JSON object per line. If a check or a write fails, the previous export stays in place. Write amounts as plain numbers. Use a quoted decimal string to preserve all digits of a precise amount.

- `texts/<id>.txt` is the contract. `labels/<id>.json` is its labels. `GUIDE.md` defines every field.
- Positions count Unicode code points from 0, end excluded. Every span carries its exact words.
- `found_by` is `ab` if both labellers found a record, `a` or `b` if one did, and `settling` if it was added later.
- `disputed` gives the reason when the third check or the audit questioned a record.
- `mentions` and `uses` are found by matching words, not by reading.
- `compare.py` scores a program's output against these files, links included.

### Recover an interrupted batch

Run `python -m next.dataset check-draft next/dataset/passes/*.final.json` to check a batch of drafts. The checker uses the contract id before the first dot in each filename. It continues after a missing or malformed file, so one run can identify problems in several contracts. Correct invalid quotes against the numbered text, keep one copy of each JSON key and leave a blank amount's value out. Use `0` only for a printed zero.

Use `python -m next.dataset check-draft --impact /path/to/<id>.candidate.json` to compare a proposed draft with the current labels without copying anything into `passes/`. It lists changed fields by record id, new or removed records and changes to linked claims. It also flags approvals that would no longer match and disputes that would lose their record. Keep ids stable for a meaningful comparison. The command never writes files, applies a correction or counts as a review.

For a script or a batch labelling tool, add `--json`. This example writes the report to a local file. It can contain contract text, so keep it with the drafts.

```sh
python -m next.dataset check-draft --json --impact --suggest /path/to/*.candidate.json > checks.jsonl
```

Read one JSON object per line in input order, including after an error. The exit code is 1 if any file fails. A missing output line can mean the run was interrupted. The report uses schema `draft-check/1`.

- Check `ok` before using the result. `file` is the basename and `contract` is the id before the first dot. `stage` identifies a failure in `input`, `source`, `records` or `impact`. A successful check ends at `complete`. On an invalid draft, `counts` can be partial.
- Each entry in `quote_issues` gives an index into `problems` and a field path such as `["norms", 2, "action"]` for the third norm in the input. Both use zero-based indices. The contract boundary has path `["end"]`. With `--suggest`, `candidates` can contain a reference, its start and end and the surrounding text. Check `source_sha256` against the source before using these offsets. They count Unicode code points from zero, keep the original line endings and exclude the end position.
- Use `impact` only when `impact_status` is `complete`. The other states are `not_requested`, `skipped` for invalid inputs and `error` for a failed comparison. Check `edits`, `added`, `removed`, `linked`, `lost_checks` and `lost_disputes` before deciding whether to adopt a draft.

If a quote starts in a different unit, the checker lists up to four exact starts to inspect, nearest to the given unit first. For example, `8#2|` means the second occurrence in unit 8. Check the surrounding words with `python -m next.dataset show <id>` before changing a reference. Repeated words can appear in many clauses. The checker never moves a label for you.

For a repeated or mistyped phrase, run `python -m next.dataset check-draft --suggest /path/to/<id>.candidate.json`. Each excerpt gives a JSON reference, its exact source offsets and nearby text. If no exact match exists, the checker can show short phrases in the named unit with the same first and last words and at most one changed, added or omitted word. It skips approximate suggestions for `>>` references. Read each excerpt carefully, since a single word can change the meaning. The draft still fails until you correct it yourself.

Use `Before` and `After` to tell repeated occurrences apart. If you confirm a match, copy the entire double-quoted JSON value after `Inspect` into the named field of your candidate file. Keep all escapes intact, including `\u201c` for a curly quote on an ASCII terminal. Run `check-draft --impact` on the corrected candidate before editing the settled draft. The checker names invalid files that it skips and still compares each valid draft.

Run `python -m next.dataset finish --split dev --dry-run` to check the drafts, disputes and submitted reviews together. The preview lists each label file whose bytes would change. It creates no files. Once you have inspected the list, omit `--dry-run` to rebuild the selected labels. Without `--split` the command covers both splits. It validates review downloads before selecting contracts, since one download can include both splits.

The preview lists checks that would be lost and warns when a previously reviewed contract has no submissions. Recover missing downloads before rebuilding. A dispute must include its reason in `why`. The rebuild lists historical disputes whose ids are no longer in the final draft. Check for a typo or a deliberately removed record. The original check file stays intact. Restore a lost `passes/<id>.check.json` before removing existing disputes. To record that all disputes have been resolved, retain the check file and set its `disputed` field to `{}`. The AI rebuild cannot replace entirely human labels.

The preview names records that would disappear, including ones nobody has reviewed yet. Check these against the old draft. An empty final pass cannot clear a populated label file. If the contract id or source text has changed, the rebuild stops even when every quote still resolves. Restore the matching text, including its original line endings. For a deliberate new edition, keep the old checkout and its reviews together and label the new edition separately.

The rebuild checks the entire selected batch before the first write. Each file is replaced individually. If a write is interrupted, run the preview again to see which files remain, then rerun the rebuild. `check` reports a missing finished file even when the rest of the selection is complete.

## How the labels were made

1. Two AI models, Claude Opus 5.6 and Claude Sonnet 5.6, each labelled every contract from the same guide without seeing the other's work. Their drafts are in `passes/`.
2. Claude Opus 5.6 settled every difference against the text and reread each contract. The guide gained a section of rulings before this step.
3. A fresh Claude Sonnet 5.6 then checked every label except the clauses, as described below.
4. Code checked that every quote is in the text and every link leads somewhere.

How far the two agreed before settling. Two records match if they share at least half their joined length. Clauses match on where they start, and parties on a shared name.

| Layer | F1 | Link | F1 |
| --- | --: | --- | --: |
| Clauses | 99.1 | Norm to who must act | 89.1 |
| Dates and durations | 98.4 | Norm to who it is owed to | 83.8 |
| Definitions | 95.4 | Norm to condition | 82.0 |
| Parties | 91.7 | Norm to deadline | 80.8 |
| Norms | 91.3 | Norm to amount | 61.6 |
| References | 90.8 | Consequence to duty | 58.8 |
| Amounts | 90.3 | Consequence to what follows | 65.4 |
| Conditions | 89.4 | | |
| Deadlines | 89.2 | | |
| Consequences | 65.4 | | |

Both models come from one company, so they can share the same mistakes. Expect two lawyers to agree less often. Consequences are the weakest layer, and which amount belongs to which duty is the weakest of the main links.

### The third check

The checkers saw each contract and its labels, but not who had made them or where the first two had differed. Before they started, 1,149 labels were swapped for deliberate mistakes, such as the wrong party or the wrong number. They caught 1,127 of them, but most were clear-cut. The mistakes they found in other labels were fixed, or the label was kept and marked `disputed` with the reason. The swapped labels did not get this check. `passes/<id>.check.json` lists them.

### The audit of the development half

Fresh readers then answered every norm, condition, deadline and amount in the development contracts without seeing the labels. Judges chose between the two answers without knowing which was ours, and a third reader confirmed each change.

- 224 corrections came out of it, in 56 contracts. Some only bring older labels in line with later rulings in the guide.
- Where the judges split, the label is marked `disputed`. In all, 210 labels are.
- It caught 98% of random planted mistakes, but only 75% of realistic ones (answers a first labeller gave and settling overruled). So some mistakes remain.
- **The test contracts did not get this audit.** Expect slightly more mistakes there.

### Against people's labels

The one outside check is CUAD, whose labels were made by people under lawyers' supervision. For the 51 contracts taken from it, `python -m next.dataset cuad` counts how many of CUAD's answers our labels touch, for example 237 of 244 party names. This shows little was missed. It doesn't show that links are right.

## Have a person check it

**In a few minutes:** `python -m next.dataset quick page.html` makes a page for a phone. It shows 20 of the most doubtful labels, then 20 picked at random, each in plain words beside the contract's text. Only the random ones say how good the rest of the set is, and 20 gives a rough idea at best. Add `--first next/dataset/quick.txt` to start with labels whose answer settles many others like them. Save the downloaded `quick.<name>.<page>.json` in `reviews/` and run `finish`.

To keep the test contracts out of a review, use `--split dev`. The following command shows only the named development questions. Leave out `--random 0` to include a random sample from the same split.

```bash
python -m next.dataset quick page.html --split dev --first next/dataset/quick.txt --random 0
```

**To review outstanding disputes**, run `python -m next.dataset quick disputes.html --split dev --disputed`. This groups unchecked disputes by contract in the order they appear in the text. The reason for a dispute is hidden until you expand it. Add `--random 20` for a separate sample of 20 other unchecked labels. The disputes are a targeted selection and cannot tell you the error rate of the whole dataset.

Add `--context` to include **Read full contract** on each card. It opens the entire text at the same highlighted words. This puts a copy of each selected contract in the HTML file. Without this option the page contains only excerpts.

**A whole contract:** `review` makes a page that works offline. The reviewer marks each record right or wrong, notes anything missing, and downloads their answers. Put that file in `reviews/` and run `finish`.

Use UTF-8 for the question list and a separate HTML file for each batch. Both commands write UTF-8 even on machines with another default encoding. They replace the previous page only after the new one is complete. Keep a copy of the original page if anyone has started answering it.

Both pages try to save progress in the current browser. When resuming on a shared device, check the name before continuing. Choose **Start a new review** to clear that page's saved answers after exporting any work you want to keep. If the browser blocks storage, export before closing the page.

Newly generated pages keep a separate draft for each edition. To recover earlier work, reopen the original HTML page in the same browser and location. If the current edition has no saved draft, a whole-contract page can read a matching draft from an older version of the tool. For drafts without an edition identifier it checks individual answers and requires a fresh read-through confirmation. Saving or starting over on the new page leaves the older tool's copy untouched.

Open the page on its own to download your answers. If it is embedded in another site, use **Copy answers** or **Copy my answers**. If automatic copying is blocked, copy the selected text yourself. Save it as plain UTF-8 text with the displayed JSON filename. Keep it on your device to resume later or put it in `reviews/` for `finish`.

Use one tab for each review. If another tab has changed the saved answers, the next save in this tab stops with a warning. Export both copies before closing either tab. Keep the copies separate until the reviewer has resolved any differences.

To switch devices, take the original HTML page and your latest JSON download with you. Open the blank page, select **Resume** or **Resume from file** and choose the JSON. Quick checks continue at the next unanswered card. A file for a different edition leaves the page unchanged. Older downloads without a page revision can still go to `finish` for checks against individual labels.

Quick downloads include a short page identifier so that different batches have distinct file names. Keep the `quick.` prefix. If downloads overlap, the tally counts each person once per version of a label. Conflicting answers count as unsure. If a person also saw the label in a targeted check, their answer goes in the targeted group.

When the contract or question changes, old answers may no longer apply. Export your answers from the original page before replacing it. On the whole-contract page, select a label to highlight its wording in the contract. Changing the layer clears the selection.

A contract becomes `ai+human` only when named people have marked every record right and one of them has confirmed reading it all with nothing missed. If a record changes afterwards, it needs checking again. `OPEN_QUESTIONS.md` lists the labels most worth a lawyer's time.

Keep all current submissions in `reviews/`. Each run of `finish` rebuilds checks from these files. A wrong or unsure answer leaves the record open even if someone else approved it. A change to a linked claim can reopen related records. After changing the set of labels, ask a reader to confirm again that nothing is missing.

Use `finish --dry-run` to see the file name and record ids for any outdated answers. Matching answers in the same download still count. A confirmation that nothing is missing applies to the edition that was read. A missed item's quoted words must match its offsets when supplied. Restore the original download if a file is empty, combines both kinds of review or points to different words. A missing reviews directory stops a rebuild that would lose existing reviews.

**If a download goes missing**, the preview reports disappeared reviewers and drops in the number of people who checked an unchanged contested claim or addressed an open report of a missing label. A rebuild stops before writing the batch. Restore the files and preview again. To confirm an intentional withdrawal, add `--allow-missing-reviews <id>` for each affected contract. This applies only to the named contracts in the selected split.

Revising a vote in a replacement download or correcting a linked claim with the original submissions present needs no override. The review summary keeps a fingerprint and a distinct reader count only for open objections. It does not preserve individual votes or comments. Older summaries can flag a missing reviewer but cannot identify a lost batch from someone who still has another submission.

For old downloads without a `record_set` fingerprint, a confirmation that nothing is missing counts only if the download includes an answer for every current record. A partial download still contributes each matching answer.

To correct a label, edit `passes/<id>.final.json`, preview the changes with `finish --dry-run` and run `finish`.

## Sources and terms

| Source | Contracts | Terms |
| --- | --: | --- |
| UK government bodies, on GOV.UK, legislation.gov.uk and their own sites | 47 | [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) |
| US federal government, including the Department of Justice, the Code of Federal Regulations and agency forms | 32 | Public domain as US government works, unless marked otherwise |
| [CUAD v1](https://zenodo.org/records/4595826), The Atticus Project | 51 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

`sources.toml` gives the page, file, licence and date for each contract. See `LICENCES.md` for what to credit.

Two sources were left out. Attachments on Contracts Finder can hold suppliers' own text. The Lambert toolkit agreements may only be reused for collaborative research.

Private people's emails, phone numbers, bank details and addresses that could be homes are covered with X's. Published office lines are not. The covered text keeps its length, so positions match the source. `mask` in `sources.toml` lists where.

## Limits

- It leans towards government contracts and US filings from before 2021. The longest contract is about 37,000 characters, so big commercial agreements are missing.
- The guide grew with each batch. The first batches were labelled under older versions, so small differences in style remain. Each `passes/<id>.check.json` gives the version.
- Templates have blanks, so some parties, dates and sums have no value.
- PDF and web pages were cleaned: page headers, footers and link text were removed and broken lines joined. CUAD text is unchanged apart from the covered details.
- The texts are public, so a language model may have seen them in training.
- Names of officials and signatories stay as published.
