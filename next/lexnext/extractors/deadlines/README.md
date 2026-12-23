# Deadlines

Finds the time in a contract written in English, ties each deadline to the event that starts it, and works out the date when enough is known. Rules only: no model, no dependencies, the same answer every time.

```python
import lexnext

text = "The Licensee shall cure the breach within ten (10) Business Days after receipt of notice."
(deadline,) = lexnext.extract(text, locale="en", kinds={"deadline"}).extractions
deadline.value.relation, deadline.value.limit  # ("after", "max")
deadline.value.offset  # DurationValue(count=Decimal("10"), unit="day", business=True)
deadline.value.event, deadline.value.role  # ("receipt", "cure")
(trigger,) = deadline.parts_of("trigger")
text[trigger.start : trigger.end]  # "receipt of notice"
```

## What it finds

| Kind | Example |
|---|---|
| `deadline` | "within 10 days after receipt", "on 30 days' notice", "no later than the Closing", "promptly after a breach" |
| `duration` | "thirty (30) days", "six to nine months", "1 year and 6 months" |
| `recurrence` | "each calendar quarter", "the first day of each month", "twice a year" |
| `date`, `date.effective` | "the 5th day of March, 2020", "15-Mar-2021" |
| `calendar.business_day` | the contract's definition of Business Day, matched to a holiday calendar |
| `calendar.roll` | "if it is not a Business Day, the next Business Day" |

`limit` is about the gap between the event and the deadline. "No later than 30 days **before** X" leaves at least 30 days, so it is `min`.

## Dates

```python
from datetime import date
from lexnext.extractors.deadlines.timeline import timeline

for entry in timeline(contract, {"receipt of the invoice": date(2026, 5, 1)}):
    print(entry.meaning, entry.due.date if entry.due else entry.missing)
```

- It uses the contract's own Business Day definition, its clause for days that are not Business Days, and its defined dates. You can pass a `calendar` or `roll` to replace them.
- A deadline can start from another one: "five days after the expiration of 60 days following the Effective Date".
- Every date comes with its `steps` and `assumptions`. When something is missing, the entry says what, and gives no date.
- Repeating deadlines need a `window` of dates.

Built-in calendars: `US-FEDERAL`, `US-FED`, `US-NYSE`, `US-NY`, `GB-ENG`, `GB-SCT`, `GB-NIR`, `EU-TARGET`, `CA-ON`, `DE` and `WEEKENDS`. `joint` combines them, and `from_dates` or `from_holidays_package` adds others. They are checked for 1995 to 2040, and a date outside those years carries a note.

**This is arithmetic, not legal advice.** Courts, statutes and the rest of the contract can change how time is counted.

## How good it is

440 passages from CUAD contracts. The labels were written by an AI and no person has checked them, so this is **agreement with AI labels, not accuracy**. F1, in percent:

| | Tuning half | Test half |
|---|---|---|
| Deadline with a length ("10 days after X"): found | 99.0 | **94.5** |
| ... with the right length, direction, limit and event | 96.0 | **89.8** |
| Deadline without a length ("promptly after X"): fully right | 94.7 | 74.1 (only 26 examples) |
| Dates | 98.9 | 96.7 |
| Repeating times | 94.0 | 96.9 |

The test half was measured twice, totals only: once before two independent reviews (88.3 for fully right) and once after their findings were fixed. The 95% interval for 89.8 is about 85 to 94. The event counts as right when it shares at least half its words with the label; with exactly the same words the figure is 85.0.

The due dates are checked by tests with dates worked out by hand, not measured on real contracts.

    python scripts/score_deadlines.py

## Known limits

- "Before June 15", "prior to X" and "upon X" without a length are not reported as deadlines.
- The later or earlier of several events is recognised, but no date is worked out for it.
- "Three months and 10 days" is one duration without a single count, so it gets no date.
- 03/04/2020 is read as the other dates in the document show, then by locale. Plain `en` is read as American, and the other reading is kept.
- Contract years and fiscal years are not turned into dates.
- Holidays of places without a built-in calendar are left out, and the result says so.
