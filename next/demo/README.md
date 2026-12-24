# Contract explorer

Open a contract and see its parties, duties, deadlines, money, defined terms and
drafting problems marked in the text. Select any of them to see the exact words
it came from, how confident the extractor is, and everything it links to.

    python explorer.py

That opens the explorer in your browser with three public contracts. It needs
Python 3.13 and nothing else, works offline, and listens only on your computer.

**The three contracts open with sample facts that Claude, an AI model, wrote by
reading them.** They are not extractor output and no lawyer has checked them. "Real
output" switches to what the 3.0 extractors really found, mistakes included, and
the Checks view lists the differences. So far that covers parties,
duties, money, deadlines, defined terms, references, clause types and drafting problems.

The explorer reads the 3.0 core's `extraction/1` format, so
real results open the same way:

| To | Run |
| --- | --- |
| Open a result you already have | `python explorer.py --text contract.txt --result result.json` |
| Run the 3.0 core on a contract | `python explorer.py --live --text contract.docx` |
| Use another extractor | `python explorer.py --engine package.module:function` |
| Make one page to send or open on a phone | `python explorer.py --build explorer.html` |

With `--live` you can open Word (.docx) and PDF files as well as text. The program on
your computer reads them, works out Word's automatic clause numbers, and says when a
file has tracked changes, comments or pages it could not read. Facts from a PDF show
their page.

A dotted red line marks words of a scan that were hard to read, and a fact that rests on
one says so. A PDF is read in a process of its own that stops after half an hour.

PDF files need `python -m pip install pypdfium2`. Scanned pages also need
`numpy opencv-python-headless onnxruntime "rapidocr>=3.9"`, and take a few seconds each.
 The Changes view also compares a contract with a newer version of it
that you choose. Both stay on your computer.

"Open yours" in the page does the first of these without the command line. Files
are read in the browser and stay on your computer.

## What it does

- **Text:** the whole contract, with a strip showing where the facts are. A fact
  under 75% confidence gets a question mark.
- **Duties:** who must, must not or may do what for whom, in contract order.
- **Dates:** set when an event happens and see what falls due. With `--live` the
  3.0 core works out the dates, with public holidays, and "Doubtful" says why a date
  may be wrong. In a page without it, dates from events are a simple count that skips
  weekends but not holidays.
- **Facts:** search everything, by kind and confidence.
- **Checks:** first "Worth a look", the core's contract review: one-sided terms, contradictions,
  gaps and dates that are easy to miss, each with the words it rests on. Select a quote to
  see it marked in the text. What it is less sure of is folded away below. The sample facts have no
  review, so choose "Real output" or run with `--live`. Then undefined terms, wrong cross-references and other drafting problems.
- **Changes:** what differs between two versions, with the words before and after.
  What matters most comes first, or what is worse for the party you pick.
  "Check this" marks wording that no rule could explain. The hosting agreement has
  an example, whose newer version holds changes that Claude made for the demo.

A fact is shown only if its quote matches the text at its position. Any other is
left out and counted on screen. Kinds and links the explorer does not know still
appear, under "Other facts" and by their own name.

## Files

- `explorer.py`: builds the page and runs the local server. `reading.py` opens Word and PDF files, and `dates.py` gets due dates from the core and `worth.py` its review.
- `web/`: the page. `core.js` holds the logic and `app.js` the screen.
- `samples/`: the contracts and their sample facts. See `samples/README.md`.
- `build_samples.py`: turns the sample facts into results.
- `record_live.py`: runs the real extractors and the comparison on the samples and keeps what they return.
- `SOURCES.md`: where the contracts come from.

## Tests

    python -m pytest tests
    node --test tests/core.test.js
    python explorer.py --build out.html && node tests/browser_check.js out.html   # needs Playwright
