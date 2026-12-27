// SPDX-License-Identifier: MIT
// Optional, with Playwright installed: node dataset/tests/browser_check.js
// Set PYTHON and CHROMIUM to use specific executables.
"use strict";
const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const { join } = require("node:path");
const { chromium } = require("playwright");

function python(code, input) {
  return execFileSync(process.env.PYTHON || "python", ["-X", "utf8", "-c", code], {
    cwd: join(__dirname, "../.."), encoding: "utf8", input
  });
}
const pages = JSON.parse(python(`
import json
from dataset import records, review, quick
text = "The Buyer shall pay the fee."
norm = dict(id="n1", type="obligation", trigger="1|shall", action="1|pay the fee")
layers, errors = records.build({"norms": [norm]}, text)
assert not errors, errors
data = dict(layers, id="demo", title="Demo", sha256=records.digest(text), review=None, labelled_by="ai")
print(json.dumps({"whole": review.page(data, text), "quick": quick.page({"demo": (data, text)})}))
`));

async function copyAndResume(page, html, quick) {
  // An embedded preview can run scripts but have no storage, clipboard or downloads.
  const src = html.replaceAll("&", "&amp;").replaceAll('"', "&quot;");
  const open = () => page.setContent('<iframe sandbox="allow-scripts" srcdoc="' + src + '"></iframe>');
  const field = selector => page.frameLocator("iframe").locator(selector);
  const note = field(quick ? "#note" : ".wrong-note");
  await open();
  await field("#warning").waitFor();
  await field(quick ? "#no" : ".no").click();
  await note.fill("Check £25 🔵");
  if (quick) await field("#stop").click();
  await field("#name").fill("Reader");
  assert.ok(await field("#save").isHidden());
  await field("#copy").click();
  const text = await field("#out").evaluate(el => el.value.slice(el.selectionStart, el.selectionEnd));
  assert.equal(JSON.parse(text)[quick ? "quick" : "answers"][0].note, "Check £25 🔵");
  const name = (await field("#told").textContent()).split(" ").at(-1);
  assert.match(name, quick ? /^quick\.reader\.[a-f0-9]{10}\.json$/ : /^demo\.reader\.json$/);
  if (!quick) {
    await note.fill("Changed");
    assert.ok(await field("#out").isHidden(), "the displayed copy is now stale");
  }
  await open();
  await field("#file").setInputFiles({ name, mimeType: "application/json", buffer: Buffer.from(text) });
  await field("#resume").waitFor();
  if (quick) await field("#back").click();
  assert.equal(await note.inputValue(), "Check £25 🔵");
  return [name, text];
}

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM });
  try {
    const page = await browser.newPage({ offline: true, acceptDownloads: false });
    page.setDefaultTimeout(5000);
    const errors = [], copies = [];
    page.on("pageerror", error => errors.push(error.message));
    page.on("request", request => errors.push(request.url()));
    for (const [kind, html] of Object.entries(pages)) {
      copies.push(await copyAndResume(page, html, kind === "quick"));
    }
    assert.deepEqual(errors, []);
    python(`
import json, sys, tempfile
from pathlib import Path
from dataset import store
with tempfile.TemporaryDirectory() as path:
    store.REVIEWS = Path(path)
    for name, text in json.load(sys.stdin):
        (store.REVIEWS / name).write_text(text, encoding="utf-8")
    groups, pages = store.submissions()
    assert len(pages) == 1 and len(groups["demo"]) == 2
    assert all(r["by"] == "Reader" and r["answers"][0]["right"] is False for r in groups["demo"])
`, JSON.stringify(copies));
    console.log("Copied, resumed and imported both embedded reviews offline.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
