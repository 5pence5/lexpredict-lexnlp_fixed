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
pages = {"whole": review.page(data, text), "quick": quick.page({"demo": (data, text)})}
data["norms"][0]["type"] = "right"
print(json.dumps(dict(pages, changed=review.page(data, text))))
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

async function checkEditions(browser) {
  const context = await browser.newContext({ offline: true });
  context.setDefaultTimeout(5000);
  const url = "http://127.0.0.1/review.html", errors = [];
  let html;
  await context.route("**/*", route => {
    if (route.request().url() !== url) {
      errors.push(route.request().url());
      return route.abort();
    }
    return route.fulfill({ body: html, contentType: "text/html; charset=utf-8" });
  });
  context.on("page", page => page.on("pageerror", error => errors.push(error.message)));
  async function open(content) {
    html = content;
    const page = await context.newPage();
    await page.goto(url);
    await page.locator(".no").waitFor();
    return page;
  }
  const original = await open(pages.whole);
  await original.click(".no");
  await original.fill(".wrong-note", "Original £25");
  const revised = await open(pages.changed);
  assert.ok(await revised.locator(".wrong-note").isHidden());
  await revised.fill("#name", "Reader");
  const other = await open(pages.whole);
  assert.equal(await other.inputValue(".wrong-note"), "Original £25");
  await revised.click(".no");
  await revised.fill(".wrong-note", "Different €30");
  await original.fill(".wrong-note", "Updated £26");
  await other.fill(".wrong-note", "Stale input");
  assert.match(await other.textContent("#warning"), /Another tab/);
  const firstAgain = await open(pages.whole), nextAgain = await open(pages.changed);
  assert.equal(await firstAgain.inputValue(".wrong-note"), "Updated £26");
  assert.equal(await nextAgain.inputValue(".wrong-note"), "Different €30");
  assert.deepEqual(errors, []);
  await context.close();
}

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM });
  try {
    const page = await browser.newPage({ offline: true, acceptDownloads: false });
    page.setDefaultTimeout(5000);
    const errors = [], copies = [];
    page.on("pageerror", error => errors.push(error.message));
    page.on("request", request => errors.push(request.url()));
    for (const kind of ["whole", "quick"]) {
      copies.push(await copyAndResume(page, pages[kind], kind === "quick"));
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
    await checkEditions(browser);
    console.log("Copied, resumed and imported both embedded reviews offline. Verified separate editions and tab conflicts.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
