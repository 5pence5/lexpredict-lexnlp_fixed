// SPDX-License-Identifier: MIT
// Run from next/ with node --test dataset/tests/resume.test.js.
"use strict";
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const { runInNewContext } = require("node:vm");
const script = readFileSync(join(__dirname, "../resume.js"), "utf8");

function page(localStorage) {
  const controls = {};
  const $ = id => controls[id] ??= { hidden: true };
  const view = { $, localStorage, TextDecoder, revision: "example" };
  runInNewContext(script, view);
  return view;
}

test("one tab cannot silently replace a correction another has already saved", () => {
  const storage = {
    getItem(key) { return this[key] ?? null; },
    setItem(key, value) { this[key] = value; }
  };
  const first = page(storage).browserReview("page");
  const second = page(storage);
  const old = second.browserReview("page");
  first.keep({ right: false });
  first.keep({ right: false, note: "Keep this" });
  old.keep({ right: true });
  old.keep({});
  assert.match(second.$("warning").textContent, /Another tab/);
  assert.equal(second.$("warning").hidden, false);
  assert.equal(page(storage).browserReview("page").saved.note, "Keep this");
});

test("blocked storage leaves the review usable and warns before closing", () => {
  const view = page({ getItem() { throw Error("unavailable"); } });
  const review = view.browserReview("page");
  review.keep({ right: false });
  assert.equal(view.$("warning").hidden, false);
});

test("reject a broken download without replacing live answers, then accept a clean one", async () => {
  const view = page();
  const doc = {
    revision: "example", by: "Zoë", on: "2026-01-10",
    quick: [{ right: false, note: 'Review: "£20" or €10? 😀' }]
  };
  const text = JSON.stringify(doc);
  const invalidBytes = Buffer.from(text);
  invalidBytes[invalidBytes.indexOf("Zo")] = 255;
  const file = view.$("file");
  let restored;
  view.offerResume(() => !restored, data => data, data => { restored = data; });
  async function load(content) {
    file.files = [{ arrayBuffer: () => Buffer.from(content) }];
    await file.onchange();
  }
  for (const damaged of [
    invalidBytes,
    text.replace("Zoë", "\\ud800"),
    text.replace('"right":false', '"right":true,"ri\\u0067ht":false'),
    JSON.stringify({ ...doc, answers: [] }),
    JSON.stringify({ ...doc, revision: "different" })
  ]) {
    await load(damaged);
    assert.equal(restored, undefined);
    assert.equal(view.$("load-error").hidden, false);
  }
  await load("\ufeff" + text);
  assert.equal(JSON.stringify(restored), text);
  assert.equal(view.$("load-error").hidden, true);
  await load(JSON.stringify({ ...doc, by: "Another" }));
  assert.equal(restored.by, doc.by);
});
