// SPDX-License-Identifier: MIT
// Run from next/ with node --test dataset/tests/resume.test.js.
"use strict";
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const { runInNewContext } = require("node:vm");
const script = readFileSync(join(__dirname, "../resume.js"), "utf8");

function page(localStorage, revision = "example") {
  const controls = {};
  const $ = id => controls[id] ??= { hidden: true };
  const view = { $, localStorage, TextDecoder, revision };
  runInNewContext(script, view);
  return view;
}

function memory() {
  return {
    getItem(key) { return this[key] ?? null; },
    setItem(key, value) { this[key] = value; }
  };
}

test("one tab cannot silently replace a correction another has already saved", () => {
  const storage = memory();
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

test("an earlier whole-contract key is a read-only fallback for its own edition", () => {
  const storage = memory();
  const raw = JSON.stringify({ revision: "original", note: "Original correction" });
  storage.setItem("contract", raw);
  const open = version => page(storage, version).browserReview("contract:" + version, "contract");
  assert.equal(open("original").saved.note, "Original correction");
  const changed = open("changed");
  assert.equal(changed.saved, undefined);
  changed.keep({ revision: "changed", name: "Another reviewer" });
  assert.equal(open("original").saved.note, "Original correction");
  open("original").keep({ revision: "original", note: "Updated" });
  assert.equal(open("changed").saved.name, "Another reviewer");
  assert.equal(open("original").saved.note, "Updated");
  open("original").keep({ revision: "original", answers: {} });
  assert.equal(open("original").saved.note, undefined, "reset must take priority over old data");
  assert.equal(storage.getItem("contract"), raw);
});

test("an older tab changing the fallback stops the imported tab from saving", () => {
  const storage = memory();
  storage.setItem("legacy", JSON.stringify({ note: "Before revision identifiers" }));
  const tab = page(storage);
  const imported = tab.browserReview("current", "legacy");
  assert.equal(imported.saved.note, "Before revision identifiers");
  storage.setItem("legacy", JSON.stringify({ note: "Newer correction" }));
  imported.keep({ note: "Overlapping correction" });
  assert.match(tab.$("warning").textContent, /Another tab/);
  assert.equal(storage.getItem("current"), null);
  assert.equal(JSON.parse(storage.getItem("legacy")).note, "Newer correction");
});

test("an unreadable earlier key does not prevent saving in a separate edition", () => {
  const storage = memory();
  storage.setItem("legacy", "{");
  const tab = page(storage);
  const current = tab.browserReview("current", "legacy");
  assert.equal(current.saved, undefined);
  assert.equal(tab.$("warning").hidden, false);
  current.keep({ note: "New correction" });
  assert.equal(JSON.parse(storage.getItem("current")).note, "New correction");
  assert.equal(storage.getItem("legacy"), "{");
});

test("a full browser still keeps the older draft and warns to export", () => {
  const storage = memory();
  const raw = JSON.stringify({ revision: "example", note: "Keep me" });
  storage.setItem("legacy", raw);
  const tab = page(storage);
  const current = tab.browserReview("current", "legacy");
  storage.setItem = () => { throw Error("quota"); };
  current.keep({ note: "Unsaved edit" });
  assert.equal(storage.getItem("legacy"), raw);
  assert.equal(storage.getItem("current"), null);
  assert.match(tab.$("warning").textContent, /Export your answers/);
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
