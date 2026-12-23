"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const X = require("../web/core.js");

const fact = (kind, start, text, extra = {}) => ({ id: kind + start, kind, start, end: start + [...text].length, text, value: null, attributes: {}, ...extra });
const wrap = (extractions, relations = []) => ({ schema: "extraction/1", offset_unit: "codepoint", extractions, relations });
const iso = (d) => X.isoDay(d);
const days = (count, more = {}) => ({ type: "duration", count: String(count), unit: "day", business: false, ...more });

test("positions after an emoji still land on the right words", () => {
  const doc = X.load("😀 Pay $5 now", wrap([fact("money", 6, "$5")]));
  assert.equal(doc.facts.length, 1);
  assert.equal(doc.text.slice(doc.facts[0].from, doc.facts[0].to), "$5");
});

test("a fact whose quote does not match is refused, and so are its links", () => {
  const doc = X.load("Pay $5 now", wrap([fact("money", 5, "$5"), fact("date", 7, "now")], [{ kind: "x", source_id: "date7", target_id: "money5" }]));
  assert.equal(doc.facts.length, 1);
  assert.equal(doc.refused.length, 1);
  assert.equal(doc.brokenLinks, 1);
});

test("links to blocks are counted apart from broken links", () => {
  const doc = X.load("See 1", wrap([fact("reference.clause", 4, "1")], [{ kind: "reference.points_to", source_id: "reference.clause4", target_id: "b1", target_type: "block" }]));
  assert.deepEqual([doc.brokenLinks, doc.blockLinks], [0, 1]);
});

test("other formats are refused with a reason", () => {
  assert.throws(() => X.load("a", {}), /not an extraction result/);
  assert.throws(() => X.load("a", { ...wrap([]), schema: "extraction/2" }), /extraction\/1/);
  assert.throws(() => X.load("a", { ...wrap([]), offset_unit: "byte" }), /code points/);
});

test("segments rebuild the text and handle facts that cross", () => {
  const text = "abcdefghij";
  const doc = X.load(text, wrap([fact("money", 1, "bcdef"), fact("date", 4, "efgh"), fact("party", 5, "f")]));
  const parts = X.segments(doc.facts, 0, text.length);
  assert.equal(parts.map((p) => text.slice(p.from, p.to)).join(""), text);
  assert.deepEqual(parts.find((p) => p.from === 5).facts.map((f) => f.kind), ["party", "date", "money"]);
  assert.deepEqual(parts.at(-1).facts, []);
});

test("deadlines count calendar and business days, both ways", () => {
  const friday = X.parseDay("2026-12-18");
  assert.equal(iso(X.shift(friday, days(3), 1)), "2026-12-21");
  assert.equal(iso(X.shift(friday, days(3, { business: true }), 1)), "2026-12-23");
  assert.equal(iso(X.shift(friday, days(1, { business: true }), -1)), "2026-12-17");
});

test("month ends are clamped, leap years included", () => {
  const month = { type: "duration", count: "1", unit: "month" };
  assert.equal(iso(X.shift(X.parseDay("2027-01-31"), month, 1)), "2027-02-28");
  assert.equal(iso(X.shift(X.parseDay("2028-02-29"), { ...month, unit: "year" }, 1)), "2029-02-28");
});

test("periods that cannot be counted say so", () => {
  const doc = X.load("soon then", wrap([fact("deadline", 0, "soon"), fact("deadline", 5, "then", { value: days("1.5") })]));
  assert.ok(X.due(doc.facts[0], X.parseDay("2026-01-01")).why);
  assert.ok(X.due(doc.facts[1], X.parseDay("2026-01-01")).why);
  assert.ok(X.due({ ...doc.facts[1], value: days(2) }, null).why);
});

test("an unknown kind or value type still shows", () => {
  const doc = X.load("thing", wrap([fact("acme.widget", 0, "thing", { value: { type: "acme.size", width: "3", nested: {} } })]));
  assert.equal(doc.facts[0].group, "other");
  assert.equal(X.showValue(doc.facts[0].value), "Width: 3");
  assert.equal(X.linkName("constructor", true), "Constructor");
});

test("who must act is found from parts when there is no link", () => {
  const text = "Acme Ltd shall pay. Acme shall not wait.";
  const doc = X.load(text, wrap([
    fact("party", 0, "Acme Ltd", { attributes: { short: "Acme" } }),
    fact("prohibition", 20, "Acme shall not wait", { parts: [{ role: "actor", start: 20, end: 24 }, { role: "action", start: 35, end: 39 }] }),
  ]));
  const duty = doc.facts[1];
  assert.equal(X.side(doc, duty, "obligation.bearer", "actor")[0].kind, "party");
  assert.equal(X.titleOf(duty), "wait");
});

test("money keeps its digits", () => {
  assert.equal(X.showValue({ type: "money", amount: "1234567.50", currency: "USD" }), "$1,234,567.50");
  assert.equal(X.showValue({ type: "money", amount: "10", currency: null }), "10 (currency not stated)");
});
