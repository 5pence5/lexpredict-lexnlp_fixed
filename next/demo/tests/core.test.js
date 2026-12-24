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

test("who must act is found from parts, but only by exact name", () => {
  const text = "Acme Ltd and Acme. Acme shall pay. Customers of Acme shall not wait.";
  const part = (role, start, words) => ({ role, start, end: start + words.length });
  const doc = X.load(text, wrap([
    fact("party", 0, "Acme Ltd", { attributes: { short: "Acme" } }),
    fact("party", 13, "Acme"),
    fact("obligation", 19, "Acme shall pay", { parts: [part("actor", 19, "Acme"), part("action", 30, "pay")] }),
    fact("prohibition", 35, "Customers of Acme shall not wait", { parts: [part("actor", 35, "Customers of Acme")] }),
  ]));
  assert.equal(doc.parties.length, 1);
  assert.deepEqual(doc.facts[2].who, doc.parties);
  assert.equal(X.titleOf(doc.facts[2]), "pay");
  assert.deepEqual(doc.facts[3].who, []);
});

test("direction comes from the words when the result does not give one", () => {
  const start = X.parseDay("2027-01-15");
  const at = (text) => X.load(text, wrap([fact("deadline", 0, text, { value: days(10) })])).facts[0];
  assert.equal(iso(X.due(at("at least 10 days before delivery"), start).date), "2027-01-05");
  assert.equal(iso(X.due(at("within 10 days"), start).date), "2027-01-25");
  assert.ok(X.due(at("10 days"), start).why);
});

test("different events do not share a clock", () => {
  const text = "10 days after delivery, 10 days after notice";
  const doc = X.load(text, wrap([fact("deadline", 0, "10 days after delivery"), fact("deadline", 24, "10 days after notice")]));
  assert.notEqual(X.anchorOf(doc.facts[0]).name, X.anchorOf(doc.facts[1]).name);
});

test("clauses that cover their whole text end where they end", () => {
  const body = "x".repeat(150);
  const text = `5 ${body} (a) ${body} rest $5\n\nafter $6`;
  const clause = (start, end, number) => fact("clause.payment", start, text.slice(start, end), { attributes: { number } });
  const doc = X.load(text, wrap([
    clause(0, text.indexOf("\n"), "5"), clause(text.indexOf("(a)"), text.indexOf(" rest"), "5(a)"),
    fact("money", text.indexOf("$5"), "$5"), fact("money", text.indexOf("$6"), "$6"),
  ]));
  const [five, six] = doc.facts.filter((f) => f.kind === "money");
  assert.equal(five.clause.attributes.number, "5");
  assert.equal(six.clause, null);
});

test("Windows line endings still make paragraphs", () => {
  assert.equal(X.paragraphs("a\r\n\r\nb\r\nc").length, 2);
});

test("ranges say whether the end counts", () => {
  const five = { type: "percent", percent: "5" };
  assert.equal(X.showValue({ type: "range", low: five, high: null, low_inclusive: false, high_inclusive: false }), "more than 5%");
  assert.equal(X.showValue({ type: "range", low: null, high: five, low_inclusive: false, high_inclusive: true }), "at most 5%");
});

test("money keeps its digits", () => {
  assert.equal(X.showValue({ type: "money", amount: "1234567.50", currency: "USD" }), "$1,234,567.50");
  assert.equal(X.showValue({ type: "money", amount: "10", currency: null }), "10 (currency not stated)");
});

test("the samples mark headings, so every fact after one belongs to it", () => {
  const fs = require("node:fs"), path = require("node:path");
  const root = path.join(__dirname, "..", "samples");
  for (const name of fs.readdirSync(root).filter((n) => !n.includes("."))) {
    const doc = X.load(fs.readFileSync(path.join(root, name, "contract.txt"), "utf8"), JSON.parse(fs.readFileSync(path.join(root, name, "result.json"), "utf8")));
    assert.ok(doc.headings, name);
    assert.equal(doc.refused.length + doc.brokenLinks, 0);
    assert.equal(doc.parties.length, 2);
  }
});

test("formulas read as a person would write them", () => {
  const n = (value) => ({ op: "const", value, form: "money", currency: "USD" });
  const v = (name) => ({ op: "var", name });
  const pay = { op: "div", left: { op: "sub", items: [v("Net Sales"), n("800000")] }, right: { op: "const", value: "2", form: "number" } };
  assert.equal(X.showFormula(pay), "(Net Sales − $800,000) ÷ 2");
  assert.equal(X.showFormula({ op: "mul", items: [{ op: "const", value: "0.015", form: "percent" }, v("Fees")] }), "1.5% × Fees");
  assert.equal(X.showFormula({ op: "sub", items: [v("a"), { op: "sub", items: [v("b"), v("c")] }] }), "a − (b − c)");
  assert.equal(X.showFormula({ op: "surprise" }), "Surprise");
});

test("real output is compared by place, and only for the kinds that ran", () => {
  const text = "Pay $5 or the total of all fees by May 1, 2027";
  const sample = X.load(text, wrap([fact("money", 4, "$5"), fact("formula", 10, "the total of all fees"), fact("date", 35, "May 1, 2027")]));
  const real = X.load(text, wrap([fact("money.term", 4, "$5"), fact("money.cap", 14, "total")]));
  const found = X.compare(real, sample, ["money", "money.term"]);
  assert.deepEqual([found.total, found.missed.map((f) => f.kind), found.extra.length], [2, ["formula"], 0]);
});

test("who must act follows a mention such as \"the parties\"", () => {
  const text = "Acme and Beta. The parties shall meet. Staff shall wait.";
  const party = (start, name) => fact("party", start, name, { value: { type: "party.record", name, aliases: [], capacity: "supplier" } });
  const duty = (start, words, actor) => fact("obligation", start, words, { parts: [{ role: "actor", start, end: start + actor.length }] });
  const mention = fact("mention.reference", 15, "The parties");
  const doc = X.load(text, wrap([party(0, "Acme"), party(9, "Beta"), mention, duty(15, "The parties shall meet", "The parties"), duty(39, "Staff shall wait", "Staff")], [
    { kind: "mention.refers_to", source_id: mention.id, target_id: "party0" }, { kind: "mention.refers_to", source_id: mention.id, target_id: "party9" }]));
  const [meet, wait] = doc.facts.filter((f) => f.group === "duty");
  assert.deepEqual(meet.who.map((p) => p.name), ["Acme", "Beta"]);
  assert.deepEqual(wait.who, []);
  assert.equal(doc.parties[0].role, "Supplier");
});

test("an exemption names the party it frees, and a given subject is used", () => {
  const text = "Nothing here shall oblige FCC to pay. The fee, if any, shall be paid. Acme grants HDI the right to use it.";
  const at = (role, words) => ({ role, start: text.indexOf(words), end: text.indexOf(words) + words.length });
  const doc = X.load(text, wrap([
    fact("exemption", 0, "Nothing here shall oblige FCC to pay", { parts: [at("subject", "Nothing here"), at("trigger", "shall oblige"), at("actor", "FCC"), at("action", "pay")] }),
    fact("obligation", 38, "The fee, if any, shall be paid", { parts: [at("subject", "The fee"), { role: "trigger", start: 55, end: 60 }, at("action", "paid")] }),
    fact("permission", 70, "Acme grants HDI the right to use it", { parts: [at("subject", "Acme"), at("trigger", "grants"), at("actor", "HDI"), at("action", "use it")] })], []));
  assert.deepEqual(doc.facts.map(({ wording: { subject, action } }) => ({ subject, action })), [{ subject: "", action: "pay" }, { subject: "The fee", action: "be paid" }, { subject: "", action: "use it" }]);
});

test("a passive duty keeps its own subject and verb", () => {
  const text = "All costs shall be borne by HDI. HDI shall pay. Notices must be sent.";
  const at = (role, words, from = 0) => ({ role, start: text.indexOf(words, from), end: text.indexOf(words, from) + words.length });
  const doc = X.load(text, wrap([
    fact("obligation", 0, "All costs shall be borne by HDI", { parts: [at("trigger", "shall"), at("action", "borne by HDI"), at("actor", "HDI")] }),
    fact("obligation", 33, "HDI shall pay", { parts: [at("actor", "HDI", 33), at("trigger", "shall", 33), at("action", "pay", 33)] }),
    fact("obligation", 56, "must be sent", { parts: [at("trigger", "must"), at("action", "sent")] })], []));
  assert.deepEqual(doc.facts.map(({ wording: { subject, action } }) => ({ subject, action })), [{ subject: "All costs", action: "be borne by HDI" }, { subject: "", action: "pay" }, { subject: "Notices", action: "be sent" }]);
  assert.equal(X.titleOf(doc.facts[0]), "be borne by HDI");
});

test("a duty about a thing keeps the contract's own verb", () => {
  const text = "FCC shall be responsible for claims. HDI shall have any right. FCC shall pay.";
  const at = (role, words, from = 0) => ({ role, start: text.indexOf(words, from), end: text.indexOf(words, from) + words.length });
  const doc = X.load(text, wrap([
    fact("obligation", 0, "FCC shall be responsible for claims", { parts: [at("actor", "FCC"), at("trigger", "shall be responsible for"), at("action", "claims")] }),
    fact("prohibition", 37, "HDI shall have any right", { parts: [at("actor", "HDI"), at("trigger", "shall have"), at("action", "any right")] }),
    fact("obligation", 63, "FCC shall pay", { parts: [at("actor", "FCC", 63), at("trigger", "shall", 63), at("action", "pay", 63)] })], []));
  assert.deepEqual(doc.facts.map((f) => f.wording.verb), ["shall be responsible for", "must not have", ""]);
});

test("the values of the clause, terms, deadline and payment extractors are shown in plain words", () => {
  const text = "1. Term. Acme shall pay the \"Fee\" of $5 on or before May 2, 2030 on 30 days prior notice under Section 9.";
  const f = (kind, words, value, parts = [], attributes = {}) => fact(kind, text.indexOf(words), words, { value, attributes, parts: parts.map(([role, w]) => ({ role, start: text.indexOf(w), end: text.indexOf(w) + w.length })) });
  const doc = X.load(text, wrap([
    fact("clause.numbered", 0, text, { value: { type: "terms.clause", label: "1", number: [1], marks: [] }, parts: [{ role: "heading", start: 3, end: 7 }] }),
    f("obligation", text.slice(9), { type: "obligation.norm" }, [["actor", "Acme"], ["trigger", "shall"], ["action", "pay"]]),
    f("term.definition", "Fee", { type: "text", normalized: "Fee" }, [["meaning", "the \"Fee\" of $5"]]),
    f("payment.term", "$5", { type: "payment.term_value", purpose: "fee", bound: "exact", formula: { op: "const", form: "money", value: "5", currency: "USD" } }, [], { purpose: "fee", bound: "exact" }),
    f("deadline", "on or before May 2, 2030", { type: "deadline.rule", relation: "by", limit: "max", offset: null }),
    f("date", "May 2, 2030", { type: "date", year: 2030, month: 5, day: 2 }),
    f("deadline", "30 days prior notice", { type: "deadline.rule", relation: "notice", limit: "min", offset: { type: "duration", count: "30", unit: "day", business: false } }),
    f("reference.clause", "9", { type: "terms.reference", keyword: "section", label: "9", status: "missing" }),
    f("finding.drafting", "9", { type: "terms.fault", fault: "missing_clause", subject: "Section 9", message: "Section 9 is not there." })], []));
  const get = (kind, n = 0) => doc.facts.filter((x) => x.kind === kind)[n];
  assert.equal(X.titleOf(get("clause.numbered")), "1 Term");
  assert.equal(get("term.definition").attributes.meaning, "the \"Fee\" of $5");
  assert.equal(X.titleOf(get("payment.term")), "$5");
  assert.equal(get("payment.term").attributes.purpose, "Fee");
  assert.equal(X.isoDay(X.due(get("deadline"), null).date), "2030-05-02");
  assert.equal(get("deadline").duty.kind, "obligation");
  /* A notice period does not count back from the notice itself. */
  assert.match(X.due(get("deadline", 1), new Date(2030, 0, 1)).why, /notice/);
  assert.equal(X.titleOf(get("reference.clause")), "Section 9");
  assert.equal(X.titleOf(get("finding.drafting")), "Section 9 is missing");
});

test("changes are joined to both versions, and one that does not match is refused", () => {
  const before = "😀 Pay within 10 days of the invoice.", after = "😀 Pay within 5 days of the invoice. No refunds.";
  const at = (text, words) => { const start = [...text.slice(0, text.indexOf(words))].length; return { start, end: start + [...words].length, text: words, clause: { label: "1", heading: null, start: 0, end: [...text].length } }; };
  const none = { start: null, end: null, text: "", clause: null };
  const { changes, refused } = X.loadChanges(before, after, { offset_unit: "codepoint", changes: [
    { kind: "duration", summary: "Shorter", substantive: true, explained: true, old: at(before, "10 days"), new: at(after, "5 days") },
    { kind: "other", summary: "Added", substantive: true, explained: false, old: none, new: at(after, "No refunds.") },
    { kind: "renumbered", summary: "Same", substantive: false, explained: true, old: at(before, "Pay"), new: at(after, "Pay") },
    { kind: "other", summary: "Wrong", substantive: true, explained: false, old: { ...at(before, "Pay"), text: "Owe" }, new: none }] });
  assert.deepEqual(changes.map((c) => c.level), ["change", "check", "same"]);
  assert.equal(changes[0].before.before + "|" + changes[0].before.words + "|" + changes[0].before.after, "😀 Pay within |10 days| of the invoice.");
  assert.equal(changes[1].before, null);
  assert.equal(refused.length, 1);
});

test("a file reader's text has one paragraph per line", () => {
  assert.equal(X.paragraphs("One\nTwo\n\nThree").length, 2);
  assert.equal(X.paragraphs("One\nTwo\n\nThree", true).length, 3);
});

test("the core's own due dates come before a simple count", () => {
  const text = "Pay within 5 days after receipt. Reply within 9 days after the Closing.";
  const at = (words, id) => ({ id, kind: "deadline", start: text.indexOf(words), end: text.indexOf(words) + words.length, text: words, value: { type: "duration", count: "5", unit: "day" } });
  const first = at("within 5 days after receipt", "a"), second = at("within 9 days after the Closing", "b");
  const row = (f, more) => ({ start: f.start, end: f.end, event: "receipt", meaning: "latest", date: null, doubts: [], missing: null, needs_event: false, repeats: false, ...more });
  const doc = X.load(text, { extractions: [first, second], timeline: [row(first, { date: "2030-02-04", doubts: ["a holiday"] }), row(second, { missing: "the text does not name the event" })] });
  assert.equal(doc.dated, 2);
  const [a, b] = doc.facts.map((f) => X.due(f, new Date(2030, 0, 1)));
  assert.equal(X.isoDay(a.date), "2030-02-04");
  assert.deepEqual(a.timed.doubts, ["a holiday"]);
  assert.equal(b.why, "The text does not name the event");
  const waiting = X.load(text, { extractions: [first], timeline: [row(first, { needs_event: true })] }).facts[0];
  assert.equal(X.anchorOf(waiting).name, "receipt");
  assert.equal(X.isoDay(X.due(waiting, new Date(2030, 0, 1, 12)).date), "2030-01-06");
});

test("changes are ranked, and a party's losses go first", () => {
  const change = (summary, more) => ({ kind: "amount", summary, substantive: true, explained: true, old: null, new: null, ...more });
  const { changes } = X.loadChanges("a", "b", { changes: [
    change("wording", { substantive: false, importance: 0 }), change("small", { importance: 0.6, effects: { Buyer: "worse" } }),
    change("big", { importance: 0.8, about: "fee" }), change("plain"),
  ] });
  const order = (party) => X.rankChanges(changes, party).map((c) => c.summary);
  assert.deepEqual(order(), ["big", "small", "plain", "wording"]);
  assert.deepEqual(order("Buyer"), ["small", "big", "plain", "wording"]);
  assert.deepEqual(changes[1].effects, [["Buyer", "worse"]]);
});

test("a clause's type is a fact about the clause, not another section", () => {
  const text = "1. Term. This lasts a year.\n\n2. Other. Words.";
  const fact = (id, kind, words, value) => ({ id, kind, start: text.indexOf(words), end: text.indexOf(words) + words.length, text: words, value });
  const first = "1. Term. This lasts a year.", second = "2. Other. Words.";
  const label = (name, title, number) => ({ type: "clause.label", name, title, number, heading: title });
  const doc = X.load(text, { extractions: [
    fact("s1", "clause.numbered", first, { type: "terms.clause", label: "1", number: [1], marks: [] }), fact("t1", "clause.term", first, label("term", "Term and renewal", "1")),
    fact("s2", "clause.numbered", second, { type: "terms.clause", label: "2", number: [2], marks: [] }), fact("t2", "clause.unknown", second, label("unknown", "Unknown", "2")),
  ] });
  assert.deepEqual(doc.clauses.map((c) => c.id), ["s1", "s2"]);
  const topic = doc.byId.get("t1");
  assert.equal(X.titleOf(topic), "Term and renewal");
  assert.equal(topic.clause.id, "s1");
  assert.equal(doc.byId.has("t2"), false);
  assert.equal(doc.refused.length, 0);
});

test("a review keeps only points whose quotes all match, in code points", () => {
  const point = (start, text, more = {}) => ({ title: "T", why: "W", group: "one_sided", group_title: "One-sided terms", quotes: [{ start, end: start + [...text].length, text, clause: "4" }], ...more });
  const review = { offset_unit: "codepoint", points: [point(2, "Pay"), point(3, "Pay")], doubtful: [point(0, "x", { quotes: [] })], not_checked: ["Gaps."] };
  const { points, doubtful, notChecked, refused } = X.loadReview("😀 Pay $5", review);
  assert.deepEqual(points, [{ title: "T", why: "W", group: "One-sided terms", quotes: [{ from: 3, to: 6, text: "Pay", clause: "4" }] }]);
  assert.deepEqual([doubtful.length, notChecked, refused.length], [1, ["Gaps."], 1]);
  assert.equal(X.loadReview("a", undefined), null);
  assert.deepEqual(X.loadReview("a", { failed: "ValueError" }), { failed: true });
});
