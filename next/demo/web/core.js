"use strict";
/* Everything the explorer works out without touching the page. Runs in Node too, for the tests. */
{
  const GROUPS = [
    { id: "duty", name: "Duties and rights", kinds: ["obligation", "prohibition", "right", "permission"] },
    { id: "time", name: "Deadlines and dates", kinds: ["deadline", "date", "duration"] },
    { id: "money", name: "Money", kinds: ["money", "percent", "formula", "number", "ratio", "distance"] },
    { id: "party", name: "Parties and law", kinds: ["party", "organization", "person", "address", "place", "governing_law", "jurisdiction"] },
    { id: "term", name: "Defined terms", kinds: ["term", "definition"] },
    { id: "ref", name: "References", kinds: ["reference", "citation", "identifier"] },
    { id: "check", name: "Drafting checks", kinds: ["finding", "check"] },
    { id: "other", name: "Other facts", kinds: [] },
  ];

  /* Each link reads both ways: [from source to target, from target to source]. */
  const LINKS = {
    "obligation.bearer": ["Applies to", "Duties and rights"],
    "obligation.counterparty": ["Other party", "Duties and rights of the other side"],
    has_deadline: ["Deadline", "Deadline for"],
    has_amount: ["Amount", "Amount for"],
    anchored_to: ["Clock starts from", "Starts the clock for"],
    depends_on: ["Depends on", "Needed for"],
    "reference.points_to": ["Points to", "Referred to by"],
    "finding.about": ["Affects", "Drafting check"],
    "party.refers_to": ["Party", "Mentioned"],
    "term.refers_to": ["Defined at", "Used"],
  };

  const words = (s) => { const t = String(s).replace(/[._]+/g, " ").trim(); return t.charAt(0).toUpperCase() + t.slice(1); };
  const isKind = (kind, parent) => kind === parent || kind.startsWith(parent + ".");
  const isMention = (fact) => fact.kind === "term.use" || fact.kind === "party.mention";
  const groupOf = (kind) => (GROUPS.find((g) => g.kinds.some((k) => isKind(kind, k))) || GROUPS[GROUPS.length - 1]).id;
  const linkName = (kind, outward) => {
    if (Object.hasOwn(LINKS, kind)) return LINKS[kind][outward ? 0 : 1];
    return outward ? words(kind) : words(kind) + " (from)";
  };

  /* The results count Unicode code points; JavaScript strings count UTF-16 units. */
  function toUnits(text) {
    if (!/[\ud800-\udfff]/.test(text)) return { length: text.length, at: (i) => i };
    const map = [];
    let unit = 0;
    for (const character of text) { map.push(unit); unit += character.length; }
    map.push(unit);
    return { length: map.length - 1, at: (i) => map[i] };
  }

  const groupDigits = (n) => { const [whole, part] = String(n).split("."); return whole.replace(/\B(?=(\d{3})+(?!\d))/g, ",") + (part ? "." + part : ""); };
  const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  function showDate(v) { return [v.month && MONTHS[v.month - 1], v.day && (v.year ? v.day + "," : v.day), v.year].filter(Boolean).join(" "); }

  function showValue(value) {
    if (!value) return "";
    switch (value.type) {
      case "money": {
        const signs = { USD: "$", GBP: "£", EUR: "€" };
        const sign = Object.hasOwn(signs, value.currency) ? signs[value.currency] : "";
        return sign ? sign + groupDigits(value.amount) : [groupDigits(value.amount), value.currency || "(currency not stated)"].join(" ");
      }
      case "percent": return value.percent + "%";
      case "number": return groupDigits(value.amount);
      case "date": return showDate(value);
      case "duration": return `${value.count} ${value.business ? "business " : ""}${value.unit}${value.count === "1" ? "" : "s"}`;
      case "text": return value.normalized;
      case "range": return `${value.low ? showValue(value.low) : "no minimum"} to ${value.high ? showValue(value.high) : "no maximum"}`;
      default: {
        /* A plug-in's own type: show its plain fields. */
        const plain = Object.entries(value).filter(([k, v]) => k !== "type" && v !== null && v !== "" && typeof v !== "object");
        return plain.map(([k, v]) => `${words(k)}: ${v}`).join(", ");
      }
    }
  }

  const clean = (s) => s.replace(/\s+/g, " ").trim();
  const clip = (s, n) => (s.length > n ? s.slice(0, n - 1).trimEnd() + "…" : s);

  const part = (fact, role) => (fact.parts || []).filter((p) => p.role === role).map((p) => p.text).join("; ");

  /* The parties on one side of a duty: linked ones first, otherwise by the name used in the text. */
  function side(doc, fact, link, role) {
    const linked = fact.out.filter((l) => l.kind === link).map((l) => l.fact);
    if (linked.length) return linked;
    const words = ` ${part(fact, role).toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ")} `;
    return doc.facts.filter((f) => f.kind === "party" && [f.attributes.short, showValue(f.value), f.text].some((n) => n && words.includes(` ${String(n).toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim()} `)));
  }

  function titleOf(fact) {
    const a = fact.attributes || {};
    if (fact.kind === "clause") return [a.number, a.title].filter(Boolean).join(" ") || clean(fact.text);
    if (a.redacted && !fact.value) return "Amount removed from the public copy";
    if (isKind(fact.kind, "finding")) return { "finding.undefined_term": `“${clip(clean(fact.text), 50)}” is not defined`, "finding.wrong_reference": "Points to the wrong section", "finding.numbering": "Numbering problem", "finding.inconsistent": "Unclear or inconsistent wording" }[fact.kind] || words(fact.kind);
    if (a.action) return a.action;
    const act = part(fact, "action");
    if (act) return clip([act, part(fact, "object")].filter(Boolean).join(" "), 90);
    return a.term || showValue(fact.value) || a.label || clip(clean(fact.text), 90);
  }

  const kindName = (kind) => ({
    obligation: "Must", prohibition: "Must not", permission: "May", right: "May", "term.definition": "Defined term",
    "term.use": "Use of a defined term", "party.mention": "Mention of a party", governing_law: "Governing law",
    percent: "Percentage", clause: "Section", "reference.clause": "Reference",
  }[kind] || (isKind(kind, "finding") ? "Drafting check" : words(kind)));

  /* Join a result to its text. A fact whose quote does not match the text is refused, not repaired. */
  function load(text, result) {
    if (!result || !Array.isArray(result.extractions)) throw new Error("This file is not an extraction result: it has no list of extractions.");
    if (result.schema !== undefined && !String(result.schema).startsWith("extraction/1")) throw new Error(`This explorer reads extraction/1 results, not ${clip(String(result.schema), 40)}.`);
    if (result.offset_unit !== undefined && result.offset_unit !== "codepoint") throw new Error("The positions in this result are not Unicode code points.");
    const units = toUnits(text);
    const facts = [], refused = [], byId = new Map();
    for (const raw of result.extractions) {
      const good = raw && typeof raw.id === "string" && typeof raw.kind === "string" && Number.isInteger(raw.start) && Number.isInteger(raw.end)
        && raw.start >= 0 && raw.start < raw.end && raw.end <= units.length && text.slice(units.at(raw.start), units.at(raw.end)) === raw.text;
      if (!good || byId.has(raw.id)) { refused.push(raw); continue; }
      const fact = { ...raw, attributes: raw.attributes || {}, from: units.at(raw.start), to: units.at(raw.end), group: groupOf(raw.kind), out: [], in: [] };
      /* Named pieces, such as who acts and when. They may lie outside the fact itself. */
      fact.parts = (Array.isArray(raw.parts) ? raw.parts : []).filter((p) => p && Number.isInteger(p.start) && Number.isInteger(p.end) && p.start >= 0 && p.start < p.end && p.end <= units.length)
        .map((p) => ({ role: String(p.role), text: clean(text.slice(units.at(p.start), units.at(p.end))) }));
      facts.push(fact);
      byId.set(fact.id, fact);
    }
    let brokenLinks = 0, blockLinks = 0;
    for (const link of result.relations || []) {
      /* A link to a block of the original file: the result does not carry the blocks. */
      if (link.target_type === "block") { blockLinks += 1; continue; }
      const source = byId.get(link.source_id), target = byId.get(link.target_id);
      if (!source || !target) { brokenLinks += 1; continue; }
      source.out.push({ kind: link.kind, fact: target, confidence: link.confidence ?? null });
      target.in.push({ kind: link.kind, fact: source, confidence: link.confidence ?? null });
    }
    facts.sort((a, b) => a.from - b.from || b.to - a.to);
    const clauses = facts.filter((f) => f.kind === "clause");
    let c = -1;
    for (const fact of facts) {
      while (c + 1 < clauses.length && clauses[c + 1].from <= fact.from) c += 1;
      fact.clause = fact.kind === "clause" ? null : clauses[c] || null;
    }
    return { text, facts, byId, clauses, refused, brokenLinks, blockLinks, sample: result.sample || null, issues: result.issues || [] };
  }

  /* Cut [from, to) wherever a fact starts or ends. Facts may nest or cross. */
  function segments(facts, from, to) {
    const inside = facts.filter((f) => f.from < to && f.to > from);
    const cuts = [...new Set([from, to, ...inside.flatMap((f) => [Math.max(from, f.from), Math.min(to, f.to)])])].sort((a, b) => a - b);
    const parts = [];
    let open = [], next = 0;
    for (let i = 0; i + 1 < cuts.length; i += 1) {
      open = open.filter((f) => f.to > cuts[i]);
      while (next < inside.length && inside[next].from <= cuts[i]) { if (inside[next].to > cuts[i]) open.push(inside[next]); next += 1; }
      parts.push({ from: cuts[i], to: cuts[i + 1], facts: [...open].sort((a, b) => (a.to - a.from) - (b.to - b.from)) });
    }
    return parts;
  }

  function paragraphs(text) {
    const list = [];
    const pattern = /[^\n]+(?:\n[^\n]+)*/g;
    for (let m; (m = pattern.exec(text));) if (m[0].trim()) list.push({ from: m.index, to: m.index + m[0].length, page: /^\s*(-?\s*\d{1,3}\s*-?|Source: .*\d{4})\s*$/.test(m[0]) });
    return list;
  }

  /* Dates are local calendar days held at noon, so a clock change never moves them. */
  const day = (y, m, d) => new Date(y, m - 1, d, 12);
  const parseDay = (s) => { const m = /^(\d{4})-(\d\d)-(\d\d)$/.exec(s || ""); return m ? day(+m[1], +m[2], +m[3]) : null; };
  const isoDay = (d) => `${String(d.getFullYear()).padStart(4, "0")}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;

  function shift(date, duration, sign) {
    const n = Number(duration.count);
    if (!Number.isInteger(n) || n < 0 || n > 100000) return null;
    const d = new Date(date);
    if (duration.unit === "day" && duration.business) {
      for (let left = n; left > 0;) { d.setDate(d.getDate() + sign); if (d.getDay() % 6) left -= 1; }
      return d;
    }
    if (duration.unit === "day") { d.setDate(d.getDate() + sign * n); return d; }
    if (duration.unit === "week") { d.setDate(d.getDate() + sign * 7 * n); return d; }
    const months = { month: 1, quarter: 3, year: 12 }[duration.unit];
    if (!months) return null;
    const last = d.getDate();
    d.setDate(1);
    d.setMonth(d.getMonth() + sign * months * n);
    d.setDate(Math.min(last, new Date(d.getFullYear(), d.getMonth() + 1, 0).getDate()));
    return d;
  }

  const fullDate = (v) => (v && v.type === "date" && v.year && v.month && v.day ? day(v.year, v.month, v.day) : null);

  /* Where a deadline's clock starts: a date in the contract, or an event the reader has to date. */
  function anchorOf(fact) {
    const linked = fact.out.find((l) => l.kind === "anchored_to" && fullDate(l.fact.value));
    if (linked) return { fixed: fullDate(linked.fact.value), name: showDate(linked.fact.value) };
    return { fixed: null, name: clean(String(fact.attributes.anchor || "")) || "the event in the contract" };
  }

  /* Returns {date} when the contract gives enough to work one out, otherwise {why}. */
  function due(fact, eventDate) {
    const own = fullDate(fact.value);
    if (own) return { date: own, fixed: true };
    if (!fact.value || fact.value.type !== "duration") return { why: "No fixed number of days" };
    if (["second", "minute", "hour"].includes(fact.value.unit)) return { why: "Counted in " + fact.value.unit + "s" };
    const start = anchorOf(fact).fixed || eventDate;
    if (!start) return { why: "Needs a start date" };
    const date = shift(start, fact.value, fact.attributes.direction === "before" ? -1 : 1);
    return date ? { date, fixed: Boolean(anchorOf(fact).fixed) } : { why: "Cannot be counted" };
  }

  function matches(fact, query) {
    if (!query) return true;
    const hay = [fact.text, titleOf(fact), kindName(fact.kind), showValue(fact.value), ...Object.values(fact.attributes)].join(" ").toLowerCase().replace(/\s+/g, " ");
    return query.toLowerCase().split(/\s+/).filter(Boolean).every((word) => hay.includes(word));
  }

  const Explorer = { GROUPS, words, isKind, isMention, groupOf, linkName, toUnits, showValue, showDate, clean, clip, titleOf, part, side, kindName, load, segments, paragraphs, parseDay, isoDay, shift, anchorOf, due, matches };
  globalThis.Explorer = Explorer;
  if (typeof module !== "undefined") module.exports = Explorer;
}
