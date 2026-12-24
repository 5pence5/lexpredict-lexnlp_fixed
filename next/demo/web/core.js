"use strict";
/* Everything the explorer works out without touching the page. Runs in Node too, for the tests. */
{
  const GROUPS = [
    { id: "duty", name: "Duties and rights", kinds: ["obligation", "prohibition", "right", "permission", "exemption", "consequence"] },
    { id: "time", name: "Deadlines and dates", kinds: ["deadline", "date", "duration", "period", "recurrence", "calendar"] },
    { id: "money", name: "Money", kinds: ["money", "payment", "measure", "percent", "formula", "number", "ratio", "distance"] },
    { id: "party", name: "Parties and law", kinds: ["party", "mention", "organization", "person", "address", "place", "governing_law", "jurisdiction"] },
    { id: "term", name: "Defined terms", kinds: ["term", "definition"] },
    { id: "ref", name: "References", kinds: ["reference", "citation", "identifier"] },
    { id: "check", name: "Drafting checks", kinds: ["finding", "check"] },
    { id: "clause", name: "Clause types", kinds: ["clause"] },
    { id: "other", name: "Other facts", kinds: [] },
  ];

  /* Each link reads both ways: [from source to target, from target to source]. */
  const LINKS = {
    "obligation.bearer": ["Applies to", "Duties and rights"],
    "obligation.counterparty": ["Other party", "Duties and rights of the other side"],
    "clause.part_of": ["Part of", "Contains"],
    "payment.based_on": ["Worked out from", "Used in"],
    has_deadline: ["Deadline", "Deadline for"],
    has_amount: ["Amount", "Amount for"],
    anchored_to: ["Clock starts from", "Starts the clock for"],
    depends_on: ["Depends on", "Needed for"],
    "reference.points_to": ["Points to", "Referred to by"],
    "finding.about": ["Affects", "Drafting check"],
    "mention.refers_to": ["Party", "Mentioned"],
    "party.refers_to": ["Party", "Mentioned"],
    "term.refers_to": ["Defined at", "Used"],
  };

  const words = (s) => { const t = String(s).replace(/[._]+/g, " ").trim(); return t.charAt(0).toUpperCase() + t.slice(1); };
  const isKind = (kind, parent) => kind === parent || kind.startsWith(parent + ".");
  /* What a clause is about. It covers the same words as the clause itself, which has its own fact. */
  const isTopic = (fact) => Boolean(fact.value) && fact.value.type === "clause.label";
  const isClause = (fact) => isKind(fact.kind, "clause") && !isTopic(fact);
  const isMention = (fact) => fact.kind === "term.use" || fact.kind === "party.mention" || isKind(fact.kind, "mention");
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

  /* A formula arrives as a tree of operations. Brackets go in only where the order would be unclear. */
  function showFormula(node, inside = 0) {
    if (!node || typeof node !== "object") return "?";
    const kids = Array.isArray(node.items) ? node.items : [node.left, node.right].filter(Boolean);
    const join = (sign, level) => { const s = kids.map((k, i) => showFormula(k, level + (i && (sign === " − " || sign === " ÷ ") ? 0.5 : 0))).join(sign); return level < inside ? `(${s})` : s; };
    switch (node.op) {
      case "const": return showQuantity(node);
      case "var": return node.hint === "blank" ? "an amount left blank" : String(node.name || node.text || "?");
      case "add": return join(" + ", 1);
      case "sub": return join(" − ", 1);
      case "mul": return join(" × ", 2);
      case "div": return join(" ÷ ", 2);
      case "max": return `the greater of ${kids.map((k) => showFormula(k)).join(" and ")}`;
      case "min": return `the lower of ${kids.map((k) => showFormula(k)).join(" and ")}`;
      case "avg": return `the average of ${kids.map((k) => showFormula(k)).join(" and ")}`;
      case "tiered": return `${showFormula(node.base)} at rates that change with its size`;
      default: return words(node.op || "a formula");
    }
  }

  /* 0.015 as a percentage is 1.5: move the point in the digits, so nothing is rounded. */
  function hundredfold(digits) {
    const m = /^(-?)(\d+)(?:\.(\d+))?$/.exec(digits);
    if (!m) return digits + " × 100";
    const part = (m[3] || "").padEnd(2, "0");
    const whole = (m[2] + part.slice(0, 2)).replace(/^0+(?=\d)/, ""), rest = part.slice(2).replace(/0+$/, "");
    return m[1] + whole + (rest ? "." + rest : "");
  }

  function showQuantity(q) {
    const value = String(q.value);
    const amount = q.form === "money" ? showValue({ type: "money", amount: value, currency: q.currency }) : ["percent", "bps"].includes(q.form) ? hundredfold(value) + "%" : groupDigits(value);
    return amount + (q.per ? ` per ${q.per}` : "") + (q.counts ? ` ${q.counts}` : "");
  }

  const BOUNDS = { at_most: "at most ", at_least: "at least ", more_than: "more than ", less_than: "less than " };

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
      case "range": {
        const low = value.low && (value.low_inclusive === false ? "more than " : value.high ? "" : "at least ") + showValue(value.low);
        const high = value.high && (value.high_inclusive === false ? "less than " : value.low ? "" : "at most ") + showValue(value.high);
        return [low, high].filter(Boolean).join(" to ");
      }
      case "payment.term_value":
      case "money.term_value": return (BOUNDS[value.bound] || "") + showFormula(value.formula);
      case "deadline.rule": return [{ min: "at least ", max: "at most ", prompt: "promptly " }[value.limit] || "", value.offset ? showValue(value.offset) : "", value.relation === "notice" ? "notice" : ""].filter(Boolean).join(" ").replace(/ +/g, " ").trim();
      case "party.record": return String(value.name ?? "");
      case "identifier": return String(value.value ?? "") + (value.valid === false ? " (check digit does not match)" : "");
      case "reference": return String(value.title ?? "");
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

  const plain = (s) => String(s ?? "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim().replace(/^the /, "");

  /* One entry per party, however many times an extractor found it. */
  function mergeParties(facts) {
    const parties = [], byName = new Map();
    for (const fact of facts) {
      if (fact.kind !== "party") continue;
      const names = [fact.attributes.short, showValue(fact.value), clean(fact.text)].map(plain).filter(Boolean);
      let party = names.map((n) => byName.get(n)).find(Boolean);
      if (!party) { party = { name: fact.attributes.short || titleOf(fact), role: fact.attributes.role || "", facts: [] }; parties.push(party); }
      party.facts.push(fact);
      for (const n of names) if (!byName.has(n)) byName.set(n, party);
    }
    const mentions = new Map();
    for (const fact of facts) {
      if (!isMention(fact)) continue;
      const targets = parties.filter((p) => fact.out.some((l) => p.facts.includes(l.fact)));
      if (targets.length) mentions.set(plain(fact.text) + "@" + fact.to, targets);
    }
    return { parties, byName, mentions };
  }

  /* "Responsible for claims" and "have control of the site" name a thing, not an act. "Must claims" makes no sense,
     so those keep the contract's own verb. Empty means the usual must, may or must not. */
  function verbOf(fact, trigger, action) {
    const thing = /\b(for|of|from|have|access to)$/i.test(trigger) || /^use of\b/i.test(action);
    if (!thing || (fact.provenance || {}).rule_id === "have-time") return "";
    if (!isKind(fact.kind, "prohibition") || /\b(not|no)\b/i.test(trigger)) return trigger;
    return /^\w+ have$/i.test(trigger) ? "must not have" : "";
  }

  /* A duty in the contract's own words. "All costs shall be borne by HDI" has its subject before the verb
     and the party after it, so joining party, verb and action would read "HDI must borne by HDI". */
  function wording(text, fact) {
    const find = (role) => (fact.parts || []).find((p) => p.role === role);
    const trigger = find("trigger"), action = find("action"), actor = find("actor"), named = find("subject");
    if (!trigger || !action || action.from < trigger.to) return null;
    const passive = /\bbe\b/i.test(text.slice(trigger.to, action.from)) && !/^be\b/i.test(action.text);
    let before = named ? named.text : clean(text.slice(fact.from, Math.max(fact.from, trigger.from)));
    /* An extractor may start such a fact at its verb. The subject is then earlier in the same sentence. */
    if (!before) before = clean(text.slice(Math.max(0, trigger.from - 400), trigger.from).split(/[.;:]\s+|\n\s*\n/).pop());
    /* "Acme grants HDI the right to use" lets HDI act, not Acme. Only "be" makes the subject the one acted on. */
    const actorFirst = actor && (actor.to <= trigger.from || !(passive || /^be\b/i.test(action.text)));
    return { subject: actorFirst ? "" : before.length > 80 ? "…" + before.slice(-79) : before, action: (passive ? "be " : "") + action.text, verb: verbOf(fact, clean(trigger.text), action.text) };
  }

  /* The parties on one side of a duty: linked ones first, otherwise words that are exactly a party's name.
     "Customers of Acme" is not Acme. */
  function side({ parties, byName, mentions }, fact, link, role) {
    const linked = new Set(fact.out.filter((l) => l.kind === link).map((l) => l.fact));
    if (linked.size) return parties.filter((p) => p.facts.some((f) => linked.has(f)));
    const found = new Set();
    for (const piece of (fact.parts || []).filter((p) => p.role === role)) {
      const here = named(piece, byName, mentions);
      /* Half an answer about who must act would mislead, so the words are shown instead. */
      if (!here.length && role === "actor") return [];
      for (const p of here) found.add(p);
    }
    return [...found];
  }

  function named(piece, byName, mentions) {
    const whole = byName.get(plain(piece.text));
    if (whole) return [whole];
    /* "The parties" or "Supplier": an extractor may have said whom the words refer to. */
    const linked = mentions.get(plain(piece.text) + "@" + piece.to);
    if (linked) return linked;
    const found = piece.text.split(/\s*(?:,|;|\band\b|\bor\b)\s*/i).filter(Boolean).map((t) => byName.get(plain(t)));
    return found.length && found.every(Boolean) ? [...new Set(found)] : [];
  }

  function titleOf(fact) {
    const a = fact.attributes || {};
    if (isClause(fact)) return [a.number, a.title].filter(Boolean).join(" ") || clip(clean(fact.text), 60);
    if (isTopic(fact)) return a.title || words(fact.kind);
    if (a.blank && !(fact.value && fact.value.formula)) return "Amount left blank";
    if (a.redacted && !fact.value) return "Amount removed from the public copy";
    if (isKind(fact.kind, "finding")) return { "finding.undefined_term": `“${clip(clean(fact.text), 50)}” is not defined`, "finding.wrong_reference": "Points to the wrong section", "finding.numbering": "Numbering problem", "finding.inconsistent": "Unclear or inconsistent wording" }[fact.kind] || a.title || words(fact.kind);
    if (a.action) return a.action;
    const act = fact.wording ? fact.wording.action : part(fact, "action");
    if (act) return clip([act, part(fact, "object")].filter(Boolean).join(" "), 90);
    if (fact.value && ["money.term_value", "payment.term_value"].includes(fact.value.type)) {
      return clip([fact.value.defined_as, showValue(fact.value)].filter(Boolean).join(": "), 120);
    }
    /* The words themselves say more than the fields of a plug-in's own type. */
    const own = fact.value && String(fact.value.type).includes(".");
    return a.term || (!own && showValue(fact.value)) || a.label || clip(clean(fact.text), 90);
  }

  const kindName = (kind) => ({
    obligation: "Must", prohibition: "Must not", permission: "May", right: "May", "term.definition": "Defined term",
    "term.use": "Use of a defined term", "party.mention": "Mention of a party", "mention.party": "Mention of a party", "mention.reference": "Mention of a party", exemption: "Need not", consequence: "Consequence", governing_law: "Governing law",
    percent: "Percentage", "date.effective": "Effective date", "date.agreement": "Date of the contract", "period.event": "Time set by an event", "period.lookback": "Look-back period", recurrence: "How often", "payment.term": "Payment term", "payment.cap": "Cap", "payment.floor": "Minimum", "payment.schedule": "Payment plan", "measure.term": "Measure", "clause.numbered": "Section", "money.term": "Money term", "money.cap": "Cap", "money.floor": "Minimum", "money.schedule": "Payment plan", "percent.term": "Percentage term", clause: "Section", "citation.case": "Case", "citation.legislation": "Legislation", "reference.clause": "Reference",
  }[kind] || (isKind(kind, "finding") ? "Drafting check" : isKind(kind, "clause") ? "Clause type" : words(kind)));

  function partyDetails(v) {
    const list = (x) => (Array.isArray(x) ? x.filter((n) => typeof n === "string") : []);
    return { short: list(v.aliases)[0] || null, role: v.role || (v.capacity ? words(v.capacity) : null), entity_type: v.entity_type, jurisdiction: v.jurisdiction, address: v.address, registration_number: v.registration_number, former_names: list(v.former_names).join(", ") || null };
  }

  const FAULTS = { undefined_term: ["“", "” is not defined"], unused_term: ["“", "” is defined but never used"], missing_attachment: ["", " is missing"], missing_clause: ["", " is missing"], duplicate_number: ["Number ", " is used twice"] };

  /* The clause, reference, finding, definition and payment extractors each have a value of their own.
     What the page shows from them goes into attributes, under the names it already knows. */
  function details(fact) {
    const v = fact.value || {};
    const take = (role) => { const text = part(fact, role); fact.parts = fact.parts.filter((p) => p.role !== role); return text; };
    switch (v.type) {
      case "party.record": return partyDetails(v);
      case "clause.label": return { title: v.title, label: v.heading };
      case "terms.clause": return { number: v.label, title: take("heading"), depth: (v.number || []).length + (v.marks || []).length };
      case "terms.reference": return { term: v.label ? (/^\d/.test(v.label) ? words(v.keyword) + " " : "") + v.label : null, message: v.status === "missing" ? "This document does not contain it." : null, mention: take("mention") };
      case "terms.fault": {
        const around = Object.hasOwn(FAULTS, v.fault) ? FAULTS[v.fault] : null;
        return { title: around && v.subject ? around[0] + v.subject + around[1] : words(v.fault), message: v.message };
      }
      case "deadline.rule": return { direction: v.relation === "notice" ? "notice" : v.relation === "before" ? "before" : "after" };
      case "payment.term_value": { take("purpose"); return { purpose: v.purpose === "other" ? null : words(v.purpose || ""), bound: null, anchor: null }; }
      default: return fact.kind === "term.definition" && part(fact, "meaning") ? { meaning: clip(take("meaning"), 400) } : {};
    }
  }

  /* Join a result to its text. A fact whose quote does not match the text is refused, not repaired. */
  function load(text, result, lines = false) {
    if (typeof text !== "string") throw new Error("There is no contract text.");
    if (!result || !Array.isArray(result.extractions)) throw new Error("This file is not an extraction result: it has no list of extractions.");
    if (result.schema !== undefined && !String(result.schema).startsWith("extraction/1")) throw new Error(`This explorer reads extraction/1 results, not ${clip(String(result.schema), 40)}.`);
    if (result.offset_unit !== undefined && result.offset_unit !== "codepoint") throw new Error("The positions in this result are not Unicode code points.");
    const units = toUnits(text);
    const facts = [], refused = [], byId = new Map();
    for (const raw of result.extractions) {
      const good = raw && typeof raw.id === "string" && typeof raw.kind === "string" && Number.isInteger(raw.start) && Number.isInteger(raw.end)
        && raw.start >= 0 && raw.start < raw.end && raw.end <= units.length && text.slice(units.at(raw.start), units.at(raw.end)) === raw.text;
      if (!good || byId.has(raw.id)) { refused.push(raw); continue; }
      /* "Unknown" says nothing about a clause. */
      if (raw.kind === "clause.unknown") continue;
      const fact = { ...raw, n: 0, attributes: raw.attributes || {}, from: units.at(raw.start), to: units.at(raw.end), group: groupOf(raw.kind), out: [], in: [] };
      /* Named pieces, such as who acts and when. They may lie outside the fact itself. */
      fact.parts = (Array.isArray(raw.parts) ? raw.parts : []).filter((p) => p && Number.isInteger(p.start) && Number.isInteger(p.end) && p.start >= 0 && p.start < p.end && p.end <= units.length)
        .map((p) => ({ role: String(p.role), from: units.at(p.start), to: units.at(p.end), text: clean(text.slice(units.at(p.start), units.at(p.end))) }));
      if (fact.group === "duty") fact.wording = wording(text, fact);
      const more = details(fact);
      fact.attributes = String((raw.value || {}).type).startsWith("payment.") ? { ...fact.attributes, ...more } : { ...more, ...fact.attributes };
      facts.push(fact);
      byId.set(fact.id, fact);
    }
    let brokenLinks = 0, blockLinks = 0;
    for (const link of Array.isArray(result.relations) ? result.relations : []) {
      /* A link to a block of the original file: the result does not carry the blocks. */
      if (link.target_type === "block") { blockLinks += 1; continue; }
      const source = byId.get(link.source_id), target = byId.get(link.target_id);
      if (!source || !target) { brokenLinks += 1; continue; }
      source.out.push({ kind: link.kind, fact: target, confidence: link.confidence ?? null });
      target.in.push({ kind: link.kind, fact: source, confidence: link.confidence ?? null });
    }
    facts.sort((a, b) => a.from - b.from || b.to - a.to);
    facts.forEach((fact, n) => { fact.n = n; });
    const clauses = facts.filter(isClause);
    /* Some extractors mark a clause's heading, others the whole clause. A heading governs what follows it. */
    const lengths = clauses.map((f) => f.to - f.from).sort((a, b) => a - b);
    const filled = (c) => { for (let i = c.n + 1; i < facts.length && facts[i].from < c.to; i += 1) if (facts[i].to <= c.to && !isTopic(facts[i]) && ["clause", "duty", "time", "money"].includes(facts[i].group)) return true; return false; };
    const headings = lengths.length > 0 && lengths[lengths.length >> 1] < 120 && !clauses.some(filled);
    let last = null, open = [], next = 0;
    const clauseAt = (position) => {
      while (next < clauses.length && clauses[next].from <= position) { last = clauses[next]; open.push(last); next += 1; }
      open = open.filter((f) => f.to > position);
      return headings ? last : open.reduce((best, f) => (!best || f.to - f.from <= best.to - best.from ? f : best), null);
    };
    const blocks = paragraphs(text, lines);
    let b = 0;
    /* Facts and paragraphs are walked together, in reading order. */
    for (const fact of facts) {
      while (b < blocks.length && blocks[b].start <= fact.from) { blocks[b].clause = clauseAt(blocks[b].start); b += 1; }
      const clause = clauseAt(fact.from);
      fact.clause = isClause(fact) ? null : clause;
    }
    for (; b < blocks.length; b += 1) blocks[b].clause = clauseAt(blocks[b].start);
    const people = mergeParties(facts);
    for (const fact of facts) {
      if (fact.group !== "duty") continue;
      fact.who = side(people, fact, "obligation.bearer", "actor");
      fact.toward = side(people, fact, "obligation.counterparty", "counterparty").filter((p) => !fact.who.includes(p));
    }
    placeDeadlines(facts);
    const dated = dateDeadlines(facts, result.timeline);
    for (const [fact, row] of dated) fact.timed = row;
    return { text, facts, dated: dated.size, byId, clauses, headings, paragraphs: blocks, parties: people.parties, refused, brokenLinks, blockLinks, sample: result.sample || null, issues: Array.isArray(result.issues) ? result.issues : [] };
  }

  /* A deadline that gives no name for itself is shown as the duty it sits in, and with the date it holds. */
  function placeDeadlines(facts) {
    const duties = facts.filter((f) => f.group === "duty");
    let next = 0, open = [];
    for (const fact of facts) {
      while (next < duties.length && duties[next].from <= fact.from) { open.push(duties[next]); next += 1; }
      open = open.filter((d) => d.to > fact.from);
      if (!isKind(fact.kind, "deadline")) continue;
      fact.duty = open.filter((d) => d.to >= fact.to).reduce((best, d) => (!best || d.to - d.from < best.to - best.from ? d : best), null);
      for (let i = fact.n + 1; i < facts.length && facts[i].from < fact.to; i += 1) if (isKind(facts[i].kind, "date") && facts[i].to <= fact.to && fullDate(facts[i].value)) { fact.date = facts[i]; break; }
    }
  }

  /* Join the core's own due dates, found by their place in the text, to the deadlines. */
  function dateDeadlines(facts, timeline) {
    const rows = new Map((Array.isArray(timeline) ? timeline : []).map((r) => [`${r.start}:${r.end}`, r]));
    return new Map(facts.filter((f) => isKind(f.kind, "deadline") && rows.has(`${f.start}:${f.end}`)).map((f) => [f, rows.get(`${f.start}:${f.end}`)]));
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

  /* Plain text separates paragraphs with a blank line. A file reader ends each with one line break. */
  function paragraphs(text, lines = false) {
    const list = [];
    const pattern = lines ? /[^\r\n]+/g : /[^\r\n]+(?:\r?\n[^\r\n]+)*/g;
    for (let m; (m = pattern.exec(text));) if (m[0].trim()) list.push({ from: m.index, to: m.index + m[0].length, start: m.index + m[0].search(/\S/), clause: null, page: /^\s*(-?\s*\d{1,3}\s*-?|Source: .*\d{4})\s*$/.test(m[0]) });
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
    if (fact.timed && fact.timed.needs_event) return { fixed: null, name: clean(fact.timed.event) };
    if (fact.date) return { fixed: fullDate(fact.date.value), name: showDate(fact.date.value) };
    const linked = fact.out.find((l) => l.kind === "anchored_to" && fullDate(l.fact.value));
    if (linked) return { fixed: fullDate(linked.fact.value), name: showDate(linked.fact.value) };
    const event = fact.out.find((l) => l.kind === "anchored_to");
    return { fixed: null, name: clean(String(fact.attributes.anchor || part(fact, "trigger") || (event && titleOf(event.fact)) || "")) || `the event in “${clip(clean(fact.text), 60)}”` };
  }

  /* -1 counts back from the event, 1 counts forward, 0 is not stated. */
  function direction(fact) {
    if (fact.attributes.direction === "notice") return 0;
    if (fact.attributes.direction) return fact.attributes.direction === "before" ? -1 : 1;
    const back = /\b(before|prior|in advance|preceding)\b/i.test(fact.text), on = /\b(after|within|from|following|of)\b/i.test(fact.text);
    return back ? (/\b(after|following)\b/i.test(fact.text) ? 0 : -1) : on ? 1 : 0;
  }

  /* A plug-in's own value may hold a period or date one level down. */
  function timeOf(value) {
    if (!value || ["duration", "date"].includes(value.type)) return value;
    return Object.values(value).find((v) => v && ["duration", "date"].includes(v.type)) || value;
  }

  /* Returns {date} when the contract gives enough to work one out, otherwise {why}. */
  function due(fact, eventDate, timed = fact.timed) {
    if (timed && timed.date) return { date: parseDay(timed.date), fixed: true, timed };
    /* When only the event is unknown, a simple count still helps where the core is not running. */
    if (timed && !timed.needs_event) return { why: timed.repeats ? "Repeats, so it has a date for each period" : timed.missing ? timed.missing[0].toUpperCase() + timed.missing.slice(1) : "No date" };
    const value = timeOf(fact.value);
    const own = fullDate(value) || (fact.date && (!value || value.type !== "duration") ? fullDate(fact.date.value) : null);
    if (own) return { date: own, fixed: true };
    if (value && value.type === "date") return { why: "Only part of a date is given" };
    if (!value || value.type !== "duration") return { why: "No fixed number of days" };
    if (["second", "minute", "hour"].includes(value.unit)) return { why: "Counted in " + value.unit + "s" };
    if (fact.attributes.direction === "notice") return { why: "A notice period, so it depends on when notice is given" };
    const sign = direction(fact);
    if (!sign) return { why: "Not clear whether it runs before or after the event" };
    const start = anchorOf(fact).fixed || eventDate;
    if (!start) return { why: "Needs a start date" };
    const date = shift(start, value, sign);
    return date ? { date, fixed: Boolean(anchorOf(fact).fixed), rule: `${showValue(value)} ${sign < 0 ? "before" : "after"} ` } : { why: "Cannot be counted" };
  }

  /* Set real output beside the sample facts, for the kinds that were run. */
  function compare(real, sample, kinds) {
    const covered = new Set(kinds.map(groupOf));
    const usable = (doc) => doc.facts.filter((f) => covered.has(f.group) && !isClause(f) && !isTopic(f) && !isMention(f));
    const ours = usable(real), theirs = usable(sample);
    const shared = (a, b) => (a.group === b.group ? Math.max(0, Math.min(a.to, b.to) - Math.max(a.from, b.from)) : 0);
    const size = (f) => f.to - f.from;
    return {
      total: theirs.length,
      /* A term, a reference or a check may be marked by its name alone on one side and by its sentence on the other. */
      missed: theirs.filter((s) => !ours.some((r) => shared(r, s) * 2 >= (["term", "ref", "check"].includes(s.group) ? Math.min(size(r), size(s)) : size(s)))),
      extra: ours.filter((r) => !theirs.some((s) => shared(r, s) * 2 >= Math.min(size(r), size(s)))),
    };
  }

  /* Join a comparison to both versions. As with facts, a change whose words do not match the text is refused. */
  function loadChanges(oldText, newText, result) {
    if (!result || !Array.isArray(result.changes)) throw new Error("This is not a comparison result: it has no list of changes.");
    if (result.offset_unit !== undefined && result.offset_unit !== "codepoint") throw new Error("The positions in this comparison are not Unicode code points.");
    const texts = { old: [oldText, toUnits(oldText)], new: [newText, toUnits(newText)] };
    const changes = [], refused = [];
    const side = (which, raw) => {
      if (!raw || raw.start === null || raw.start === undefined) return raw && raw.clause ? { clause: raw.clause, words: null } : null;
      const [text, units] = texts[which];
      if (!Number.isInteger(raw.start) || !Number.isInteger(raw.end) || raw.start < 0 || raw.start > raw.end || raw.end > units.length) return undefined;
      const from = units.at(raw.start), to = units.at(raw.end);
      if (text.slice(from, to) !== raw.text) return undefined;
      /* The words around the change, kept inside its clause. */
      const c = raw.clause && Number.isInteger(raw.clause.start) && raw.clause.start >= 0 && raw.clause.end <= units.length ? raw.clause : null;
      const left = Math.max(c ? units.at(c.start) : 0, from - 90), right = Math.max(to, Math.min(c ? units.at(c.end) : text.length, to + 90));
      const before = text.slice(left, from).replace(/\s+/g, " "), after = text.slice(to, right).replace(/\s+/g, " ");
      return { clause: raw.clause || null, from, to, words: clip(clean(raw.text), 600), before: (c && left > units.at(c.start) ? "…" : "") + before, after: after + (c && right < units.at(c.end) ? "…" : "") };
    };
    for (const raw of result.changes) {
      const before = side("old", raw.old), after = side("new", raw.new);
      if (before === undefined || after === undefined) { refused.push(raw); continue; }
      changes.push({ kind: String(raw.kind), direction: raw.direction, summary: String(raw.summary || words(raw.kind)), before, after, about: typeof raw.about === "string" ? raw.about : null, importance: typeof raw.importance === "number" ? raw.importance : null, effects: Object.entries(raw.effects || {}).filter(([, e]) => e === "better" || e === "worse"), level: raw.substantive === false ? "same" : raw.explained === false ? "check" : "change" });
    }
    return { changes, refused };
  }

  /* Join a review to the text. A point is refused when any of its quotes does not match. */
  function loadReview(text, review) {
    if (review && review.failed) return { failed: true };
    if (!review || !Array.isArray(review.points)) return null;
    if (review.offset_unit !== undefined && review.offset_unit !== "codepoint") return null;
    const units = toUnits(text), refused = [];
    const join = (list) => (Array.isArray(list) ? list : []).flatMap((raw) => {
      const quotes = Array.isArray(raw.quotes) ? raw.quotes : [];
      const good = quotes.every((q) => Number.isInteger(q.start) && Number.isInteger(q.end) && q.start >= 0 && q.start < q.end && q.end <= units.length && text.slice(units.at(q.start), units.at(q.end)) === q.text);
      if (!good) { refused.push(raw); return []; }
      return [{ title: String(raw.title), why: String(raw.why || ""), group: String(raw.group_title || words(raw.group)), quotes: quotes.map((q) => ({ from: units.at(q.start), to: units.at(q.end), text: clean(q.text), clause: q.clause ? String(q.clause) : "" })) }];
    });
    return { points: join(review.points), doubtful: join(review.doubtful), notChecked: (Array.isArray(review.not_checked) ? review.not_checked : []).map(String), refused };
  }

  /* What matters most comes first. For a party, what makes it worse off goes up, then what helps it. */
  function rankChanges(changes, party = "") {
    const weight = (c) => {
      const effect = (c.effects.find(([name]) => name === party) || [])[1];
      return (c.level === "same" ? -1 : 0) + (c.importance ?? 0) + (effect === "worse" ? 0.3 : effect === "better" ? 0.1 : 0);
    };
    return [...changes].sort((a, b) => weight(b) - weight(a));
  }

  function matches(fact, query) {
    if (!query) return true;
    const hay = [fact.text, titleOf(fact), kindName(fact.kind), showValue(fact.value), ...Object.values(fact.attributes)].join(" ").toLowerCase().replace(/\s+/g, " ");
    return query.toLowerCase().split(/\s+/).filter(Boolean).every((word) => hay.includes(word));
  }

  const Explorer = { GROUPS, words, isKind, isClause, isTopic, isMention, groupOf, linkName, toUnits, showValue, showDate, clean, clip, titleOf, part, kindName, load, dateDeadlines, segments, paragraphs, parseDay, isoDay, shift, anchorOf, due, compare, showFormula, matches, loadChanges, rankChanges, loadReview };
  globalThis.Explorer = Explorer;
  if (typeof module !== "undefined") module.exports = Explorer;
}
