"use strict";
{
  const X = globalThis.Explorer;
  const $ = (id) => document.getElementById(id);
  /* Build elements with text nodes only: contract text and results are never treated as markup. */
  const h = (tag, props, ...children) => {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else if (key in node && typeof value !== "string") node[key] = value;
      else node.setAttribute(key, value);
    }
    node.append(...children.flat(3).filter((c) => c !== null && c !== undefined && c !== false && c !== ""));
    return node;
  };
  /* replaceChildren that takes nested lists and skips blanks, as h does. */
  const fill = (node, ...children) => node.replaceChildren(...children.flat(3).filter((c) => c !== null && c !== undefined && c !== false && c !== ""));
  const wide = matchMedia("(min-width: 900px)");
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const samples = JSON.parse($("samples").textContent);
  const opened = [];
  const state = { doc: null, picked: null, off: new Set(), query: "", group: "", floor: 0, who: "", start: X.isoDay(new Date()), events: new Map(), engine: false, comparer: false, dater: false, reads: [], install: {}, level: "", order: "rank", trail: [], lit: [] };

  const remember = (key, value) => { try { localStorage.setItem("explorer:" + key, value); } catch { /* private mode */ } };
  const recall = (key) => { try { return localStorage.getItem("explorer:" + key); } catch { return null; } };
  const count = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
  const score = (fact) => (typeof fact.confidence === "number" ? Math.round(fact.confidence * 100) + "%" : null);
  const section = (number) => (/^[A-Z][a-z]/.test(number) ? String(number) : `Section ${number}`);
  const place = (fact) => {
    const at = sectionOf(fact), page = state.doc.pages.findLast((p) => p.from <= fact.from);
    return page ? dots(at, `page ${page.number}`) : at;
  };
  const sectionOf = (fact) => {
    const { clause } = fact;
    if (!clause) return !state.doc.clauses.length ? "" : state.doc.clauses[0].from > fact.from ? "Opening paragraphs" : "Outside the numbered sections";
    const { number } = clause.attributes;
    return number ? section(number) : X.titleOf(clause);
  };
  const dots = (...parts) => parts.filter(Boolean).join(" · ");
  const depthOf = (clause) => Math.min(6, Math.max(1, Math.trunc(Number(clause && clause.attributes.depth)) || 1));
  const factsOf = (mark) => mark.dataset.ids.split(" ").map((n) => state.doc.facts[n]);
  const longDate = (d) => d.toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
  const shown = (fact) => !X.isClause(fact) && !X.isTopic(fact) && !state.off.has(fact.group);
  const linked = (fact, kind) => fact.out.filter((l) => l.kind === kind).map((l) => l.fact);

  /* ---- Loading ---- */

  function all() { return [...samples, ...opened]; }

  function show(entry, real = false) {
    const doc = X.load(entry.text, real ? entry.live : entry.result, entry.lines);
    doc.entry = entry;
    const units = entry.pages && entry.pages.length ? X.toUnits(entry.text) : null;
    const at = entry.doubtful && entry.doubtful.length ? units || X.toUnits(entry.text) : null;
    doc.doubts = (entry.doubtful || []).map(([start, end]) => ({ from: at.at(start), to: at.at(end), doubt: true }));
    doc.pages = (entry.pages || []).map(([start, number]) => ({ from: units.at(start), number }));
    doc.run = real ? entry.live.run : null;
    doc.review = X.loadReview(entry.text, (real ? entry.live : entry.result).review);
    state.lit = [];
    $("mode").hidden = !entry.live;
    for (const b of $("mode").children) b.setAttribute("aria-pressed", String((b.dataset.mode === "real") === real));
    state.doc = doc;
    doc.key = entry.key;
    state.picked = null;
    state.trail = [];
    state.who = "";
    state.level = ""; state.order = "rank";
    state.query = ""; state.group = ""; state.floor = 0;
    state.events.clear();
    $("card").hidden = true;
    document.body.classList.remove("picked");
    $("panel").inert = false;
    $("tabs").inert = false;
    $("contract").value = entry.key;
    $("summary").textContent = entry.result.sample ? entry.result.sample.summary : "";
    const tally = doc.facts.filter((f) => !X.isClause(f) && !X.isMention(f)).length;
    const verdict = doc.refused.length
      ? `${count(doc.refused.length, "fact")} left out because the quote does not match the text. `
      : `All ${doc.facts.length} quotes match the text exactly. `;
    fill($("label"), doc.run ? h("b", { class: "real" }, "Real extractor output") : doc.sample ? h("b", {}, "Sample written by Claude, not extractor output") : `${count(tally, "fact")} ${entry.found ? "found by the extractor on this computer" : "from your extraction result"}`, doc.refused.length ? h("b", {}, `, ${doc.refused.length} left out`) : null, doc.issues.length ? h("b", {}, ", some extractors reported problems") : null, (entry.notes || []).length ? h("b", {}, `, ${count(entry.notes.length, "note")} about the file`) : null);
    fill($("origin"), doc.run ? `Covers ${doc.run.covers} so far. Found by ${doc.run.extractors.join(", ")} (${doc.run.source}, run ${doc.run.date}). ${doc.facts.some(score) ? "Confidence is shown where it has been measured." : "No confidence has been measured yet."} ` : null,
    doc.sample ? "Claude, an AI model, read the contract and wrote these facts for the demo. No lawyer has checked them, and the confidence numbers are only illustrative. " : null, verdict,
    doc.blockLinks ? `${count(doc.blockLinks, "link")} to parts of the original file not shown. ` : "", doc.brokenLinks ? `${count(doc.brokenLinks, "link")} left out because one end is missing. ` : "",
    doc.issues.map((i) => `Problem in ${i.extractor_id || "the engine"}: ${i.message || i.code}. `),
    (entry.notes || []).join(" ") + " ", doc.doubts.length ? `${count(doc.doubts.length, "word")} of the scan ${doc.doubts.length === 1 ? "was" : "were"} hard to read and may be wrong. A dotted red line marks them. ` : "",
    entry.result.sample ? `Source: ${entry.result.sample.source}, from the Contract Understanding Atticus Dataset (CUAD) v1 by The Atticus Project, whose own licence is CC BY 4.0. Changed here: signatories’ names, email addresses and phone numbers are masked.` : "");
    $("jump").replaceChildren(h("option", { value: "" }, doc.clauses.length ? "Go to section…" : "No sections found"),
      ...doc.clauses.map((c) => h("option", { value: c.id }, "\u2003".repeat(depthOf(c) - 1) + X.titleOf(c))));
    drawChips(); drawPaper(); drawStrip(); drawPanels();
    $("text").scrollTop = 0;
    remember("contract", entry.key);
  }

  function fillPicker() {
    $("contract").replaceChildren(...all().map((s) => h("option", { value: s.key }, s.title)));
  }

  /* ---- Text ---- */

  function drawChips() {
    const totals = new Map();
    for (const f of state.doc.facts) if (!X.isClause(f) && !X.isTopic(f) && !X.isMention(f)) totals.set(f.group, (totals.get(f.group) || 0) + 1);
    $("chips").replaceChildren(...X.GROUPS.filter((g) => totals.has(g.id)).map((g) => h("button", {
      type: "button", "data-g": g.id, "aria-pressed": String(!state.off.has(g.id)),
      onclick: (e) => {
        state.off.has(g.id) ? state.off.delete(g.id) : state.off.add(g.id);
        e.currentTarget.setAttribute("aria-pressed", String(!state.off.has(g.id)));
        keepPlace(drawPaper); drawStrip();
      },
    }, `${g.name} ${totals.get(g.id)}`)));
  }

  function keepPlace(redraw) {
    const box = $("text"), y = box.scrollTop;
    redraw();
    box.scrollTop = y;
  }

  function markFor(part, ends) {
    const real = part.facts.filter((f) => !f.doubt && !f.lit);
    const facts = real.filter(shown);
    const words = state.doc.text.slice(part.from, part.to);
    const plain = part.facts.some((f) => f.doubt) ? h("span", { class: "doubt", title: "Probably misread in the scan" }, words) : words;
    const text = part.facts.some((f) => f.lit) ? h("span", { class: "lit", "data-from": String(part.from) }, plain) : plain;
    const bold = state.doc.headings && real.some(X.isClause);
    if (!facts.length) return bold ? h("b", {}, text) : text;
    const classes = new Set();
    let fill = null;
    for (const f of facts) {
      if (f.group === "duty") classes.add("line");
      else if (f.group === "check") classes.add("wave");
      else if (f.kind === "term.definition") classes.add("def");
      else if (X.isMention(f)) classes.add("dots");
      else if (!fill) { fill = f; classes.add("fill"); }
    }
    if (classes.has("wave")) classes.delete("line");
    const best = facts[0];
    const mark = h("mark", { class: [...classes].join(" "), "data-g": (fill || best).group, "data-ids": facts.map((f) => f.n).join(" ") }, bold ? h("b", {}, text) : text);
    /* One tab stop per fact, on its first piece. Repeated names are reachable from the fact they belong to. */
    const first = facts.find((f) => f.from === part.from && !X.isMention(f));
    if (first) { mark.tabIndex = 0; mark.setAttribute("role", "button"); mark.setAttribute("aria-label", `${X.kindName(first.kind)}: ${X.titleOf(first)}. ${X.clean(words)}`); }
    for (const f of ends.get(part.to) || []) {
      if (!shown(f) || X.isMention(f) || typeof f.confidence !== "number" || !facts.includes(f)) continue;
      if ($("scores").checked) mark.append(h("sup", { "data-g": f.group, "aria-hidden": "true" }, String(Math.round(f.confidence * 100))));
      else if (f.confidence < 0.75) mark.append(h("sup", { "data-g": f.group, title: "Low confidence", "aria-hidden": "true" }, "?"));
    }
    return mark;
  }

  function drawPaper() {
    const { doc } = state;
    const ends = new Map();
    for (const f of doc.facts) if (ends.has(f.to)) ends.get(f.to).push(f); else ends.set(f.to, [f]);
    let live = [], next = 0;
    const pieces = doc.paragraphs.map((p) => {
      live = live.filter((f) => f.to > p.from);
      for (; next < doc.facts.length && doc.facts[next].from < p.to; next += 1) live.push(doc.facts[next]);
      const extra = [...doc.doubts, ...state.lit].filter((d) => d.from < p.to && d.to > p.from);
      const parts = X.segments(extra.length ? [...live, ...extra].sort((a, b) => a.from - b.from) : live, p.from, p.to);
      return h("p", { class: p.page && "page", "data-d": String(Math.min(3, depthOf(p.clause))) }, parts.map((part) => markFor(part, ends)));
    });
    $("paper").classList.toggle("lines", Boolean(doc.entry.lines));
    $("paper").replaceChildren(...pieces);
    paint();
  }

  function paint() {
    const id = state.picked && String(state.picked.n);
    const near = new Set(state.picked ? [...state.picked.out, ...state.picked.in].filter((l) => !X.isMention(l.fact)).map((l) => String(l.fact.n)) : []);
    for (const mark of document.querySelectorAll("#paper mark")) {
      const ids = mark.dataset.ids.split(" ");
      mark.classList.toggle("on", ids.includes(id));
      mark.classList.toggle("near", !ids.includes(id) && near.has(ids[0]) && !mark.classList.contains("line"));
    }
  }

  /* The whole contract as one strip: one lane per kind of fact. */
  function drawStrip() {
    const lanes = ["party", "duty", "time", "money", "check"];
    const total = state.doc.text.length || 1;
    $("strip").replaceChildren(...state.doc.facts.filter((f) => lanes.includes(f.group) && shown(f) && !X.isMention(f)).map((f) => h("i", {
      style: `left:${(f.from / total) * 100}%;top:${lanes.indexOf(f.group) * 20}%;width:max(2px,${((f.to - f.from) / total) * 100}%);background:var(--${f.group})`,
    })), h("span", { id: "window" }));
    moveWindow();
  }

  function visibleRange() {
    const box = $("text").getBoundingClientRect();
    const top = Math.max(box.top, $("tools").getBoundingClientRect().bottom);
    const paragraphs = [...$("paper").children], bounds = state.doc.paragraphs;
    let from = null, to = 0;
    paragraphs.forEach((p, i) => {
      const r = p.getBoundingClientRect();
      if (r.bottom < top || r.top > box.bottom || !r.height) return;
      const at = (y) => bounds[i].from + (bounds[i].to - bounds[i].from) * Math.min(1, Math.max(0, (y - r.top) / r.height));
      if (from === null) from = at(top);
      to = at(box.bottom);
    });
    return [from || 0, to];
  }

  function moveWindow() {
    const box = $("window");
    if (!box || !$("text").offsetParent) return;
    const [from, to] = visibleRange(), total = state.doc.text.length || 1;
    box.style.left = (from / total) * 100 + "%";
    box.style.width = Math.max(1, ((to - from) / total) * 100) + "%";
  }

  function scrollToFact(fact) {
    let node = [...document.querySelectorAll("#paper mark")].find((m) => m.dataset.ids.split(" ").includes(String(fact.n)));
    if (!node) {
      const i = state.doc.paragraphs.findIndex((p) => p.from <= fact.from && fact.from < p.to);
      node = $("paper").children[i];
    }
    if (node) scrollToNode(node);
  }

  function scrollToNode(node) {
    const box = $("text");
    const gap = $("tools").offsetHeight + 24;
    const move = node.getBoundingClientRect().top - box.getBoundingClientRect().top - gap;
    /* Glide to something close by; a long glide through the contract is only a delay. */
    box.scrollTo({ top: box.scrollTop + move, behavior: calm.matches || Math.abs(move) > box.clientHeight ? "auto" : "smooth" });
  }

  /* ---- Selected fact ---- */

  function pick(fact, { scroll = true, focus = true } = {}) {
    if (!state.picked) state.opener = document.activeElement;
    state.picked = fact;
    if (state.lit.length) { state.lit = []; keepPlace(drawPaper); }
    const hash = "#f-" + encodeURIComponent(fact.id);
    if (location.hash !== hash) { state.quiet = true; location.hash = hash; }
    if (state.off.has(fact.group)) { state.off.delete(fact.group); drawChips(); drawPaper(); drawStrip(); }
    document.body.classList.add("picked");
    drawCard(fact);
    paint();
    if (scroll) scrollToFact(fact);
    /* What the card covers cannot be reached until it closes. */
    $("panel").inert = wide.matches;
    $("tabs").inert = !wide.matches;
    if (focus) $("card").focus({ preventScroll: true });
  }

  function unpick() {
    const last = state.picked;
    state.picked = null;
    $("panel").inert = false;
    $("tabs").inert = false;
    state.trail = [];
    $("card").hidden = true;
    document.body.classList.remove("picked");
    $("card").classList.remove("tall");
    paint();
    history.replaceState(null, "", location.pathname + location.search);
    const mark = last && [...document.querySelectorAll("#paper mark[tabindex]")].find((m) => factsOf(m).includes(last));
    const back = state.opener && state.opener.isConnected && state.opener !== document.body && state.opener.offsetParent ? state.opener : mark;
    if (back) back.focus({ preventScroll: true });
  }

  function follow(fact) { state.trail.push(state.picked); pick(fact); $("card").scrollTop = 0; }

  function linkCard(fact) {
    const amount = fact.kind === "term.definition" ? fact.attributes.meaning : fact.kind === "party" ? fact.attributes.role : X.clip(X.clean(fact.text), 90);
    return h("button", { type: "button", class: "item", "data-g": fact.group, onclick: () => follow(fact) },
      h("strong", {}, X.titleOf(fact)), h("small", {}, dots(X.kindName(fact.kind), place(fact), amount)));
  }

  function useCard(fact) {
    const { text } = state.doc;
    const from = Math.max(0, fact.from - 45), to = Math.min(text.length, fact.to + 45);
    return h("button", { type: "button", class: "item", "data-g": fact.group, onclick: () => follow(fact) },
      "…" + text.slice(from, fact.from).replace(/\s+/g, " "), h("strong", {}, X.clean(fact.text)), text.slice(fact.to, to).replace(/\s+/g, " ") + "…", h("small", {}, place(fact)));
  }

  function misread(fact) {
    const found = state.doc.doubts.filter((d) => d.from < fact.to && d.to > fact.from).map((d) => X.clean(state.doc.text.slice(d.from, d.to)));
    return found.length > 0 && h("p", { class: "warn" }, `Check the original: the scan was hard to read at “${X.clip(found.join("”, “"), 160)}”.`);
  }

  function drawCard(fact) {
    const card = $("card");
    const a = fact.attributes;
    const target = X.isMention(fact) && fact.out.length === 1 ? fact.out[0].fact : null;
    const rows = [];
    const add = (name, value) => { if (value !== undefined && value !== null && value !== "" && value !== false) rows.push(h("dt", {}, name), h("dd", {}, value)); };
    const about = target ? target.attributes : a;
    const title = X.titleOf(fact);
    const value = X.showValue(fact.value);
    if (value && value !== title && !target && !X.isClause(fact) && !X.isTopic(fact) && fact.value.type !== "deadline.event_period" && !fact.value.type.startsWith("terms.")) add("Value", value);
    const known = { meaning: "Meaning", label: "What it is", condition: "When", role: "Role", entity_type: "Type", jurisdiction: "Formed in", expression: "Worked out as", anchor: "Clock starts", purpose: "Probably about (a guess)" };
    for (const [key, name] of Object.entries(known)) if (about[key] !== title) add(name, about[key]);
    const quiet = new Set([...Object.keys(known), "message", "short", "term", "action", "title", "number", "depth", "direction", "redacted", "form", "limited", "currency_basis", "blank", "mention"]);
    for (const [key, v] of Object.entries(about)) if (!quiet.has(key) && v !== null) add(X.words(key), String(v));
    for (const p of target ? [] : fact.parts) add(X.words(p.role), X.clip(p.text, 200));
    if (X.isKind(fact.kind, "deadline")) {
      const result = X.due(fact, null);
      if (result.date && result.rule) add("Falls on", longDate(result.date));
    }
    const s = score(fact);
    if (!X.isMention(fact)) add("Confidence", s ? h("span", {}, h("meter", { min: "0", max: "1", low: "0.75", high: "0.9", optimum: "1", value: String(fact.confidence), "aria-hidden": "true" }), s, state.doc.sample ? " (sample number)" : "") : "Not measured yet");

    const groups = new Map();
    const put = (kind, outward, other) => {
      const name = X.linkName(kind, outward);
      groups.set(name, [...(groups.get(name) || []), other]);
    };
    for (const l of fact.out) put(l.kind, true, l.fact);
    for (const l of fact.in) put(l.kind, false, l.fact);
    if (X.isClause(fact)) {
      const inside = state.doc.facts.filter((f) => f.clause === fact && !X.isMention(f));
      if (inside.length) groups.set("In this section", inside);
    }
    const siblings = state.doc.facts.filter((f) => f !== fact && !X.isClause(f) && !X.isTopic(f) && !X.isMention(f) && f.from < fact.to && f.to > fact.from && ![...fact.out, ...fact.in].some((l) => l.fact === f));
    if (siblings.length) groups.set("In the same words", siblings);

    const map = [...groups].map(([name, list]) => {
      const uses = list.every(X.isMention);
      const heading = h("h3", {}, uses ? `${name} ${count(list.length, "time")}` : name);
      const cards = list.map(uses ? useCard : linkCard);
      if (cards.length <= 4) return [heading, ...cards];
      return [heading, ...cards.slice(0, uses ? 1 : 3), h("details", {}, h("summary", {}, `Show ${cards.length - (uses ? 1 : 3)} more`), ...cards.slice(uses ? 1 : 3))];
    });
    const p = fact.provenance || {};
    fill(card,
      h("div", { class: "top", "data-g": fact.group },
        state.trail.length > 0 && h("button", { type: "button", onclick: () => { const last = state.trail.pop(); pick(last); } }, "Back"),
        h("em", {}, X.kindName(fact.kind)),
        !wide.matches && h("button", { type: "button", onclick: (e) => { const tall = card.classList.toggle("tall"); e.currentTarget.textContent = tall ? "Less" : "More"; } }, card.classList.contains("tall") ? "Less" : "More"),
        h("button", { type: "button", onclick: unpick }, "Close")),
      h("h2", {}, title),
      a.message && h("p", {}, String(a.message)),
      misread(fact),
      h("blockquote", {}, X.clean(fact.text), h("footer", {}, dots(place(fact), state.doc.doubts.length ? "matches the text read from the scan" : "matches the contract word for word"))),
      !wide.matches && document.body.dataset.view !== "text" && h("button", { type: "button", class: "main", onclick: () => { view("text"); drawCard(fact); scrollToFact(fact); card.focus({ preventScroll: true }); } }, "See it in the contract"),
      h("dl", {}, rows),
      map.length > 0 && h("div", { class: "map" }, map),
      h("details", {}, h("summary", {}, "Where this came from"),
        h("dl", {}, [["Produced by", p.extractor_id === "sample.hand" ? "Claude, for this sample" : p.extractor_id === "sample.links" ? "A simple name match, for this sample" : [p.extractor_id, p.extractor_version].filter(Boolean).join(" ")], ["Rule", p.rule_id], ["Kind", fact.kind], ["Position", `${fact.start} to ${fact.end}`], ["Id", fact.id]].filter((r) => r[1]).flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]))),
    );
    card.hidden = false;
  }

  /* ---- Duties: who owes what to whom, in contract order ---- */

  /* Long lists arrive a page at a time, so a 300-page contract still opens quickly on a phone. */
  const PAGE = 150;
  function pages(box, list, row) {
    let done = 0;
    const more = h("button", { type: "button", onclick: () => { const first = box.children[done]; add(); if (first) box.children[done > PAGE ? done - PAGE : 0].focus({ preventScroll: true }); } }, "Show more");
    const add = () => {
      more.remove();
      box.append(...list.slice(done, done + PAGE).map(row));
      done += PAGE;
      if (done < list.length) { more.textContent = `Show more (${list.length - done} left)`; box.append(more); }
    };
    box.replaceChildren();
    add();
  }

  const trouble = () => (state.doc.issues.length ? " Some extractors reported problems, so facts may be missing." : "");

  /* Who, the verb and the act, for one duty. */
  function dutyWords(f, both) {
    const { who } = f;
    /* "Neither party must not" would say the opposite of the contract. */
    const denied = f.wording && /\b(no|neither|none)\b/i.test(f.wording.subject);
    const verb = X.isKind(f.kind, "prohibition") ? [denied ? "may" : "must not", "no"] : X.isKind(f.kind, "obligation") ? ["must", ""] : X.isKind(f.kind, "exemption") ? ["need not", "may"] : X.isKind(f.kind, "consequence") ? ["will", ""] : ["may", "may"];
    if (f.wording && f.wording.verb) verb[0] = denied ? f.wording.verb.replace("must not", "may") : f.wording.verb;
    const names = (f.wording && f.wording.subject) || (both ? "Both" : who.map((p) => p.name).join(", ") || X.clip(X.part(f, "actor"), 50) || "No party named:");
    const a = f.attributes.action || (X.part(f, "action") && X.titleOf(f));
    return { names, verb, a: a ? (f.attributes.action ? a.charAt(0).toLowerCase() + a.slice(1) : a) : "… “" + X.clip(X.clean(f.text), 120) + "”" };
  }

  const dutyLine = (f) => { const { names, verb, a } = dutyWords(f, f.who.length > 1 && f.who.length === state.doc.parties.length); return `${names} ${verb[0]} ${a}`; };

  function drawDuties() {
    const { parties } = state.doc;
    const duties = state.doc.facts.filter((f) => f.group === "duty");
    const pair = parties.length === 2 ? parties : [];
    const box = h("div");
    const row = (f) => {
      const { who, toward } = f;
      const both = pair.length > 0 && pair.every((p) => who.includes(p));
      const side = both ? "both" : pair[1] && who.includes(pair[1]) ? "right" : "";
      const { names, verb, a } = dutyWords(f, both);
      const when = f.attributes.condition || X.part(f, "condition");
      const tags = [...linked(f, "has_deadline"), ...linked(f, "has_amount"), ...f.parts.filter((p) => p.role === "timing").map((p) => ({ group: "time", text: p.text }))];
      const tagText = (t) => (t.group === "time" ? X.clip(X.clean(t.text), 60) : X.titleOf(t) + (t.kind === "formula" ? ": " + (t.attributes.expression || "") : ""));
      return h("button", { type: "button", class: `step ${side} ${!toward.length && !both ? "one" : ""}`, onclick: () => { state.trail = []; pick(f); } },
        h("span", { class: "do" }, names, " ", h("em", { class: verb[1] }, verb[0]), " ", a),
        pair.length > 0 && h("span", { class: "arrow", "aria-hidden": "true" }),
        h("small", {}, place(f), " ", tags.map((t) => h("span", { class: "tag", "data-g": t.group }, tagText(t))), when ? h("span", { style: "display:block" }, "When: " + X.clip(when, 120)) : null));
    };
    const list = () => pages(box, duties.filter((f) => !state.who || X.isKind(f.kind, state.who) || (state.who === "permission" && X.isKind(f.kind, "right"))), row);
    fill($("duties"),
      h("h2", {}, "Who owes what"),
      duties.length ? h("div", { class: "pick", role: "group", "aria-label": "Kind of duty" }, [["", "All"], ["obligation", "Must"], ["prohibition", "Must not"], ["permission", "May"]].map(([id, name]) => h("button", {
        type: "button", "aria-pressed": String(state.who === id),
        onclick: (e) => { state.who = id; for (const b of e.currentTarget.parentNode.children) b.setAttribute("aria-pressed", String(b === e.currentTarget)); list(); },
      }, name))) : h("p", { class: "soft" }, "This result has no duties or rights." + trouble()),
      pair.length && duties.length ? h("div", { class: "sides" }, pair.map((p) => h("b", {}, p.name, h("small", {}, p.role)))) : null,
      box);
    list();
  }

  /* ---- Dates ---- */

  /* A bare date says little by itself, so show the words around it. */
  function around(f) {
    const { text } = state.doc;
    const before = X.clean(text.slice(Math.max(0, f.from - 60), f.from).replace(/^\S*\s/, "").split(/[.;]\s|\n\s*\n/).pop());
    return `${before} ${X.clean(f.text)}`.trim();
  }

  const MEANING = { latest: "Latest day", earliest: "Earliest day" };

  function drawDates() {
    const held = new Set(state.doc.facts.map((f) => f.date).filter(Boolean));
    const timed = state.doc.facts.filter((f) => X.isKind(f.kind, "deadline") || (X.isKind(f.kind, "date") && f.value && !held.has(f)));
    const isDeadline = (f) => X.isKind(f.kind, "deadline");
    /* "Monthly in arrears" and "at the Closing" say when money is paid, though there is nothing to count. */
    const inDeadline = (f) => state.doc.facts.some((d) => isDeadline(d) && d.from <= f.from && d.to >= f.to);
    const payTimes = state.doc.facts.filter((f) => f.attributes.role === "payment" && !isDeadline(f) && ["recurrence", "period.event"].some((k) => X.isKind(f.kind, k)) && !inDeadline(f));
    const events = [...new Set(timed.filter((f) => isDeadline(f) && (f.timed ? f.timed.needs_event : X.due(f, null).why === "Needs a start date")).map((f) => X.anchorOf(f).name))];
    const dateOf = (name) => (state.events.has(name) ? state.events.get(name) : state.start);
    const eventDate = (name) => X.parseDay(dateOf(name));
    const { doc } = state;
    /* On this computer the core counts from the event dates too, with holidays and its doubts. */
    const live = Boolean(state.dater && doc.dated);
    let counted = null, asked = 0;
    const recount = async () => {
      if (!live) return;
      const mine = (asked += 1);
      /* The core looks events up by the contract's exact words, which may hold line breaks. */
      const known = Object.fromEntries(timed.filter((f) => f.timed && f.timed.needs_event && dateOf(X.anchorOf(f).name)).map((f) => [f.timed.event, dateOf(X.anchorOf(f).name)]));
      const reply = await send("api/dates", { text: doc.text, events: JSON.stringify(known), start: state.start }).catch(() => null);
      if (mine !== asked || state.doc !== doc) return;
      counted = reply && X.dateDeadlines(doc.facts, reply.timeline);
      list();
    };
    const today = X.parseDay(X.isoDay(new Date()));
    const gap = (d) => { const n = Math.round((d - today) / 864e5); return n === 0 ? "today" : n > 0 ? (n < 90 ? `in ${count(n, "day")}` : "") : (n > -90 ? `${count(-n, "day")} ago` : "passed"); };
    const open = (f) => () => { state.trail = []; pick(f); };
    const box = h("div"), rest = h("div");
    /* Only the lists are redrawn: replacing a date box would lose what is being typed in it. */
    const list = () => {
      const rows = [], loose = [];
      for (const f of timed) {
        const start = X.anchorOf(f), result = X.due(f, start.fixed ? null : eventDate(start.name), (counted && counted.get(f)) || f.timed);
        const sure = result.timed;
        const text = f.attributes.action || (f.duty && dutyLine(f.duty)) || (isDeadline(f) ? "" : f.attributes.label || around(f)) || X.clip(X.clean(f.text), 90);
        if (result.date) rows.push({ date: result.date, fact: f, text, doubts: sure ? sure.doubts : [], note: sure ? dots(`${sure.repeats ? "Repeats, next: " : ""}${MEANING[sure.meaning] || "On this day"} for “${X.clip(X.clean(f.text), 80)}”`) : result.rule ? (doc.dated ? "Simple count: " : "") + result.rule + start.name : isDeadline(f) ? "Fixed in the contract" : "Date in the contract" });
        else loose.push({ fact: f, text, why: result.why });
      }
      for (const f of payTimes) loose.push({ fact: f, text: around(f), why: "Says when money is paid" });
      rows.sort((a, b) => a.date - b.date);
      pages(box, rows, (r) => h("button", { type: "button", class: r.doubts.length ? "item due unsure" : "item due", "data-g": "time", onclick: open(r.fact) }, h("b", {}, longDate(r.date), h("small", {}, gap(r.date))), h("span", {}, h("strong", {}, r.text), h("small", {}, dots(r.note, place(r.fact))), r.doubts.length ? h("small", {}, `Doubtful: ${r.doubts.join("; ")}.`) : null)));
      const looseBox = h("div");
      pages(looseBox, loose, (r) => h("button", { type: "button", class: "item", "data-g": "time", onclick: open(r.fact) }, h("strong", {}, r.text), h("small", {}, dots(`“${X.clip(X.clean(r.fact.text), 80)}”`, r.why, place(r.fact)))));
      fill(rest, loose.length ? [h("h3", {}, "Without a countable date"), looseBox] : null, rows.length ? h("p", { class: "soft" }, live || rows.some((r) => r.doubts.length || r.fact.timed) ? "“Doubtful” says why the contract’s own words may not settle a date. In a check on 93 deadlines from real contracts, 60 of 61 dates without a doubt matched two AI readers, and 5 of 10 doubtful ones did. No person has checked those readers. " : "", live ? "" : "Dates counted on this page start from the day after the event, and business days skip weekends but not public holidays. ", "Check any date you rely on.") : null);
    };
    fill($("dates"),
      h("h2", {}, "When things are due"),
      timed.length || payTimes.length ? null : h("p", { class: "soft" }, "This result has no dates or deadlines." + trouble()),
      events.length ? h("p", {}, "Some deadlines start from an event. Set when it happens and the due dates follow. Every event starts as today, as an example.") : null,
      events.length ? h("details", { id: "events" }, h("summary", {}, `Set ${count(events.length, "event date")}`), events.map((name, i) => h("div", { class: "when" }, h("label", { for: "event-" + i }, name.charAt(0).toUpperCase() + name.slice(1)), h("input", { type: "date", id: "event-" + i, value: state.start, onchange: (e) => { state.events.set(name, e.currentTarget.value); list(); recount(); } })))) : null,
      box, rest);
    list();
    recount();
  }

  /* ---- All facts, and checks ---- */

  function factRow(f) {
    const extra = f.attributes.message || (f.attributes.label && f.attributes.label !== X.titleOf(f) ? f.attributes.label : null) || f.attributes.meaning || (X.isKind(f.kind, "reference") && f.out.length ? "Goes to " + f.out.map((l) => X.titleOf(l.fact)).join(", ") : null) || X.clip(X.clean(f.text), 110);
    return h("button", { type: "button", class: "item", "data-g": f.group, onclick: () => { state.trail = []; pick(f); } },
      h("em", {}, X.kindName(f.kind)), " ", h("strong", {}, X.titleOf(f)), h("small", {}, dots(String(extra), place(f), score(f) ? score(f) + " confident" : "Confidence not measured")));
  }

  function drawFactList() {
    const list = state.doc.facts.filter((f) => !X.isClause(f) && !X.isMention(f) && (!state.group || f.group === state.group) && (typeof f.confidence !== "number" || f.confidence * 100 >= state.floor) && X.matches(f, state.query));
    $("fact-count").textContent = count(list.length, "fact") + (state.floor > 0 ? `, ${state.floor}% confident or more, plus any not measured` : "");
    if (list.length) pages($("fact-list"), list, factRow); else fill($("fact-list"), h("p", {}, "Nothing matches. Try fewer words or a lower confidence."));
  }

  function drawFacts() {
    const have = new Set(state.doc.facts.filter((f) => !X.isClause(f)).map((f) => f.group));
    if (!have.has(state.group)) state.group = "";
    fill($("facts"),
      h("h2", {}, "Every fact"),
      h("label", { for: "search", class: "hide" }, "Search the facts"),
      h("input", { type: "search", id: "search", placeholder: "Search, such as “invoice” or “30 days”", value: state.query, oninput: (e) => { state.query = e.currentTarget.value; drawFactList(); } }),
      h("label", { for: "group", class: "hide" }, "Kind of fact"),
      h("select", { id: "group", onchange: (e) => { state.group = e.currentTarget.value; drawFactList(); } }, h("option", { value: "" }, "All kinds"), X.GROUPS.filter((g) => have.has(g.id)).map((g) => h("option", { value: g.id, selected: g.id === state.group }, g.name))),
      state.doc.facts.some((f) => typeof f.confidence === "number") && h("div", {}, h("label", { for: "floor" }, "Lowest confidence to show"), h("input", { type: "range", id: "floor", min: "0", max: "99", value: String(state.floor), oninput: (e) => { state.floor = Number(e.currentTarget.value); drawFactList(); } })),
      h("p", { class: "soft", id: "fact-count", role: "status" }), h("div", { id: "fact-list" }));
    drawFactList();
  }

  function drawComparison() {
    const { entry, run } = state.doc;
    const sample = X.load(entry.text, entry.result);
    const { total, missed, extra } = X.compare(state.doc, sample, run.kinds);
    const missedRow = (f) => h("button", { type: "button", class: "item", "data-g": f.group, onclick: () => { show(entry); pick(state.doc.byId.get(f.id)); } },
      h("em", {}, X.kindName(f.kind)), " ", h("strong", {}, X.titleOf(f)), h("small", {}, dots(`“${X.clip(X.clean(f.text), 110)}”`, f.clause ? section(f.clause.attributes.number) : "")));
    const lost = h("div"), found = h("div");
    pages(lost, missed, missedRow);
    pages(found, extra, factRow);
    const box = h("div");
    fill(box, h("h2", {}, "Real output against the sample"),
      h("p", {}, `The extractor found ${total - missed.length} of the ${count(total, "sample fact")} about ${run.covers}. This compares places in the text, not values. Claude wrote the sample by reading the contract, so either side can be wrong.`),
      h("h3", {}, missed.length ? "Not found" : "Nothing was missed"), lost,
      extra.length ? [h("h3", {}, "Found, but not in the sample"), found] : null);
    return box.childNodes;
  }

  /* Mark a point's quotes in the text and go to one of them. */
  function showQuote(point, quote) {
    if (state.picked) unpick();
    state.lit = point.quotes.map(({ from, to }) => ({ from, to, lit: true }));
    if (!wide.matches) view("text");
    keepPlace(drawPaper);
    const piece = [...document.querySelectorAll("#paper .lit")].find((s) => Number(s.dataset.from) >= quote.from);
    if (piece) scrollToNode(piece); else scrollToFact({ n: -1, from: quote.from });
  }

  function pointRow(point) {
    return h("article", { class: "point" },
      h("em", {}, point.group), " ", h("strong", {}, point.title), h("p", {}, point.why),
      point.quotes.map((q) => h("button", { type: "button", class: "quote", onclick: () => showQuote(point, q) },
        q.clause ? h("small", {}, section(q.clause)) : null, `“${X.clip(q.text, 260)}”`)));
  }

  /* What the review found comes first; what may be nothing is folded away below it. */
  function drawReview() {
    const { review } = state.doc;
    if (!review) return [];
    if (review.failed) return [h("h2", {}, "Worth a look"),
      h("p", { role: "alert" }, "The review could not be done for this contract, because it stopped with an error. This says nothing about the contract. The facts are not affected.")];
    const { points, doubtful, notChecked, refused } = review;
    return [h("h2", {}, points.length ? `Worth a look: ${count(points.length, "point")}` : "Worth a look"),
      h("p", { class: "soft" }, points.length ? "The most important first. Rules found these, not a lawyer, so some will be false alarms and some risks will be missed. This is not legal advice." : "The review found nothing it is sure of. That does not mean the contract has no risks. This is not legal advice."),
      h("div", { id: "point-list" }, points.map(pointRow)),
      doubtful.length ? h("details", { id: "maybe" }, h("summary", {}, `Less sure: ${count(doubtful.length, "point")}`), doubtful.map(pointRow)) : null,
      notChecked.length ? h("p", { class: "soft" }, `Not checked: ${notChecked.join(" ")}`) : null,
      refused.length ? h("p", { class: "soft" }, `${count(refused.length, "point")} left out because the quote does not match the text.`) : null];
  }

  function drawChecks() {
    const list = state.doc.facts.filter((f) => f.group === "check").sort((a, b) => (b.confidence ?? 0) - (a.confidence ?? 0));
    fill($("checks"), drawReview(), h("h2", {}, list.length ? state.doc.review ? `Drafting: ${count(list.length, "thing")} to check` : `${count(list.length, "thing")} to look at` : "Drafting checks"),
      h("p", { class: "soft" }, list.length ? (list.some(score) ? "Surest first. " : "") + (state.doc.run ? "Some of these will be false alarms. " : "") + "Each one is a prompt to read the clause, not legal advice." : "This result reports no drafting problems." + trouble()),
      h("div", { id: "check-list" }));
    pages($("check-list"), list, factRow);
    if (state.doc.run) $("checks").append(...drawComparison());
  }

  /* ---- Changes between two versions ---- */

  const kindsOfFile = () => [".txt", ...state.reads].join(", ").replace(/, ([^,]*)$/, " or $1");
  const LEVELS = { change: "Changed", check: "Check this", same: "Same meaning" };

  function changeRow(c) {
    const label = (side) => (side && side.clause && (side.clause.label ? section(side.clause.label) : side.clause.heading)) || "";
    const from = label(c.before), to = label(c.after);
    const words = (side, tag, name) => side && side.words && h("p", {}, h("span", {}, name), side.before, h(tag, {}, side.words), side.after);
    return h("article", { class: "change", "data-level": c.level },
      h("em", {}, LEVELS[c.level]), " ", h("strong", {}, c.summary),
      c.effects.map(([name, effect]) => h("span", { class: "tag", "data-effect": effect }, `${effect === "worse" ? "Worse" : "Better"} for ${name}`)),
      h("small", {}, from && to && from !== to ? `${from}, now ${to}` : from || to),
      words(c.before, "del", "Before"), words(c.after, "ins", "After"),
      c.before && c.before.words && h("button", { type: "button", onclick: () => { if (!wide.matches) view("text"); scrollToFact({ n: -1, from: c.before.from }); } }, "See it in the contract"));
  }

  function drawChanges() {
    const { entry } = state.doc, data = entry.compare;
    const tab = document.querySelector("#tabs [data-to=changes]");
    tab.hidden = !data && !state.comparer;
    if (tab.hidden && document.body.dataset.view === "changes") view("text");
    const choose = state.comparer && h("form", { onsubmit: (e) => e.preventDefault() },
      h("label", { for: "newer" }, data ? `Compare with another version (${kindsOfFile()})` : `Choose a newer version of this contract (${kindsOfFile()})`),
      h("input", { type: "file", id: "newer", accept: [".txt", ...state.reads].join(), onchange: (e) => compareWith(entry, e.currentTarget.files[0]) }),
      h("p", { id: "newer-error", role: "alert" }));
    if (!data) { fill($("changes"), h("h2", {}, "Compare two versions"), h("p", { class: "soft" }, "Both versions stay on this computer."), choose); return; }
    const { changes, refused } = X.loadChanges(entry.text, data.text, data.result);
    const { run } = data.result;
    const box = h("div");
    const ranked = changes.some((c) => c.importance !== null), names = [...new Set(changes.flatMap((c) => c.effects.map(([name]) => name)))];
    const inOrder = () => (!ranked || state.order === "text" ? changes : X.rankChanges(changes, state.order.startsWith("for:") ? state.order.slice(4) : ""));
    const list = () => pages(box, inOrder().filter((c) => !state.level || c.level === state.level), changeRow);
    const some = (level) => changes.filter((c) => c.level === level).length;
    fill($("changes"),
      h("h2", {}, changes.length ? `${count(changes.length, "difference")} in the newer version` : "No differences found"),
      data.about ? h("p", {}, data.about) : data.name ? h("p", {}, `Compared with ${data.name}. ${data.notes.join(" ")}`) : null,
      h("p", { class: "soft" }, run ? `This list is real output from the 3.0 comparison, run ${run.date} and not corrected. ` : "", "“Check this” means the words differ and no rule knows what that means. A change can be missed, so this does not replace reading both versions.", refused.length ? ` ${count(refused.length, "change")} left out because the words do not match the text.` : ""),
      changes.length ? h("div", { class: "pick", role: "group", "aria-label": "Which differences to show" }, [["", "All"], ...Object.entries(LEVELS).filter(([id]) => some(id)).map(([id, name]) => [id, `${name} ${some(id)}`])].map(([id, name]) => h("button", {
        type: "button", "aria-pressed": String(state.level === id),
        onclick: (e) => { state.level = id; for (const b of e.currentTarget.parentNode.children) b.setAttribute("aria-pressed", String(b === e.currentTarget)); list(); },
      }, name))) : null,
      ranked && changes.length > 1 ? [h("label", { for: "order" }, "Show first"), h("select", { id: "order", onchange: (e) => { state.order = e.currentTarget.value; list(); } },
        [["rank", "What matters most"], ...names.map((name) => ["for:" + name, `What is worse for ${name}`]), ["text", "The order of the contract"]].map(([value, name]) => h("option", { value, selected: value === state.order }, name)))] : null,
      names.length ? h("p", { class: "soft" }, "“Worse” and “Better” come from simple rules about each change on its own. Most changes have no such mark, and it is not legal advice.") : null,
      box, choose);
    list();
  }

  /* A Word or PDF file is read by the program on this computer, never by a website. */
  async function readFile(file) {
    const ending = (/\.[^.]+$/.exec(file.name.toLowerCase()) || [""])[0];
    if (state.reads.includes(ending)) {
      const url = await new Promise((done, fail) => { const r = new FileReader(); r.onload = () => done(r.result); r.onerror = () => fail(new Error("The file could not be opened.")); r.readAsDataURL(file); });
      return send("api/read", { name: file.name, data: url.slice(url.indexOf(",") + 1) });
    }
    if (state.install[ending]) throw new Error(`To open ${ending} files, run this on your computer and start the explorer again: python -m pip install ${state.install[ending]}`);
    if ([".docx", ".doc", ".pdf"].includes(ending)) throw new Error(state.reads.length ? `This explorer cannot read ${ending} files yet. It reads .txt and ${state.reads.join(" and ")}.` : "Word and PDF files need the explorer running on your computer with --live.");
    return { text: await readText(file), notes: [], lines: false };
  }

  /* Bytes, not file.text(): that would drop a byte order mark and move every position. */
  async function readText(file) {
    const bytes = await file.arrayBuffer();
    try { return new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes); } catch { throw new Error("The contract is not a UTF-8 text file."); }
  }

  async function send(path, body) {
    const reply = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).catch(() => { throw new Error("The extractor could not be reached."); });
    const result = await reply.json();
    if (!reply.ok) throw new Error(result.error || "The extractor failed.");
    return result;
  }

  async function compareWith(entry, file) {
    if (!file) return;
    $("newer-error").textContent = "Comparing…";
    try {
      const { text, notes } = await readFile(file);
      const result = await send("api/compare", { old: entry.text, new: text });
      X.loadChanges(entry.text, text, result);
      entry.compare = { text, result, notes, name: file.name };
      state.level = "";
      if (state.doc.entry === entry) drawChanges();
    } catch (error) { if ($("newer-error")) $("newer-error").textContent = error.message; }
  }

  function drawPanels() { drawDuties(); drawDates(); drawFacts(); drawChecks(); drawChanges(); }

  function view(name) {
    document.body.dataset.view = name;
    const current = wide.matches && name === "text" ? "duties" : name;
    for (const b of document.querySelectorAll("#tabs button")) b.dataset.to === current ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current");
    layout();
  }

  function layout() {
    const top = document.querySelector("main").getBoundingClientRect().top;
    document.documentElement.style.setProperty("--top", top + "px");
    moveWindow();
  }

  /* ---- Your own files ---- */

  function add(entry) {
    X.load(entry.text, entry.result);
    opened.push(entry);
    fillPicker();
    try { show(entry); } catch (error) { opened.pop(); fillPicker(); show(all()[0]); throw error; }
  }

  async function openOwn(event) {
    event.preventDefault();
    const fail = (message) => { $("own-error").textContent = message; };
    fail("");
    const textFile = $("own-text").files[0], resultFile = $("own-result").files[0];
    if (!textFile) return fail("Choose the contract.");
    if (!resultFile && !state.engine) return fail("Choose the extraction result as well.");
    if (/\.pdf$/i.test(textFile.name)) fail("Reading the file. A scan takes a few seconds a page.");
    try {
      const { text, notes, lines, pages, doubtful } = await readFile(textFile);
      let result;
      if (resultFile) result = JSON.parse(await resultFile.text());
      else result = await send("api/extract", { text });
      const entry = { key: "own-" + (opened.length + 1), title: (result.sample && result.sample.title) || textFile.name.replace(/\.[^.]+$/, ""), text, result, notes, lines, pages, doubtful, found: !resultFile };
      const doc = X.load(text, result);
      if (result.extractions.length && !doc.facts.length) throw new Error("None of the facts match this text. Check that the two files belong together.");
      add(entry);
      fail("");
      $("own").close();
    } catch (error) {
      fail(error instanceof SyntaxError ? "The result file is not valid JSON." : error.message);
    }
    return undefined;
  }

  /* ---- Start ---- */

  $("contract").addEventListener("change", (e) => { history.replaceState(null, "", location.pathname + location.search); show(all().find((s) => s.key === e.currentTarget.value)); layout(); });
  $("mode").addEventListener("click", (e) => {
    const { mode } = e.target.dataset;
    if (!mode) return;
    if (state.picked) unpick();
    const y = $("text").scrollTop;
    show(state.doc.entry, mode === "real");
    $("text").scrollTop = y;
    layout();
  });
  $("jump").addEventListener("change", (e) => { const f = state.doc.byId.get(e.currentTarget.value); if (f) scrollToFact(f); e.currentTarget.value = ""; });
  $("scores").addEventListener("change", () => keepPlace(drawPaper));
  $("tabs").addEventListener("click", (e) => { const to = e.target.dataset.to; if (!to) return; if (state.picked) unpick(); view(to); if (to !== "text") { $("panel").scrollTop = 0; $("panel").focus({ preventScroll: true }); } });
  const choose = (mark) => {
    const here = factsOf(mark);
    /* A second tap on the same words moves to the next fact there. */
    const at = here.indexOf(state.picked);
    state.trail = [];
    pick(here[(at + 1) % here.length], { scroll: !wide.matches });
  };
  $("paper").addEventListener("click", (e) => { const mark = e.target.closest("mark"); if (mark && !String(getSelection())) choose(mark); });
  $("paper").addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && e.target.matches("mark")) { e.preventDefault(); choose(e.target); } });
  $("strip").addEventListener("click", (e) => {
    const box = $("strip").getBoundingClientRect(), at = ((e.clientX - box.left) / box.width) * state.doc.text.length;
    scrollToFact({ n: -1, from: state.doc.paragraphs.reduce((best, p) => (p.from <= at ? p.from : best), 0) });
  });
  let waiting = false;
  $("text").addEventListener("scroll", () => { if (!waiting) { waiting = true; requestAnimationFrame(() => { waiting = false; moveWindow(); }); } }, { passive: true });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && state.picked && !$("own").open) unpick(); });
  $("open").addEventListener("click", () => { $("own-error").textContent = ""; $("own").showModal(); });
  $("own-close").addEventListener("click", () => $("own").close());
  $("own-form").addEventListener("submit", openOwn);
  const fromHash = () => {
    if (state.quiet) { state.quiet = false; return; }
    let id;
    try { id = decodeURIComponent(location.hash.replace(/^#(f-)?/, "")); } catch { return; }
    if (!id) { if (state.picked) unpick(); return; }
    const entry = state.doc && state.doc.byId.has(id) ? null : all().find((s) => [s.result, s.live].some((r) => r && r.extractions.some((f) => f.id === id)));
    if (entry) show(entry, !entry.result.extractions.some((f) => f.id === id));
    const fact = state.doc.byId.get(id);
    if (fact && fact !== state.picked) { if (state.trail.at(-1) === fact) state.trail.pop(); else state.trail = []; pick(fact); }
  };
  addEventListener("hashchange", fromHash);
  wide.addEventListener("change", () => { view(document.body.dataset.view); if (state.picked) { drawCard(state.picked); $("panel").inert = wide.matches; $("tabs").inert = !wide.matches; } });
  const watcher = new ResizeObserver(layout);
  watcher.observe(document.querySelector("header"));

  fillPicker();
  show(all().find((s) => s.key === recall("contract")) || all()[0]);
  view("text");
  if (location.hash.startsWith("#f-")) fromHash();
  if (["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)) {
    fetch("api/status").then((r) => r.json()).catch(() => ({ /* a plain file server */ })).then((s) => {
      state.engine = Boolean(s.engine);
      state.comparer = Boolean(s.compare);
      state.dater = Boolean(s.dates);
      state.reads = s.reads || [];
      state.install = s.install || {};
      $("own-text").accept = [".txt", ...state.reads, ...Object.keys(state.install)].join();
      $("own-label").textContent = `Contract (${kindsOfFile()})`;
      drawChanges();
      $("own-engine").hidden = !state.engine;
      try {
        for (const entry of s.opened || []) add(entry);
        if (location.hash.startsWith("#f-")) fromHash();
      } catch (error) { $("own-error").textContent = "Your result could not be opened. " + error.message; $("own").showModal(); }
    });
  }
}
