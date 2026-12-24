"use strict";
/* Drives the built page in Chromium. Needs Playwright: node tests/browser_check.js explorer.html [screenshot folder] */
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const [page_file, shots] = process.argv.slice(2);
const url = "file://" + path.resolve(page_file);

(async () => {
  const browser = await chromium.launch();
  /* The four screens run side by side. */
  await Promise.all([["phone", 390, 844, "light"], ["small", 360, 640, "dark"], ["desktop", 1360, 850, "dark"], ["tablet", 900, 700, "light"]].map(async ([name, width, height, colorScheme]) => {
    const context = await browser.newContext({ viewport: { width, height }, colorScheme });
    const page = await context.newPage();
    page.setDefaultTimeout(5000);
    const errors = [], requests = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("request", (r) => { if (!r.url().startsWith("file:")) requests.push(r.url()); });
    await page.goto(url);
    const small = width < 900;
    const shot = async (what) => { if (shots) await page.screenshot({ path: path.join(shots, `${name}-${what}.png`) }); };
    const title = () => page.locator("#card h2").textContent();

    for (const key of await page.locator("#contract option").evaluateAll((o) => o.map((x) => x.value))) {
      await page.selectOption("#contract", key);
      /* What is on the page is the contract, character for character. */
      assert.ok(await page.evaluate(() => {
        const paper = document.getElementById("paper").cloneNode(true);
        paper.querySelectorAll("sup").forEach((s) => s.remove());
        const text = JSON.parse(document.getElementById("samples").textContent).find((s) => s.key === document.getElementById("contract").value).text;
        return paper.textContent.replace(/\n+/g, "") === text.replace(/\n+/g, "").trimEnd() || paper.textContent.replace(/\s+/g, "") === text.replace(/\s+/g, "");
      }), key);
      for (const view of ["duties", "dates", "facts", "checks"]) {
        await page.click(`#tabs [data-to=${view}]`);
        const words = await page.locator("#" + view).innerText();
        assert.ok(!/undefined|\bnull\b|\[object|NaN|Invalid Date/.test(words.replace("is not defined", "")), `${key} ${view}`);
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
        if (key === "storefront-hosting") await shot(view);
      }
    }
    await page.selectOption("#contract", "terpene-supply");

    /* Every fact opens a card with no gaps in it. */
    const bad = await page.evaluate(async () => {
      const wrong = [];
      for (const f of JSON.parse(document.getElementById("samples").textContent)[0].result.extractions) {
        location.hash = "f-" + f.id;
        await new Promise((r) => { setTimeout(r, 0); });
        const words = document.getElementById("card").innerText;
        if (/undefined|\bnull\b|\[object|NaN/.test(words) || !words.includes(f.text.replace(/\s+/g, " ").trim())) wrong.push(f.id);
      }
      return wrong;
    });
    assert.deepEqual(bad, []);
    await page.keyboard.press("Escape");
    assert.ok(await page.locator("#card").isHidden());

    /* Follow a link and come back. */
    await page.click("#tabs [data-to=dates]");
    await page.locator("#dates .item", { hasText: "Pay the invoice" }).click();
    assert.equal(await title(), "Pay the invoice");
    await page.locator("#card .map .item").first().click();
    assert.equal(await title(), "Invoice Flotek for each shipment");
    await shot("linked");
    await page.locator("#card .top button", { hasText: "Back" }).click();
    assert.equal(await title(), "Pay the invoice");
    if (small) {
      await page.locator("#card button.main").click();
      await page.waitForTimeout(700);
      const place = await page.locator("#paper mark.on").first().boundingBox();
      const sheet = await page.locator("#card").boundingBox();
      await shot("source");
      assert.ok(place && place.y > 0 && place.y + place.height <= sheet.y, `source ${JSON.stringify(place)} above card ${JSON.stringify(sheet)}`);
      await shot("source");
    }
    await page.keyboard.press("Escape");

    /* Real output is never shown as a sample, nor the other way round. */
    await page.click("[data-mode=real]");
    assert.match(await page.innerText("#label"), /^Real extractor output/);
    await page.click("#tabs [data-to=checks]");
    assert.match(await page.innerText("#checks"), /sample facts? about/);
    assert.ok(!/undefined|\bnull\b|\[object|NaN/.test(await page.innerText("#checks")));
    await shot("real");

    /* The review: a point quotes the contract, and its words are marked and in sight. */
    assert.match(await page.innerText("#checks"), /^Worth a look: \d+ points?/);
    assert.match(await page.innerText("#checks"), /not legal advice/);
    const quote = page.locator(".point .quote").first();
    const said = (await quote.evaluate((b) => b.lastChild.textContent)).replace(/[“”…]/g, "");
    await quote.click();
    const lit = page.locator("#paper .lit");
    assert.ok((await lit.allInnerTexts()).join("").replace(/\s+/g, " ").includes(said.slice(0, 40).trim()));
    const seen = await lit.first().boundingBox();
    assert.ok(seen && seen.y > 0 && seen.y < height, JSON.stringify(seen));
    await shot("worth");
    await page.click("#tabs [data-to=checks]");
    await page.click("[data-mode=sample]");
    assert.match(await page.innerText("#label"), /^Sample written by Claude/);

    /* Changes between two versions, only where there are two. */
    assert.ok(await page.locator("#tabs [data-to=changes]").isHidden());
    await page.selectOption("#contract", "storefront-hosting");
    await page.click("#tabs [data-to=changes]");
    assert.match(await page.innerText("#changes"), /changes that claude made/i);
    assert.match(await page.locator(".change", { hasText: "$800,000 to $600,000" }).innerText(), /Section 4\.2\(a\)/);
    assert.ok(!/undefined|\bnull\b|\[object|NaN/.test(await page.innerText("#changes")));
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
    await shot("changes");
    await page.locator("#changes .pick button", { hasText: "Same meaning" }).click();
    assert.equal(await page.locator(".change:not([data-level=same])").count(), 0);
    await page.locator("#changes .pick button", { hasText: "All" }).click();
    await page.locator(".change", { hasText: "$800,000 to $600,000" }).getByRole("button").click();
    assert.ok(await page.evaluate(() => { const box = document.getElementById("text").getBoundingClientRect(); return [...document.querySelectorAll("#paper p")].some((p) => { const r = p.getBoundingClientRect(); return p.textContent.includes("$800,000") && r.top < box.bottom && r.bottom > box.top; }); }));
    await page.selectOption("#contract", "terpene-supply");

    /* A new event date moves the due date. */
    await page.click("#tabs [data-to=dates]");
    await page.locator("#events summary").click();
    await page.locator("#events").getByLabel("Invoice date").fill("2027-01-01");
    await page.locator("#events").getByLabel("Invoice date").dispatchEvent("change");
    assert.match(await page.locator("#dates .item", { hasText: "Pay the invoice" }).innerText(), /Mar 2, 2027/);

    /* The date can be typed, and focus stays in the box. */
    await page.locator("#events").getByLabel("Invoice date").click({ position: { x: 14, y: 20 } });
    await page.keyboard.type("02152027");
    assert.equal(await page.locator("#events").getByLabel("Invoice date").inputValue(), "2027-02-15");

    /* Closing a card returns to where it was opened from. */
    await page.locator("#dates .item", { hasText: "Pay the invoice" }).focus();
    await page.keyboard.press("Enter");
    await page.keyboard.press("Escape");
    assert.match(await page.evaluate(() => document.activeElement.innerText), /Pay the invoice/);

    /* Search. */
    await page.click("#tabs [data-to=facts]");
    await page.fill("#search", "target margin");
    assert.match(await page.locator("#fact-list").innerText(), /not defined/);

    /* Your own files, with characters that JavaScript counts twice and markup that must stay text. */
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), "explorer-"));
    const text = "\ufeff😀 <img src=x onerror=alert(1)> shall pay $5.";
    const at = [...text].join("").indexOf("$5") - 1;
    const fact = { id: "a", kind: "money", start: at, end: at + 2, text: "$5", value: { type: "money", amount: "5", currency: "<b>" }, attributes: {}, confidence: null };
    fs.writeFileSync(path.join(folder, "c.txt"), text);
    fs.writeFileSync(path.join(folder, "r.json"), JSON.stringify({ schema: "extraction/1", offset_unit: "codepoint", extractions: [fact, { ...fact, id: "b", start: 0, end: 2 }], relations: [], review: { failed: "ValueError" } }));
    await page.click("#open");
    await page.setInputFiles("#own-text", path.join(folder, "c.txt"));
    await page.setInputFiles("#own-result", path.join(folder, "r.json"));
    await page.locator("#own-form .main").click();
    await page.waitForFunction(() => !document.getElementById("own").open);
    assert.match(await page.locator("#label").innerText(), /1 fact.*1 left out/);
    assert.equal(await page.locator("#paper img").count(), 0);
    await page.click("#tabs [data-to=facts]");
    await page.fill("#search", "");
    assert.match(await page.locator("#fact-list").innerText(), /not measured/);
    /* A review that failed says so: no panel at all would look like a clean contract. */
    await page.click("#tabs [data-to=checks]");
    assert.match(await page.innerText("#checks"), /review could not be done/);

    assert.deepEqual(errors, []);
    assert.deepEqual(requests, []);
    console.log(name, "passed");
    await context.close();
  }));
  await browser.close();
})().catch((error) => { console.error(error); process.exit(1); });
