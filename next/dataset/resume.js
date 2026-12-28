// SPDX-License-Identifier: MIT
// Keep malformed downloads from turning into different answers on re-export.
function parseReview(text) {
  let fields = 0;
  const broken = /[\ud800-\udfff]/u;
  const doc = JSON.parse(text, (key, value) => {
    if (broken.test(key) || (typeof value === "string" && broken.test(value))) throw Error();
    if (value && typeof value === "object" && !Array.isArray(value)) fields += Object.keys(value).length;
    return value;
  });
  // Each colon outside a string introduces a field. JSON.parse keeps only
  // the last value for a repeated key, even if it was spelled with escapes.
  const outside = text.replace(/"(?:[^"\\]|\\.)*"/g, "");
  if (outside.split(":").length - 1 !== fields) throw Error();
  return doc;
}

function showWarning(message) {
  if (message) $("warning").textContent = message;
  $("warning").hidden = false;
}

function browserReview(key, legacyKey) {
  let saved, previous, inherited = null, stopped = false;
  function stop(message = "Progress cannot be saved in this browser. Export your answers before closing.") {
    stopped = true;
    showWarning(message);
  }
  try {
    previous = localStorage.getItem(key);
    if (previous !== null) saved = parseReview(previous);
    else if (legacyKey) {
      // Older whole-contract pages shared a key across editions. Leave it
      // untouched for the original page, even when importing into this one.
      const raw = localStorage.getItem(legacyKey);
      if (raw !== null) {
        try {
          const old = parseReview(raw);
          if (!old || typeof old !== "object" || Array.isArray(old)) throw Error();
          if (!Object.hasOwn(old, "revision") || old.revision === revision) {
            saved = old;
            inherited = raw;
          }
        } catch { showWarning("An older saved review could not be read. It remains in this browser."); }
      }
    }
  } catch { stop(); }
  // Always compare before saving. Two tabs can edit the same offline page
  // even when a browser delivers no storage events for local files.
  function keep(state) {
    if (stopped) return;
    try {
      if (localStorage.getItem(key) !== previous ||
          (inherited !== null && localStorage.getItem(legacyKey) !== inherited)) {
        stop("Another tab changed the saved review. This tab has stopped saving. Export your answers before closing.");
        return;
      }
      previous = JSON.stringify(state);
      localStorage.setItem(key, previous);
    } catch { stop(); }
  }
  return { saved, keep };
}

// An embedded page may allow neither downloads nor programmatic clipboard writes.
async function copyAnswers(filename) {
  const out = $("out"), text = out.value;
  if (self === top) {
    try {
      await navigator.clipboard.writeText(text);
      if (out.value === text) $("told").textContent = "Answers copied. Save as " + filename;
      return;
    } catch { /* Keep the original JSON available for manual copying. */ }
  }
  if (out.value !== text) return;
  out.focus();
  out.select();
  $("told").textContent = "Choose Copy, then save the selected text as " + filename;
}

// Embedded in both review pages. Only restore a complete, matching download
// into a blank review. Leave the live answers untouched if any entry fails.
function validAnswer(answer, allowUnsure) {
  return typeof answer.record === "string" && typeof answer.note === "string" &&
    (typeof answer.right === "boolean" || (allowUnsure && answer.right === null)) &&
    (!answer.right || !answer.note);
}
function offerResume(blank, read, restore) {
  const input = $("file"), error = $("load-error");
  $("load").onclick = () => input.click();
  input.onchange = async () => {
    const file = input.files[0];
    if (!file) return;
    input.value = "";
    let saved;
    try {
      const doc = parseReview(new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer()));
      if ("quick" in doc && ("answers" in doc || "missed" in doc || "read_through" in doc)) throw Error();
      if (!blank() || doc.revision !== revision || typeof doc.by !== "string" || !doc.by.trim() ||
          typeof doc.on !== "string" || !/^\d{4}-\d\d-\d\d$/.test(doc.on) || doc.on.startsWith("0000") ||
          new Date(doc.on).toISOString().slice(0, 10) !== doc.on) throw Error();
      saved = read(doc);
      if (!saved) throw Error();
    } catch {
      error.textContent = blank() ? "Open an answers file saved from this edition of the page. No answers were changed." :
        "This review already has answers. Open the file in a blank review.";
      error.hidden = false;
      return;
    }
    error.hidden = true;
    restore(saved);
  };
}
