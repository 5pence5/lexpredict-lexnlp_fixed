// SPDX-License-Identifier: MIT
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
      const doc = JSON.parse(await file.text());
      if (!blank() || doc.revision !== revision || typeof doc.by !== "string" || !doc.by.trim() ||
          typeof doc.on !== "string" || !/^\d{4}-\d\d-\d\d$/.test(doc.on) || doc.on.startsWith("0000") ||
          new Date(doc.on).toISOString().slice(0, 10) !== doc.on) throw Error();
      saved = read(doc);
      if (!saved) throw Error();
    } catch {
      error.textContent = blank() ? "Open an answers file downloaded from this edition of the page. No answers were changed." :
        "This review already has answers. Open the file in a blank review.";
      error.hidden = false;
      return;
    }
    error.hidden = true;
    restore(saved);
  };
}
