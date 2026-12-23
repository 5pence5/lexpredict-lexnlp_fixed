# mypy: disable-error-code="import-untyped, import-not-found, no-any-return"
# ruff: noqa: D103, D401, E501
"""Score a contract reader's output against benchmark truth (MIT).

    python score.py TRUTH_DIR PREDICTION_DIR [--json out.json] [--only REGEX]

Both sides use the JSON format of the benchmark, one file per PDF with the same stem.  Extra fields in
a prediction are ignored, a missing prediction scores as an empty one.  All metrics are 0..1 and
higher is better, except ``cer``, ``leak`` and ``loss`` where lower is better.  A metric is ``None``
(and left out of the averages) when neither truth nor prediction has anything of that kind.

    order_f1  word F1 of an order-preserving alignment of the body (longest common subsequence)
    words_f1  word F1 ignoring order; words_f1 well above order_f1 means reading-order errors
    cer       character edits / true characters, after unifying quotes, dashes and spaces
    cl_p/r/f1 clauses matched on full label and first words (fuzzy)
    label_f1  the same on the printed label only, so a wrong parent does not count twice
    parent    share of the label-matched clauses whose parent is right
    title     share of the label-matched clauses with a title on either side whose titles agree
    head_f1   unnumbered headings
    para_f1   paragraph starts, located through the word alignment
    leak      share of true header/footer/stamp/line-number words that turn up as surplus body words
    loss      share of true body words that are missing (misread words do not count as missing)
    note_f1   footnotes, mark and text
    cell_f1   non-empty table cells at the right row and column of the matching table

Optional truth fields: ``contents`` (contents-page lines; a predicted body or heading may include or
omit them without penalty) and ``soft_breaks`` ([paragraph, word]: places where a paragraph start is
equally acceptable, such as between "ARTICLE IV" and the title printed below it).
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz
from rapidfuzz.distance import Indel, Levenshtein

Scores = dict[str, float | None]
METRICS = [
    "order_f1",
    "words_f1",
    "cer",
    "cl_p",
    "cl_r",
    "cl_f1",
    "label_f1",
    "parent",
    "title",
    "head_f1",
    "para_f1",
    "leak",
    "loss",
    "note_f1",
    "cell_f1",
]

_UNIFY = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u00ad": None, "\u200b": None, "\ufeff": None,
})  # fmt: skip


def clean(text: str | None) -> str:
    """Unify typography and spacing; long runs of dots and underscores are layout, not text."""
    s = unicodedata.normalize("NFKC", text or "").translate(_UNIFY)
    return " ".join(re.sub(r"_{2,}|(?:\. ?){4,}", " ", s).split())


def words(text: str | None) -> list[str]:
    """Case-folded words without surrounding punctuation."""
    stripped = (re.sub(r"^[^\w§£$€]+|[^\w%]+$", "", w) for w in clean(text).casefold().split())
    return [w for w in stripped if w and w != "§"]


def f1(hits: float, n_pred: int, n_true: int) -> float | None:
    if not n_pred and not n_true:
        return None
    return 2 * hits / (n_pred + n_true)


def similar(a: str, b: str) -> float:
    """0..100 similarity of two short texts, ignoring case and spacing (OCR often loses spaces)."""
    x, y = "".join(words(a)), "".join(words(b))
    return 100.0 if x == y else fuzz.ratio(x, y)


# ------------------------------------------------------------------------------- clauses


def label_key(label: str | None) -> str:
    """Comparable form of a label.  Case is kept for letters and numerals: (A) is not (a)."""
    s = re.sub(r"\s+", " ", clean(label)).strip().rstrip(".:;,- ")
    s = re.sub(r"^(?:section|clause|§)\s*", "", s, flags=re.I)
    s = re.sub(
        r"^(?:schedule|exhibit|annex\w*|appendix|attachment)\b",
        lambda m: m[0].lower(),
        s,
        flags=re.I,
    )
    s = re.sub(r"^([A-Za-z]{4,})\b", lambda m: m.group(1).casefold(), s)  # ARTICLE = Article
    s = re.sub(r"(?<![(A-Za-z])([A-Za-z]{1,5})\)", r"(\1)", s)  # a) = (a)
    return s.replace(" ", "")


def starts_agree(a: str | None, b: str | None) -> float:
    """Similarity of the first words, compared over the length both sides have."""
    x, y = "".join(words(a)), "".join(words(b))
    n = min(len(x), len(y), 60)
    if n == 0:
        return 100.0
    return max(fuzz.ratio(x[:n], y[:n]), 0.0)


def match_clauses(
    true: Sequence[dict[str, Any]], pred: Sequence[dict[str, Any]], key: str, cutoff: float = 70
) -> list[tuple[int, int]]:
    """One-to-one pairs with equal labels and similar first words, best first, then nearest in order."""
    by_label: dict[str, list[int]] = defaultdict(list)
    for j, p in enumerate(pred):
        by_label[label_key(p.get(key) or p.get("label"))].append(j)
    pairs = []
    for i, t in enumerate(true):
        for j in by_label.get(label_key(t.get(key) or t.get("label")), ()):
            s = starts_agree(t.get("starts"), p_start(pred[j], t))
            if s >= cutoff:
                pairs.append((-s, abs(i / len(true) - j / len(pred)), i, j))
    return greedy(pairs)


def p_start(p: dict[str, Any], t: dict[str, Any]) -> str:
    """The prediction's first words, putting back a title that it reported only as the title."""
    start, title = p.get("starts") or "", p.get("title") or ""
    if title and t.get("title") and starts_agree(start, title) < 70:
        return f"{title} {start}"
    return start


def greedy(pairs: Iterable[tuple[float, float, int, int]]) -> list[tuple[int, int]]:
    used_i: set[int] = set()
    used_j: set[int] = set()
    out = []
    for _, _, i, j in sorted(pairs):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            out.append((i, j))
    return out


def score_clauses(true: list[dict[str, Any]], pred: list[dict[str, Any]]) -> Scores:
    full = match_clauses(true, pred, "full")
    loose = match_clauses(true, pred, "label")
    parents = [
        label_key(true[i].get("parent")) == label_key(pred[j].get("parent")) for i, j in loose
    ]
    titles = [
        similar(true[i].get("title") or "", pred[j].get("title") or "") >= 85
        for i, j in loose
        if true[i].get("title") or pred[j].get("title")
    ]
    any_ = bool(true or pred)
    return {
        "cl_p": (len(full) / len(pred) if pred else 0.0) if any_ else None,
        "cl_r": (len(full) / len(true) if true else 0.0) if any_ else None,
        "cl_f1": f1(len(full), len(pred), len(true)),
        "label_f1": f1(len(loose), len(pred), len(true)),
        "parent": sum(parents) / len(parents) if parents else (0.0 if true else None),
        "title": sum(titles) / len(titles)
        if titles
        else (0.0 if any(t.get("title") for t in true) else None),
    }


# ------------------------------------------------------------------------------- lists of texts


def match_texts(
    true: Sequence[Any], pred: Sequence[Any], score: Callable[[Any, Any], float], cutoff: float
) -> int:
    pairs = []
    for i, t in enumerate(true):
        for j, p in enumerate(pred):
            s = score(t, p)
            if s >= cutoff:
                pairs.append((-s, abs(i - j), i, j))
    return len(greedy(pairs))


def note_score(t: dict[str, Any], p: dict[str, Any]) -> float:
    if clean(str(t.get("mark") or "")).strip("[]().") != clean(str(p.get("mark") or "")).strip(
        "[]()."
    ):
        return 0.0
    return similar(t["text"], p.get("text") or "")


# ------------------------------------------------------------------------------- tables


def rows_of(table: dict[str, Any]) -> list[list[str]]:
    return [[" ".join(words(str(c or ""))) for c in row] for row in table.get("rows") or []]


def cell_hits(a: list[list[str]], b: list[list[str]]) -> int:
    """Cells in agreement after aligning the rows of two tables in order; columns must agree exactly."""

    def row_hits(r: list[str], s: list[str]) -> int:
        return sum(
            1 for x, y in zip(r, s, strict=False) if x and y and (x == y or fuzz.ratio(x, y) >= 80)
        )

    best = [0] * (len(b) + 1)
    for r in a:
        prev = best[:]
        for j, s in enumerate(b, 1):
            best[j] = max(prev[j], best[j - 1], prev[j - 1] + row_hits(r, s))
    return best[-1]


def score_tables(true: list[dict[str, Any]], pred: list[dict[str, Any]]) -> float | None:
    ts, ps = [rows_of(t) for t in true], [rows_of(p) for p in pred]

    def count(tables: list[list[list[str]]]) -> int:
        return sum(1 for t in tables for r in t for c in r if c)

    def bag(t: list[list[str]]) -> Counter[str]:
        return Counter(w for r in t for c in r for w in c.split())

    tb, pb = [bag(t) for t in ts], [bag(p) for p in ps]
    pairs = []
    for i in range(len(ts)):
        for j in range(len(ps)):
            if (tb[i] & pb[j]).total():
                h = cell_hits(ts[i], ps[j])
                if h:
                    pairs.append((-float(h), abs(i - j), i, j))
    hits = sum(cell_hits(ts[i], ps[j]) for i, j in greedy(pairs))
    return f1(hits, count(ps), count(ts))


# ------------------------------------------------------------------------------- body text


def drop_contents(body: list[str], contents: list[dict[str, Any]]) -> list[str]:
    """Remove predicted paragraphs that are contents-page lines (they end in a page number)."""
    if not contents:
        return body
    lines = Counter(" ".join(words(c["text"])) for c in contents)
    everything = " ".join(words(" ".join(c["text"] for c in contents)))
    out = []
    for p in body:
        w = " ".join(words(p))
        if lines[w] > 0:
            lines[w] -= 1
            continue
        if w and re.search(r"\d$", w) and len(w) <= 1.1 * len(everything):
            entry = max((fuzz.ratio(w, c) for c in lines), default=0)
            if entry >= 92 or (len(w) > 60 and fuzz.partial_ratio(w, everything) >= 92):
                continue
        out.append(p)
    return out


def starts_of(paras: list[list[str]]) -> list[int]:
    """Word index at which each non-empty paragraph starts."""
    out, at = [], 0
    for p in paras:
        if p:
            out.append(at)
            at += len(p)
    return out


def score_body(
    true: list[str], pred: list[str], furniture: list[str], soft: list[list[int]]
) -> Scores:
    tp, pp = [words(p) for p in true], [words(p) for p in pred]
    tw, pw = [w for p in tp for w in p], [w for p in pp for w in p]
    t_bag, p_bag = Counter(tw), Counter(pw)
    t_text, p_text = clean(" ".join(true)), clean(" ".join(pred))
    surplus = p_bag - t_bag
    furn = Counter(w for f in furniture for w in words(f))

    # paragraph starts, carried over from prediction to truth positions
    ops = Levenshtein.opcodes(pw, tw)
    allowed = set()
    offset = 0
    soft_at = defaultdict(list)
    for para, k in soft:
        soft_at[para].append(k)
    for i, p in enumerate(tp):
        for k in soft_at[i]:
            allowed.add(offset + len(words(" ".join(true[i].split()[:k]))))
        offset += len(p)
    t_starts = set(starts_of(tp)[1:])
    carried: list[int | None] = []
    todo = starts_of(pp)[1:]
    k = 0
    dropped: Counter[str] = Counter()
    for op in ops:
        tag, i1, i2, j1, j2 = op.tag, op.src_start, op.src_end, op.dest_start, op.dest_end
        if tag == "insert":  # words of the truth that have no counterpart
            dropped.update(tw[j1:j2])
        elif (
            tag == "replace"
        ):  # a misread word resembles the true one, otherwise the true one is gone
            dropped.update(
                t for p, t in zip(pw[i1:i2], tw[j1:j2], strict=True) if fuzz.ratio(p, t) < 50
            )
        while k < len(todo) and todo[k] < i2:
            carried.append(j1 + todo[k] - i1 if tag != "delete" else None)
            k += 1
    hits = {c for c in carried if c in t_starts}
    neutral = sum(1 for c in carried if c is not None and c in allowed and c not in t_starts)
    lost = dropped & (
        t_bag - p_bag
    )  # a word that is present elsewhere is an ordering error, not a loss
    return {
        "order_f1": Indel.normalized_similarity(pw, tw) if tw or pw else None,
        "words_f1": f1((t_bag & p_bag).total(), len(pw), len(tw)),
        "cer": Levenshtein.distance(p_text, t_text) / len(t_text) if t_text else None,
        "para_f1": f1(len(hits), len(todo) - neutral, len(t_starts)),
        "leak": (surplus & furn).total() / furn.total() if furn else None,
        "loss": lost.total() / len(tw) if tw else None,
    }


def score(truth: dict[str, Any], pred: dict[str, Any]) -> Scores:
    """All metrics for one document."""
    contents = [c if isinstance(c, dict) else {"text": c} for c in truth.get("contents") or []]
    listed = {" ".join(words(c["text"])) for c in contents}
    body = [b for b in truth["body"] if not listed or " ".join(words(b)) not in listed]
    names = {" ".join(words(c["text"])) for c in contents if not re.search(r"\d$", c["text"])}
    heads = [h["text"] for h in truth.get("headings") or []]
    keep = {" ".join(words(h)) for h in heads}
    neutral = {n for n in names if n not in keep}
    p_heads = [h.get("text") or "" for h in pred.get("headings") or []]
    p_heads = [h for h in p_heads if " ".join(words(h)) not in neutral]
    out: Scores = {}
    out.update(
        score_body(
            body,
            drop_contents(pred.get("body") or [], contents),
            [f["text"] for f in truth.get("furniture") or []],
            truth.get("soft_breaks") or [],
        )
    )
    out.update(score_clauses(truth.get("clauses") or [], pred.get("clauses") or []))
    out["head_f1"] = f1(match_texts(heads, p_heads, similar, 85), len(p_heads), len(heads))
    notes_t, notes_p = truth.get("footnotes") or [], pred.get("footnotes") or []
    out["note_f1"] = f1(match_texts(notes_t, notes_p, note_score, 80), len(notes_p), len(notes_t))
    out["cell_f1"] = score_tables(truth.get("tables") or [], pred.get("tables") or [])
    return {m: out[m] for m in METRICS}


# ------------------------------------------------------------------------------- folders


def average(rows: Iterable[Scores]) -> Scores:
    rows = list(rows)
    out: Scores = {}
    for m in METRICS:
        vals = [v for r in rows if (v := r.get(m)) is not None]
        out[m] = sum(vals) / len(vals) if vals else None
    return out


def score_folder(truth_dir: Path, pred_dir: Path, only: str = "") -> dict[str, dict[str, Any]]:
    """Per-document scores: {stem: {"scan": bool, "found": bool, "scores": Scores}}."""
    out: dict[str, dict[str, Any]] = {}
    for f in sorted(truth_dir.glob("*.json")):
        if only and not re.search(only, f.stem):
            continue
        t = json.loads(f.read_text(encoding="utf-8"))
        if "body" not in t:
            continue
        p = pred_dir / f.name
        pred = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        out[f.stem] = {"scan": bool(t.get("scan")), "found": p.exists(), "scores": score(t, pred)}
    return out


def table_lines(results: dict[str, dict[str, Any]]) -> list[str]:
    width = max([len(k) for k in results] + [12]) + 2

    def row(name: str, s: Scores) -> str:
        return name.ljust(width) + "".join(
            ("-" if (v := s[m]) is None else f"{v:.3f}").rjust(9) for m in METRICS
        )

    lines = [" " * width + "".join(m.rjust(9) for m in METRICS)]
    lines += [row(k + ("" if r["found"] else " !"), r["scores"]) for k, r in results.items()]
    lines.append("-" * len(lines[0]))
    groups = [
        ("digital", [r for r in results.values() if not r["scan"]]),
        ("scan", [r for r in results.values() if r["scan"]]),
        ("ALL", list(results.values())),
    ]
    lines += [row(f"{n} ({len(g)})", average(r["scores"] for r in g)) for n, g in groups if g]
    missing = sum(not r["found"] for r in results.values())
    if missing:
        lines.append(f"! no prediction file: {missing} document(s) scored as empty")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description="Score predictions against benchmark truth.")
    ap.add_argument("truth", type=Path)
    ap.add_argument("pred", type=Path)
    ap.add_argument("--only", default="", help="regular expression on document names")
    ap.add_argument("--json", type=Path, help="also write the scores as JSON")
    a = ap.parse_args()
    results = score_folder(a.truth, a.pred, a.only)
    if not results:
        raise SystemExit(f"no truth files in {a.truth}")
    print("\n".join(table_lines(results)))
    if a.json:
        a.json.write_text(
            json.dumps(
                {"overall": average(r["scores"] for r in results.values()), "documents": results},
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
