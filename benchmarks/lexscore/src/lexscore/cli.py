"""Command line: run tools, print the scoreboard, compare two runs, list misses."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
import time
from pathlib import Path

from . import __version__
from .counts import read
from .datasets import TASKS, Task, label_tasks
from .runner import ToolError, adapter_names, run
from .scoring import (
    METRICS,
    Document,
    Prediction,
    by_group,
    confidence_gap,
    difference,
    interval,
    judged,
    lines_of,
    score_document,
    total,
    trim,
)


def tasks_from(arguments: argparse.Namespace) -> dict[str, Task]:
    tasks = dict(TASKS)
    for path in arguments.labels or []:
        for file in sorted(path.glob("*.jsonl")) if path.is_dir() else [path]:
            tasks.update(label_tasks(file))
    return tasks


def chosen(tasks: dict[str, Task], names: list[str] | None) -> list[Task]:
    """Pick tasks by name, by capability or by a name's first part. All tasks when none are named."""
    picked = []
    for name in names or tasks:
        found = [t for t in tasks.values() if name in (t.name, t.capability) or t.name.startswith(f"{name}-")]
        if not found:
            raise SystemExit(f"no task called {name!r}; run `lexscore tasks` to see them")
        picked += [t for t in found if t not in picked]
    return picked


def documents_for(task: Task, split: str) -> list[Document]:
    return [d for d in task.load() if d.split == split]


def fingerprint(documents: list[Document]) -> str:
    """Identify the exact questions and answers, so old results are never mixed with new ones."""
    digest = hashlib.sha256()
    for d in documents:
        digest.update(repr((d.id, d.group, d.text, d.answers, d.ignore)).encode())
    return digest.hexdigest()[:16]


def result_path(folder: Path, task: Task, split: str, label: str) -> Path:
    return folder / split / task.name / f"{label}.json.gz"


def save(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(content).encode()))


def load(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()))


def predictions_for(task: Task, document: Document, found: list) -> list[Prediction]:
    predictions = [Prediction(*p) for p in found]
    if not task.by_line:
        return predictions
    return [
        Prediction(*line, p.value, p.confidence)
        for p in predictions
        for line in lines_of(document.text, (p.start, p.end))
    ]


def scored(task: Task, documents: list[Document], saved: dict) -> list[dict[str, int]]:
    return [
        score_document(d, predictions_for(task, d, found), task.edges)
        for d, found in zip(documents, saved["predictions"], strict=True)
    ]


def command_tasks(arguments: argparse.Namespace) -> None:
    for task in tasks_from(arguments).values():
        kind = "finds and false alarms" if task.exhaustive else "finds only"
        print(f"{task.name:22} {task.capability:10} {task.language}  {kind:22}  {task.source}")


def command_run(arguments: argparse.Namespace) -> None:
    label = arguments.label or arguments.adapter
    for task in chosen(tasks_from(arguments), arguments.tasks):
        documents = documents_for(task, arguments.split)
        if not documents:
            continue
        started = time.monotonic()
        try:
            results = run(
                arguments.adapter,
                task.capability,
                task.language,
                documents,
                arguments.python,
                arguments.source,
                arguments.workers,
                arguments.timeout,
            )
        except ToolError as error:
            print(f"{task.name}: skipped, {error}", file=sys.stderr)
            continue
        failures = [r.error for r in results if r.error]
        save(
            result_path(arguments.results, task, arguments.split, label),
            {
                "lexscore": __version__,
                "questions": fingerprint(documents),
                "seconds": sum(r.seconds for r in results),
                "characters": sum(len(d.text) for d in documents),
                "failures": len(failures),
                "predictions": [[[p.start, p.end, p.value, p.confidence] for p in r.predictions] for r in results],
            },
        )
        message = f"{task.name}: {len(documents)} documents in {time.monotonic() - started:.0f}s"
        if failures:
            message += f", {len(failures)} failed, first: {failures[0]}"
        print(message, file=sys.stderr)


def percent(value: float | None) -> str:
    return "" if value is None else f"{100 * value:.1f}"


def shown(value: float | None) -> str:
    return percent(value) or "n/a"


def gives_values(saved: dict) -> bool:
    return any(value is not None for found in saved["predictions"] for _, _, value, *_ in found)


def rows_for(arguments: argparse.Namespace, task: Task) -> list[dict]:
    folder = arguments.results / arguments.split / task.name
    files = sorted(folder.glob("*.json.gz")) if folder.is_dir() else []
    if not files:
        return []
    documents = documents_for(task, arguments.split)
    questions = fingerprint(documents)
    rows = []
    for file in files:
        saved = load(file)
        label = file.name.removesuffix(".json.gz")
        if saved["questions"] != questions:
            print(f"{task.name}: {label} was scored on different questions; run it again", file=sys.stderr)
            continue
        counts = scored(task, documents, saved)
        groups = by_group([d.group for d in documents], counts)
        summary = total(counts)
        metrics = {name: measure(summary) for name, measure in METRICS.items()}
        for name in metrics:
            if (
                (not task.exhaustive and ("precision" in name or "f1" in name))
                or (not task.exact_labels and name.startswith("exact"))
                or (name == "value_accuracy" and not gives_values(saved))
            ):
                metrics[name] = None
        sure = [
            item
            for d, found in zip(documents, saved["predictions"], strict=True)
            for item in judged(d, predictions_for(task, d, found), task.edges, not task.by_line and task.exact_labels)
        ]
        rows.append(
            {
                "task": task.name,
                "tool": label,
                "split": arguments.split,
                "headline": task.headline,
                "score": metrics[task.headline],
                "range": interval(groups, task.headline),
                "metrics": metrics,
                "counts": summary,
                "documents": len(documents),
                "groups": len(groups),
                "failures": saved["failures"],
                "characters_per_second": saved["characters"] / saved["seconds"] if saved["seconds"] else None,
                "ai_labels": task.ai_labels,
                "confidence_gap": confidence_gap(sure) if task.exhaustive else None,
                "confidences": len(sure),
            }
        )
    return sorted(rows, key=lambda r: -(r["score"] or 0))


HEADLINES = {
    "exact_f1": "exact F1",
    "overlap_f1": "overlap F1",
    "exact_recall": "exact finds",
    "overlap_recall": "overlap finds",
    "value_accuracy": "right value",
}


def command_report(arguments: argparse.Namespace) -> None:
    everything = []
    for task in chosen(tasks_from(arguments), arguments.tasks):
        rows = rows_for(arguments, task)
        everything += rows
        if not rows or arguments.json:
            continue
        measured = "agreement with AI labels" if task.ai_labels else "score"
        first = rows[0]
        print(f"\n### {task.name} ({arguments.split})\n")
        print(f"{first['documents']} documents, {first['counts']['gold']} answers. {task.source}. {task.note}".strip())
        print(
            f"\n| Tool | {HEADLINES[task.headline]}, {measured} | 95% range | Exact precision | Exact recall | Overlap precision | Overlap recall | Right value | Failed | Characters/s |"
        )
        print("|" + " --- |" * 10)
        for row in rows:
            low, high = row["range"] or (None, None)
            m = row["metrics"]
            speed = row["characters_per_second"]
            print(
                f"| {row['tool']} | {percent(row['score'])} | {percent(low)} to {percent(high)} "
                f"| {shown(m['exact_precision'])} | {shown(m['exact_recall'])} "
                f"| {shown(m['overlap_precision'])} | {shown(m['overlap_recall'])} "
                f"| {shown(m['value_accuracy'])} | {row['failures']} | {f'{speed:,.0f}' if speed else ''} |"
            )
        for row in rows:
            if row["confidence_gap"] is not None:
                print(
                    f"\n{row['tool']} states how sure it is for {row['confidences']} answers. "
                    f"On average that is {percent(row['confidence_gap'])} points away from how often it is right."
                )
    if arguments.json:
        json.dump(everything, sys.stdout, indent=1)
        print()


def pair(arguments: argparse.Namespace, task: Task) -> tuple[list[Document], dict, dict] | None:
    paths = [
        result_path(arguments.results, task, arguments.split, name) for name in (arguments.before, arguments.after)
    ]
    if not all(path.exists() for path in paths):
        return None
    documents = documents_for(task, arguments.split)
    before, after = (load(path) for path in paths)
    if {before["questions"], after["questions"]} != {fingerprint(documents)}:
        print(f"{task.name}: results are for different questions; run both again", file=sys.stderr)
        return None
    return documents, before, after


def command_compare(arguments: argparse.Namespace) -> int:
    """Print the change from one run to another. Fails if a score clearly dropped."""
    worse = compared = 0
    for task in chosen(tasks_from(arguments), arguments.tasks):
        found = pair(arguments, task)
        if not found:
            continue
        documents, before, after = found
        groups = [d.group for d in documents]
        first, second = (by_group(groups, scored(task, documents, saved)) for saved in (before, after))
        change = difference(first, second, task.headline)
        if not change:
            continue
        compared += 1
        gap, low, high = change
        verdict = "better" if low > 0 else "worse" if high < 0 else "no clear change"
        worse += verdict == "worse"
        measure = METRICS[task.headline]
        print(
            f"{task.name:22} {HEADLINES[task.headline]:12} {percent(measure(total(first))):>5} -> "
            f"{percent(measure(total(second))):>5}  {100 * gap:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})  {verdict}"
        )
    if not compared:
        raise SystemExit("nothing to compare; run both tools on the same tasks and split first")
    return 1 if worse else 0


def command_counts(arguments: argparse.Namespace) -> int:
    """Print scores from a counts file. With a second file, fails if a part clearly dropped."""
    parts, ai_labels = read(arguments.after)
    old = read(arguments.before)[0] if arguments.before else {}
    print("Agreement with AI labels." if ai_labels else "Score.", "F1 with its 95% range.\n")
    print("| Part | Labelled | Precision | Recall | F1 | 95% range | Change |")
    print("|" + " --- |" * 7)
    worse = 0
    for part, documents in parts.items():
        names = sorted(documents)
        groups = [documents[name][0] for name in names]
        rows = by_group(groups, [documents[name][1] for name in names])
        summary = total(rows)
        low, high = interval(rows, "exact_f1") or (None, None)
        change = ""
        if part in old:
            before = old[part]
            if {n: before[n][0] for n in before} != {n: documents[n][0] for n in names}:
                raise SystemExit(f"{part}: the two files cover different documents")
            gap = difference(by_group(groups, [before[name][1] for name in names]), rows, "exact_f1")
            if gap:
                verdict = "better" if gap[1] > 0 else "worse" if gap[2] < 0 else "no clear change"
                worse += verdict == "worse"
                change = f"{100 * gap[0]:+.1f} ({100 * gap[1]:+.1f} to {100 * gap[2]:+.1f}) {verdict}"
            # Expected when a part is only counted inside the facts that were found.
            labelled = sum(before[name][1]["gold"] for name in names)
            if labelled != summary["gold"]:
                change += f", {labelled} labelled before"
        precision, recall, f1 = (METRICS[f"exact_{m}"](summary) for m in ("precision", "recall", "f1"))
        print(
            f"| {part} | {summary['gold']} | {shown(precision)} | {shown(recall)} | {shown(f1)} "
            f"| {percent(low)} to {percent(high)} | {change} |"
        )
    return 1 if worse else 0


def command_misses(arguments: argparse.Namespace) -> None:
    """Show what a tool got wrong. Only for the tuning half."""
    task = tasks_from(arguments).get(arguments.task)
    if not task:
        raise SystemExit(f"no task called {arguments.task!r}")
    path = result_path(arguments.results, task, "dev", arguments.label)
    if not path.exists():
        raise SystemExit(f"no dev results for {arguments.label}; run it with --split dev first")
    documents = documents_for(task, "dev")
    saved = load(path)
    if saved["questions"] != fingerprint(documents):
        raise SystemExit("those results are for different questions; run the tool again")
    lines = []
    for document, found in zip(documents, saved["predictions"], strict=True):
        text = document.text
        spans = {
            s: p.value
            for p in predictions_for(task, document, found)
            if (s := trim(text, (p.start, p.end), task.edges))
        }
        matched = set()
        for answer in document.answers:
            gold = {s for span in answer.spans if (s := trim(text, span, task.edges))}
            touching = [s for s in spans if any(s[0] < g[1] and g[0] < s[1] for g in gold)]
            matched.update(touching)
            right_value = not answer.values or any(spans[s] in answer.values for s in touching)
            hit = bool(touching) if task.by_line else bool(gold & spans.keys())
            right = right_value if task.headline == "value_accuracy" else hit and right_value
            if gold and not right:
                got = [(text[a:b], spans[a, b]) for a, b in touching]
                lines.append(
                    f"missed {text[slice(*min(gold))]!r} {list(answer.values) or ''} got {got}  [{document.id}]"
                )
        if task.exhaustive:
            for a, b in spans.keys() - matched:
                if not any(a < y and x < b for x, y in document.ignore):
                    lines.append(f"false alarm {text[a:b]!r} in {text[max(0, a - 40) : b + 40]!r}  [{document.id}]")
    print(f"{len(lines)} problems; showing up to {arguments.limit}")
    for line in random.Random(arguments.seed).sample(lines, min(arguments.limit, len(lines))):
        print("-", line.replace("\n", " "))


def parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--labels", type=Path, action="append", help="extra label file or folder")
    shared.add_argument("--results", type=Path, default=Path("lexscore-results"), help="where runs are kept")
    many = argparse.ArgumentParser(add_help=False)
    many.add_argument("--tasks", nargs="+", metavar="TASK", help="task names or capabilities; default all")
    many.add_argument("--split", choices=("dev", "test"), default="dev", help="dev to tune, test to confirm")
    top = argparse.ArgumentParser(prog="lexscore", description=__doc__)
    commands = top.add_subparsers(dest="command", required=True)

    commands.add_parser("tasks", parents=[shared], help="list the tasks").set_defaults(run=command_tasks)

    p = commands.add_parser("run", parents=[shared, many], help="run a tool and keep its answers")
    p.add_argument("adapter", help=f"{', '.join(adapter_names())}, or the path of your own adapter")
    p.add_argument("--label", help="name for this run; default the adapter's name")
    p.add_argument("--python", default=sys.executable, help="the Python that has the tool installed")
    p.add_argument("--source", help="a checkout to import the tool from")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--timeout", type=float, default=60, help="seconds allowed per document")
    p.set_defaults(run=command_run)

    p = commands.add_parser("report", parents=[shared, many], help="print the scoreboard")
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=command_report)

    p = commands.add_parser("compare", parents=[shared, many], help="compare two runs; fails on a clear drop")
    p.add_argument("before")
    p.add_argument("after")
    p.set_defaults(run=command_compare)

    p = commands.add_parser("counts", help="show counts from another scorer; fails on a clear drop")
    p.add_argument("after", type=Path, help="counts file to show")
    p.add_argument("--before", type=Path, help="counts file to compare it with")
    p.set_defaults(run=command_counts)

    p = commands.add_parser("misses", parents=[shared], help="show mistakes on the tuning half")
    p.add_argument("task")
    p.add_argument("label")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=command_misses)
    return top


def main(arguments: list[str] | None = None) -> int:
    parsed = parser().parse_args(arguments)
    return parsed.run(parsed) or 0


if __name__ == "__main__":
    sys.exit(main())
