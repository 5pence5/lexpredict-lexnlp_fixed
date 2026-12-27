# SPDX-License-Identifier: MIT
"""Commands for the contract set. Run ``python -m next.dataset`` for the list."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from . import compare, export, quick, records, review, spans, store, texts


def show(args: argparse.Namespace) -> int:
    print(spans.numbered(store.text(args.id)))
    return 0


def _diagnostic(message: str) -> None:
    """Keep suggested JSON strings usable on terminals with a limited encoding."""
    encoding = getattr(sys.stdout, "encoding", None)
    if encoding and not message.isascii():
        # Check before writing. A stream configured to replace errors would
        # otherwise silently change a quote. Python backslash escapes for
        # non-BMP characters aren't valid JSON, so let json encode them.
        try:
            message.encode(encoding)
        except UnicodeEncodeError:
            message = "".join(c if c.isascii() else json.dumps(c)[1:-1] for c in message)
    print(message)


def _impact(name: str, text: str, proposed: dict) -> dict[str, Any]:
    """Report the impact of a candidate without copying it into the live passes."""
    current = store.labels(name)
    if current.get("id") != name:
        raise ValueError("the current label file has the wrong contract id")
    if errors := records.check(current, text):
        raise ValueError("cannot compare against invalid current labels\n" + "\n".join(errors))
    return review.impact(current, proposed)


def _print_impact(report: dict[str, Any]) -> None:
    if not any(report.values()):
        _diagnostic("No changes to current records.")
        return
    for key, fields in report["edits"].items():
        _diagnostic(f"  {key} would change: {', '.join(fields)}")
    for field, action in (
        ("added", "New records"),
        ("removed", "Removed records"),
        ("linked", "Changed through linked claims"),
        ("lost_checks", "Approvals that would no longer match"),
        ("lost_disputes", "Disputes that would lose their record"),
    ):
        if ids := report[field]:
            _diagnostic(f"  {action}: {', '.join(ids)}")


@dataclasses.dataclass
class _DraftCheck:
    file: str
    contract: str
    impact_status: str
    stage: str = "input"
    source_sha256: str | None = None
    counts: dict[str, int] | None = None
    problems: list[str] = dataclasses.field(default_factory=list)
    quote_issues: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    impact: dict[str, Any] | None = None

    def show(self) -> None:
        if self.counts is not None:
            _diagnostic(f"{self.file}: " + ", ".join(f"{n} {layer}" for layer, n in self.counts.items()))
            if self.stage == "complete":
                _diagnostic("No problems.")
        for problem in self.problems:
            _diagnostic(problem)
        if self.impact_status == "skipped":
            _diagnostic(f"{self.file}: Impact comparison skipped. Fix the errors and rerun --impact.")
        if self.impact is not None:
            _print_impact(self.impact)


def _check_file(path: Path, *, impact: bool, suggest: bool, structured: bool) -> _DraftCheck:
    name = path.name.split(".")[0]
    report = _DraftCheck(path.name, name, "skipped" if impact else "not_requested")
    try:
        draft = store.read_json(path)
        report.stage = "source"
        text = store.text(name)
    except ValueError as error:
        report.problems.append(str(error))
        return report
    except OSError as error:
        report.problems.append(f"{path.name}: cannot read the contract text: {error}")
        return report
    report.stage = "records"
    report.source_sha256 = records.digest(text)
    out, report.problems = records.build(
        draft, text, suggest=suggest, quote_issues=report.quote_issues if structured else None
    )
    report.counts = {layer: len(out[layer]) for layer in records.LAYERS}
    if report.problems:
        return report
    if impact:
        report.stage = "impact"
        try:
            report.impact = _impact(name, text, out)
        except ValueError as error:
            report.problems.append(f"{path.name}: {error}")
            report.impact_status = "error"
            return report
        report.impact_status = "complete"
    report.stage = "complete"
    return report


def check_draft(args: argparse.Namespace) -> int:
    failed = 0
    structured = getattr(args, "json", False)
    for path in args.files:
        report = _check_file(
            path,
            impact=getattr(args, "impact", False),
            suggest=getattr(args, "suggest", False),
            structured=structured,
        )
        if structured:
            row = {"schema": "draft-check/1", "ok": not report.problems, **dataclasses.asdict(report)}
            print(json.dumps(row), flush=True)
        else:
            report.show()
        failed |= bool(report.problems)
    return failed


def _selected(sources: dict, args: argparse.Namespace) -> dict:
    split = getattr(args, "split", None)
    return {name: entry for name, entry in sources.items() if not split or entry["split"] == split}


def check(args: argparse.Namespace) -> int:
    failed = 0
    for name in _selected(texts.sources(), args):
        try:
            data = store.labels(name)
            problems = records.check(data, store.text(name))
            if data.get("id") != name:
                problems.append("the contract id does not match the file name")
        except (ValueError, OSError) as error:
            problems = [str(error)]
        for problem in problems:
            print(f"{name}: {problem}")
            failed = 1
    print("Problems found." if failed else "Every label file is sound.")
    return failed


def agree(args: argparse.Namespace) -> int:
    total: Counter[str] = Counter()
    for name in args.ids or store.names():
        both = [store.draft(name, side) for side in (args.a, args.b)]
        if all(both):
            total += compare.compare(*[records.build(d, store.text(name))[0] for d in both if d])
    print(compare.report(total))
    return 0


def _built(name: str, side: str, text: str) -> dict:
    draft = store.draft(name, side)
    if draft is None:
        raise ValueError(f"There is no draft {name}.{side}.json")
    out, problems = records.build(draft, text)
    if problems:
        raise ValueError("\n".join(f"{name}.{side}.json: {problem}" for problem in problems))
    return out


def diff(args: argparse.Namespace) -> int:
    text = store.text(args.id)
    print(compare.differences(_built(args.id, args.a, text), _built(args.id, args.b, text)))
    return 0


def _settled(name: str, source: dict, submissions: list[dict]) -> dict:
    """Check one contract and its review history in memory."""
    text = store.text(name)
    drafts = []
    errors = []
    for side in ("final", "a", "b"):
        try:
            drafts.append(_built(name, side, text))
        except ValueError as error:
            errors.append(str(error))
    if errors:
        raise ValueError("\n".join(errors))
    out, first, second = drafts
    asked = store.disputes(name)
    current = {item["id"] for layer in records.LAYERS for item in out[layer]}
    if missing := asked["disputed"].keys() - current:
        # A correction can remove the disputed record. Preserve its history
        # without transferring the earlier judgement to another label.
        print(f"{name}.check.json: disputes without a current record: {', '.join(sorted(missing))}")
    found = [{i for layer in compare.pairs(out, passed).values() for i in layer} for passed in (first, second)]
    for layer in records.LAYERS:
        for record in out[layer]:
            sides = [side for side, ids in zip("ab", found, strict=True) if record["id"] in ids]
            record["found_by"] = "".join(sides) or "settling"
            if question := asked["disputed"].get(record["id"]):
                record["disputed"] = " Should be: ".join(question.values())
    data = store.prepare(name, source, out, source_text=text, guide=asked.get("guide", store.GUIDE))
    warnings: list[str] = []
    outstanding = review.apply(data, submissions, text=text, warnings=warnings)
    if submissions:
        for problem in warnings + outstanding:
            print(f"{name}: {problem}")
    if problems := records.check(data, text):
        raise ValueError("\n".join(problems))
    return data


def _review_changes(path: Path, data: dict, submissions: list[dict], *, preview: bool, allow_missing: bool) -> None:
    """Flag lost review inputs and identify approvals that a rebuild would remove."""
    if not path.exists():
        return
    try:
        old = store.read_json(path)
    except ValueError:
        # A rebuild can restore a damaged output from the original drafts.
        print(f"{path.name}: cannot compare review history with the unreadable label file.")
        return
    if old.get("labelled_by") == "human":
        raise ValueError("cannot replace human labels with labels rebuilt from AI drafts")
    if "id" in old and old["id"] != data["id"]:
        raise ValueError(f"{path.name}: contract id does not match the file name")
    if "sha256" in old and old["sha256"] != data["sha256"]:
        # A changed sentence can reverse a duty even when all the quotes still resolve.
        raise ValueError(f"{path.name}: contract text has changed. Restore the matching edition before rebuilding.")

    def ids(labels: dict, key: str) -> set[str]:
        return {
            row["id"]
            for layer in records.LAYERS
            if isinstance(labels.get(layer), list)
            for row in labels[layer]
            if isinstance(row, dict) and isinstance(row.get("id"), str) and key in row
        }

    previous, rebuilt = ids(old, "id"), ids(data, "id")
    if previous and not rebuilt:
        raise ValueError(f"{data['id']}.final.json: no records. Restore the completed draft before rebuilding.")
    if removed := previous - rebuilt:
        print(f"{path.name}: records to remove ({len(removed)}): {', '.join(sorted(removed))}")
    if old.get("review") and not submissions:
        print(f"{path.name}: no review downloads found for this previously reviewed contract.")
    if reopened := ids(old, "checked") - ids(data, "checked"):
        print(f"{path.name}: removing checks from {len(reopened)} records: {', '.join(sorted(reopened))}")
    if removed := ids(old, "disputed") - ids(data, "disputed"):
        check = f"{data['id']}.check.json"
        if not (store.DRAFTS / check).exists():
            raise ValueError(f"missing {check} would drop existing disputes. Restore the third check first.")
        print(f"{path.name}: removing disputes for {', '.join(sorted(removed))}")
    summary = old.get("review")
    if summary and not submissions and not store.REVIEWS.is_dir():
        message = f"{path.name}: missing review directory. Restore the original downloads before rebuilding."
        if not preview:
            raise ValueError(message)
        print(f"{message} Rebuild blocked.")
    elif isinstance(summary, dict) and (losses := review.missing_inputs(summary, data, submissions)):
        message = f"{path.name}: " + ". ".join(losses) + "."
        if old.get("labelled_by") != data["labelled_by"]:
            message += f" Status would change from {old.get('labelled_by')} to {data['labelled_by']}."
        if allow_missing:
            print(f"{message} Missing reviews explicitly allowed for this contract.")
        else:
            message += f" Restore the downloads or confirm withdrawal with --allow-missing-reviews {data['id']}."
            if not preview:
                raise ValueError(message)
            print(f"{message} Rebuild blocked.")


def finish(args: argparse.Namespace) -> int:
    """Rebuild every selected contract, checking the entire batch before writing anything."""
    sources = texts.sources()
    selected = _selected(sources, args)
    preview = getattr(args, "dry_run", False)
    allowed = set(getattr(args, "allow_missing_reviews", []))
    if outside := allowed - selected.keys():
        raise SystemExit(f"--allow-missing-reviews outside the selected contracts: {', '.join(sorted(outside))}")
    try:
        groups, pages = store.submissions(include_download=True)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if unknown := groups.keys() - sources.keys():
        raise SystemExit(f"Reviews for unknown contracts: {', '.join(sorted(unknown))}")
    changes = []
    current = {}
    errors = []
    for name, source in selected.items():
        try:
            submissions = groups.get(name, [])
            data = _settled(name, source, submissions)
            if pages and name in groups:
                current[name] = review.fingerprints(data)
            if change := store.pending(data):
                _review_changes(change[0], data, submissions, preview=preview, allow_missing=name in allowed)
                changes.append(change)
        except (ValueError, OSError) as error:
            errors.append(f"{name}: {error}")
    if errors:
        raise SystemExit("\n".join([*errors, "No label files were written."]))
    if pages:
        print(quick.tally(pages, current=current))
    if preview:
        for path, _ in changes:
            print(f"Would write {path.name}")
        print(f"Checked {len(selected)} contracts. Files to update: {len(changes)}. No label files were written.")
        return 0
    for path, content in changes:
        store.replace_label(path, content)
    return check(args)


def _contract(name: str) -> tuple[dict, str]:
    data, text = store.labels(name), store.text(name)
    if data.get("id") != name or data.get("sha256") != records.digest(text):
        raise SystemExit(f"The labels do not match the current text of {name}.")
    if problems := records.check(data, text):
        raise SystemExit("\n".join(f"{name}.json: {problem}" for problem in problems))
    return data, text


def review_page(args: argparse.Namespace) -> int:
    store.write_page(args.out, review.page(*_contract(args.id)))
    print(f"Open {args.out} in a browser. Put the file it downloads in {store.REVIEWS}, then run finish.")
    return 0


def _questions(path: Path, files: dict[str, tuple[dict, str]], known: set[str]) -> dict[tuple[str, str], str]:
    """Keep named questions for the selected contracts. Report stale labels."""
    first = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        words = line.split(maxsplit=2)
        if len(words) < 2:
            raise SystemExit(f"{path}:{number}: expected a contract and a label")
        name, label, *question = words
        if name not in known:
            raise SystemExit(f"{path}:{number}: unknown contract {name}")
        if name not in files:
            continue
        if (name, label) in first:
            raise SystemExit(f"{path}:{number}: duplicate question for {name} {label}")
        data, _ = files[name]
        if not any(r["id"] == label for layer in records.LAYERS if layer != "clauses" for r in data[layer]):
            print(f"{path}:{number}: skipping {name} {label}, no such quick label", file=sys.stderr)
            continue
        first[name, label] = " ".join(question)
    if not first:
        raise SystemExit(f"{path}: no matching questions for the selected contracts")
    return first


def quick_page(args: argparse.Namespace) -> int:
    sources = texts.sources()
    names = [name for name, source in sources.items() if not args.split or source["split"] == args.split]
    if outside := set(args.ids) - set(names):
        raise SystemExit(f"Contracts outside the selected set: {', '.join(sorted(outside))}")
    files = {name: _contract(name) for name in args.ids or names}
    first = _questions(args.first, files, set(sources)) if args.first else {}
    if args.disputed:
        # Keep related claims together in source order. The checker's reason
        # stays folded until the reviewer asks for it.
        for name, (data, _) in files.items():
            pending = [
                (records.main_span(layer, r)["start"], r["id"])
                for layer in records.LAYERS
                if layer != "clauses"
                for r in data[layer]
                if "disputed" in r and not r.get("checked")
            ]
            for _, record in sorted(pending):
                first[name, record] = ""
        if not first:
            raise SystemExit("No disputed labels left to check in this selection.")
    sample = args.random
    if sample is None:
        sample = 0 if args.disputed else 20
    try:
        html = quick.page(files, args.doubtful, sample, first, context=args.context)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    store.write_page(args.out, html, questions=args.first)
    print(f"Open {args.out}. Save the quick.<name>.<page>.json download in {store.REVIEWS}, then run finish.")
    return 0


def scoreboard(args: argparse.Namespace) -> int:
    selected = _selected(texts.sources(), args)
    if not selected:
        raise ValueError("No contracts selected for export.")

    def rows() -> Iterator[str]:
        for name, source in selected.items():
            data, text = _contract(name)
            if data.get("split") != source["split"]:
                raise ValueError(f"{name}.json: split does not match sources.toml")
            for field in ("language", "group", "jurisdiction", "type", "page", "licence"):
                value = data.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{name}.json: export needs a nonempty {field}")
            if any("mentions" not in party for party in data["parties"]):
                raise ValueError(f"{name}.json: export needs mentions for every party")
            yield json.dumps(export.flat(data, text), ensure_ascii=False) + "\n"

    store.write_export(args.out, rows())
    return 0


def cuad(args: argparse.Namespace) -> int:
    """How much of what CUAD's lawyers marked is labelled here too."""
    args.cache.mkdir(parents=True, exist_ok=True)
    total: Counter[str] = Counter()
    for name, source in texts.sources().items():
        if "cuad" in source:
            total += compare.against_cuad(store.labels(name), texts.cuad_answers(source["cuad"], args.cache))
    for kind in sorted({key.rsplit(".", 1)[0] for key in total}):
        print(f"{kind}: {total[f'{kind}.found']} of {total[f'{kind}.of']}")
    return 0


def fetch(args: argparse.Namespace) -> int:
    """Rebuild every text from its source and say which no longer match."""
    args.cache.mkdir(parents=True, exist_ok=True)
    changed = 0
    for name, source in texts.sources().items():
        same = texts.make(source, args.cache) == store.text(name)
        changed |= not same
        print(f"{name}: {'same' if same else 'DIFFERENT'}")
    return int(changed)


def main() -> int:
    parser = argparse.ArgumentParser(prog="next.dataset", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def add(name: str, action: object, help_text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text)
        command.set_defaults(action=action)
        return command

    add("show", show, "print a contract with numbered units").add_argument("id")
    command = add("check-draft", check_draft, "check drafts and list what to fix")
    command.add_argument("files", nargs="+", type=Path)
    command.add_argument("--json", action="store_true", help="write one JSON diagnostic per input file")
    command.add_argument("--suggest", action="store_true", help="show source excerpts to inspect for failed quotes")
    command.add_argument(
        "--impact", action="store_true", help="compare valid drafts to current labels and flag affected checks"
    )
    command = add("check", check, "check every expected label file")
    command.add_argument("--split", choices=("dev", "test"), help="only check contracts in this split")
    command = add("diff", diff, "show where two drafts of one contract differ")
    command.add_argument("id")
    command.add_argument("-a", default="a")
    command.add_argument("-b", default="b")
    command = add("finish", finish, "turn the settled drafts into label files")
    command.add_argument(
        "--dry-run", action="store_true", help="list the label files that would change without writing"
    )
    command.add_argument("--split", choices=("dev", "test"), help="only rebuild contracts in this split")
    command.add_argument(
        "--allow-missing-reviews",
        action="append",
        default=[],
        metavar="CONTRACT",
        help="acknowledge withdrawn reviews for one contract (repeat for each affected contract)",
    )
    command = add("agree", agree, "measure how far two sets of drafts agree")
    command.add_argument("ids", nargs="*")
    command.add_argument("-a", default="a")
    command.add_argument("-b", default="b")
    command = add("review", review_page, "make the page a person checks labels on")
    command.add_argument("id")
    command.add_argument("out", type=Path)
    command = add("quick", quick_page, "make a phone page for checking the most doubtful labels")
    command.add_argument("out", type=Path)
    command.add_argument("ids", nargs="*")
    command.add_argument("--split", choices=("dev", "test"), help="only read contracts from this split")
    selection = command.add_mutually_exclusive_group()
    selection.add_argument(
        "--first", type=Path, help="a file naming labels to ask about first: contract, label, question"
    )
    selection.add_argument("--disputed", action="store_true", help="all unchecked disputes in contract order")
    command.add_argument("--context", action="store_true", help="embed the full text of contracts shown on cards")
    command.add_argument("--doubtful", type=int, default=20, help="size of the default priority sample")
    command.add_argument("--random", type=int, help="extra random labels (default 20, or 0 with --disputed)")
    command = add("scoreboard", scoreboard, "write the set in the scoreboard's format")
    command.add_argument("out", type=Path)
    command.add_argument("--split", choices=("dev", "test"), help="only export contracts in this split")
    add("cuad", cuad, "compare with CUAD's own labels").add_argument(
        "--cache", type=Path, default=Path("/tmp/contract-sources")
    )
    add("fetch", fetch, "rebuild the texts from their sources and compare").add_argument(
        "--cache", type=Path, default=Path("/tmp/contract-sources")
    )
    args = parser.parse_args()
    try:
        return args.action(args)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    sys.exit(main())
