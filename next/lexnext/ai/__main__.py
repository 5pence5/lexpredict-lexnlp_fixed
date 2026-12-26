r"""Ask about a contract from the command line.

python -m lexnext.ai lease.docx "Who pays for repairs?" --ollama gemma4:e4b-it-qat
python -m lexnext.ai lease.docx "Who pays for repairs?" --claude claude-opus-5-6 \
        --allow-send-to api.anthropic.com
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from lexnext import open_document
from lexnext.ai import AIError, Answer, Asker, Claude, Model, Ollama


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command. Returns 0 if every question was answered, 1 if not, 2 for errors."""
    parser = argparse.ArgumentParser(
        prog="python -m lexnext.ai",
        description="Ask a language model about a contract. Every quote is checked.",
    )
    parser.add_argument("file", type=Path, help="a Word, PDF or text file")
    parser.add_argument("question", nargs="+")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--ollama", metavar="MODEL", help="a model in Ollama on this machine")
    which.add_argument("--claude", metavar="MODEL", help="a hosted Claude model")
    parser.add_argument("--allow-send-to", metavar="HOST", help="let the text be sent to this host")
    parser.add_argument("--context", type=int, help="tokens the model can read at once")
    parser.add_argument(
        "--hide", action="append", default=[], metavar="NAME", help="hide a name from the model"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the first requests without sending them"
    )
    parser.add_argument("--json", action="store_true", help="print full results as JSON lines")
    options = parser.parse_args(arguments)
    model: Model
    if options.ollama:
        model = Ollama(
            options.ollama,
            context_tokens=options.context or 8192,
            allow_send_to=options.allow_send_to,
        )
    else:
        model = Claude(
            options.claude,
            context_tokens=options.context or 200_000,
            allow_send_to=options.allow_send_to,
        )
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        text = open_document(options.file).text
        asker = Asker(model, mask=options.hide)
        if options.dry_run:
            print(
                "Preview of the first requests only. Later requests may include other passages.",
                file=sys.stderr,
            )
            for request in asker.preview(text, options.question):
                print(request.system, request.document, request.task, sep="\n\n")
            return 0
        answers = asker.ask_many(text, options.question)
    except (AIError, OSError, ValueError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for answer in answers:
        print(json.dumps(answer.to_dict(), ensure_ascii=False) if options.json else _show(answer))
    return 0 if all(answers) else 1


def _show(answer: Answer) -> str:
    said = answer.text or answer.status.replace("_", " ")
    label = "A (check the text)" if answer.status == "check_the_text" else "A"
    lines = [f"Q: {answer.question}", f"{label}: {said}"]
    lines += [f'   "{" ".join(q.text.split())}" ({q.start}-{q.end})' for q in answer.quotes]
    lines += [f"   note: {issue.message}" for issue in answer.issues]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
