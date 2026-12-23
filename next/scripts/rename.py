"""Renames the package everywhere, once a name is chosen.

Usage: python scripts/rename.py NEW_NAME
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

OLD = "lexnext"
ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT.parent / ".github" / "workflows" / "next.yml"
SUFFIXES = {".py", ".md", ".toml", ".yml", ".json", ".lock", ".html", ".js"}


def main() -> None:
    """Rename folders and replace the name in every text file."""
    if len(sys.argv) != 2 or not re.fullmatch(r"[a-z][a-z0-9_]*", sys.argv[1]):
        raise SystemExit(__doc__)
    new = sys.argv[1]
    files = [
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.suffix in SUFFIXES
        and not {".venv", "node_modules", ".git"}.intersection(path.parts)
    ]
    if WORKFLOW.exists():
        files.append(WORKFLOW)
    changed = 0
    for path in files:
        text = path.read_text(encoding="utf-8")
        if OLD in text:
            path.write_text(text.replace(OLD, new), encoding="utf-8")
            changed += 1
    # Deepest first, so that parents still exist under their old names.
    for path in sorted(ROOT.rglob(f"*{OLD}*"), key=lambda p: -len(p.parts)):
        if ".venv" not in path.parts:
            path.rename(path.with_name(path.name.replace(OLD, new)))
    print(f"changed {changed} files; now run: uv sync && uv run pytest")


if __name__ == "__main__":
    main()
