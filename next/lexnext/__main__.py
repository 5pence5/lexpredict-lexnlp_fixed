"""Lets ``python -m lexnext`` work like the installed command."""

from __future__ import annotations

from lexnext.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
