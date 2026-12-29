"""One engine that uses every small model it finds in a folder.

Nothing is downloaded. Without a model for something, the rules do it alone.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

from lexnext.core.api import load_plugins
from lexnext.core.engine import Engine
from lexnext.core.registry import Registry
from lexnext.extractors.clauses.neural import register_with as add_clauses
from lexnext.extractors.facts import register_with as add_facts
from lexnext.extractors.keyfacts.plugin import register_with as add_ends
from lexnext.extractors.keyfacts.plugin import register_with_finder as add_rules
from lexnext.extractors.money.plugin import register_with_model as add_money
from lexnext.extractors.obligations.plugin import register as add_obligations
from lexnext.extractors.passages import register_with as add_passages
from lexnext.extractors.terms.plugin import register as add_terms
from lexnext.models import MANIFEST, ModelUnavailableError, read_manifest

FOLDER_VARIABLE: Final = "LEXNEXT_MODELS"

type _Add = Callable[[Registry, Path], None]

# The id in a model's own description, the plug-ins it takes the place of, and how to add it.
_USES: Final[Mapping[str, tuple[frozenset[str], _Add]]] = {
    "clause-types": (frozenset({"extractors.clauses"}), add_clauses),
    "contract-end": (frozenset({"extractors.keyfacts"}), add_ends),
    "contract-facts": (frozenset({"extractors.parties", "extractors.deadlines"}), add_facts),
    "contract-rules": (frozenset({"extractors.keyfacts"}), add_rules),
    "contract-passages": (frozenset(), add_passages),
    "money-purpose": (frozenset({"extractors.money"}), add_money),
    "obligations": (frozenset({"extractors.obligations"}), add_obligations),
    "terms": (frozenset({"extractors.terms"}), add_terms),
}

# Two models for one plug-in would report everything twice, so the first is used alone.
_INSTEAD_OF: Final[Mapping[str, str]] = {"contract-rules": "contract-end"}


def models_in(folder: str | Path | None = None) -> dict[str, Path]:
    """Return the models in a folder that :func:`engine_with_models` can use, by their id.

    Each model is a folder of its own inside ``folder``, whatever it is called. Without
    ``folder``, the environment variable ``LEXNEXT_MODELS`` says where to look.
    ``contract-rules`` takes the place of ``contract-end`` when a folder has both.
    """
    given = folder if folder is not None else os.environ.get(FOLDER_VARIABLE)
    if not given:
        raise ModelUnavailableError(f"give a folder with models, or set {FOLDER_VARIABLE}")
    root = Path(given)
    if not root.is_dir():
        raise ModelUnavailableError(f"there is no folder {root}")
    found: dict[str, Path] = {}
    for inside in sorted(p.parent for p in root.glob(f"*/{MANIFEST}")):
        name = read_manifest(inside).id
        if name not in _USES:
            continue
        if name in found:
            raise ModelUnavailableError(
                f"{found[name].name} and {inside.name} are both a model {name!r}; keep one"
            )
        found[name] = inside
    for name, other in _INSTEAD_OF.items():
        if name in found:
            found.pop(other, None)
    return found


def engine_with_models(folder: str | Path | None = None) -> Engine:
    """Return an engine with every installed plug-in, and every model in a folder.

    Raises ``ModelUnavailableError`` when there is no model that can be used, or when
    the packages of the extra ``models`` are missing (on first use). ``provenance`` of
    each result says whether a model took part: ``terms.model``, not ``terms.contract``.
    """
    found = models_in(folder)
    if not found:
        raise ModelUnavailableError(
            f"no model in that folder can be used; known models: {', '.join(_USES)}"
        )
    registry = Registry()
    load_plugins(registry, skip={plugin for name in found for plugin in _USES[name][0]})
    for name, path in found.items():
        _USES[name][1](registry, path)
    return Engine(registry)


__all__ = ["engine_with_models", "models_in"]
