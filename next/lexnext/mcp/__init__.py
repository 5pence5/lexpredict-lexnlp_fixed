"""Lets Claude and other assistants read contracts on this computer with this package.

``python -m lexnext.mcp FOLDER`` starts a server for the Model Context Protocol (MCP).
Only the server itself needs the ``mcp`` package. :class:`Toolbox` works without it.
"""

from __future__ import annotations

from .folders import Folders, RefusedError
from .tools import Toolbox

__all__ = ["Folders", "RefusedError", "Toolbox"]
