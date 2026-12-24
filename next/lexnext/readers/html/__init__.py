# SPDX-License-Identifier: MIT
"""Reads contracts saved as web pages, such as the exhibits on EDGAR."""

from __future__ import annotations

from .reader import MAX_BYTES, HtmlReadError, read_html

__all__ = ["MAX_BYTES", "HtmlReadError", "read_html"]
