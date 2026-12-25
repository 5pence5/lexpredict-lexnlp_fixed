# SPDX-License-Identifier: MIT
"""The words that answer CUAD's 41 questions about a contract, found by a small network.

Optional. It needs the packages that ``lexnext.models`` names and a model
folder, and no model comes with the package. See the README in this folder.
"""

from .extractor import PassageExtractor, register_with
from .network import Passage, PassageNetwork
from .questions import KINDS, NAMES

__all__ = ["KINDS", "NAMES", "Passage", "PassageExtractor", "PassageNetwork", "register_with"]
