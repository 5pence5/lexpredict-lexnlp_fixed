# SPDX-License-Identifier: MIT
"""What can go wrong with a model. Both errors can be pickled."""

from __future__ import annotations

from lexnext.core.errors import CoreError


class ModelUnavailableError(CoreError, RuntimeError):
    """There is no such model here, or a package that runs it is not installed.

    An extractor may catch this and go on without the model.
    """


class ModelFileError(CoreError, ValueError):
    """The model is here, but it is damaged, changed or not safe to load.

    Do not catch this to go on without the model: the user should know.
    """
