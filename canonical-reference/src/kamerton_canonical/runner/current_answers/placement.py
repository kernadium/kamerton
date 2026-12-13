"""Physical placement of current answer data, without generation or semantic identity."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

ANSWER_ROOTS: Final = (
    "docs/evidence/goldens/v1",
    "docs/evidence/goldens/tolerance-calibration",
)


class AnswerDirectoryError(ValueError):
    """An explicit data location is outside current stores or violates path custody."""


def answer_directory(source_root: Path, logical_root: str) -> Path:
    """Locate current answer data without relocating source registries or changing identities.

    An explicit location is an absolute extracted repository-shaped directory. A missing
    or unsafe override refuses rather than falling back to another answer set.
    """
    if logical_root not in ANSWER_ROOTS:
        raise AnswerDirectoryError("answer directory is outside the current answer stores")
    override = os.environ.get("KAMERTON_ANSWERS_ROOT")
    root = source_root if override is None else Path(override)
    if override is not None and (not override or not root.is_absolute()):
        raise AnswerDirectoryError("KAMERTON_ANSWERS_ROOT must name an absolute answer directory")
    root = root.absolute()
    directory = root / logical_root
    if directory.resolve(strict=True) != directory or not directory.is_dir():
        raise AnswerDirectoryError("answer directory must be a regular directory without symlinks")
    return directory
