"""Recording provenance binds source bytes without retaining a private Git history."""

from __future__ import annotations

import hashlib
import runpy
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

_SOURCE = Path(__file__).parents[1] / "scripts" / "recording_identity.py"
_NAMESPACE = runpy.run_path(str(_SOURCE))
_SNAPSHOT = cast(Callable[[Path], dict[str, str]], _NAMESPACE["recording_source_snapshot"])
_SCOPES = cast(tuple[tuple[str, str], ...], _NAMESPACE["SOURCE_SCOPES"])
_REQUIRED = cast(tuple[str, ...], _NAMESPACE["REQUIRED_INPUTS"])


def _populate(root: Path) -> None:
    for relative in (*_REQUIRED, *(f"{scope}/example{pattern[1:]}" for scope, pattern in _SCOPES)):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"recording input\n")


def test_should_bind_actual_bytes_when_a_recording_source_changes(tmp_path: Path) -> None:
    # Given: every declared scope and exact required input exists.
    _populate(tmp_path)
    before = _SNAPSHOT(tmp_path)
    changed = _REQUIRED[0]
    # When: a producer source changes without a Git commit.
    (tmp_path / changed).write_bytes(b"changed producer\n")
    after = _SNAPSHOT(tmp_path)
    # Then: only its content identity changes; no private commit identity is needed.
    assert list(after) == sorted(after)
    assert before.keys() == after.keys()
    assert [path for path in after if before[path] != after[path]] == [changed]
    assert after[changed] == hashlib.sha256(b"changed producer\n").hexdigest()


@pytest.mark.parametrize("problem", ("missing", "symlink", "empty-scope", "linked-subdirectory"))
def test_should_refuse_incomplete_provenance_when_a_declared_input_is_invalid(
    tmp_path: Path, problem: str
) -> None:
    # Given: a source snapshot with a missing input, a symlink or an empty scope.
    _populate(tmp_path)
    target = tmp_path / _REQUIRED[0]
    if problem == "empty-scope":
        target = tmp_path / _SCOPES[0][0] / "example.py"
    target.unlink()
    if problem == "symlink":
        target.symlink_to(tmp_path / _REQUIRED[1])
    if problem == "linked-subdirectory":
        target.write_bytes(b"recording input\n")
        (tmp_path / _SCOPES[0][0] / "linked").symlink_to(tmp_path / "canonical-reference/src")
    # When / Then: capture refuses instead of claiming a partial source snapshot.
    with pytest.raises(ValueError, match="recording source"):
        _SNAPSHOT(tmp_path)
