"""Authenticated byte ingress and create-once files for native graph test evidence.

This leaf handles custody only: no graph execution, numerical judging or qualification claim.
"""

from __future__ import annotations

import os
from pathlib import Path

from kamerton_benchmark.jsonio import (
    JsonObject,
    open_authenticated_directory,
    open_parent_at,
    read_regular_file,
    sha256_bytes,
    validate_artifact_path,
    validate_relative_path,
    write_new_at,
)

MAXIMUM_CAPTURE_BYTES = 64 * 1024 * 1024


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def retained(root: Path, reference: JsonObject) -> bytes:
    """Authenticate original bytes without repairing a path, count or digest."""
    relative = reference.get("path")
    require(type(relative) is str, "capture path is not a string")
    assert isinstance(relative, str)
    validate_artifact_path(relative, "native graph retained path", 16, 512)
    path = root / relative
    require(path.resolve().is_relative_to(root.resolve()), "capture path escapes owner")
    count = reference.get("byte_count")
    require(type(count) is str and count.isascii() and count.isdecimal(), "invalid byte count")
    assert isinstance(count, str)
    require(str(int(count)) == count, "byte count is not canonical")
    require(0 < int(count) <= MAXIMUM_CAPTURE_BYTES, "capture byte bound differs")
    payload = read_regular_file(path)
    require(len(payload) == int(count), "retained byte count differs")
    require(sha256_bytes(payload) == reference.get("sha256"), "retained digest differs")
    return payload


def retain_file(directory: Path, relative: str, payload: bytes) -> JsonObject:
    """Use the existing create-once, rooted artifact writer for original bytes."""
    path = validate_relative_path(relative, "HIP capture artifact")
    root_fd = open_authenticated_directory(directory)
    try:
        parent, leaf = open_parent_at(root_fd, Path(path).parts, create=True)
        try:
            write_new_at(parent, leaf, payload)
        finally:
            os.close(parent)
    finally:
        os.close(root_fd)
    return {"path": path, "byte_count": str(len(payload)), "sha256": sha256_bytes(payload)}
