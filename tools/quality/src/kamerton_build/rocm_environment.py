"""Cross-family ROCm SDK root constant and directory authentication helpers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

DEFAULT_ROCM_ROOT = Path("/opt/rocm")
_ROOT_VARIABLE = "ROCM_PATH"


def select_rocm_root(
    environment: Mapping[str, str], *, error_type: type[ValueError] = ValueError
) -> Path:
    """Select an ordinary SDK location; release coverage authenticates its own root."""
    supplied = [(key, value) for key, value in environment.items() if key.casefold() == "rocm_path"]
    value = supplied[0][1] if supplied else DEFAULT_ROCM_ROOT.as_posix()
    if (
        (supplied and (len(supplied) != 1 or supplied[0][0] != _ROOT_VARIABLE))
        or not Path(value).is_absolute()
        or any(character in value for character in ("\0", "\n", "\r", ";"))
    ):
        raise error_type("ROCM_PATH must be one absolute SDK directory; no fallback is used.")
    try:
        root = Path(value).resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise error_type(
            "ROCM_PATH is absent; install the pinned SDK at the selected path."
        ) from error
    if not root.is_dir():
        raise error_type("ROCM_PATH is not a directory; no fallback is used.")
    return root


def canonical_directory(
    path: Path, label: str, *, error_type: type[ValueError] = ValueError
) -> Path:
    """Resolve an existing directory path or raise ``error_type``."""
    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise error_type(f"{label} is absent") from error
    if not resolved.is_dir():
        raise error_type(f"{label} is not a directory")
    return resolved


def _resolved_directory(value: str) -> Path | None:
    """The real directory an absolute path leads to, or None for a relative or missing path."""
    path = Path(value)
    if not path.is_absolute():
        return None
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None
    return resolved if resolved.is_dir() else None


def authenticate_rocm_root(
    runner_environment: Mapping[str, str],
    *,
    rocm_link: Path = DEFAULT_ROCM_ROOT,
    env_error: type[ValueError] = ValueError,
    override_error: type[ValueError] = ValueError,
) -> Path:
    """Resolve the registered ROCm root independently and refuse mismatched caller ROCM_PATH."""
    root = canonical_directory(rocm_link, "ROCm root", error_type=env_error)
    supplied = [
        (key, value)
        for key, value in runner_environment.items()
        if key.casefold() == _ROOT_VARIABLE.casefold()
    ]
    if supplied and (
        len(supplied) != 1
        or supplied[0][0] != _ROOT_VARIABLE
        or _resolved_directory(supplied[0][1]) != root
    ):
        raise override_error("caller ROCM_PATH does not lead to the authenticated root")
    return root
