"""Exact runtime-license and local-pin reconciliation."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from kamerton_build.strict_json import StrictJsonError, loads_unique_json

from .dependency_evidence import DependencyInventoryError, read_retained_evidence

_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_RETRIEVED_UTC = re.compile(r"20[0-9]{2}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z\Z")
_PINNED_RUNTIMES = (
    (
        "CPython",
        "3.14",
        "PSF-2.0",
        ".python-version",
        "https://github.com/python/cpython/tree/3.14",
        "https://raw.githubusercontent.com/python/cpython/v3.14.7/LICENSE",
        "a876e0b10411037a012498b9fe18d9bc1df32ed8b722a13564dc944ddcfd9135",
    ),
    (
        ".NET SDK",
        "11.0.100",
        "MIT",
        "global.json",
        "https://github.com/dotnet/sdk/tree/v11.0.100",
        "https://raw.githubusercontent.com/dotnet/sdk/5a074f36f6e910328105113b71acc451bb0a8e2c/LICENSE.TXT",
        "bfaf40d1a86baeea39cde6300a5aaa9c55917256d4fade475ac7ffa3bd58bb58",
    ),
)
_PINNED_RUNTIME_COUNT = len(_PINNED_RUNTIMES)
_RUNTIME_DENOMINATOR = _PINNED_RUNTIME_COUNT + 1
_PIP_BINDING = {
    "name": "pip",
    "version": "26.3",
    "sha256": "f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13",
}
_PIP_FIELDS = {
    "direct",
    "license_evidence",
    "name",
    "obligations",
    "package_binding",
    "redistributed",
    "review_status",
    "scope",
    "source_url",
    "spdx",
    "version",
}


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise DependencyInventoryError(f"DEP011 {label} must be an object")
    return cast(Mapping[str, object], value)


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise DependencyInventoryError(f"DEP011 {label} must be a nonempty string")
    return value


def _evidence(
    value: object, label: str, *, retained_root: Path | None = None
) -> Mapping[str, object]:
    """One evidence record; with ``retained_root``, it was retrieved and its retained text file
    is hashed too."""
    record = _object(value, label)
    required = {"byte_count", "locator", "sha256"}
    if retained_root is not None:
        required.update(("retrieved_utc", "retained_path"))
    if set(record) != required:
        raise DependencyInventoryError(f"DEP011 {label} evidence fields differ")
    byte_count = record["byte_count"]
    digest = record["sha256"]
    valid = (
        isinstance(byte_count, int)
        and not isinstance(byte_count, bool)
        and byte_count > 0
        and isinstance(digest, str)
        and _SHA256.fullmatch(digest) is not None
    )
    if not valid:
        raise DependencyInventoryError(f"DEP011 {label} evidence identity differs")
    _string(record["locator"], f"{label} locator")
    if retained_root is not None:
        timestamp = _string(record["retrieved_utc"], f"{label} retrieval time")
        retained = read_retained_evidence(retained_root, record)
        if (
            retained is None
            or _RETRIEVED_UTC.fullmatch(timestamp) is None
            or len(retained) != byte_count
            or hashlib.sha256(retained).hexdigest() != digest
        ):
            raise DependencyInventoryError(f"DEP011 {label} retained bytes differ")
    return record


def _obligations(value: object, label: str) -> None:
    obligations = _object(value, f"{label} obligations")
    if set(obligations) != {"notice", "patent", "source_offer", "trademark"} or any(
        not isinstance(item, str) or not item for item in obligations.values()
    ):
        raise DependencyInventoryError(f"DEP011 {label} obligations differ")


def _pinned_runtime(
    repository_root: Path,
    value: object,
    expected: tuple[str, str, str, str, str, str, str],
) -> None:
    name, version, spdx, pin_locator, source_url, license_locator, pin_sha256 = expected
    runtime = _object(value, f"{name} runtime")
    required = {
        "direct",
        "license_evidence",
        "name",
        "obligations",
        "pin_evidence",
        "redistributed",
        "review_status",
        "scope",
        "source_url",
        "spdx",
        "version",
    }
    identity = (runtime.get("name"), runtime.get("version"), runtime.get("spdx"))
    if (
        set(runtime) != required
        or identity != (name, version, spdx)
        or runtime.get("direct") is not True
        or runtime.get("redistributed") is not False
        or runtime.get("review_status") != "reviewed_pinned_runtime_not_redistributed"
        or runtime.get("scope") != "runtime"
        or runtime.get("source_url") != source_url
    ):
        raise DependencyInventoryError(f"DEP011 {name} runtime identity differs")
    _obligations(runtime["obligations"], name)
    license_evidence = _evidence(
        runtime["license_evidence"], f"{name} license", retained_root=repository_root
    )
    if license_evidence["locator"] != license_locator:
        raise DependencyInventoryError(f"DEP011 {name} license locator differs")
    pin = _evidence(runtime["pin_evidence"], f"{name} pin")
    locator = _string(pin["locator"], f"{name} pin locator")
    relative = Path(locator)
    if (
        locator != pin_locator
        or pin["sha256"] != pin_sha256
        or relative.is_absolute()
        or ".." in relative.parts
    ):
        raise DependencyInventoryError(f"DEP011 {name} pin locator differs")
    pin_path = repository_root / relative
    if pin_path.is_symlink() or not pin_path.is_file():
        raise DependencyInventoryError(f"DEP011 {name} pin evidence is unsafe")
    serialized = pin_path.read_bytes()
    if (
        len(serialized) != pin["byte_count"]
        or hashlib.sha256(serialized).hexdigest() != pin["sha256"]
    ):
        raise DependencyInventoryError(f"DEP011 {name} pin evidence differs")
    _verify_pin_semantics(name, version, serialized)


def _verify_pin_semantics(name: str, version: str, serialized: bytes) -> None:
    if name == "CPython":
        if serialized != f"{version}\n".encode():
            raise DependencyInventoryError("DEP011 CPython pin semantics differ")
        return
    try:
        document = loads_unique_json(serialized.decode("utf-8", errors="strict"))
    except (StrictJsonError, UnicodeError) as error:
        raise DependencyInventoryError("DEP011 .NET SDK pin semantics differ") from error
    expected = {
        "sdk": {
            "allowPrerelease": False,
            "rollForward": "disable",
            "version": version,
        }
    }
    if document != expected:
        raise DependencyInventoryError("DEP011 .NET SDK pin semantics differ")


def verify_runtime_inventory(repository_root: Path, value: object) -> None:
    """Verify the two pinned runtimes and pip bootstrap binding."""

    if not isinstance(value, list) or len(value) != _RUNTIME_DENOMINATOR:
        raise DependencyInventoryError("DEP011 runtime denominator differs")
    for runtime, expected in zip(value[:_PINNED_RUNTIME_COUNT], _PINNED_RUNTIMES, strict=True):
        _pinned_runtime(repository_root, runtime, expected)
    pip = _object(value[_PINNED_RUNTIME_COUNT], "pip runtime")
    valid_pip = (
        set(pip) == _PIP_FIELDS
        and pip.get("direct") is True
        and pip.get("redistributed") is False
        and pip.get("name") == "pip"
        and pip.get("version") == _PIP_BINDING["version"]
        and pip.get("spdx") == "MIT"
        and pip.get("scope") == "bootstrap"
        and pip.get("review_status") == "reviewed_pinned_runtime_not_redistributed"
        and pip.get("source_url") == "https://github.com/pypa/pip"
        and pip.get("license_evidence") == "packages[name=pip].license_evidence"
        and pip.get("obligations") == "packages[name=pip].obligations"
        and pip.get("package_binding") == _PIP_BINDING
    )
    if not valid_pip:
        raise DependencyInventoryError("DEP011 pip runtime identity differs")
