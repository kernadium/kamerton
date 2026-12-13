"""Observed Python/ROCm runtime facts shared by applications using the same Torch wheel."""

import hashlib
import importlib.metadata
import platform

from kamerton_python_shared.source_identity import python_runtime_package_versions

TORCH_ROCM_PACKAGES = (
    "numpy",
    "rfc8785",
    "rocm",
    "rocm-bootstrap",
    "rocm-sdk-core",
    "rocm-sdk-libraries",
    "torch",
    "triton",
)
_DEVICE_LIBRARY_PREFIXES = ("amd-torch-device-", "rocm-sdk-device-")


def installed_device_packages() -> tuple[str, ...]:
    """Record every installed device library, not just one built for the current machine."""
    names = {
        name.lower().replace("_", "-")
        for distribution in importlib.metadata.distributions()
        if (name := distribution.metadata.get("Name"))
    }
    selected = tuple(sorted(name for name in names if name.startswith(_DEVICE_LIBRARY_PREFIXES)))
    if not all(
        any(name.startswith(prefix) for name in selected) for prefix in _DEVICE_LIBRARY_PREFIXES
    ):
        raise RuntimeError(
            "producer runtime/provider metadata is unavailable: no ROCm device library"
        )
    return selected


def observed_torch_toolchain(torch_version: str, hip_version: str | None) -> list[dict[str, str]]:
    versions = python_runtime_package_versions(TORCH_ROCM_PACKAGES + installed_device_packages())
    if torch_version != versions["torch"] or not hip_version:
        raise RuntimeError("executed Torch must match its ROCm provider metadata")
    versions.update(CPython=platform.python_version(), HIP=hip_version)
    return [{"name": name, "version": version} for name, version in sorted(versions.items())]


def interpreted_torch_parts(
    package_id: str,
    *,
    registered: bool,
    toolchain: list[dict[str, str]],
    committed_locks: dict[str, bytes],
    build_absence_reason: str,
) -> dict[str, object]:
    return {
        "implementation": {
            "projection_id": "python",
            "family_id": package_id,
            "engine_id": package_id if registered else None,
            "registered": registered,
        },
        "toolchain": toolchain,
        "dependency_locks": {
            "files": [
                {"path": path, "sha256": hashlib.sha256(payload).hexdigest()}
                for path, payload in sorted(committed_locks.items())
            ],
            "absence_reason": None,
        },
        "build_artifacts": {"files": [], "absence_reason": build_absence_reason},
    }
