"""Fresh-per-call synthetic HAL driver and ROCm metadata helpers for host runtime tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


def synthetic_runtime(*records: dict[str, object]) -> tuple[SimpleNamespace, SimpleNamespace]:
    """Build a fresh synthetic runtime API and driver offering these records; executes nothing."""
    driver = SimpleNamespace(
        query_available_devices=Mock(return_value=list(records)),
        create_device=Mock(return_value=object()),
    )
    api = SimpleNamespace(get_driver=Mock(return_value=driver), Config=Mock())
    return api, driver


def write_synthetic_rocm_version(base: Path, version_text: str) -> Path:
    """Create a canonical temporary synthetic ROCm root containing only .info/version."""
    rocm_root = base.resolve(strict=True) / "synthetic-rocm"
    version_file = rocm_root / ".info" / "version"
    version_file.parent.mkdir(parents=True)
    version_file.write_text(f"{version_text}\n", encoding="utf-8")
    return rocm_root
