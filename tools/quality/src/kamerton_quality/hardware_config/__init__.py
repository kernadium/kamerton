"""Fail-closed validation for global hardware configuration under ``benchmarks/hardware/``."""

from __future__ import annotations

from .errors import HardwareConfigError, HardwareConfigFinding, HardwareConfigReport
from .loading import canonical_sha256, format_pretty_json
from .validator import DEFAULT_STALE_DAYS, validate_hardware_config

__all__ = [
    "DEFAULT_STALE_DAYS",
    "HardwareConfigError",
    "HardwareConfigFinding",
    "HardwareConfigReport",
    "canonical_sha256",
    "format_pretty_json",
    "validate_hardware_config",
]
