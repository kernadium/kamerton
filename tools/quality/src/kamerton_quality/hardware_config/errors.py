"""Data structures and error type for hardware-configuration validation."""

from __future__ import annotations

from dataclasses import dataclass


class HardwareConfigError(ValueError):
    """Raised when hardware configuration cannot be loaded safely."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class HardwareConfigFinding:
    """One validation error or release warning pinpointed to a repository path."""

    severity: str
    code: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "message": self.message,
            "path": self.path,
            "severity": self.severity,
        }


@dataclass(frozen=True, slots=True)
class HardwareConfigReport:
    """Complete fail-closed result for ``benchmarks/hardware/``."""

    device_ids: tuple[str, ...]
    data_type_ids: tuple[str, ...]
    errors: tuple[HardwareConfigFinding, ...]
    warnings: tuple[HardwareConfigFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, object]:
        return {
            "data_type_ids": list(self.data_type_ids),
            "device_ids": list(self.device_ids),
            "errors": [finding.to_dict() for finding in self.errors],
            "ok": self.ok,
            "warnings": [finding.to_dict() for finding in self.warnings],
        }


__all__ = [
    "HardwareConfigError",
    "HardwareConfigFinding",
    "HardwareConfigReport",
]
