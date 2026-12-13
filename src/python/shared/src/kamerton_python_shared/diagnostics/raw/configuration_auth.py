"""Diagnostics-owned reauthentication of shared configuration values."""

from __future__ import annotations

from kamerton_canonical.configuration import (
    ConfigurationError,
    ConfigurationRecord,
    WorkloadConfiguration,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)
from kamerton_python_shared.configuration.metadata import ConfigurationSnapshotReader

from .errors import DiagnosticError


def require_workload(configuration: ConfigurationRecord) -> WorkloadConfiguration:
    """Require explicit invocation dimensions only when runtime evidence is present."""

    workload = configuration.workload_configuration
    if type(workload) is not WorkloadConfiguration:
        raise DiagnosticError("diagnostic runtime evidence requires an explicit workload")
    return workload


def reauthenticate_configuration(
    configuration: ConfigurationRecord,
    operation: str,
) -> tuple[ConfigurationRecord, str]:
    """Return fresh admitted values and the digest of their canonical bytes."""

    return ConfigurationSnapshotReader(
        ConfigurationRecord,
        serialize_configuration,
        lambda payload, count, digest: validate_configuration(
            parse_configuration(payload, expected_byte_count=count, expected_sha256=digest)
        ),
        (AttributeError, ConfigurationError, TypeError, ValueError),
        DiagnosticError,
    ).snapshot(
        configuration,
        (
            f"diagnostics.{operation} requires an exact configuration",
            f"diagnostics.{operation} could not reauthenticate configuration",
        ),
    )
