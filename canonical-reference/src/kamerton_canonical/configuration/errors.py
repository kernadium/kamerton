"""Configuration-owned refusal hierarchy for the canonical reference."""

from ..errors import CanonicalReferenceError


class ConfigurationError(CanonicalReferenceError):
    """Refuse an invalid configuration value, document, or canonical byte sequence."""


class ModelConfigurationError(ConfigurationError):
    """Refuse a value outside the closed GRAPH-001 model configuration record."""


class WorkloadConfigurationError(ConfigurationError):
    """Refuse a value outside the closed GRAPH-001 workload configuration record."""


class InitializationInputError(ConfigurationError):
    """Refuse an invalid value in the separate authenticated initialization input."""


class InitializationRecordError(ConfigurationError):
    """Refuse invalid ordinary initialization lineage or its persisted bytes."""


class OptimizerConfigurationError(ConfigurationError):
    """Refuse a value outside the closed OPT-STATE-001 optimizer configuration record."""


__all__ = [
    "ConfigurationError",
    "InitializationInputError",
    "InitializationRecordError",
    "ModelConfigurationError",
    "OptimizerConfigurationError",
    "WorkloadConfigurationError",
]
