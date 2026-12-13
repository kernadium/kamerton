"""Shared authenticated-configuration boundary for JAX engine operations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from kamerton_python_shared.configuration.metadata import ConfigurationSnapshotReader

from kamerton_jax.configuration import (
    ConfigurationError,
    ConfigurationRecord,
    ModelConfiguration,
    WorkloadConfiguration,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.kernels.storage_port import select_configured_device

from ._execution_route import UnsupportedExecutionRouteError, require_graph_execution_route


class ConfigurationAuthenticationError(ValueError):
    """A claimed configuration no longer reproduces valid canonical bytes."""


@dataclass(frozen=True, slots=True, kw_only=True)
class AdmittedGraphConfiguration:
    """Reauthenticated configuration, digest, workload and supported compute dtype."""

    configuration: ConfigurationRecord
    configuration_sha256: str
    workload: WorkloadConfiguration
    compute_dtype: ElementDataType


@dataclass(frozen=True, slots=True, kw_only=True)
class GraphConfigurationRefusals[Code, Failure: Exception]:
    """Typed error factory and named refusal codes for graph configuration admission."""

    error_type: Callable[[Code, str], Failure]
    invalid_configuration_code: Code
    unsupported_route_code: Code


@dataclass(frozen=True, slots=True)
class GraphSpecification:
    """Model dimensions and invocation workload retained by one graph specialization."""

    model: ModelConfiguration
    workload: WorkloadConfiguration
    capture_signal_groups: tuple[str, ...] = ()


def require_graph_workload(
    configuration: ConfigurationRecord, *, loss_required: bool
) -> WorkloadConfiguration:
    """Select the authenticated workload without restoring obsolete model fields."""

    workload = configuration.workload_configuration
    if type(workload) is not WorkloadConfiguration:
        raise ConfigurationAuthenticationError("graph execution requires a workload")
    if loss_required and workload.loss_identity is None:
        raise ConfigurationAuthenticationError("graph backward requires a configured loss")
    return workload


def reauthenticate_configuration(
    configuration: ConfigurationRecord,
) -> tuple[ConfigurationRecord, str]:
    """Rebuild one exact configuration, select its route and return its SHA-256 identity.

    Every engine operation enters here, so library use honours the configured route exactly as
    an admitted ordinary request does: the configuration's route selects this process's device
    class, and a configuration naming no JAX route, or another route than this process already
    selected, is refused rather than run on the GPU default.
    """

    admitted, identity = ConfigurationSnapshotReader(
        ConfigurationRecord,
        serialize_configuration,
        lambda payload, count, digest: validate_configuration(
            parse_configuration(payload, expected_byte_count=count, expected_sha256=digest)
        ),
        (AttributeError, ConfigurationError),
        ConfigurationAuthenticationError,
    ).snapshot(
        configuration,
        (
            "engine operations require an exact validated ConfigurationRecord",
            "engine operation could not reauthenticate the configuration",
        ),
    )
    try:
        select_configured_device(admitted.execution_configuration)
    except ValueError as error:
        raise ConfigurationAuthenticationError(str(error)) from error
    return admitted, identity


def admit_graph_configuration[Code, Failure: Exception](
    configuration: ConfigurationRecord,
    *,
    operation: str,
    loss_required: bool,
    refusals: GraphConfigurationRefusals[Code, Failure],
) -> AdmittedGraphConfiguration:
    """Reauthenticate configuration, workload and route once, returning all four values."""

    try:
        admitted, configuration_sha256 = reauthenticate_configuration(configuration)
        workload = require_graph_workload(admitted, loss_required=loss_required)
    except ConfigurationAuthenticationError as error:
        raise refusals.error_type(
            refusals.invalid_configuration_code,
            f"{operation} could not reauthenticate the configuration",
        ) from error
    try:
        compute_dtype = require_graph_execution_route(admitted)
    except UnsupportedExecutionRouteError as error:
        raise refusals.error_type(
            refusals.unsupported_route_code,
            f"{operation} does not implement the requested graph execution route",
        ) from error
    return AdmittedGraphConfiguration(
        configuration=admitted,
        configuration_sha256=configuration_sha256,
        workload=workload,
        compute_dtype=compute_dtype,
    )
