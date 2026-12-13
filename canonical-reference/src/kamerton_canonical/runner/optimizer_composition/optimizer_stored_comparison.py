"""Checking-only stored optimizer transport into the existing canonical judge.

This owns the four-member join used by native test transports. It neither
evaluates an optimizer step nor supplies a device elementary envelope.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TypedDict, Unpack, cast

from ...configuration import ConfigurationRecord, OptimizerConfiguration, configuration_sha256
from ...diagnostics.elementary_envelope import canonical_elementary_envelope_catalog
from ...diagnostics.tolerance_calibration import CalibratedToleranceScope
from ...diagnostics.tolerance_resolution import ElementaryRouteBinding
from ...optimizer.state_persistence.state_artifact import (
    OptimizerStateArtifact,
    decode_optimizer_state_artifact,
    payload_identity,
)
from ...optimizer.state_persistence.state_codec import OptimizerStateArtifactPayloads
from ...optimizer.tolerance.tolerance_asset_codec import decode_optimizer_tolerance_asset
from ...optimizer.tolerance.tolerance_comparison import OptimizerApplyRoleComparison
from ...optimizer.update.core import OptimizerStepResult
from ..artifacts.artifact_records import parameters_from_records, stored_tensor_records
from .optimizer_composition import (
    _RunnerComparisonArguments,
    compare_optimizer_apply,
    compare_optimizer_apply_roles,
    load_optimizer_state,
)
from .optimizer_registry_adapter import canonical_optimizer_parameter_registry_port
from .optimizer_reset_material import _training_configuration as canonical_training_configuration

OPTIMIZER_MEMBERS = ("parameters", "descriptor", "state", "ledger")
APPLY_PHASES = frozenset({"apply01", "apply02", "apply03", "apply04"})
STORED_OPTIMIZER_ROLES = (
    "parameters",
    "optimizer_state",
    "optimizer_state_tensorpack",
    "neuron_reset_ledger",
)


def stored_optimizer_members(phase: str, read_artifact: Callable[[str], bytes]) -> dict[str, bytes]:
    """One four-role join from the externally selected case; no observation selects truth."""
    _require_apply_phase(phase)
    return _selected_members(phase, read_artifact)


def _require_apply_phase(phase: str) -> None:
    if phase not in APPLY_PHASES:
        raise ValueError("selected optimizer phase differs")


def _selected_members(phase: str, read_artifact: Callable[[str], bytes]) -> dict[str, bytes]:
    return {
        name: read_artifact(phase + "_next_" + role)
        for name, role in zip(OPTIMIZER_MEMBERS, STORED_OPTIMIZER_ROLES, strict=True)
    }


def optimizer_configuration(payload: bytes) -> ConfigurationRecord:
    """Authenticate the selected configuration before decoding any observation."""
    return canonical_training_configuration(payload, len(payload), configuration_sha256(payload))


def stored_optimizer_result(
    configuration_payload: bytes, members: Mapping[str, bytes]
) -> tuple[OptimizerStepResult, OptimizerStateArtifact]:
    """Bind parameters and authenticate complete state/ledger through canonical load."""
    return _stored_optimizer_result(
        optimizer_configuration(configuration_payload), configuration_payload, members
    )


def _stored_optimizer_result(
    configuration: ConfigurationRecord, configuration_payload: bytes, members: Mapping[str, bytes]
) -> tuple[OptimizerStepResult, OptimizerStateArtifact]:
    if set(members) != set(OPTIMIZER_MEMBERS):
        raise ValueError("optimizer member closure differs")
    descriptor = decode_optimizer_state_artifact(
        members["descriptor"],
        expected_byte_count=len(members["descriptor"]),
        expected_sha256=hashlib.sha256(members["descriptor"]).hexdigest(),
    )
    payload = members["parameters"]
    records = stored_tensor_records(payload)
    entries = MappingProxyType(parameters_from_records(configuration.model_configuration, records))
    port = canonical_optimizer_parameter_registry_port()
    registry = port.bind_generation(
        entries, descriptor.parameter_generation_id, port.fingerprint(entries)
    )
    loaded = load_optimizer_state(
        configuration_payload=configuration_payload,
        configuration_byte_count=len(configuration_payload),
        configuration_digest=configuration_sha256(configuration_payload),
        parameter_registry=registry,
        payloads=OptimizerStateArtifactPayloads(
            descriptor_bytes=members["descriptor"],
            state_tensorpack_bytes=members["state"],
            neuron_reset_generation_ledger_bytes=members["ledger"],
        ),
        descriptor_identity=payload_identity(members["descriptor"]),
    )
    return OptimizerStepResult(
        parameter_registry=registry, optimizer_state=loaded.optimizer_state
    ), descriptor


class _StoredComparisonArguments(TypedDict):
    configuration_payload: bytes
    expected: Mapping[str, bytes]
    observed: Mapping[str, bytes]
    asset_payload: bytes
    asset_sha256: str
    scope: CalibratedToleranceScope


def compare_stored_optimizer_apply(
    **arguments: Unpack[_StoredComparisonArguments],
) -> dict[str, object]:
    """Preserve the original judge verdict, including every NoEvidence reason."""
    if set(arguments) != set(_StoredComparisonArguments.__required_keys__):
        raise ValueError("stored optimizer comparison arguments are incomplete or unknown")
    _require_apply_phase(arguments["scope"].phase_id)
    return _compare_stored_optimizer_apply(**arguments)


def compare_stored_optimizer_case(
    *,
    read_artifact: Callable[[str], bytes],
    observed: Mapping[str, bytes],
    scope: CalibratedToleranceScope,
) -> dict[str, object]:
    """Select the case's four members and tolerance after one phase admission."""
    return _compare_stored_optimizer_apply(**_case_arguments(read_artifact, observed, scope))


def compare_stored_optimizer_case_roles(
    *,
    read_artifact: Callable[[str], bytes],
    observed: Mapping[str, bytes],
    scope: CalibratedToleranceScope,
    route_bindings: tuple[ElementaryRouteBinding, ...],
) -> OptimizerApplyRoleComparison:
    """Report partial roles without admitting an unresolved whole asset or borrowing a route."""
    arguments = _case_arguments(read_artifact, observed, scope)
    comparison, _, _ = _stored_comparison_arguments(arguments, route_bindings)
    return compare_optimizer_apply_roles(**comparison)


def _case_arguments(
    read_artifact: Callable[[str], bytes],
    observed: Mapping[str, bytes],
    scope: CalibratedToleranceScope,
) -> _StoredComparisonArguments:
    _require_apply_phase(scope.phase_id)
    expected = _selected_members(scope.phase_id, read_artifact)
    asset = read_artifact(scope.phase_id + "_optimizer_tolerance")
    return {
        "configuration_payload": read_artifact("configuration"),
        "expected": expected,
        "observed": observed,
        "asset_payload": asset,
        "asset_sha256": hashlib.sha256(asset).hexdigest(),
        "scope": scope,
    }


def _compare_stored_optimizer_apply(
    **arguments: Unpack[_StoredComparisonArguments],
) -> dict[str, object]:
    comparison, expected_descriptor, observed_descriptor = _stored_comparison_arguments(
        arguments, ()
    )
    result = compare_optimizer_apply(**comparison)
    return {
        "phase": arguments["scope"].phase_id,
        "manifest_sha256": arguments["scope"].case_manifest_sha256,
        "owning_asset_sha256": arguments["asset_sha256"],
        "observed_sha256": [
            hashlib.sha256(arguments["observed"][name]).hexdigest() for name in OPTIMIZER_MEMBERS
        ],
        "observed_configuration_sha256": observed_descriptor.configuration_sha256,
        "expected_configuration_sha256": expected_descriptor.configuration_sha256,
        "result": dataclasses.asdict(result),
    }


def _stored_comparison_arguments(
    arguments: _StoredComparisonArguments,
    route_bindings: tuple[ElementaryRouteBinding, ...],
) -> tuple[_RunnerComparisonArguments, OptimizerStateArtifact, OptimizerStateArtifact]:
    configuration_payload = arguments["configuration_payload"]
    expected = arguments["expected"]
    observed = arguments["observed"]
    asset_payload = arguments["asset_payload"]
    asset_sha256 = arguments["asset_sha256"]
    scope = arguments["scope"]
    configuration = optimizer_configuration(configuration_payload)
    optimizer = cast(OptimizerConfiguration, configuration.optimizer_configuration)
    golden, expected_descriptor = _stored_optimizer_result(
        configuration, configuration_payload, expected
    )
    candidate, observed_descriptor = _stored_optimizer_result(
        configuration, configuration_payload, observed
    )
    # Both canonical loads require the selected configuration's semantic
    # compatibility. Original configuration digests remain distinct provenance.
    asset = decode_optimizer_tolerance_asset(
        asset_payload,
        expected_byte_count=len(asset_payload),
        expected_sha256=asset_sha256,
    )
    return (
        {
            "graph": configuration.model_configuration,
            "optimizer": optimizer,
            "golden": golden,
            "candidate": candidate,
            "asset": asset,
            "route_bindings": route_bindings,
            "envelope_catalog": canonical_elementary_envelope_catalog(),
            "calibrated_scope": scope,
        },
        expected_descriptor,
        observed_descriptor,
    )
