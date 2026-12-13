"""Match retained Triton observables and keep unproved elementary-route tolerance slots open."""

from kamerton_canonical.runner.protocol.artifact_identity import ArtifactReference
from kamerton_python_shared.diagnostics.self_check import (
    NoEvidence,
    canonical_elementary_envelope_catalog,
    decode_optimizer_tolerance_asset,
    decode_tolerance_asset,
    resolve_effective_absolute_bounds,
)

from kamerton_triton.tensorpack import TensorRecord

from .._selftest_roster import require_current_tolerance_policy
from ._private_fixture_inputs import PrivateFixtureInputs
from ._private_fixture_records import TensorObservation


def require_current_selftest_policy() -> None:
    """Admit the current policy before any private fixture execution or report."""
    require_current_tolerance_policy()


def observations(
    actual: tuple[TensorRecord, ...], expected: tuple[TensorRecord, ...]
) -> tuple[TensorObservation, ...]:
    actual_by_name = {record.name: record for record in actual}
    if len(actual_by_name) != len(actual) or set(actual_by_name) != {
        record.name for record in expected
    }:
        raise ValueError(
            "private python_triton fixture observable roles are incomplete or duplicated"
        )
    output = []
    for retained in expected:
        current = actual_by_name[retained.name]
        if (current.shape, current.element_data_type) != (
            retained.shape,
            retained.element_data_type,
        ):
            raise ValueError("private python_triton fixture observable dtype/shape differs")
        output.append(TensorObservation(retained.name, current, retained))
    return tuple(output)


def graph_tolerance(inputs: PrivateFixtureInputs, reference: ArtifactReference) -> NoEvidence:
    asset = decode_tolerance_asset(
        inputs.read(reference),
        expected_byte_count=int(reference.byte_count),
        expected_sha256=reference.sha256,
    )
    require_current_selftest_policy()
    result = resolve_effective_absolute_bounds(
        concrete_absolute_floors={
            row.comparison_id: row.concrete_absolute_floor for row in asset.comparisons
        },
        requirements=asset.route_envelope_requirements,
        bindings=(),
        catalog=canonical_elementary_envelope_catalog(),
    )
    if not isinstance(result, NoEvidence):
        raise ValueError(
            "private python_triton fixture must not choose a new elementary-route profile"
        )
    return result


def optimizer_tolerance(inputs: PrivateFixtureInputs, reference: ArtifactReference) -> NoEvidence:
    asset = decode_optimizer_tolerance_asset(
        inputs.read(reference),
        expected_byte_count=int(reference.byte_count),
        expected_sha256=reference.sha256,
    )
    require_current_selftest_policy()
    comparisons = (
        *asset.master_parameters,
        *asset.first_moments,
        *asset.second_moments,
        asset.first_beta_product,
        asset.second_beta_product,
    )
    result = resolve_effective_absolute_bounds(
        concrete_absolute_floors={
            row.comparison_id: row.concrete_absolute_floor for row in comparisons
        },
        requirements=asset.route_envelope_requirements,
        bindings=(),
        catalog=canonical_elementary_envelope_catalog(),
    )
    if not isinstance(result, NoEvidence):
        raise ValueError(
            "private python_triton fixture must not choose a new elementary-route profile"
        )
    return result
