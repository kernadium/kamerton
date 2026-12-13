"""Graph trace and generated TOL-001 phase-asset tests."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import rfc8785

from kamerton_canonical.configuration import LossIdentity
from kamerton_canonical.data_type import NumericMode, immutable_float64_tensor
from kamerton_canonical.diagnostics.tolerance_asset_codec import (
    decode_tolerance_asset,
    encode_tolerance_asset,
    tolerance_asset_sha256,
    tolerance_asset_to_json,
)
from kamerton_canonical.engine import (
    BackwardRequest,
    CachedForwardRequest,
    ForwardNumericRequest,
    backward,
    block_prefix,
    forward,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.tolerance_evidence.tolerance_asset import (
    derive_graph_phase_tolerance_asset,
)
from tests.tolerance.tolerance_test_support import asset_configuration as _configuration
from tests.tolerance.tolerance_test_support import asset_input as _input
from tests.tolerance.tolerance_test_support import asset_parameters as _parameters
from tests.tolerance.tolerance_test_support import asset_target as _target
from tests.tolerance.tolerance_test_support import asset_workload as _workload
from tests.tolerance.tolerance_test_support import captured_run as _captured_run

_FORWARD_COMPARISON_COUNT = 10
_BACKWARD_COMPARISON_COUNT = 20
# Independent authenticated known-answer payload (excluding policy SHA metadata).
_FORWARD_ASSET_KAT_BYTE_COUNT = 38_024
_FORWARD_ASSET_KAT_SHA256 = "86dd482c91726b5bf457012048c476946b29f874976e5028e9c3a36267ee82da"
_CONFIGURATION_SHA256 = "c" * 64


@pytest.mark.parametrize(
    "numeric_mode", (pytest.param("fp32", id="fp32"), pytest.param("bf16", id="bf16"))
)
@pytest.mark.parametrize(
    "loss_identity",
    (
        pytest.param("mean_squared_error", id="mse"),
        pytest.param("softmax_cross_entropy", id="cross-entropy"),
    ),
)
def test_should_preserve_every_output_bit_when_numeric_trace_capture_is_enabled(
    numeric_mode: NumericMode, loss_identity: LossIdentity
) -> None:
    # Given: equivalent graph requests which differ only in trace capture
    configuration = _configuration()
    workload_configuration = _workload(loss_identity)
    parameters = _parameters(configuration)
    request = ForwardNumericRequest(
        numeric_mode=numeric_mode,
        capture_numeric_trace=True,
    )
    # When: both requests execute a complete forward and backward phase
    plain_forward = forward(
        configuration,
        workload_configuration,
        parameters,
        _input(),
        CachedForwardRequest(
            "plain",
            _CONFIGURATION_SHA256,
            ForwardNumericRequest(numeric_mode=numeric_mode),
        ),
    )
    traced_forward = forward(
        configuration,
        workload_configuration,
        parameters,
        _input(),
        CachedForwardRequest("traced", _CONFIGURATION_SHA256, request),
    )
    np.testing.assert_array_equal(
        plain_forward.output.view(np.uint32), traced_forward.output.view(np.uint32)
    )
    plain_backward = backward(
        configuration,
        workload_configuration,
        parameters,
        plain_forward,
        BackwardRequest(_target(loss_identity), _CONFIGURATION_SHA256),
    )
    traced_backward = backward(
        configuration,
        workload_configuration,
        parameters,
        traced_forward,
        BackwardRequest(_target(loss_identity), _CONFIGURATION_SHA256),
    )
    # Then: every externally visible binary32 result bit remains identical
    assert plain_backward.loss.tobytes() == traced_backward.loss.tobytes()
    np.testing.assert_array_equal(
        plain_backward.input_gradient.view(np.uint32),
        traced_backward.input_gradient.view(np.uint32),
    )
    for name in plain_backward.gradient_registry.entries:
        np.testing.assert_array_equal(
            plain_backward.gradient_registry.entries[name].view(np.uint32),
            traced_backward.gradient_registry.entries[name].view(np.uint32),
        )


def test_should_emit_route_rows_when_tolerance_assets_are_derived() -> None:
    # Given: complete forward and fused-CE backward graph traces
    configuration, workload_configuration, forward_trace, backward_trace = _captured_run(
        "softmax_cross_entropy"
    )
    # When: both graph phases derive their engine-independent TOL assets
    forward_asset = derive_graph_phase_tolerance_asset(
        configuration, workload_configuration, "canonical_forward_v1", "fp32", forward_trace
    )
    backward_asset = derive_graph_phase_tolerance_asset(
        configuration, workload_configuration, "canonical_backward_v1", "fp32", backward_trace
    )
    # Then: each executed route has coefficients but no invented numeric ULP envelope
    assert len(forward_asset.comparisons) == _FORWARD_COMPARISON_COUNT
    assert len(backward_asset.comparisons) == _BACKWARD_COMPARISON_COUNT
    for trace, asset in (
        (forward_trace, forward_asset),
        (backward_trace, backward_asset),
    ):
        observed_routes = {item.site for item in trace.elementary_functions}
        required_routes = {item.route_id for item in asset.route_envelope_requirements}
        assert required_routes == observed_routes
        generation_routes = {item.route_id for item in asset.generation_route_contributions}
        assert generation_routes == observed_routes
        assert all(
            coefficient.propagation_coefficient >= 0.0
            for item in asset.route_envelope_requirements
            for coefficient in item.ulp_coefficients
        )
        assert all(
            item.propagated_absolute_floor >= 0.0 for item in asset.generation_route_contributions
        )
        wrapped = tolerance_asset_to_json(asset)
        payload = cast(dict[str, object], wrapped["payload"])
        route_document = payload["route_envelope_requirements"]
        generation_document = payload["generation_route_contributions"]
        assert isinstance(route_document, list)
        assert isinstance(generation_document, list)
        assert all("ulp_limit" not in item for item in route_document)


def test_should_retain_bfloat16_gates_and_coordinate_floors_when_asset_is_derived() -> None:
    # Given: a complete bf16 forward trace
    configuration, workload_configuration, forward_trace, _backward_trace = _captured_run(
        "mean_squared_error", "bf16"
    )
    # When: the graph phase tolerance asset is derived
    asset = derive_graph_phase_tolerance_asset(
        configuration, workload_configuration, "canonical_forward_v1", "bf16", forward_trace
    )
    # Then: every store retains its gate, immutable coordinate floors, and valid exemptions
    for comparison in asset.comparisons:
        assert comparison.bfloat16_discrete_gate is not None
        assert not comparison.per_coordinate_concrete_absolute_floors.flags.writeable
        assert comparison.per_coordinate_concrete_absolute_floors.shape == comparison.shape
        assert all(
            index < comparison.per_coordinate_concrete_absolute_floors.size
            for index in comparison.cancellation_exempt_flat_indices
        )


def test_should_propagate_complete_stored_floors_when_reduction_sources_feed_targets() -> None:
    # Given: a forward graph whose stored reductions feed later stored comparisons
    configuration, workload_configuration, forward_trace, _backward_trace = _captured_run(
        "mean_squared_error"
    )

    # When: the complete graph-phase tolerance is derived
    asset = derive_graph_phase_tolerance_asset(
        configuration, workload_configuration, "canonical_forward_v1", "fp32", forward_trace
    )
    comparisons = {row.comparison_id: row for row in asset.comparisons}
    prefix = block_prefix(0)

    # Then: each edge carries the source's complete store and upstream floor
    for source_id, target_id in (
        ("input_projection", f"{prefix}.normalized"),
        (f"{prefix}.up_projection", f"{prefix}.gated_activation"),
        (f"{prefix}.block_delta", f"{prefix}.next_residual_stream"),
    ):
        target = comparisons[target_id]
        dependency = next(
            row for row in target.dependencies if row.source_comparison_id == source_id
        )
        source = comparisons[source_id]
        assert dependency.source_absolute_floor == source.concrete_absolute_floor
        assert dependency.propagated_absolute_floor == (
            source.concrete_absolute_floor * dependency.amplification_factor
        )
        assert target.concrete_absolute_floor >= dependency.propagated_absolute_floor


def test_should_roundtrip_exact_canonical_bytes_when_tolerance_asset_is_coded() -> None:
    # Given: one deterministic fp32 forward tolerance asset
    configuration, workload_configuration, forward_trace, _backward_trace = _captured_run(
        "mean_squared_error"
    )
    asset = derive_graph_phase_tolerance_asset(
        configuration, workload_configuration, "canonical_forward_v1", "fp32", forward_trace
    )
    # When: the exact canonical bytes are authenticated and decoded
    payload = encode_tolerance_asset(asset)
    digest = tolerance_asset_sha256(payload)
    decoded = decode_tolerance_asset(
        payload, expected_byte_count=len(payload), expected_sha256=digest
    )
    # Then: re-encoding is byte-identical and matches the pinned KAT identity
    assert encode_tolerance_asset(decoded) == payload
    assert len(payload) == _FORWARD_ASSET_KAT_BYTE_COUNT
    expected = Path(__file__).parents[1] / "fixtures/tolerance/graph-phase-asset.json"
    assert json.loads(payload) == json.loads(expected.read_bytes())
    assert digest == _FORWARD_ASSET_KAT_SHA256


def test_should_code_wide_bfloat16_gate_integers_when_canonical_text_is_encoded() -> None:
    # Given: a bf16 phase whose exact gate ratio exceeds RFC 8785's safe integer domain
    configuration, workload_configuration, forward_trace, _backward_trace = _captured_run(
        "mean_squared_error", "bf16"
    )
    asset = derive_graph_phase_tolerance_asset(
        configuration, workload_configuration, "canonical_forward_v1", "bf16", forward_trace
    )

    # When: the phase asset is encoded and decoded
    payload = encode_tolerance_asset(asset)
    document = cast(dict[str, Any], json.loads(payload))
    phase = cast(dict[str, Any], document["payload"])
    comparison = cast(dict[str, Any], phase["comparisons"][0])
    gate = cast(dict[str, Any], comparison["bfloat16_discrete_gate"])
    decoded = decode_tolerance_asset(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )

    # Then: exact counters use canonical text and round-trip byte-identically
    assert isinstance(gate["allowed_fraction_denominator"], str)
    assert isinstance(gate["element_count"], str)
    assert encode_tolerance_asset(decoded) == payload


def test_should_refuse_mutated_coordinate_equation_bound_when_asset_is_encoded() -> None:
    # Given: one valid comparison whose first coordinate is reduced by one binary64 quantum
    configuration, workload_configuration, forward_trace, _backward_trace = _captured_run(
        "mean_squared_error"
    )
    asset = derive_graph_phase_tolerance_asset(
        configuration, workload_configuration, "canonical_forward_v1", "fp32", forward_trace
    )
    target_index = next(
        index
        for index, row in enumerate(asset.comparisons)
        if row.comparison_id == f"{block_prefix(0)}.gated_activation"
    )
    target = asset.comparisons[target_index]
    changed = target.per_coordinate_concrete_absolute_floors.copy()
    changed.reshape(-1)[0] = np.nextafter(changed.reshape(-1)[0], -np.inf)
    changed.flags.writeable = False
    comparisons = list(asset.comparisons)
    comparisons[target_index] = replace(
        target,
        per_coordinate_concrete_absolute_floors=cast(Any, changed),
    )

    # When: the mutated asset is submitted to the public encoder
    # Then: strict validation rejects the erased contribution
    with pytest.raises(CanonicalReferenceError, match="coordinate equation bound"):
        encode_tolerance_asset(replace(asset, comparisons=tuple(comparisons)))


def test_should_refuse_incomplete_or_duplicate_evidence_when_phase_asset_is_derived() -> None:
    # Given: traces with a missing route, duplicate dependency, or false route result
    configuration, workload_configuration, forward_trace, _backward_trace = _captured_run(
        "mean_squared_error"
    )
    missing_route = replace(
        forward_trace, elementary_functions=forward_trace.elementary_functions[1:]
    )
    duplicate_dependency = replace(
        forward_trace,
        analytic_dependencies=(
            *forward_trace.analytic_dependencies,
            forward_trace.analytic_dependencies[0],
        ),
    )
    first_route = forward_trace.elementary_functions[0]
    wrong_result = replace(
        forward_trace,
        elementary_functions=(
            replace(
                first_route,
                result=immutable_float64_tensor(first_route.result + 1.0),
            ),
            *forward_trace.elementary_functions[1:],
        ),
    )
    # When: each invalid trace is submitted to the phase derivation
    for invalid in (missing_route, duplicate_dependency, wrong_result):
        # Then: completeness or canonical-result validation refuses it
        with pytest.raises(CanonicalReferenceError):
            derive_graph_phase_tolerance_asset(
                configuration,
                workload_configuration,
                "canonical_forward_v1",
                "fp32",
                invalid,
            )


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("unknown", id="unknown-field"),
        pytest.param("duplicate", id="duplicate-field"),
        pytest.param("noncanonical", id="noncanonical-json"),
        pytest.param("digest", id="wrong-digest"),
    ),
)
def test_should_refuse_invalid_wire_evidence_when_tolerance_asset_is_decoded(
    mutation: str,
) -> None:
    # Given: one valid asset with a selected wire-level mutation
    configuration, workload_configuration, forward_trace, _backward_trace = _captured_run(
        "mean_squared_error"
    )
    asset = derive_graph_phase_tolerance_asset(
        configuration, workload_configuration, "canonical_forward_v1", "fp32", forward_trace
    )
    document = tolerance_asset_to_json(asset)
    if mutation == "unknown":
        document["unknown"] = True
        payload = rfc8785.dumps(cast(Any, document))
    elif mutation == "duplicate":
        payload = encode_tolerance_asset(asset).replace(
            b'{"artifact_kind":',
            b'{"artifact_kind":"duplicate","artifact_kind":',
            1,
        )
    elif mutation == "noncanonical":
        payload = json.dumps(document, indent=1).encode()
    else:
        payload = encode_tolerance_asset(asset)
    digest = hashlib.sha256(payload).hexdigest()
    if mutation == "digest":
        digest = "0" * 64
    # When: the strict authenticated decoder receives the mutated evidence
    # Then: authentication, JSON closure, or canonical-byte validation refuses it
    with pytest.raises(CanonicalReferenceError):
        decode_tolerance_asset(payload, expected_byte_count=len(payload), expected_sha256=digest)


@pytest.mark.parametrize(
    ("field", "replacement"),
    (
        pytest.param("contract_id", "kamerton:tolerance:1.1", id="adjacent-contract"),
        pytest.param(
            "artifact_kind",
            "optimizer_apply_tolerance_v1",
            id="foreign-kind",
        ),
    ),
)
def test_should_refuse_an_adjacent_family_or_foreign_kind_when_graph_asset_is_decoded(
    field: str, replacement: str
) -> None:
    # Given: authenticated canonical bytes carrying another family version or artifact kind
    configuration, workload_configuration, forward_trace, _backward_trace = _captured_run(
        "mean_squared_error"
    )
    asset = derive_graph_phase_tolerance_asset(
        configuration, workload_configuration, "canonical_forward_v1", "fp32", forward_trace
    )
    document = tolerance_asset_to_json(asset)
    document[field] = replacement
    payload = rfc8785.dumps(cast(Any, document))

    # When: the adjacent or foreign document crosses graph-phase dispatch
    # Then: exact bytes cannot enter this contract family
    with pytest.raises(CanonicalReferenceError, match="unsupported"):
        decode_tolerance_asset(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
