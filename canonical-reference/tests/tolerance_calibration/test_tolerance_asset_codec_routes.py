"""Focused graph route-record codec boundary tests."""

import copy
import hashlib
import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
import rfc8785
from numpy.typing import NDArray

import kamerton_canonical.configuration.json_fields as json_fields_module
import kamerton_canonical.diagnostics.elementary_envelope_codec as envelope_codec_module
import kamerton_canonical.diagnostics.tolerance as tolerance_module
import kamerton_canonical.diagnostics.tolerance_asset_codec as codec_module
import kamerton_canonical.diagnostics.tolerance_asset_codec_records as records_module
import kamerton_canonical.diagnostics.tolerance_asset_validation as validation_module
import kamerton_canonical.diagnostics.tolerance_contract as contract_module
from kamerton_canonical.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_canonical.diagnostics.tolerance_asset_codec import (
    decode_tolerance_asset,
    encode_tolerance_asset,
    tolerance_asset_sha256,
    tolerance_asset_to_json,
)
from kamerton_canonical.diagnostics.tolerance_asset_records import GraphPhaseToleranceAsset
from kamerton_canonical.engine import (
    CachedForwardRequest,
    ForwardNumericRequest,
    forward,
    parameter_specs,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.tolerance_evidence.tolerance_asset import (
    derive_graph_phase_tolerance_asset,
)

_CONFIGURATION_SHA256 = "c" * 64


@pytest.fixture(scope="module")
def graph_asset() -> GraphPhaseToleranceAsset:
    configuration = ModelConfiguration(
        input_width=1,
        model_width=2,
        intermediate_width=1,
        block_count=1,
        output_width=1,
        rms_epsilon=1.0e-6,
        output_bias=False,
    )
    workload_configuration = WorkloadConfiguration(
        batch_size=1,
        loss_identity="mean_squared_error",
    )
    parameters: dict[str, NDArray[np.float32]] = {}
    for spec in parameter_specs(configuration):
        parameters[spec.name] = (
            np.ones(spec.shape, dtype=np.float32)
            if spec.kind == "normalization_scale"
            else np.full(spec.shape, np.float32(0.125), dtype=np.float32)
        )
    result = forward(
        configuration,
        workload_configuration,
        parameters,
        np.array([[0.25]], dtype=np.float32),
        CachedForwardRequest(
            "route-codec",
            _CONFIGURATION_SHA256,
            ForwardNumericRequest(
                numeric_mode="fp32",
                capture_numeric_trace=True,
            ),
        ),
    )
    assert result.numeric_trace is not None
    return derive_graph_phase_tolerance_asset(
        configuration,
        workload_configuration,
        "canonical_forward_v1",
        "fp32",
        result.numeric_trace,
    )


def test_should_roundtrip_both_graph_route_record_families_when_asset_is_decoded(
    graph_asset: GraphPhaseToleranceAsset,
) -> None:
    # Given: canonical-side witnesses and candidate-side symbolic route functions
    assert graph_asset.generation_route_contributions
    assert graph_asset.route_envelope_requirements

    # When: their containing graph asset is authenticated and decoded
    payload = encode_tolerance_asset(graph_asset)
    decoded = decode_tolerance_asset(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=tolerance_asset_sha256(payload),
    )

    # Then: all current route rows and nested coefficients remain exact and immutable
    assert tuple(row.contribution_id for row in decoded.generation_route_contributions) == tuple(
        row.contribution_id for row in graph_asset.generation_route_contributions
    )
    for decoded_row, expected_row in zip(
        decoded.generation_route_contributions,
        graph_asset.generation_route_contributions,
        strict=True,
    ):
        np.testing.assert_array_equal(
            decoded_row.correctly_rounded_result,
            expected_row.correctly_rounded_result,
        )
        np.testing.assert_array_equal(
            decoded_row.observed_absolute_error,
            expected_row.observed_absolute_error,
        )
        np.testing.assert_array_equal(
            decoded_row.correct_rounding_half_ulp,
            expected_row.correct_rounding_half_ulp,
        )
    assert decoded.route_envelope_requirements == graph_asset.route_envelope_requirements
    assert encode_tolerance_asset(decoded) == payload
    assert all(
        not row.correctly_rounded_result.flags.writeable
        for row in decoded.generation_route_contributions
    )
    assert {
        coefficient.evaluation_dtype
        for row in decoded.route_envelope_requirements
        for coefficient in row.ulp_coefficients
    } == {"binary32", "binary64"}


@pytest.mark.parametrize(
    "mutation",
    ("generation", "coefficient"),
    ids=("generation-record", "coefficient-record"),
)
def test_should_refuse_open_or_incomplete_nested_route_records_when_asset_is_decoded(
    graph_asset: GraphPhaseToleranceAsset,
    mutation: str,
) -> None:
    # Given: authenticated canonical JSON with one nested route schema violation
    document = copy.deepcopy(tolerance_asset_to_json(graph_asset))
    phase = cast(dict[str, Any], document["payload"])
    if mutation == "generation":
        row = cast(dict[str, Any], phase["generation_route_contributions"][0])
        row["unknown"] = True
    else:
        requirement = cast(dict[str, Any], phase["route_envelope_requirements"][0])
        coefficient = cast(dict[str, Any], requirement["ulp_coefficients"][0])
        del coefficient["absolute_contribution_per_ulp"]
    payload = rfc8785.dumps(cast(Any, document))

    # When: the mutated nested document crosses the authenticated decoder
    # Then: closed records reject unknown or missing fields
    with pytest.raises(CanonicalReferenceError, match="fields are incomplete or unknown"):
        decode_tolerance_asset(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )


def _comparison_with_nonarray_dependency(graph_asset: GraphPhaseToleranceAsset) -> object:
    wrapper = tolerance_asset_to_json(graph_asset)
    payload = cast(dict[str, object], wrapper["payload"])
    comparison = dict(cast(list[dict[str, object]], payload["comparisons"])[0])
    comparison["dependencies"] = {}
    return records_module.comparison_from_json(comparison)


def _route_with_nonarray_coefficients(graph_asset: GraphPhaseToleranceAsset) -> object:
    wrapper = tolerance_asset_to_json(graph_asset)
    payload = cast(dict[str, object], wrapper["payload"])
    route = dict(cast(list[dict[str, object]], payload["route_envelope_requirements"])[0])
    route["ulp_coefficients"] = {}
    return records_module.route_requirement_from_json(route)


def _decode_authenticated(payload: bytes) -> object:
    return decode_tolerance_asset(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _generation_with_wrong_arithmetic(graph_asset: GraphPhaseToleranceAsset) -> object:
    row = graph_asset.generation_route_contributions[0]
    invalid = replace(row, absolute_error_bound_norm=row.absolute_error_bound_norm + 1.0)
    changed = replace(graph_asset, generation_route_contributions=(invalid,))
    comparison_ids = tuple(item.comparison_id for item in graph_asset.comparisons)
    return validation_module._generation_routes(changed, comparison_ids)


def _comparison_with_wrong_equation(graph_asset: GraphPhaseToleranceAsset) -> object:
    item = graph_asset.comparisons[0]
    invalid = replace(item, concrete_absolute_floor=item.concrete_absolute_floor + 1.0)
    generations = [
        row
        for row in graph_asset.generation_route_contributions
        if row.target_comparison_id == item.comparison_id
    ]
    validation_module._validate_comparison_equation(invalid, generations)
    return None


def _route_with_wrong_inventory(graph_asset: GraphPhaseToleranceAsset) -> object:
    route = replace(graph_asset.route_envelope_requirements[0], requirement_id="foreign")
    changed = replace(
        graph_asset,
        route_envelope_requirements=(route, *graph_asset.route_envelope_requirements[1:]),
    )
    resolved = {
        item.comparison_id: item.concrete_absolute_floor for item in graph_asset.comparisons
    }
    validation_module._validate_route_inventory(changed, resolved)
    return None


def _bf16_gate_edge(graph_asset: GraphPhaseToleranceAsset, edge: str) -> object:
    item = graph_asset.comparisons[1]
    shape = (1,) if edge == "outside" else item.shape
    gate = tolerance_module.derive_bfloat16_discrete_gate(
        tensor_kappa2=item.local_reduction.tensor_kappa2,
        exact_zero_reduction=item.local_reduction.exact_zero_reduction,
        reduction_extent=item.local_reduction.reduction_extent,
        element_count=math.prod(shape),
    )
    exemptions = tuple(
        int(index)
        for index in np.flatnonzero(
            (
                item.per_coordinate_concrete_absolute_floors
                > 2.0 * item.store_floor.per_coordinate_absolute_quantums
            ).reshape(-1)
        )
    )
    if edge == "gate":
        gate = replace(gate, permitted_count=gate.permitted_count + 1)
    elif edge == "exemption":
        exemptions = ()
    invalid = replace(
        item,
        shape=shape,
        numeric_mode="bf16",
        bfloat16_discrete_gate=gate,
        cancellation_exempt_flat_indices=exemptions,
    )
    validation_module._validate_comparison_gate(invalid)
    return None


def _invalid_decode_inputs(edge: str) -> tuple[bytes, int, str]:
    payload: bytes = b"{}"
    byte_count: int = len(payload)
    digest = hashlib.sha256(payload).hexdigest()
    if edge == "payload":
        payload = cast(bytes, bytearray())
    elif edge == "count":
        byte_count = cast(int, False)
    elif edge == "digest":
        digest = "wrong"
    else:
        byte_count = 0
    return payload, byte_count, digest


def _asset_decode_edge(edge: str) -> object:
    payload, byte_count, digest = _invalid_decode_inputs(edge)
    return decode_tolerance_asset(payload, expected_byte_count=byte_count, expected_sha256=digest)


def _catalog_decode_edge(edge: str) -> object:
    payload, byte_count, digest = _invalid_decode_inputs(edge)
    return envelope_codec_module.decode_elementary_envelope_catalog(
        payload, expected_byte_count=byte_count, expected_sha256=digest
    )


@pytest.mark.parametrize(
    "action",
    (
        pytest.param(lambda _asset: records_module.string_value("", "edge"), id="record_string"),
        pytest.param(lambda _asset: records_module._integer(True, "edge"), id="record_integer"),
        pytest.param(lambda _asset: records_module._decimal("01", "edge"), id="record_decimal"),
        pytest.param(
            lambda _asset: records_module._decimal("0", "edge", positive=True),
            id="record_decimal_range",
        ),
        pytest.param(lambda _asset: records_module._number([], "edge"), id="record_number"),
        pytest.param(lambda _asset: records_module._number(-1.0, "edge"), id="record_negative"),
        pytest.param(lambda _asset: records_module._string_tuple({}, "edge"), id="record_array"),
        pytest.param(
            lambda _asset: records_module._string_tuple(["same", "same"], "edge"),
            id="record_unique",
        ),
        pytest.param(lambda _asset: records_module._shape({}), id="record_shape"),
        pytest.param(
            lambda _asset: records_module._tensor(object(), (1,), "edge"), id="record_tensor"
        ),
        pytest.param(
            lambda _asset: records_module._tensor([object()], (1,), "edge"),
            id="record_tensor_conversion",
        ),
        pytest.param(
            lambda _asset: records_module._tensor([1.0], (2,), "edge"),
            id="record_tensor_shape",
        ),
        pytest.param(lambda _asset: records_module._boolean(0, "edge"), id="record_boolean"),
        pytest.param(_comparison_with_nonarray_dependency, id="comparison_array"),
        pytest.param(lambda _asset: records_module._family("sin"), id="record_family"),
        pytest.param(lambda _asset: records_module._dtype("binary16"), id="record_dtype"),
        pytest.param(_route_with_nonarray_coefficients, id="route_coefficient_array"),
        pytest.param(lambda _asset: records_module.phase_from_json("foreign"), id="record_phase"),
        pytest.param(lambda _asset: codec_module._json_value(object()), id="asset_value"),
        pytest.param(
            lambda _asset: codec_module._tolerance_payload_to_json(
                cast(GraphPhaseToleranceAsset, object())
            ),
            id="asset_type",
        ),
        pytest.param(lambda _asset: codec_module._canonical_bytes(float("nan")), id="asset_nan"),
        pytest.param(
            lambda _asset: tolerance_asset_sha256(cast(bytes, bytearray())),
            id="asset_payload_type",
        ),
        pytest.param(lambda _asset: codec_module._array((), "edge"), id="asset_array"),
        pytest.param(
            lambda _asset: _decode_authenticated(b'{"field":1,"field":2}'),
            id="asset_duplicate",
        ),
        pytest.param(lambda _asset: _decode_authenticated(b'{"field":NaN}'), id="asset_nonfinite"),
        pytest.param(lambda _asset: _decode_authenticated(b"\xef\xbb\xbf{}"), id="asset_bom"),
        pytest.param(lambda _asset: _decode_authenticated(b"\xff"), id="asset_utf8"),
        pytest.param(lambda _asset: _decode_authenticated(b"{"), id="asset_json"),
        pytest.param(lambda _asset: _decode_authenticated(b"{ }"), id="asset_canonical"),
        pytest.param(
            lambda _asset: contract_module.wrap_tolerance_payload(
                cast(contract_module.ToleranceArtifactKind, "foreign"), {}
            ),
            id="wrapper_kind",
        ),
        pytest.param(
            lambda _asset: contract_module.wrap_tolerance_payload(
                contract_module.GRAPH_PHASE_TOLERANCE_KIND,
                cast(dict[str, object], []),
            ),
            id="wrapper_payload",
        ),
        pytest.param(
            lambda _asset: contract_module.unwrap_tolerance_payload(
                {
                    "artifact_kind": contract_module.GRAPH_PHASE_TOLERANCE_KIND,
                    "contract_id": contract_module.TOLERANCE_CONTRACT_ID,
                    "payload": [],
                },
                contract_module.GRAPH_PHASE_TOLERANCE_KIND,
            ),
            id="unwrapped_payload",
        ),
        pytest.param(
            lambda asset: validation_module._comparison_ids(
                replace(asset, tolerance_decision_id="wrong")
            ),
            id="asset_decision",
        ),
        pytest.param(_generation_with_wrong_arithmetic, id="generation_arithmetic"),
        pytest.param(
            lambda asset: validation_module._validate_comparison_identity(
                replace(asset.comparisons[0], numeric_mode="bf16")
            ),
            id="comparison_mode",
        ),
        pytest.param(
            lambda asset: validation_module._validate_comparison_identity(
                replace(
                    asset.comparisons[0],
                    local_reduction=replace(asset.comparisons[0].local_reduction, site="wrong"),
                )
            ),
            id="comparison_reduction_site",
        ),
        pytest.param(
            lambda asset: validation_module._validate_comparison_identity(
                replace(
                    asset.comparisons[0],
                    store_floor=replace(
                        asset.comparisons[0].store_floor, absolute_quantum_norm=0.0
                    ),
                )
            ),
            id="comparison_quantum_norm",
        ),
        pytest.param(
            lambda asset: validation_module._validate_comparison_identity(
                replace(asset.comparisons[0], concrete_absolute_floor=0.0)
            ),
            id="comparison_floor_norm",
        ),
        pytest.param(_comparison_with_wrong_equation, id="comparison_equation"),
        pytest.param(lambda asset: _bf16_gate_edge(asset, "gate"), id="comparison_gate"),
        pytest.param(lambda asset: _bf16_gate_edge(asset, "exemption"), id="comparison_exemption"),
        pytest.param(
            lambda asset: _bf16_gate_edge(asset, "outside"), id="comparison_exemption_range"
        ),
        pytest.param(_route_with_wrong_inventory, id="route_inventory"),
        pytest.param(lambda _asset: _asset_decode_edge("payload"), id="asset_decode_payload"),
        pytest.param(lambda _asset: _asset_decode_edge("count"), id="asset_decode_count"),
        pytest.param(lambda _asset: _asset_decode_edge("digest"), id="asset_decode_digest"),
        pytest.param(lambda _asset: _asset_decode_edge("length"), id="asset_decode_length"),
        pytest.param(lambda _asset: _catalog_decode_edge("payload"), id="catalog_decode_payload"),
        pytest.param(lambda _asset: _catalog_decode_edge("count"), id="catalog_decode_count"),
        pytest.param(lambda _asset: _catalog_decode_edge("digest"), id="catalog_decode_digest"),
        pytest.param(lambda _asset: _catalog_decode_edge("length"), id="catalog_decode_length"),
        pytest.param(
            lambda _asset: json_fields_module.require_nonnegative_finite(-1.0, "edge"),
            id="catalog_negative_number",
        ),
    ),
)
def test_should_refuse_codec_edge_when_closed_graph_payload_is_decoded(
    graph_asset: GraphPhaseToleranceAsset,
    action: Callable[[GraphPhaseToleranceAsset], object],
) -> None:
    # Given: one malformed graph codec scalar, row, wrapper, or authenticated payload
    # When: the strict graph tolerance codec consumes that isolated value
    # Then: the closed codec refuses it before a typed asset can escape
    with pytest.raises(CanonicalReferenceError):
        action(graph_asset)
