"""Strict wire and validation tests for optimizer-apply TOL-001 assets."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import rfc8785

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
)
from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics.elementary_envelope import derive_elementary_ulp_coefficient
from kamerton_canonical.diagnostics.tolerance_contract import (
    OPTIMIZER_APPLY_TOLERANCE_KIND,
    TOLERANCE_CONTRACT_ID,
)
from kamerton_canonical.engine import GradientRegistry, parameter_specs
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.state_persistence.codec import (
    encode_first_moment,
    encode_second_moment,
)
from kamerton_canonical.optimizer.tolerance.q8_tolerance import (
    Q8MomentReconstructionFloor,
    derive_q8_reconstruction_floor,
)
from kamerton_canonical.optimizer.tolerance.tolerance import (
    OptimizerApplyToleranceAsset,
    OptimizerTensorTolerance,
)
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import (
    decode_optimizer_tolerance_asset,
    encode_optimizer_tolerance_asset,
    optimizer_tolerance_asset_sha256,
)
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    create_state,
    derive_optimizer_apply_tolerance_asset,
    zero_optimizer_tolerance_inputs,
)

# Independent authenticated known-answer payload (excluding policy SHA metadata).
_KAT_BYTE_COUNT = 26_585
_KAT_SHA256 = "ab083891504f48e3a66f4ec2f7410992fd1e3771a3783e1b66778ea69fd40a74"
_UINT64_MAXIMUM = 0xFFFF_FFFF_FFFF_FFFF


def _derived_asset() -> OptimizerApplyToleranceAsset:
    graph = ModelConfiguration(
        input_width=1,
        model_width=2,
        intermediate_width=1,
        block_count=1,
        output_width=1,
        rms_epsilon=1.0e-6,
        output_bias=False,
    )
    optimizer = OptimizerConfiguration(
        optimizer_variant="adamw32",
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.999,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )
    parameters = {
        spec.name: np.zeros(spec.shape, dtype=np.float32) for spec in parameter_specs(graph)
    }
    gradients = {
        spec.name: np.zeros(spec.shape, dtype=np.float32) for spec in parameter_specs(graph)
    }
    parameters["output_projection.weight"][:] = np.asarray([[1.0, -2.0]], dtype=np.float32)
    gradients["output_projection.weight"][:] = np.asarray([[0.5, -0.25]], dtype=np.float32)
    state = create_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    request = OptimizerStepRequest(
        phase_context=OptimizerOnlyContext(),
        parameter_registry=parameters,
        gradient_registry=GradientRegistry(
            entries=gradients,
            source_parameter_generation_id=state.parameter_generation_id,
        ),
        optimizer_state=state,
        freeze_selection=ALL_COHORTS_ACTIVE,
    )
    return derive_optimizer_apply_tolerance_asset(
        graph, optimizer, request, zero_optimizer_tolerance_inputs(graph)
    )


def _tensor(
    comparison_id: str,
    shape: tuple[int, ...],
    q8: Q8MomentReconstructionFloor | None = None,
) -> OptimizerTensorTolerance:
    floor = (
        immutable_float64_tensor(np.zeros(shape, dtype=np.float64))
        if q8 is None
        else q8.per_coordinate_absolute_limits
    )
    reasons = (
        "optimizer_dependency_propagation",
        "fp32_optimizer_operation_rounding",
        *((q8.physical_reason_id,) if q8 is not None else ()),
    )
    return OptimizerTensorTolerance(
        comparison_id=comparison_id,
        shape=shape,
        per_coordinate_absolute_limits=floor,
        concrete_absolute_floor=0.0 if q8 is None else q8.absolute_limit,
        q8_reconstruction=q8,
        physical_reason_ids=reasons,
    )


def _q8_asset() -> OptimizerApplyToleranceAsset:
    shape = (3,)
    first_q8 = derive_q8_reconstruction_floor(
        encode_first_moment(np.asarray([0.0, 0.5, 1.0], dtype=np.float32))
    )
    second_q8 = derive_q8_reconstruction_floor(
        encode_second_moment(np.asarray([0.0, 0.5, 1.0], dtype=np.float32))
    )
    return OptimizerApplyToleranceAsset(
        asset_version="tol001_optimizer_apply_asset_v1",
        tolerance_decision_id="TOL-001",
        master_parameters=(_tensor("weight.master_parameter", shape),),
        first_moments=(_tensor("weight.first_moment", shape, first_q8),),
        second_moments=(_tensor("weight.second_moment", shape, second_q8),),
        first_beta_product=(_tensor("optimizer_state.first_beta_product", (1,))),
        second_beta_product=(_tensor("optimizer_state.second_beta_product", (1,))),
        exact_update_count=_UINT64_MAXIMUM,
        route_envelope_requirements=(),
    )


def _canonical(value: object) -> bytes:
    return rfc8785.dumps(cast(Any, value))


def _document(payload: bytes) -> dict[str, object]:
    return cast(dict[str, object], json.loads(payload))


def _decode_self_authenticated(payload: bytes) -> OptimizerApplyToleranceAsset:
    return decode_optimizer_tolerance_asset(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=optimizer_tolerance_asset_sha256(payload),
    )


class WhenOptimizerToleranceUsesTheSharedFirstWire:
    def should_match_the_external_identity_and_roundtrip_kat(self) -> None:
        # Given: a deterministic generated AdamW optimizer tolerance asset
        asset = _derived_asset()

        # When: it is encoded, externally authenticated, and decoded
        payload = encode_optimizer_tolerance_asset(asset)
        decoded = _decode_self_authenticated(payload)
        document = _document(payload)

        # Then: the shared wrapper, exact bytes, digest, and typed roundtrip are frozen
        assert document["contract_id"] == TOLERANCE_CONTRACT_ID
        assert document["artifact_kind"] == OPTIMIZER_APPLY_TOLERANCE_KIND
        assert len(payload) == _KAT_BYTE_COUNT
        expected = Path(__file__).parents[1] / "fixtures/tolerance/optimizer-apply-asset.json"
        assert json.loads(payload) == json.loads(expected.read_bytes())
        assert optimizer_tolerance_asset_sha256(payload) == _KAT_SHA256
        assert encode_optimizer_tolerance_asset(decoded) == payload
        assert not payload.endswith(b"\n")

    def should_roundtrip_nested_q8_rows_and_u64_decimal_fields(self) -> None:
        # Given: signed/unsigned q8 rows and the maximum update-count value
        asset = _q8_asset()

        # When: the nested typed asset crosses the strict wire
        payload = encode_optimizer_tolerance_asset(asset)
        decoded = _decode_self_authenticated(payload)

        # Then: u64-capable indices are strings and nested tensors remain immutable
        assert b'"exact_update_count":"18446744073709551615"' in payload
        assert b'"block_number":"0"' in payload
        assert b'"start_flat_index":"0"' in payload
        assert b'"stop_flat_index":"3"' in payload
        q8 = decoded.first_moments[0].q8_reconstruction
        assert q8 is not None
        assert q8.kind == "signed_first_moment"
        assert not q8.per_coordinate_absolute_limits.flags.writeable
        assert encode_optimizer_tolerance_asset(decoded) == payload

    def should_roundtrip_wide_integral_binary64_route_coefficients(self) -> None:
        # Given: the exact finite coefficient from suite case 3 / bf16 / apply 4
        asset = _derived_asset()
        route = asset.route_envelope_requirements[0]
        coefficient = derive_elementary_ulp_coefficient(
            "binary32", route.ulp_coefficients[0].result_quantum_norm, 11784879306408932.0
        )
        asset = replace(
            asset,
            route_envelope_requirements=(
                replace(route, ulp_coefficients=(coefficient,)),
                *asset.route_envelope_requirements[1:],
            ),
        )
        # When: the valid integral lexical form crosses authenticated decoding
        payload = encode_optimizer_tolerance_asset(asset)
        decoded = _decode_self_authenticated(payload)
        restored = decoded.route_envelope_requirements[0].ulp_coefficients[0]
        # Then: the coefficient retains its binary64 bits and canonical bytes
        assert b'"propagation_coefficient":11784879306408932' in payload
        assert restored.propagation_coefficient.hex() == coefficient.propagation_coefficient.hex()
        assert encode_optimizer_tolerance_asset(decoded) == payload


class WhenOptimizerToleranceAuthenticationFails:
    def should_refuse_before_typed_reconstruction(self) -> None:
        # Given: valid canonical bytes plus independently wrong external identities
        payload = encode_optimizer_tolerance_asset(_derived_asset())
        digest = optimizer_tolerance_asset_sha256(payload)

        # When: each invalid identity is submitted to authenticated decoding
        # Then: byte count, digest value, and digest grammar each refuse
        with pytest.raises(CanonicalReferenceError, match="byte count mismatch"):
            decode_optimizer_tolerance_asset(
                payload,
                expected_byte_count=len(payload) + 1,
                expected_sha256=digest,
            )
        with pytest.raises(CanonicalReferenceError, match="SHA-256 mismatch"):
            decode_optimizer_tolerance_asset(
                payload,
                expected_byte_count=len(payload),
                expected_sha256="0" * 64,
            )
        with pytest.raises(CanonicalReferenceError, match="lowercase SHA-256"):
            decode_optimizer_tolerance_asset(
                payload,
                expected_byte_count=len(payload),
                expected_sha256=digest.upper(),
            )


class WhenOptimizerToleranceBytesLeaveTheStrictWire:
    def should_refuse_encoding_and_wrapper_mutations(self) -> None:
        # Given: independently authenticated malformed, noncanonical, or wrong-family bytes
        valid = encode_optimizer_tolerance_asset(_derived_asset())
        adjacent = _document(valid)
        adjacent["artifact_kind"] = "graph_phase_tolerance_v1"
        unknown_wrapper = _document(valid)
        unknown_wrapper["unknown"] = 0
        unknown_payload = _document(valid)
        cast(dict[str, object], unknown_payload["payload"])["unknown"] = 0
        mutations = (
            (b"\xef\xbb\xbf" + valid, "UTF-8 BOM"),
            (b"\xff", "strict UTF-8"),
            (
                b'{"artifact_kind":"optimizer_apply_tolerance_v1",'
                b'"artifact_kind":"optimizer_apply_tolerance_v1"}',
                "duplicate optimizer tolerance field",
            ),
            (b'{"value":NaN}', "non-finite optimizer tolerance number"),
            (b'{"value":11784879306408933}', "canonical RFC 8785"),
            (
                valid.replace(b'"shape":[', b'"shape":[11784879306408932,', 1),
                "shape dimension is outside its unsigned range",
            ),
            (valid + b"\n", "canonical RFC 8785"),
            (_canonical(adjacent), "artifact_kind is unsupported"),
            (_canonical(unknown_wrapper), "wrapper fields are incomplete or unknown"),
            (_canonical(unknown_payload), "fields are incomplete or unknown"),
        )

        # When: each mutation is authenticated at the strict decoder boundary
        # Then: every malformed representation is refused
        for payload, match in mutations:
            with pytest.raises(CanonicalReferenceError, match=match):
                _decode_self_authenticated(payload)


class WhenOptimizerToleranceDecimalFieldsAreNotCanonical:
    @pytest.mark.parametrize(
        "value",
        (
            pytest.param(1, id="json-number"),
            pytest.param(11784879306408932.0, id="wide-json-number"),
            pytest.param("01", id="leading-zero"),
            pytest.param("18446744073709551616", id="u64-overflow"),
        ),
    )
    def should_refuse_update_count_aliases(self, value: object) -> None:
        # Given: canonical JSON whose update count is not canonical in-domain decimal text
        document = _document(encode_optimizer_tolerance_asset(_derived_asset()))
        cast(dict[str, object], document["payload"])["exact_update_count"] = value

        # When: typed reconstruction receives the alias or overflow
        # Then: the noncanonical update count is refused
        with pytest.raises(CanonicalReferenceError, match="exact update_count"):
            _decode_self_authenticated(_canonical(document))

    def should_refuse_negative_and_underbound_floor_values(self) -> None:
        # Given: canonical documents with a negative coordinate or underbound tensor floor
        negative = _document(encode_optimizer_tolerance_asset(_derived_asset()))
        negative_family = cast(dict[str, object], negative["payload"])
        negative_rows = cast(list[dict[str, object]], negative_family["master_parameters"])
        negative_floors = cast(
            list[list[float]], negative_rows[0]["per_coordinate_absolute_limits"]
        )
        negative_floors[0][0] = -1.0
        underbound = _document(encode_optimizer_tolerance_asset(_derived_asset()))
        underbound_family = cast(dict[str, object], underbound["payload"])
        underbound_rows = cast(list[dict[str, object]], underbound_family["master_parameters"])
        underbound_rows[0]["concrete_absolute_floor"] = 0.0

        # When: each invalid floor document is submitted to typed reconstruction
        # Then: neither a negative floor nor a scalar underbound is accepted
        for document, match in (
            (negative, "finite and nonnegative"),
            (underbound, "underbounds its coordinate L2 floor"),
        ):
            with pytest.raises(CanonicalReferenceError, match=match):
                _decode_self_authenticated(_canonical(document))


class WhenOptimizerToleranceQ8BlockFieldsAreMutated:
    @pytest.mark.parametrize(
        ("field", "value", "message"),
        (
            pytest.param("block_number", 0, "q8 block number", id="numeric-block-number"),
            pytest.param(
                "start_flat_index",
                "1",
                "q8 block floors shape does not match",
                id="coverage-gap",
            ),
        ),
    )
    def should_refuse_an_invalid_q8_block_field_after_decode(
        self, field: str, value: object, message: str
    ) -> None:
        # Given: canonical nested q8 bytes with one invalid block field
        document = _document(encode_optimizer_tolerance_asset(_q8_asset()))
        family = cast(dict[str, object], document["payload"])
        first_rows = cast(list[dict[str, object]], family["first_moments"])
        q8 = cast(dict[str, object], first_rows[0]["q8_reconstruction"])
        blocks = cast(list[dict[str, object]], q8["blocks"])
        blocks[0][field] = value

        # When: typed reconstruction validates the mutated q8 block
        # Then: numeric aliases and coverage gaps are refused
        with pytest.raises(CanonicalReferenceError, match=message):
            _decode_self_authenticated(_canonical(document))


class WhenOptimizerToleranceTypedClosureIsMutated:
    def should_refuse_writable_floors_duplicate_routes_and_q8_misalignment(self) -> None:
        # Given: three independent typed mutations of otherwise valid assets
        derived = _derived_asset()
        first_master = derived.master_parameters[0]
        writable = replace(
            first_master,
            per_coordinate_absolute_limits=first_master.per_coordinate_absolute_limits.copy(),
        )
        writable_asset = replace(
            derived,
            master_parameters=(writable, *derived.master_parameters[1:]),
        )
        duplicate_route_asset = replace(
            derived,
            route_envelope_requirements=(
                *derived.route_envelope_requirements,
                derived.route_envelope_requirements[0],
            ),
        )
        q8_asset = _q8_asset()
        first_row = q8_asset.first_moments[0]
        first_q8 = first_row.q8_reconstruction
        assert first_q8 is not None
        wrong_kind_asset = replace(
            q8_asset,
            first_moments=(
                replace(
                    first_row,
                    q8_reconstruction=replace(first_q8, kind="unsigned_second_moment"),
                ),
            ),
        )
        duplicate_comparison_asset = replace(
            q8_asset,
            master_parameters=(
                q8_asset.master_parameters[0],
                q8_asset.master_parameters[0],
            ),
            first_moments=(q8_asset.first_moments[0], q8_asset.first_moments[0]),
            second_moments=(q8_asset.second_moments[0], q8_asset.second_moments[0]),
        )
        wrong_decision_asset = replace(derived, tolerance_decision_id="TOL-002")
        mutations = (
            (writable_asset, "immutable contiguous binary64 floor"),
            (duplicate_route_asset, "route requirements must be unique"),
            (wrong_kind_asset, "q8 moment kind or shape"),
            (duplicate_comparison_asset, "comparison IDs are duplicated"),
            (wrong_decision_asset, "decision binding is invalid"),
        )

        # When: each malformed typed graph is submitted to encoding
        # Then: encoding refuses every mutation before bytes exist
        for asset, match in mutations:
            with pytest.raises(CanonicalReferenceError, match=match):
                encode_optimizer_tolerance_asset(asset)

    def should_refuse_mutated_route_products_catalogs_and_overlap_disclosures(self) -> None:
        # Given: three wire mutations of the first exact open route function
        source = _document(encode_optimizer_tolerance_asset(_derived_asset()))

        def mutated_route() -> tuple[dict[str, object], dict[str, object]]:
            document = cast(dict[str, object], json.loads(_canonical(source)))
            family = cast(dict[str, object], document["payload"])
            routes = cast(list[dict[str, object]], family["route_envelope_requirements"])
            return document, routes[0]

        product_document, product_route = mutated_route()
        coefficients = cast(list[dict[str, object]], product_route["ulp_coefficients"])
        coefficients[0]["absolute_contribution_per_ulp"] = 0.0
        catalog_document, catalog_route = mutated_route()
        catalog_route["catalog_series_id"] = "unreviewed_catalog"
        overlap_document, overlap_route = mutated_route()
        overlap_route["base_floor_overlap_reason_id"] = None

        # When: each route mutation is submitted to authenticated decoding
        # Then: no codec mutation can erase arithmetic, admission, or overlap evidence
        for document, match in (
            (product_document, "directed-up exact"),
            (catalog_document, "catalog series is unsupported"),
            (overlap_document, "declare its conservative base overlap"),
        ):
            with pytest.raises(CanonicalReferenceError, match=match):
                _decode_self_authenticated(_canonical(document))
