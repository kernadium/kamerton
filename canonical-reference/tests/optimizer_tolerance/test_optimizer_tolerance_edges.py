"""Focused closed-domain edges for optimizer tolerance and state artifacts."""

import hashlib
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any, cast

import numpy as np
import pytest
import rfc8785

import kamerton_canonical.diagnostics.tolerance_contract as contract_module
from kamerton_canonical.configuration import (
    ModelConfiguration,
    json_fields,
    plan_parameter_shapes,
)
from kamerton_canonical.configuration import optimizer as optimizer_configuration_module
from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics.elementary_envelope import (
    ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID,
    ELEMENTARY_ROUTE_REASON_ID,
    derive_elementary_ulp_coefficient,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.ports import (
    optimizer_parameter_specifications,
)
from kamerton_canonical.optimizer.state_persistence.codec import encode_first_moment
from kamerton_canonical.optimizer.tolerance import q8_tolerance, tolerance
from kamerton_canonical.optimizer.tolerance import tolerance_arithmetic as arithmetic
from kamerton_canonical.optimizer.tolerance import tolerance_asset_codec as asset_codec
from kamerton_canonical.optimizer.tolerance import tolerance_asset_validation as validation
from kamerton_canonical.optimizer.tolerance import tolerance_comparison as comparison
from kamerton_canonical.optimizer.tolerance.q8_tolerance import (
    Q8BlockReconstructionFloor,
    Q8MomentReconstructionFloor,
)
from kamerton_canonical.optimizer.tolerance.tolerance import (
    OptimizerApplyToleranceAsset,
    OptimizerRouteEnvelopeRequirement,
    OptimizerTensorTolerance,
)

_SHA = "a" * 64
_BASE_REASONS = ("optimizer_dependency_propagation", "fp32_optimizer_operation_rounding")


@pytest.mark.parametrize(
    "lexical",
    (
        pytest.param("9910181903705764", id="graph-wide-integral"),
        pytest.param("11784879306408932", id="optimizer-wide-integral"),
    ),
)
def test_should_preserve_wide_integral_binary64_number_when_json_is_recanonicalized(
    lexical: str,
) -> None:
    # Given: an integer lexical form RFC 8785 emits for an integral binary64 value
    safe_maximum = (1 << 53) - 1
    # When: the shared strict JSON parse-int hook reconstructs that unsafe integer token
    parsed = contract_module._parse_tolerance_json_integer(lexical)
    # Then: binary64 values retain their bytes while safe-boundary integers remain integers
    assert type(parsed) is float
    assert rfc8785.dumps(parsed) == lexical.encode()
    assert type(contract_module._parse_tolerance_json_integer(str(safe_maximum))) is int
    assert type(contract_module._parse_tolerance_json_integer(str(-safe_maximum))) is int


def _graph() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=1,
        model_width=2,
        intermediate_width=1,
        block_count=1,
        output_width=1,
        rms_epsilon=1.0e-6,
        output_bias=False,
    )


def _q8_floor() -> Q8MomentReconstructionFloor:
    encoded = encode_first_moment(np.asarray([0.0, 0.5, 1.0], dtype=np.float32))
    return q8_tolerance.derive_q8_reconstruction_floor(encoded)


def _row(
    comparison_id: str,
    *,
    q8: Q8MomentReconstructionFloor | None = None,
) -> OptimizerTensorTolerance:
    shape = (1,) if q8 is None else q8.shape
    floor = (
        immutable_float64_tensor(np.zeros(shape, dtype=np.float64))
        if q8 is None
        else q8.per_coordinate_absolute_limits
    )
    return OptimizerTensorTolerance(
        comparison_id=comparison_id,
        shape=shape,
        per_coordinate_absolute_limits=floor,
        concrete_absolute_floor=0.0 if q8 is None else q8.absolute_limit,
        q8_reconstruction=q8,
        physical_reason_ids=_BASE_REASONS
        if q8 is None
        else (*_BASE_REASONS, q8.physical_reason_id),
    )


def _asset() -> OptimizerApplyToleranceAsset:
    return OptimizerApplyToleranceAsset(
        asset_version="tol001_optimizer_apply_asset_v1",
        tolerance_decision_id="TOL-001",
        master_parameters=(_row("weight.master_parameter"),),
        first_moments=(_row("weight.first_moment"),),
        second_moments=(_row("weight.second_moment"),),
        first_beta_product=(_row("optimizer_state.first_beta_product")),
        second_beta_product=(_row("optimizer_state.second_beta_product")),
        exact_update_count=0,
        route_envelope_requirements=(),
    )


def _route() -> OptimizerRouteEnvelopeRequirement:
    return OptimizerRouteEnvelopeRequirement(
        requirement_id="optimizer.weight.divide",
        route_id="optimizer.weight.divide",
        function_family="division",
        target_comparison_id="weight.master_parameter",
        ulp_coefficients=(derive_elementary_ulp_coefficient("binary32", 1.0, 1.0),),
        catalog_series_id=ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID,
        physical_reason_id=ELEMENTARY_ROUTE_REASON_ID,
        base_floor_overlap_reason_id="fp32_optimizer_operation_rounding",
    )


def _reject_q8_block(case: str) -> object:
    q8 = _q8_floor()
    block = q8.blocks[0]
    mutations: dict[str, object] = {
        "type": object(),
        "coverage": replace(block, start_flat_index=1),
        "empty_reachable": replace(block, reachable_scale_bits=()),
        "wrong_reachable": replace(block, reachable_scale_bits=(block.golden_scale_bits,)),
        "underbound": replace(block, absolute_limit=0.0),
        "reason": replace(block, physical_reason_id="wrong_reason"),
    }
    return validation._validate_q8_block(
        cast(Q8BlockReconstructionFloor, mutations[case]),
        expected_number=0,
        expected_start=0,
        tensor_size=3,
    )


def _reject_q8_parent(case: str) -> object:
    q8 = _q8_floor()
    zero = immutable_float64_tensor(np.zeros(q8.shape, dtype=np.float64))
    mutations: dict[str, object] = {
        "type": object(),
        "empty_blocks": replace(q8, blocks=()),
        "block_count": replace(q8, blocks=(q8.blocks[0], q8.blocks[0])),
        "joined": replace(q8, per_coordinate_absolute_limits=zero),
        "underbound": replace(q8, absolute_limit=0.0),
        "policy": replace(q8, code_distance_is_diagnostic_only=False),
    }
    return validation._validate_q8(
        cast(Q8MomentReconstructionFloor, mutations[case]), q8.shape, q8.kind
    )


def _reject_tensor(case: str) -> None:
    q8 = _q8_floor()
    q8_row = _row("weight.first_moment", q8=q8)
    zero = immutable_float64_tensor(np.zeros(q8.shape, dtype=np.float64))
    one = immutable_float64_tensor(np.ones((1,), dtype=np.float64))
    inflated_q8 = replace(q8, absolute_limit=2.0 * q8.absolute_limit)
    mutations: dict[str, tuple[object, str | None, bool]] = {
        "type": (object(), None, False),
        "coordinate_underbound": (
            replace(_row("weight.master_parameter"), per_coordinate_absolute_limits=one),
            None,
            False,
        ),
        "q8_forbidden": (q8_row, None, False),
        "combined": (replace(q8_row, per_coordinate_absolute_limits=zero), q8.kind, True),
        "child_underbound": (
            replace(
                _row("weight.first_moment", q8=inflated_q8),
                concrete_absolute_floor=q8.absolute_limit,
            ),
            q8.kind,
            True,
        ),
        "reasons": (
            replace(_row("weight.master_parameter"), physical_reason_ids=("wrong",)),
            None,
            False,
        ),
    }
    row, expected_kind, permitted = mutations[case]
    validation._validate_tensor(
        cast(OptimizerTensorTolerance, row),
        expected_q8_kind=expected_kind,
        q8_permitted=permitted,
    )


def _reject_route(case: str) -> object:
    route = _route()
    mutations: dict[str, object] = {
        "type": object(),
        "family": replace(route, function_family="exp"),
        "target": replace(route, target_comparison_id="other.master_parameter"),
        "dtype": replace(
            route,
            ulp_coefficients=(derive_elementary_ulp_coefficient("binary64", 1.0, 1.0),),
        ),
    }
    return validation._validate_route(
        cast(OptimizerRouteEnvelopeRequirement, mutations[case]),
        frozenset(("weight.master_parameter",)),
    )


def _reject_asset(case: str) -> None:
    asset = _asset()
    wrong_first = replace(asset.first_moments[0], comparison_id="other.first_moment")
    mutations: dict[str, object] = {
        "type": object(),
        "version": replace(asset, asset_version="unsupported"),
        "empty_group": replace(asset, master_parameters=()),
        "unequal_groups": replace(asset, first_moments=(*asset.first_moments, wrong_first)),
        "misaligned_groups": replace(asset, first_moments=(wrong_first,)),
        "product_id": replace(
            asset,
            first_beta_product=replace(asset.first_beta_product, comparison_id="wrong.product"),
        ),
        "routes_type": replace(asset, route_envelope_requirements=cast(Any, [])),
    }
    validation.validate_optimizer_tolerance_asset(
        cast(OptimizerApplyToleranceAsset, mutations[case])
    )


def _reject_codec_container(case: str) -> object:
    q8 = _q8_floor()
    block_document = asset_codec._block_json(q8.blocks[0])
    q8_document = asset_codec._q8_json(q8)
    if case == "block_order":
        block_document["start_flat_index"] = "2"
        block_document["stop_flat_index"] = "1"
        return asset_codec._block(block_document)
    if case == "reachable_type":
        block_document["reachable_scale_bits"] = None
        return asset_codec._block(block_document)
    q8_document["blocks"] = None
    return asset_codec._q8(q8_document)


def _basic_operations() -> tuple[Callable[[], object], ...]:
    return (
        lambda: arithmetic.immutable_floor(np.asarray([], dtype=np.float64)),
        lambda: arithmetic.validate_floor(np.zeros(1, dtype=np.float32), (1,), "edge"),
        lambda: arithmetic.validate_floor(np.zeros(1, dtype=np.float64), (2,), "edge"),
        lambda: arithmetic.sqrt_with_floor(
            np.asarray([-1.0], dtype=np.float32), np.zeros(1, dtype=np.float64)
        ),
        lambda: q8_tolerance._immutable_floor(np.asarray([], dtype=np.float64)),
        lambda: q8_tolerance.derive_q8_reconstruction_floor(cast(Any, object())),
        lambda: tolerance.zero_optimizer_tolerance_inputs(
            cast(Any, object()),
        ),
        lambda: tolerance._validated_floor_mapping(
            optimizer_parameter_specifications(plan_parameter_shapes(_graph())),
            {},
            "edge",
        ),
    )


def _codec_operations() -> tuple[Callable[[], object], ...]:
    return (
        lambda: asset_codec._payload_json(cast(OptimizerApplyToleranceAsset, object())),
        lambda: asset_codec._canonical_bytes({"wide": 10**400}),
        lambda: asset_codec.optimizer_tolerance_asset_sha256(cast(bytes, object())),
        lambda: json_fields.require_nonempty_string("", "edge"),
        lambda: asset_codec._boolean(0, "edge"),
        lambda: asset_codec._integer(-1, "edge", 1),
        lambda: json_fields.require_nonnegative_finite("1", "edge"),
        lambda: json_fields.require_nonnegative_finite(10**400, "edge"),
        lambda: asset_codec._shape((), "edge"),
        lambda: asset_codec._tensor({}, (1,), "edge"),
        lambda: asset_codec._tensor([[1.0], [1.0, 2.0]], (2, 1), "edge"),
        lambda: asset_codec._tensor([-0.0], (1,), "edge"),
        lambda: asset_codec._string_tuple({}, "edge"),
        lambda: asset_codec._moment_kind("invalid"),
        lambda: asset_codec._route_family("exp"),
        lambda: asset_codec._route_dtype("binary16"),
        lambda: json_fields.require_array({}, "edge"),
        partial(_reject_codec_container, "block_order"),
        partial(_reject_codec_container, "reachable_type"),
        partial(_reject_codec_container, "blocks_type"),
        lambda: asset_codec.decode_optimizer_tolerance_asset(
            cast(bytes, object()), expected_byte_count=0, expected_sha256=_SHA
        ),
        lambda: asset_codec.decode_optimizer_tolerance_asset(
            b"", expected_byte_count=True, expected_sha256=_SHA
        ),
        lambda: asset_codec.decode_optimizer_tolerance_asset(
            b"{", expected_byte_count=1, expected_sha256=hashlib.sha256(b"{").hexdigest()
        ),
    )


def _validation_operations() -> tuple[Callable[[], object], ...]:
    return (
        lambda: validation._finite_nonnegative(True, "edge"),
        lambda: validation._finite_nonnegative(np.inf, "edge"),
        lambda: validation._nonempty_string("", "edge"),
        lambda: validation._shape([], "edge"),
        lambda: validation._shape((0,), "edge"),
        lambda: validation._floor_tensor(
            immutable_float64_tensor(np.asarray([-0.0], dtype=np.float64)), (1,), "edge"
        ),
        lambda: validation._unsigned(-1, "edge", 1),
        lambda: validation._expected_reachable_scale_bits(0x7F80_0000),
        lambda: validation._parameter_base(".master_parameter", ".master_parameter"),
    )


def _record_operations() -> tuple[Callable[[], object], ...]:
    return (
        *(
            partial(_reject_q8_block, case)
            for case in (
                "type",
                "coverage",
                "empty_reachable",
                "wrong_reachable",
                "underbound",
                "reason",
            )
        ),
        *(
            partial(_reject_q8_parent, case)
            for case in ("type", "empty_blocks", "block_count", "joined", "underbound", "policy")
        ),
        *(
            partial(_reject_tensor, case)
            for case in (
                "type",
                "coordinate_underbound",
                "q8_forbidden",
                "combined",
                "child_underbound",
                "reasons",
            )
        ),
        *(partial(_reject_route, case) for case in ("type", "family", "target", "dtype")),
        *(
            partial(_reject_asset, case)
            for case in (
                "type",
                "version",
                "empty_group",
                "unequal_groups",
                "misaligned_groups",
                "product_id",
                "routes_type",
            )
        ),
    )


def _refusal_operations(category: str) -> tuple[Callable[[], object], ...]:
    factories: dict[str, Callable[[], tuple[Callable[[], object], ...]]] = {
        "basic": _basic_operations,
        "codec": _codec_operations,
        "validation": _validation_operations,
        "records": _record_operations,
    }
    return factories[category]()


@pytest.mark.parametrize(
    "category",
    (
        pytest.param("basic", id="arithmetic-q8-and-tolerance"),
        pytest.param("codec", id="optimizer-asset-codec"),
        pytest.param("validation", id="optimizer-asset-primitives"),
        pytest.param("records", id="optimizer-asset-records"),
    ),
)
def test_should_refuse_an_invalid_optimizer_edge_when_closed_domains_are_enforced(
    category: str,
) -> None:
    # Given: one optimizer tolerance, codec, q8, or neuron reset value outside its domain
    operations = _refusal_operations(category)
    # When: the closed validation boundary is invoked
    # Then: the invalid edge is refused without fallback or normalization
    for operation in operations:
        with pytest.raises(CanonicalReferenceError):
            operation()


def test_should_assert_an_unknown_optimizer_domain_when_exhaustiveness_is_broken() -> None:
    # Given: a domain value outside the optimizer configuration union
    # When: configuration materialization reaches its exhaustiveness guard
    # Then: the impossible domain is asserted instead of silently normalized
    with pytest.raises(AssertionError):
        optimizer_configuration_module._materialize_value(
            value=0.5, name="edge", domain=cast(Any, "invalid")
        )


def test_should_return_closed_sentinels_when_optimizer_edge_predicates_are_false() -> None:
    # Given: foreign stored-moment, registry, and q8-floor lookalikes
    q8 = _q8_floor()
    # When: the three non-raising edge predicates evaluate them
    observed = (
        tolerance._stored_moment_matches(object(), np.zeros(1, dtype=np.float32), second=False),
        comparison._candidate_registry_closure(object(), ("weight",)),
        comparison._same_q8_floor(replace(q8, physical_reason_id="wrong"), q8),
    )
    # Then: each predicate returns its exact closed sentinel
    assert observed == (False, ("candidate:not_a_parameter_registry",), False)
