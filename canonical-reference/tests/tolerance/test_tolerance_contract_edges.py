"""Focused refusal coverage for graph tolerance traces and assets."""

import math
from collections.abc import Callable
from dataclasses import replace
from typing import cast

import numpy as np
import pytest

import kamerton_canonical.diagnostics.tolerance_asset_codec as asset_codec
import kamerton_canonical.diagnostics.tolerance_asset_codec_records as records_codec
import kamerton_canonical.diagnostics.tolerance_asset_validation as asset_validation
import kamerton_canonical.diagnostics.tolerance_comparison as comparison
import kamerton_canonical.diagnostics.tolerance_numeric as numeric_comparison
import kamerton_canonical.diagnostics.tolerance_trace as trace_validation
import kamerton_canonical.runner.tolerance_evidence.graph_tolerance_routes as graph_routes
from kamerton_canonical.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_canonical.data_type import (
    Float64Tensor,
    immutable_float64_tensor,
    immutable_float_tensor,
)
from kamerton_canonical.diagnostics.elementary_envelope import (
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels import graph_losses, operators
from kamerton_canonical.kernels.numeric_trace import (
    AnalyticDependencyTrace,
    ElementaryFunctionFamily,
    ElementaryFunctionTrace,
    NumericTrace,
)
from kamerton_canonical.runner.tolerance_evidence import tolerance_asset
from tests.tolerance.tolerance_test_support import _EdgeContext
from tests.tolerance.tolerance_test_support import edge_capture as _capture
from tests.tolerance.tolerance_test_support import edge_parameters as _parameters
from tests.tolerance.tolerance_test_support import edge_workload as _workload

type _RefusalAction = Callable[[_EdgeContext], object]
_CONFIGURATION_SHA256 = "c" * 64


def _f64(value: object) -> Float64Tensor:
    return immutable_float64_tensor(np.asarray(value, dtype=np.float64))


@pytest.fixture(scope="module")
def edge_context() -> _EdgeContext:
    configuration = ModelConfiguration(
        input_width=1,
        model_width=2,
        intermediate_width=2,
        block_count=1,
        output_width=1,
        rms_epsilon=1.0e-6,
        output_bias=False,
    )
    parameters = _parameters(configuration)
    trace, fp32_asset = _capture(configuration, parameters, "fp32")
    _bf16_trace, bf16_asset = _capture(configuration, parameters, "bf16")
    return _EdgeContext(configuration, _workload(), trace, fp32_asset, bf16_asset)


def _elementary() -> ElementaryFunctionTrace:
    argument = _f64([4.0])
    return ElementaryFunctionTrace("edge.sqrt", "sqrt", (argument,), _f64([2.0]), (1,), None)


def _invalid_generation(context: _EdgeContext) -> object:
    row = replace(context.fp32_asset.generation_route_contributions[0], contribution_id="foreign")
    return asset_validation._generation_routes(
        replace(context.fp32_asset, generation_route_contributions=(row,)),
        tuple(item.comparison_id for item in context.fp32_asset.comparisons),
    )


def _invalid_dependency(context: _EdgeContext) -> object:
    item = next(row for row in context.fp32_asset.comparisons if row.dependencies)
    dependency = replace(item.dependencies[0], propagated_absolute_floor=math.inf)
    asset_validation._validate_dependencies(replace(item, dependencies=(dependency,)), {})
    return None


def _invalid_intrinsic(context: _EdgeContext) -> object:
    item = next(row for row in context.fp32_asset.comparisons if row.intrinsic_reduction_floors)
    intrinsic = replace(item.intrinsic_reduction_floors[0], propagated_absolute_floor=math.inf)
    asset_validation._validate_intrinsic_floors(
        replace(item, intrinsic_reduction_floors=(intrinsic,))
    )
    return None


def _invalid_route_inventory(context: _EdgeContext) -> object:
    resolved = {
        item.comparison_id: item.concrete_absolute_floor for item in context.fp32_asset.comparisons
    }
    asset_validation._validate_route_inventory(
        replace(context.fp32_asset, generation_route_contributions=()), resolved
    )
    return None


def _validate_dependencies(
    context: _EdgeContext, dependencies: tuple[AnalyticDependencyTrace, ...]
) -> object:
    trace = replace(context.trace, analytic_dependencies=dependencies)
    inventory = trace_validation.graph_trace_inventory(
        context.configuration, context.workload_configuration, "canonical_forward_v1"
    )
    routes = {row.site: row for row in context.trace.elementary_functions}
    trace_validation._validate_analytic_dependencies(trace, inventory, routes)
    return None


def _invalid_trace_dependency(context: _EdgeContext) -> object:
    dependency = replace(context.trace.analytic_dependencies[0], amplification_factor=-1.0)
    return _validate_dependencies(context, (dependency,))


def _unknown_trace_dependency(context: _EdgeContext) -> object:
    return _validate_dependencies(
        context, (AnalyticDependencyTrace("unknown", "input", 1.0, "edge"),)
    )


def _bad_comparison_json(context: _EdgeContext) -> object:
    wrapper = asset_codec.tolerance_asset_to_json(context.fp32_asset)
    payload = cast(dict[str, object], wrapper["payload"])
    row = dict(cast(list[dict[str, object]], payload["comparisons"])[0])
    row["dependencies"] = {}
    return records_codec.comparison_from_json(row)


def _bad_route_json(context: _EdgeContext) -> object:
    wrapper = asset_codec.tolerance_asset_to_json(context.fp32_asset)
    payload = cast(dict[str, object], wrapper["payload"])
    row = dict(cast(list[dict[str, object]], payload["route_envelope_requirements"])[0])
    row["ulp_coefficients"] = {}
    return records_codec.route_requirement_from_json(row)


def _overflowing_route_quantum(_context: _EdgeContext) -> object:
    with np.errstate(over="ignore"):
        return graph_routes._binary32_quantums(_f64([1.0e100]))


def _overflowing_route_sum(_context: _EdgeContext) -> object:
    with np.errstate(over="ignore"):
        return graph_routes._directed_add(
            _f64([float.fromhex("0x1.fffffffffffffp+1023")]), _f64([1.0e308])
        )


def _overflowing_coordinate_sum(_context: _EdgeContext) -> object:
    with np.errstate(over="ignore"):
        return tolerance_asset._directed_add_coordinates(
            _f64([float.fromhex("0x1.fffffffffffffp+1023")]), _f64([1.0e308])
        )


@pytest.mark.parametrize(
    "action",
    (
        pytest.param(_bad_comparison_json, id="comparison_array"),
        pytest.param(_bad_route_json, id="route_coefficient_array"),
        pytest.param(
            lambda _context: trace_validation.graph_trace_inventory(
                cast(ModelConfiguration, object()), _workload(), "canonical_forward_v1"
            ),
            id="trace_configuration",
        ),
        pytest.param(
            lambda context: trace_validation.graph_trace_inventory(
                context.configuration,
                context.workload_configuration,
                cast(trace_validation.TolerancePhase, "foreign"),
            ),
            id="trace_phase",
        ),
        pytest.param(
            lambda context: trace_validation.validate_graph_numeric_trace(
                context.configuration,
                context.workload_configuration,
                "canonical_forward_v1",
                "fp32",
                cast(NumericTrace, object()),
            ),
            id="trace_type",
        ),
        pytest.param(
            lambda context: trace_validation.validate_graph_numeric_trace(
                context.configuration,
                context.workload_configuration,
                "canonical_forward_v1",
                "fp32",
                replace(context.trace, stores=context.trace.stores[1:]),
            ),
            id="trace_stores",
        ),
        pytest.param(
            lambda context: trace_validation.validate_graph_numeric_trace(
                context.configuration,
                context.workload_configuration,
                "canonical_forward_v1",
                "fp32",
                replace(
                    context.trace,
                    stores=(
                        replace(context.trace.stores[0], numeric_mode="bf16"),
                        *context.trace.stores[1:],
                    ),
                ),
            ),
            id="trace_store_mode",
        ),
        pytest.param(
            lambda context: trace_validation.validate_graph_numeric_trace(
                context.configuration,
                context.workload_configuration,
                "canonical_forward_v1",
                "fp32",
                replace(
                    context.trace,
                    stores=(
                        replace(
                            context.trace.stores[0],
                            pre_round=context.trace.stores[0].pre_round.copy(),
                        ),
                        *context.trace.stores[1:],
                    ),
                ),
            ),
            id="trace_store_tensor",
        ),
        pytest.param(
            lambda context: trace_validation.validate_graph_numeric_trace(
                context.configuration,
                context.workload_configuration,
                "canonical_forward_v1",
                "fp32",
                replace(context.trace, reductions=context.trace.reductions[1:]),
            ),
            id="trace_reductions",
        ),
        pytest.param(
            lambda context: trace_validation.validate_graph_numeric_trace(
                context.configuration,
                context.workload_configuration,
                "canonical_forward_v1",
                "fp32",
                replace(
                    context.trace,
                    elementary_functions=(context.trace.elementary_functions[0],) * 2,
                ),
            ),
            id="trace_routes",
        ),
        pytest.param(
            lambda _context: trace_validation._validate_elementary(
                replace(_elementary(), function_family=cast(ElementaryFunctionFamily, "sin"))
            ),
            id="trace_elementary_family",
        ),
        pytest.param(
            lambda _context: trace_validation._validate_elementary(
                replace(_elementary(), arguments=())
            ),
            id="trace_elementary_arity",
        ),
        pytest.param(
            lambda _context: trace_validation._validate_elementary(
                replace(_elementary(), result=_f64([3.0]))
            ),
            id="trace_elementary_result",
        ),
        pytest.param(
            lambda _context: trace_validation._validate_elementary(
                replace(_elementary(), logical_shape=(2,))
            ),
            id="trace_elementary_mapping",
        ),
        pytest.param(_invalid_trace_dependency, id="trace_dependency"),
        pytest.param(_unknown_trace_dependency, id="trace_dependency_source"),
        pytest.param(
            lambda context: _validate_dependencies(context, ()), id="trace_dependency_closure"
        ),
        pytest.param(
            lambda context: asset_validation._comparison_ids(
                replace(context.fp32_asset, asset_version="wrong")
            ),
            id="asset_version",
        ),
        pytest.param(
            lambda context: asset_validation._comparison_ids(
                replace(context.fp32_asset, comparisons=())
            ),
            id="asset_comparisons",
        ),
        pytest.param(
            lambda context: asset_validation._generation_routes(
                replace(
                    context.fp32_asset,
                    generation_route_contributions=(
                        cast(graph_routes.GenerationRouteContribution, object()),
                    ),
                ),
                tuple(item.comparison_id for item in context.fp32_asset.comparisons),
            ),
            id="generation_type",
        ),
        pytest.param(_invalid_generation, id="generation_identity"),
        pytest.param(_invalid_intrinsic, id="intrinsic_floor"),
        pytest.param(_invalid_dependency, id="dependency_floor"),
        pytest.param(_invalid_route_inventory, id="route_inventory"),
        pytest.param(
            lambda context: asset_validation._validate_comparison_identity(
                replace(
                    context.fp32_asset.comparisons[0],
                    store_floor=replace(
                        context.fp32_asset.comparisons[0].store_floor, store_site="wrong"
                    ),
                )
            ),
            id="comparison_identity",
        ),
        pytest.param(
            lambda context: asset_validation._validate_comparison_gate(
                replace(
                    context.fp32_asset.comparisons[0],
                    bfloat16_discrete_gate=context.bf16_asset.comparisons[0].bfloat16_discrete_gate,
                )
            ),
            id="comparison_gate_mode",
        ),
        pytest.param(_overflowing_route_quantum, id="graph_route_binary32"),
        pytest.param(_overflowing_route_sum, id="graph_route_sum"),
        pytest.param(
            lambda _context: tolerance_asset._bf16_quantums(_f64([math.nan])),
            id="bf16_neighbors",
        ),
        pytest.param(_overflowing_coordinate_sum, id="coordinate_sum"),
        pytest.param(
            lambda context: numeric_comparison._bf16_diagnostics(
                replace(context.bf16_asset.comparisons[0], bfloat16_discrete_gate=None),
                np.asarray([0], dtype=np.uint16),
                np.asarray([0], dtype=np.uint16),
            ),
            id="comparison_bf16_gate",
        ),
        pytest.param(
            lambda _context: comparison.numeric_comparison_diagnostic(
                comparison_id="tensor",
                golden=_f64([0.0]),
                candidate=_f64([0.0]),
                absolute_limit=0.0,
                relative_accumulation_limit=None,
                golden_bf16_codes=np.asarray([0], dtype=np.uint16),
            ),
            id="comparison_bf16_inputs",
        ),
        pytest.param(
            lambda context: graph_losses.loss_gradient(
                context.configuration,
                WorkloadConfiguration(batch_size=1, loss_identity="softmax_cross_entropy"),
                immutable_float_tensor(np.asarray([[0.0]], dtype=np.float32)),
                np.asarray([1], dtype=np.uint32),
                operators.NumericContext("fp32", None),
            ),
            id="loss_class_index",
        ),
    ),
)
def test_should_refuse_invalid_contract_edge_when_boundary_is_crossed(
    edge_context: _EdgeContext,
    action: _RefusalAction,
) -> None:
    # Given: one isolated malformed input at a graph tolerance boundary
    # When: the boundary validates or evaluates that malformed input
    # Then: the malformed input is refused without fallback evidence
    with pytest.raises((CanonicalReferenceError, ValueError)):
        action(edge_context)


def test_should_return_no_evidence_when_graph_routes_have_no_bindings(
    edge_context: _EdgeContext,
) -> None:
    # Given: a closed graph asset with open candidate-route requirements
    tensors = {
        item.comparison_id: np.zeros(item.shape, dtype=np.float32)
        for item in edge_context.fp32_asset.comparisons
    }

    # When: comparison receives no engine route bindings
    result = comparison.compare_graph_phase_tensors(
        asset=edge_context.fp32_asset,
        golden_tensors=tensors,
        candidate_tensors=tensors,
        route_bindings=(),
        envelope_catalog=canonical_elementary_envelope_catalog(),
    )
    inventory = trace_validation.graph_trace_inventory(
        edge_context.configuration,
        edge_context.workload_configuration,
        "canonical_backward_v1",
    )

    # Then: unresolved elementary functions return typed no evidence
    assert type(result) is comparison.ComparisonNoEvidence
    assert result.reason_id == "unresolved_elementary_function_envelope"
    assert all(inventory)
