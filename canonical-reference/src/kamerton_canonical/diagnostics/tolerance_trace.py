"""Closed graph-trace inventory and validation for generated TOL-001 assets."""

import math

import numpy as np

from ..configuration import ModelConfiguration, WorkloadConfiguration
from ..data_type import Float64Tensor, NumericMode, require_numeric_mode
from ..engine import block_prefix
from ..errors import CanonicalReferenceError
from ..kernels.numeric_trace import ElementaryFunctionTrace, NumericTrace
from .tolerance_asset_records import TolerancePhase

type _TraceDependencies = set[tuple[str, str]]
type _TraceInventory = tuple[tuple[str, ...], dict[str, str], tuple[str, ...], _TraceDependencies]
type _MutableInventory = tuple[list[str], dict[str, str], list[str], _TraceDependencies]


def _forward_inventory(configuration: ModelConfiguration) -> _TraceInventory:
    stores = ["input", "input_projection"]
    reductions = {"input_projection": "forward_gemm"}
    fixed_routes: list[str] = []
    dependencies = {("input", "input_projection")}
    residual_source = "input_projection"
    for number in range(configuration.block_count):
        prefix = block_prefix(number)
        sites = (
            f"{prefix}.normalized",
            f"{prefix}.up_projection",
            f"{prefix}.gate_projection",
            f"{prefix}.gated_activation",
            f"{prefix}.block_delta",
            f"{prefix}.next_residual_stream",
        )
        stores.extend(sites)
        reductions.update(
            {
                f"{prefix}.normalized.mean_square": "rms_mean_square",
                f"{prefix}.up_projection": "forward_gemm",
                f"{prefix}.gate_projection": "forward_gemm",
                f"{prefix}.block_delta": "forward_gemm",
                f"{prefix}.next_residual_stream": "residual_add",
            }
        )
        fixed_routes.extend(_forward_rms_routes(f"{prefix}.normalized"))
        dependencies.update(
            {
                (residual_source, f"{prefix}.normalized"),
                (f"{prefix}.normalized", f"{prefix}.up_projection"),
                (f"{prefix}.normalized", f"{prefix}.gate_projection"),
                (f"{prefix}.up_projection", f"{prefix}.gated_activation"),
                (f"{prefix}.gate_projection", f"{prefix}.gated_activation"),
                (f"{prefix}.gated_activation", f"{prefix}.block_delta"),
                (residual_source, f"{prefix}.next_residual_stream"),
                (f"{prefix}.block_delta", f"{prefix}.next_residual_stream"),
            }
        )
        residual_source = f"{prefix}.next_residual_stream"
    stores.append("final_normalization")
    reductions["final_normalization.mean_square"] = "rms_mean_square"
    fixed_routes.extend(_forward_rms_routes("final_normalization"))
    dependencies.add((residual_source, "final_normalization"))
    stores.append("output_projection")
    reductions["output_projection"] = "forward_gemm"
    dependencies.add(("final_normalization", "output_projection"))
    return tuple(stores), reductions, tuple(fixed_routes), dependencies


def _forward_rms_routes(site: str) -> tuple[str, str, str]:
    return (
        f"{site}.mean_square.divide",
        f"{site}.inverse_root_mean_square.sqrt",
        f"{site}.inverse_root_mean_square.reciprocal",
    )


def _backward_inventory(
    configuration: ModelConfiguration, workload_configuration: WorkloadConfiguration
) -> _TraceInventory:
    if workload_configuration.loss_identity == "mean_squared_error":
        stores = ["target", "loss", "output_gradient"]
        reductions = {"loss": "mse_loss"}
        routes = ["loss.mse.mean.divide", "output_gradient.mse.divide"]
    else:
        stores = ["loss", "output_gradient"]
        reductions = {
            "softmax_denominator": "softmax_denominator",
            "loss": "cross_entropy_loss",
        }
        routes = [
            "softmax_probability.exp",
            "loss.logsumexp.log",
            "softmax_probability.normalize.divide",
            "loss.cross_entropy.mean.divide",
            "output_gradient.cross_entropy.divide",
        ]
    dependencies: set[tuple[str, str]] = set()
    _append_backward_projection(
        stores, reductions, dependencies, "output_projection", "output_gradient"
    )
    if configuration.output_bias:
        stores.append("output_projection.bias_gradient")
        reductions["output_projection.bias_gradient"] = "bias_gradient"
        dependencies.add(("output_gradient", "output_projection.bias_gradient"))
    stores.extend(("final_normalization.input_gradient", "final_normalization.scale_gradient"))
    reductions.update(
        {
            "final_normalization.projection": "rms_backward_projection",
            "final_normalization.scale_gradient": "rms_scale_gradient",
        }
    )
    routes.append("final_normalization.projection.divide")
    dependencies.update(
        {
            ("output_projection.input_gradient", "final_normalization.input_gradient"),
            ("output_projection.input_gradient", "final_normalization.scale_gradient"),
        }
    )
    residual_source = "final_normalization.input_gradient"
    inventory = stores, reductions, routes, dependencies
    for number in reversed(range(configuration.block_count)):
        residual_source = _append_backward_block(inventory, number, residual_source)
    _append_backward_projection(
        stores, reductions, dependencies, "input_projection", residual_source
    )
    return tuple(stores), reductions, tuple(routes), dependencies


def _append_backward_projection(
    stores: list[str],
    reductions: dict[str, str],
    dependencies: set[tuple[str, str]],
    site: str,
    source: str,
) -> None:
    input_site = f"{site}.input_gradient"
    weight_site = f"{site}.weight_gradient"
    stores.extend((input_site, weight_site))
    reductions.update({input_site: "backward_input_gemm", weight_site: "backward_weight_gemm"})
    dependencies.update({(source, input_site), (source, weight_site)})


def _append_backward_block(inventory: _MutableInventory, number: int, residual_source: str) -> str:
    stores, reductions, routes, dependencies = inventory
    prefix = block_prefix(number)
    _append_backward_projection(
        stores, reductions, dependencies, f"{prefix}.down_projection", residual_source
    )
    stores.extend((f"{prefix}.up_gradient", f"{prefix}.gate_gradient"))
    gated_source = f"{prefix}.down_projection.input_gradient"
    dependencies.update(
        {
            (gated_source, f"{prefix}.up_gradient"),
            (gated_source, f"{prefix}.gate_gradient"),
        }
    )
    _append_backward_projection(
        stores,
        reductions,
        dependencies,
        f"{prefix}.up_projection",
        f"{prefix}.up_gradient",
    )
    _append_backward_projection(
        stores,
        reductions,
        dependencies,
        f"{prefix}.gate_projection",
        f"{prefix}.gate_gradient",
    )
    stores.extend(
        (
            f"{prefix}.normalized_gradient",
            f"{prefix}.normalization.input_gradient",
            f"{prefix}.normalization.scale_gradient",
            f"{prefix}.residual_gradient",
        )
    )
    reductions.update(
        {
            f"{prefix}.normalized_gradient": "activation_gradient_add",
            f"{prefix}.normalization.projection": "rms_backward_projection",
            f"{prefix}.normalization.scale_gradient": "rms_scale_gradient",
            f"{prefix}.residual_gradient": "activation_gradient_add",
        }
    )
    routes.append(f"{prefix}.normalization.projection.divide")
    dependencies.update(
        {
            (
                f"{prefix}.up_projection.input_gradient",
                f"{prefix}.normalized_gradient",
            ),
            (
                f"{prefix}.gate_projection.input_gradient",
                f"{prefix}.normalized_gradient",
            ),
            (f"{prefix}.normalized_gradient", f"{prefix}.normalization.input_gradient"),
            (f"{prefix}.normalized_gradient", f"{prefix}.normalization.scale_gradient"),
            (residual_source, f"{prefix}.residual_gradient"),
            (
                f"{prefix}.normalization.input_gradient",
                f"{prefix}.residual_gradient",
            ),
        }
    )
    return f"{prefix}.residual_gradient"


def graph_trace_inventory(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    phase: TolerancePhase,
) -> _TraceInventory:
    """Return the exact graph-owned store, reduction, fixed-route, and dependency inventory."""

    if type(configuration) is not ModelConfiguration:
        raise CanonicalReferenceError("configuration must be an exact ModelConfiguration")
    if phase == "canonical_forward_v1":
        return _forward_inventory(configuration)
    if phase == "canonical_backward_v1":
        return _backward_inventory(configuration, workload_configuration)
    raise CanonicalReferenceError("phase must be canonical_forward_v1 or canonical_backward_v1")


def _expected_elementary_result(trace: ElementaryFunctionTrace) -> Float64Tensor:
    match trace.function_family:
        case "division":
            if bool(np.any(trace.arguments[1] == 0.0)):
                raise CanonicalReferenceError("elementary division denominator must be nonzero")
            return trace.arguments[0] / trace.arguments[1]
        case "exp":
            return np.exp(trace.arguments[0])
        case "log":
            if bool(np.any(trace.arguments[0] <= 0.0)):
                raise CanonicalReferenceError("elementary log argument must be positive")
            return np.log(trace.arguments[0])
        case "reciprocal":
            if bool(np.any(trace.arguments[0] == 0.0)):
                raise CanonicalReferenceError("elementary reciprocal argument must be nonzero")
            return 1.0 / trace.arguments[0]
        case "sqrt":
            if bool(np.any(trace.arguments[0] < 0.0)):
                raise CanonicalReferenceError("elementary sqrt argument must be nonnegative")
            return np.sqrt(trace.arguments[0])


def _validate_elementary_mapping(trace: ElementaryFunctionTrace) -> None:
    if any(type(size) is not int or size <= 0 for size in trace.logical_shape):
        raise CanonicalReferenceError("elementary logical shape must contain positive dimensions")
    indices = trace.logical_flat_indices
    if indices is None:
        if trace.logical_shape != trace.result.shape:
            raise CanonicalReferenceError("unindexed elementary result must have its logical shape")
    elif (
        type(indices) is not np.ndarray
        or indices.dtype != np.dtype(np.uint64)
        or indices.flags.writeable
        or indices.shape != (trace.result.size,)
        or bool(np.any(indices[1:] <= indices[:-1]))
        or int(indices[-1]) >= math.prod(trace.logical_shape)
    ):
        raise CanonicalReferenceError("elementary branch indices must be immutable ordered uint64")


def _validate_elementary(trace: ElementaryFunctionTrace) -> None:
    if type(trace) is not ElementaryFunctionTrace or not trace.site:
        raise CanonicalReferenceError("elementary observation must have an exact type and site")
    arity = 2 if trace.function_family == "division" else 1
    if trace.function_family not in ("division", "exp", "log", "reciprocal", "sqrt"):
        raise CanonicalReferenceError("elementary function family is unknown")
    if type(trace.arguments) is not tuple or len(trace.arguments) != arity:
        raise CanonicalReferenceError("elementary function argument arity is invalid")
    arrays = (*trace.arguments, trace.result)
    if any(
        type(value) is not np.ndarray
        or value.dtype != np.dtype(np.float64)
        or value.flags.writeable
        or not bool(np.isfinite(value).all())
        for value in arrays
    ):
        raise CanonicalReferenceError("elementary tensors must be immutable finite binary64 arrays")
    try:
        broadcast_shape = np.broadcast_shapes(*(value.shape for value in trace.arguments))
    except ValueError as error:
        raise CanonicalReferenceError("elementary arguments cannot broadcast") from error
    if broadcast_shape != trace.result.shape or trace.result.size == 0:
        raise CanonicalReferenceError("elementary arguments and result shape are inconsistent")
    expected = _expected_elementary_result(trace)
    if not np.array_equal(
        np.asarray(expected, dtype=np.float64).view(np.uint64),
        trace.result.view(np.uint64),
    ):
        raise CanonicalReferenceError("elementary result does not match its canonical arguments")
    _validate_elementary_mapping(trace)


def _validate_analytic_dependencies(
    trace: NumericTrace,
    inventory: _TraceInventory,
    routes: dict[str, ElementaryFunctionTrace],
) -> None:
    stores, reductions, _fixed_routes, store_dependencies = inventory
    elementary_sites = frozenset(routes)
    observed_store_dependencies: set[tuple[str, str]] = set()
    route_sources: set[str] = set()
    reduction_sources: set[str] = set()
    seen_dependencies: set[tuple[str, str]] = set()
    for dependency in trace.analytic_dependencies:
        key = (dependency.source_comparison_id, dependency.target_comparison_id)
        if key in seen_dependencies:
            raise CanonicalReferenceError("analytic dependency trace contains a duplicate")
        seen_dependencies.add(key)
        if (
            not dependency.source_comparison_id
            or not dependency.target_comparison_id
            or not dependency.physical_reason_id
            or not math.isfinite(dependency.amplification_factor)
            or dependency.amplification_factor < 0.0
            or dependency.target_comparison_id not in stores
        ):
            raise CanonicalReferenceError("analytic dependency is unresolved or invalid")
        if dependency.source_comparison_id in elementary_sites:
            route_sources.add(dependency.source_comparison_id)
        elif (
            dependency.source_comparison_id in reductions
            and dependency.source_comparison_id not in stores
        ):
            reduction_sources.add(dependency.source_comparison_id)
        elif dependency.source_comparison_id in stores:
            observed_store_dependencies.add(key)
        else:
            raise CanonicalReferenceError("analytic dependency source is unresolved")
    internal_reductions = set(reductions) - set(stores)
    if (
        observed_store_dependencies != store_dependencies
        or route_sources != elementary_sites
        or reduction_sources != internal_reductions
    ):
        raise CanonicalReferenceError("analytic dependency trace is incomplete or unknown")


def validate_graph_numeric_trace(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    phase: TolerancePhase,
    numeric_mode: NumericMode,
    trace: NumericTrace,
) -> None:
    """Refuse a duplicate, incomplete, unknown, unresolved, or malformed phase trace."""

    checked_mode = require_numeric_mode(numeric_mode)
    if type(trace) is not NumericTrace:
        raise CanonicalReferenceError("trace must be an exact NumericTrace")
    inventory = graph_trace_inventory(configuration, workload_configuration, phase)
    stores, reductions, fixed_routes, _store_dependencies = inventory
    observed_store_sites = tuple(item.site for item in trace.stores)
    if observed_store_sites != stores or len(set(observed_store_sites)) != len(stores):
        raise CanonicalReferenceError(
            "graph store trace is incomplete, duplicate, unknown, or unordered"
        )
    for item in trace.stores:
        fp32_store = item.site == "loss" or item.site.endswith(
            (".weight_gradient", ".scale_gradient", ".bias_gradient")
        )
        expected_mode = "fp32" if fp32_store else checked_mode
        if item.numeric_mode != expected_mode:
            raise CanonicalReferenceError("graph store trace has the wrong numeric mode")
        if (
            type(item.pre_round) is not np.ndarray
            or type(item.stored) is not np.ndarray
            or item.pre_round.dtype != np.dtype(np.float64)
            or item.stored.dtype != np.dtype(np.float32)
            or item.pre_round.shape != item.stored.shape
            or item.pre_round.size == 0
            or item.pre_round.flags.writeable
            or item.stored.flags.writeable
            or not bool(np.isfinite(item.pre_round).all())
            or not bool(np.isfinite(item.stored).all())
        ):
            raise CanonicalReferenceError(
                "graph store tensors must be immutable, finite, and aligned"
            )
    observed_reductions = {item.site: item.operation_family for item in trace.reductions}
    if observed_reductions != reductions or len(trace.reductions) != len(reductions):
        raise CanonicalReferenceError("graph reduction trace is incomplete, duplicate, or unknown")
    routes = {route.site: route for route in trace.elementary_functions}
    if len(routes) != len(trace.elementary_functions):
        raise CanonicalReferenceError("elementary route trace contains a duplicate")
    for route in trace.elementary_functions:
        _validate_elementary(route)
    missing_fixed = set(fixed_routes) - routes.keys()
    unknown = set(routes) - set(fixed_routes)
    sigmoid_routes = {site for site in unknown if ".sigmoid_gate." in site}
    if missing_fixed or unknown != sigmoid_routes:
        raise CanonicalReferenceError("elementary route trace is incomplete or unknown")
    _validate_sigmoid_groups(configuration, routes)
    _validate_analytic_dependencies(trace, inventory, routes)


def _validate_sigmoid_groups(
    configuration: ModelConfiguration, routes: dict[str, ElementaryFunctionTrace]
) -> None:
    for number in range(configuration.block_count):
        base = f"{block_prefix(number)}.sigmoid_gate"
        branch_indices: list[np.ndarray[tuple[int], np.dtype[np.uint64]]] = []
        logical_shape: tuple[int, ...] | None = None
        for branch, final_suffix in (("nonnegative", "reciprocal"), ("negative", "divide")):
            exp = routes.get(f"{base}.{branch}.exp")
            final = routes.get(f"{base}.{branch}.{final_suffix}")
            if (exp is None) != (final is None):
                raise CanonicalReferenceError("sigmoid branch route pair is incomplete")
            if exp is None or final is None:
                continue
            exp_indices = exp.logical_flat_indices
            final_indices = final.logical_flat_indices
            if exp_indices is None or final_indices is None:
                raise CanonicalReferenceError("sigmoid branch routes need logical index mappings")
            if exp.logical_shape != final.logical_shape or not np.array_equal(
                exp_indices, final_indices
            ):
                raise CanonicalReferenceError("sigmoid branch route mappings disagree")
            logical_shape = exp.logical_shape if logical_shape is None else logical_shape
            if exp.logical_shape != logical_shape:
                raise CanonicalReferenceError("sigmoid branches have inconsistent logical shapes")
            branch_indices.append(exp_indices)
        if not branch_indices or logical_shape is None:
            raise CanonicalReferenceError("sigmoid has no executed branch route")
        combined = np.sort(np.concatenate(branch_indices))
        if not np.array_equal(combined, np.arange(math.prod(logical_shape), dtype=np.uint64)):
            raise CanonicalReferenceError(
                "sigmoid branch routes do not partition the logical tensor"
            )


__all__ = [
    "TolerancePhase",
    "graph_trace_inventory",
    "validate_graph_numeric_trace",
]
