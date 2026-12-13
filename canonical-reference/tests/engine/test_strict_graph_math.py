"""Focused checks for the strict binary64 graph witness."""

import math
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

import kamerton_canonical.data_type.binary32 as strict_math_module
import kamerton_canonical.diagnostics.norm2 as norm2_module
import kamerton_canonical.diagnostics.tolerance as tolerance_module
import kamerton_canonical.diagnostics.tolerance_trace as trace_validation
import kamerton_canonical.runner.tolerance_evidence.graph_math as witness_module
import kamerton_canonical.runner.tolerance_evidence.graph_tolerance_routes as route_module
from kamerton_canonical.configuration import ModelConfiguration, WorkloadConfiguration
from kamerton_canonical.data_type import (
    Float64Tensor,
    immutable_float64_tensor,
    immutable_float_tensor,
)
from kamerton_canonical.diagnostics.elementary_envelope import ElementaryFunctionFamily
from kamerton_canonical.engine import ParameterSpec
from kamerton_canonical.engine.initialization_scale import effective_scale
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels import graph_elementary, graph_losses, operators
from kamerton_canonical.kernels.numeric_trace import (
    AnalyticDependencyTrace,
    ElementaryFunctionTrace,
    ReductionTrace,
)
from kamerton_canonical.runner.tolerance_evidence.graph_math import (
    correctly_rounded_binary64_trace,
    correctly_rounded_graph_trace,
)

_BINARY32_TWO_BITS = 0x4000_0000


def _f64(value: object) -> Float64Tensor:
    return immutable_float64_tensor(np.asarray(value, dtype=np.float64))


def _indices(values: list[int]) -> np.ndarray[tuple[int], np.dtype[np.uint64]]:
    result = np.asarray(values, dtype=np.uint64)
    result.flags.writeable = False
    return result


def _validation_trace() -> ElementaryFunctionTrace:
    return ElementaryFunctionTrace("edge.sqrt", "sqrt", (_f64([4.0]),), _f64([2.0]), (1,), None)


def _domain_trace(
    family: ElementaryFunctionFamily, arguments: tuple[Float64Tensor, ...]
) -> ElementaryFunctionTrace:
    return ElementaryFunctionTrace("edge.domain", family, arguments, _f64([0.0]), (1,), None)


def _invalid_sigmoid(case: str) -> object:
    base = "blocks.00000000.sigmoid_gate"
    positive_exp = ElementaryFunctionTrace(
        f"{base}.nonnegative.exp", "exp", (_f64([0.0]),), _f64([1.0]), (2,), _indices([0])
    )
    positive_final = ElementaryFunctionTrace(
        f"{base}.nonnegative.reciprocal",
        "reciprocal",
        (_f64([2.0]),),
        _f64([0.5]),
        (2,),
        _indices([0]),
    )
    routes = {positive_exp.site: positive_exp, positive_final.site: positive_final}
    if case == "pair":
        routes.pop(positive_final.site)
    elif case == "indices":
        routes[positive_exp.site] = replace(positive_exp, logical_flat_indices=None)
    elif case == "mapping":
        routes[positive_final.site] = replace(positive_final, logical_flat_indices=_indices([1]))
    elif case == "shape":
        negative_exp = replace(
            positive_exp,
            site=f"{base}.negative.exp",
            logical_shape=(1, 2),
        )
        negative_final = replace(
            positive_final,
            site=f"{base}.negative.divide",
            logical_shape=(1, 2),
        )
        routes.update({negative_exp.site: negative_exp, negative_final.site: negative_final})
    elif case == "none":
        routes = {}
    configuration = cast(ModelConfiguration, SimpleNamespace(block_count=1))
    trace_validation._validate_sigmoid_groups(configuration, routes)
    return None


def _trace(
    family: ElementaryFunctionFamily, arguments: tuple[list[float], ...]
) -> ElementaryFunctionTrace:
    arrays = tuple(
        immutable_float64_tensor(np.asarray(item, dtype=np.float64)) for item in arguments
    )
    return ElementaryFunctionTrace(
        "test.route",
        family,
        arrays,
        immutable_float64_tensor(np.zeros(len(arguments[0]), dtype=np.float64)),
        (len(arguments[0]),),
        None,
    )


@pytest.mark.parametrize(
    ("family", "arguments", "expected"),
    (
        pytest.param("division", ([1.0, -3.0], [10.0, 2.0]), [0.1, -1.5], id="division"),
        pytest.param("exp", ([0.0, 1.0],), [1.0, float.fromhex("0x1.5bf0a8b145769p+1")], id="exp"),
        pytest.param("log", ([1.0, 2.0],), [0.0, float.fromhex("0x1.62e42fefa39efp-1")], id="log"),
        pytest.param("reciprocal", ([10.0, 4.0],), [0.1, 0.25], id="reciprocal"),
        pytest.param(
            "sqrt", ([2.0, 4.0],), [float.fromhex("0x1.6a09e667f3bcdp+0"), 2.0], id="sqrt"
        ),
    ),
)
def test_should_return_correctly_rounded_binary64_when_every_graph_family_is_evaluated(
    family: ElementaryFunctionFamily,
    arguments: tuple[list[float], ...],
    expected: list[float],
) -> None:
    # Given: one elementary trace and its exact correctly-rounded binary64 values
    trace = _trace(family, arguments)

    # When: the strict graph witness evaluates the trace
    result = correctly_rounded_binary64_trace(trace)

    # Then: every result bit and the immutable storage contract agree
    np.testing.assert_array_equal(result.view(np.uint64), np.asarray(expected).view(np.uint64))
    assert not result.flags.writeable


def test_should_return_direct_binary32_witness_when_binary64_is_also_requested() -> None:
    # Given: one square-root trace with exact binary32 and binary64 expectations
    trace = _trace("sqrt", ([2.0, 4.0],))
    expected64 = np.asarray([float.fromhex("0x1.6a09e667f3bcdp+0"), 2.0])
    expected32 = np.asarray([0x3FB5_04F3, 0x4000_0000], dtype=np.uint32).view(np.float32)

    # When: both direct precision witnesses are requested
    binary64, binary32 = correctly_rounded_graph_trace(trace)

    # Then: both values retain their required exact representations
    np.testing.assert_array_equal(binary64.view(np.uint64), expected64.view(np.uint64))
    np.testing.assert_array_equal(binary32, expected32.astype(np.float64))
    assert not binary32.flags.writeable


def test_should_refuse_when_precision_witnesses_disagree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: two precision evaluations that disagree by one binary64 quantum
    trace = _trace("sqrt", ([2.0],))
    first = np.asarray([0x3FF6_A09E_667F_3BCD], dtype=np.uint64)
    second = np.asarray([0x3FF6_A09E_667F_3BCC], dtype=np.uint64)
    binary32 = np.asarray([0x3FB5_04F3], dtype=np.uint32)
    calls = iter(((first, binary32), (second, binary32)))
    monkeypatch.setattr(witness_module, "_evaluate", lambda *_args: next(calls))

    # When: the strict witness repeats its precision evaluation
    # Then: disagreement refuses the result instead of choosing either value
    with pytest.raises(CanonicalReferenceError, match="precisions disagree"):
        correctly_rounded_binary64_trace(trace)


def test_should_refuse_terminal_guard_when_directed_witness_becomes_nonfinite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: norm and witness seams whose next directed result is infinity
    maximum = float.fromhex("0x1.fffffffffffffp+1023")
    trace = _trace("sqrt", ([4.0],))

    # When: each seam is forced through its terminal nonfinite guard
    with monkeypatch.context() as patcher:
        patcher.setattr(norm2_module, "_square_covers", lambda _candidate, _exact: False)
        with pytest.raises(CanonicalReferenceError):
            norm2_module.upper_bound_norm2(immutable_float64_tensor(np.asarray([maximum])), "edge")
    with monkeypatch.context() as patcher:
        patcher.setattr(math, "hypot", lambda *_values: math.inf)
        with pytest.raises(CanonicalReferenceError):
            norm2_module.upper_bound_norm2(_f64([1.0]), "edge")
    with monkeypatch.context() as patcher:
        patcher.setattr(
            norm2_module,
            "_norm_ratio_covers",
            lambda _candidate, _numerator, _denominator: False,
        )
        patcher.setattr(math, "nextafter", lambda _left, _right: math.inf)
        with pytest.raises(CanonicalReferenceError):
            norm2_module.upper_bound_norm2_ratio(
                immutable_float64_tensor(np.asarray([1.0])),
                immutable_float64_tensor(np.asarray([1.0])),
                "edge",
            )
    with pytest.raises(CanonicalReferenceError):
        norm2_module.upper_bound_norm2_ratio(
            _f64([maximum]), _f64([math.nextafter(0.0, math.inf)]), "edge"
        )
    with monkeypatch.context() as patcher:
        patcher.setattr(
            witness_module,
            "_evaluate",
            lambda _trace, _precision: (
                np.asarray([0x7FF0_0000_0000_0000], dtype=np.uint64),
                np.asarray([0x7F80_0000], dtype=np.uint32),
            ),
        )
        with pytest.raises(CanonicalReferenceError):
            correctly_rounded_graph_trace(trace)
    with monkeypatch.context() as patcher, np.errstate(over="ignore"):
        patcher.setattr(tolerance_module, "upper_bound_product", lambda *_arguments: 2.0)
        with pytest.raises(CanonicalReferenceError):
            tolerance_module._absolute_accumulation_bounds(_f64([maximum]), 1.0, 1, 1)
    reduction = ReductionTrace("edge", "sum", _f64([1.0]), _f64([1.0]), 1)
    with monkeypatch.context() as patcher:
        patcher.setattr(
            tolerance_module,
            "_relative_accumulation_bounds",
            lambda *_arguments: (math.inf, math.inf, math.inf),
        )
        with pytest.raises(CanonicalReferenceError):
            tolerance_module.derive_reduction_tolerance(reduction)

    # Then: no terminal path emits an infinite tolerance witness
    assert math.isfinite(maximum)


def test_should_return_exact_bits_when_rare_rounding_paths_are_selected() -> None:
    # Given: negative scales, negative denominators, overflow, and direct square-root inputs
    overflow_midpoint = (1 << 1024) - (1 << 970)

    # When: strict binary32 and binary64 helpers round those exact ratios
    shifted = strict_math_module.round_scaled_ratio_to_even(1, 3, -1)
    negative = strict_math_module.round_ratio_to_ieee_bits(
        1, -1, strict_math_module.BINARY64_FORMAT
    )
    overflow = strict_math_module.round_ratio_to_ieee_bits(
        1 << 2048, 1, strict_math_module.BINARY64_FORMAT
    )
    carried = strict_math_module.round_ratio_to_ieee_bits(
        overflow_midpoint, 1, strict_math_module.BINARY64_FORMAT
    )
    square_root = strict_math_module._evaluate_bits("square_root", (0x4080_0000,), 256)
    logarithm = strict_math_module._evaluate_bits("log", (0x3F80_0000,), 256)
    traced_root = trace_validation._expected_elementary_result(_validation_trace())

    # Then: shifts, signs, overflow carries, and the square-root route stay exact
    assert shifted == 0
    assert negative & (1 << 63)
    assert math.isinf(witness_module._float_from_bits(overflow))
    assert math.isinf(witness_module._float_from_bits(carried))
    assert square_root == _BINARY32_TWO_BITS
    assert logarithm == 0
    np.testing.assert_array_equal(traced_root, _f64([2.0]))


def test_should_refuse_when_graph_witness_or_scale_role_is_unsupported() -> None:
    # Given: one infinite graph operand and one nonrandom parameter role
    context = strict_math_module.context(64)
    configuration = cast(ModelConfiguration, SimpleNamespace())
    spec = cast(
        ParameterSpec,
        SimpleNamespace(role="final_normalization_scale", name="scale"),
    )

    # When: strict witness and initialization-scale boundaries receive them
    # Then: both unsupported inputs are refused explicitly
    with pytest.raises(CanonicalReferenceError, match="inputs must be finite"):
        witness_module._mpf_from_float(context, math.inf)
    with pytest.raises(CanonicalReferenceError, match="nonempty exact trace"):
        correctly_rounded_graph_trace(cast(ElementaryFunctionTrace, object()))
    with pytest.raises(ValueError, match="has no random-matrix scale"):
        effective_scale(configuration, spec)
    with pytest.raises(AssertionError):
        graph_losses.loss_gradient(
            cast(ModelConfiguration, SimpleNamespace()),
            cast(
                WorkloadConfiguration,
                SimpleNamespace(batch_size=1, loss_identity="foreign"),
            ),
            immutable_float_tensor(np.asarray([[0.0]], dtype=np.float32)),
            np.asarray([0], dtype=np.uint32),
            operators.NumericContext("fp32", None),
        )


def test_should_execute_optional_source_paths_when_sources_are_absent() -> None:
    # Given: finite tensors and recording contexts with no declared analytic source
    values = immutable_float_tensor(np.asarray([[0.25, -0.5]], dtype=np.float32))
    weight = immutable_float_tensor(np.asarray([[0.5, 0.25]], dtype=np.float32))
    gradient = immutable_float_tensor(np.asarray([[1.0]], dtype=np.float32))
    recorder = operators.NumericTraceRecorder()
    context = operators.NumericContext("fp32", recorder)

    # When: optional-source graph and operator paths execute
    summed = operators.add_activations(
        values, values, context, operators.AddTraceRoute("edge.add", "edge_add", None)
    )
    projected = operators.matrix_multiplication(values, weight, context, "edge.matrix")
    operators.matrix_backward(
        values, weight, gradient, context, operators.LinearTraceRoute("edge.linear")
    )
    operators.dense_backward(
        values, weight, gradient, context, operators.LinearTraceRoute("edge.dense")
    )
    normalized, cache = graph_elementary.rms_norm(
        values,
        immutable_float_tensor(np.ones((2,), dtype=np.float32)),
        1.0e-6,
        context=context,
        route=operators.RmsTraceRoute("edge.rms"),
    )
    assert cache is not None
    graph_elementary.rms_norm_backward(normalized, cache, context, "edge.rms_backward")
    graph_elementary.record_sigmoid_route_dependencies(
        None, "edge.sigmoid", "edge", (_f64([0.0]),) * 3
    )

    # Then: results stay finite and no absent source manufactures a dependency
    assert bool(np.isfinite(summed).all())
    assert bool(np.isfinite(projected).all())


def test_should_refuse_duplicate_route_rows_when_dependency_is_repeated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one elementary occurrence reached twice by the same analytic dependency
    route = _validation_trace()
    dependency = AnalyticDependencyTrace(route.site, "target", 1.0, "edge")
    dependencies = (dependency, dependency)

    # When: route-row derivation sees duplicate generation and then candidate identities
    with pytest.raises(CanonicalReferenceError, match="contribution IDs must be unique"):
        route_module.derive_graph_route_rows(
            "canonical_forward_v1", {route.site: route}, dependencies
        )
    original = route_module._generation_contribution
    identities = iter(("generation.one", "generation.two"))
    with monkeypatch.context() as patcher:
        patcher.setattr(
            route_module,
            "_generation_contribution",
            lambda *arguments: replace(original(*arguments), contribution_id=next(identities)),
        )
        # Then: candidate identity duplication is independently refused
        with pytest.raises(CanonicalReferenceError, match="requirement IDs must be unique"):
            route_module.derive_graph_route_rows(
                "canonical_forward_v1", {route.site: route}, dependencies
            )


@pytest.mark.parametrize(
    "action",
    (
        pytest.param(
            lambda: trace_validation._expected_elementary_result(
                _domain_trace("division", (_f64([1.0]), _f64([0.0])))
            ),
            id="division_domain",
        ),
        pytest.param(
            lambda: trace_validation._expected_elementary_result(
                _domain_trace("log", (_f64([0.0]),))
            ),
            id="log_domain",
        ),
        pytest.param(
            lambda: trace_validation._expected_elementary_result(
                _domain_trace("reciprocal", (_f64([0.0]),))
            ),
            id="reciprocal_domain",
        ),
        pytest.param(
            lambda: trace_validation._expected_elementary_result(
                _domain_trace("sqrt", (_f64([-1.0]),))
            ),
            id="sqrt_domain",
        ),
        pytest.param(
            lambda: trace_validation._validate_elementary_mapping(
                replace(_validation_trace(), logical_shape=(0,))
            ),
            id="logical_shape",
        ),
        pytest.param(
            lambda: trace_validation._validate_elementary_mapping(
                replace(
                    _validation_trace(),
                    logical_flat_indices=np.asarray([0], dtype=np.uint64),
                )
            ),
            id="logical_indices",
        ),
        pytest.param(
            lambda: trace_validation._validate_elementary(cast(ElementaryFunctionTrace, object())),
            id="elementary_type",
        ),
        pytest.param(
            lambda: trace_validation._validate_elementary(
                replace(
                    _validation_trace(),
                    arguments=(np.asarray([4.0], dtype=np.float64),),
                )
            ),
            id="elementary_tensor",
        ),
        pytest.param(
            lambda: trace_validation._validate_elementary(
                ElementaryFunctionTrace(
                    "edge.broadcast",
                    "division",
                    (_f64([1.0, 2.0]), _f64([1.0, 2.0, 3.0])),
                    _f64([1.0, 2.0]),
                    (2,),
                    None,
                )
            ),
            id="elementary_broadcast",
        ),
        pytest.param(
            lambda: trace_validation._validate_elementary(
                replace(_validation_trace(), result=_f64([2.0, 2.0]))
            ),
            id="elementary_shape",
        ),
        pytest.param(lambda: _invalid_sigmoid("pair"), id="sigmoid_pair"),
        pytest.param(lambda: _invalid_sigmoid("indices"), id="sigmoid_indices"),
        pytest.param(lambda: _invalid_sigmoid("mapping"), id="sigmoid_mapping"),
        pytest.param(lambda: _invalid_sigmoid("shape"), id="sigmoid_shape"),
        pytest.param(lambda: _invalid_sigmoid("none"), id="sigmoid_none"),
        pytest.param(lambda: _invalid_sigmoid("partition"), id="sigmoid_partition"),
    ),
)
def test_should_refuse_trace_edge_when_elementary_evidence_is_malformed(
    action: Callable[[], object],
) -> None:
    # Given: one malformed elementary domain, mapping, tensor, or sigmoid group
    # When: the graph trace validator consumes that isolated evidence
    # Then: malformed elementary evidence is refused before tolerance derivation
    with pytest.raises(CanonicalReferenceError):
        action()
