"""Branch-stable sigmoid and its same-call analytic dependency trace."""

import numpy as np

from ..data_type import Float64Tensor, FloatTensor
from .numeric_trace import ElementaryFunctionFamily, ElementaryFunctionTrace, NumericTraceRecorder


def sigmoid(
    values: FloatTensor,
    recorder: NumericTraceRecorder | None = None,
    site: str = "sigmoid",
) -> Float64Tensor:
    """Return branch-stable binary64 sigmoid intermediates for the SiLU operation."""

    values_f64 = values.astype(np.float64)
    result = np.empty_like(values_f64)
    nonnegative = values_f64 >= 0.0
    positive_argument = -values_f64[nonnegative]
    positive_exponential = np.exp(positive_argument)
    positive_denominator = 1.0 + positive_exponential
    positive_result = 1.0 / positive_denominator
    result[nonnegative] = positive_result
    negative_argument = values_f64[~nonnegative]
    negative_exponential = np.exp(negative_argument)
    negative_denominator = 1.0 + negative_exponential
    negative_result = negative_exponential / negative_denominator
    result[~nonnegative] = negative_result
    if recorder is not None:
        positive_indices = np.flatnonzero(nonnegative.reshape(-1)).astype(np.uint64)
        negative_indices = np.flatnonzero((~nonnegative).reshape(-1)).astype(np.uint64)
        branch_rows = (
            (
                "nonnegative",
                positive_argument,
                positive_exponential,
                positive_denominator,
                positive_result,
                positive_indices,
            ),
            (
                "negative",
                negative_argument,
                negative_exponential,
                negative_denominator,
                negative_result,
                negative_indices,
            ),
        )
        for branch, argument, exponential, denominator, branch_result, indices in branch_rows:
            if not branch_result.size:
                continue
            recorder.record_elementary_function(
                ElementaryFunctionTrace(
                    f"{site}.{branch}.exp",
                    "exp",
                    (argument,),
                    exponential,
                    values_f64.shape,
                    indices,
                )
            )
            operation: ElementaryFunctionFamily = (
                "reciprocal" if branch == "nonnegative" else "division"
            )
            arguments = (denominator,) if branch == "nonnegative" else (exponential, denominator)
            suffix = "reciprocal" if branch == "nonnegative" else "divide"
            recorder.record_elementary_function(
                ElementaryFunctionTrace(
                    f"{site}.{branch}.{suffix}",
                    operation,
                    arguments,
                    branch_result,
                    values_f64.shape,
                    indices,
                )
            )
    return result


def record_sigmoid_route_dependencies(
    recorder: NumericTraceRecorder | None,
    route_base: str,
    target_site: str,
    route_values: tuple[Float64Tensor, Float64Tensor, Float64Tensor],
) -> None:
    """Record analytic propagation from executed sigmoid branches to one graph store."""

    if recorder is None:
        return
    values, sigmoid_values, result_sensitivity = route_values
    nonnegative = values >= 0.0
    for branch, mask, exp_sensitivity in (
        ("nonnegative", nonnegative, sigmoid_values * sigmoid_values),
        ("negative", ~nonnegative, (1.0 - sigmoid_values) * (1.0 - sigmoid_values)),
    ):
        if not bool(np.any(mask)):
            continue
        final_route = "reciprocal" if branch == "nonnegative" else "divide"
        recorder.record_analytic_dependency(
            f"{route_base}.{branch}.{final_route}",
            target_site,
            float(np.max(np.abs(result_sensitivity[mask]))),
            "elementary_route_propagation",
        )
        recorder.record_analytic_dependency(
            f"{route_base}.{branch}.exp",
            target_site,
            float(np.max(np.abs(result_sensitivity[mask] * exp_sensitivity[mask]))),
            "elementary_route_propagation",
        )
