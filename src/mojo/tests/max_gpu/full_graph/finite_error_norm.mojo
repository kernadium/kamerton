"""One finite Float64 error-accumulation step for independent test diagnostics.

Typed storage decoding, shape rules, concrete floors and failure identities stay
with each caller. This helper is not a production oracle or TOL qualification.
"""

from std.math import isfinite


def _accumulate_finite_squared_error[
    comparison_dtype: DType
](
    accumulated: Float64,
    observed: Scalar[comparison_dtype],
    reference: Scalar[comparison_dtype],
    nonfinite_refusal: String,
) raises -> Float64:
    # Match each caller's original finite check before its Float64 promotion.
    if not isfinite(observed) or not isfinite(reference):
        raise Error(nonfinite_refusal)
    var difference = Float64(observed) - Float64(reference)
    # Preserve one subtraction, one product and one left-to-right accumulator
    # addition per coordinate; do not regroup, widen, or reduce in another order.
    return accumulated + difference * difference
