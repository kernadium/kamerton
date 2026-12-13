"""Backend-free ordered binary32 primitives shared by kernel and optimizer laws."""

from std.math import sqrt


@no_inline
def _add32(left: Float32, right: Float32) -> Float32:
    return left + right


@no_inline
def _subtract32(left: Float32, right: Float32) -> Float32:
    return left - right


@no_inline
def _multiply32(left: Float32, right: Float32) -> Float32:
    return left * right


@no_inline
def _divide32(numerator: Float32, denominator: Float32) -> Float32:
    return numerator / denominator


@no_inline
def _square_root32(value: Float32) -> Float32:
    return sqrt(value)
