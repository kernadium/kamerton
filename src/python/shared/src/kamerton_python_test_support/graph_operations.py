"""Existing structural operator traces; native tests select their own engine and operations."""

from collections.abc import Callable
from types import ModuleType
from typing import Protocol, cast


class _AttributePatch(Protocol):
    def setattr(self, target: object, name: str, value: object) -> None: ...


def trace_operations(
    monkeypatch: _AttributePatch, kernels: ModuleType, operation_names: tuple[str, ...]
) -> list[str]:
    calls: list[str] = []
    for operation_name in operation_names:
        original = cast(Callable[..., object], getattr(kernels, operation_name))

        def traced(
            *arguments: object,
            _operation_name: str = operation_name,
            _original: Callable[..., object] = original,
            **keywords: object,
        ) -> object:
            calls.append(_operation_name)
            return _original(*arguments, **keywords)

        monkeypatch.setattr(kernels, operation_name, traced)
    return calls


def two_block_forward_operations(output_bias: bool) -> tuple[str, ...]:
    block = (
        "rms_norm_forward",
        "matrix_multiplication",
        "matrix_multiplication",
        "swiglu_forward",
        "matrix_multiplication",
        "residual_forward",
    )
    output = "dense_forward" if output_bias else "matrix_multiplication"
    return (
        "dtype_conversion",
        "matrix_multiplication",
        *block,
        *block,
        "rms_norm_forward",
        output,
    )
