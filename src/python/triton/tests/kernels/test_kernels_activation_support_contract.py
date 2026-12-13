"""Given/When/Then host-boundary tests for the shared SiLU and SwiGLU support module."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.kernels import KernelErrorCode, silu_forward, swiglu_forward
from kamerton_triton.kernels import _launch_support as launch
from tests.kernels.activation.activation_test_support import (
    capture_kernel_error,
    install_fake_route,
    scope,
)
from tests.kernels.foundation_kernel_losses_boundary_test_support import (
    raise_on_call,
    record_publications,
)
from tests.kernels.kernel_view_test_support import view


class WhenActivationOperandsHaveTheWrongPythonType:
    def should_refuse_a_scope_that_is_not_an_exact_execution_scope(self) -> None:
        # Given: one valid SiLU operand and batch text standing in for the execution scope
        gate_projection = view([1.0, -1.0])

        # When: SiLU forward authenticates its scope before any operand
        with pytest.raises(TypeError) as raised:
            silu_forward(
                gate_projection,
                "activation_batch",  # type: ignore[arg-type]  # negative control: text is not a scope
            )

        # Then: the refusal names the exact scope contract
        assert str(raised.value) == "scope must be an exact KernelExecutionScope"

    @pytest.mark.parametrize(
        ("operation", "message"),
        (
            pytest.param(
                lambda: silu_forward(
                    torch.ones(2),  # type: ignore[arg-type]  # negative control: raw tensor
                    scope(),
                ),
                "gate_projection must be an exact admitted TensorView",
                id="silu-gate-projection",
            ),
            pytest.param(
                lambda: swiglu_forward(
                    torch.ones(1, 2),  # type: ignore[arg-type]  # negative control: raw tensor
                    view([[1.0, 2.0]]),
                    scope(),
                ),
                "up_projection must be an exact admitted TensorView",
                id="swiglu-up-projection",
            ),
            pytest.param(
                lambda: swiglu_forward(
                    view([[1.0, 2.0]]),
                    torch.ones(1, 2),  # type: ignore[arg-type]  # negative control: raw tensor
                    scope(),
                ),
                "gate_projection must be an exact admitted TensorView",
                id="swiglu-gate-projection",
            ),
        ),
    )
    def should_refuse_an_operand_that_is_not_an_admitted_view(
        self,
        operation: Callable[[], object],
        message: str,
    ) -> None:
        # Given: an activation call whose named operand is a raw framework tensor
        # When: the operand is authenticated before any descriptor field is read
        with pytest.raises(TypeError) as raised:
            operation()

        # Then: the refusal names the exact operand role
        assert str(raised.value) == message


class WhenActivationLaunchAllocationFails:
    @pytest.mark.parametrize(
        "allocation_error",
        (
            pytest.param(MemoryError("synthetic output exhaustion"), id="memory-exhausted"),
            pytest.param(RuntimeError("synthetic allocator failure"), id="allocator-failure"),
        ),
    )
    def should_refuse_before_launch_when_the_output_cannot_be_allocated(
        self,
        monkeypatch: pytest.MonkeyPatch,
        allocation_error: Exception,
    ) -> None:
        # Given: an executable fake route whose fresh output allocation fails
        module = install_fake_route(monkeypatch)
        monkeypatch.setattr(torch_backend, "allocate_tensor", raise_on_call(allocation_error))
        published = record_publications(monkeypatch)

        # When: SiLU forward allocates its private launch tensors
        error = capture_kernel_error(lambda: silu_forward(view([1.0, -1.0]), scope()))

        # Then: the typed allocation refusal precedes every launch and publication
        assert error.code is KernelErrorCode.OUTPUT_ALLOCATION_FAILED
        assert error.__cause__ is allocation_error
        assert module._silu_forward_kernel.grids == []
        assert published == []

    def should_refuse_before_launch_when_the_strict_flag_cannot_be_allocated(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an executable fake route whose strict status-flag allocation fails
        module = install_fake_route(monkeypatch)
        flag_error = RuntimeError("synthetic flag allocation failure")
        monkeypatch.setattr(torch_backend, "allocate_control_flag", raise_on_call(flag_error))

        # When: SwiGLU forward selects its standalone strict status flag
        error = capture_kernel_error(
            lambda: swiglu_forward(view([[1.0, 2.0]]), view([[0.5, -0.5]]), scope())
        )

        # Then: the typed allocation refusal passes through unchanged and nothing launches
        assert error.code is KernelErrorCode.OUTPUT_ALLOCATION_FAILED
        assert error.__cause__ is flag_error
        assert module._clear_flag_kernel.grids == []
        assert module._swiglu_forward_kernel.grids == []


class WhenActivationOutputsAliasStorage:
    def should_refuse_an_output_that_reuses_an_input_allocation(self) -> None:
        # Given: one admitted view offered as both a borrowed input and a fresh output
        borrowed = view([[1.0, 2.0]])

        # When: the publication guard compares storage identities
        error = capture_kernel_error(
            lambda: launch.require_fresh_outputs((borrowed,), (borrowed,), "SiLU")
        )

        # Then: input aliasing is refused with the operator-owned identity
        assert error.code is KernelErrorCode.OUTPUT_ALIASING
        assert str(error) == "ordinary SiLU outputs must be fresh and mutually nonaliasing"

    def should_refuse_two_outputs_that_share_one_allocation(self) -> None:
        # Given: a distinct borrowed input and one repeated purported output
        borrowed = view([[1.0, 2.0]])
        repeated = view([[3.0, 4.0]])

        # When: the two-output SwiGLU backward guard compares storage identities
        error = capture_kernel_error(
            lambda: launch.require_fresh_outputs(
                (borrowed,),
                (repeated, repeated),
                "SwiGLU backward",
            )
        )

        # Then: mutual output aliasing is refused even without input aliasing
        assert error.code is KernelErrorCode.OUTPUT_ALIASING
