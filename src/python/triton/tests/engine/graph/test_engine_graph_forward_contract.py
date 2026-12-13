"""Given/When/Then contracts for complete engine.forward publication on the CPU kernel boundary.

Only the kernel device-module loaders and the executable-device predicate are replaced (see
tests/engine/graph/engine_graph_test_support.py); forward composition, compute-parameter binding,
leaf caches, the nonfinite phase and activation-cache publication all run as production code.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import AdmittedConfiguration, NumericDataType
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import (
    ForwardResult,
    GraphForwardError,
    GraphForwardErrorCode,
    forward,
)
from kamerton_triton.engine._execution_route import compute_element_dtype
from kamerton_triton.kernels import KernelError, KernelErrorCode
from tests.engine.graph.engine_graph_test_support import (
    BATCH,
    GENERATION,
    PROJECTION_RECEIPT,
    RECEIPT_VALUE,
    admit,
    graph_input,
    graph_parameters,
    host_values,
    install_graph_boundary,
    matrix_result_shapes,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.kernels.matrix_multiplication.matrix_multiplication_test_support import (
    FakeMatrixMultiplicationModule,
)

type InputBuilder = Callable[[AdmittedConfiguration, pytest.MonkeyPatch], object]


def _foreign_input(
    _configuration: AdmittedConfiguration, _monkeypatch: pytest.MonkeyPatch
) -> object:
    return object()


def _resized_input(
    configuration: AdmittedConfiguration, _monkeypatch: pytest.MonkeyPatch
) -> object:
    view = graph_input(configuration)
    torch_backend.logical_tensor(view).resize_(7)
    return view


def _wide_input(_configuration: AdmittedConfiguration, _monkeypatch: pytest.MonkeyPatch) -> object:
    return admit(torch.full((2, 4), 0.5, dtype=torch.float32))


def _fp64_input(_configuration: AdmittedConfiguration, _monkeypatch: pytest.MonkeyPatch) -> object:
    return admit(torch.full((2, 3), 0.5, dtype=torch.float64))


def _autograd_input(
    _configuration: AdmittedConfiguration, _monkeypatch: pytest.MonkeyPatch
) -> object:
    tensor = torch.full((2, 3), 0.5, dtype=torch.float32, requires_grad=True)
    return torch_backend.admit_tensor(tensor, NormalizedLayoutTransform.identity(2))


def _hidden_device_input(
    configuration: AdmittedConfiguration, monkeypatch: pytest.MonkeyPatch
) -> object:
    view = graph_input(configuration)
    monkeypatch.setattr(
        torch_backend, "has_executable_gpu_device", lambda candidate: candidate is not view
    )
    return view


def _other_device_input(
    configuration: AdmittedConfiguration, monkeypatch: pytest.MonkeyPatch
) -> object:
    view = graph_input(configuration)
    monkeypatch.setattr(
        torch_backend,
        "same_device",
        lambda left, right: left is not view and right is not view,
    )
    return view


class WhenGraphForwardCompletesOnTheKernelBoundary:
    @pytest.mark.parametrize(
        ("output_bias", "compute_dtype", "head_value"),
        (
            pytest.param(False, NumericDataType.FP32, PROJECTION_RECEIPT, id="fp32-projection"),
            pytest.param(True, NumericDataType.FP32, RECEIPT_VALUE, id="fp32-dense-head"),
            pytest.param(False, NumericDataType.BF16, PROJECTION_RECEIPT, id="bf16-projection"),
            pytest.param(True, NumericDataType.BF16, RECEIPT_VALUE, id="bf16-dense-head"),
        ),
    )
    def should_publish_the_head_output_as_its_cache_output(
        self,
        output_bias: bool,
        compute_dtype: NumericDataType,
        head_value: float,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an authenticated two-block graph, its registry and input on the kernel boundary
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(
            output_bias=output_bias, compute_dtype=compute_dtype
        )
        parameters = graph_parameters(configuration)

        # When: engine.forward executes and publishes one complete result
        result = forward(
            configuration, parameters, graph_input(configuration), batch_identity=BATCH
        )

        # Then: the configured head's fresh store is the output that the cache also retains
        cache = result.activation_cache
        assert result.output is cache.output
        assert result.output.descriptor.shape_dimensions == (2, 2)
        assert result.output.descriptor.element_dtype is compute_element_dtype(configuration)
        assert host_values(result.output) == [head_value] * 4
        assert (cache.batch_identity, cache.parameter_generation_id) == (BATCH, GENERATION)

    def should_chain_every_block_into_the_final_normalization(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an authenticated fp32 two-block graph on the kernel boundary
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        parameters = graph_parameters(configuration)

        # When: engine.forward publishes its activation cache
        cache = forward(
            configuration, parameters, graph_input(configuration), batch_identity=BATCH
        ).activation_cache

        # Then: blocks stay canonical and every residual hand-off is the same fresh view
        first, second = cache.blocks
        assert (first.block_number, second.block_number) == (0, 1)
        assert cache.entries == (first, second, cache.final_normalization)
        assert second.residual_stream is first.next_residual_stream
        assert (
            cache.final_normalization.normalization.residual_stream is second.next_residual_stream
        )
        assert (
            first.normalization_scale
            is parameters["blocks.00000000.normalization_scale"].tensor_view
        )
        assert first.gate_projection is first.swiglu.gate_projection
        assert first.up_projection is first.swiglu.up_projection

    def should_launch_each_operator_in_graph_dependency_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an fp32 two-block graph whose output head is a bias-free projection
        boundary = install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        parameters = graph_parameters(configuration)

        # When: engine.forward executes once
        forward(configuration, parameters, graph_input(configuration), batch_identity=BATCH)

        # Then: one input conversion, eight projections, two SwiGLU and five RMSNorm/residual steps
        block_steps = ["_rms_norm_forward_kernel", "_residual_forward_kernel"]
        assert boundary.structural.launches == [*block_steps, *block_steps, block_steps[0]]
        assert len(boundary.conversion.calls) == 1
        assert matrix_result_shapes(boundary) == [
            (2, 4),
            (2, 5),
            (2, 5),
            (2, 4),
            (2, 5),
            (2, 5),
            (2, 4),
            (2, 2),
        ]
        assert boundary.activation._swiglu_forward_kernel.grids == [(1,), (1,)]

    @pytest.mark.parametrize(
        ("compute_dtype", "retains_masters", "conversions"),
        (
            pytest.param(NumericDataType.FP32, True, 1, id="fp32-borrows-masters"),
            pytest.param(NumericDataType.BF16, False, 12, id="bf16-rounds-in-once"),
        ),
    )
    def should_bind_compute_views_to_the_exact_master_registry(
        self,
        compute_dtype: NumericDataType,
        retains_masters: bool,
        conversions: int,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an authenticated graph in one compute dtype and its fp32 master registry
        boundary = install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(compute_dtype=compute_dtype)
        parameters = graph_parameters(configuration)

        # When: engine.forward materializes its compute parameters
        compute = forward(
            configuration, parameters, graph_input(configuration), batch_identity=BATCH
        ).activation_cache.compute_parameters

        # Then: fp32 borrows each master view; bf16 rounds each master in exactly once
        masters = tuple(entry.tensor_view for entry in parameters)
        assert compute.master is parameters
        identity = [view is master for view, master in zip(compute.views, masters, strict=True)]
        assert identity == [retains_masters] * len(masters)
        assert {view.descriptor.element_dtype for view in compute.views} == {
            compute_element_dtype(configuration)
        }
        assert len(boundary.conversion.calls) == conversions

    def should_keep_the_published_result_and_cache_immutable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one complete published forward result
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        result = forward(
            configuration,
            graph_parameters(configuration),
            graph_input(configuration),
            batch_identity=BATCH,
        )

        # When: a caller tries to rebind the output of the result and of its cache
        refusals: list[str] = []
        for published in (result, result.activation_cache):
            with pytest.raises(AttributeError) as refused:
                published.__setattr__("_output", result.output)
            refusals.append(str(refused.value))

        # Then: both engine-owned values refuse the assignment with their immutability message
        assert refusals == ["ForwardResult is immutable", "ActivationCache is immutable"]


class WhenGraphForwardRefusesBeforePublication:
    @pytest.mark.parametrize(
        ("build", "code"),
        (
            pytest.param(_foreign_input, GraphForwardErrorCode.INVALID_INPUT, id="foreign-object"),
            pytest.param(_resized_input, GraphForwardErrorCode.INVALID_INPUT, id="resized-binding"),
            pytest.param(_wide_input, GraphForwardErrorCode.INVALID_INPUT, id="input-width"),
            pytest.param(_fp64_input, GraphForwardErrorCode.INVALID_INPUT, id="fp64-storage"),
            pytest.param(_autograd_input, GraphForwardErrorCode.INVALID_INPUT, id="autograd"),
            pytest.param(
                _hidden_device_input,
                GraphForwardErrorCode.GPU_DEVICE_UNAVAILABLE,
                id="no-executable-device",
            ),
            pytest.param(
                _other_device_input, GraphForwardErrorCode.DEVICE_MISMATCH, id="other-device"
            ),
        ),
    )
    def should_refuse_the_input_before_any_kernel_launch(
        self,
        build: InputBuilder,
        code: GraphForwardErrorCode,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a valid graph and registry with exactly one defective input
        boundary = install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        parameters = graph_parameters(configuration)
        candidate = build(configuration, monkeypatch)

        # When: engine.forward admits the input
        with pytest.raises(GraphForwardError) as captured:
            forward(configuration, parameters, cast(TensorView, candidate), batch_identity=BATCH)

        # Then: the typed refusal names the input defect and no kernel was launched
        assert captured.value.code is code
        assert boundary.matrix.calls == []
        assert boundary.structural.launches == []

    def should_refuse_a_projection_weight_that_cannot_be_transposed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the projection adapter can no longer borrow the weight's logical transpose
        boundary = install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        parameters = graph_parameters(configuration)

        def refuse_transpose(_view: TensorView) -> TensorView:
            raise RuntimeError("synthetic transpose failure")

        monkeypatch.setattr(torch_backend, "transpose_rank_two", refuse_transpose)

        # When: engine.forward reaches its first projection
        with pytest.raises(GraphForwardError) as captured:
            forward(configuration, parameters, graph_input(configuration), batch_identity=BATCH)

        # Then: the registry refusal is typed and no multiplication was launched
        assert captured.value.code is GraphForwardErrorCode.INVALID_PARAMETER_REGISTRY
        assert boundary.matrix.calls == []

    def should_refuse_a_nonfinite_phase_before_any_cache_exists(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: every multiplication raises the nonfinite status of the phase
        boundary = install_graph_boundary(
            monkeypatch, matrix=FakeMatrixMultiplicationModule(nonfinite=True)
        )
        configuration = admitted_graph_configuration()
        parameters = graph_parameters(configuration)

        # When: engine.forward completes its one strict phase
        with pytest.raises(KernelError) as captured:
            forward(configuration, parameters, graph_input(configuration), batch_identity=BATCH)

        # Then: the phase is read once after the whole graph and nothing is published
        assert captured.value.code is KernelErrorCode.NONFINITE
        assert boundary.structural.launches[-1] == "_rms_norm_forward_kernel"

    def should_refuse_a_cache_candidate_whose_output_left_the_device(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the graph output alone is not observed on an executable device
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        parameters = graph_parameters(configuration)
        monkeypatch.setattr(
            torch_backend,
            "has_executable_gpu_device",
            lambda view: view.descriptor.shape_dimensions != (2, 2),
        )

        # When: engine.forward authenticates its complete activation-cache candidate
        with pytest.raises(GraphForwardError) as captured:
            forward(configuration, parameters, graph_input(configuration), batch_identity=BATCH)

        # Then: publication is refused as a whole with the cache-publication code
        assert captured.value.code is GraphForwardErrorCode.CACHE_PUBLICATION_FAILED


class WhenAForwardResultIsSealedFromForeignValues:
    def should_refuse_values_that_are_not_engine_owned(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one complete cache and a foreign output object
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        cache = forward(
            configuration,
            graph_parameters(configuration),
            graph_input(configuration),
            batch_identity=BATCH,
        ).activation_cache

        # When: the private result factory seals the foreign output with the cache
        with pytest.raises(TypeError) as captured:
            ForwardResult._create(cast(TensorView, object()), cache)

        # Then: only exact engine-owned values can form a result
        assert str(captured.value) == "forward result requires exact engine-owned values"

    def should_refuse_an_output_other_than_the_cache_output(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one complete cache and a different exact view from the same graph
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        cache = forward(
            configuration,
            graph_parameters(configuration),
            graph_input(configuration),
            batch_identity=BATCH,
        ).activation_cache

        # When: the private result factory pairs the cache with its input instead of its output
        with pytest.raises(ValueError, match="differs from its activation cache") as captured:
            ForwardResult._create(cache.input_tensor, cache)

        # Then: the refusal is the output-binding refusal, not a type refusal
        assert type(captured.value) is ValueError
