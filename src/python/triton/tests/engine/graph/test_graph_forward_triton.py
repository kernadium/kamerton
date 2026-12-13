"""Given/When/Then physical-device proofs for complete Triton graph forward execution."""

from __future__ import annotations

import importlib
from typing import Never, cast

import pytest
import torch
from kamerton_python_test_support.graph_operations import (
    trace_operations,
)
from kamerton_python_test_support.graph_operations import (
    two_block_forward_operations as _expected_operations,
)

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import NumericDataType
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import (
    GraphForwardError,
    GraphForwardErrorCode,
    ParameterRegistry,
    forward,
    initialize,
)
from kamerton_triton.engine.cache.activation_cache import (
    ActivationCache,
    ActivationCacheCandidate,
    claim_activation_cache,
    require_activation_cache,
)
from kamerton_triton.kernels import KernelError, KernelErrorCode, KernelExecutionScope
from kamerton_triton.kernels._nonfinite import NonfinitePhase
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration, graph_input
from tests.engine.graph.graph_tolerance_test_support import graph_output_check
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm

forward_module = importlib.import_module("kamerton_triton.engine.forward")

_GRAPH_OPERATIONS = (
    "dtype_conversion",
    "matrix_multiplication",
    "rms_norm_forward",
    "silu_forward",
    "swiglu_forward",
    "residual_forward",
    "dense_forward",
)


def _trace_graph_operations(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    return trace_operations(monkeypatch, kernels, _GRAPH_OPERATIONS)


def _observe_cache_publication(monkeypatch: pytest.MonkeyPatch) -> list[ActivationCache]:
    publications: list[ActivationCache] = []
    original_create = forward_module.create_activation_cache

    def observe(
        candidate: ActivationCacheCandidate,
        registry: ParameterRegistry,
        parameter_views: tuple[TensorView, ...],
    ) -> ActivationCache:
        cache = cast(ActivationCache, original_create(candidate, registry, parameter_views))
        publications.append(cache)
        return cache

    monkeypatch.setattr(forward_module, "create_activation_cache", observe)
    return publications


class WhenTheCompleteGraphRunsOnGpu:
    def should_refuse_real_nonfinite_input_without_cache_publication_and_allow_retry(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one valid graph, a real infinite GPU input, and an observed publication boundary
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration()
        registry = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        finite_tensor, finite_input = graph_input(torch_backend.logical_tensor(anchor).device)
        nonfinite_tensor = finite_tensor.clone(memory_format=torch.contiguous_format)
        nonfinite_tensor[0, 0] = float("inf")
        nonfinite_input = torch_backend.admit_contiguous_tensor(nonfinite_tensor)
        publications = _observe_cache_publication(monkeypatch)

        # When: actual Triton kernels refuse the nonfinite phase and the finite input is retried
        with pytest.raises(KernelError) as failure:
            forward(configuration, registry, nonfinite_input, batch_identity="batch_real_retry")
        assert publications == []
        retry = forward(configuration, registry, finite_input, batch_identity="batch_real_retry")

        # Then: failure published no cache and the finite retry publishes exactly one valid cache
        assert failure.value.code is KernelErrorCode.NONFINITE
        assert publications == [retry.activation_cache]
        assert retry.activation_cache.output is retry.output

    def should_publish_no_cache_when_the_phase_status_refuses(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one valid graph and an injected first-attempt strict phase refusal
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration()
        registry = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        _, input_view = graph_input(torch_backend.logical_tensor(anchor).device)
        original_complete = forward_module.complete_nonfinite_phase
        completion_count = 0
        publications = _observe_cache_publication(monkeypatch)

        def complete_once(phase: NonfinitePhase, operation: str) -> None:
            nonlocal completion_count
            completion_count += 1
            if completion_count == 1:
                raise KernelError(
                    KernelErrorCode.NONFINITE,
                    "injected intermediate nonfinite status",
                )
            original_complete(phase, operation)

        monkeypatch.setattr(forward_module, "complete_nonfinite_phase", complete_once)

        # When: the phase barrier refuses and the caller retries with the same inputs
        with pytest.raises(KernelError) as failure:
            forward(configuration, registry, input_view, batch_identity="batch_phase_retry")
        assert publications == []
        retry = forward(configuration, registry, input_view, batch_identity="batch_phase_retry")

        # Then: no failed-attempt cache was published and the clean retry publishes exactly once
        assert failure.value.code is KernelErrorCode.NONFINITE
        assert publications == [retry.activation_cache]
        assert retry.activation_cache.output is retry.output

    @pytest.mark.parametrize("output_bias", (False, True), ids=("biasless", "biased"))
    @pytest.mark.parametrize(
        "compute_dtype", (NumericDataType.FP32, NumericDataType.BF16), ids=("fp32", "bf16")
    )
    def should_match_independent_torch_and_publish_exact_cache_structure(
        self,
        output_bias: bool,
        compute_dtype: NumericDataType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: non-square two-block parameters and a transposed gfx1151 input
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration(
            output_bias=output_bias, compute_dtype=compute_dtype
        )
        registry = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        input_tensor, input_view = graph_input(torch_backend.logical_tensor(anchor).device)
        check_output = graph_output_check(compute_dtype, configuration, registry, input_tensor)
        calls = _trace_graph_operations(monkeypatch)

        # When: engine.forward executes every GRAPH-001 operator in dependency order
        result = forward(
            configuration,
            registry,
            input_view,
            batch_identity="batch_0001",
        )

        # Then: the output agrees (BF16 under TOL-001), and operation order, generation binding,
        # and retained records are exact
        check_output(torch_backend.logical_tensor(result.output))
        parameter_round_ins = (
            ("dtype_conversion",) * len(registry) if compute_dtype is NumericDataType.BF16 else ()
        )
        assert tuple(calls) == (*parameter_round_ins, *_expected_operations(output_bias))
        cache = result.activation_cache
        assert cache.output is result.output
        assert cache.parameter_generation_id == registry.parameter_generation_id
        assert cache.batch_identity == "batch_0001"
        assert cache.compute_parameters.master is registry
        assert all(
            view.descriptor.element_dtype is result.output.descriptor.element_dtype
            for view in cache.compute_parameters.views
        )
        assert len(cache.blocks) == configuration.model_configuration.block_count
        assert len(cache.entries) == configuration.model_configuration.block_count + 1
        assert (
            cache.input_tensor.descriptor.storage_identity != input_view.descriptor.storage_identity
        )
        for block_number, block in enumerate(cache.blocks):
            assert block.block_number == block_number
            assert block.up_projection is block.swiglu.up_projection
            assert block.gate_projection is block.swiglu.gate_projection

    def should_bind_cache_to_retained_mutation_epoch_and_one_use_authority(self) -> None:
        # Given: two complete forward caches from the same parameter generation and batch
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration()
        registry = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        _, first_input = graph_input(torch_backend.logical_tensor(anchor).device)
        _, second_input = graph_input(torch_backend.logical_tensor(anchor).device)
        first = forward(configuration, registry, first_input, batch_identity="batch_cache")
        second = forward(configuration, registry, second_input, batch_identity="batch_cache")
        scope = KernelExecutionScope("batch_cache", registry.parameter_generation_id)

        # When: one retained output mutates and a separate valid cache is claimed once
        torch_backend.logical_tensor(first.output).add_(1.0)
        claim_activation_cache(
            second.activation_cache,
            configuration.configuration_sha256,
            scope,
            registry,
        )

        # Then: mutation and second use each invalidate the exact graph authority
        with pytest.raises(KernelError) as mutated:
            require_activation_cache(
                first.activation_cache,
                configuration.configuration_sha256,
                scope,
                registry,
            )
        with pytest.raises(KernelError) as consumed:
            require_activation_cache(
                second.activation_cache,
                configuration.configuration_sha256,
                scope,
                registry,
            )
        assert mutated.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert consumed.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_refuse_rebound_registry_before_the_first_graph_kernel(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a registry whose first live Torch tensor is rebound after publication
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration()
        registry = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        _, input_view = graph_input(torch_backend.logical_tensor(anchor).device)
        parameter = torch_backend.logical_tensor(registry[0].tensor_view)
        replacement = torch.empty_like(parameter)
        parameter.set_(
            replacement.untyped_storage(),
            0,
            replacement.size(),
            replacement.stride(),
        )

        def forbid_kernel(*_arguments: object, **_keywords: object) -> Never:
            raise AssertionError("graph kernel must follow complete registry authentication")

        monkeypatch.setattr(kernels, "dtype_conversion", forbid_kernel)

        # When: graph forward reauthenticates its configuration-owned parameter inventory
        with pytest.raises(GraphForwardError) as captured:
            forward(configuration, registry, input_view, batch_identity="batch_stale")

        # Then: stale storage is typed before any graph kernel or partial output exists
        assert captured.value.code is GraphForwardErrorCode.INVALID_PARAMETER_REGISTRY

    def should_refuse_invalid_input_routes_before_the_first_graph_kernel(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: authentic GPU parameters plus wrong-shape GPU and right-shape CPU inputs
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration()
        registry = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        device = torch_backend.logical_tensor(anchor).device
        wrong_shape = torch_backend.admit_tensor(
            torch.zeros((1, 3), dtype=torch.float32, device=device),
            NormalizedLayoutTransform.identity(2),
        )
        cpu_input = torch_backend.admit_tensor(
            torch.zeros((2, 3), dtype=torch.float32),
            NormalizedLayoutTransform.identity(2),
        )

        def forbid_kernel(*_arguments: object, **_keywords: object) -> Never:
            raise AssertionError("graph kernel must follow complete input authentication")

        monkeypatch.setattr(kernels, "dtype_conversion", forbid_kernel)

        # When: graph forward authenticates both invalid input routes
        observed_codes: list[GraphForwardErrorCode] = []
        for batch_identity, input_view in (
            ("batch_wrong_shape", wrong_shape),
            ("batch_cpu_input", cpu_input),
        ):
            with pytest.raises(GraphForwardError) as captured:
                forward(configuration, registry, input_view, batch_identity=batch_identity)
            observed_codes.append(captured.value.code)

        # Then: shape and device failures remain distinct and no graph kernel begins
        assert observed_codes == [
            GraphForwardErrorCode.INVALID_INPUT,
            GraphForwardErrorCode.GPU_DEVICE_UNAVAILABLE,
        ]

    def should_publish_no_result_or_cache_when_a_late_block_kernel_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an executable graph whose first residual publication is forced to fail
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration()
        registry = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        _, input_view = graph_input(torch_backend.logical_tensor(anchor).device)

        def fail_residual(*_arguments: object, **_keywords: object) -> Never:
            raise KernelError(
                KernelErrorCode.KERNEL_EXECUTION_FAILED,
                "injected late residual failure",
            )

        monkeypatch.setattr(kernels, "residual_forward", fail_residual)
        published: object | None = None

        # When: several projections and activations complete before the injected failure
        with pytest.raises(KernelError) as captured:
            published = forward(
                configuration,
                registry,
                input_view,
                batch_identity="batch_failure",
            )

        # Then: the leaf error escapes and no graph result or cache is outwardly published
        assert captured.value.code is KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert published is None
