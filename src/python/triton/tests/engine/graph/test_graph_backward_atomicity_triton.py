"""Given/When/Then physical proofs for graph-backward transaction failure paths."""

from __future__ import annotations

import importlib

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    LossIdentity,
    NumericDataType,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import (
    ForwardResult,
    GradientRegistry,
    GraphBackwardError,
    GraphBackwardErrorCode,
    ParameterRegistry,
    backward,
    forward,
    initialize,
)
from kamerton_triton.engine.cache.activation_cache import require_activation_cache
from kamerton_triton.engine.parameters.gradient_registry import (
    _GradientRegistryCandidate,
)
from kamerton_triton.kernels import KernelError, KernelErrorCode, KernelExecutionScope
from kamerton_triton.kernels._nonfinite import NonfinitePhase
from kamerton_triton.kernels.activation._activation_cache import (
    require_swiglu_cache,
)
from kamerton_triton.kernels.rms_norm._rms_norm_cache import require_matching_cache
from tests.engine.graph.graph_forward_test_support import (
    admitted_graph_configuration,
    graph_input,
    graph_target,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm

training_module = importlib.import_module("kamerton_triton.engine.training")


def _fixture(
    batch_identity: str,
    *,
    compute_dtype: NumericDataType = NumericDataType.FP32,
) -> tuple[AdmittedConfiguration, ParameterRegistry, ForwardResult, TensorView]:
    anchor = require_gpu_anchor()
    configuration = admitted_graph_configuration(compute_dtype=compute_dtype)
    registry = initialize(
        initialization_configuration(configuration),
        torch_engine_device(anchor),
        initialization_input=initialization_input(),
    )
    device = torch_backend.logical_tensor(anchor).device
    _, input_view = graph_input(device)
    forward_result = forward(
        configuration,
        registry,
        input_view,
        batch_identity=batch_identity,
    )
    _, target = graph_target(LossIdentity.MEAN_SQUARED_ERROR, device)
    return configuration, registry, forward_result, target


class WhenBfloat16GraphRetainsComputeParameters:
    def should_refuse_mutated_compute_storage_without_changing_the_master_owner(self) -> None:
        # Given: a BF16 graph cache owns rounded compute views separately from FP32 masters
        configuration, registry, cached, target = _fixture(
            "bf16_compute_owner", compute_dtype=NumericDataType.BF16
        )
        master = torch_backend.logical_tensor(registry[0].tensor_view)
        before = master.clone()
        compute = cached.activation_cache.compute_parameters.views[0]
        torch_backend.logical_tensor(compute).add_(1.0)

        # When: backward sees a changed compute operand and a new forward is then executed
        with pytest.raises(KernelError) as failure:
            backward(configuration, registry, cached, target)
        _, input_view = graph_input(master.device)
        fresh = forward(configuration, registry, input_view, batch_identity="bf16_compute_retry")
        retried = backward(configuration, registry, fresh, target)

        # Then: the old compute authority is stale, masters are intact, and a fresh cache succeeds
        assert failure.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert torch.equal(master, before)
        assert retried.input_gradient.descriptor.element_dtype.value == "bf16"


def _require_original_authorities(
    configuration: AdmittedConfiguration,
    registry: ParameterRegistry,
    forward_result: ForwardResult,
    batch_identity: str,
) -> None:
    scope = KernelExecutionScope(batch_identity, registry.parameter_generation_id)
    cache = require_activation_cache(
        forward_result.activation_cache,
        configuration.configuration_sha256,
        scope,
        registry,
    )
    require_matching_cache(cache.final_normalization.normalization, scope)
    for block in cache.blocks:
        require_matching_cache(block.normalization, scope)
        require_swiglu_cache(block.swiglu, scope)


def _observe_gradient_publication(monkeypatch: pytest.MonkeyPatch) -> list[GradientRegistry]:
    publications: list[GradientRegistry] = []
    original_create = GradientRegistry._create

    def observe(
        _cls: type[GradientRegistry],
        source_parameters: ParameterRegistry,
        candidates: tuple[_GradientRegistryCandidate, ...],
        borrowed_views: tuple[TensorView, ...],
        configuration_sha256: str,
        scope: KernelExecutionScope,
    ) -> GradientRegistry:
        registry = original_create(
            source_parameters,
            candidates,
            borrowed_views,
            configuration_sha256,
            scope,
        )
        publications.append(registry)
        return registry

    monkeypatch.setattr(GradientRegistry, "_create", classmethod(observe))
    return publications


class WhenGraphBackwardRefusesBeforeAtomicPublication:
    def should_preserve_cache_when_real_nonfinite_mse_target_refuses_and_allow_retry(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one valid forward cache, a real infinite GPU target, and observed publication
        batch_identity = "batch_backward_real_retry"
        configuration, registry, forward_result, finite_target = _fixture(batch_identity)
        nonfinite_tensor = torch_backend.logical_tensor(finite_target).clone(
            memory_format=torch.contiguous_format
        )
        nonfinite_tensor[0, 0] = float("inf")
        nonfinite_target = torch_backend.admit_contiguous_tensor(nonfinite_tensor)
        publications = _observe_gradient_publication(monkeypatch)

        # When: actual MSE/backward kernels refuse and the original cache remains retryable
        with pytest.raises(KernelError) as failure:
            backward(configuration, registry, forward_result, nonfinite_target)
        assert publications == []
        _require_original_authorities(configuration, registry, forward_result, batch_identity)
        retry = backward(configuration, registry, forward_result, finite_target)

        # Then: strict failure consumed no authority and the finite retry publishes exactly once
        assert failure.value.code is KernelErrorCode.NONFINITE
        assert publications == [retry.gradient_registry]
        assert (
            retry.gradient_registry.source_parameter_generation_id
            == registry.parameter_generation_id
        )

    def should_preserve_cache_when_phase_status_refuses_before_publication(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a valid cache and one injected strict phase refusal after all device launches
        batch_identity = "batch_backward_phase_retry"
        configuration, registry, forward_result, target = _fixture(batch_identity)
        original_complete = training_module.complete_nonfinite_phase
        completion_count = 0
        publications = _observe_gradient_publication(monkeypatch)

        def complete_once(phase: NonfinitePhase, operation: str) -> None:
            nonlocal completion_count
            completion_count += 1
            if completion_count == 1:
                raise KernelError(
                    KernelErrorCode.NONFINITE,
                    "injected intermediate nonfinite status",
                )
            original_complete(phase, operation)

        monkeypatch.setattr(training_module, "complete_nonfinite_phase", complete_once)

        # When: the phase barrier fails once and the caller retries the same outer cache
        with pytest.raises(KernelError) as failure:
            backward(configuration, registry, forward_result, target)
        _require_original_authorities(configuration, registry, forward_result, batch_identity)
        assert publications == []
        retry = backward(configuration, registry, forward_result, target)

        # Then: failure published no registry, consumed no outer authority, and retry publishes once
        assert failure.value.code is KernelErrorCode.NONFINITE
        assert publications == [retry.gradient_registry]
        assert (
            retry.gradient_registry.source_parameter_generation_id
            == registry.parameter_generation_id
        )

    def should_publish_when_device_scan_replaces_payload_item_iteration(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one complete graph candidate and a payload reader that must remain unused
        batch_identity = "batch_backward_device_scan"
        configuration, registry, forward_result, target = _fixture(batch_identity)

        def forbid_payload_item_iteration(_view: TensorView) -> object:
            raise AssertionError("graph publication must not read each payload item on the host")

        monkeypatch.setattr(
            torch_backend,
            "iter_tensor_payload_bits",
            forbid_payload_item_iteration,
        )

        # When: backward authenticates its complete gradient and result candidate sets
        result = backward(configuration, registry, forward_result, target)

        # Then: project-owned device scans preserve successful atomic publication
        assert len(result.gradient_registry) == len(registry)

    def should_return_frozen_stale_refusal_for_parameter_generation_mismatch(self) -> None:
        # Given: one forward cache and an otherwise valid registry with a foreign generation
        batch_identity = "batch_backward_generation_mismatch"
        configuration, registry, forward_result, target = _fixture(batch_identity)
        device = torch_backend.logical_tensor(target).device
        foreign_anchor = torch_backend.admit_contiguous_tensor(
            torch.empty((), dtype=torch.float32, device=device)
        )
        foreign_registry = ParameterRegistry._create(
            plan_parameter_shapes(configuration.model_configuration),
            tuple(entry.tensor_view for entry in registry),
            "b" * 64,
            torch_engine_device(foreign_anchor),
        )

        # When: cache authentication joins the foreign generation before graph compute
        with pytest.raises(KernelError) as mismatch:
            backward(configuration, foreign_registry, forward_result, target)
        _require_original_authorities(
            configuration,
            registry,
            forward_result,
            batch_identity,
        )
        retry = backward(configuration, registry, forward_result, target)

        # Then: mismatch uses the frozen cache refusal and preserves the matching authority
        assert mismatch.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert (
            retry.gradient_registry.source_parameter_generation_id
            == registry.parameter_generation_id
        )

    def should_preserve_authority_after_target_preflight_failure(self) -> None:
        # Given: one authentic graph cache and a wrong-shape target on the same physical device
        batch_identity = "batch_backward_preflight"
        configuration, registry, forward_result, target = _fixture(batch_identity)
        device = torch_backend.logical_tensor(target).device
        wrong_target = torch_backend.admit_tensor(
            torch.zeros((1, 2), dtype=torch.float32, device=device),
            NormalizedLayoutTransform.identity(2),
        )

        # When: target preflight refuses and the caller retries with the valid target
        with pytest.raises(GraphBackwardError) as failure:
            backward(configuration, registry, forward_result, wrong_target)
        _require_original_authorities(
            configuration,
            registry,
            forward_result,
            batch_identity,
        )
        retry = backward(configuration, registry, forward_result, target)

        # Then: preflight consumed no authority and the complete retry publishes normally
        assert failure.value.code is GraphBackwardErrorCode.INVALID_TARGET
        assert (
            retry.gradient_registry.source_parameter_generation_id
            == registry.parameter_generation_id
        )

    def should_preserve_authority_after_gradient_registry_publication_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: valid complete computation whose first registry candidate becomes nonfinite
        batch_identity = "batch_backward_registry_retry"
        configuration, registry, forward_result, target = _fixture(batch_identity)
        original_create = GradientRegistry._create
        invocation_count = 0

        def fail_once(
            _cls: type[GradientRegistry],
            source_parameters: ParameterRegistry,
            candidates: tuple[_GradientRegistryCandidate, ...],
            borrowed_views: tuple[TensorView, ...],
            configuration_sha256: str,
            scope: KernelExecutionScope,
        ) -> GradientRegistry:
            nonlocal invocation_count
            invocation_count += 1
            if invocation_count == 1:
                first = candidates[0]
                nonfinite = torch.full_like(
                    torch_backend.logical_tensor(first.tensor_view),
                    float("inf"),
                )
                candidates = (
                    _GradientRegistryCandidate(
                        first.canonical_name,
                        torch_backend.admit_contiguous_tensor(nonfinite),
                    ),
                    *candidates[1:],
                )
            return original_create(
                source_parameters,
                candidates,
                borrowed_views,
                configuration_sha256,
                scope,
            )

        monkeypatch.setattr(GradientRegistry, "_create", classmethod(fail_once))

        # When: complete compute cannot seal its registry and the same cache is retried
        with pytest.raises(GraphBackwardError) as failure:
            backward(configuration, registry, forward_result, target)
        _require_original_authorities(
            configuration,
            registry,
            forward_result,
            batch_identity,
        )
        retry = backward(configuration, registry, forward_result, target)

        # Then: failed publication stayed private and only the successful retry owns authority
        assert failure.value.code is GraphBackwardErrorCode.RESULT_PUBLICATION_FAILED
        assert (
            retry.gradient_registry.source_parameter_generation_id
            == registry.parameter_generation_id
        )
