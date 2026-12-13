"""Given/When/Then contracts for engine initialization and its parameter registry on the host.

Parameter bits are sampled and fingerprinted on the host before any device copy, and the
registry authenticates the complete published generation. Only the device boundary is replaced
here (the executable-device predicate, and in named rows the allocator): CPU tensors stand for
device storage, so these tests are host evidence, not device evidence. The cross-language golden
of the GPU initialization test must hold through this boundary unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NoReturn

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import (
    ParameterName,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import TensorView
from kamerton_triton.data_type.layout import TensorViewError, TensorViewErrorCode
from kamerton_triton.engine import (
    ParameterInitializationError,
    ParameterInitializationErrorCode,
    ParameterRegistry,
    initialize,
)
from kamerton_triton.engine.parameters.parameter_registry import (
    ParameterRegistryAuthenticationError,
    ParameterRegistryEntry,
    reauthenticate_parameter_registry,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    CROSS_LANGUAGE_BITS,
    CROSS_LANGUAGE_GENERATION_ID,
    CROSS_LANGUAGE_NAMES,
    admitted_configuration,
    parameter_bits,
    torch_engine_device,
)


def _host_device(monkeypatch: pytest.MonkeyPatch) -> TensorView:
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    return torch_backend.admit_contiguous_tensor(torch.zeros((1,), dtype=torch.float32))


def _initialize(
    anchor: TensorView, *, seed: int = 0, output_bias: bool = True
) -> ParameterRegistry:
    return initialize(
        initialization_configuration(admitted_configuration(output_bias=output_bias)),
        torch_engine_device(anchor),
        initialization_input=initialization_input(seed),
    )


def _plan(*, output_bias: bool = True) -> ParameterShapePlan:
    return plan_parameter_shapes(
        admitted_configuration(output_bias=output_bias).model_configuration
    )


class WhenAParameterGenerationIsInitializedThroughAHostBoundary:
    def should_publish_the_cross_language_bits_and_generation_identity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the tiny admitted configuration, seed 0 and a host-standing device anchor
        anchor = _host_device(monkeypatch)

        # When: the engine initializes one complete generation
        registry = _initialize(anchor)

        # Then: names, bits and generation identity equal the cross-language GPU golden
        assert tuple(entry.name.canonical_name for entry in registry) == CROSS_LANGUAGE_NAMES
        assert {name: parameter_bits(registry, name) for name in CROSS_LANGUAGE_NAMES} == (
            CROSS_LANGUAGE_BITS
        )
        assert registry.parameter_generation_id == CROSS_LANGUAGE_GENERATION_ID
        assert reauthenticate_parameter_registry(registry, _plan()) == tuple(
            entry.tensor_view for entry in registry
        )

    def should_derive_other_matrices_but_the_same_constants_from_another_seed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a host-standing device anchor and two distinct parameter seeds
        anchor = _host_device(monkeypatch)

        # When: one generation is initialized from each seed
        first, second = _initialize(anchor, seed=0), _initialize(anchor, seed=1)

        # Then: identities and random matrices differ; scales stay one and the bias stays zero
        assert first.parameter_generation_id != second.parameter_generation_id
        assert parameter_bits(first, "input_projection.weight") != parameter_bits(
            second, "input_projection.weight"
        )
        assert [
            parameter_bits(second, name)
            for name in (
                "blocks.00000000.normalization_scale",
                "final_normalization.normalization_scale",
                "output_projection.bias",
            )
        ] == [(0x3F80_0000,), (0x3F80_0000,), (0,)]


def _failing_allocation(error: Exception) -> Callable[..., NoReturn]:
    def allocate(*_arguments: object) -> NoReturn:
        raise error

    return allocate


def _aliasing_allocation() -> Callable[..., torch.Tensor]:
    shared: dict[tuple[int, ...], torch.Tensor] = {}

    def allocate(_anchor: TensorView, shape: tuple[int, ...], _payload: bytes) -> torch.Tensor:
        return shared.setdefault(shape, torch.zeros(shape, dtype=torch.float32))

    return allocate


class WhenTheDeviceBoundaryFailsDuringInitialization:
    @pytest.mark.parametrize(
        ("allocator", "code", "message"),
        (
            pytest.param(
                _failing_allocation(RuntimeError("HIP out of memory")),
                ParameterInitializationErrorCode.ALLOCATION_FAILED,
                "fresh GPU parameter allocation failed: HIP out of memory",
                id="out-of-memory",
            ),
            pytest.param(
                _failing_allocation(ValueError("payload extent")),
                ParameterInitializationErrorCode.PLAN_MISMATCH,
                "fresh GPU parameter admission failed: payload extent",
                id="admission-value-error",
            ),
            pytest.param(
                _failing_allocation(
                    TensorViewError(TensorViewErrorCode.STORAGE_IDENTITY_MISMATCH, "rebound")
                ),
                ParameterInitializationErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED,
                "device anchor changed during GPU parameter allocation",
                id="anchor-rebound",
            ),
            pytest.param(
                _aliasing_allocation(),
                ParameterInitializationErrorCode.OUTPUT_ALIASING,
                "blocks.00000000.up_projection.weight does not own fresh storage",
                id="aliased-storage",
            ),
        ),
    )
    def should_refuse_without_publishing_a_registry(
        self,
        monkeypatch: pytest.MonkeyPatch,
        allocator: Callable[..., torch.Tensor],
        code: ParameterInitializationErrorCode,
        message: str,
    ) -> None:
        # Given: a host-standing anchor and an allocator that fails or aliases storage
        anchor = _host_device(monkeypatch)
        monkeypatch.setattr(torch_backend, "bind_fp32_payload_bytes", allocator)

        # When: the engine initializes one generation
        with pytest.raises(ParameterInitializationError) as refused:
            _initialize(anchor)

        # Then: the boundary failure is mapped to its stable initialization code
        assert (refused.value.code, str(refused.value)) == (code, message)

    @pytest.mark.parametrize(
        ("failure", "code", "message"),
        (
            pytest.param(
                RuntimeError("counter exhausted"),
                ParameterInitializationErrorCode.RANDOM_GENERATION_FAILED,
                "input_projection.weight random generation failed: counter exhausted",
                id="sampler-runtime-error",
            ),
            pytest.param(
                MemoryError(),
                ParameterInitializationErrorCode.ALLOCATION_FAILED,
                "host parameter candidate allocation failed",
                id="sampler-memory-error",
            ),
        ),
    )
    def should_refuse_when_host_sampling_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
        failure: Exception,
        code: ParameterInitializationErrorCode,
        message: str,
    ) -> None:
        # Given: a host-standing anchor and a whole-matrix sampler whose first matrix fails
        anchor = _host_device(monkeypatch)

        def fail(*_arguments: object) -> NoReturn:
            raise failure

        monkeypatch.setattr(
            "kamerton_python_shared.initialization.normal_arrays.matrix_normal_bits", fail
        )

        # When: the engine initializes one generation
        with pytest.raises(ParameterInitializationError) as refused:
            _initialize(anchor)

        # Then: the sampling failure is refused before any device allocation
        assert (refused.value.code, str(refused.value)) == (code, message)

    def should_refuse_a_configuration_that_carries_a_workload(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a host-standing anchor and a configuration whose workload is not null
        anchor = _host_device(monkeypatch)
        configuration = admitted_graph_configuration()

        # When: the engine is asked to initialize from it
        with pytest.raises(ParameterInitializationError) as refused:
            initialize(
                configuration,
                torch_engine_device(anchor),
                initialization_input=initialization_input(),
            )

        # Then: initialization requires the model-only configuration
        assert (refused.value.code, str(refused.value)) == (
            ParameterInitializationErrorCode.INVALID_CONFIGURATION,
            "engine.initialize requires null workload_configuration",
        )


def _plan_without_bias(
    _registry: ParameterRegistry, _monkeypatch: pytest.MonkeyPatch
) -> ParameterShapePlan:
    return _plan(output_bias=False)


def _request_autograd(
    registry: ParameterRegistry, _monkeypatch: pytest.MonkeyPatch
) -> ParameterShapePlan:
    torch_backend.logical_tensor(registry[2].tensor_view).requires_grad_(True)
    return _plan()


def _diverge_devices(
    _registry: ParameterRegistry, monkeypatch: pytest.MonkeyPatch
) -> ParameterShapePlan:
    monkeypatch.setattr(torch_backend, "same_device", lambda _left, _right: False)
    return _plan()


def _rebind_storage(
    registry: ParameterRegistry, _monkeypatch: pytest.MonkeyPatch
) -> ParameterShapePlan:
    replacement = torch.zeros((2, 2)).untyped_storage()
    torch_backend.logical_tensor(registry[0].tensor_view).set_(replacement, 0, (1, 1), (1, 1))
    return _plan()


class WhenAPublishedRegistryIsUsed:
    def should_resolve_entries_by_name_position_and_slice(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one published generation
        registry = _initialize(_host_device(monkeypatch))

        # When: entries are resolved by text, parameter name, index and slice
        by_text = registry["output_projection.bias"]
        by_name = registry[ParameterName("output_projection.bias")]

        # Then: every lookup resolves the same entries in plan order
        assert by_text is by_name is registry[7] is registry.entries[-1]
        assert registry[0:2] == registry.entries[:2]
        assert len(registry) == len(CROSS_LANGUAGE_NAMES)

    @pytest.mark.parametrize(
        ("action", "error", "message"),
        (
            pytest.param(
                lambda registry: registry["blocks.00000001.normalization_scale"],
                KeyError,
                "'blocks.00000001.normalization_scale'",
                id="absent-name",
            ),
            pytest.param(
                lambda registry: setattr(registry, "_entries", ()),
                AttributeError,
                "ParameterRegistry is immutable",
                id="registry-assignment",
            ),
            pytest.param(
                lambda registry: setattr(registry[0], "_tensor_view", None),
                AttributeError,
                "ParameterRegistryEntry is immutable",
                id="entry-assignment",
            ),
            pytest.param(
                lambda registry: ParameterRegistry(
                    registry.entries, "a" * 64, registry.device_operations, object()
                ),
                TypeError,
                "parameter registries are created only by engine initialization",
                id="registry-construction",
            ),
            pytest.param(
                lambda registry: ParameterRegistryEntry(
                    registry[0].descriptor, registry[0].tensor_view, object()
                ),
                TypeError,
                "parameter entries are created only by engine initialization",
                id="entry-construction",
            ),
        ),
    )
    def should_refuse_absent_names_and_every_mutation(
        self,
        monkeypatch: pytest.MonkeyPatch,
        action: Callable[[ParameterRegistry], object],
        error: type[Exception],
        message: str,
    ) -> None:
        # Given: one published generation
        registry = _initialize(_host_device(monkeypatch))

        # When: an absent name is resolved, or the registry is mutated or forged
        with pytest.raises(error) as refused:
            action(registry)

        # Then: the lookup or mutation is refused exactly
        assert str(refused.value) == message

    @pytest.mark.parametrize(
        ("disturb", "message"),
        (
            pytest.param(
                _plan_without_bias,
                "parameter registry structure differs from the complete graph plan",
                id="plan-without-bias",
            ),
            pytest.param(
                _request_autograd,
                "blocks.00000000.up_projection.weight no longer matches its GPU plan",
                id="autograd-requested",
            ),
            pytest.param(
                _diverge_devices,
                "parameter registry entries no longer share one GPU device",
                id="devices-diverged",
            ),
            pytest.param(
                _rebind_storage,
                "parameter registry authentication failed",
                id="storage-rebound",
            ),
        ),
    )
    def should_refuse_reauthentication_after_the_generation_drifts(
        self,
        monkeypatch: pytest.MonkeyPatch,
        disturb: Callable[[ParameterRegistry, pytest.MonkeyPatch], ParameterShapePlan],
        message: str,
    ) -> None:
        # Given: one published generation, then one drift of its plan, storage or device
        registry = _initialize(_host_device(monkeypatch))
        plan = disturb(registry, monkeypatch)

        # When: graph execution reauthenticates the registry against the plan
        with pytest.raises(ParameterRegistryAuthenticationError) as refused:
            reauthenticate_parameter_registry(registry, plan)

        # Then: the drift is refused before any view is borrowed
        assert str(refused.value) == message

    def should_refuse_a_forged_registry(self) -> None:
        # Given: a value that is not a published registry
        forged: Any = ("forged",)

        # When: it is reauthenticated
        with pytest.raises(ParameterRegistryAuthenticationError) as refused:
            reauthenticate_parameter_registry(forged, _plan())

        # Then: only an exact registry and plan are admitted
        assert str(refused.value) == "graph execution requires an exact registry and parameter plan"
