"""Given/When/Then host contracts for canonical gradient-registry publication."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import ParameterName, plan_parameter_shapes
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import (
    BackwardResult,
    GradientRegistry,
    GradientRegistryEntry,
    ParameterRegistry,
    _owned_tensor,
)
from kamerton_triton.engine.parameters.gradient_registry import (
    GradientRegistryAuthenticationError,
    _GradientRegistryCandidate,
)
from kamerton_triton.kernels import KernelExecutionScope
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.random_number_generation.parameter_initialization_test_support import torch_engine_device


def _view(tensor: torch.Tensor) -> TensorView:
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(tensor.dim()),
    )


def _source_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ParameterRegistry, TensorView]:
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)

    def report_nonfinite(views: tuple[TensorView, ...]) -> bool:
        return any(
            payload_bits & 0x7F80_0000 == 0x7F80_0000
            for view in views
            for payload_bits in torch_backend.iter_tensor_payload_bits(view)
        )

    monkeypatch.setattr(_owned_tensor, "contains_nonfinite_float", report_nonfinite)
    configuration = admitted_graph_configuration(output_bias=True)
    plan = plan_parameter_shapes(configuration.model_configuration)
    anchor = _view(torch.zeros((), dtype=torch.float32))
    parameters = tuple(
        _view(torch.full(descriptor.shape.dimensions, index + 1.0, dtype=torch.float32))
        for index, descriptor in enumerate(plan)
    )
    return ParameterRegistry._create(
        plan, parameters, "a" * 64, torch_engine_device(anchor)
    ), anchor


def _candidates(registry: ParameterRegistry) -> tuple[_GradientRegistryCandidate, ...]:
    return tuple(
        _GradientRegistryCandidate(
            entry.name.canonical_name,
            _view(
                torch.full(
                    entry.descriptor.shape.dimensions,
                    index + 0.25,
                    dtype=torch.float32,
                )
            ),
        )
        for index, entry in enumerate(registry)
    )


def _publication_scope(parameters: ParameterRegistry) -> tuple[str, KernelExecutionScope]:
    configuration = admitted_graph_configuration(output_bias=True)
    return (
        configuration.configuration_sha256,
        KernelExecutionScope("batch_gradient_registry", parameters.parameter_generation_id),
    )


class WhenACompleteGradientRegistryIsPublished:
    def should_bind_canonical_names_owned_views_and_source_generation(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one exact source generation and one fresh finite gradient per parameter
        parameters, anchor = _source_registry(monkeypatch)
        candidates = _candidates(parameters)
        configuration_sha256, scope = _publication_scope(parameters)

        # When: the engine seals the complete ordered candidate tuple
        gradients = GradientRegistry._create(
            parameters,
            candidates,
            (anchor,),
            configuration_sha256,
            scope,
        )

        # Then: sequence, lookup, shape, ownership, generation, and immutability are canonical
        assert gradients.source_parameter_generation_id == parameters.parameter_generation_id
        assert gradients.configuration_sha256 == configuration_sha256
        assert gradients.batch_identity == scope.batch_identity
        assert tuple(entry.name for entry in gradients) == tuple(entry.name for entry in parameters)
        assert gradients[0] is gradients[parameters[0].name]
        assert gradients[0] is gradients[parameters[0].name.canonical_name]
        identities = {entry.tensor_view.descriptor.storage_identity for entry in gradients}
        assert len(identities) == len(parameters)
        for parameter, gradient in zip(parameters, gradients, strict=True):
            assert (
                gradient.tensor_view.descriptor.shape_dimensions
                == parameter.descriptor.shape.dimensions
            )
        with pytest.raises(AttributeError):
            gradients.__setattr__("_entries", ())

    def should_refuse_public_construction_of_backward_values(self) -> None:
        # Given: all three engine-owned public backward value types

        # When: callers invoke their constructors without transaction authority
        constructors: tuple[Callable[[], object], ...] = (
            BackwardResult,
            lambda: GradientRegistry((), "a" * 64, "batch", "a" * 64, object()),
            lambda: GradientRegistryEntry(
                cast(ParameterName, object()),
                _view(torch.zeros((), dtype=torch.float32)),
                object(),
            ),
        )

        # Then: neither permits caller-created partial authority
        for constructor in constructors:
            with pytest.raises(TypeError):
                constructor()


class WhenAGradientRegistryCandidateIsIncomplete:
    @pytest.mark.parametrize(
        "defect",
        (
            pytest.param("count", id="count"),
            pytest.param("order", id="order"),
            pytest.param("shape", id="shape"),
            pytest.param("dtype", id="dtype"),
            pytest.param("nonfinite", id="nonfinite"),
            pytest.param("parameter_alias", id="parameter_alias"),
        ),
    )
    def should_refuse_before_any_registry_becomes_observable(
        self,
        defect: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a complete candidate tuple with exactly one structural or value defect
        parameters, anchor = _source_registry(monkeypatch)
        candidates = list(_candidates(parameters))
        configuration_sha256, scope = _publication_scope(parameters)
        if defect == "count":
            candidates.pop()
        elif defect == "order":
            candidates[0], candidates[1] = candidates[1], candidates[0]
        elif defect == "shape":
            candidates[0] = _GradientRegistryCandidate(
                candidates[0].canonical_name,
                _view(torch.zeros((1,), dtype=torch.float32)),
            )
        elif defect == "dtype":
            shape = parameters[0].descriptor.shape.dimensions
            candidates[0] = _GradientRegistryCandidate(
                candidates[0].canonical_name,
                _view(torch.zeros(shape, dtype=torch.float64)),
            )
        elif defect == "nonfinite":
            shape = parameters[0].descriptor.shape.dimensions
            candidates[0] = _GradientRegistryCandidate(
                candidates[0].canonical_name,
                _view(torch.full(shape, float("inf"), dtype=torch.float32)),
            )
        else:
            candidates[0] = _GradientRegistryCandidate(
                candidates[0].canonical_name,
                parameters[0].tensor_view,
            )

        # When: complete canonical publication validates the malformed tuple
        with pytest.raises(GradientRegistryAuthenticationError) as captured:
            GradientRegistry._create(
                parameters,
                tuple(candidates),
                (anchor,),
                configuration_sha256,
                scope,
            )

        # Then: count, order, shape, dtype, finiteness, and ownership are all mandatory
        assert str(captured.value)
