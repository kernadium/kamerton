"""Given/When/Then contracts for graph compute parameters bound to one fp32 master registry.

Compute registries come from the production factory on the CPU kernel boundary
(tests/engine/graph/engine_graph_test_support.py); each refusal case replaces exactly one field or
one view and requires the registry's own authentication refusal.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import NumericDataType
from kamerton_triton.data_type import ElementDataType, NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import ParameterRegistry
from kamerton_triton.engine.parameters._compute_parameters import (
    ComputeParameterRegistry,
    create_compute_parameters,
)
from kamerton_triton.kernels._nonfinite import begin_nonfinite_phase
from tests.engine.graph.engine_graph_test_support import (
    admit,
    graph_input,
    graph_parameters,
    install_graph_boundary,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration

type RegistryDefect = Callable[[ComputeParameterRegistry], ComputeParameterRegistry]
type ViewDefect = Callable[[ComputeParameterRegistry, pytest.MonkeyPatch], TensorView]


def _compute(monkeypatch: pytest.MonkeyPatch, dtype: ElementDataType) -> ComputeParameterRegistry:
    install_graph_boundary(monkeypatch)
    configuration = admitted_graph_configuration(
        compute_dtype=NumericDataType.BF16
        if dtype is ElementDataType.BF16
        else NumericDataType.FP32
    )
    parameters = graph_parameters(configuration)
    phase = begin_nonfinite_phase(graph_input(configuration))
    return create_compute_parameters(parameters, dtype, phase)


def _with_first_view(
    compute: ComputeParameterRegistry, view: TensorView
) -> ComputeParameterRegistry:
    return replace(compute, views=(view, *compute.views[1:]))


def _foreign_master(compute: ComputeParameterRegistry) -> ComputeParameterRegistry:
    return replace(compute, master=cast(ParameterRegistry, object()))


def _listed_views(compute: ComputeParameterRegistry) -> ComputeParameterRegistry:
    return replace(compute, views=cast(tuple[TensorView, ...], list(compute.views)))


def _missing_view(compute: ComputeParameterRegistry) -> ComputeParameterRegistry:
    return replace(compute, views=compute.views[:-1])


def _fp64_route(compute: ComputeParameterRegistry) -> ComputeParameterRegistry:
    return replace(compute, dtype=ElementDataType.FP64)


def _transposed_shape(
    _compute: ComputeParameterRegistry, _monkeypatch: pytest.MonkeyPatch
) -> TensorView:
    return admit(torch.zeros((3, 4), dtype=torch.bfloat16))


def _fp32_storage(
    _compute: ComputeParameterRegistry, _monkeypatch: pytest.MonkeyPatch
) -> TensorView:
    return admit(torch.zeros((4, 3), dtype=torch.float32))


def _strided_layout(
    _compute: ComputeParameterRegistry, _monkeypatch: pytest.MonkeyPatch
) -> TensorView:
    storage = torch.zeros((3, 4), dtype=torch.bfloat16)
    return torch_backend.admit_tensor(
        storage.transpose(0, 1), NormalizedLayoutTransform((1, 0), (1, 1))
    )


def _autograd_request(
    _compute: ComputeParameterRegistry, _monkeypatch: pytest.MonkeyPatch
) -> TensorView:
    tensor = torch.zeros((4, 3), dtype=torch.bfloat16, requires_grad=True)
    return torch_backend.admit_tensor(tensor, NormalizedLayoutTransform.identity(2))


def _other_device(compute: ComputeParameterRegistry, monkeypatch: pytest.MonkeyPatch) -> TensorView:
    view = compute.views[0]
    monkeypatch.setattr(torch_backend, "same_device", lambda _left, right: right is not view)
    return view


class WhenAComputeRegistryDiffersFromItsMasterPlan:
    @pytest.mark.parametrize(
        "defect",
        (
            pytest.param(_foreign_master, id="foreign-master"),
            pytest.param(_listed_views, id="mutable-view-sequence"),
            pytest.param(_missing_view, id="missing-view"),
            pytest.param(_fp64_route, id="fp64-route"),
        ),
    )
    def should_refuse_the_registry_before_reading_any_view(
        self, defect: RegistryDefect, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one factory-built bf16 compute registry with exactly one structural defect
        changed = defect(_compute(monkeypatch, ElementDataType.BF16))

        # When: graph execution authenticates the compute registry
        with pytest.raises(ValueError, match="differs from its master plan") as captured:
            changed.authenticate()

        # Then: the structural refusal is the registry's own
        assert str(captured.value) == "compute registry differs from its master plan"

    @pytest.mark.parametrize(
        "defect",
        (
            pytest.param(_transposed_shape, id="shape"),
            pytest.param(_fp32_storage, id="storage-dtype"),
            pytest.param(_strided_layout, id="noncanonical-layout"),
            pytest.param(_autograd_request, id="autograd-request"),
            pytest.param(_other_device, id="other-device"),
        ),
    )
    def should_refuse_a_view_that_differs_from_its_declared_operand(
        self, defect: ViewDefect, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one factory-built bf16 compute registry whose first view is replaced
        compute = _compute(monkeypatch, ElementDataType.BF16)
        changed = _with_first_view(compute, defect(compute, monkeypatch))

        # When: graph execution authenticates the compute registry
        with pytest.raises(ValueError, match="declared operand") as captured:
            changed.authenticate()

        # Then: the per-operand refusal names the declared operand rule
        assert str(captured.value) == "compute parameter view differs from its declared operand"

    def should_refuse_two_operands_that_share_one_storage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a bf16 registry whose two block RMS scales are one and the same fresh view
        compute = _compute(monkeypatch, ElementDataType.BF16)
        names = [entry.name.canonical_name for entry in compute.master]
        first = names.index("blocks.00000000.normalization_scale")
        second = names.index("blocks.00000001.normalization_scale")
        views = list(compute.views)
        views[second] = views[first]
        shared = replace(compute, views=tuple(views))

        # When: graph execution authenticates the compute registry
        with pytest.raises(ValueError, match="declared operand") as captured:
            shared.authenticate()

        # Then: storage sharing between operands is refused as a declared-operand violation
        assert captured.value.args == ("compute parameter view differs from its declared operand",)

    def should_refuse_an_fp32_operand_that_is_not_its_exact_master_view(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an fp32 registry whose first operand is an equal but separate fp32 copy
        compute = _compute(monkeypatch, ElementDataType.FP32)
        copy = admit(torch_backend.logical_tensor(compute.views[0]).clone())
        changed = _with_first_view(compute, copy)

        # When: graph execution authenticates the compute registry
        with pytest.raises(ValueError, match="exact master view") as captured:
            changed.authenticate()

        # Then: fp32 compute may only borrow the master itself
        assert str(captured.value) == "fp32 compute must retain its exact master view"


class WhenAComputeOperandIsLookedUpByName:
    @pytest.mark.parametrize(
        ("dtype", "borrows_master"),
        (
            pytest.param(ElementDataType.FP32, True, id="fp32"),
            pytest.param(ElementDataType.BF16, False, id="bf16"),
        ),
    )
    def should_return_the_view_at_the_master_entry_position(
        self, dtype: ElementDataType, borrows_master: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a factory-built compute registry of one dtype
        compute = _compute(monkeypatch, dtype)
        name = "blocks.00000001.gate_projection.weight"

        # When: the graph looks up one operand by its canonical name
        binding = compute[name]

        # Then: the binding is the view at the master entry's canonical position
        position = [entry.name.canonical_name for entry in compute.master].index(name)
        assert binding.tensor_view is compute.views[position]
        assert (binding.tensor_view is compute.master[name].tensor_view) is borrows_master
