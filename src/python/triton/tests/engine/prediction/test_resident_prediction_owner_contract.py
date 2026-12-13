"""Weights-only lifetime and actual per-call work controls on the existing CPU kernel boundary."""

from collections.abc import Callable
from types import MappingProxyType

import pytest
import torch

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import NumericDataType, plan_parameter_shapes
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.engine import (
    EngineDevice,
    GraphForwardError,
    GraphForwardErrorCode,
    MaterializationCapacityError,
    ParameterRegistry,
)
from kamerton_triton.engine import _materialization_capacity as capacity
from kamerton_triton.engine.forward import _ForwardExecution
from kamerton_triton.engine.parameters._compute_parameters import (
    ComputeParameterRegistry,
    create_compute_parameters,
)
from kamerton_triton.engine.prediction import _prediction_owner as owner_module
from kamerton_triton.engine.prediction import prediction as prediction_module
from kamerton_triton.engine.prediction._prediction_owner import ResidentPredictionOwner
from kamerton_triton.kernels._nonfinite import NonfinitePhase
from tests.engine.graph.engine_graph_test_support import (
    admit,
    graph_input,
    graph_parameters,
    install_graph_boundary,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration


def _require_forward_work(before: int, after: int, blocks: int) -> None:
    assert after - before == 2 + 3 * blocks, "one fresh graph's projection work must execute"


class WhenResidentPredictionCompletes:
    @pytest.mark.parametrize(
        "dtype",
        (
            pytest.param(NumericDataType.FP32, id="fp32-master-views"),
            pytest.param(NumericDataType.BF16, id="once-materialized-bf16-views"),
        ),
    )
    def should_keep_compute_weights_and_execute_every_cyclic_input(
        self, monkeypatch: pytest.MonkeyPatch, dtype: NumericDataType
    ) -> None:
        # Given: four distinct input batches and one weights-only graph owner.
        boundary = install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(loss_identity=None, compute_dtype=dtype)
        parameters = graph_parameters(configuration)
        materializations = 0
        original = create_compute_parameters

        def materialize(
            master: ParameterRegistry, dtype: ElementDataType, phase: NonfinitePhase
        ) -> ComputeParameterRegistry:
            nonlocal materializations
            materializations += 1
            return original(master, dtype, phase)

        monkeypatch.setattr(owner_module, "create_compute_parameters", materialize)
        owner = ResidentPredictionOwner(configuration, parameters)
        identities = tuple(view.descriptor.storage_identity for view in owner._compute.views)
        inputs = tuple(
            admit(torch.full((2, 3), (index + 1) / 8, dtype=torch.float32)) for index in range(4)
        )

        # When: two cycles run, including repeated identities after the first four calls.
        for ordinal in range(8):
            before = len(boundary.matrix.calls)
            result = owner.predict(inputs[ordinal % 4], batch_identity=f"{ordinal:064x}")
            _require_forward_work(before, len(boundary.matrix.calls), 2)
            assert result.loss is None

        # Then: every actual graph ran, but the complete compute-weight set was created once.
        assert owner.completed_forward_count == 8
        assert materializations == (1 if dtype is NumericDataType.BF16 else 0)
        assert (
            tuple(view.descriptor.storage_identity for view in owner._compute.views) == identities
        )
        assert not hasattr(result, "activation_cache")


class WhenExecutionCountControlsSeeReuse:
    def should_refuse_capability_affirmation_when_the_actual_probe_reuses_output(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the real public owner predicate over two distinct native inputs.
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(loss_identity=None)
        parameters = graph_parameters(configuration)
        inputs = (graph_input(configuration), admit(torch.full((2, 3), 0.25, dtype=torch.float32)))
        owner_module.resident_forward_sequence_supported(configuration, parameters, inputs)
        cached = ResidentPredictionOwner(configuration, parameters).predict(
            inputs[0], batch_identity="probe-cache"
        )

        # When: the real graph execution seam is planted to return cached bytes.
        def reuse(execution: _ForwardExecution, value: TensorView) -> TensorView:
            kernels.dtype_conversion(
                value, ElementDataType.BF16, _finite_phase=execution.finite_phase
            )
            return cached.output

        monkeypatch.setattr(prediction_module, "_predict_output", reuse)
        # Then: an implemented assertion cannot survive the production launch witness.
        with pytest.raises(GraphForwardError, match="every graph projection"):
            owner_module.resident_forward_sequence_supported(configuration, parameters, inputs)

    def should_reject_cached_output_even_when_the_owner_counts_a_completed_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one real output and a deliberately broken seam returning it without graph work.
        boundary = install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(loss_identity=None)
        owner = ResidentPredictionOwner(configuration, graph_parameters(configuration))
        input_tensor = graph_input(configuration)
        first = owner.predict(input_tensor, batch_identity="0" * 64)

        def reuse(execution: _ForwardExecution, value: TensorView) -> TensorView:
            # A real conversion also defeats the weaker "some kernel started" phase check.
            kernels.dtype_conversion(
                value, ElementDataType.BF16, _finite_phase=execution.finite_phase
            )
            return first.output

        monkeypatch.setattr(prediction_module, "_predict_output", reuse)
        before = len(boundary.matrix.calls)

        # When: the repeated-input call claims completion but skips all projection launches.
        with pytest.raises(GraphForwardError, match="every graph projection") as caught:
            owner.predict(input_tensor, batch_identity="1" * 64)

        # Then: the work control, not the owner's metadata counter, detects the broken seam.
        assert caught.value.code is GraphForwardErrorCode.RESULT_PUBLICATION_FAILED
        assert owner.completed_forward_count == 1
        assert len(boundary.matrix.calls) == before


def _mutate_master(owner: ResidentPredictionOwner) -> TensorView:
    return owner._parameters["input_projection.weight"].tensor_view


def _mutate_compute(owner: ResidentPredictionOwner) -> TensorView:
    return owner._compute.views[0]


class WhenResidentWeightsChange:
    def should_prepare_new_compute_storage_when_an_external_generation_is_adopted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: A complete immutable BF16 generation and an independently published replacement.
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(
            loss_identity=None, compute_dtype=NumericDataType.BF16
        )
        original = graph_parameters(configuration)
        owner = ResidentPredictionOwner(configuration, original)
        first = owner.predict(graph_input(configuration), batch_identity="before-external-training")
        old_storage = tuple(view.descriptor.storage_identity for view in owner._compute.views)
        fresh = graph_parameters(configuration)
        views = tuple(
            admit(torch_backend.logical_tensor(entry.tensor_view) + 0.5) for entry in fresh
        )
        replacement = ParameterRegistry._create(
            plan_parameter_shapes(configuration.model_configuration),
            views,
            "b" * 64,
            EngineDevice(admit(torch.zeros((1,), dtype=torch.float32)), fresh.device_operations),
        )
        # When: The external updater explicitly supplies its authenticated new registry.
        owner.adopt_parameters(replacement)
        actual = owner.predict(graph_input(configuration), batch_identity="after-external-training")
        # Then: The old compute generation is not reused and actual graph work still completes.
        assert owner._parameters is replacement
        assert owner._compute.master is replacement
        assert (
            tuple(view.descriptor.storage_identity for view in owner._compute.views) != old_storage
        )
        assert owner.completed_forward_count == 2
        assert actual.output is not first.output
        with pytest.raises(GraphForwardError, match="new parameter generation"):
            owner.adopt_parameters(replacement)

    def should_refuse_preparation_when_the_injected_limit_precedes_compute_copies(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: Actual bounded master weights and a tiny observed host limit.
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(
            loss_identity=None, compute_dtype=NumericDataType.BF16
        )
        parameters = graph_parameters(configuration)
        monkeypatch.setattr(
            capacity,
            "query_host_limit",
            lambda: capacity.MaterializationLimit(1, "TEST_ONLY:prediction"),
        )

        def forbidden_copy(*_args: object) -> None:
            raise AssertionError("capacity refusal must precede compute-weight materialization")

        monkeypatch.setattr(owner_module, "create_compute_parameters", forbidden_copy)
        # When: The actual public owner attempts preparation.
        # Then: The sentinel proves that no counted compute copies were made.
        with pytest.raises(MaterializationCapacityError, match="TEST_ONLY:prediction"):
            ResidentPredictionOwner(configuration, parameters)

    @pytest.mark.parametrize(
        "select",
        (
            pytest.param(_mutate_master, id="master-mutated"),
            pytest.param(_mutate_compute, id="compute-mutated"),
        ),
    )
    def should_refuse_before_a_new_graph_launch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        select: Callable[[ResidentPredictionOwner], TensorView],
    ) -> None:
        # Given: an otherwise valid BF16 owner whose admitted master or compute weights changed.
        boundary = install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(
            loss_identity=None, compute_dtype=NumericDataType.BF16
        )
        owner = ResidentPredictionOwner(configuration, graph_parameters(configuration))
        torch_backend.logical_tensor(select(owner)).add_(1)

        # When: a resident forward tries to use the stale compute generation.
        with pytest.raises(GraphForwardError) as refused:
            owner.predict(graph_input(configuration), batch_identity="0" * 64)

        # Then: the typed mutation refusal preserves the cause and no projection ran.
        assert refused.value.code is GraphForwardErrorCode.BORROWED_VALUE_CHANGED
        assert refused.value.__cause__ is not None
        assert boundary.matrix.calls == []

    def should_refuse_before_launch_when_master_entry_indices_swap_up_and_gate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a resident BF16 owner after one clean forward whose master._entry_indices
        # swaps the same-shaped up and gate projection slots without changing any tensor version.
        boundary = install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(
            loss_identity=None, compute_dtype=NumericDataType.BF16
        )
        parameters = graph_parameters(configuration)
        owner = ResidentPredictionOwner(configuration, parameters)
        input_tensor = graph_input(configuration)
        owner.predict(input_tensor, batch_identity="0" * 64)
        up_name = "blocks.00000000.up_projection.weight"
        gate_name = "blocks.00000000.gate_projection.weight"
        expected_up_view = owner._compute[up_name].tensor_view
        expected_gate_view = owner._compute[gate_name].tensor_view
        assert expected_up_view.descriptor.shape_dimensions == (
            expected_gate_view.descriptor.shape_dimensions
        )
        assert expected_up_view is not expected_gate_view
        swapped = dict(object.__getattribute__(parameters, "_entry_indices"))
        swapped[up_name], swapped[gate_name] = swapped[gate_name], swapped[up_name]
        object.__setattr__(parameters, "_entry_indices", MappingProxyType(swapped))
        owner._weights.require_unchanged()
        before_calls = len(boundary.matrix.calls)

        # When: resident prediction runs after the index swap without any tensor mutation.
        with pytest.raises(GraphForwardError) as refused:
            owner.predict(input_tensor, batch_identity="1" * 64)

        # Then: the tampered mapping is refused before launch, no swapped output is published,
        # and the compute registry retains its admitted canonical name-to-view binding.
        assert refused.value.code is GraphForwardErrorCode.INVALID_PARAMETER_REGISTRY
        assert len(boundary.matrix.calls) == before_calls
        assert owner.completed_forward_count == 1
        assert owner._compute[up_name].tensor_view is expected_up_view
        assert owner._compute[gate_name].tensor_view is expected_gate_view

    def should_refuse_before_launch_when_master_is_replaced_without_adoption(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a resident BF16 owner after one clean forward whose master._entries and
        # generation ID are replaced with a second valid registry without adopt_parameters.
        boundary = install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(
            loss_identity=None, compute_dtype=NumericDataType.BF16
        )
        parameters = graph_parameters(configuration)
        owner = ResidentPredictionOwner(configuration, parameters)
        input_tensor = graph_input(configuration)
        owner.predict(input_tensor, batch_identity="0" * 64)
        fresh = graph_parameters(configuration)
        replacement_views = tuple(
            admit(torch_backend.logical_tensor(entry.tensor_view) + 0.5) for entry in fresh
        )
        replacement = ParameterRegistry._create(
            plan_parameter_shapes(configuration.model_configuration),
            replacement_views,
            "c" * 64,
            EngineDevice(admit(torch.zeros((1,), dtype=torch.float32)), fresh.device_operations),
        )
        object.__setattr__(parameters, "_entries", object.__getattribute__(replacement, "_entries"))
        object.__setattr__(
            parameters,
            "_parameter_generation_id",
            replacement.parameter_generation_id,
        )
        owner._weights.require_unchanged()
        before_calls = len(boundary.matrix.calls)

        # When: resident prediction runs against the replaced master binding without adoption.
        with pytest.raises(GraphForwardError, match="adopt_parameters") as refused:
            owner.predict(input_tensor, batch_identity="1" * 64)

        # Then: the stale binding is refused before launch and no result is published.
        assert refused.value.code is GraphForwardErrorCode.INVALID_PARAMETER_REGISTRY
        assert len(boundary.matrix.calls) == before_calls
        assert owner.completed_forward_count == 1


class WhenResidentPredictionFails:
    def should_preserve_the_original_failure_without_counting_a_completed_forward(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the native graph seam fails before it can publish a complete result.
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(loss_identity=None)
        owner = ResidentPredictionOwner(configuration, graph_parameters(configuration))
        original = RuntimeError("native forward failed")

        def fail(_execution: _ForwardExecution, _input: TensorView) -> TensorView:
            raise original

        monkeypatch.setattr(prediction_module, "_predict_output", fail)

        # When: the owner attempts one actual graph.
        with pytest.raises(RuntimeError) as failure:
            owner.predict(graph_input(configuration), batch_identity="0" * 64)

        # Then: failure identity and the completed-work count remain truthful.
        assert failure.value is original
        assert owner.completed_forward_count == 0


class WhenResidentPredictionIncludesALossOperation:
    def should_refuse_before_materializing_weights(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a graph configured for an in-engine loss instead of output-only inference.
        boundary = install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()

        # When: the weights-only resident owner is selected.
        with pytest.raises(GraphForwardError) as refused:
            ResidentPredictionOwner(configuration, graph_parameters(configuration))

        # Then: the existing invalid-configuration vocabulary rejects the different operation.
        assert refused.value.code is GraphForwardErrorCode.INVALID_CONFIGURATION
        assert boundary.matrix.calls == []
