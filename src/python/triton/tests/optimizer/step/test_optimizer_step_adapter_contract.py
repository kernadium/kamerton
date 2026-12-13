"""Given/When/Then host contracts for the Torch optimizer step-program adapter.

The adapter authenticates each program request, allocates fresh outputs, launches the closed
program set and publishes only authenticated outputs. The device programs are CPU structural
doubles (tests/optimizer/optimizer_program_adapter_test_support.py); everything asserted here is the
adapter's own planning, marshaling and publication, plus the gradient-registry port adapter.
"""

from __future__ import annotations

import struct
from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.optimizer_step_adapter import (
    GradientRegistrySource,
    TorchOptimizerStepDeviceOperations,
)
from kamerton_triton.configuration import plan_parameter_shapes
from kamerton_triton.data_type import TensorView, TensorViewError, TensorViewErrorCode
from kamerton_triton.engine import GradientRegistry, ParameterRegistry, _owned_tensor
from kamerton_triton.engine.parameters.gradient_registry import (
    GradientRegistryAuthenticationError,
    _GradientRegistryCandidate,
)
from kamerton_triton.kernels import KernelExecutionScope
from kamerton_triton.optimizer.device_program.codebook_data import (
    SIGNED_CODEBOOK_WORDS,
    UNSIGNED_CODEBOOK_WORDS,
)
from kamerton_triton.optimizer.errors import OptimizerParameterSourceError
from kamerton_triton.optimizer.program_ports import OptimizerProgramRequest
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.optimizer.optimizer_program_adapter_test_support import (
    COHORT_ACTIVITY,
    UPDATE_SHAPE,
    FakeProgramModule,
    adamw32_request,
    fp32_view,
    hybrid_request,
    install_program_boundary,
    launched_tensor,
    logical_values,
    products_request,
)
from tests.random_number_generation.parameter_initialization_test_support import torch_engine_device

_GENERATION = "a" * 64
_REGISTRY_REFUSAL = "engine gradient registry authentication failed"


def _origin(view: TensorView) -> int:
    return torch_backend.logical_tensor(view).data_ptr()


def _gradient_registry(monkeypatch: pytest.MonkeyPatch) -> GradientRegistry:
    """Publish one complete CPU-backed gradient registry through the engine's own validation."""

    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(_owned_tensor, "contains_nonfinite_float", lambda _views: False)
    configuration = admitted_graph_configuration(output_bias=True)
    plan = plan_parameter_shapes(configuration.model_configuration)
    parameters = tuple(fp32_view(descriptor.shape.dimensions, 1.0) for descriptor in plan)
    registry = ParameterRegistry._create(
        plan, parameters, _GENERATION, torch_engine_device(fp32_view((1,)))
    )
    candidates = tuple(
        _GradientRegistryCandidate(
            descriptor.name.canonical_name, fp32_view(descriptor.shape.dimensions, 0.25)
        )
        for descriptor in plan
    )
    return GradientRegistry._create(
        registry,
        candidates,
        parameters,
        configuration.configuration_sha256,
        KernelExecutionScope("batch_step_adapter", _GENERATION),
    )


class WhenTheStepAdapterExecutesAnExactProgramRequest:
    @pytest.mark.parametrize(
        ("build", "expected"),
        (
            pytest.param(
                products_request,
                (("clear_status", (1,)), ("advance_cohort_products", (1,))),
                id="advance-cohort-products",
            ),
            pytest.param(
                adamw32_request,
                (("clear_status", (1,)), ("update_parameter", (2,))),
                id="adamw32-parameter",
            ),
            pytest.param(
                hybrid_request,
                (
                    ("clear_status", (1,)),
                    ("decode_blockwise_moments", (2,)),
                    ("update_parameter", (2,)),
                    ("encode_active_blockwise_moments", (2,)),
                ),
                id="hybrid-blockwise-parameter",
            ),
        ),
    )
    def should_launch_the_named_programs_in_order_on_block_rounded_grids(
        self,
        monkeypatch: pytest.MonkeyPatch,
        build: Callable[[], OptimizerProgramRequest],
        expected: tuple[tuple[str, tuple[int, ...]], ...],
    ) -> None:
        # Given: one exact request and the recording program boundary
        programs = FakeProgramModule()
        install_program_boundary(monkeypatch, programs)
        request = build()

        # When: the adapter executes the request
        TorchOptimizerStepDeviceOperations().execute_optimizer_program(request)

        # Then: exactly the named programs ran in order, each on its 256-element block grid
        assert programs.kernels() == list(expected)

    @pytest.mark.parametrize(
        ("build", "expected"),
        (
            pytest.param(products_request, (1, 2), id="advance-cohort-products"),
            pytest.param(adamw32_request, (1, 2, 3), id="adamw32-parameter"),
            pytest.param(hybrid_request, (1, 1, 2, 3, 4), id="hybrid-blockwise-parameter"),
        ),
    )
    def should_publish_exactly_the_fresh_outputs_the_programs_wrote_in_role_order(
        self,
        monkeypatch: pytest.MonkeyPatch,
        build: Callable[[], OptimizerProgramRequest],
        expected: tuple[int, ...],
    ) -> None:
        # Given: programs that write one structural marker per owned output
        programs = FakeProgramModule()
        completed = install_program_boundary(monkeypatch, programs)
        request = build()
        inputs = {view.descriptor.storage_identity for view in request.input_views}

        # When: the adapter executes and seals the request
        receipt = TorchOptimizerStepDeviceOperations().execute_optimizer_program(request)

        # Then: each role holds its program's marker in fresh storage after stream completion
        assert receipt.request is request and receipt.completed is True
        assert [set(logical_values(view)) for view in receipt.tensor_views] == [
            {float(marker)} for marker in expected
        ]
        assert all(view.descriptor.storage_identity not in inputs for view in receipt.tensor_views)
        assert len(completed) == 1 and completed[0] is request.input_views[0]

    @pytest.mark.parametrize(
        ("build", "activity_arguments", "scalar_arguments"),
        (
            pytest.param(
                products_request,
                (("advance_cohort_products", 8),),
                ("advance_cohort_products", 5, (0.5, 0.75)),
                id="advance-cohort-products",
            ),
            pytest.param(
                adamw32_request,
                (("update_parameter", 19),),
                ("update_parameter", 10, (0.5, 0.5, 0.75, 0.125, 0.25)),
                id="adamw32-parameter",
            ),
            pytest.param(
                hybrid_request,
                (("update_parameter", 19), ("encode_active_blockwise_moments", 12)),
                ("update_parameter", 10, (0.5, 0.5, 0.75, 0.125, 0.25)),
                id="hybrid-blockwise-parameter",
            ),
        ),
    )
    def should_bind_launch_values_once_per_request_with_original_abi_and_fresh_storage(
        self,
        monkeypatch: pytest.MonkeyPatch,
        build: Callable[[], OptimizerProgramRequest],
        activity_arguments: tuple[tuple[str, int], ...],
        scalar_arguments: tuple[str, int, tuple[float, ...]],
    ) -> None:
        # Given: two requests sharing one adapter, with real launch-value preparation observed
        programs = FakeProgramModule()
        install_program_boundary(monkeypatch, programs)
        operations = TorchOptimizerStepDeviceOperations()
        activity_bindings: list[tuple[TensorView, bytes, torch.Tensor]] = []
        scalar_bindings: list[tuple[object, torch.Tensor]] = []
        bind_activity = torch_backend.bind_activity_flags
        bind_values = torch_backend._bind_launch_values
        scalar_kernel, scalar_position, expected_values = scalar_arguments

        def observed_activity(view: TensorView, flags: bytes) -> torch.Tensor:
            tensor = bind_activity(view, flags)
            activity_bindings.append((view, flags, tensor))
            return tensor

        def observed_values(
            device: torch.device, source: object, dtype: torch.dtype
        ) -> torch.Tensor:
            packed = bind_values(device, source, dtype)
            if dtype is torch.float32:
                scalar_bindings.append((source, packed))
            return packed

        monkeypatch.setattr(torch_backend, "bind_activity_flags", observed_activity)
        monkeypatch.setattr(torch_backend, "_bind_launch_values", observed_values)

        # When: each request traverses its real adapter preparation and completion
        for ordinal, request in enumerate((build(), build())):
            launch_start = len(programs.launches)
            operations.execute_optimizer_program(request)

            # Then: every activity argument shares this request's one authenticated binding
            assert len(activity_bindings) == ordinal + 1
            anchor, flags, tensor = activity_bindings[ordinal]
            assert anchor is request.input_views[0] and flags is request.cohort_activity.bits
            assert tensor.dtype is torch.int64 and tensor.tolist() == list(COHORT_ACTIVITY.bits)
            launches = programs.launches[launch_start:]
            for kernel, position in activity_arguments:
                (launch,) = (item for item in launches if item.kernel == kernel)
                assert launch.arguments[position] is tensor
            # The same request has one FP32 pack, with separate original scalar-pointer slots
            assert len(scalar_bindings) == ordinal + 1
            source, packed = scalar_bindings[ordinal]
            assert source == expected_values and tuple(packed.shape) == (len(expected_values),)
            (launch,) = (item for item in launches if item.kernel == scalar_kernel)
            for offset, value in enumerate(expected_values):
                scalar = launched_tensor(launch.arguments[scalar_position + offset])
                assert scalar.shape == () and scalar.dtype is torch.float32
                assert scalar.device == packed.device
                assert scalar.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
                assert scalar.storage_offset() == offset
                expected_word = struct.unpack("<I", struct.pack("<f", value))[0]
                assert int(scalar.view(torch.int32).item()) & 0xFFFF_FFFF == expected_word
        assert activity_bindings[0][2] is not activity_bindings[1][2]
        assert (
            scalar_bindings[0][1].untyped_storage().data_ptr()
            != scalar_bindings[1][1].untyped_storage().data_ptr()
        )

    def should_bind_the_products_betas_count_and_cohort_activity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an exact cohort-products request
        programs = FakeProgramModule()
        install_program_boundary(monkeypatch, programs)
        request = products_request()

        # When: the adapter launches the products program
        TorchOptimizerStepDeviceOperations().execute_optimizer_program(request)

        # Then: allocation-origin products, the cleared flag and exact scalars reach the program
        launch = programs.launch_of("advance_cohort_products")
        first, second, _first_out, _second_out, status, beta_one, beta_two, count, activity = (
            launch.arguments
        )
        assert [launched_tensor(first).data_ptr(), launched_tensor(second).data_ptr()] == [
            _origin(view) for view in request.input_views
        ]
        assert status is programs.launch_of("clear_status").arguments[0]
        assert [launched_tensor(beta_one).item(), launched_tensor(beta_two).item()] == [0.5, 0.75]
        assert launched_tensor(beta_one).dtype is torch.float32 and count == 5
        assert launched_tensor(activity).tolist() == list(COHORT_ACTIVITY.bits)
        assert launch.keywords == {"block_size": 256}

    def should_bind_moments_scalars_and_cohort_addressing_for_the_adamw32_program(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an exact AdamW32 request addressing cohorts by division
        programs = FakeProgramModule()
        install_program_boundary(monkeypatch, programs)
        request = adamw32_request()

        # When: the adapter launches the update program
        TorchOptimizerStepDeviceOperations().execute_optimizer_program(request)

        # Then: six storages, three fresh outputs, the flag and every scalar arrive in ABI order
        arguments = programs.launch_of("update_parameter").arguments
        assert [launched_tensor(argument).data_ptr() for argument in arguments[:6]] == [
            _origin(view) for view in request.input_views
        ]
        assert [tuple(launched_tensor(argument).shape) for argument in arguments[6:9]] == [
            UPDATE_SHAPE
        ] * 3
        assert arguments[9] is programs.launch_of("clear_status").arguments[0]
        assert [launched_tensor(argument).item() for argument in arguments[10:15]] == [
            0.5,
            0.5,
            0.75,
            0.125,
            0.25,
        ]
        assert arguments[15:19] == (300, 1, 100, 1)
        assert launched_tensor(arguments[19]).tolist() == list(COHORT_ACTIVITY.bits)
        assert programs.launch_of("update_parameter").keywords == {
            "cohort_by_modulus": False,
            "apply_weight_decay": True,
            "block_size": 256,
        }

    def should_chain_decoded_and_updated_moments_through_the_hybrid_programs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an exact hybrid q8 request
        programs = FakeProgramModule()
        install_program_boundary(monkeypatch, programs)
        request = hybrid_request()

        # When: the adapter runs decode, update and active-block encode
        TorchOptimizerStepDeviceOperations().execute_optimizer_program(request)

        # Then: private moments flow decode -> update -> encode with the q8 storages bound
        decode = programs.launch_of("decode_blockwise_moments")
        update = programs.launch_of("update_parameter")
        encode = programs.launch_of("encode_active_blockwise_moments")
        q8_origins = [_origin(view) for view in request.input_views[2:6]]
        assert [launched_tensor(argument).data_ptr() for argument in decode.arguments[:4]] == (
            q8_origins
        )
        assert update.arguments[2] is decode.arguments[4]
        assert update.arguments[3] is decode.arguments[5]
        assert encode.arguments[0] is update.arguments[7]
        assert encode.arguments[1] is update.arguments[8]
        assert [launched_tensor(argument).data_ptr() for argument in encode.arguments[2:6]] == (
            q8_origins
        )
        assert decode.arguments[7] == 300 and encode.arguments[11] == 300
        assert launched_tensor(encode.arguments[12]).tolist() == list(COHORT_ACTIVITY.bits)
        assert len(decode.arguments) == 10 and len(encode.arguments) == 18
        assert encode.arguments[13:16] == (1, 100, 1)
        for decoded, encoded, expected in zip(
            decode.arguments[8:10],
            encode.arguments[16:18],
            (SIGNED_CODEBOOK_WORDS, UNSIGNED_CODEBOOK_WORDS),
            strict=True,
        ):
            assert decoded is encoded
            table = launched_tensor(decoded)
            assert table.dtype is torch.uint32 and tuple(table.shape) == (256,)
            assert tuple(table.tolist()) == expected
        assert encode.keywords == {"cohort_by_modulus": False, "block_size": 256}


class WhenAGradientRegistryIsAdaptedToTheOptimizerPort:
    def should_bind_every_gradient_to_its_plan_descriptor_with_the_registry_scope(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one complete published gradient registry and its exact parameter plan
        registry = _gradient_registry(monkeypatch)
        plan = plan_parameter_shapes(
            admitted_graph_configuration(output_bias=True).model_configuration
        )

        # When: the optimizer port takes its snapshot
        snapshot = GradientRegistrySource(registry).snapshot(plan)

        # Then: scope identities and every borrowed gradient view are carried unchanged
        assert (
            snapshot.configuration_sha256,
            snapshot.batch_identity,
            snapshot.source_parameter_generation_id,
        ) == (registry.configuration_sha256, "batch_step_adapter", _GENERATION)
        assert [binding.descriptor for binding in snapshot.bindings] == list(plan)
        assert [binding.tensor_view for binding in snapshot.bindings] == [
            entry.tensor_view for entry in registry.entries
        ]

    def should_refuse_descriptors_that_are_not_an_exact_parameter_plan(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the registry's own descriptors offered as a plain tuple
        registry = _gradient_registry(monkeypatch)
        plan = plan_parameter_shapes(
            admitted_graph_configuration(output_bias=True).model_configuration
        )

        # When: the optimizer port takes its snapshot
        with pytest.raises(OptimizerParameterSourceError) as refused:
            GradientRegistrySource(registry).snapshot(
                tuple(plan)  # type: ignore[arg-type]  # negative control: descriptors, not a plan
            )

        # Then: only an exact plan is accepted
        assert str(refused.value) == "parameter plan must be exact"

    def should_chain_the_count_mismatch_when_the_plan_lacks_the_output_bias(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an eight-entry registry and the seven-descriptor plan without output bias
        registry = _gradient_registry(monkeypatch)
        plan = plan_parameter_shapes(
            admitted_graph_configuration(output_bias=False).model_configuration
        )

        # When: the optimizer port takes its snapshot
        with pytest.raises(OptimizerParameterSourceError) as refused:
            GradientRegistrySource(registry).snapshot(plan)

        # Then: the registry authentication refusal keeps the count mismatch as its cause
        assert str(refused.value) == _REGISTRY_REFUSAL
        cause = refused.value.__cause__
        assert type(cause) is GradientRegistryAuthenticationError
        assert str(cause) == "gradient entry count differs from parameter plan"

    def should_chain_the_storage_refusal_when_a_gradient_was_rebound_after_publication(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a published registry whose last gradient tensor now points at other storage
        registry = _gradient_registry(monkeypatch)
        plan = plan_parameter_shapes(
            admitted_graph_configuration(output_bias=True).model_configuration
        )
        rebound = torch_backend.logical_tensor(registry.entries[-1].tensor_view)
        other = torch.zeros_like(rebound)
        rebound.set_(other.untyped_storage(), 0, rebound.shape, rebound.stride())

        # When: the optimizer port reauthenticates the gradients
        with pytest.raises(OptimizerParameterSourceError) as refused:
            GradientRegistrySource(registry).snapshot(plan)

        # Then: the storage identity refusal is the retained cause
        assert str(refused.value) == _REGISTRY_REFUSAL
        cause = refused.value.__cause__
        assert type(cause) is TensorViewError
        assert cause.code is TensorViewErrorCode.STORAGE_IDENTITY_MISMATCH

    def should_chain_the_attribute_failure_of_a_foreign_registry_object(self) -> None:
        # Given: a source wrapping an object that is not a gradient registry
        plan = plan_parameter_shapes(
            admitted_graph_configuration(output_bias=True).model_configuration
        )
        source = GradientRegistrySource(
            object()  # type: ignore[arg-type]  # negative control: a foreign registry object
        )

        # When: the optimizer port takes its snapshot
        with pytest.raises(OptimizerParameterSourceError) as refused:
            source.snapshot(plan)

        # Then: the missing registry surface is a typed authentication refusal
        assert str(refused.value) == _REGISTRY_REFUSAL
        assert type(refused.value.__cause__) is AttributeError
