"""Physical ROCm proofs for python_triton device-resident AdamW optimizer programs."""

from collections.abc import Mapping

import numpy as np
import pytest
import torch
from kamerton_canonical.configuration import (
    ModelConfiguration as CanonicalModelConfiguration,
)
from kamerton_canonical.configuration import (
    OptimizerConfiguration as CanonicalOptimizerConfiguration,
)
from kamerton_canonical.configuration import OptimizerVariantPayload
from kamerton_canonical.engine import GradientRegistry as CanonicalGradientRegistry
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE, FreezeSelection
from kamerton_canonical.optimizer.state_persistence.codec import BlockwiseMomentEncoding
from kamerton_canonical.optimizer.update.core import OptimizerState as CanonicalOptimizerState
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest as CanonicalStepRequest
from kamerton_canonical.optimizer.update.core import (
    OptimizerStepResult as CanonicalOptimizerStepResult,
)
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step as canonical_apply_step,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    create_state as canonical_create_state,
)
from numpy.typing import NDArray

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.optimizer_device_adapter import TorchOptimizerDeviceOperations
from kamerton_triton._internal.optimizer_step_adapter import (
    TorchOptimizerStepDeviceOperations,
)
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    OptimizerVariant,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.optimizer import (
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerState,
    OptimizerStateError,
    OptimizerStateErrorCode,
    OptimizerStepRequest,
    OptimizerStepResult,
    apply_step,
    create_state,
)
from kamerton_triton.optimizer.errors import OptimizerDeviceOperationError
from kamerton_triton.optimizer.program_ports import (
    ExecutedOptimizerProgramReceipt,
    OptimizerProgramRequest,
)
from tests.optimizer.state.optimizer_state_test_support import (
    FixedGradientSource,
    FixedParameterSource,
    OptimizerFixtureSettings,
    optimizer_configuration,
)
from tests.random_number_generation.parameter_initialization_test_support import require_gpu_anchor

pytestmark = pytest.mark.rocm

type FloatArray = NDArray[np.float32]


def _view(value: FloatArray, anchor: TensorView) -> TensorView:
    device = torch_backend.logical_tensor(anchor).device
    tensor = torch.tensor(value, dtype=torch.float32, device=device)
    return torch_backend.admit_tensor(tensor, NormalizedLayoutTransform.identity(tensor.dim()))


def _source_mappings(
    configuration: AdmittedConfiguration,
    anchor: TensorView,
    *,
    hybrid_pattern: bool,
) -> tuple[FixedParameterSource, FixedGradientSource, dict[str, FloatArray], dict[str, FloatArray]]:
    parameters: dict[str, FloatArray] = {}
    gradients: dict[str, FloatArray] = {}
    parameter_views: list[TensorView] = []
    gradient_views: list[TensorView] = []
    for descriptor_number, descriptor in enumerate(
        plan_parameter_shapes(configuration.model_configuration)
    ):
        name = descriptor.name.canonical_name
        shape = descriptor.shape.dimensions
        if hybrid_pattern:
            parameter = np.full(shape, 0.25, dtype=np.float32)
            ordinal = np.arange(descriptor.shape.checked_element_count, dtype=np.float32).reshape(
                shape
            )
            gradient = (
                np.remainder(ordinal + np.float32(descriptor_number), np.float32(31.0))
                - np.float32(15.0)
            ) / np.float32(16.0)
        else:
            parameter = np.zeros(shape, dtype=np.float32)
            gradient = np.zeros(shape, dtype=np.float32)
            if name == "output_projection.weight":
                parameter.reshape(-1)[:2] = np.asarray((1.0, -2.0), dtype=np.float32)
                gradient.reshape(-1)[:2] = np.asarray((0.5, -0.25), dtype=np.float32)
        parameters[name] = parameter
        gradients[name] = gradient
        parameter_views.append(_view(parameter, anchor))
        gradient_views.append(_view(gradient, anchor))
    return (
        FixedParameterSource(views=tuple(parameter_views)),
        FixedGradientSource(
            configuration.configuration_sha256,
            "batch_optimizer_physical_first",
            views=tuple(gradient_views),
        ),
        parameters,
        gradients,
    )


def _canonical_configurations(
    configuration: AdmittedConfiguration,
) -> tuple[CanonicalModelConfiguration, CanonicalOptimizerConfiguration]:
    model = configuration.model_configuration
    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    return (
        CanonicalModelConfiguration(
            input_width=model.input_width,
            model_width=model.model_width,
            intermediate_width=model.intermediate_width,
            block_count=model.block_count,
            output_width=model.output_width,
            rms_epsilon=model.rms_epsilon,
            output_bias=model.output_bias,
        ),
        CanonicalOptimizerConfiguration(
            optimizer_variant=optimizer.optimizer_variant.value,
            learning_rate=optimizer.learning_rate,
            beta_one=optimizer.beta_one,
            beta_two=optimizer.beta_two,
            optimizer_epsilon=optimizer.optimizer_epsilon,
            weight_decay=optimizer.weight_decay,
            variant_payload=OptimizerVariantPayload(),
        ),
    )


def _canonical_step(
    configuration: AdmittedConfiguration,
    parameters: Mapping[str, FloatArray],
    gradients: Mapping[str, FloatArray],
    state: CanonicalOptimizerState | None = None,
    *,
    freeze_selection: FreezeSelection = ALL_COHORTS_ACTIVE,
) -> CanonicalOptimizerStepResult:
    model, optimizer = _canonical_configurations(configuration)
    current_state = (
        canonical_create_state(
            graph_configuration=model,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
        )
        if state is None
        else state
    )
    return canonical_apply_step(
        graph_configuration=model,
        optimizer_configuration=optimizer,
        request=CanonicalStepRequest(
            parameter_registry=parameters,
            gradient_registry=CanonicalGradientRegistry(
                entries=gradients,
                source_parameter_generation_id=current_state.parameter_generation_id,
            ),
            optimizer_state=current_state,
            freeze_selection=freeze_selection,
            phase_context=OptimizerOnlyContext(),
        ),
    )


def _array(view: TensorView) -> FloatArray:
    # Canonical TensorView admission requires independently owned NumPy storage,
    # not a Torch terminal base retained by numpy()/asarray(). Preserve FP32 words.
    return np.array(
        torch_backend.logical_tensor(view).detach().cpu().numpy(),
        dtype=np.float32,
        order="C",
        copy=True,
    )


def _mapping(result: OptimizerStepResult) -> dict[str, FloatArray]:
    return {
        binding.descriptor.name.canonical_name: _array(binding.tensor_view)
        for binding in result.parameters.bindings
    }


def _assert_state_matches_canonical(
    actual: OptimizerState,
    expected: CanonicalOptimizerState,
) -> None:
    assert actual.cohort_ages.update_count == expected.cohort_ages.update_count
    np.testing.assert_array_equal(
        _array(actual.cohort_ages.first_beta_product.tensor_view),
        expected.cohort_ages.first_beta_product,
    )
    np.testing.assert_array_equal(
        _array(actual.cohort_ages.second_beta_product.tensor_view),
        expected.cohort_ages.second_beta_product,
    )
    payload = expected.payload
    for parameter in actual.parameter_states:
        name = parameter.descriptor.name.canonical_name
        for actual_moment, expected_mapping in (
            (parameter.first_moment, payload.first_moment),
            (parameter.second_moment, payload.second_moment),
        ):
            expected_moment = expected_mapping[name]
            if type(actual_moment) is Binary32MomentState:
                assert isinstance(expected_moment, np.ndarray)
                np.testing.assert_array_equal(
                    _array(actual_moment.values.tensor_view), expected_moment
                )
            else:
                assert type(actual_moment) is BlockwiseQ8MomentState
                assert type(expected_moment) is BlockwiseMomentEncoding
                actual_codes = torch_backend.logical_tensor(actual_moment.moment_code.tensor_view)
                np.testing.assert_array_equal(
                    actual_codes.detach().cpu().numpy(), expected_moment.moment_code
                )
                np.testing.assert_array_equal(
                    _array(actual_moment.moment_scale.tensor_view),
                    expected_moment.moment_scale,
                )


class _FailAfterTwoPrograms:
    def __init__(self) -> None:
        self._delegate = TorchOptimizerStepDeviceOperations()
        self.calls = 0

    def execute_optimizer_program(
        self,
        request: OptimizerProgramRequest,
    ) -> ExecutedOptimizerProgramReceipt:
        self.calls += 1
        if self.calls == 3:
            raise OptimizerDeviceOperationError("injected late optimizer program failure")
        return self._delegate.execute_optimizer_program(request)


class WhenAdamW32RunsOnTheSelectedGpu:
    def should_match_the_canonical_first_step_known_answer(self) -> None:
        # Given: an asymmetric parameter/gradient KAT in a complete resident registry
        configuration = optimizer_configuration(
            OptimizerVariant.ADAMW32,
            OptimizerFixtureSettings(
                input_width=1,
                model_width=2,
                intermediate_width=1,
                output_width=1,
                output_bias=False,
                batch_size=1,
                learning_rate=0.01,
                beta_one=0.9,
                beta_two=0.999,
                optimizer_epsilon=1.0e-8,
                weight_decay=0.1,
            ),
        )
        anchor = require_gpu_anchor()
        parameters, gradients, host_parameters, host_gradients = _source_mappings(
            configuration,
            anchor,
            hybrid_pattern=False,
        )
        state = create_state(configuration, parameters, TorchOptimizerDeviceOperations())
        expected = _canonical_step(configuration, host_parameters, host_gradients)

        # When: the engine executes its statically named project-owned Triton programs
        result = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=parameters,
                gradient_source=gradients,
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            TorchOptimizerStepDeviceOperations(),
        )

        # Then: every resident output matches the independent canonical first-step result
        for name, actual in _mapping(result).items():
            np.testing.assert_array_equal(actual, expected.parameter_registry[name])
        _assert_state_matches_canonical(result.optimizer_state, expected.optimizer_state)
        output_bits = _mapping(result)["output_projection.weight"].view(np.uint32).reshape(-1)
        assert tuple(int(value) for value in output_bits) == (0x3F7D2F1B, 0xBFFE76C9)


class WhenHybridBlockwiseAdamWRunsOnTheSelectedGpu:
    def should_match_canonical_parameters_and_exact_persisted_q8_after_two_steps(self) -> None:
        # Given: q8-eligible matrices with asymmetric values and a fresh resident Hybrid state
        configuration = optimizer_configuration(
            OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
            OptimizerFixtureSettings(
                input_width=64,
                model_width=64,
                intermediate_width=64,
                output_width=64,
                learning_rate=0.125,
                beta_one=0.5,
                beta_two=0.25,
                optimizer_epsilon=0.125,
                weight_decay=0.0,
            ),
        )
        anchor = require_gpu_anchor()
        parameters, gradients, host_parameters, host_gradients = _source_mappings(
            configuration,
            anchor,
            hybrid_pattern=True,
        )
        state = create_state(configuration, parameters, TorchOptimizerDeviceOperations())
        expected_first = _canonical_step(configuration, host_parameters, host_gradients)

        # When: lossy stored moments feed a second complete all-active apply
        first = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=parameters,
                gradient_source=gradients,
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            TorchOptimizerStepDeviceOperations(),
        )
        for name, actual in _mapping(first).items():
            np.testing.assert_array_equal(actual, expected_first.parameter_registry[name])
        _assert_state_matches_canonical(first.optimizer_state, expected_first.optimizer_state)
        second_parameters = FixedParameterSource(
            generation_id=first.parameters.parameter_generation_id,
            views=tuple(binding.tensor_view for binding in first.parameters.bindings),
        )
        second_gradients = FixedGradientSource(
            configuration.configuration_sha256,
            "batch_optimizer_physical_second",
            first.parameters.parameter_generation_id,
            gradients.views,
        )
        second = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=second_parameters,
                gradient_source=second_gradients,
                optimizer_state=first.optimizer_state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            TorchOptimizerStepDeviceOperations(),
        )
        expected_second = _canonical_step(
            configuration,
            expected_first.parameter_registry,
            host_gradients,
            expected_first.optimizer_state,
        )

        # Then: logical ages/q8 state and parameters all agree after each resident apply
        _assert_state_matches_canonical(second.optimizer_state, expected_second.optimizer_state)
        for name, actual in _mapping(second).items():
            np.testing.assert_array_equal(actual, expected_second.parameter_registry[name])


class WhenAResidentOptimizerTransactionFails:
    def should_leave_inputs_unmodified_without_parameter_or_gradient_offload(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a physical generation and a late failure after two real device programs complete
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        anchor = require_gpu_anchor()
        parameters, gradients, _host_parameters, _host_gradients = _source_mappings(
            configuration,
            anchor,
            hybrid_pattern=False,
        )
        state = create_state(configuration, parameters, TorchOptimizerDeviceOperations())
        binary_moment_views: list[TensorView] = []
        for parameter in state.parameter_states:
            assert type(parameter.first_moment) is Binary32MomentState
            assert type(parameter.second_moment) is Binary32MomentState
            binary_moment_views.extend(
                (
                    parameter.first_moment.values.tensor_view,
                    parameter.second_moment.values.tensor_view,
                )
            )
        borrowed = (
            *parameters.views,
            *gradients.views,
            *binary_moment_views,
            state.cohort_ages.first_beta_product.tensor_view,
            state.cohort_ages.second_beta_product.tensor_view,
        )
        versions = tuple(torch_backend.mutation_version(view) for view in borrowed)
        failing = _FailAfterTwoPrograms()
        monkeypatch.setattr(
            torch_backend,
            "iter_tensor_payload_bits",
            lambda *_arguments: (_ for _ in ()).throw(AssertionError("payload offload")),
        )

        # When: the third program refuses after real GPU candidates already exist
        with pytest.raises(OptimizerStateError) as captured:
            apply_step(
                configuration,
                OptimizerStepRequest(
                    parameter_source=parameters,
                    gradient_source=gradients,
                    optimizer_state=state,
                    freeze_selection=ALL_COHORTS_ACTIVE,
                ),
                failing,
            )

        # Then: only candidates are abandoned and every borrowed resident tensor remains reusable
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert failing.calls == 3
        assert tuple(torch_backend.mutation_version(view) for view in borrowed) == versions
        retry = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=parameters,
                gradient_source=gradients,
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            TorchOptimizerStepDeviceOperations(),
        )
        assert retry.optimizer_state.cohort_ages.update_count == 1
