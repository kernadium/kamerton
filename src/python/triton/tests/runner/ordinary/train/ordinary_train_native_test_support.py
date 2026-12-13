"""Existing CPU structural program receipts at the whole native training test boundary."""

import pytest
import torch
from kamerton_canonical.optimizer.state_persistence.state_artifact import payload_identity
from python_producer_versions_test_support import synthetic_producer_versions

from kamerton_triton import engine, optimizer
from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.optimizer_device_adapter import ParameterRegistrySource
from kamerton_triton._internal.optimizer_step_adapter import GradientRegistrySource
from kamerton_triton.configuration import NumericDataType, plan_parameter_shapes
from kamerton_triton.engine import _owned_tensor
from kamerton_triton.engine.parameters.gradient_registry import _GradientRegistryCandidate
from kamerton_triton.kernels import KernelExecutionScope
from kamerton_triton.runner._producer_identity import ProducerFacts
from kamerton_triton.runner.training import ordinary_train_step
from kamerton_triton.runner.training._train_admission import TrainingAdmission
from kamerton_triton.runner.training._train_execution import NativeTrainingPublication
from kamerton_triton.runner.training._train_inputs import TrainingInputs
from kamerton_triton.runner.training.training_step import TrainingStepResult
from tests.optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedOptimizerProgramOperations,
)
from tests.random_number_generation.parameter_initialization_test_support import torch_engine_device


def structural_training(
    admission: TrainingAdmission,
    inputs: TrainingInputs,
) -> NativeTrainingPublication:
    """No model/optimizer math: materialize typed structural owners through existing ports."""

    configuration = admission.configuration
    plan = plan_parameter_shapes(configuration.model_configuration)
    anchor = torch_backend.admit_contiguous_tensor(torch.empty((1,), dtype=torch.float32))
    views = tuple(
        torch_backend.admit_contiguous_tensor(torch.ones(item.shape.dimensions)) for item in plan
    )
    parameters = engine.ParameterRegistry._create(
        plan, views, inputs.parameters.parameter_generation_id, torch_engine_device(anchor)
    )
    operations = FixedDeviceOperations()
    loaded = optimizer.load_state(
        configuration,
        ParameterRegistrySource(parameters),
        inputs.optimizer_payloads,
        payload_identity(inputs.payloads["optimizer_state"]),
        operations,
    )
    gradients = engine.GradientRegistry._create(
        parameters,
        tuple(
            _GradientRegistryCandidate(
                item.name.canonical_name,
                torch_backend.admit_contiguous_tensor(torch.full(item.shape.dimensions, 0.25)),
            )
            for item in plan
        ),
        views,
        configuration.configuration_sha256,
        KernelExecutionScope(inputs.batch_identity, inputs.parameters.parameter_generation_id),
    )
    applied = optimizer.apply_step(
        configuration,
        optimizer.OptimizerStepRequest(
            parameter_source=ParameterRegistrySource(parameters),
            gradient_source=GradientRegistrySource(gradients),
            optimizer_state=loaded.optimizer_state,
            freeze_selection=inputs.freeze_selection,
        ),
        FixedOptimizerProgramOperations(),
    )
    next_parameters = engine.ParameterRegistry._create(
        plan,
        tuple(binding.tensor_view for binding in applied.parameters.bindings),
        applied.parameters.parameter_generation_id,
        torch_engine_device(anchor),
    )
    dtype = _storage_dtype(admission)
    result = TrainingStepResult._create(
        torch_backend.admit_contiguous_tensor(torch.full((2, 2), 0.25, dtype=dtype)),
        engine.BackwardResult._create(
            torch_backend.admit_contiguous_tensor(torch.tensor(0.5)),
            torch_backend.admit_contiguous_tensor(torch.full((2, 3), 0.125, dtype=dtype)),
            gradients,
            configuration,
            _owned_tensor.BorrowedTensorEpoch.capture(views, parameters.device_operations),
        ),
        inputs.parameters.parameter_generation_id,
        next_parameters,
        applied.optimizer_state,
    )
    payload, artifact = engine.capture_state(configuration, next_parameters)
    dumped = optimizer.dump_state(
        configuration,
        ParameterRegistrySource(next_parameters),
        optimizer.OptimizerStateAndLedger(
            optimizer_state=applied.optimizer_state,
            neuron_reset_generation_ledger=loaded.neuron_reset_generation_ledger,
        ),
        operations,
    )
    return NativeTrainingPublication(result, payload, artifact, dumped)


def _storage_dtype(admission: TrainingAdmission) -> torch.dtype:
    return (
        torch.bfloat16
        if admission.configuration.execution_configuration.storage_data_type is NumericDataType.BF16
        else torch.float32
    )


def install_structural_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Marked test-only facts and CPU owners are not real producer or device evidence."""

    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(_owned_tensor, "contains_nonfinite_float", lambda _views: False)
    monkeypatch.setattr(ordinary_train_step, "execute_native_training", structural_training)
    monkeypatch.setattr(
        ordinary_train_step,
        "producer_facts",
        lambda: ProducerFacts(
            {"test_only_structural_boundary": True},
            synthetic_producer_versions(),
        ),
    )
