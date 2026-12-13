"""Authenticated request and structural fixtures for python_jax optimizer reset tests."""

import hashlib
from dataclasses import dataclass
from functools import partial

import numpy as np
from engine.parameters.initialization_authority_test_support import (
    initialization_record_for,
    reset_authority,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.ports import OptimizerResetMaterialProviderPort
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_material import (
    canonical_optimizer_reset_material_provider,
)
from kamerton_canonical.runner.protocol.initialization_record import encode_initialization_record
from kamerton_python_test_support.reset_operations import (
    ACTION_IDENTITY,
    POLICY_IDENTITY,
    OptimizerResetRequestSpec,
    ResetOperationFields,
    build_optimizer_reset_request,
    record_reset_program,
)

from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import (
    ConfigurationRecord,
    plan_parameter_shapes,
    serialize_configuration,
)
from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.optimizer import OptimizerResetRequest
from kamerton_jax.optimizer.errors import OptimizerDeviceOperationError
from kamerton_jax.optimizer.ports import (
    UploadedStateViewReceipt,
    UploadStateViewRequest,
)
from kamerton_jax.optimizer.reset_program_ports import (
    ExecutedOptimizerResetProgramReceipt,
    OptimizerResetProgramRequest,
    _complete_optimizer_reset_program,
)
from optimizer.state.optimizer_state_test_support import FixedDeviceOperations


def ledger_for(configuration: ConfigurationRecord) -> NeuronResetGenerationLedger:
    """Return the exact empty reset ledger used by one fixture generation."""

    payload = encode_initialization_record(initialization_record_for(configuration))
    return create_neuron_reset_generation_ledger_root(hashlib.sha256(payload).hexdigest())


def reset_request(
    configuration: ConfigurationRecord,
    parameter_generation_id: str,
    ledger: NeuronResetGenerationLedger,
    selected_coordinates: tuple[tuple[int, int], ...] = ((0, 1),),
) -> OptimizerResetRequest:
    """Build one exact authenticated reset request for the fixture configuration."""

    plan = plan_parameter_shapes(configuration.model_configuration)
    ledger_payload = encode_neuron_reset_generation_ledger(plan, ledger)
    configuration_payload = serialize_configuration(configuration)
    return build_optimizer_reset_request(
        OptimizerResetRequest,
        OptimizerResetRequestSpec(
            configuration_digest=hashlib.sha256(configuration_payload).hexdigest(),
            current_parameter_generation_id=parameter_generation_id,
            parameter_seed_identity=initialization_record_for(configuration).parameter_seed,
            selected_coordinates=selected_coordinates,
            ledger_payload=ledger_payload,
            ledger=ledger,
        ),
    )


def reset_material_provider(
    configuration: ConfigurationRecord,
) -> OptimizerResetMaterialProviderPort:
    """Return the shared deterministic reset-material provider for one config."""

    return canonical_optimizer_reset_material_provider(authority=reset_authority(configuration))


def _output_view(shape: tuple[int, ...], element_dtype: ElementDataType) -> TensorView:
    dtype = np.uint8 if element_dtype is ElementDataType.UINT8 else np.float32
    return jax_backend.admit_host_array(np.zeros(shape, dtype=dtype))


@dataclass(slots=True)
class FixedResetOperations(
    ResetOperationFields[FixedDeviceOperations, OptimizerResetProgramRequest]
):
    """Return structural receipts without copying engine numerical formulas."""

    def __post_init__(self) -> None:
        self.transfers = FixedDeviceOperations(fail_on_upload=self.fail_on_upload)

    @property
    def upload_requests(self) -> list[UploadStateViewRequest]:
        return self.transfers.upload_requests

    def upload_authenticated_state_view(
        self,
        request: UploadStateViewRequest,
    ) -> UploadedStateViewReceipt:
        self.events.append("upload")
        return self.transfers.upload_authenticated_state_view(request)

    def execute_optimizer_reset_program(
        self,
        request: OptimizerResetProgramRequest,
    ) -> ExecutedOptimizerResetProgramReceipt:
        call_number = record_reset_program(
            request,
            self.program_requests,
            self.events,
            self.fail_on_program,
            partial(OptimizerDeviceOperationError, "injected reset-program failure"),
        )
        views = tuple(
            request.input_views[0]
            if call_number == self.alias_on_program and output_number == 0
            else _output_view(spec.shape.dimensions, spec.element_dtype)
            for output_number, spec in enumerate(request.output_specs)
        )
        owners = tuple(jax_backend.logical_array(view) for view in views)
        return _complete_optimizer_reset_program(request, views, owners)


__all__ = [
    "ACTION_IDENTITY",
    "POLICY_IDENTITY",
    "FixedResetOperations",
    "ledger_for",
    "reset_material_provider",
    "reset_request",
]
