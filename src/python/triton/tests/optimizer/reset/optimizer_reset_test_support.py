"""Authenticated request and structural device fixtures for python_triton optimizer reset tests."""

from dataclasses import dataclass
from functools import partial

import torch
from kamerton_canonical.configuration import (
    ModelConfiguration as CanonicalModelConfiguration,
)
from kamerton_canonical.configuration import (
    ParameterShapePlan as CanonicalParameterShapePlan,
)
from kamerton_canonical.configuration import (
    parse_configuration as parse_canonical_configuration,
)
from kamerton_canonical.configuration import (
    plan_parameter_shapes as plan_canonical_parameter_shapes,
)
from kamerton_canonical.configuration import (
    validate_configuration as validate_canonical_configuration,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.ports import OptimizerResetMaterialProviderPort
from kamerton_python_test_support.reset_operations import (
    ACTION_IDENTITY,
    POLICY_IDENTITY,
    OptimizerResetRequestSpec,
    ResetOperationFields,
    build_optimizer_reset_request,
    record_reset_program,
)

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import AdmittedConfiguration
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.optimizer import OptimizerStateAndLedger, create_state
from kamerton_triton.optimizer.errors import OptimizerDeviceOperationError
from kamerton_triton.optimizer.ports import (
    DownloadedStateViewReceipt,
    DownloadStateViewRequest,
    MaterializedUniformViewReceipt,
    MaterializeUniformViewRequest,
    OptimizerParameterSource,
    UploadedStateViewReceipt,
    UploadStateViewRequest,
)
from kamerton_triton.optimizer.reset import OptimizerResetRequest
from kamerton_triton.optimizer.reset_program_ports import (
    ExecutedOptimizerResetProgramReceipt,
    OptimizerResetProgramRequest,
    _complete_optimizer_reset_program,
)
from kamerton_triton.runner.reset.optimizer_reset_material import optimizer_reset_material_provider
from tests.optimizer.persistence.optimizer_persistence_test_support import ledger_for
from tests.optimizer.state.optimizer_state_test_support import FixedDeviceOperations
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_record_for,
    reset_authority,
)


def current_state_and_ledger(
    configuration: AdmittedConfiguration,
    source: OptimizerParameterSource,
) -> OptimizerStateAndLedger:
    state = create_state(configuration, source, FixedDeviceOperations())
    return OptimizerStateAndLedger(
        optimizer_state=state,
        neuron_reset_generation_ledger=ledger_for(configuration),
    )


def _canonical_plan(
    configuration: AdmittedConfiguration,
) -> CanonicalParameterShapePlan:
    payload = configuration.serialize()
    parsed = parse_canonical_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=configuration.configuration_sha256,
    )
    return plan_canonical_parameter_shapes(
        validate_canonical_configuration(parsed).model_configuration
    )


def canonical_model_configuration(
    configuration: AdmittedConfiguration,
) -> CanonicalModelConfiguration:
    """Return the independently authenticated canonical model record."""

    payload = configuration.serialize()
    parsed = parse_canonical_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=configuration.configuration_sha256,
    )
    return validate_canonical_configuration(parsed).model_configuration


def reset_request(
    configuration: AdmittedConfiguration,
    parameter_generation_id: str,
    ledger: NeuronResetGenerationLedger,
    selected_coordinates: tuple[tuple[int, int], ...] = ((0, 1),),
) -> OptimizerResetRequest:
    """Build one exact authenticated reset request for the fixture configuration."""

    ledger_payload = encode_neuron_reset_generation_ledger(
        _canonical_plan(configuration),
        ledger,
    )
    return build_optimizer_reset_request(
        OptimizerResetRequest,
        OptimizerResetRequestSpec(
            configuration_digest=configuration.configuration_sha256,
            current_parameter_generation_id=parameter_generation_id,
            parameter_seed_identity=initialization_record_for(configuration).parameter_seed,
            selected_coordinates=selected_coordinates,
            ledger_payload=ledger_payload,
            ledger=ledger,
        ),
    )


def reset_material_provider(
    configuration: AdmittedConfiguration,
) -> OptimizerResetMaterialProviderPort:
    """Return python_triton's own deterministic reset-material provider for one config."""

    return optimizer_reset_material_provider(authority=reset_authority(configuration))


@dataclass(slots=True)
class FixedResetOperations(
    ResetOperationFields[FixedDeviceOperations, OptimizerResetProgramRequest]
):
    """Complete fresh structural reset receipts without copying numerical formulas."""

    def __post_init__(self) -> None:
        self.transfers = FixedDeviceOperations(fail_on_upload=self.fail_on_upload)

    @property
    def upload_requests(self) -> list[UploadStateViewRequest]:
        return self.transfers.upload_requests

    def materialize_fresh_uniform_view(
        self,
        request: MaterializeUniformViewRequest,
    ) -> MaterializedUniformViewReceipt:
        return self.transfers.materialize_fresh_uniform_view(request)

    def download_explicit_state_view(
        self,
        request: DownloadStateViewRequest,
    ) -> DownloadedStateViewReceipt:
        return self.transfers.download_explicit_state_view(request)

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
        tensors: list[torch.Tensor] = []
        views: list[TensorView] = []
        for output_number, spec in enumerate(request.output_specs):
            if call_number == self.alias_on_program and output_number == 0:
                view = request.input_views[0]
                tensor = torch_backend.logical_tensor(view)
            else:
                dtype = (
                    torch.uint8 if spec.element_dtype is ElementDataType.UINT8 else torch.float32
                )
                tensor = torch.zeros(spec.shape.dimensions, dtype=dtype)
                view = torch_backend.admit_contiguous_tensor(tensor)
            tensors.append(tensor)
            views.append(view)
        return _complete_optimizer_reset_program(request, tuple(views), tuple(tensors))


__all__ = [
    "ACTION_IDENTITY",
    "POLICY_IDENTITY",
    "FixedResetOperations",
    "canonical_model_configuration",
    "reset_material_provider",
    "reset_request",
]
