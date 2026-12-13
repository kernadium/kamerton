"""Typed host and device fixtures for optimizer-state construction tests."""

import hashlib
from dataclasses import dataclass, field

import torch
from kamerton_python_test_support.optimizer_inventory import (
    PARAMETER_GENERATION_ID as _SHARED_PARAMETER_GENERATION_ID,
)
from kamerton_python_test_support.optimizer_inventory import (
    OptimizerFixtureSettings as _SharedOptimizerFixtureSettings,
)

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ConfigurationRecord,
    ExecutionConfiguration,
    LossIdentity,
    ModelConfiguration,
    NumericDataType,
    OptimizerConfiguration,
    OptimizerVariant,
    ParameterShapePlan,
    WorkloadConfiguration,
    parse_configuration,
    serialize_configuration,
)
from kamerton_triton.data_type import ElementDataType, NormalizedLayoutTransform, TensorView
from kamerton_triton.optimizer.errors import OptimizerDeviceOperationError
from kamerton_triton.optimizer.ports import (
    DownloadedStateViewReceipt,
    DownloadStateViewRequest,
    MaterializedUniformViewReceipt,
    MaterializeUniformViewRequest,
    OptimizerGradientSnapshot,
    OptimizerParameterBinding,
    OptimizerParameterSnapshot,
    UploadedStateViewReceipt,
    UploadStateViewRequest,
    _complete_download,
    _complete_uniform_view,
    _complete_upload,
)
from kamerton_triton.optimizer.program_ports import (
    ExecutedOptimizerProgramReceipt,
    OptimizerProgramRequest,
    _complete_optimizer_program,
)
from kamerton_triton.optimizer.state import OptimizerStateTensor

PARAMETER_GENERATION_ID = _SHARED_PARAMETER_GENERATION_ID


@dataclass(frozen=True, slots=True)
class OptimizerFixtureSettings(_SharedOptimizerFixtureSettings):
    """Group adjustable model and optimizer values for focused test fixtures."""

    loss_identity: LossIdentity = LossIdentity.MEAN_SQUARED_ERROR


def optimizer_configuration(
    optimizer_variant: OptimizerVariant,
    settings: OptimizerFixtureSettings | None = None,
) -> AdmittedConfiguration:
    """Build one authenticated training configuration with adjustable matrix extent."""

    settings = OptimizerFixtureSettings() if settings is None else settings
    model = ModelConfiguration(
        input_width=settings.input_width,
        model_width=settings.model_width,
        intermediate_width=settings.intermediate_width,
        block_count=settings.block_count,
        output_width=settings.output_width,
        output_bias=settings.output_bias,
        rms_epsilon=1.0e-6,
    )
    optimizer = OptimizerConfiguration(
        optimizer_variant=optimizer_variant,
        learning_rate=settings.learning_rate,
        beta_one=settings.beta_one,
        beta_two=settings.beta_two,
        optimizer_epsilon=settings.optimizer_epsilon,
        weight_decay=settings.weight_decay,
    )
    execution = ExecutionConfiguration(
        engine_id="triton",
        backend_id="torch_rocm",
        provider_id="project_triton",
        configuration_id="optimizer_state_test",
        target_id="gfx1151",
        device_id="test_gpu",
        master_data_type=NumericDataType.FP32,
        compute_data_type=NumericDataType.FP32,
        accumulation_data_type=NumericDataType.FP32,
        storage_data_type=NumericDataType.FP32,
        materialization_permission="forbid",
    )
    payload = serialize_configuration(
        ConfigurationRecord(
            model,
            optimizer,
            execution,
            WorkloadConfiguration(settings.batch_size, settings.loss_identity),
        )
    )
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def graph_only_configuration() -> AdmittedConfiguration:
    """Return an authenticated graph-only document for typed refusal tests."""

    training = optimizer_configuration(OptimizerVariant.ADAMW32)
    record = ConfigurationRecord(
        training.model_configuration,
        None,
        training.execution_configuration,
        training.workload_configuration,
    )
    payload = serialize_configuration(record)
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _cpu_view(shape: tuple[int, ...], dtype: ElementDataType) -> TensorView:
    torch_dtype = {
        ElementDataType.FP32: torch.float32,
        ElementDataType.BF16: torch.bfloat16,
        ElementDataType.UINT8: torch.uint8,
    }[dtype]
    tensor = torch.empty(shape, dtype=torch_dtype, device="cpu")
    return torch_backend.admit_tensor(tensor, NormalizedLayoutTransform.identity(len(shape)))


@dataclass(slots=True)
class FixedParameterSource:
    """Return a complete CPU-backed snapshot through the backend-free source port."""

    generation_id: str = PARAMETER_GENERATION_ID
    calls: int = 0
    views: tuple[TensorView, ...] = ()

    def snapshot(self, parameter_plan: ParameterShapePlan) -> OptimizerParameterSnapshot:
        self.calls += 1
        if not self.views:
            self.views = tuple(
                _cpu_view(descriptor.shape.dimensions, ElementDataType.FP32)
                for descriptor in parameter_plan
            )
        return OptimizerParameterSnapshot(
            self.generation_id,
            tuple(
                OptimizerParameterBinding(descriptor, view)
                for descriptor, view in zip(parameter_plan, self.views, strict=True)
            ),
        )


@dataclass(slots=True)
class FixedDeviceOperations:
    """Materialize exact CPU test receipts with controllable atomic failures."""

    fail_on_call: int | None = None
    alias_second_call: bool = False
    requests: list[MaterializeUniformViewRequest] = field(default_factory=list)
    download_requests: list[DownloadStateViewRequest] = field(default_factory=list)
    upload_requests: list[UploadStateViewRequest] = field(default_factory=list)
    fail_on_download: int | None = None
    fail_on_upload: int | None = None
    alias_upload_on: int | None = None
    _first_tensor: torch.Tensor | None = None

    def materialize_fresh_uniform_view(
        self,
        request: MaterializeUniformViewRequest,
    ) -> MaterializedUniformViewReceipt:
        self.requests.append(request)
        call_number = len(self.requests)
        if call_number == self.fail_on_call:
            raise OptimizerDeviceOperationError("injected allocation failure")
        if self.alias_second_call and call_number == 2:
            assert self._first_tensor is not None
            tensor = self._first_tensor
        else:
            tensor = torch_backend.allocate_tensor(
                request.device_anchor,
                request.shape.dimensions,
                request.element_dtype,
            )
            storage = torch_backend.unsigned_storage_view(tensor, request.element_dtype)
            storage.fill_(request.fill_storage_bits)
        self._first_tensor = tensor if call_number == 1 else self._first_tensor
        view = torch_backend.admit_contiguous_tensor(tensor)
        return _complete_uniform_view(request, view, tensor)

    def download_explicit_state_view(
        self,
        request: DownloadStateViewRequest,
    ) -> DownloadedStateViewReceipt:
        """Capture exact CPU fixture bytes or inject one bounded transfer failure."""

        self.download_requests.append(request)
        if len(self.download_requests) == self.fail_on_download:
            raise OptimizerDeviceOperationError("injected download failure")
        tensor = torch_backend.logical_tensor(request.tensor_view)
        storage = torch_backend.unsigned_storage_view(tensor, request.element_dtype)
        payload = bytes(storage.view(torch.uint8).reshape(-1).cpu().numpy().tobytes(order="C"))
        return _complete_download(request, payload)

    def upload_authenticated_state_view(
        self,
        request: UploadStateViewRequest,
    ) -> UploadedStateViewReceipt:
        """Materialize exact CPU fixture bytes or inject one bounded transfer failure."""

        self.upload_requests.append(request)
        call_number = len(self.upload_requests)
        if call_number == self.fail_on_upload:
            raise OptimizerDeviceOperationError("injected upload failure")
        if call_number == self.alias_upload_on:
            tensor = torch_backend.logical_tensor(request.device_anchor)
        else:
            host_bytes = torch.frombuffer(bytearray(request.payload), dtype=torch.uint8)
            tensor = torch_backend.allocate_tensor(
                request.device_anchor,
                request.shape.dimensions,
                request.element_dtype,
            )
            storage = torch_backend.unsigned_storage_view(tensor, request.element_dtype)
            storage.view(torch.uint8).reshape(-1).copy_(host_bytes)
        view = torch_backend.admit_contiguous_tensor(tensor)
        return _complete_upload(request, view, tensor)


@dataclass(slots=True)
class FixedGradientSource:
    """Return complete CPU-backed gradients with an explicit consumed transaction scope."""

    configuration_sha256: str
    batch_identity: str
    source_generation_id: str = PARAMETER_GENERATION_ID
    views: tuple[TensorView, ...] = ()

    def snapshot(self, parameter_plan: ParameterShapePlan) -> OptimizerGradientSnapshot:
        if not self.views:
            self.views = tuple(
                _cpu_view(descriptor.shape.dimensions, ElementDataType.FP32)
                for descriptor in parameter_plan
            )
        return OptimizerGradientSnapshot(
            self.configuration_sha256,
            self.batch_identity,
            self.source_generation_id,
            tuple(
                OptimizerParameterBinding(descriptor, view)
                for descriptor, view in zip(parameter_plan, self.views, strict=True)
            ),
        )


@dataclass(slots=True)
class FixedOptimizerProgramOperations:
    """Complete fresh structural receipts without duplicating optimizer arithmetic."""

    fail_on_call: int | None = None
    alias_on_call: int | None = None
    requests: list[OptimizerProgramRequest] = field(default_factory=list)

    def execute_optimizer_program(
        self,
        request: OptimizerProgramRequest,
    ) -> ExecutedOptimizerProgramReceipt:
        self.requests.append(request)
        call_number = len(self.requests)
        if call_number == self.fail_on_call:
            raise OptimizerDeviceOperationError("injected optimizer-program failure")
        tensors: list[torch.Tensor] = []
        views: list[TensorView] = []
        for output_number, spec in enumerate(request.output_specs):
            if self.alias_on_call == call_number and output_number == 0:
                view = request.input_views[0]
                tensor = torch_backend.logical_tensor(view)
            else:
                torch_dtype = (
                    torch.float32 if spec.element_dtype is ElementDataType.FP32 else torch.uint8
                )
                if torch_dtype is torch.float32:
                    fill_value = 0.5
                elif spec.role == "first_moment_code":
                    fill_value = 0
                elif spec.role == "second_moment_code":
                    fill_value = 255
                else:
                    fill_value = 128
                tensor = torch.full(spec.shape.dimensions, fill_value, dtype=torch_dtype)
                view = torch_backend.admit_contiguous_tensor(tensor)
            tensors.append(tensor)
            views.append(view)
        return _complete_optimizer_program(request, tuple(views), tuple(tensors))


def tensor_bits(state_tensor: OptimizerStateTensor) -> tuple[int, ...]:
    """Read exact state bits at a test-only inspection boundary."""

    tensor = torch_backend.logical_tensor(state_tensor.tensor_view).reshape(-1)
    unsigned_dtype = (
        torch.uint32 if state_tensor.element_dtype is ElementDataType.FP32 else torch.uint8
    )
    return tuple(int(value) for value in tensor.view(unsigned_dtype).cpu().tolist())
