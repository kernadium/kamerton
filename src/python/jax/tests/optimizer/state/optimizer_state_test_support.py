"""Typed fixtures for python_jax optimizer-state construction and apply tests."""

import hashlib
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from engine.parameters.initialization_test_support import initialize_for_test
from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
    WorkloadConfiguration,
)
from kamerton_python_test_support.optimizer_inventory import (
    PARAMETER_GENERATION_ID as _SHARED_PARAMETER_GENERATION_ID,
)
from kamerton_python_test_support.optimizer_inventory import (
    OptimizerFixtureSettings as _SharedOptimizerFixtureSettings,
)

from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import (
    OptimizerVariant,
    ParameterShapePlan,
    serialize_configuration,
)
from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.engine import ParameterRegistry
from kamerton_jax.optimizer.errors import OptimizerDeviceOperationError
from kamerton_jax.optimizer.ports import (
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
from kamerton_jax.optimizer.program_ports import (
    AdamW32ParameterRequest,
    AdvanceCohortProductsRequest,
    ExecutedOptimizerProgramReceipt,
    HybridBlockwiseParameterRequest,
    OptimizerProgramRequest,
    _complete_optimizer_program,
)
from kamerton_jax.optimizer.state import OptimizerStateTensor

PARAMETER_GENERATION_ID = _SHARED_PARAMETER_GENERATION_ID
OptimizerFixtureSettings = _SharedOptimizerFixtureSettings


def optimizer_configuration(
    optimizer_variant: OptimizerVariant | str,
    settings: OptimizerFixtureSettings | None = None,
) -> ConfigurationRecord:
    """Build one exact training configuration with adjustable matrix extent."""

    settings = OptimizerFixtureSettings() if settings is None else settings
    return ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=ModelConfiguration(
            input_width=settings.input_width,
            model_width=settings.model_width,
            intermediate_width=settings.intermediate_width,
            block_count=settings.block_count,
            output_width=settings.output_width,
            output_bias=settings.output_bias,
            rms_epsilon=1.0e-6,
        ),
        workload_configuration=WorkloadConfiguration(
            batch_size=settings.batch_size, loss_identity="mean_squared_error"
        ),
        optimizer_configuration=OptimizerConfiguration(
            optimizer_variant=OptimizerVariant(optimizer_variant).wire_value,
            learning_rate=settings.learning_rate,
            beta_one=settings.beta_one,
            beta_two=settings.beta_two,
            optimizer_epsilon=settings.optimizer_epsilon,
            weight_decay=settings.weight_decay,
            variant_payload=OptimizerVariantPayload(),
        ),
        execution_configuration=ExecutionConfiguration(
            engine_id="python_jax",
            backend_id="gpu_jax",
            provider_id="project_owned_jax",
            configuration_id="optimizer_state_test",
            target_id="gpu",
            device_id="hip_gpu0",
            master_dtype="fp32",
            compute_dtype="fp32",
            accumulation_dtype="fp32",
            storage_dtype="fp32",
            materialization_permission="none",
        ),
    )


def graph_only_configuration() -> ConfigurationRecord:
    """Return the same graph without an optimizer configuration."""

    return replace(
        optimizer_configuration("adamw32"),
        optimizer_configuration=None,
    )


def initialize_optimizer_for_test(
    configuration: ConfigurationRecord, anchor: TensorView
) -> ParameterRegistry:
    """Keep the optimizer fixture's seed zero separate from its workload."""

    return initialize_for_test(replace(configuration, workload_configuration=None), anchor)


def _fixture_view(shape: tuple[int, ...], dtype: ElementDataType) -> TensorView:
    if dtype is ElementDataType.FP32:
        values = np.zeros(shape, dtype=np.float32)
    elif dtype is ElementDataType.UINT8:
        values = np.zeros(shape, dtype=np.uint8)
    else:
        raise AssertionError("fixed test port only receives operative fresh-state dtypes")
    return jax_backend.admit_host_array(values)


def _step_output_view(
    role: str,
    shape: tuple[int, ...],
    dtype: ElementDataType,
) -> TensorView:
    if dtype is ElementDataType.UINT8:
        fill = 127 if role == "first_moment_code" else 0
        values = np.full(shape, fill, dtype=np.uint8)
    elif dtype is ElementDataType.FP32:
        float_fill = np.float32(0.5 if role.endswith("beta_product") else 0.0)
        values = np.full(shape, float_fill, dtype=np.float32)
    else:
        raise AssertionError("fixed update port only receives optimizer storage dtypes")
    return jax_backend.admit_host_array(values)


@dataclass(slots=True)
class FixedParameterSource:
    """Return one complete fixture snapshot through the backend-free port."""

    generation_id: str = PARAMETER_GENERATION_ID
    omit_last: bool = False
    calls: int = 0
    views: tuple[TensorView, ...] = ()

    def snapshot(self, parameter_plan: ParameterShapePlan) -> OptimizerParameterSnapshot:
        self.calls += 1
        if not self.views:
            self.views = tuple(
                _fixture_view(descriptor.shape.dimensions, ElementDataType.FP32)
                for descriptor in parameter_plan
            )
        bindings = tuple(
            OptimizerParameterBinding(descriptor, view)
            for descriptor, view in zip(parameter_plan, self.views, strict=True)
        )
        if self.omit_last:
            bindings = bindings[:-1]
        return OptimizerParameterSnapshot(
            self.generation_id,
            bindings,
        )


@dataclass(slots=True)
class FixedGradientSource:
    """Return one complete transaction-bound fixture gradient snapshot."""

    configuration: ConfigurationRecord
    generation_id: str = PARAMETER_GENERATION_ID
    batch_identity: str = "optimizer_step_batch"
    configuration_sha256: str | None = None
    omit_last: bool = False
    calls: int = 0
    views: tuple[TensorView, ...] = ()

    def snapshot(self, parameter_plan: ParameterShapePlan) -> OptimizerGradientSnapshot:
        self.calls += 1
        if not self.views:
            self.views = tuple(
                jax_backend.admit_host_array(
                    np.full(descriptor.shape.dimensions, np.float32(0.25), dtype=np.float32)
                )
                for descriptor in parameter_plan
            )
        bindings = tuple(
            OptimizerParameterBinding(descriptor, view)
            for descriptor, view in zip(parameter_plan, self.views, strict=True)
        )
        if self.omit_last:
            bindings = bindings[:-1]
        payload = serialize_configuration(self.configuration)
        digest = self.configuration_sha256 or hashlib.sha256(payload).hexdigest()
        return OptimizerGradientSnapshot(
            digest,
            self.batch_identity,
            self.generation_id,
            bindings,
        )


@dataclass(slots=True)
class FixedStepDeviceOperations:
    """Return fresh exact update receipts with one optional late failure."""

    fail_on_call: int | None = None
    alias_output_on_call: int | None = None
    requests: list[OptimizerProgramRequest] = field(default_factory=list)

    def execute_optimizer_transaction(
        self,
        products: AdvanceCohortProductsRequest,
        parameter_templates: tuple[AdamW32ParameterRequest | HybridBlockwiseParameterRequest, ...],
    ) -> tuple[ExecutedOptimizerProgramReceipt, ...]:
        """Synthetic host receipts only: preserve all original injected failures/aliases."""
        product_receipt = self._execute_host_program(products)
        views = product_receipt.tensor_views
        receipts = tuple(
            self._execute_host_program(
                replace(template, first_beta_product=views[0], second_beta_product=views[1])
            )
            for template in parameter_templates
        )
        return (product_receipt, *receipts)

    def _execute_host_program(
        self,
        request: OptimizerProgramRequest,
    ) -> ExecutedOptimizerProgramReceipt:
        self.requests.append(request)
        call_number = len(self.requests)
        if call_number == self.fail_on_call:
            raise OptimizerDeviceOperationError("injected update failure")
        views = tuple(
            _step_output_view(spec.role, spec.shape.dimensions, spec.element_dtype)
            for spec in request.output_specs
        )
        if call_number == self.alias_output_on_call:
            views = (request.input_views[0], *views[1:])
        return _complete_optimizer_program(request, views, views)


@dataclass(slots=True)
class FixedDeviceOperations:
    """Return exact test receipts with controllable late failures and aliasing."""

    fail_on_call: int | None = None
    corrupt_download_on: int | None = None
    fail_on_download: int | None = None
    fail_on_upload: int | None = None
    alias_second_call: bool = False
    alias_upload_on: int | None = None
    requests: list[MaterializeUniformViewRequest] = field(default_factory=list)
    download_requests: list[DownloadStateViewRequest] = field(default_factory=list)
    upload_requests: list[UploadStateViewRequest] = field(default_factory=list)
    _first_view: TensorView | None = None

    def materialize_fresh_uniform_view(
        self,
        request: MaterializeUniformViewRequest,
    ) -> MaterializedUniformViewReceipt:
        self.requests.append(request)
        call_number = len(self.requests)
        if call_number == self.fail_on_call:
            raise OptimizerDeviceOperationError("injected allocation failure")
        if self.alias_second_call and call_number == 2:
            assert self._first_view is not None
            view = self._first_view
        else:
            view = _filled_view(request)
        if call_number == 1:
            self._first_view = view
        return _complete_uniform_view(request, view, view)

    def download_explicit_state_view(
        self,
        request: DownloadStateViewRequest,
    ) -> DownloadedStateViewReceipt:
        """Copy exact fixture storage or inject one bounded download failure."""

        self.download_requests.append(request)
        if len(self.download_requests) == self.fail_on_download:
            raise OptimizerDeviceOperationError("injected download failure")
        values = np.asarray(jax_backend.copy_to_host(request.tensor_view))
        if request.element_dtype is ElementDataType.FP32:
            values = values.astype("<f4", copy=False)
        elif request.element_dtype is ElementDataType.UINT8:
            values = values.astype(np.uint8, copy=False)
        payload = values.tobytes(order="C")
        if len(self.download_requests) == self.corrupt_download_on:
            payload = b"\x00\x00\x80\x7f" + payload[4:]
        return _complete_download(request, payload)

    def upload_authenticated_state_view(
        self,
        request: UploadStateViewRequest,
    ) -> UploadedStateViewReceipt:
        """Copy exact fixture bytes or inject one bounded upload failure."""

        self.upload_requests.append(request)
        call_number = len(self.upload_requests)
        if call_number == self.fail_on_upload:
            raise OptimizerDeviceOperationError("injected upload failure")
        view = (
            request.device_anchor
            if call_number == self.alias_upload_on
            else _uploaded_view(request)
        )
        return _complete_upload(request, view, view)


def _filled_view(request: MaterializeUniformViewRequest) -> TensorView:
    shape = request.shape.dimensions
    if request.element_dtype is ElementDataType.FP32:
        storage = np.full(shape, request.fill_storage_bits, dtype=np.uint32)
        values = storage.view(np.float32)
    elif request.element_dtype is ElementDataType.UINT8:
        values = np.full(shape, request.fill_storage_bits, dtype=np.uint8)
    else:
        raise AssertionError("fixed test port only receives operative fresh-state dtypes")
    return jax_backend.admit_host_array(values)


def _uploaded_view(request: UploadStateViewRequest) -> TensorView:
    shape = request.shape.dimensions
    if request.element_dtype is ElementDataType.FP32:
        values = np.frombuffer(request.payload, dtype="<f4").reshape(shape).copy()
    elif request.element_dtype is ElementDataType.UINT8:
        values = np.frombuffer(request.payload, dtype=np.uint8).reshape(shape).copy()
    else:
        raise AssertionError("fixed test port only receives operative persisted-state dtypes")
    return jax_backend.admit_host_array(values)


def tensor_bits(state_tensor: OptimizerStateTensor) -> tuple[int, ...]:
    """Read exact state storage at a test-only inspection boundary."""

    values = np.asarray(jax_backend.copy_to_host(state_tensor.tensor_view))
    if state_tensor.element_dtype is ElementDataType.FP32:
        values = values.view(np.uint32)
    elif state_tensor.element_dtype is not ElementDataType.UINT8:
        raise AssertionError("test inspection supports only fresh optimizer storage")
    return tuple(int(value) for value in values.flat)


type FailureSite = Literal["allocation", "completion"]


def checkpoint_configuration(variant: OptimizerVariant | str) -> ConfigurationRecord:
    """Return the original binary32 or one-block-Q8 checkpoint fixture dimensions."""

    settings = (
        None
        if variant == "adamw32"
        else OptimizerFixtureSettings(
            input_width=64,
            model_width=64,
            intermediate_width=1,
            output_width=1,
        )
    )
    return optimizer_configuration(variant, settings)
