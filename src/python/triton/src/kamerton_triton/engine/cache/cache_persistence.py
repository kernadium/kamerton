"""Exact native cache capture and private restoration of fresh one-use graph authority."""

from struct import iter_unpack
from typing import Protocol

from kamerton_triton.configuration import AdmittedConfiguration, plan_parameter_shapes
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.kernels import KernelError, KernelErrorCode, KernelExecutionScope
from kamerton_triton.kernels.activation._activation_cache import create_swiglu_cache
from kamerton_triton.kernels.rms_norm._rms_norm_cache import create_cache
from kamerton_triton.tensorpack import TensorRecord

from .._configuration import reauthenticate_configuration
from .._execution_route import compute_element_dtype, require_execution_route
from .._owned_tensor import BorrowedTensorEpoch, EngineDevice, validate_fresh_compute_output
from ..forward import ForwardResult
from ..parameters._compute_parameters import ComputeParameterRegistry
from ..parameters.parameter_registry import ParameterRegistry, reauthenticate_parameter_registry
from .activation_cache import (
    ActivationCache,
    ActivationCacheCandidate,
    BlockActivationCacheEntry,
    FinalNormalizationCacheEntry,
    create_activation_cache,
    require_activation_cache,
)
from .cache_inventory import cache_inventory, cache_views


class CacheStoragePort(Protocol):
    """Storage-only upload supplied by runner; native restoration never imports its adapter."""

    def bind_cache_record(self, anchor: TensorView, record: TensorRecord) -> TensorView: ...


def _require_finite(record: TensorRecord) -> None:
    mask = 0x7F80_0000 if record.element_data_type is ElementDataType.FP32 else 0x7F80
    if any(
        word & mask == mask
        for (word,) in iter_unpack(
            "<I" if record.element_data_type is ElementDataType.FP32 else "<H", record.payload
        )
    ):
        raise KernelError(KernelErrorCode.NONFINITE, "native cache contains NaN or infinity")


def validate_cache_records(
    configuration: AdmittedConfiguration, records: tuple[TensorRecord, ...]
) -> None:
    """Check complete names, dtypes, shapes and finite payloads before the first device upload."""

    admitted = reauthenticate_configuration(configuration)
    require_execution_route(admitted)
    specs = cache_inventory(admitted)
    if type(records) is not tuple or len(records) != len(specs):
        raise ValueError("native cache record inventory is incomplete")
    for spec, record in zip(specs, records, strict=True):
        if type(record) is not TensorRecord or (
            record.name,
            record.element_data_type,
            record.shape,
        ) != (spec.name, spec.dtype, spec.shape):
            raise ValueError("native cache record inventory differs from its configuration")
        _require_finite(record)


def capture_cache_records(
    configuration: AdmittedConfiguration, parameters: ParameterRegistry, cache: ActivationCache
) -> tuple[TensorRecord, ...]:
    """Read exact retained storage under a single pre/post epoch; do not consume the cache."""

    scope = KernelExecutionScope(cache.batch_identity, parameters.parameter_generation_id)
    require_activation_cache(cache, configuration.configuration_sha256, scope, parameters)
    views = cache_views(cache)
    operations = parameters.device_operations
    epoch = BorrowedTensorEpoch.capture(tuple(views.values()), operations)
    records = tuple(
        TensorRecord(
            spec.name,
            spec.dtype,
            spec.shape,
            b"".join(
                bits.to_bytes(spec.dtype.byte_count, "little")
                for bits in operations.iter_tensor_payload_bits(views[spec.name])
            ),
        )
        for spec in cache_inventory(configuration)
    )
    validate_cache_records(configuration, records)
    epoch.require_unchanged()
    require_activation_cache(cache, configuration.configuration_sha256, scope, parameters)
    return records


def _blocks(
    configuration: AdmittedConfiguration,
    compute: ComputeParameterRegistry,
    views: dict[str, TensorView],
    scope: KernelExecutionScope,
) -> tuple[tuple[BlockActivationCacheEntry, ...], TensorView]:
    residual_stream = views["activation_cache.residual_stream"]
    blocks = []
    for block_number in range(configuration.model_configuration.block_count):
        prefix = f"activation_cache.blocks.{block_number:08d}."
        up_projection, gate_projection = (
            views[prefix + "up_projection"],
            views[prefix + "gate_projection"],
        )
        next_residual_stream = views[prefix + "next_residual_stream"]
        blocks.append(
            BlockActivationCacheEntry(
                block_number,
                create_cache(
                    scope,
                    residual_stream,
                    compute[f"blocks.{block_number:08d}.normalization_scale"].tensor_view,
                    views[prefix + "mean_square"],
                    views[prefix + "inverse_root_mean_square"],
                ),
                views[prefix + "normalized_residual_stream"],
                up_projection,
                create_swiglu_cache(scope, up_projection, gate_projection),
                views[prefix + "gated_activation"],
                next_residual_stream,
            )
        )
        residual_stream = next_residual_stream
    return tuple(blocks), residual_stream


def restore_cache_records(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
    records: tuple[TensorRecord, ...],
    *,
    batch_identity: str,
    storage: CacheStoragePort,
) -> ForwardResult:
    """Restore only preauthenticated native payloads after runner's full producer/identity join.

    All uploaded tensors are private fresh allocations. No kernel executes and no forward,
    inverse statistic or rounded compute parameter is recomputed. The existing graph and leaf
    cache constructors install process-local one-use authority only after complete admission.
    """

    validate_cache_records(configuration, records)
    master = reauthenticate_parameter_registry(
        parameters, plan_parameter_shapes(configuration.model_configuration)
    )
    scope = KernelExecutionScope(batch_identity, parameters.parameter_generation_id)
    epoch = BorrowedTensorEpoch.capture(master, parameters.device_operations)
    device = EngineDevice(master[0], parameters.device_operations)
    occupied = {view.descriptor.storage_identity for view in master}
    views: dict[str, TensorView] = {}
    for record in records:
        view = storage.bind_cache_record(device.anchor, record)
        validate_fresh_compute_output(
            view, (record.shape, record.element_data_type), device, occupied, record.name
        )
        views[record.name] = view
    dtype = compute_element_dtype(configuration)
    compute = ComputeParameterRegistry(
        parameters,
        master
        if dtype is ElementDataType.FP32
        else tuple(
            views["activation_cache.compute_parameter." + entry.name.canonical_name]
            for entry in parameters
        ),
        dtype,
    )
    blocks, residual_stream = _blocks(configuration, compute, views, scope)
    final = FinalNormalizationCacheEntry(
        create_cache(
            scope,
            residual_stream,
            compute["final_normalization.normalization_scale"].tensor_view,
            views["activation_cache.final_normalization.mean_square"],
            views["activation_cache.final_normalization.inverse_root_mean_square"],
        ),
        views["activation_cache.final_normalization"],
    )
    epoch.require_unchanged()
    cache = create_activation_cache(
        ActivationCacheCandidate(
            configuration.configuration_sha256,
            configuration,
            scope,
            views["activation_cache.input"],
            views["activation_cache.output_projection"],
            blocks,
            final,
            compute,
        ),
        parameters,
        master,
    )
    return ForwardResult._create(cache.output, cache)
