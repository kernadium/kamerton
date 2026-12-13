"""Owned native cache inventory, exact capture and one-use restoration; no forward replay."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from kamerton_jax.configuration import ConfigurationRecord, plan_parameter_shapes
from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.kernels import KernelError, KernelErrorCode
from kamerton_jax.kernels.storage_port import tensor_storage_operations
from kamerton_jax.tensorpack import TensorDType, TensorRecord

from .._configuration import reauthenticate_configuration, require_graph_workload
from .._execution_route import require_graph_execution_route
from .._tensor_record import output_record
from ..forward import ForwardResult
from ..parameters.parameter_registry import ParameterRegistry, reauthenticate_parameter_registry
from .activation_cache import (
    ActivationCache,
    ActivationCacheCandidate,
    BlockActivationCacheEntry,
    FinalNormalizationCacheEntry,
    create_activation_cache,
    require_activation_cache,
)

_STORAGE_OPERATIONS = tensor_storage_operations()

_STATISTICS = ("mean_square", "inverse_root_mean_square")
_BLOCK_MODEL = ("normalized", "next_residual_stream")
_BLOCK_INTERMEDIATE = ("up_projection", "gate_projection", "gated_activation")


@dataclass(frozen=True, slots=True)
class CacheRecordSpec:
    name: str
    dtype: ElementDataType
    shape: tuple[int, ...]


def cache_inventory(configuration: ConfigurationRecord) -> tuple[CacheRecordSpec, ...]:
    model = configuration.model_configuration
    batch = require_graph_workload(configuration, loss_required=False).batch_size
    dtype = require_graph_execution_route(configuration)
    specs = [
        CacheRecordSpec("activation_cache.input", dtype, (batch, model.input_width)),
        CacheRecordSpec("activation_cache.output_projection", dtype, (batch, model.output_width)),
        CacheRecordSpec("activation_cache.residual_stream", dtype, (batch, model.model_width)),
        CacheRecordSpec("activation_cache.final_normalization", dtype, (batch, model.model_width)),
    ]
    specs.extend(
        CacheRecordSpec(
            "activation_cache.final_normalization." + role, ElementDataType.FP32, (batch,)
        )
        for role in _STATISTICS
    )
    for block in range(model.block_count):
        prefix = f"activation_cache.blocks.{block:08d}."
        specs.extend(
            CacheRecordSpec(prefix + role, ElementDataType.FP32, (batch,)) for role in _STATISTICS
        )
        specs.extend(
            CacheRecordSpec(prefix + role, dtype, (batch, model.model_width))
            for role in _BLOCK_MODEL
        )
        specs.extend(
            CacheRecordSpec(prefix + role, dtype, (batch, model.intermediate_width))
            for role in _BLOCK_INTERMEDIATE
        )
    return tuple(sorted(specs, key=lambda item: item.name.encode("utf-8")))


def cache_views(cache: ActivationCache) -> dict[str, TensorView]:
    final = cache.final_normalization
    views = {
        "activation_cache.input": cache.input_tensor,
        "activation_cache.output_projection": cache.output,
        "activation_cache.residual_stream": cache.blocks[0].residual_stream,
        "activation_cache.final_normalization": final.normalized,
        "activation_cache.final_normalization.mean_square": final.mean_square,
        "activation_cache.final_normalization.inverse_root_mean_square": (
            final.inverse_root_mean_square
        ),
    }
    for block in cache.blocks:
        prefix = f"activation_cache.blocks.{block.block_number:08d}."
        views.update(
            (prefix + role, getattr(block, role))
            for role in (*_STATISTICS, *_BLOCK_MODEL, *_BLOCK_INTERMEDIATE)
        )
    return views


def validate_cache_records(
    configuration: ConfigurationRecord, records: tuple[TensorRecord, ...]
) -> None:
    admitted, _identity = reauthenticate_configuration(configuration)
    specs = cache_inventory(admitted)
    if type(records) is not tuple or len(records) != len(specs):
        raise ValueError("native cache record inventory is incomplete")
    for spec, record in zip(specs, records, strict=True):
        expected = TensorDType.BF16 if spec.dtype is ElementDataType.BF16 else TensorDType.FP32
        if type(record) is not TensorRecord or (record.name, record.dtype, record.shape) != (
            spec.name,
            expected,
            spec.shape,
        ):
            raise ValueError("native cache record inventory differs from its configuration")
        words = np.frombuffer(
            record.payload, dtype="<u2" if expected is TensorDType.BF16 else "<u4"
        )
        mask = 0x7F80 if expected is TensorDType.BF16 else 0x7F80_0000
        if bool(((words & mask) == mask).any()):
            raise KernelError(KernelErrorCode.NONFINITE, "native cache contains NaN or infinity")


def capture_cache_records(
    configuration: ConfigurationRecord, parameters: ParameterRegistry, cache: ActivationCache
) -> tuple[TensorRecord, ...]:
    _admitted, identity = reauthenticate_configuration(configuration)
    require_activation_cache(cache, identity, parameters, cache.batch_identity)
    views = cache_views(cache)
    records = tuple(
        output_record(spec.name, views[spec.name], spec.shape, spec.dtype)
        for spec in cache_inventory(configuration)
    )
    validate_cache_records(configuration, records)
    require_activation_cache(cache, identity, parameters, cache.batch_identity)
    return records


class CacheStoragePort(Protocol):
    def bind_cache_record(self, anchor: TensorView, record: TensorRecord) -> TensorView: ...


def restore_cache_records(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    records: tuple[TensorRecord, ...],
    *,
    batch_identity: str,
    storage: CacheStoragePort,
) -> ForwardResult:
    """Upload exact retained bytes and install a fresh token without executing kernels."""
    validate_cache_records(configuration, records)
    admitted, identity = reauthenticate_configuration(configuration)
    workload = require_graph_workload(admitted, loss_required=False)
    master = reauthenticate_parameter_registry(
        parameters, plan_parameter_shapes(admitted.model_configuration)
    )
    occupied = {item.descriptor.storage_identity for item in master}
    views: dict[str, TensorView] = {}
    for record in records:
        view = storage.bind_cache_record(master[0], record)
        _STORAGE_OPERATIONS.reauthenticate_view(view)
        expected = (
            ElementDataType.BF16 if record.dtype is TensorDType.BF16 else ElementDataType.FP32
        )
        if (
            (view.descriptor.shape_dimensions, view.descriptor.element_dtype)
            != (record.shape, expected)
            or not _STORAGE_OPERATIONS.same_device(master[0], view)
            or view.descriptor.storage_identity in occupied
        ):
            raise ValueError("restored cache tensor does not own exact fresh storage")
        occupied.add(view.descriptor.storage_identity)
        views[record.name] = view
    residual = views["activation_cache.residual_stream"]
    blocks: list[BlockActivationCacheEntry] = []
    for block in range(admitted.model_configuration.block_count):
        prefix = f"activation_cache.blocks.{block:08d}."
        next_residual = views[prefix + "next_residual_stream"]
        blocks.append(
            BlockActivationCacheEntry(
                block,
                residual,
                views[prefix + "mean_square"],
                views[prefix + "inverse_root_mean_square"],
                views[prefix + "normalized"],
                views[prefix + "up_projection"],
                views[prefix + "gate_projection"],
                views[prefix + "gated_activation"],
                next_residual,
            )
        )
        residual = next_residual
    final = FinalNormalizationCacheEntry(
        residual,
        views["activation_cache.final_normalization.mean_square"],
        views["activation_cache.final_normalization.inverse_root_mean_square"],
        views["activation_cache.final_normalization"],
    )
    reauthenticate_parameter_registry(
        parameters, plan_parameter_shapes(admitted.model_configuration)
    )
    cache = create_activation_cache(
        ActivationCacheCandidate(
            identity,
            admitted.model_configuration,
            workload,
            parameters.parameter_generation_id,
            batch_identity,
            views["activation_cache.input"],
            views["activation_cache.output_projection"],
            tuple(blocks),
            final,
        ),
        parameters,
        master,
    )
    return ForwardResult._create(cache.output, cache)
