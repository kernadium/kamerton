"""python_triton-native retained-cache record inventory, without recomputing graph intermediates."""

from dataclasses import dataclass

from kamerton_triton.configuration import AdmittedConfiguration, plan_parameter_shapes
from kamerton_triton.data_type import ElementDataType, TensorView

from .._execution_route import compute_element_dtype
from .activation_cache import ActivationCache


@dataclass(frozen=True, slots=True)
class CacheRecordSpec:
    """One required tensor in the build-bound native activation-cache payload."""

    name: str
    dtype: ElementDataType
    shape: tuple[int, ...]


def cache_inventory(configuration: AdmittedConfiguration) -> tuple[CacheRecordSpec, ...]:
    """Declare retained compute-dtype input/storage once; preserve shared residual edges."""

    model = configuration.model_configuration
    batch_size = configuration.require_workload().batch_size
    dtype = compute_element_dtype(configuration)
    specs = [
        CacheRecordSpec("activation_cache.input", dtype, (batch_size, model.input_width)),
        CacheRecordSpec(
            "activation_cache.output_projection", dtype, (batch_size, model.output_width)
        ),
        CacheRecordSpec("activation_cache.residual_stream", dtype, (batch_size, model.model_width)),
    ]
    for block_number in range(model.block_count):
        prefix = f"activation_cache.blocks.{block_number:08d}."
        specs.extend(
            CacheRecordSpec(prefix + name, ElementDataType.FP32, (batch_size,))
            for name in ("mean_square", "inverse_root_mean_square")
        )
        specs.extend(
            CacheRecordSpec(prefix + name, dtype, (batch_size, model.model_width))
            for name in ("normalized_residual_stream", "next_residual_stream")
        )
        specs.extend(
            CacheRecordSpec(prefix + name, dtype, (batch_size, model.intermediate_width))
            for name in ("up_projection", "gate_projection", "gated_activation")
        )
    specs.extend(
        CacheRecordSpec(
            "activation_cache.final_normalization." + name, ElementDataType.FP32, (batch_size,)
        )
        for name in ("mean_square", "inverse_root_mean_square")
    )
    specs.append(
        CacheRecordSpec(
            "activation_cache.final_normalization", dtype, (batch_size, model.model_width)
        )
    )
    if dtype is ElementDataType.BF16:
        specs.extend(
            CacheRecordSpec(
                "activation_cache.compute_parameter." + item.name.canonical_name,
                dtype,
                item.shape.dimensions,
            )
            for item in plan_parameter_shapes(model)
        )
    return tuple(sorted(specs, key=lambda item: item.name.encode("utf-8")))


def cache_views(cache: ActivationCache) -> dict[str, TensorView]:
    """Select exact already-retained views; this operation performs no graph or conversion work."""

    views = {
        "activation_cache.input": cache.input_tensor,
        "activation_cache.output_projection": cache.output,
        "activation_cache.residual_stream": cache.blocks[0].residual_stream,
        "activation_cache.final_normalization.mean_square": (
            cache.final_normalization.normalization.mean_square
        ),
        "activation_cache.final_normalization.inverse_root_mean_square": (
            cache.final_normalization.normalization.inverse_root_mean_square
        ),
        "activation_cache.final_normalization": cache.final_normalization.normalized,
    }
    for block_cache in cache.blocks:
        prefix = f"activation_cache.blocks.{block_cache.block_number:08d}."
        views.update(
            {
                prefix + "mean_square": block_cache.normalization.mean_square,
                prefix
                + "inverse_root_mean_square": block_cache.normalization.inverse_root_mean_square,
                prefix + "normalized_residual_stream": block_cache.normalized,
                prefix + "next_residual_stream": block_cache.next_residual_stream,
                prefix + "up_projection": block_cache.up_projection,
                prefix + "gate_projection": block_cache.gate_projection,
                prefix + "gated_activation": block_cache.gated_activation,
            }
        )
    if cache.compute_parameters.dtype is ElementDataType.BF16:
        views.update(
            ("activation_cache.compute_parameter." + item.name.canonical_name, view)
            for item, view in zip(
                cache.compute_parameters.master, cache.compute_parameters.views, strict=True
            )
        )
    return views
