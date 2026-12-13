"""Deterministic StableHLO export of kamerton_jax graph forward, loss, and jax.grad programs."""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp

from kamerton_jax.configuration import (
    ModelConfiguration,
    ParameterShapeDescriptor,
    WorkloadConfiguration,
)
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.kernels._finiteness import _all_finite

from ._differentiable_graph import (
    BlockForwardArrays,
    GraphForwardArrays,
    complete_graph_forward,
)
from ._graph_loss import _loss_values
from ._graph_numeric_route import GraphNumericRoute
from .differentiation.autodiff_configuration import build_cached_jax_gradient_step

_MODULE_HEADER_PATTERN = re.compile(r"module\s+@([A-Za-z0-9_]+)")
_SHAPE_STRUCT: Callable[[tuple[int, ...], object], jax.ShapeDtypeStruct] = cast(
    Callable[[tuple[int, ...], object], jax.ShapeDtypeStruct],
    jax.ShapeDtypeStruct,
)


@dataclasses.dataclass(frozen=True, slots=True)
class ExportedModuleArtifact:
    """One exported StableHLO MLIR module and its exact ABI metadata."""

    module_id: str
    mlir_filename: str
    module_name: str
    entry_name: str
    stablehlo_sha256: str
    needs_f64: bool
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class ModuleExportSpec:
    """Typed arguments for lowering one JAX callable into a StableHLO MLIR file."""

    module_id: str
    mlir_filename: str
    input_specs: tuple[jax.ShapeDtypeStruct, ...]
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    needs_f64: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class ExportedGraphModules:
    """Exported forward, optional loss, and optional jax.grad backward StableHLO modules."""

    compute_dtype: str
    parameter_names: tuple[str, ...]
    forward_leaf_names: tuple[str, ...]
    forward_leaf_dtypes: tuple[str, ...]
    forward: ExportedModuleArtifact
    loss: ExportedModuleArtifact | None
    backward: ExportedModuleArtifact | None
    prepared_parameters: bool = False


def shape_spec(shape: tuple[int, ...], dtype: object) -> jax.ShapeDtypeStruct:
    """Construct a typed JAX ShapeDtypeStruct for deterministic StableHLO lowering."""

    return _SHAPE_STRUCT(shape, dtype)


def _extract_module_name(mlir_text: str, module_id: str) -> str:
    match = _MODULE_HEADER_PATTERN.search(mlir_text)
    if match is None:
        raise ValueError(f"exported StableHLO module {module_id} lacks a named module header")
    return match.group(1)


def _activation_dtype_tag(compute_dtype: ElementDataType) -> str:
    if compute_dtype is ElementDataType.BF16:
        return "bf16"
    if compute_dtype is ElementDataType.FP32:
        return "fp32"
    raise ValueError(f"unsupported compute_dtype for StableHLO graph export: {compute_dtype!r}")


def write_exported_module(
    output_directory: Path,
    fn: Callable[..., Any],
    spec: ModuleExportSpec,
) -> ExportedModuleArtifact:
    """Lower one JAX callable to location-free StableHLO MLIR and write it deterministically."""

    if len(spec.input_names) != len(spec.input_specs):
        raise ValueError(
            f"exported StableHLO module {spec.module_id} has {len(spec.input_names)} input names, "
            f"expected {len(spec.input_specs)}"
        )
    # Standard jax.jit lowering runs Jaxpr DCE so dead primal ops inside pullbacks are
    # eliminated before emitting StableHLO, while every declared ABI input remains live through
    # on-device finiteness checks.
    lowered = jax.jit(fn).lower(*spec.input_specs)
    emitted_output_count = len(jax.tree_util.tree_leaves(lowered.out_info))
    if emitted_output_count != len(spec.output_names):
        raise ValueError(
            f"exported StableHLO module {spec.module_id} emitted {emitted_output_count} outputs, "
            f"expected {len(spec.output_names)}"
        )
    mlir_text = lowered.as_text("stablehlo", debug_info=False)
    main_signature = next(
        (line for line in mlir_text.splitlines() if "func.func public @main" in line),
        None,
    )
    if main_signature is None:
        raise ValueError(f"exported StableHLO module {spec.module_id} lacks func.func public @main")
    emitted_arg_count = len(re.findall(r"%arg\d+:", main_signature))
    if emitted_arg_count != len(spec.input_specs):
        raise ValueError(
            f"exported StableHLO module {spec.module_id} emitted {emitted_arg_count} inputs, "
            f"expected {len(spec.input_specs)}"
        )
    mlir_bytes = mlir_text.encode("utf-8")
    (output_directory / spec.mlir_filename).write_bytes(mlir_bytes)
    return ExportedModuleArtifact(
        module_id=spec.module_id,
        mlir_filename=spec.mlir_filename,
        module_name=_extract_module_name(mlir_text, spec.module_id),
        entry_name="main",
        stablehlo_sha256=hashlib.sha256(mlir_bytes).hexdigest(),
        needs_f64=spec.needs_f64,
        input_names=spec.input_names,
        output_names=spec.output_names,
    )


def _forward_leaf_schema(
    model: ModelConfiguration,
    batch_size: int,
    compute_dtype: ElementDataType,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[jax.ShapeDtypeStruct, ...]]:
    activation_tag = _activation_dtype_tag(compute_dtype)
    model_shape = (batch_size, model.model_width)
    intermediate_shape = (batch_size, model.intermediate_width)
    entries: list[tuple[str, str, tuple[int, ...]]] = [
        ("activation_cache.input", activation_tag, (batch_size, model.input_width)),
        ("activation_cache.output_projection", activation_tag, (batch_size, model.output_width)),
    ]
    for block_index in range(model.block_count):
        residual_name = (
            "activation_cache.residual_stream"
            if block_index == 0
            else f"activation_cache.blocks.{block_index - 1:08d}.next_residual_stream"
        )
        prefix = f"activation_cache.blocks.{block_index:08d}."
        entries.extend(
            (
                (residual_name, activation_tag, model_shape),
                (prefix + "mean_square", "fp32", (batch_size,)),
                (prefix + "inverse_root_mean_square", "fp32", (batch_size,)),
                (prefix + "normalized", activation_tag, model_shape),
                (prefix + "up_projection", activation_tag, intermediate_shape),
                (prefix + "gate_projection", activation_tag, intermediate_shape),
                (prefix + "gated_activation", activation_tag, intermediate_shape),
            )
        )
    entries.extend(
        (
            (
                f"activation_cache.blocks.{model.block_count - 1:08d}.next_residual_stream",
                activation_tag,
                model_shape,
            ),
            ("activation_cache.final_normalization.mean_square", "fp32", (batch_size,)),
            (
                "activation_cache.final_normalization.inverse_root_mean_square",
                "fp32",
                (batch_size,),
            ),
            ("activation_cache.final_normalization", activation_tag, model_shape),
        )
    )
    return (
        tuple(name for name, _, _ in entries),
        tuple(dtype for _, dtype, _ in entries),
        tuple(
            shape_spec(shape, jnp.bfloat16 if dtype == "bf16" else jnp.float32)
            for _, dtype, shape in entries
        ),
    )


def _flatten_forward_arrays(graph: GraphForwardArrays) -> tuple[jax.Array, ...]:
    leaves: list[jax.Array] = [graph.input_tensor, graph.output]
    for block in graph.blocks:
        leaves.extend(
            (
                block.residual_stream,
                block.mean_square,
                block.inverse_root_mean_square,
                block.normalized,
                block.up_projection,
                block.gate_projection,
                block.gated_activation,
            )
        )
    leaves.extend(
        (
            graph.final_residual_stream,
            graph.final_mean_square,
            graph.final_inverse_root_mean_square,
            graph.final_normalized,
            graph.finite,
        )
    )
    return tuple(leaves)


def _unflatten_forward_arrays(
    block_count: int,
    leaves: Sequence[jax.Array],
) -> GraphForwardArrays:
    expected_leaf_count = 2 + 7 * block_count + 4
    if len(leaves) != expected_leaf_count:
        raise ValueError(
            f"expected {expected_leaf_count} restored forward leaves for {block_count} blocks, "
            f"got {len(leaves)}"
        )
    blocks = tuple(
        BlockForwardArrays(*leaves[2 + 7 * index : 9 + 7 * index]) for index in range(block_count)
    )
    tail = 2 + 7 * block_count
    return GraphForwardArrays(
        leaves[0],
        leaves[1],
        blocks,
        leaves[tail],
        leaves[tail + 1],
        leaves[tail + 2],
        leaves[tail + 3],
        None,
    )


def _target_spec_for_loss(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
) -> jax.ShapeDtypeStruct:
    if workload.loss_identity == "mean_squared_error":
        return shape_spec((workload.batch_size, model.output_width), jnp.float32)
    if workload.loss_identity == "softmax_cross_entropy":
        return shape_spec((workload.batch_size,), jnp.uint32)
    raise ValueError(f"unsupported loss_identity for graph export: {workload.loss_identity!r}")


def _export_loss_module(
    output_directory: Path,
    workload: WorkloadConfiguration,
    route: GraphNumericRoute,
    output_spec: jax.ShapeDtypeStruct,
    target_spec: jax.ShapeDtypeStruct,
) -> ExportedModuleArtifact:
    def loss_program(output_tensor: jax.Array, target: jax.Array) -> tuple[jax.Array, jax.Array]:
        target_operand = (
            route.elementary_parameter_operand(target)
            if workload.loss_identity == "mean_squared_error"
            else target
        )
        loss_value, _prob, loss_finite, _rows = _loss_values(
            route,
            output_tensor,
            workload=workload,
            target=target_operand,
            retain_per_sample_losses=False,
        )
        return loss_value, _all_finite(output_tensor) & loss_finite

    return write_exported_module(
        output_directory,
        loss_program,
        ModuleExportSpec(
            module_id="graph_loss",
            mlir_filename="graph_loss.mlir",
            input_specs=(output_spec, target_spec),
            input_names=("activation_cache.output_projection", "target"),
            output_names=("loss", "finite"),
        ),
    )


def export_prediction_module(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    parameter_descriptors: Sequence[ParameterShapeDescriptor],
    output_directory: Path,
    *,
    compute_dtype: ElementDataType = ElementDataType.BF16,
) -> ExportedGraphModules:
    """Export lean prepared-parameter forward prediction emitting only (output, finite)."""

    if workload.loss_identity is not None:
        raise ValueError("prediction-only StableHLO export requires null loss_identity")
    dtype_tag = _activation_dtype_tag(compute_dtype)
    forward_route = GraphNumericRoute(compute_dtype, prepared_parameters=True)
    parameter_dtype = jnp.bfloat16 if compute_dtype is ElementDataType.BF16 else jnp.float32
    parameter_names = tuple(item.name.canonical_name for item in parameter_descriptors)
    parameter_specs = tuple(
        shape_spec(tuple(item.shape.dimensions), parameter_dtype) for item in parameter_descriptors
    )
    parameter_count = len(parameter_specs)
    input_spec = shape_spec((workload.batch_size, model.input_width), jnp.float32)

    def forward_program(*arguments: jax.Array) -> tuple[jax.Array, ...]:
        parameters = arguments[:parameter_count]
        stored_input = forward_route.store_activation_array(arguments[parameter_count])
        graph = complete_graph_forward(model, forward_route, parameters, stored_input)
        return (graph.output, graph.finite & _all_finite(stored_input))

    forward_artifact = write_exported_module(
        output_directory,
        forward_program,
        ModuleExportSpec(
            module_id="graph_forward",
            mlir_filename="graph_forward.mlir",
            input_specs=(*parameter_specs, input_spec),
            input_names=(*parameter_names, "input_tensor"),
            output_names=("activation_cache.output_projection", "finite"),
        ),
    )
    return ExportedGraphModules(
        compute_dtype=dtype_tag,
        parameter_names=parameter_names,
        forward_leaf_names=("activation_cache.output_projection",),
        forward_leaf_dtypes=(dtype_tag,),
        forward=forward_artifact,
        loss=None,
        backward=None,
        prepared_parameters=True,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class _BackwardExportInputs:
    model: ModelConfiguration
    workload: WorkloadConfiguration
    compute_dtype: ElementDataType
    parameter_names: tuple[str, ...]
    parameter_specs: tuple[jax.ShapeDtypeStruct, ...]
    leaf_names: tuple[str, ...]
    leaf_specs: tuple[jax.ShapeDtypeStruct, ...]
    target_spec: jax.ShapeDtypeStruct


def _export_backward_module(
    output_directory: Path,
    context: _BackwardExportInputs,
) -> ExportedModuleArtifact:
    parameter_count = len(context.parameter_specs)
    cached_gradient = build_cached_jax_gradient_step(
        context.model, context.workload, context.compute_dtype
    )

    def backward_program(*arguments: jax.Array) -> tuple[jax.Array, ...]:
        parameters = arguments[:parameter_count]
        graph = _unflatten_forward_arrays(context.model.block_count, arguments[parameter_count:-1])
        (parameter_gradients, input_gradient), (loss_value, finite) = cached_gradient(
            parameters, graph, arguments[-1]
        )
        return (loss_value, *parameter_gradients, input_gradient, finite)

    return write_exported_module(
        output_directory,
        backward_program,
        ModuleExportSpec(
            module_id="graph_backward",
            mlir_filename="graph_backward.mlir",
            input_specs=(*context.parameter_specs, *context.leaf_specs, context.target_spec),
            input_names=(*context.parameter_names, *context.leaf_names, "target"),
            output_names=("loss", *context.parameter_names, "input_gradient", "finite"),
        ),
    )


def export_graph_modules(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    parameter_descriptors: Sequence[ParameterShapeDescriptor],
    output_directory: Path,
    *,
    compute_dtype: ElementDataType = ElementDataType.BF16,
) -> ExportedGraphModules:
    """Export forward and optional loss/restored-cache jax.grad backward StableHLO modules."""

    dtype_tag = _activation_dtype_tag(compute_dtype)
    forward_route = GraphNumericRoute(compute_dtype)
    parameter_names = tuple(item.name.canonical_name for item in parameter_descriptors)
    parameter_specs = tuple(
        shape_spec(tuple(item.shape.dimensions), jnp.float32) for item in parameter_descriptors
    )
    parameter_count = len(parameter_specs)
    leaf_names, leaf_dtypes, leaf_specs = _forward_leaf_schema(
        model, workload.batch_size, compute_dtype
    )
    input_spec = shape_spec((workload.batch_size, model.input_width), jnp.float32)

    def forward_program(*arguments: jax.Array) -> tuple[jax.Array, ...]:
        parameters = arguments[:parameter_count]
        stored_input = forward_route.store_activation_array(arguments[parameter_count])
        graph = complete_graph_forward(model, forward_route, parameters, stored_input)
        return _flatten_forward_arrays(graph)

    forward_artifact = write_exported_module(
        output_directory,
        forward_program,
        ModuleExportSpec(
            module_id="graph_forward",
            mlir_filename="graph_forward.mlir",
            input_specs=(*parameter_specs, input_spec),
            input_names=(*parameter_names, "input_tensor"),
            output_names=(*leaf_names, "finite"),
        ),
    )

    if workload.loss_identity is None:
        return ExportedGraphModules(
            compute_dtype=dtype_tag,
            parameter_names=parameter_names,
            forward_leaf_names=leaf_names,
            forward_leaf_dtypes=leaf_dtypes,
            forward=forward_artifact,
            loss=None,
            backward=None,
        )

    target_spec = _target_spec_for_loss(model, workload)
    loss_artifact = _export_loss_module(
        output_directory, workload, forward_route, leaf_specs[1], target_spec
    )
    backward_artifact = _export_backward_module(
        output_directory,
        _BackwardExportInputs(
            model=model,
            workload=workload,
            compute_dtype=compute_dtype,
            parameter_names=parameter_names,
            parameter_specs=parameter_specs,
            leaf_names=leaf_names,
            leaf_specs=leaf_specs,
            target_spec=target_spec,
        ),
    )
    return ExportedGraphModules(
        compute_dtype=dtype_tag,
        parameter_names=parameter_names,
        forward_leaf_names=leaf_names,
        forward_leaf_dtypes=leaf_dtypes,
        forward=forward_artifact,
        loss=loss_artifact,
        backward=backward_artifact,
    )


__all__ = [
    "ExportedGraphModules",
    "ExportedModuleArtifact",
    "ModuleExportSpec",
    "export_graph_modules",
    "export_prediction_module",
    "shape_spec",
    "write_exported_module",
]
