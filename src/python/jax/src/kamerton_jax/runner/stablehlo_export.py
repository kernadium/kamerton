"""Runner-level deterministic StableHLO bundle export joining engine graph and optimizer."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import jax
import jax.numpy as jnp

from kamerton_jax.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    OptimizerConfiguration,
    parse_configuration,
    plan_parameter_shapes,
    validate_configuration,
)
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.engine.stablehlo_export import (
    ExportedModuleArtifact,
    ModuleExportSpec,
    export_graph_modules,
    export_prediction_module,
    shape_spec,
    write_exported_module,
)
from kamerton_jax.optimizer.device_program.programs import (
    adamw32_parameter,
    advance_all_cohort_products,
    hybrid_blockwise_parameter,
)
from kamerton_jax.optimizer.inventory import ParameterMomentInventory, build_state_inventory
from kamerton_jax.optimizer.step import _update_scalars

_MANIFEST_SCHEMA = "kamerton.jax-exported-stablehlo-bundle/v1"
_EXPORT_DTYPES = {
    "bf16": ElementDataType.BF16,
    "fp32": ElementDataType.FP32,
}


@dataclasses.dataclass(frozen=True, slots=True)
class ExportedOptimizerParameterSpec:
    """Exported StableHLO parameter update program and its canonical state tensor names."""

    parameter_name: str
    storage_kind: str
    shape: tuple[int, ...]
    state_tensor_names: tuple[str, ...]
    artifact: ExportedModuleArtifact


@dataclasses.dataclass(frozen=True, slots=True)
class ExportedScenarioBundle:
    """Complete deterministic StableHLO export manifest for one configuration."""

    schema: str
    configuration_sha256: str
    compute_dtype: str
    loss_identity: str | None
    batch_size: int
    parameter_names: tuple[str, ...]
    forward_leaf_names: tuple[str, ...]
    forward_leaf_dtypes: tuple[str, ...]
    forward: ExportedModuleArtifact
    loss: ExportedModuleArtifact | None
    backward: ExportedModuleArtifact | None
    optimizer_variant: str | None
    cohort_count: int | None
    first_beta_product_name: str | None
    second_beta_product_name: str | None
    optimizer_advance: ExportedModuleArtifact | None
    optimizer_parameters: tuple[ExportedOptimizerParameterSpec, ...]
    prepared_parameters: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class _OptimizerExportContext:
    model: ModelConfiguration
    optimizer: OptimizerConfiguration
    cohort_count: int
    output_directory: Path


@dataclasses.dataclass(frozen=True, slots=True)
class _ParameterUpdateBinding:
    scalars: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    cohort_address: tuple[int, int, int, bool]
    apply_weight_decay: bool


def _export_binary32_parameter(
    context: _OptimizerExportContext,
    moment: ParameterMomentInventory,
    module_id: str,
    binding: _ParameterUpdateBinding,
    state_names: tuple[str, ...],
) -> ExportedModuleArtifact:
    shape = tuple(moment.descriptor.shape.dimensions)
    parameter_name = moment.descriptor.name.canonical_name
    cohort_specs = (
        shape_spec((context.cohort_count,), jnp.float32),
        shape_spec((context.cohort_count,), jnp.float32),
        shape_spec((context.cohort_count,), jnp.uint8),
    )

    def adamw_program(*arguments: jax.Array) -> tuple[jax.Array, ...]:
        next_param, next_first, next_second, invalid = adamw32_parameter(
            arguments[:4],
            (arguments[4], arguments[5], arguments[6]),
            binding.scalars,
            cohort_address=binding.cohort_address,
            apply_weight_decay=binding.apply_weight_decay,
        )
        return next_param, next_first, next_second, ~invalid

    return write_exported_module(
        context.output_directory,
        adamw_program,
        ModuleExportSpec(
            module_id=module_id,
            mlir_filename=f"{module_id}.mlir",
            input_specs=(*(shape_spec(shape, jnp.float32),) * 4, *cohort_specs),
            input_names=(
                parameter_name,
                f"gradient.{parameter_name}",
                *state_names,
                "first_beta_product",
                "second_beta_product",
                "cohort_activity",
            ),
            output_names=(parameter_name, *state_names, "finite"),
        ),
    )


def _export_hybrid_q8_parameter(
    context: _OptimizerExportContext,
    moment: ParameterMomentInventory,
    module_id: str,
    binding: _ParameterUpdateBinding,
    state_names: tuple[str, ...],
) -> ExportedModuleArtifact:
    shape = tuple(moment.descriptor.shape.dimensions)
    scale_shape = tuple(moment.first_moment.tensors[1].shape.dimensions)
    parameter_name = moment.descriptor.name.canonical_name
    cohort_specs = (
        shape_spec((context.cohort_count,), jnp.float32),
        shape_spec((context.cohort_count,), jnp.float32),
        shape_spec((context.cohort_count,), jnp.uint8),
    )

    def hybrid_program(*arguments: jax.Array) -> tuple[jax.Array, ...]:
        next_param, nc1, ns1, nc2, ns2, invalid = hybrid_blockwise_parameter(
            arguments[:6],
            (arguments[6], arguments[7], arguments[8]),
            binding.scalars,
            cohort_address=binding.cohort_address,
            apply_weight_decay=binding.apply_weight_decay,
        )
        return next_param, nc1, ns1, nc2, ns2, ~invalid

    with jax.enable_x64():
        return write_exported_module(
            context.output_directory,
            hybrid_program,
            ModuleExportSpec(
                module_id=module_id,
                mlir_filename=f"{module_id}.mlir",
                input_specs=(
                    shape_spec(shape, jnp.float32),
                    shape_spec(shape, jnp.float32),
                    shape_spec(shape, jnp.uint8),
                    shape_spec(scale_shape, jnp.float32),
                    shape_spec(shape, jnp.uint8),
                    shape_spec(scale_shape, jnp.float32),
                    *cohort_specs,
                ),
                input_names=(
                    parameter_name,
                    f"gradient.{parameter_name}",
                    *state_names,
                    "first_beta_product",
                    "second_beta_product",
                    "cohort_activity",
                ),
                output_names=(parameter_name, *state_names, "finite"),
                needs_f64=True,
            ),
        )


def _export_optimizer_parameter(
    context: _OptimizerExportContext,
    moment: ParameterMomentInventory,
    ordinal: int,
) -> ExportedOptimizerParameterSpec:
    descriptor = moment.descriptor
    scalars = _update_scalars(context.model, descriptor, context.optimizer)
    binding = _ParameterUpdateBinding(
        scalars=(
            jnp.float32(scalars.learning_rate),
            jnp.float32(scalars.beta_one),
            jnp.float32(scalars.beta_two),
            jnp.float32(scalars.optimizer_epsilon),
            jnp.float32(scalars.weight_decay),
        ),
        cohort_address=(
            scalars.cohort_base,
            scalars.cohort_divisor,
            scalars.cohort_modulus,
            scalars.cohort_by_modulus,
        ),
        apply_weight_decay=scalars.apply_weight_decay,
    )
    storage_kind = moment.first_moment.storage_kind
    if moment.second_moment.storage_kind != storage_kind:
        raise ValueError(
            f"mismatched optimizer moment storage kinds for {descriptor.name.canonical_name}: "
            f"{storage_kind!r} vs {moment.second_moment.storage_kind!r}"
        )
    state_names = tuple(
        spec.canonical_name
        for spec in (*moment.first_moment.tensors, *moment.second_moment.tensors)
    )
    module_id = f"optimizer_param_{ordinal:04d}"
    if storage_kind == "binary32":
        artifact = _export_binary32_parameter(context, moment, module_id, binding, state_names)
    elif storage_kind == "blockwise_q8":
        artifact = _export_hybrid_q8_parameter(context, moment, module_id, binding, state_names)
    else:
        raise ValueError(f"unsupported optimizer moment storage kind: {storage_kind!r}")
    return ExportedOptimizerParameterSpec(
        parameter_name=descriptor.name.canonical_name,
        storage_kind=storage_kind,
        shape=tuple(descriptor.shape.dimensions),
        state_tensor_names=state_names,
        artifact=artifact,
    )


def _export_optimizer_modules(
    configuration: ConfigurationRecord,
    optimizer: OptimizerConfiguration,
    output_directory: Path,
) -> tuple[
    str,
    int,
    str,
    str,
    ExportedModuleArtifact,
    tuple[ExportedOptimizerParameterSpec, ...],
]:
    model = configuration.model_configuration
    plan = plan_parameter_shapes(model)
    inventory = build_state_inventory(model, plan, optimizer.optimizer_variant)
    cohort_count = inventory.first_beta_product.shape.checked_element_count
    beta_one = jnp.float32(optimizer.beta_one)
    beta_two = jnp.float32(optimizer.beta_two)

    def advance_program(
        first_product: jax.Array,
        second_product: jax.Array,
        cohort_activity: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        next_first, next_second, invalid = advance_all_cohort_products(
            first_product, second_product, beta_one, beta_two, cohort_activity
        )
        return next_first, next_second, ~invalid

    advance_artifact = write_exported_module(
        output_directory,
        advance_program,
        ModuleExportSpec(
            module_id="optimizer_advance",
            mlir_filename="optimizer_advance.mlir",
            input_specs=(
                shape_spec((cohort_count,), jnp.float32),
                shape_spec((cohort_count,), jnp.float32),
                shape_spec((cohort_count,), jnp.uint8),
            ),
            input_names=("first_beta_product", "second_beta_product", "cohort_activity"),
            output_names=("first_beta_product", "second_beta_product", "finite"),
        ),
    )
    export_context = _OptimizerExportContext(model, optimizer, cohort_count, output_directory)
    parameter_specs = tuple(
        _export_optimizer_parameter(export_context, moment, ordinal)
        for ordinal, moment in enumerate(inventory.parameter_moments)
    )
    return (
        optimizer.optimizer_variant,
        cohort_count,
        inventory.first_beta_product.canonical_name,
        inventory.second_beta_product.canonical_name,
        advance_artifact,
        parameter_specs,
    )


def _resolve_export_dtype(configuration: ConfigurationRecord) -> ElementDataType:
    execution = configuration.execution_configuration
    resolved = _EXPORT_DTYPES.get(execution.compute_dtype)
    if resolved is None or execution.storage_dtype != execution.compute_dtype:
        raise ValueError(
            "StableHLO export requires matching compute_dtype and storage_dtype in "
            f"('bf16', 'fp32'), got compute_dtype={execution.compute_dtype!r} and "
            f"storage_dtype={execution.storage_dtype!r}"
        )
    return resolved


def _admit_export_configuration(
    configuration_bytes: bytes,
    *,
    include_optimizer: bool,
    prediction_only: bool,
) -> tuple[str, ConfigurationRecord, ElementDataType]:
    configuration_sha256 = hashlib.sha256(configuration_bytes).hexdigest()
    configuration = validate_configuration(
        parse_configuration(
            configuration_bytes,
            expected_byte_count=len(configuration_bytes),
            expected_sha256=configuration_sha256,
        )
    )
    compute_dtype = _resolve_export_dtype(configuration)
    workload = configuration.workload_configuration
    if workload is None:
        raise ValueError("StableHLO export requires a workload configuration")
    if prediction_only and workload.loss_identity is not None:
        raise ValueError("prediction-only StableHLO export requires null loss_identity")
    if prediction_only and include_optimizer and configuration.optimizer_configuration is not None:
        raise ValueError("prediction-only StableHLO export cannot include an optimizer")
    if (
        workload.loss_identity is None
        and include_optimizer
        and configuration.optimizer_configuration is not None
    ):
        raise ValueError(
            "StableHLO optimizer export requires a workload configuration with a selected loss"
        )
    return configuration_sha256, configuration, compute_dtype


def export_configuration_bundle(
    configuration_bytes: bytes,
    output_directory: Path,
    *,
    include_optimizer: bool = True,
    prediction_only: bool = False,
) -> ExportedScenarioBundle:
    """Validate one configuration and emit its deterministic StableHLO bundle and manifest."""

    configuration_sha256, configuration, compute_dtype = _admit_export_configuration(
        configuration_bytes,
        include_optimizer=include_optimizer,
        prediction_only=prediction_only,
    )
    workload = configuration.workload_configuration
    assert workload is not None
    output_directory.mkdir(parents=True, exist_ok=True)
    plan = plan_parameter_shapes(configuration.model_configuration)
    graph = (
        export_prediction_module(
            configuration.model_configuration,
            workload,
            plan,
            output_directory,
            compute_dtype=compute_dtype,
        )
        if prediction_only
        else export_graph_modules(
            configuration.model_configuration,
            workload,
            plan,
            output_directory,
            compute_dtype=compute_dtype,
        )
    )
    optimizer_variant: str | None = None
    cohort_count: int | None = None
    first_beta_name: str | None = None
    second_beta_name: str | None = None
    advance_artifact: ExportedModuleArtifact | None = None
    optimizer_parameters: tuple[ExportedOptimizerParameterSpec, ...] = ()
    if include_optimizer and configuration.optimizer_configuration is not None:
        (
            optimizer_variant,
            cohort_count,
            first_beta_name,
            second_beta_name,
            advance_artifact,
            optimizer_parameters,
        ) = _export_optimizer_modules(
            configuration, configuration.optimizer_configuration, output_directory
        )

    bundle = ExportedScenarioBundle(
        schema=_MANIFEST_SCHEMA,
        configuration_sha256=configuration_sha256,
        compute_dtype=graph.compute_dtype,
        loss_identity=workload.loss_identity,
        batch_size=workload.batch_size,
        parameter_names=graph.parameter_names,
        forward_leaf_names=graph.forward_leaf_names,
        forward_leaf_dtypes=graph.forward_leaf_dtypes,
        forward=graph.forward,
        loss=graph.loss,
        backward=graph.backward,
        optimizer_variant=optimizer_variant,
        cohort_count=cohort_count,
        first_beta_product_name=first_beta_name,
        second_beta_product_name=second_beta_name,
        optimizer_advance=advance_artifact,
        optimizer_parameters=optimizer_parameters,
        prepared_parameters=graph.prepared_parameters,
    )
    manifest_text = json.dumps(dataclasses.asdict(bundle), indent=2, sort_keys=True) + "\n"
    (output_directory / "manifest.json").write_text(manifest_text, encoding="utf-8")
    return bundle


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for subprocess StableHLO export into a caller-supplied directory."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--graph-only", action="store_true")
    parser.add_argument("--prediction-only", action="store_true")
    parsed = parser.parse_args(argv)
    export_configuration_bundle(
        parsed.configuration.read_bytes(),
        parsed.output_dir,
        include_optimizer=not parsed.graph_only,
        prediction_only=parsed.prediction_only,
    )
    return 0


__all__ = [
    "ExportedModuleArtifact",
    "ExportedOptimizerParameterSpec",
    "ExportedScenarioBundle",
    "export_configuration_bundle",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
