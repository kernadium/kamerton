"""Fail-closed manifest schema validation and MLIR SHA-256 verification for StableHLO bundles."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path

MANIFEST_SCHEMA = "kamerton.jax-exported-stablehlo-bundle/v1"
_ADMITTED_DTYPES = frozenset({"bf16", "fp32"})
_ADMITTED_LOSSES = frozenset({"mean_squared_error", "softmax_cross_entropy"})


@dataclasses.dataclass(frozen=True, slots=True)
class ExportedModuleSpec:
    """Validated exported StableHLO module descriptor and its SHA-256-verified MLIR source."""

    module_id: str
    mlir_filename: str
    module_name: str
    entry_name: str
    stablehlo_sha256: str
    needs_f64: bool
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    mlir_text: str


@dataclasses.dataclass(frozen=True, slots=True)
class ExportedOptimizerParameterSpec:
    """Validated exported optimizer parameter program metadata."""

    parameter_name: str
    storage_kind: str
    shape: tuple[int, ...]
    state_tensor_names: tuple[str, ...]
    artifact: ExportedModuleSpec


@dataclasses.dataclass(frozen=True, slots=True)
class ExportedScenarioManifest:
    """Complete schema-validated StableHLO bundle ready for IREE compilation and execution."""

    configuration_sha256: str
    compute_dtype: str
    loss_identity: str | None
    batch_size: int
    parameter_names: tuple[str, ...]
    forward_leaf_names: tuple[str, ...]
    forward_leaf_dtypes: tuple[str, ...]
    forward: ExportedModuleSpec
    loss: ExportedModuleSpec | None
    backward: ExportedModuleSpec | None
    optimizer_variant: str | None
    cohort_count: int | None
    first_beta_product_name: str | None
    second_beta_product_name: str | None
    optimizer_advance: ExportedModuleSpec | None
    optimizer_parameters: tuple[ExportedOptimizerParameterSpec, ...]
    prepared_parameters: bool = False


def _require_string(mapping: Mapping[str, object], key: str) -> str:
    value = mapping.get(key)
    if type(value) is not str or not value:
        raise ValueError(f"exported manifest field {key!r} must be a nonempty string")
    return value


def _require_optional_string(mapping: Mapping[str, object], key: str) -> str | None:
    value = mapping.get(key)
    if value is None:
        return None
    if type(value) is not str or not value:
        raise ValueError(f"exported manifest field {key!r} must be None or a nonempty string")
    return value


def _require_int(mapping: Mapping[str, object], key: str) -> int:
    value = mapping.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"exported manifest field {key!r} must be a positive integer")
    return value


def _require_string_tuple(mapping: Mapping[str, object], key: str) -> tuple[str, ...]:
    value = mapping.get(key)
    if not isinstance(value, list) or any(type(item) is not str or not item for item in value):
        raise ValueError(f"exported manifest field {key!r} must be a list of nonempty strings")
    return tuple(value)


def _require_unique_name_set(
    names: tuple[str, ...],
    expected: set[str],
    label: str,
) -> None:
    if len(set(names)) != len(names):
        raise ValueError(f"exported module {label} contains duplicate names")
    if set(names) != expected:
        raise ValueError(
            f"exported module {label} names {sorted(names)} do not match expected "
            f"{sorted(expected)}"
        )


def _open_bundle_directory(bundle_directory: Path) -> int:
    absolute = bundle_directory.absolute()
    try:
        resolved = absolute.resolve(strict=True)
    except OSError as error:
        raise ValueError(
            f"exported StableHLO bundle directory is missing at {bundle_directory}"
        ) from error
    if bundle_directory.is_symlink() or resolved != absolute:
        raise ValueError(
            f"exported StableHLO bundle directory or parent contains a symlink: {bundle_directory}"
        )
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    try:
        return os.open(absolute, flags)
    except OSError as error:
        raise ValueError(
            f"exported StableHLO bundle directory cannot be opened safely: {bundle_directory}"
        ) from error


def _read_regular_file_bytes(dir_fd: int, filename: str) -> bytes:
    if (
        Path(filename).name != filename
        or "/" in filename
        or "\\" in filename
        or filename in ("", ".", "..")
    ):
        raise ValueError(f"exported bundle filename escapes bundle root: {filename!r}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(filename, flags, dir_fd=dir_fd)
    except OSError as error:
        raise ValueError(
            f"exported bundle file is missing or not a regular file: {filename}"
        ) from error
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError(f"exported bundle entry is not a regular file: {filename}")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            return stream.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _load_module_spec(dir_fd: int, raw: object) -> ExportedModuleSpec:
    if not isinstance(raw, Mapping):
        raise ValueError("exported module descriptor must be a JSON object")
    mlir_filename = _require_string(raw, "mlir_filename")
    expected_sha256 = _require_string(raw, "stablehlo_sha256")
    needs_f64 = raw.get("needs_f64")
    if type(needs_f64) is not bool:
        raise ValueError(f"exported module {mlir_filename} field 'needs_f64' must be a boolean")
    mlir_bytes = _read_regular_file_bytes(dir_fd, mlir_filename)
    actual_sha256 = hashlib.sha256(mlir_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"exported MLIR digest mismatch for {mlir_filename}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )
    return ExportedModuleSpec(
        module_id=_require_string(raw, "module_id"),
        mlir_filename=mlir_filename,
        module_name=_require_string(raw, "module_name"),
        entry_name=_require_string(raw, "entry_name"),
        stablehlo_sha256=expected_sha256,
        needs_f64=needs_f64,
        input_names=_require_string_tuple(raw, "input_names"),
        output_names=_require_string_tuple(raw, "output_names"),
        mlir_text=mlir_bytes.decode("utf-8"),
    )


def _load_optimizer_parameter(dir_fd: int, raw: object) -> ExportedOptimizerParameterSpec:
    if not isinstance(raw, Mapping):
        raise ValueError("exported optimizer parameter descriptor must be a JSON object")
    shape_raw = raw.get("shape")
    if (
        not isinstance(shape_raw, list)
        or not shape_raw
        or any(type(dim) is not int or dim <= 0 for dim in shape_raw)
    ):
        raise ValueError("exported optimizer parameter shape must be positive integers")
    storage_kind = _require_string(raw, "storage_kind")
    if storage_kind not in ("binary32", "blockwise_q8"):
        raise ValueError(f"unsupported exported optimizer storage kind: {storage_kind!r}")
    spec = ExportedOptimizerParameterSpec(
        parameter_name=_require_string(raw, "parameter_name"),
        storage_kind=storage_kind,
        shape=tuple(shape_raw),
        state_tensor_names=_require_string_tuple(raw, "state_tensor_names"),
        artifact=_load_module_spec(dir_fd, raw.get("artifact")),
    )
    _require_unique_name_set(
        spec.artifact.input_names,
        {
            spec.parameter_name,
            f"gradient.{spec.parameter_name}",
            *spec.state_tensor_names,
            "first_beta_product",
            "second_beta_product",
            "cohort_activity",
        },
        f"{spec.artifact.module_id} inputs",
    )
    _require_unique_name_set(
        spec.artifact.output_names,
        {spec.parameter_name, *spec.state_tensor_names, "finite"},
        f"{spec.artifact.module_id} outputs",
    )
    return spec


def _parse_optimizer_section(
    dir_fd: int,
    document: Mapping[str, object],
    parameter_names: tuple[str, ...],
) -> tuple[
    str | None,
    int | None,
    str | None,
    str | None,
    ExportedModuleSpec | None,
    tuple[ExportedOptimizerParameterSpec, ...],
]:
    optimizer_variant = _require_optional_string(document, "optimizer_variant")
    cohort_raw = document.get("cohort_count")
    if cohort_raw is not None and (type(cohort_raw) is not int or cohort_raw <= 0):
        raise ValueError("exported manifest field 'cohort_count' must be None or positive int")
    first_beta = _require_optional_string(document, "first_beta_product_name")
    second_beta = _require_optional_string(document, "second_beta_product_name")
    advance_raw = document.get("optimizer_advance")
    opt_params_raw = document.get("optimizer_parameters")
    if not isinstance(opt_params_raw, list):
        raise ValueError("exported manifest field 'optimizer_parameters' must be a list")
    has_any = any(
        value is not None for value in (optimizer_variant, cohort_raw, first_beta, second_beta)
    ) or (advance_raw is not None or bool(opt_params_raw))
    if not has_any:
        return None, None, None, None, None, ()
    if (
        optimizer_variant is None
        or cohort_raw is None
        or first_beta is None
        or second_beta is None
        or advance_raw is None
        or not opt_params_raw
    ):
        raise ValueError("exported manifest optimizer fields must be all present or all absent")
    optimizer_advance = _load_module_spec(dir_fd, advance_raw)
    _require_unique_name_set(
        optimizer_advance.input_names,
        {"first_beta_product", "second_beta_product", "cohort_activity"},
        "optimizer_advance inputs",
    )
    _require_unique_name_set(
        optimizer_advance.output_names,
        {"first_beta_product", "second_beta_product", "finite"},
        "optimizer_advance outputs",
    )
    optimizer_parameters = tuple(_load_optimizer_parameter(dir_fd, item) for item in opt_params_raw)
    if tuple(spec.parameter_name for spec in optimizer_parameters) != parameter_names:
        raise ValueError("exported manifest optimizer_parameters do not match parameter_names")
    return (
        optimizer_variant,
        cohort_raw,
        first_beta,
        second_beta,
        optimizer_advance,
        optimizer_parameters,
    )


def _validate_graph_modules(
    forward: ExportedModuleSpec,
    loss_module: ExportedModuleSpec | None,
    backward: ExportedModuleSpec | None,
    parameter_names: tuple[str, ...],
    forward_leaf_names: tuple[str, ...],
) -> None:
    param_set = set(parameter_names)
    leaf_set = set(forward_leaf_names)
    if len(param_set) != len(parameter_names):
        raise ValueError("exported manifest parameter_names must be unique")
    if len(leaf_set) != len(forward_leaf_names):
        raise ValueError("exported manifest forward_leaf_names must be unique")
    if "activation_cache.output_projection" not in leaf_set:
        raise ValueError("exported manifest forward_leaf_names lacks output_projection")
    _require_unique_name_set(
        forward.input_names, param_set | {"input_tensor"}, "graph_forward inputs"
    )
    _require_unique_name_set(forward.output_names, leaf_set | {"finite"}, "graph_forward outputs")
    if loss_module is not None:
        _require_unique_name_set(
            loss_module.input_names,
            {"activation_cache.output_projection", "target"},
            "graph_loss inputs",
        )
        _require_unique_name_set(loss_module.output_names, {"loss", "finite"}, "graph_loss outputs")
    if backward is not None:
        _require_unique_name_set(
            backward.input_names,
            param_set | leaf_set | {"target"},
            "graph_backward inputs",
        )
        _require_unique_name_set(
            backward.output_names,
            param_set | {"loss", "input_gradient", "finite"},
            "graph_backward outputs",
        )


def _parse_prepared_parameters(
    document: Mapping[str, object],
    *,
    loss_identity: str | None,
    optimizer_advance: ExportedModuleSpec | None,
    forward_leaf_names: tuple[str, ...],
) -> bool:
    prepared = document.get("prepared_parameters", False)
    if type(prepared) is not bool:
        raise ValueError("exported manifest field 'prepared_parameters' must be a boolean")
    if prepared and (
        loss_identity is not None
        or optimizer_advance is not None
        or forward_leaf_names != ("activation_cache.output_projection",)
    ):
        raise ValueError(
            "prepared_parameters manifest requires forward-only prediction with output leaf only"
        )
    return prepared


def load_exported_manifest(bundle_directory: Path) -> ExportedScenarioManifest:
    """Validate manifest.json and verify every referenced StableHLO MLIR file SHA-256."""

    dir_fd = _open_bundle_directory(bundle_directory)
    try:
        manifest_bytes = _read_regular_file_bytes(dir_fd, "manifest.json")
        document = json.loads(manifest_bytes.decode("utf-8"))
        if not isinstance(document, dict) or document.get("schema") != MANIFEST_SCHEMA:
            raise ValueError(f"unsupported exported bundle schema at {bundle_directory}")
        compute_dtype = _require_string(document, "compute_dtype")
        if compute_dtype not in _ADMITTED_DTYPES:
            raise ValueError(f"unsupported exported manifest compute_dtype: {compute_dtype!r}")
        loss_identity = _require_optional_string(document, "loss_identity")
        if loss_identity is not None and loss_identity not in _ADMITTED_LOSSES:
            raise ValueError(f"unsupported exported manifest loss_identity: {loss_identity!r}")
        parameter_names = _require_string_tuple(document, "parameter_names")
        forward_leaf_names = _require_string_tuple(document, "forward_leaf_names")
        forward_leaf_dtypes = _require_string_tuple(document, "forward_leaf_dtypes")
        if len(forward_leaf_names) != len(forward_leaf_dtypes) or any(
            dtype not in _ADMITTED_DTYPES for dtype in forward_leaf_dtypes
        ):
            raise ValueError("exported manifest forward leaf names and dtypes are mismatched")
        forward = _load_module_spec(dir_fd, document.get("forward"))
        loss_raw = document.get("loss")
        backward_raw = document.get("backward")
        if loss_identity is None:
            if loss_raw is not None or backward_raw is not None:
                raise ValueError(
                    "forward-only exported manifest must not declare loss or backward modules"
                )
            loss_module: ExportedModuleSpec | None = None
            backward: ExportedModuleSpec | None = None
        else:
            if loss_raw is None or backward_raw is None:
                raise ValueError(
                    "supervised exported manifest must declare both loss and backward modules"
                )
            loss_module = _load_module_spec(dir_fd, loss_raw)
            backward = _load_module_spec(dir_fd, backward_raw)
        _validate_graph_modules(forward, loss_module, backward, parameter_names, forward_leaf_names)
        (
            optimizer_variant,
            cohort_count,
            first_beta,
            second_beta,
            optimizer_advance,
            optimizer_parameters,
        ) = _parse_optimizer_section(dir_fd, document, parameter_names)
        prepared_parameters = _parse_prepared_parameters(
            document,
            loss_identity=loss_identity,
            optimizer_advance=optimizer_advance,
            forward_leaf_names=forward_leaf_names,
        )
    finally:
        os.close(dir_fd)

    return ExportedScenarioManifest(
        configuration_sha256=_require_string(document, "configuration_sha256"),
        compute_dtype=compute_dtype,
        loss_identity=loss_identity,
        batch_size=_require_int(document, "batch_size"),
        parameter_names=parameter_names,
        forward_leaf_names=forward_leaf_names,
        forward_leaf_dtypes=forward_leaf_dtypes,
        forward=forward,
        loss=loss_module,
        backward=backward,
        optimizer_variant=optimizer_variant,
        cohort_count=cohort_count,
        first_beta_product_name=first_beta,
        second_beta_product_name=second_beta,
        optimizer_advance=optimizer_advance,
        optimizer_parameters=optimizer_parameters,
        prepared_parameters=prepared_parameters,
    )


__all__ = [
    "MANIFEST_SCHEMA",
    "ExportedModuleSpec",
    "ExportedOptimizerParameterSpec",
    "ExportedScenarioManifest",
    "load_exported_manifest",
]
