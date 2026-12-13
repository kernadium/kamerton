"""Load, validate and resolve per-dataset settings for learning tasks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from kamerton_canonical.configuration import (
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
    WorkloadConfiguration,
)
from kamerton_canonical.data_type import NumericMode

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)
from .datasets import DEFAULT_DATASET, validate_dataset_name
from .result import LEARNING_STEP_COUNT, SHARED_INITIALIZATION_INPUT

SETTINGS_PATH = Path("benchmarks/learning-task-settings.json")
DATASET_SETTINGS_DIRECTORY = Path("benchmarks/learning-datasets")
DEFAULT_TASK_DIRECTORY = Path("build/benchmarks/learning-task")
SUPPORTED_OPTIMIZER_VARIANTS = frozenset({"adamw32", "hybrid_blockwise_adamw8bit"})
_DATASET_ENTRY_FIELDS = frozenset(
    {
        "step_count",
        "heldout_batch_count",
        "minimum_reference_accuracy",
        "parameter_seed",
        "reference_numeric_mode",
        "default_optimizer_variant",
        "supported_optimizer_variants",
        "model_configuration",
        "workload_configuration",
        "optimizer_recipe",
        "threshold_margin",
    }
)
_SETTINGS_FIELDS = _DATASET_ENTRY_FIELDS | frozenset({"schema", "dataset"})
SETTINGS_SCHEMA = "kamerton.learning-task-settings/v1"


@dataclass(frozen=True, slots=True)
class ThresholdMargin:
    """Linear combination weights between canonical reference loss and prior guess loss."""

    reference_weight: int
    guess_weight: int
    divisor: int


@dataclass(frozen=True, slots=True)
class LearningTaskSettings:
    """Authenticated model, batch, optimizer and threshold settings for learning checks."""

    schema: str
    dataset: str
    step_count: int
    heldout_batch_count: int
    minimum_reference_accuracy: float
    parameter_seed: str
    reference_numeric_mode: NumericMode
    default_optimizer_variant: str
    supported_optimizer_variants: tuple[str, ...]
    model_configuration: ModelConfiguration
    workload_configuration: WorkloadConfiguration
    optimizer_recipe: dict[str, float]
    threshold_margin: ThresholdMargin
    source_sha256: str


def _positive_number(value: object, role: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchmarkError("BENCH_LEARNING_TASK", f"{role} must be a finite number")
    numeric = float(value)
    if not np.isfinite(numeric) or (numeric < 0.0 if allow_zero else numeric <= 0.0):
        raise BenchmarkError("BENCH_LEARNING_TASK", f"{role} must stay within valid bounds")
    return numeric


def _parse_model_configuration(document: JsonObject) -> ModelConfiguration:
    require_exact_fields(
        document,
        frozenset(
            {
                "input_width",
                "model_width",
                "intermediate_width",
                "block_count",
                "output_width",
                "output_bias",
                "rms_epsilon",
            }
        ),
        "model_configuration",
    )
    output_bias = document["output_bias"]
    if type(output_bias) is not bool:
        raise BenchmarkError("BENCH_LEARNING_TASK", "output_bias must be explicit boolean")
    return ModelConfiguration(
        input_width=require_integer(document["input_width"], 1, 4096, "input_width"),
        model_width=require_integer(document["model_width"], 1, 4096, "model_width"),
        intermediate_width=require_integer(
            document["intermediate_width"], 1, 8192, "intermediate_width"
        ),
        block_count=require_integer(document["block_count"], 1, 16, "block_count"),
        output_width=require_integer(document["output_width"], 2, 1024, "output_width"),
        output_bias=output_bias,
        rms_epsilon=_positive_number(document["rms_epsilon"], "rms_epsilon"),
    )


def _parse_workload_configuration(document: JsonObject) -> WorkloadConfiguration:
    require_exact_fields(document, frozenset({"batch_size", "loss_identity"}), "workload")
    if require_string(document["loss_identity"], "loss_identity") != "softmax_cross_entropy":
        raise BenchmarkError("BENCH_LEARNING_COVERAGE", "learning task uses softmax_cross_entropy")
    return WorkloadConfiguration(
        batch_size=require_integer(document["batch_size"], 1, 1024, "batch_size"),
        loss_identity="softmax_cross_entropy",
    )


def _parse_optimizer_recipe(document: JsonObject) -> dict[str, float]:
    require_exact_fields(
        document,
        frozenset({"learning_rate", "beta_one", "beta_two", "optimizer_epsilon", "weight_decay"}),
        "optimizer_recipe",
    )
    return {
        "learning_rate": _positive_number(document["learning_rate"], "learning_rate"),
        "beta_one": _positive_number(document["beta_one"], "beta_one"),
        "beta_two": _positive_number(document["beta_two"], "beta_two"),
        "optimizer_epsilon": _positive_number(document["optimizer_epsilon"], "optimizer_epsilon"),
        "weight_decay": _positive_number(document["weight_decay"], "weight_decay", allow_zero=True),
    }


def _parse_threshold_margin(document: JsonObject) -> ThresholdMargin:
    require_exact_fields(
        document, frozenset({"reference_weight", "guess_weight", "divisor"}), "threshold_margin"
    )
    return ThresholdMargin(
        reference_weight=require_integer(document["reference_weight"], 1, 64, "reference_weight"),
        guess_weight=require_integer(document["guess_weight"], 1, 64, "guess_weight"),
        divisor=require_integer(document["divisor"], 1, 128, "divisor"),
    )


def _parse_dataset_entry(schema: str, dataset: str, entry: JsonObject) -> LearningTaskSettings:
    require_exact_fields(entry, _DATASET_ENTRY_FIELDS, f"learning task settings ({dataset})")
    step_count = require_integer(
        entry["step_count"], LEARNING_STEP_COUNT, LEARNING_STEP_COUNT, "step_count"
    )
    heldout_count = require_integer(entry["heldout_batch_count"], 1, 256, "heldout_batch_count")
    minimum_accuracy = _positive_number(
        entry["minimum_reference_accuracy"], "minimum_reference_accuracy"
    )
    if minimum_accuracy > 1.0:
        raise BenchmarkError(
            "BENCH_LEARNING_TASK", "minimum_reference_accuracy must stay within (0, 1]"
        )
    seed = require_string(entry["parameter_seed"], "parameter_seed")
    if seed != SHARED_INITIALIZATION_INPUT["parameter_seed"]:
        raise BenchmarkError("BENCH_LEARNING_START", "learning task seed must stay pinned")
    numeric_mode = require_string(entry["reference_numeric_mode"], "reference_numeric_mode")
    if numeric_mode not in {"bf16", "fp32"}:
        raise BenchmarkError("BENCH_LEARNING_TASK", "reference numeric mode must be bf16 or fp32")
    variants = tuple(
        require_string(value, "supported optimizer")
        for value in require_array(entry["supported_optimizer_variants"], "variants")
    )
    if not variants or not set(variants).issubset(SUPPORTED_OPTIMIZER_VARIANTS):
        raise BenchmarkError("BENCH_LEARNING_COVERAGE", "unsupported learning optimizer variant")
    default_variant = require_string(entry["default_optimizer_variant"], "default variant")
    if default_variant not in variants:
        raise BenchmarkError("BENCH_LEARNING_COVERAGE", "default optimizer must be supported")
    return LearningTaskSettings(
        schema=schema,
        dataset=dataset,
        step_count=step_count,
        heldout_batch_count=heldout_count,
        minimum_reference_accuracy=minimum_accuracy,
        parameter_seed=seed,
        reference_numeric_mode=cast(NumericMode, numeric_mode),
        default_optimizer_variant=default_variant,
        supported_optimizer_variants=variants,
        model_configuration=_parse_model_configuration(
            require_object(entry["model_configuration"], "model_configuration")
        ),
        workload_configuration=_parse_workload_configuration(
            require_object(entry["workload_configuration"], "workload_configuration")
        ),
        optimizer_recipe=_parse_optimizer_recipe(
            require_object(entry["optimizer_recipe"], "optimizer_recipe")
        ),
        threshold_margin=_parse_threshold_margin(
            require_object(entry["threshold_margin"], "threshold_margin")
        ),
        source_sha256=sha256_bytes(canonical_json_bytes({"dataset": dataset, **entry})),
    )


def _load_single_settings_file(resolved_root: Path, candidate: Path) -> LearningTaskSettings:
    raw_path = candidate if candidate.is_absolute() else resolved_root / candidate
    if raw_path.is_symlink():
        raise BenchmarkError("BENCH_LEARNING_TASK", "learning-task settings cannot be a symlink")
    resolved_path = raw_path.resolve(strict=True)
    if not resolved_path.is_relative_to(resolved_root):
        raise BenchmarkError("BENCH_LEARNING_TASK", "learning-task settings escape repository")
    document = load_json(resolved_path, "learning task settings")
    schema = require_string(document.get("schema"), "learning task settings schema")
    if schema != SETTINGS_SCHEMA:
        raise BenchmarkError("BENCH_LEARNING_TASK", "learning task settings version is unsupported")
    require_exact_fields(document, _SETTINGS_FIELDS, "learning task settings")
    dataset_name = validate_dataset_name(require_string(document["dataset"], "dataset"))
    entry = {key: value for key, value in document.items() if key not in {"schema", "dataset"}}
    return _parse_dataset_entry(schema, dataset_name, entry)


def _load_extra_dataset_settings(
    resolved_root: Path, entries: dict[str, LearningTaskSettings]
) -> None:
    extra_directory = resolved_root / DATASET_SETTINGS_DIRECTORY
    if extra_directory.is_symlink():
        raise BenchmarkError(
            "BENCH_LEARNING_TASK", "learning datasets directory cannot be a symlink"
        )
    if not extra_directory.exists():
        return
    if not extra_directory.is_dir():
        raise BenchmarkError("BENCH_LEARNING_TASK", "learning datasets path is not a directory")
    for child in sorted(extra_directory.iterdir()):
        if child.is_symlink() or not child.is_file() or child.suffix != ".json":
            raise BenchmarkError(
                "BENCH_LEARNING_TASK",
                f"unexpected entry '{child.name}' in {DATASET_SETTINGS_DIRECTORY.as_posix()}",
            )
        expected_name = validate_dataset_name(child.stem)
        parsed = _load_single_settings_file(resolved_root, child)
        if parsed.dataset != expected_name:
            raise BenchmarkError(
                "BENCH_LEARNING_DATASET",
                f"dataset settings file '{child.name}' declares dataset '{parsed.dataset}'",
            )
        if parsed.dataset in entries:
            raise BenchmarkError(
                "BENCH_LEARNING_DATASET",
                f"duplicate learning dataset settings for '{parsed.dataset}'",
            )
        entries[parsed.dataset] = parsed


def _load_settings_entries(
    repository_root: Path, settings_path: Path | None = None
) -> tuple[str, dict[str, LearningTaskSettings]]:
    resolved_root = repository_root.resolve(strict=True)
    if settings_path is not None:
        parsed = _load_single_settings_file(resolved_root, settings_path)
        return parsed.dataset, {parsed.dataset: parsed}
    default_entry = _load_single_settings_file(resolved_root, SETTINGS_PATH)
    entries = {default_entry.dataset: default_entry}
    _load_extra_dataset_settings(resolved_root, entries)
    return default_entry.dataset, entries


def available_learning_datasets(
    repository_root: Path, settings_path: Path | None = None
) -> tuple[str, ...]:
    """Return sorted dataset names declared in learning-task settings."""
    _default, entries = _load_settings_entries(repository_root, settings_path)
    return tuple(sorted(entries))


def load_learning_settings(
    repository_root: Path,
    settings_path: Path | None = None,
    *,
    dataset: str | None = None,
) -> LearningTaskSettings:
    """Load and validate one named dataset entry from learning-task settings."""
    default_name, entries = _load_settings_entries(repository_root, settings_path)
    selected = default_name if dataset is None else validate_dataset_name(dataset)
    if selected not in entries:
        configured = ", ".join(sorted(entries))
        raise BenchmarkError(
            "BENCH_LEARNING_DATASET",
            f"unknown learning dataset '{selected}'; configured datasets: {configured}",
        )
    return entries[selected]


def default_output_directory(dataset: str) -> Path:
    """Return the default build/ artifact folder for a named learning dataset."""
    validated = validate_dataset_name(dataset)
    if validated == DEFAULT_DATASET:
        return DEFAULT_TASK_DIRECTORY
    return DEFAULT_TASK_DIRECTORY.with_name(
        f"{DEFAULT_TASK_DIRECTORY.name}-{validated.replace('_', '-')}"
    )


def optimizer_configuration(settings: LearningTaskSettings, variant: str) -> OptimizerConfiguration:
    """Build the canonical OptimizerConfiguration for a learning task variant."""
    recipe = settings.optimizer_recipe
    return OptimizerConfiguration(
        optimizer_variant=cast(OptimizerVariant, variant),
        learning_rate=recipe["learning_rate"],
        beta_one=recipe["beta_one"],
        beta_two=recipe["beta_two"],
        optimizer_epsilon=recipe["optimizer_epsilon"],
        weight_decay=recipe["weight_decay"],
        variant_payload=OptimizerVariantPayload(),
    )


def canonical_execution(numeric_mode: NumericMode) -> ExecutionConfiguration:
    """Return canonical host CPU reference execution configuration."""
    return ExecutionConfiguration(
        engine_id="kamerton_canonical",
        backend_id="cpu_reference",
        provider_id="canonical_reference",
        configuration_id=f"canonical_cpu_{numeric_mode}",
        target_id="cpu",
        device_id="host_cpu",
        master_dtype="fp32",
        compute_dtype=numeric_mode,
        accumulation_dtype="fp64",
        storage_dtype=numeric_mode,
        materialization_permission="forbid",
    )


def resolve_output_directory(root: Path, output_directory: Path | None) -> Path:
    """Contain generated learning artifacts inside the repository root without symlinks."""
    resolved_root = root.resolve(strict=True)
    target = DEFAULT_TASK_DIRECTORY if output_directory is None else output_directory
    candidate = target if target.is_absolute() else resolved_root / target
    for ancestor in (candidate, *candidate.parents):
        if ancestor == resolved_root:
            break
        if ancestor.exists() and ancestor.is_symlink():
            raise BenchmarkError("BENCH_LEARNING_OUTPUT", "learning output traverses a symlink")
    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(resolved_root) or resolved == resolved_root:
        raise BenchmarkError("BENCH_LEARNING_OUTPUT", "learning output escapes repository root")
    return resolved


def write_clean_bytes(path: Path, payload: bytes) -> None:
    """Atomically write regular artifact bytes without following symlinks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise BenchmarkError("BENCH_LEARNING_OUTPUT", f"refusing symlink artifact path {path}")
    temporary = path.with_name(f".{path.name}.staging")
    temporary.write_bytes(payload)
    temporary.replace(path)
