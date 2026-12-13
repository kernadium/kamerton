"""Generate and reuse authenticated named-dataset learning-task files."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationRecord,
    serialize_configuration,
)
from kamerton_canonical.tensorpack.records import TensorDType
from numpy.typing import NDArray

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    sha256_bytes,
)
from ..ordinary.ordinary_train import INITIAL_ROLES
from ..storage.artifacts import file_record
from .datasets import DEFAULT_DATASET, DatasetAdapter, resolve_dataset
from .reference_task import (
    HELDOUT_ROW_STREAM_ID,
    TRAIN_ROW_STREAM_ID,
    SplitBatches,
    compute_canonical_reference_metrics,
    create_reference_context,
    empirical_guess_loss,
    encode_tensor,
    select_nonrepeating_indices,
)
from .result import SHARED_INITIALIZATION_INPUT, ReferenceThreshold
from .settings import (
    LearningTaskSettings,
    canonical_execution,
    default_output_directory,
    load_learning_settings,
    optimizer_configuration,
    resolve_output_directory,
    write_clean_bytes,
)
from .task import LearningTask, load_task, validate_task


@dataclass(frozen=True, slots=True)
class PreparedLearningTask:
    """Generated or reused authenticated learning-task artifacts inside build/."""

    output_directory: Path
    task_path: Path
    workload_path: Path
    task: LearningTask
    workload_document: JsonObject
    optimizer_variant: str
    cached: bool
    dataset: str = DEFAULT_DATASET


@dataclass(frozen=True, slots=True)
class _BatchGroupRequest:
    root: Path
    directory: Path
    prefix: str
    count: int
    batch_size: int


@dataclass(frozen=True, slots=True)
class _ThresholdBuildInput:
    root: Path
    variant_directory: Path
    settings: LearningTaskSettings
    initial_references: JsonObject
    heldout_references: list[JsonObject]
    workload_bytes: bytes


def _load_dataset_split(
    dataset: str,
    cache_directory: Path,
    split: str,
    *,
    dataset_registry: Mapping[str, DatasetAdapter] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.uint32]]:
    adapter = resolve_dataset(dataset, registry=dataset_registry)
    return adapter.load_split(cache_directory, split)


def _load_split_batches(
    cache_directory: Path,
    settings: LearningTaskSettings,
    *,
    dataset_registry: Mapping[str, DatasetAdapter] | None = None,
) -> SplitBatches:
    model = settings.model_configuration
    batch_size = settings.workload_configuration.batch_size
    train_needed = settings.step_count * batch_size
    heldout_needed = settings.heldout_batch_count * batch_size
    raw_train_images, raw_train_labels = _load_dataset_split(
        settings.dataset, cache_directory, "train", dataset_registry=dataset_registry
    )
    raw_heldout_images, raw_heldout_labels = _load_dataset_split(
        settings.dataset, cache_directory, "test", dataset_registry=dataset_registry
    )
    if raw_train_images.shape[0] < train_needed or raw_heldout_images.shape[0] < heldout_needed:
        raise BenchmarkError("BENCH_LEARNING_DATASET", "dataset split has too few rows for task")
    if (
        raw_train_images.shape[1] != model.input_width
        or raw_heldout_images.shape[1] != model.input_width
    ):
        raise BenchmarkError("BENCH_LEARNING_DATASET", "dataset image width differs from settings")
    seed = int(settings.parameter_seed[2:], 16)
    train_indices = select_nonrepeating_indices(
        raw_train_images.shape[0],
        train_needed,
        stream_id=TRAIN_ROW_STREAM_ID,
        seed=seed,
    )
    heldout_indices = select_nonrepeating_indices(
        raw_heldout_images.shape[0],
        heldout_needed,
        stream_id=HELDOUT_ROW_STREAM_ID,
        seed=seed,
    )
    train_images = np.ascontiguousarray(raw_train_images[train_indices], dtype=np.float32)
    train_labels = np.ascontiguousarray(raw_train_labels[train_indices], dtype=np.uint32)
    heldout_images = np.ascontiguousarray(raw_heldout_images[heldout_indices], dtype=np.float32)
    heldout_labels = np.ascontiguousarray(raw_heldout_labels[heldout_indices], dtype=np.uint32)
    if bool(np.any(train_labels >= model.output_width)) or bool(
        np.any(heldout_labels >= model.output_width)
    ):
        raise BenchmarkError("BENCH_LEARNING_DATASET", "dataset label exceeds configured classes")
    hasher = hashlib.sha256()
    for array in (train_images, train_labels, heldout_images, heldout_labels):
        hasher.update(array.tobytes())
    return SplitBatches(
        train_images=train_images,
        train_labels=train_labels,
        heldout_images=heldout_images,
        heldout_labels=heldout_labels,
        digest_sha256=hasher.hexdigest(),
    )


def _write_batch_group(
    request: _BatchGroupRequest,
    images: NDArray[np.float32],
    labels: NDArray[np.uint32],
) -> tuple[list[JsonObject], tuple[tuple[bytes, bytes], ...]]:
    references: list[JsonObject] = []
    payloads: list[tuple[bytes, bytes]] = []
    for ordinal in range(request.count):
        start = ordinal * request.batch_size
        stop = start + request.batch_size
        input_payload = encode_tensor("input", TensorDType.FP32, images[start:stop])
        target_payload = encode_tensor("target", TensorDType.UINT32, labels[start:stop])
        input_path = request.directory / f"{request.prefix}_{ordinal:04d}_input.tpk"
        target_path = request.directory / f"{request.prefix}_{ordinal:04d}_target.tpk"
        if not input_path.is_file() or input_path.read_bytes() != input_payload:
            write_clean_bytes(input_path, input_payload)
        if not target_path.is_file() or target_path.read_bytes() != target_payload:
            write_clean_bytes(target_path, target_payload)
        references.append(
            {
                "input": file_record(request.root, input_path),
                "target": file_record(request.root, target_path),
            }
        )
        payloads.append((input_payload, target_payload))
    return references, tuple(payloads)


def _cached_task_if_valid(
    root: Path,
    output_directory: Path,
    variant: str,
    receipt_key: JsonObject,
) -> PreparedLearningTask | None:
    variant_directory = output_directory / "variants" / variant
    receipt_path = variant_directory / "generation-receipt.json"
    task_path = variant_directory / "task.json"
    workload_path = variant_directory / "workload.json"
    if not (receipt_path.is_file() and task_path.is_file() and workload_path.is_file()):
        return None
    try:
        if load_json(receipt_path, "learning task receipt") != receipt_key:
            return None
        task = load_task(task_path)
        if task.threshold is None or task.threshold.reference_accuracy is None:
            return None
        workload = load_json(workload_path, "learning workload", canonical=True)
        validate_task(root, workload, task)
    except BenchmarkError, OSError, ValueError:
        return None
    active_task = output_directory / "task.json"
    write_clean_bytes(active_task, task_path.read_bytes())
    return PreparedLearningTask(
        output_directory=output_directory,
        task_path=active_task,
        workload_path=workload_path,
        task=task,
        workload_document=workload,
        optimizer_variant=variant,
        cached=True,
        dataset=str(receipt_key["dataset"]),
    )


def _write_variant_workload(
    root: Path,
    variant_directory: Path,
    settings: LearningTaskSettings,
    variant: str,
    train_references: list[JsonObject],
) -> tuple[Path, JsonObject, bytes]:
    seed_path = variant_directory / "seed.json"
    freeze_path = variant_directory / "freeze.json"
    manifest_path = variant_directory / "scenario-manifest.json"
    write_clean_bytes(seed_path, canonical_json_bytes(SHARED_INITIALIZATION_INPUT))
    write_clean_bytes(freeze_path, canonical_json_bytes({"frozen_cohort_ordinals": []}))
    write_clean_bytes(
        manifest_path,
        canonical_json_bytes(
            {
                "schema": "kamerton.learning-scenario-manifest/v1",
                "dataset": settings.dataset,
                "row_selection": "prng001_philox4x32_10_rejection32",
                "row_selection_ordinals_status": "queued_for_scen001_registration",
                "train_row_stream_id": f"0x{TRAIN_ROW_STREAM_ID:016x}",
                "heldout_row_stream_id": f"0x{HELDOUT_ROW_STREAM_ID:016x}",
                "optimizer_variant": variant,
                "parameter_seed": settings.parameter_seed,
                "step_count": settings.step_count,
                "heldout_batch_count": settings.heldout_batch_count,
                "canonical_case": False,
                "accepted_baseline": False,
                "training_qualification": False,
                "publication_eligible": False,
            }
        ),
    )
    canonical_configuration = parse_json_bytes(
        serialize_configuration(
            ConfigurationRecord(
                contract_id=CONFIGURATION_CONTRACT_ID,
                model_configuration=settings.model_configuration,
                workload_configuration=settings.workload_configuration,
                optimizer_configuration=optimizer_configuration(settings, variant),
                execution_configuration=canonical_execution(settings.reference_numeric_mode),
            )
        ),
        "canonical learning configuration",
    )
    workload_document: JsonObject = {
        "schema": "kamerton.benchmark-workload/v1",
        "model_configuration": canonical_configuration["model_configuration"],
        "workload_configuration": canonical_configuration["workload_configuration"],
        "optimizer_configuration": canonical_configuration["optimizer_configuration"],
        "initialization_input": file_record(root, seed_path),
        "freeze_selection": file_record(root, freeze_path),
        "scenario_manifest": file_record(root, manifest_path),
        "steps": cast(list[JsonValue], train_references),
    }
    workload_bytes = canonical_json_bytes(workload_document)
    workload_path = variant_directory / "workload.json"
    write_clean_bytes(workload_path, workload_bytes)
    return workload_path, workload_document, workload_bytes


def _write_threshold_and_task(
    build_input: _ThresholdBuildInput,
    reference_loss: float,
    guess_loss: float,
    reference_accuracy: float,
) -> bytes:
    margin = build_input.settings.threshold_margin
    minimum_accuracy = build_input.settings.minimum_reference_accuracy
    maximum_loss = (
        margin.reference_weight * reference_loss + margin.guess_weight * guess_loss
    ) / float(margin.divisor)
    threshold_path = build_input.variant_directory / "reference-threshold.json"
    placeholder = ReferenceThreshold(
        reference_loss=reference_loss,
        guess_loss=guess_loss,
        maximum_loss=maximum_loss,
        reference_record={"path": "pending", "byte_count": 1, "sha256": "0" * 64},
        reference_accuracy=reference_accuracy,
        minimum_reference_accuracy=minimum_accuracy,
    )
    write_clean_bytes(
        threshold_path,
        canonical_json_bytes(
            placeholder.record_document(
                sha256_bytes(build_input.workload_bytes),
                cast(list[JsonValue], build_input.heldout_references),
            )
        ),
    )
    threshold = ReferenceThreshold(
        reference_loss=reference_loss,
        guess_loss=guess_loss,
        maximum_loss=maximum_loss,
        reference_record=file_record(build_input.root, threshold_path),
        reference_accuracy=reference_accuracy,
        minimum_reference_accuracy=minimum_accuracy,
    )
    threshold.validate()
    task_bytes = canonical_json_bytes(
        {
            "schema": "kamerton.learning-task/v1",
            "reference_initial_state": build_input.initial_references,
            "heldout_batches": cast(list[JsonValue], build_input.heldout_references),
            "threshold": {
                "reference_loss": threshold.reference_loss,
                "guess_loss": threshold.guess_loss,
                "maximum_loss": threshold.maximum_loss,
                "reference_accuracy": threshold.reference_accuracy,
                "minimum_reference_accuracy": threshold.minimum_reference_accuracy,
                "reference_record": threshold.reference_record,
            },
        }
    )
    write_clean_bytes(build_input.variant_directory / "task.json", task_bytes)
    return task_bytes


def _write_initial_artifacts(
    root: Path, variant_directory: Path, initial_payloads: dict[str, bytes]
) -> JsonObject:
    initial_references: JsonObject = {}
    for role in INITIAL_ROLES.values():
        extension = ".tpk" if "parameters" in role or "tensorpack" in role else ".json"
        artifact_path = variant_directory / f"{role}{extension}"
        write_clean_bytes(artifact_path, initial_payloads[role])
        initial_references[role] = file_record(root, artifact_path)
    return initial_references


def _write_all_batches(
    root: Path,
    batch_directory: Path,
    settings: LearningTaskSettings,
    batches: SplitBatches,
) -> tuple[list[JsonObject], list[JsonObject], tuple[tuple[bytes, bytes], ...]]:
    batch_size = settings.workload_configuration.batch_size
    train_references, train_payloads = _write_batch_group(
        _BatchGroupRequest(root, batch_directory, "train", settings.step_count, batch_size),
        batches.train_images,
        batches.train_labels,
    )
    heldout_references, _ = _write_batch_group(
        _BatchGroupRequest(
            root, batch_directory, "heldout", settings.heldout_batch_count, batch_size
        ),
        batches.heldout_images,
        batches.heldout_labels,
    )
    return train_references, heldout_references, train_payloads


def _generation_receipt(
    settings: LearningTaskSettings, variant: str, batches: SplitBatches
) -> JsonObject:
    return {
        "schema": "kamerton.learning-task-generation/v1",
        "dataset": settings.dataset,
        "row_selection": "prng001_philox4x32_10_rejection32",
        "minimum_reference_accuracy": settings.minimum_reference_accuracy,
        "settings_sha256": settings.source_sha256,
        "optimizer_variant": variant,
        "dataset_digest_sha256": batches.digest_sha256,
    }


def _require_minimum_reference_accuracy(reference_accuracy: float, minimum_accuracy: float) -> None:
    if not math.isfinite(reference_accuracy) or reference_accuracy < minimum_accuracy:
        raise BenchmarkError(
            "BENCH_LEARNING_THRESHOLD",
            f"canonical reference held-out accuracy {reference_accuracy:.4f} is below "
            f"minimum {minimum_accuracy:.4f}",
        )


@dataclass(frozen=True, slots=True)
class TaskGenerationOptions:
    """Optional named-dataset, variant, path and registry overrides for task generation."""

    dataset: str | None = None
    optimizer_variant: str | None = None
    output_directory: Path | None = None
    settings_path: Path | None = None
    dataset_registry: Mapping[str, DatasetAdapter] | None = None


@dataclass(frozen=True, slots=True)
class _MaterializationRequest:
    root: Path
    resolved_output: Path
    settings: LearningTaskSettings
    variant: str
    batches: SplitBatches
    receipt_key: JsonObject


def _materialize_learning_task(request: _MaterializationRequest) -> PreparedLearningTask:
    variant_directory = request.resolved_output / "variants" / request.variant
    train_references, heldout_references, train_payloads = _write_all_batches(
        request.root, request.resolved_output / "batches", request.settings, request.batches
    )
    reference_context = create_reference_context(request.settings, request.variant)
    initial_references = _write_initial_artifacts(
        request.root, variant_directory, reference_context.initial_payloads
    )
    workload_path, workload_document, workload_bytes = _write_variant_workload(
        request.root, variant_directory, request.settings, request.variant, train_references
    )
    reference_loss, reference_accuracy = compute_canonical_reference_metrics(
        reference_context, request.batches, train_payloads
    )
    _require_minimum_reference_accuracy(
        reference_accuracy, request.settings.minimum_reference_accuracy
    )
    guess_loss = empirical_guess_loss(
        request.batches.heldout_labels, request.settings.model_configuration.output_width
    )
    task_bytes = _write_threshold_and_task(
        _ThresholdBuildInput(
            root=request.root,
            variant_directory=variant_directory,
            settings=request.settings,
            initial_references=initial_references,
            heldout_references=heldout_references,
            workload_bytes=workload_bytes,
        ),
        reference_loss,
        guess_loss,
        reference_accuracy,
    )
    write_clean_bytes(
        variant_directory / "generation-receipt.json", canonical_json_bytes(request.receipt_key)
    )
    active_task = request.resolved_output / "task.json"
    write_clean_bytes(active_task, task_bytes)
    loaded_task = load_task(active_task)
    validate_task(request.root, workload_document, loaded_task)
    return PreparedLearningTask(
        output_directory=request.resolved_output,
        task_path=active_task,
        workload_path=workload_path,
        task=loaded_task,
        workload_document=workload_document,
        optimizer_variant=request.variant,
        cached=False,
        dataset=request.settings.dataset,
    )


def prepare_learning_task(
    repository_root: Path,
    cache_directory: Path,
    *,
    optimizer_variant: str | None = None,
    output_directory: Path | None = None,
    options: TaskGenerationOptions | None = None,
) -> PreparedLearningTask:
    """Materialize or reuse a named learning dataset's task and reference thresholds."""
    resolved_options = (
        TaskGenerationOptions(
            optimizer_variant=optimizer_variant, output_directory=output_directory
        )
        if options is None
        else options
    )
    root = repository_root.resolve(strict=True)
    settings = load_learning_settings(
        root, resolved_options.settings_path, dataset=resolved_options.dataset
    )
    variant = (
        settings.default_optimizer_variant
        if resolved_options.optimizer_variant is None
        else resolved_options.optimizer_variant
    )
    if variant not in settings.supported_optimizer_variants:
        raise BenchmarkError(
            "BENCH_LEARNING_COVERAGE", f"unsupported learning optimizer variant: {variant}"
        )
    target_directory = (
        default_output_directory(settings.dataset)
        if resolved_options.output_directory is None
        else resolved_options.output_directory
    )
    resolved_output = resolve_output_directory(root, target_directory)
    batches = _load_split_batches(
        cache_directory, settings, dataset_registry=resolved_options.dataset_registry
    )
    receipt_key = _generation_receipt(settings, variant, batches)
    cached = _cached_task_if_valid(root, resolved_output, variant, receipt_key)
    if cached is not None:
        return cached
    return _materialize_learning_task(
        _MaterializationRequest(
            root=root,
            resolved_output=resolved_output,
            settings=settings,
            variant=variant,
            batches=batches,
            receipt_key=receipt_key,
        )
    )
