"""Profile work-count resolution from registered committed benchmark profiles."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from ...hardware_limits.task_limits import (
    TaskWork,
    TrainingTaskWork,
    forward_work,
    training_work,
)
from ...hardware_limits.work_model.model_types import MAXIMUM_DIMENSION, FloatFormat
from ...jsonio import BenchmarkError, load_json, require_integer, require_object
from ...training_timing.training_profiles import load_training_profile
from .routes import registered_profile_paths


def registered_point_work(
    root: Path, profile_id: str, operation: str, operand: FloatFormat
) -> TaskWork | TrainingTaskWork:
    """Compute exact matrix work and moved bytes from the registered profile."""
    registered = registered_profile_paths(root)
    entry = registered.get(profile_id)
    if entry is None or entry[0] != operation:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"unregistered profile {profile_id}")
    return _batch_and_work(root, entry[1], operation, operand)[1]


def registered_batch_work(
    root: Path, operand: FloatFormat
) -> Iterator[tuple[int, TaskWork | TrainingTaskWork]]:
    """Yield the same work used for public rows, authenticating the roster once."""
    for operation, path in registered_profile_paths(root).values():
        yield _batch_and_work(root, path, operation, operand)


def _batch_and_work(
    root: Path, profile_path: Path, operation: str, operand: FloatFormat
) -> tuple[int, TaskWork | TrainingTaskWork]:
    if operation == "forward":
        doc = load_json(profile_path, "registered network profile")
        model = require_object(doc.get("model_configuration"), "model configuration")
        workload = require_object(doc.get("workload_configuration"), "workload configuration")
        batch_size = require_integer(workload.get("batch_size"), 1, MAXIMUM_DIMENSION, "batch size")
        return batch_size, forward_work(model, batch_size, operand)
    if operation == "ordinary_train_session_completed_work_v1":
        profile = load_training_profile(root, profile_path.relative_to(root))
        doc = load_json(root / profile.workload.source_path, "registered network profile")
        model = require_object(doc.get("model_configuration"), "model configuration")
        batch_size = int(profile.workload.batch_size)
        return batch_size, training_work(
            model,
            batch_size,
            operand,
            optimizer=str(profile.optimizer_variant),
        )
    raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"unsupported operation {operation}")


__all__ = ["registered_batch_work", "registered_point_work"]
