"""TEST_ONLY teacher task bytes for the release learning check; never a release task."""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from kamerton_benchmark.jsonio import JsonObject, JsonValue, canonical_json_bytes, load_json
from kamerton_benchmark.learning.check import LearningInvocation
from kamerton_benchmark.learning.result import LEARNING_STEP_COUNT, ReferenceThreshold
from kamerton_benchmark.learning.task import LearningTask
from kamerton_benchmark.measurement.measurement_work import StorageContext
from kamerton_benchmark.models import BenchmarkCell
from kamerton_benchmark.ordinary.ordinary_requests import configuration
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import WorkerClient
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
    encode_optimizer_state_artifact,
)

from learning.learning_fake_route import (
    FAKE_EXECUTION,
    FakeLearningRoute,
    initial_payloads,
    tensorpack,
)

_SHAPE = (2, 2)
_TEACHER = np.array([[1.0, -2.0], [0.5, 3.0]])
_HELDOUT_COUNT = 2


@dataclass(frozen=True, slots=True)
class TeacherTask:
    profile: JsonObject
    cell: BenchmarkCell
    task: LearningTask
    guess_loss: float


def retain(root: Path, name: str, payload: bytes) -> JsonObject:
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_bytes(payload)
    return {"path": name, "byte_count": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def _batch(root: Path, name: str, features: np.ndarray) -> JsonObject:
    return {
        "input": retain(root, name + "-input", tensorpack("input", features)),
        "target": retain(root, name + "-target", tensorpack("target", features @ _TEACHER)),
    }


def _profile(root: Path, generator: np.random.Generator, seed: str) -> JsonObject:
    original = load_json(
        Path(__file__).resolve().parents[4]
        / "benchmarks/profiles/dotnet_educational-tiny-ordinary-train.json",
        "TEST_ONLY tiny shapes",
    )
    return {
        "schema": "kamerton.benchmark-workload/v1",
        **{
            name: original[name]
            for name in ("model_configuration", "workload_configuration", "optimizer_configuration")
        },
        "initialization_input": retain(
            root, "source/seed.json", canonical_json_bytes({"parameter_seed": seed})
        ),
        "freeze_selection": retain(
            root, "source/freeze.json", canonical_json_bytes({"frozen_cohort_ordinals": []})
        ),
        "scenario_manifest": retain(
            root, "source/scenario.json", canonical_json_bytes({"TEST_ONLY_LEARNING": True})
        ),
        "steps": [
            _batch(root, f"source/train/{ordinal:04d}", generator.standard_normal(_SHAPE))
            for ordinal in range(LEARNING_STEP_COUNT)
        ],
    }


def reference_start(root: Path, profile: JsonObject) -> JsonObject:
    """The fake's own start; only the descriptor's route-local configuration hash differs."""
    payloads = initial_payloads(configuration(profile, FAKE_EXECUTION, training=False), _SHAPE)
    descriptor = payloads["initial_optimizer_state"]
    artifact = decode_optimizer_state_artifact(
        descriptor,
        expected_byte_count=len(descriptor),
        expected_sha256=hashlib.sha256(descriptor).hexdigest(),
    )
    payloads["initial_optimizer_state"] = encode_optimizer_state_artifact(
        dataclasses.replace(artifact, configuration_sha256="c" * 64)
    )
    return {role: retain(root, "reference/" + role, payload) for role, payload in payloads.items()}


def teacher_task(root: Path, *, seed: str = "0x000000000000001f") -> TeacherTask:
    """A linear teacher with fresh ordered batches and two unseen batches."""
    generator = np.random.default_rng(20261107)
    profile = _profile(root, generator, seed)
    heldout_features = [generator.standard_normal(_SHAPE) for _ in range(_HELDOUT_COUNT)]
    heldout = tuple(
        _batch(root, f"source/heldout/{ordinal:04d}", features)
        for ordinal, features in enumerate(heldout_features)
    )
    targets = np.concatenate([features @ _TEACHER for features in heldout_features])
    # Best input-ignoring constant on the unseen rows: per-output mean, so MSE is the variance.
    guess = float(np.mean(np.var(targets, axis=0)))
    cell = BenchmarkCell(
        "TEST_ONLY_learning",
        "dotnet_educational",
        "cpu_scalar",
        "TEST_ONLY",
        "TEST_ONLY",
        "train",
        FAKE_EXECUTION,
        1,
        10,
        1,
        training_profile=retain(root, "source/workload.json", canonical_json_bytes(profile)),
    )
    return TeacherTask(profile, cell, LearningTask(reference_start(root, profile), heldout), guess)


def midpoint_threshold(root: Path, teacher: TeacherTask, *, workload: str = "") -> LearningTask:
    """A synthetic pass mark half way between a perfect reference and the guess."""
    heldout: list[JsonValue] = list(teacher.task.heldout_batches)
    threshold = ReferenceThreshold(0.0, teacher.guess_loss, teacher.guess_loss / 2, {})
    record = threshold.record_document(
        workload or hashlib.sha256(canonical_json_bytes(teacher.profile)).hexdigest(), heldout
    )
    reference = retain(root, "reference/threshold.json", canonical_json_bytes(record))
    return dataclasses.replace(
        teacher.task, threshold=dataclasses.replace(threshold, reference_record=reference)
    )


@dataclass(frozen=True, slots=True)
class LearningBank:
    root: Path
    teacher: TeacherTask
    task: LearningTask
    route: FakeLearningRoute
    invocation: LearningInvocation

    def result_document(self) -> JsonObject:
        return load_json(
            self.invocation.storage.directory / "learning-result.json", "TEST_ONLY result"
        )


def route_check(log_directory: Path, *, run_completed: bool) -> JsonObject:
    """A recorded stand-in for the caller's route verification; it verifies nothing."""
    return {
        "kind": "TEST_ONLY_route_check",
        "log_directory": log_directory.name,
        "run_completed": run_completed,
    }


def learning_bank(root: Path, store: FileStore, behaviour: str) -> LearningBank:
    teacher = teacher_task(root)
    bundle = store.create_directory(Path("bundle"))
    route = FakeLearningRoute(bundle, behaviour, _SHAPE)
    binding: JsonObject = {
        "engine_id": "dotnet_educational",
        "producer_identity_sha256": route.evidence["producer_identity_sha256"],
    }
    invocation = LearningInvocation(
        root,
        StorageContext(store, bundle),
        teacher.cell,
        cast(WorkerClient, route),
        binding,
        route_check,
    )
    return LearningBank(root, teacher, midpoint_threshold(root, teacher), route, invocation)
