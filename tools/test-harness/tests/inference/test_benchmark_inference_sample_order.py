"""Structural sample-order controls only, not engine timing or numerical evidence."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from benchmark_replay_support import synthetic_completion, synthetic_execution
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement import measurement_samples
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_samples import SampleObservation
from kamerton_benchmark.publication.child_observation import DIRECT_SCOPE, SCHEMA
from kamerton_benchmark.publication.same_computation import same_computation
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.store import FileStore

_DURATION_NS = 1234
_FORWARD_COUNT = 7


class _StoppedWorker:
    def __init__(self, store: FileStore, bundle: Path, events: list[str]) -> None:
        self.store, self.bundle, self.events = store, bundle, events
        self.clock_stopped = False

    def execute(self, relative: str, timeout: int, operation: str, *, measure: bool) -> JsonObject:
        assert timeout == 1 and operation == "forward" and measure is True
        self.events.append("worker_start")
        sample = self.bundle / relative
        self.store.create_once_bytes(sample / "outputs/output", b"TEST_ONLY_OUTPUT")
        request = load_json(sample / "request.json", "synthetic request")
        output = {
            **require_object(require_array(request["expected_outputs"], "outputs")[0], "output"),
            "byte_count": str(len(b"TEST_ONLY_OUTPUT")),
            "sha256": sha256_bytes(b"TEST_ONLY_OUTPUT"),
        }
        self.store.create_once_json(
            sample / "outputs/report.json", synthetic_completion(request, [output])
        )
        consumed: list[JsonValue] = [
            file_record(sample, sample / path) for path in ("outputs/output", "outputs/report.json")
        ]
        self.clock_stopped = True
        self.events.append("worker_stop_after_consumption")
        return {
            "status": "succeeded",
            "exit_code": 0,
            "duration_ns": _DURATION_NS,
            "timing_scope": "host_clock_ordinary_invocation_through_final_artifact_consumption",
            "completion_files": consumed,
            "child_affinity_observation": {
                "schema": SCHEMA,
                "status": "observed",
                "process_id": 123,
                "cpus": [3, 4],
                "sample_count": 1,
                "consistent": True,
                "scope": DIRECT_SCOPE,
            },
            "utilization": {},
        }

    def prepare(
        self, _root: object, _storage: object, _work: object, invocation: object
    ) -> JsonObject:
        directory = cast(SimpleNamespace, invocation).directory
        _binding, request, _report = synthetic_execution(0)
        request.update(verb="forward", requested_execution={})
        request["expected_outputs"] = [
            {
                "name": "output",
                "path": "outputs/output",
                "contract_id": "kamerton:tensorpack:1.0",
                "media_type": "application/vnd.kamerton.tensorpack.v1",
            }
        ]
        self.store.create_once_json(directory / "request.json", request)
        # Fixed-count preparation retains its known final target before the worker starts.
        self.store.create_once_bytes(directory / "loss-target", b"TEST_ONLY_TARGET")
        return request


def test_should_compute_loss_after_stop_when_an_ordinary_forward_sample_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A synthetic worker whose externally measured completion has already stopped.
    events: list[str] = []
    with closing(FileStore(tmp_path / "store")) as store:
        bundle = store.create_directory(Path("work/cell"))
        worker = _StoppedWorker(store, bundle, events)
        binding = synthetic_execution(0)[0]
        binding["same_computation"] = same_computation({}, ["fixture"], [3, 4], None, ())
        context = cast(
            MeasurementContext,
            SimpleNamespace(
                root=tmp_path,
                store=store,
                bundle=bundle,
                profile={},
                plan=SimpleNamespace(measurement_parameters={}),
                deadline_ns=None,
                adaptive_context=None,
                cell=SimpleNamespace(
                    operation="forward",
                    timeout_seconds=1,
                    effective_preparation_timeout_seconds=1,
                    requested_execution={},
                ),
                worker=worker,
                binding=binding,
            ),
        )
        scope: JsonObject = dict.fromkeys(
            (
                "binding_sha256",
                "requested_execution_sha256",
                "cell_id",
                "job_id",
                "plan_sha256",
                "result_identity",
            ),
            "TEST_ONLY",
        )
        position: JsonObject = {"arm": "A", "pair_index": 0, "ordinal": 0}

        def retain(*_args: object) -> None:
            assert worker.clock_stopped
            events.append("retain_final_output")

        def loss(*_args: object) -> JsonObject:
            assert worker.clock_stopped
            events.append("evaluate_loss")
            return {"status": "observed", "TEST_ONLY_POST_CLOCK_LOSS": True}

        monkeypatch.setattr(measurement_samples, "require_not_cancelled", lambda *_args: None)
        monkeypatch.setattr(measurement_samples, "prepare_measurement_sample", worker.prepare)
        monkeypatch.setattr(measurement_samples, "retain_final_output", retain)
        monkeypatch.setattr(measurement_samples, "final_output_loss", loss)

        # When: The actual coordinator handles completion and its post-clock observer.
        sample = measurement_samples._run_measurement_sample(
            context, scope, position, _FORWARD_COUNT, observation=SampleObservation(measure=True)
        )

        # Then: Loss/retention stay outside timing and cannot change its returned duration.
        assert events == [
            "worker_start",
            "worker_stop_after_consumption",
            "retain_final_output",
            "evaluate_loss",
        ]
        assert sample["duration_ns"] == _DURATION_NS
        assert sample["step_count"] == _FORWARD_COUNT
        assert sample["sample_output_loss"] == {
            "status": "observed",
            "TEST_ONLY_POST_CLOCK_LOSS": True,
        }
