"""Shared fixtures of the state-record tests: a records-only repository and bundle."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import (
    bind_synthetic_runtime,
    run_queued_job,
)
from benchmark_measurement_support import create_measurement_repository
from benchmark_support import FakeRepository, run_git
from kamerton_benchmark.jsonio import (
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement import measurement_state_records
from kamerton_benchmark.measurement.measurement_parameters import STATE_RECORDS_MODE
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.storage.store import FileStore


def records_repository(path: Path) -> FakeRepository:
    """Select records-only retention inside a disposable fast train-session repository."""
    fake = create_measurement_repository(path)
    plan = load_json(fake.plan, "TEST_ONLY plan")
    parameters = require_object(plan["measurement_parameters"], "parameters")
    parameters["lock_identity"] = str(path / "synthetic-machine.lock")
    assert parameters["state_retention"] == STATE_RECORDS_MODE
    fake.plan.write_bytes(canonical_json_bytes(plan))
    run_git(fake.root, "add", ".")
    run_git(fake.root, "commit", "--quiet", "-m", "TEST_ONLY records-only policy")
    return fake


def bind_records_runtime(patch: pytest.MonkeyPatch) -> None:
    bind_synthetic_runtime(patch)
    patch.setattr(
        measurement_state_records,
        "observe_readiness",
        lambda: {"observations": {"mains": {"status": "online"}}},
    )


@pytest.fixture(scope="module")
def records_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    fake = records_repository(tmp_path_factory.mktemp("records-diagnostic"))
    with pytest.MonkeyPatch.context() as patch:
        bind_records_runtime(patch)
        original = FileStore.create_once_json
        observed: list[str] = []

        def write(
            store: FileStore, path: Path, document: JsonValue, *, document_kind: str = ""
        ) -> None:
            if path.name == "state-record.json":
                record = require_object(document, "terminal record")
                assert (path.parent / "state-recovery.json").is_file()
                assert all(
                    (
                        store.root
                        / path.parent.relative_to(store.root).parents[1]
                        / str(require_object(value, "file")["path"])
                    ).exists()
                    for value in require_array(record["transient_files"], "transient")
                ), "states disappeared before the create-once terminal record"
                observed.append(str(require_object(record["position"], "position")["stage"]))
            original(store, path, document, document_kind=document_kind)

        patch.setattr(FileStore, "create_once_json", write)
        with closing(FileStore(fake.root / "build/benchmark")) as store:
            store.add_job(
                load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add"
            )
            result = run_queued_job(fake.root, store)
            bundle = (
                store.root / str(require_array(result["result_bundles"], "bundles")[0])
            ).resolve()
        assert "calibration" in observed and "score" in observed
        return bundle
