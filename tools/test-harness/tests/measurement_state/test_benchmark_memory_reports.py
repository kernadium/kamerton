"""Actual public envelopes and steady-memory projection over synthetic ordinary workloads."""

from __future__ import annotations

import copy
from contextlib import closing
from pathlib import Path

import jsonschema
import pytest
from benchmark_adaptive_worker_support import run_queued_job
from forward_session.session_repo_support import forward_session_repository
from kamerton_benchmark.cli import main
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.machine.measurement_memory import (
    MEMORY_POSITION,
    apply_memory_projection,
    memory_path,
    unavailable_memory_record,
)
from kamerton_benchmark.measurement import measurement_samples
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_report import REPORT_SCHEMA
from kamerton_benchmark.measurement.measurement_state_records import (
    PENDING_MEMORY,
    STEADY_STEP_PEAK,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.results.report import derived_sample_id
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.storage.store import FileStore
from measurement.test_benchmark_measurement_schema import envelope_for

import measurement_state.state_records_support as state_fixtures
from measurement_state.state_records_support import bind_records_runtime

_ROOT = Path(__file__).resolve().parents[4]
records_bundle = state_fixtures.records_bundle


def test_should_join_pending_to_actual_memory_when_the_new_point_and_samples_finish(
    records_bundle: Path,
) -> None:
    # Given: prelaunch pending declarations and retained train-session steady memory readings.
    point = load_json(records_bundle / "state-point.json", "point")
    finished = load_json(records_bundle / "state-point-finished.json", "finished")
    raw = load_json(records_bundle / "raw.json", "raw")
    report = load_json(records_bundle / "report.json", "report")

    # When: the durable finished record and external steady-memory aggregate are inspected.
    ext_mem = require_object(raw["external_memory"], "external_memory")
    main_mem = require_object(ext_mem["main_memory"], "main_memory")

    # Then: train_session observes steady memory during sessions with no separate peak run.
    assert point["memory"] == PENDING_MEMORY and point["peak_memory_run"] == STEADY_STEP_PEAK
    assert finished["peak_memory_run"] is None
    assert ext_mem["figures_summed"] is False
    assert main_mem["status"] == "observed"
    assert report["external_memory"] == ext_mem
    reasons = set(str(report["reason"]).split("; "))
    assert not reasons & {
        "records_only_diagnostic_observers_implementation_missing",
        "untimed_memory_run_failed",
    }


@pytest.mark.parametrize(
    "command", [pytest.param("report", id="report"), pytest.param("verify", id="verify")]
)
def test_should_accept_public_memory_envelope_when_new_records_only_result_is_read(
    records_bundle: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    # Given: the real new records-only bundle from bounded synthetic ordinary transactions.
    root = next(
        parent for parent in records_bundle.parents if (parent / "spec/engines.json").is_file()
    )

    # When: its actual CLI report/verify response passes the closed public envelope boundary.
    exit_code = main(
        [
            command,
            "--bundle",
            str(records_bundle),
            "--repository-root",
            str(root),
            "--state-root",
            str(root / "build/benchmark" / ("memory-read-" + command)),
            "--json",
        ]
    )

    # Then: the unreleased contract evolves in place, without promoting qualification.
    output = capsys.readouterr().out
    assert exit_code == 0 and '"errors":[]' in output
    if command == "report":
        assert f'"schema":"{REPORT_SCHEMA}"' in output
        assert '"measurement_origin":"external_harness_os_and_driver"' in output


@pytest.mark.parametrize(
    "fault,location,validator,detail",
    [
        pytest.param(
            "version",
            "schema",
            "const",
            REPORT_SCHEMA,
            id="invented-version-rejected",
        ),
        pytest.param(
            "extra",
            "external_memory",
            "additionalProperties",
            "invented_peak",
            id="unknown-memory-field",
        ),
        pytest.param(
            "missing",
            0,
            "required",
            "external_memory",
            id="recorded-benchmark-requires-memory",
        ),
        pytest.param(
            "summed",
            "figures_summed",
            "const",
            "False",
            id="figures-cannot-be-summed",
        ),
        pytest.param(
            "main-extra",
            "main_memory",
            "additionalProperties",
            "invented",
            id="main-reading-cannot-acquire-unknown-fields",
        ),
        pytest.param(
            "unknown-status",
            "status",
            "enum",
            "invented",
            id="unknown-memory-status-rejected",
        ),
    ],
)
def test_should_reject_public_memory_shape_when_version_or_closed_projection_is_changed(
    records_bundle: Path,
    fault: str,
    location: str | int,
    validator: str,
    detail: str,
) -> None:
    # Given: an actual report with exactly one invalid public-contract edit.
    report = copy.deepcopy(load_json(records_bundle / "report.json", "memory report"))
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))
    if fault == "version":
        report["schema"] = "kamerton.benchmark-measurement-report/v999"
    elif fault == "missing":
        report.pop("external_memory")
    elif fault == "extra":
        require_object(report["external_memory"], "memory")["invented_peak"] = 0
    elif fault == "summed":
        require_object(report["external_memory"], "memory")["figures_summed"] = True
    else:
        main_mem = require_object(
            require_object(report["external_memory"], "memory")["main_memory"], "main"
        )
        if fault == "main-extra":
            main_mem["invented"] = 0
        else:
            main_mem["status"] = "invented"

    # When: the normal closed public response is validated.
    with pytest.raises(BenchmarkError) as caught:
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))

    # Then: invented versions, fabricated fields and inconsistent reading types are refused.
    assert caught.value.code == "BENCH_PUBLIC_SCHEMA"
    cause = caught.value.__cause__
    assert isinstance(cause, jsonschema.ValidationError)
    errors = [cause]
    for error in errors:
        errors.extend(error.context)
    assert any(
        error.validator == validator
        and list(error.absolute_path)[-1:] == [location]
        and detail in error.message
        for error in errors
    )


@pytest.mark.parametrize(
    "execution,selected,scope,scheme",
    [
        pytest.param(
            {"backend_id": "hip", "target_id": "gpu", "device_id": "gpu0"},
            "graphics_memory",
            "visible_device_wide_not_engine_attributed",
            "hip_gcn_arch_name",
            id="gpu-two-pool-scope",
        ),
        pytest.param(
            {"backend_id": "burn_flex", "target_id": "cpu", "device_id": "cpu_host"},
            "process_high_water",
            "largest_post_exec_kernel_process_high_water_not_concurrent_tree_peak",
            "dotnet_rid",
            id="cpu-not-inferred-from-backend-name",
        ),
        pytest.param(
            {"engine_id": "julia", "target_id": "native", "device_id": "hip_gpu0"},
            "graphics_memory",
            "visible_device_wide_not_engine_attributed",
            "hip_gcn_arch_name",
            id="native-julia-gpu-uses-physical-target",
        ),
        pytest.param(
            {"engine_id": "julia", "target_id": "native", "device_id": "host_cpu"},
            "process_high_water",
            "largest_post_exec_kernel_process_high_water_not_concurrent_tree_peak",
            "julia_machine_cpu_tuple",
            id="native-julia-cpu-uses-physical-target",
        ),
    ],
)
def test_should_select_route_reading_when_declared_processor_or_graphics_memory_is_reported(
    records_bundle: Path,
    execution: JsonObject,
    selected: str,
    scope: str,
    scheme: str,
) -> None:
    # Given: actual observer bytes and a synthetic memory_run route for projection control.
    raw = copy.deepcopy(load_json(records_bundle / "raw.json", "raw"))
    raw["memory_run"] = {
        "position": dict(MEMORY_POSITION),
        "step_count": 2,
        "status": "succeeded",
        "sample": None,
        "error": None,
        "memory": unavailable_memory_record("unknown"),
    }
    require_object(raw["requested_execution"], "execution").update(execution)
    binding_route = require_object(require_object(raw["binding"], "binding")["route"], "route")
    binding_route.update(execution)
    binding_route.update(status="implemented", target_identity_scheme=scheme)
    report: JsonObject = {}

    # When: the compact public projection selects the route-relevant memory reading.
    apply_memory_projection(report, raw)

    # Then: the correct reading is selected, never RSS plus GTT or inferred attribution.
    projection = require_object(report["memory_observations"], "projection")
    assert projection["route_reading"] == selected
    assert projection["attribution"] == scope
    assert "peak_memory_run" not in projection


@pytest.fixture(
    scope="module",
    params=[
        pytest.param("completion", id="post-launch-check-failure"),
        pytest.param("preparation", id="before-request-publication"),
    ],
)
def failed_memory_bundle(
    tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> tuple[Path, bool]:
    fake = forward_session_repository(tmp_path_factory.mktemp("failed-fwd-memory"))
    original_run = measurement_samples._run_measurement_sample

    def invoke(
        context: MeasurementContext,
        scope: JsonObject,
        position: JsonObject,
        count: int,
        *,
        observation: measurement_samples.SampleObservation,
    ) -> JsonObject:
        if position == MEMORY_POSITION:
            if request.param == "completion":
                original_run(context, scope, position, count, observation=observation)
            raise BenchmarkError("BENCH_ENGINE_EXIT", "TEST_ONLY retained forward memory failure")
        return original_run(context, scope, position, count, observation=observation)

    with (
        pytest.MonkeyPatch.context() as patch,
        closing(FileStore(fake.root / "build/benchmark")) as store,
    ):
        bind_records_runtime(patch)
        patch.setattr(measurement_samples, "_run_measurement_sample", invoke)
        store.add_job(load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add")
        result = run_queued_job(fake.root, store)
        bundle = (store.root / str(require_array(result["result_bundles"], "bundles")[0])).resolve()
        return bundle, request.param == "completion"


def test_should_replay_and_report_failed_memory_run_when_ordinary_attempt_cannot_complete(
    failed_memory_bundle: tuple[Path, bool],
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: completed forward-session timed samples plus a failed post-timing untimed memory run.
    bundle, completed_invocation = failed_memory_bundle
    raw = load_json(bundle / "raw.json", "failed memory raw")
    run = require_object(raw["memory_run"], "memory run")
    sample = bundle / "samples" / derived_sample_id(raw, MEMORY_POSITION)
    terminal = load_json(sample / "state-record.json", "failed memory terminal")

    # When: the actual bundle verifier and report projection consume its full retained inventory.
    receipt = verify_result_bundle(bundle)
    report = load_json(bundle / "report.json", "failed memory report")
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))
    root = next(parent for parent in bundle.parents if (parent / "spec/engines.json").is_file())
    exit_code = main(
        [
            "report",
            "--bundle",
            str(bundle),
            "--repository-root",
            str(root),
            "--state-root",
            str(root / "build/benchmark/failed-memory-read"),
            "--json",
        ]
    )

    # Then: failed custody and timed forward intervals survive without fabricated memory or success.
    assert receipt["replay_status"] == "verified_byte_exact"
    assert require_array(
        require_object(raw["forward_session"], "forward_session")["intervals"], "intervals"
    )
    assert exit_code == 0 and '"errors":[]' in capsys.readouterr().out
    assert run["status"] == terminal["status"] == "failed"
    memory = require_object(terminal["memory"], "terminal memory")
    expected = (
        require_object(memory["observation"], "observation")["process_high_water"]
        if "observation" in memory
        else memory
    )
    assert require_object(report["memory_observations"], "memory")["reading"] == expected
    assert run["memory"] == terminal["memory"]
    assert ("observation" in memory) is completed_invocation
    if completed_invocation:
        assert memory_path(bundle, sample).is_file()
        response = require_object(terminal["worker_response"], "worker response")
        assert memory["observation"] == response["memory_observation"]
    else:
        assert require_object(expected, "reading")["status"] == "unknown"
    assert "untimed_memory_run_failed" in str(report["reason"])
