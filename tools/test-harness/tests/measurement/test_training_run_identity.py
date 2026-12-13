"""Machine, physical cores, engine CPU set and source checkout on ordinary training reports."""

from __future__ import annotations

import copy
from pathlib import Path

import jsonschema
import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.machine.machine_identity import CPU_SET_BASIS
from kamerton_benchmark.measurement.measurement_report import derive_measurement_report

import measurement.test_benchmark_measurement_execution as measurement_fixtures
from measurement.test_benchmark_measurement_schema import envelope_for

measured_bundle = measurement_fixtures.measured_bundle
_ROOT = Path(__file__).resolve().parents[4]
_COMMIT = "d4" * 20
_SIBLINGS: list[JsonValue] = [f"{core * 2}-{core * 2 + 1}" for core in range(16)]
_MACHINE: JsonObject = {
    "schema": "kamerton.machine-identity/v1",
    "cpu_model_names": ["Synthetic 16-Core CPU"],
    "logical_cpu_count": 32,
    "physical_core_count": 16,
    "thread_siblings": _SIBLINGS,
    "gpu": None,
}


def _raw_with_run_identity(bundle: Path) -> JsonObject:
    raw = copy.deepcopy(load_json(bundle / "raw.json", "raw training observations"))
    binding = require_object(raw["binding"], "binding")
    bound_tree = str(binding["source_tree"])
    start = require_object(raw["session_start"], "session start")
    start["machine"] = copy.deepcopy(_MACHINE)
    start["source_checkout"] = {
        "schema": "kamerton.source-checkout/v1",
        "status": "observed",
        "commit": _COMMIT,
        "consumed_tree": bound_tree,
        "reason": None,
    }
    same = require_object(binding["same_computation"], "same computation")
    settings = require_object(same["execution_settings"], "execution settings")
    settings["child_affinity"] = list(range(32))
    return raw


def _policy_root(bundle: Path) -> Path:
    for parent in bundle.parents:
        if (parent / "spec/decisions/MEAS-001.json").is_file():
            return parent
    raise AssertionError(f"no fixture policy root above {bundle}")


def test_should_project_machine_cores_and_cpu_set_when_training_session_start_records_them(
    measured_bundle: Path,
) -> None:
    # Given: an ordinary training raw record whose session start carries machine identity.
    raw = _raw_with_run_identity(measured_bundle)

    # When: the measurement report is derived and validated against the closed public schema.
    report = derive_measurement_report(raw, policy_root=_policy_root(measured_bundle))
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))

    # Then: machine physical cores, engine CPU set and source checkout are recorded accurately.
    assert report["machine"] == _MACHINE
    assert report["engine_cpu_set"] == {
        "cpus": "0-31",
        "cpu_count": 32,
        "physical_core_count": 16,
        "basis": CPU_SET_BASIS,
    }
    assert report["source_checkout"] == {
        "commit": _COMMIT,
        "commit_matches_bound_source": True,
    }


@pytest.mark.parametrize(
    ("missing_field", "expected_message"),
    [
        pytest.param("machine", "must record machine and source_checkout", id="missing-machine"),
        pytest.param(
            "source_checkout",
            "must record source_checkout alongside machine",
            id="missing-source-checkout",
        ),
    ],
)
def test_should_refuse_training_report_derivation_when_session_start_lacks_run_identity(
    measured_bundle: Path, missing_field: str, expected_message: str
) -> None:
    # Given: a benchmark training raw record missing one required session_start identity field.
    raw = _raw_with_run_identity(measured_bundle)
    require_object(raw["session_start"], "session start").pop(missing_field)

    # When: deriving the benchmark measurement report.
    with pytest.raises(BenchmarkError) as refusal:
        derive_measurement_report(raw, policy_root=_policy_root(measured_bundle))

    # Then: report derivation fails closed and identifies the missing run-identity field.
    assert refusal.value.code == "BENCH_RUN_IDENTITY"
    assert expected_message in str(refusal.value)
    assert missing_field in str(refusal.value)


def _leaf_schema_errors(
    error: jsonschema.ValidationError,
) -> list[tuple[tuple[str | int, ...], str]]:
    if not error.context:
        return [(tuple(error.absolute_path), error.message)]
    leaves: list[tuple[tuple[str | int, ...], str]] = []
    for suberror in error.context:
        leaves.extend(_leaf_schema_errors(suberror))
    return leaves


@pytest.mark.parametrize(
    ("fault", "expected_path", "expected_detail"),
    [
        pytest.param(
            "zero-cores",
            ("data", "cell_reports", 0, "machine", "physical_core_count"),
            "less than the minimum of 1",
            id="zero-physical-cores",
        ),
        pytest.param(
            "bad-cpu-set",
            ("data", "cell_reports", 0, "engine_cpu_set", "cpus"),
            "does not match",
            id="malformed-cpu-set",
        ),
        pytest.param(
            "extra-machine-field",
            ("data", "cell_reports", 0, "machine"),
            "Additional properties are not allowed ('unexpected'",
            id="unknown-machine-field",
        ),
        pytest.param(
            "missing-machine",
            ("data", "cell_reports", 0),
            "'machine' is a required property",
            id="missing-required-machine",
        ),
        pytest.param(
            "missing-cpu-set",
            ("data", "cell_reports", 0),
            "'engine_cpu_set' is a required property",
            id="missing-required-cpu-set",
        ),
        pytest.param(
            "missing-source-checkout",
            ("data", "cell_reports", 0),
            "'source_checkout' is a required property",
            id="missing-required-source-checkout",
        ),
    ],
)
def test_should_reject_malformed_or_missing_training_run_identity_when_public_schema_validates_it(
    measured_bundle: Path,
    fault: str,
    expected_path: tuple[str | int, ...],
    expected_detail: str,
) -> None:
    # Given: a valid training report with run identity and one injected schema fault.
    report = derive_measurement_report(
        _raw_with_run_identity(measured_bundle), policy_root=_policy_root(measured_bundle)
    )
    if fault == "zero-cores":
        require_object(report["machine"], "machine")["physical_core_count"] = 0
    elif fault == "bad-cpu-set":
        require_object(report["engine_cpu_set"], "cpu set")["cpus"] = "0..31"
    elif fault == "extra-machine-field":
        require_object(report["machine"], "machine")["unexpected"] = True
    elif fault == "missing-machine":
        report.pop("machine")
    elif fault == "missing-cpu-set":
        report.pop("engine_cpu_set")
    else:
        report.pop("source_checkout")

    # When: the closed public command envelope schema validates the malformed identity.
    with pytest.raises(BenchmarkError) as refusal:
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))

    # Then: validation fails closed and the underlying schema error names the exact field and cause.
    assert refusal.value.code == "BENCH_PUBLIC_SCHEMA"
    assert "command-envelope.schema.json validation failed" in str(refusal.value)
    cause = refusal.value.__cause__
    assert isinstance(cause, jsonschema.ValidationError)
    leaves = _leaf_schema_errors(cause)
    assert any(path == expected_path and expected_detail in message for path, message in leaves), (
        leaves
    )


@pytest.mark.parametrize(
    "forbidden_field",
    [
        pytest.param("machine", id="non-benchmark-carries-machine"),
        pytest.param("engine_cpu_set", id="non-benchmark-carries-cpu-set"),
        pytest.param("source_checkout", id="non-benchmark-carries-source-checkout"),
    ],
)
def test_should_forbid_run_identity_fields_when_non_benchmark_report_is_validated(
    measured_bundle: Path, forbidden_field: str
) -> None:
    # Given: a schema-valid non-benchmark measurement report with one injected run-identity field.
    report = derive_measurement_report(
        _raw_with_run_identity(measured_bundle), policy_root=_policy_root(measured_bundle)
    )
    saved = {field: report.pop(field) for field in ("machine", "engine_cpu_set", "source_checkout")}
    report.pop("memory_observations", None)
    report["report_kind"] = "correctness"
    report["comparisons"] = []
    report["precision"] = None
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))
    report[forbidden_field] = saved[forbidden_field]

    # When: validating the non-benchmark report carrying the forbidden run-identity field.
    with pytest.raises(BenchmarkError) as refusal:
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope_for(report))

    # Then: the schema else-branch fails closed at the cell report path.
    assert refusal.value.code == "BENCH_PUBLIC_SCHEMA"
    cause = refusal.value.__cause__
    assert isinstance(cause, jsonschema.ValidationError)
    leaves = _leaf_schema_errors(cause)
    assert any(
        path == ("data", "cell_reports", 0) and "should not be valid under" in message
        for path, message in leaves
    ), leaves
