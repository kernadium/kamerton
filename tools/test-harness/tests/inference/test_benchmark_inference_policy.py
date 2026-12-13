"""Installed MEAS-001 selects inference/CPU admission; synthetic policies stay distinct."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from benchmark_capability_answer_support import (
    synthetic_capability_report,
    synthetic_repeatability,
    synthetic_route_capabilities,
)
from benchmark_measurement_support import measurement_parameters
from benchmark_support import write_stream_in_directory
from forward_session.support import time_budget_parameters
from kamerton_benchmark.adaptive.adaptive_budget import sample_file_count
from kamerton_benchmark.adaptive.adaptive_history import (
    plan_change_identity,
    scope_identity,
    workload_identity,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement import measurement_report
from kamerton_benchmark.measurement.measurement_admission import verify_resident_support_observation
from kamerton_benchmark.measurement.measurement_inference_inputs import (
    inference_input_references,
    resident_forward_observation,
    unsupported_inference,
    validate_inference_cycle,
)
from kamerton_benchmark.measurement.measurement_parameters import (
    INFERENCE_UNSUPPORTED_REASON,
    STATE_RECORDS_MODE,
    forward_session_parameters,
    validate_measurement_parameters,
    validate_selected_measurement_parameters,
)
from kamerton_benchmark.ordinary.ordinary_requests import capability_request
from kamerton_benchmark.results.report import IDENTITY_FIELDS
from meas_policy_test_support import synthetic_meas_normative

from inference.test_benchmark_inference_output_loss import _execution


def _installed() -> JsonObject:
    return synthetic_meas_normative()


def _selected_forward_parameters(policy: JsonObject | None = None) -> JsonObject:
    selected = _installed() if policy is None else policy
    parameters = forward_session_parameters(
        selected,
        inference_cycle_length=1,
        change={"kind": "plan", "description": "TEST_ONLY synthetic forward policy"},
    )
    parameters["lock_identity"] = "/synthetic/shared.lock"
    require_object(parameters["fitness"], "fitness")["power_profile"] = "performance"
    return parameters


def test_should_send_identical_k_inputs_when_actual_counts_end_between_cycles() -> None:
    # Given: four distinct content identities and two non-divisible forward counts.
    profile = _cycle_profile()
    profile["steps"] = require_array(profile["steps"], "steps") * 2
    # When: each arm derives its ordinary input roles and exact count-control identity.
    shorter, longer = (inference_input_references(profile, count) for count in (7, 10))
    # Then: K files/authentication work is unchanged; only the control encodes the count.
    expected_roles = {
        "forward_sequence_control",
        *(f"step_{index:08d}_input" for index in range(4)),
    }
    assert set(shorter) == set(longer) == expected_roles
    assert {key: value for key, value in shorter.items() if key.startswith("step_")} == {
        key: value for key, value in longer.items() if key.startswith("step_")
    }
    assert shorter["forward_sequence_control"] != longer["forward_sequence_control"]
    assert sample_file_count(7, inference_inputs=4) == sample_file_count(4096, inference_inputs=4)


def test_should_admit_one_input_when_actual_forwards_repeat_one_authenticated_member() -> None:
    # Given: K=1 is lawful even though executed capability probes exercise two distinct inputs.
    parameters = time_budget_parameters()
    parameters["inference_cycle_length"] = 1
    member = require_array(_cycle_profile()["steps"], "steps")[0]
    profile: JsonObject = {"steps": [copy.deepcopy(member) for _ in range(4096)]}
    # When: parameter and cyclic-data admission use the independent K/count domains.
    validate_measurement_parameters(parameters)
    validate_inference_cycle(profile, parameters)
    # Then: only one data reference plus the ordinary control is transmitted.
    assert set(inference_input_references(profile, 2)) == {
        "forward_sequence_control",
        "step_00000000_input",
    }


def _route_execution(dtype: str) -> JsonObject:
    """Registered non-.NET route identity for synthetic capability-admission fixtures."""
    return _execution(dtype) | {
        "engine_id": "mojo",
        "backend_id": "cpu_scalar",
        "provider_id": "project_owned_cpu",
        "target_id": "cpu",
        "device_id": "host_cpu",
    }


def _capability_fixture(
    root: Path,
    status: str | None,
    *,
    execution: JsonObject | None = None,
    dtype_predicates: list[JsonValue] | None = None,
) -> JsonObject:
    """Synthetic authenticated envelope only, never an executed engine observation."""
    execution = _route_execution("fp32") if execution is None else execution
    binding: JsonObject = {
        "producer_identity_sha256": "a" * 64,
        "source_commit": None,
        "source_tree": "a" * 40,
        "source_object_format": "sha1",
        "source_input_paths": ["synthetic-only-input"],
        "spec_versions": {"synthetic-only-spec": "1"},
        "file_format_versions": {"synthetic-only-format": "1"},
        "protocol_versions": {"synthetic-only-protocol": "1"},
    }
    request = capability_request(
        "request-" + sha256_bytes(canonical_json_bytes(binding)), execution
    )
    declaration = require_object(require_array(request["expected_outputs"], "outputs")[0], "output")
    capabilities: JsonObject = {
        "dtype_denominator_id": "kamerton:engine_protocol:1.0",
        "device_rows": [],
        "predicate_rows": [],
        "selftest_fixture_roster_sha256": "a" * 64,
        "training_state_residency": [],
        "repeatability": synthetic_repeatability([execution]),
    }
    if status is not None:
        capabilities["resident_forward_sequence"] = [
            {"resolved_execution": execution, "status": status}
        ]
    evidence_object = {
        **binding,
        "resident_forward_sequence": capabilities.get("resident_forward_sequence"),
    }
    if dtype_predicates is not None:
        evidence_object["dtype_predicates"] = dtype_predicates
    output = dict(declaration)
    capabilities.update(synthetic_route_capabilities(execution, evidence_object, output))
    evidence = canonical_json_bytes(evidence_object)
    report = synthetic_capability_report(request, execution, capabilities, evidence, declaration)
    directory = root / "capabilities"
    (directory / "outputs").mkdir(parents=True)
    (directory / str(declaration["path"])).write_bytes(evidence)
    (directory / "request.json").write_bytes(canonical_json_bytes(request))
    (directory / "outputs/report.json").write_bytes(canonical_json_bytes(report))
    response: JsonObject = {
        "status": "succeeded",
        "exit_code": 0,
        "duration_ns": None,
        "timing_scope": "untimed_functional_protocol_smoke",
        "descendant_cleanup_status": "linux_subreaper_procfs_no_survivor_observed",
        "stdout": write_stream_in_directory(directory, b""),
        "stderr": write_stream_in_directory(directory, b""),
    }
    (directory / "worker-response.json").write_bytes(canonical_json_bytes(response))
    return {
        "binding": binding,
        "requested_execution": execution,
        "measurement_parameters": _selected_forward_parameters(),
        "resident_forward_sequence": resident_forward_observation(capabilities, execution),
    }


@pytest.mark.parametrize(
    "status, unsupported",
    [
        pytest.param("implemented", False, id="executed-affirmative-row"),
        pytest.param("not_started", True, id="authenticated-nonaffirmative-row"),
        pytest.param(None, True, id="authenticated-absent-row"),
    ],
)
def test_should_admit_only_affirmative_support_when_capability_discovery_is_authenticated(
    tmp_path: Path, status: str | None, unsupported: bool
) -> None:
    # Given: a complete synthetic producer/request/artifact join, with explicit absence allowed.
    raw = _capability_fixture(tmp_path, status)
    # When: production replay authenticates the retained report and its matching raw row.
    verify_resident_support_observation(tmp_path, raw)
    # Then: the same predicate selects execution versus a terminal not-measured result.
    assert unsupported_inference(raw) is unsupported


@pytest.mark.parametrize(
    "tamper_raw", [pytest.param(False, id="report-only"), pytest.param(True, id="report-and-raw")]
)
def test_should_refuse_replay_when_the_retained_capability_report_is_tampered(
    tmp_path: Path, tamper_raw: bool
) -> None:
    # Given: an authenticated nonaffirmative report and its retained raw observation.
    raw = _capability_fixture(tmp_path, "not_started")
    path = tmp_path / "capabilities/outputs/report.json"
    report = load_json(path, "synthetic capability report")
    capabilities = require_object(report["capabilities"], "capabilities")
    row = require_object(require_array(capabilities["resident_forward_sequence"], "rows")[0], "row")
    # When: the report, optionally also its raw projection, falsely claims implementation.
    row["status"] = "implemented"
    if tamper_raw:
        require_object(raw["resident_forward_sequence"], "raw observation")["status"] = (
            "implemented"
        )
    path.write_bytes(canonical_json_bytes(report))
    # Then: replay does not launder the mismatch into an unsupported or affirmative result.
    with pytest.raises(BenchmarkError, match="report/evidence rows differ"):
        verify_resident_support_observation(tmp_path, raw)


def test_should_raise_an_error_when_the_resident_observation_is_malformed() -> None:
    # Given: a malformed row, not a valid nonaffirmative status or explicit absence.
    raw: JsonObject = {
        "measurement_parameters": time_budget_parameters(),
        "requested_execution": _execution("fp32"),
        "resident_forward_sequence": {"resolved_execution": _execution("fp32"), "status": False},
    }
    # When: the production terminal predicate inspects this observation.
    # Then: it must error, not turn corruption into not-measured support.
    with pytest.raises(BenchmarkError, match="malformed"):
        unsupported_inference(raw)


@pytest.mark.parametrize(
    "status", [pytest.param(None, id="absent"), pytest.param("not_started", id="nonaffirmative")]
)
def test_should_report_both_metrics_not_measured_when_no_resident_path_was_observed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str | None
) -> None:
    # Given: actual installed MEAS-001 selection and a synthetic valid untimed discovery.
    raw = _capability_fixture(tmp_path, status)
    raw.update(dict.fromkeys(IDENTITY_FIELDS, "TEST_ONLY"))
    raw.update(report_kind="benchmark", decision_digests={}, pairs=[])
    binding = require_object(raw["binding"], "binding")
    binding.update(
        source_commit="a" * 40,
        source_tree="b" * 40,
        executable_sha256="c" * 64,
        engine_id="mojo",
        build_configuration={},
        qualification=None,
    )
    policy = _installed()
    monkeypatch.setattr(measurement_report, "authenticated_meas", lambda *_args: policy)
    # When: production projection handles this terminal state before any samples exist.
    report = measurement_report.derive_measurement_report(raw)
    # Then: no precision/session/timing result is invented; both metrics use the fixed reason.
    expected = {"status": "not_measured", "reason": INFERENCE_UNSUPPORTED_REASON}
    assert report["inference_speed"] == report["inference_energy"] == expected
    assert report["timing_scope"] == "not_measured"
    assert (
        not {"precision", "forward_session", "comparisons", "scored_observations"} & report.keys()
    )
    assert not (tmp_path / "preparation").exists()
    assert not (tmp_path / "samples").exists()


def test_should_preserve_inference_refusal_when_synthetic_policy_has_no_selection() -> None:
    # Given: An explicitly synthetic policy with forward-session selection removed.
    policy = copy.deepcopy(_installed())
    parameters = validate_measurement_parameters(_selected_forward_parameters(policy))
    policy.pop("ordinary_forward_session_completed_work")

    # When: An otherwise explicit weights-only measurement requests the forward-session basis.
    with pytest.raises(BenchmarkError, match="forward session procedure is not installed") as err:
        validate_selected_measurement_parameters(parameters, policy)

    # Then: The refusal guard applies to an unselected policy, not installed MEAS-001.
    assert err.value.code == "BENCH_MEAS_SELECTION"


def test_should_admit_cpu_and_forward_parameters_when_actual_installed_policy_selects_them() -> (
    None
):
    # Given: Actual installed MEAS-001, without altering any of its selection leaves.
    policy = _installed()
    parameters = _selected_forward_parameters(policy)

    # When: Closed parameter shape and selected values bind to the actual installed policy.
    validate_measurement_parameters(parameters)
    validate_selected_measurement_parameters(parameters, policy)

    # Then: The approved method is selected, without a synthetic admission bypass.
    assert "ordinary_forward_session_completed_work" in policy


def test_should_refuse_load_average_procedure_when_actual_installed_policy_selects_cpu() -> None:
    # Given: Actual MEAS-001 and load-average fitness parameters for a forward session.
    parameters = _selected_forward_parameters()
    fitness = require_object(parameters["fitness"], "fitness")
    fitness.pop("cpu_busy_percent_max")
    fitness.pop("cpu_observation_seconds")
    fitness["load_average_1m_max"] = "1.5"
    validate_measurement_parameters(parameters)

    # When: A plan supplies load-average fitness instead of the selected CPU start predicate.
    with pytest.raises(
        BenchmarkError, match="machine fitness CPU/load procedure differs"
    ) as failure:
        validate_selected_measurement_parameters(parameters, _installed())

    # Then: Unselected load-average settings fail closed against the selected CPU procedure.
    assert failure.value.code == "BENCH_MEAS_SELECTION"


def test_should_separate_history_and_plan_identity_when_computation_changes_to_inference() -> None:
    # Given: Identical byte-valued workload/route/bounds, but different actual work bases.
    training = measurement_parameters(Path("/synthetic/shared.lock"))
    training["state_retention"] = STATE_RECORDS_MODE
    inference = time_budget_parameters()
    inference["state_retention"] = STATE_RECORDS_MODE
    execution: JsonObject = {"TEST_ONLY_ROUTE": True}
    profile: JsonObject = {"TEST_ONLY_WORKLOAD": True}

    # When: Both predecessor scope and plan-change identity are derived.
    train_scope = scope_identity(execution, profile, training)
    inference_scope = scope_identity(execution, profile, inference)

    # Then: Inference cannot borrow training counts/history; cosmetic names remain irrelevant.
    assert train_scope == sha256_bytes(
        canonical_json_bytes(
            {
                "requested_execution": execution,
                "workload": workload_identity(profile),
                "state_retention": STATE_RECORDS_MODE,
                "measurement_basis": training["measurement_basis"],
            }
        )
    )
    assert train_scope != inference_scope
    assert plan_change_identity(training, execution, profile) != plan_change_identity(
        inference, execution, profile
    )


def _cycle_profile(rows: int = 8) -> JsonObject:
    members: list[JsonValue] = [
        {
            "input": {"byte_count": 128, "sha256": f"{index + 1:064x}"},
            "target": {"byte_count": 64, "sha256": f"{index + 101:064x}"},
        }
        for index in range(4)
    ]
    return {"steps": [copy.deepcopy(members[index % 4]) for index in range(rows)]}


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("input", id="later-cycle-input-changed"),
        pytest.param("target", id="later-cycle-target-changed"),
        pytest.param("distinct", id="first-cycle-reuses-input-bytes"),
    ),
)
def test_should_refuse_changed_data_when_declared_cycle_no_longer_matches(mutation: str) -> None:
    # Given: Four distinct cyclic input/target members with one planted content change.
    profile = _cycle_profile(4096)
    parameters = time_budget_parameters()
    parameters["inference_cycle_length"] = 4
    validate_inference_cycle(profile, parameters)
    steps = require_array(profile["steps"], "steps")
    ordinal, role = (1, "input") if mutation == "distinct" else (5, mutation)
    source = require_object(require_object(steps[ordinal], "step")[role], "operand")
    source["sha256"] = f"{1 if mutation == 'distinct' else 255:064x}"

    # When: Hardware-free admission checks actual content identities, not paths or output equality.
    with pytest.raises(BenchmarkError) as failure:
        validate_inference_cycle(profile, parameters)

    # Then: No incorrect data stream is admitted as the same cyclic workload.
    assert failure.value.code == "BENCH_INFERENCE_INPUTS"
