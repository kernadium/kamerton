"""Proposed retention admission and inference refusal; no engine or timing work."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from benchmark_measurement_support import create_measurement_repository
from benchmark_support import file_digest
from forward_session.support import time_budget_parameters
from kamerton_benchmark.adaptive.adaptive_history import (
    _history_projection,
    plan_change_identity,
    scope_identity,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.machine.measurement_fitness import observe_mains
from kamerton_benchmark.machine.readiness import observe_readiness
from kamerton_benchmark.measurement.measurement_parameters import (
    INFERENCE_REFUSAL_REASON,
    STATE_RECORDS_MODE,
    train_session_parameters,
    validate_selected_measurement_parameters,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.store import FileStore
from meas_policy_test_support import synthetic_meas_document, synthetic_meas_normative

from measurement_state.state_records_support import records_repository


def test_should_refuse_unselected_retention_when_synthetic_policy_retains_fixed_states(
    tmp_path: Path,
) -> None:
    # Given: a synthetic policy that retains raw states instead of records-only deletion.
    fake = create_measurement_repository(tmp_path)
    policy_path = fake.root / "spec/decisions/MEAS-001.json"
    policy_doc = load_json(policy_path, "policy")
    normative = require_object(policy_doc["normative_value"], "policy")
    require_object(normative["ordinary_train_session_completed_work"], "train")[
        "state_retention"
    ] = "retained_states"
    policy_path.write_bytes(canonical_json_bytes(policy_doc))
    plan = load_json(fake.plan, "plan")
    require_object(plan["decision_digests"], "decisions")["MEAS-001"] = file_digest(policy_path)
    fake.plan.write_bytes(canonical_json_bytes(plan))
    # When: plan admission authenticates that fixture policy, without running an engine.
    with pytest.raises(BenchmarkError, match="records-only states are not installed") as caught:
        load_plan(fake.root, fake.plan)
    # Then: an unselected retention mode cannot silently activate records-only deletion.
    assert caught.value.code == "BENCH_MEAS_SELECTION"


@pytest.mark.parametrize(
    "selection",
    [
        pytest.param("selected", id="actual-session-records-policy"),
        pytest.param("unknown", id="actual-policy-rejects-unknown-basis"),
        pytest.param("retained", id="actual-policy-rejects-retained-states"),
    ],
)
def test_should_enforce_actual_installed_policy_when_measurement_retention_and_basis_are_selected(
    tmp_path: Path, selection: str
) -> None:
    # Given: synthetic MEAS-001 bytes with multi-start schedule and scored-RUN budget;
    # the plan below binds their digest as plan preparation does.
    document = synthetic_meas_document()
    payload = canonical_json_bytes(document)
    policy = require_object(document["normative_value"], "policy")
    parameters = train_session_parameters(policy, train_cycle_length=1)
    parameters["lock_identity"] = str(tmp_path / "lock")
    fitness = require_object(parameters["fitness"], "fitness")
    fitness["power_profile"] = "performance"
    if selection == "unknown":
        parameters["measurement_basis"] = "unknown_train_basis_v0"
    elif selection == "retained":
        parameters.pop("state_retention")
    fake = create_measurement_repository(tmp_path, parameters=parameters)
    (fake.root / "spec/decisions/MEAS-001.json").write_bytes(payload)
    plan = load_json(fake.plan, "plan")
    require_object(plan["decision_digests"], "decisions")["MEAS-001"] = sha256_bytes(payload)
    fake.plan.write_bytes(canonical_json_bytes(plan))
    # When: production plan admission reads the actual installed policy and these declared settings.
    # Then: selected train-session/records is admitted; incompatible alternatives fail their guards.
    if selection == "selected":
        admitted = load_plan(fake.root, fake.plan)
        assert admitted.measurement_parameters == parameters
    else:
        with pytest.raises(BenchmarkError) as caught:
            load_plan(fake.root, fake.plan)
        assert caught.value.code == (
            "BENCH_MEAS_PHASE" if selection == "unknown" else "BENCH_MEAS_SELECTION"
        )


@pytest.mark.parametrize(
    "kind", [pytest.param("build", id="build"), pytest.param("correctness", id="conformance-smoke")]
)
def test_should_refuse_state_deletion_when_job_is_not_a_measurement(
    tmp_path: Path, kind: str
) -> None:
    # Given: a synthetic future policy in a disposable repository, but a nonmeasurement plan.
    fake = records_repository(tmp_path)
    plan = load_json(fake.plan, "TEST_ONLY plan")
    plan["report_kind"] = kind
    fake.plan.write_bytes(canonical_json_bytes(plan))
    # When: admission checks the narrow benchmark-only exception before build or execution.
    with pytest.raises(BenchmarkError) as caught:
        load_plan(fake.root, fake.plan)
    # Then: conformance/build workflows cannot acquire transient-state deletion permission.
    assert caught.value.code == "BENCH_MEAS_MODE"


def test_should_require_selected_retention_when_a_new_measurement_omits_it(tmp_path: Path) -> None:
    # Given: the synthetic adopted-policy shape, without its required retention selection.
    fake = records_repository(tmp_path)
    plan = load_json(fake.plan, "TEST_ONLY plan")
    del require_object(plan["measurement_parameters"], "parameters")["state_retention"]
    fake.plan.write_bytes(canonical_json_bytes(plan))
    # When: the selected policy is compared against the declared measurement parameters.
    with pytest.raises(
        BenchmarkError, match="records-only measurement states are selected"
    ) as caught:
        load_plan(fake.root, fake.plan)
    # Then: omitting state_retention cannot bypass the selected procedure.
    assert caught.value.code == "BENCH_MEAS_SELECTION"


def test_should_refuse_inference_measurement_when_no_timing_method_is_selected(
    tmp_path: Path,
) -> None:
    # Given: an ordinary forward request in a synthetic future measurement plan.
    fake = records_repository(tmp_path)
    plan = load_json(fake.plan, "TEST_ONLY plan")
    cell = require_object(require_array(plan["cells"], "cells")[0], "cell")
    cell["operation"] = "forward"
    fake.plan.write_bytes(canonical_json_bytes(plan))
    # When: the existing plan parser sees an unselected inference measurement.
    with pytest.raises(BenchmarkError) as caught:
        load_plan(fake.root, fake.plan)
    # Then: one fixed refusal is used, without inventing an inference engine verb or clock scope.
    assert caught.value.code == "BENCH_MEAS_PHASE"
    assert str(caught.value) == INFERENCE_REFUSAL_REASON


def test_should_separate_history_and_plan_identity_when_state_retention_changes() -> None:
    # Given: the same execution/workload and session bounds, with only retention changed.
    retained = time_budget_parameters()
    retained.pop("state_retention", None)
    recorded = {**retained, "state_retention": STATE_RECORDS_MODE}
    # When: restart history and stated plan-change identities are derived by production functions.
    retained_scope = scope_identity({}, {}, retained)
    recorded_scope = scope_identity({}, {}, recorded)
    # Then: default retention scope stays distinct from records-only scope.
    assert recorded_scope != retained_scope
    assert plan_change_identity(retained, {}, {}) != plan_change_identity(recorded, {}, {})


@pytest.mark.parametrize(
    "supply",
    [
        pytest.param("Mains", id="mains"),
        pytest.param("USB", id="usb"),
        pytest.param("USB_PD", id="usb-pd"),
    ],
)
@pytest.mark.parametrize(
    "online",
    [
        pytest.param("1", id="online"),
        pytest.param("2", id="online-programmable"),
        pytest.param("0", id="offline"),
        pytest.param(None, id="missing-reading"),
        pytest.param("3", id="unknown-reading"),
    ],
)
def test_should_align_sample_and_point_power_when_supported_supply_readings_are_observed(
    tmp_path: Path,
    supply: str,
    online: str | None,
) -> None:
    # Given: one explicit synthetic sysfs supply, not the host power state.
    path = tmp_path / "class/power_supply/TEST_ONLY"
    path.mkdir(parents=True)
    (path / "type").write_text(supply, encoding="ascii")
    if online is not None:
        (path / "online").write_text(online, encoding="ascii")
    # When: the existing sample and point observers read the same supply.
    sample = observe_readiness(sys_root=tmp_path, proc_root=tmp_path / "proc")
    status = require_object(require_object(sample["observations"], "host")["mains"], "mains")[
        "status"
    ]
    # Then: Mains/USB/USB_PD use the same explicit online/offline/unknown classification.
    expected = {
        "1": "online",
        "2": "online",
        "0": "offline",
        None: "unassessable",
        "3": "unassessable",
    }[online]
    assert status == observe_mains(tmp_path)["status"] == expected


def test_should_raise_coded_history_error_when_published_raw_omits_measurement_parameters(
    tmp_path: Path,
) -> None:
    # Given: digest-valid published references with the newly required identity input missing.
    with closing(FileStore(tmp_path / "state")) as store:
        raw: JsonObject = {
            "forward_session": {"attempt_id": "TEST_ONLY"},
            "requested_execution": {},
        }
        store.create_once_json(store.root / "raw.json", raw)
        store.create_once_json(store.root / "report.json", {})
        store.create_once_json(store.root / "profile.json", {})
        marker: JsonObject = {
            "attempt_id": "TEST_ONLY",
            "scope_sha256": scope_identity({}, {}),
            "published": {
                name: file_record(store.root, store.root / (name + ".json"))
                for name in ("raw", "report", "profile")
            },
        }
        # When: actual history projection authenticates its predecessor scope.
        with pytest.raises(BenchmarkError, match="parameters must be an object") as caught:
            _history_projection(store, store.root / "marker.json", marker)
        # Then: malformed history is a coded schema refusal, never an escaping KeyError.
        assert caught.value.code == "BENCH_SCHEMA_TYPE"


def test_should_refuse_unknown_measurement_basis_when_policy_selection_is_checked() -> None:
    # Given: synthetic MEAS-001 and parameters naming an unsupported measurement basis.
    policy = synthetic_meas_normative()
    unknown = train_session_parameters(policy, train_cycle_length=1)
    unknown["measurement_basis"] = "unknown_train_basis_v0"
    unknown["lock_identity"] = "/synthetic/shared.lock"
    require_object(unknown["fitness"], "fitness")["power_profile"] = "performance"
    # When: selected-parameter validation evaluates the unknown basis.
    with pytest.raises(BenchmarkError) as caught:
        validate_selected_measurement_parameters(unknown, policy)
    # Then: unselected or unknown bases fail closed.
    assert caught.value.code == "BENCH_MEAS_PHASE"
