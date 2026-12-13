"""Planted controls for every explicit unselected setting and honest diagnostic evidence."""

from __future__ import annotations

import copy
import shutil
from decimal import Decimal
from pathlib import Path

import benchmark_measurement_support as measurement_support
import pytest
from benchmark_measurement_support import (
    healthy_boundary,
    measurement_parameters,
    reference,
    synthetic_qualification,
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
from kamerton_benchmark.machine.measurement_fitness import assess_fitness
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_parameters import (
    authenticated_meas,
    precision_observation,
    validate_measurement_parameters,
    validate_selected_measurement_parameters,
)
from kamerton_benchmark.measurement.measurement_routes import (
    accepted_route_evidence_bound,
    qualification_references,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.runtime.route_inputs import qualification_artifacts
from kamerton_benchmark.storage.queue_authority import machine_lock, observe_held_lock
from kamerton_benchmark.supervision.worker import launch_prefix
from kamerton_canonical.runner.current_answers.placement import answer_directory


@pytest.mark.parametrize(
    "missing",
    [
        pytest.param("sampling", id="sampling"),
        pytest.param("fitness", id="fitness"),
        pytest.param("lock_identity", id="lock-identity"),
        pytest.param("session_time_budget", id="session-time-budget"),
        pytest.param("precision", id="precision"),
        pytest.param("train_cycle_length", id="train-cycle-length"),
    ],
)
def test_should_refuse_omitted_policy_when_any_measurement_setting_is_missing(
    tmp_path: Path, missing: str
) -> None:
    # Given: an explicit fake policy with one absent setting.
    parameters = measurement_parameters(tmp_path / "lock")
    del parameters[missing]
    # When: the validator sees omission rather than an approved value.
    with pytest.raises(BenchmarkError):
        validate_measurement_parameters(parameters)
    # Then: no default has been inserted into the caller's plan.
    assert missing not in parameters


def test_should_reject_overlapping_measurements_when_the_common_inode_is_held(
    tmp_path: Path,
) -> None:
    # Given: one actual kernel-held shared lock.
    path = tmp_path / "machine.lock"
    with machine_lock(path):
        # When: an independent open file description tries to admit a second measurement.
        with pytest.raises(BenchmarkError, match="locked") as failure, machine_lock(path):
            pytest.fail("overlapping measurement was admitted")
        # Then: the refusal names measurement authority, not a PID-file heuristic.
        assert failure.value.code == "BENCH_MEASUREMENT_LOCK"


@pytest.mark.parametrize(
    "boundary_name", [pytest.param("before", id="before"), pytest.param("after", id="after")]
)
@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("mains", id="mains"),
        pytest.param("profile_missing", id="profile-missing"),
        pytest.param("profile", id="profile"),
        pytest.param("gpu_missing", id="gpu-ownership-missing"),
        pytest.param("lock", id="lock"),
        pytest.param("gpu_identity", id="gpu-identity"),
        pytest.param("gpu", id="gpu"),
    ],
)
def test_should_refuse_fitness_when_either_boundary_is_unfit_or_unassessable(
    mutation: str, tmp_path: Path, boundary_name: str
) -> None:
    # Given: two healthy fake boundaries and explicit candidate thresholds.
    before, after = healthy_boundary(), copy.deepcopy(healthy_boundary())
    boundary = before if boundary_name == "before" else after
    host = require_object(boundary["host"], "host")
    changes: dict[str, JsonObject] = {
        "mains": {"status": "offline"},
        "profile_missing": {"value": None},
        "profile": {"value": "low-power"},
    }
    if mutation == "lock":
        boundary["lock"] = {"inode": 2, "valid": False}
    elif mutation.startswith("gpu"):
        for endpoint in (before, after):
            endpoint["gpu"] = {
                "applicable": True,
                "resolved_device_identity": "TEST_ONLY_GPU",
                "busy_percent": {"value": 0},
                "edge_millicelsius": {"value": 40000},
                "competing_accelerator_processes": {"value": 0},
            }
        gpu = require_object(boundary["gpu"], "gpu")
        if mutation == "gpu_identity":
            gpu["resolved_device_identity"] = "OTHER_GPU"
        else:
            require_object(gpu["competing_accelerator_processes"], "clients")["value"] = (
                None if mutation == "gpu_missing" else 1
            )
    else:
        host["mains" if mutation == "mains" else "power_profile"] = changes[mutation]
    # When: fitness compares both endpoints, with no warning promoted into fitness.
    result = assess_fitness(
        before,
        after,
        require_object(measurement_parameters(tmp_path / "lock")["fitness"], "fitness"),
    )
    # Then: the actual violation persists and publication remains forbidden.
    assert result["satisfies_explicit_unselected_thresholds"] is False
    assert result["complaint_codes"] and result["publication_eligible"] is False


def test_should_keep_signed_noise_when_precision_estimates_are_negative(tmp_path: Path) -> None:
    # Given: actual signed observations, not a fabricated zero-clamped speed.
    rule = require_object(measurement_parameters(tmp_path / "lock")["precision"], "rule")
    # When: the deterministic descriptive rule is applied.
    result = precision_observation([Decimal(-2), Decimal(-1), Decimal(1)], rule)
    # Then: signs and lack of inferential uncertainty remain explicit.
    assert result["minimum"] == "-2" and result["median"] == "-1"
    assert result["satisfies_precision_rule"] is False
    assert result["confidence_interval_claim"] == "none"


@pytest.mark.parametrize(
    "group,field,value",
    [
        pytest.param("sampling", "interval_count", 4, id="interval-count"),
        pytest.param("sampling", "stable_last", 2, id="stable-last"),
        pytest.param("sampling", "stable_ratio_max", "1.11", id="stable-ratio"),
        pytest.param("fitness", "gpu_busy_percent_max", "6", id="gpu-busy"),
        pytest.param("fitness", "load_average_1m_max", "2", id="system-load"),
        pytest.param("fitness", "competing_accelerator_processes_max", "1", id="gpu-clients"),
        pytest.param("fitness", "mains_required", False, id="mains"),
        pytest.param("session_time_budget", "target_duration_ns", 9_000_000, id="target-duration"),
        pytest.param("session_time_budget", "slowdown_ratio_max", "1.20", id="slowdown-ratio"),
        pytest.param(
            "session_time_budget", "train_input_byte_limit", 16 << 20, id="train-input-bytes"
        ),
        pytest.param("session_time_budget", "train_input_file_limit", 1024, id="train-input-files"),
        pytest.param("precision", "maximum_ratio", "0.11", id="spread"),
        pytest.param("precision", "positive_estimates_required", False, id="positive"),
    ],
)
def test_should_refuse_nonselected_input_when_governed_measurement_plan_changes(
    tmp_path: Path, group: str, field: str, value: JsonValue
) -> None:
    # Given: an admitted synthetic plan with explicit authenticated selected MEAS values.
    fake = measurement_support.create_measurement_repository(tmp_path)
    assert load_plan(fake.root, fake.plan).report_kind == "benchmark"
    plan = load_json(fake.plan, "plan")
    parameters = require_object(plan["measurement_parameters"], "parameters")
    require_object(parameters[group], group)[field] = value
    fake.plan.write_bytes(canonical_json_bytes(plan))
    # When: the existing admission path compares against its authenticated decision.
    if group == "precision":
        with pytest.raises(BenchmarkError, match=f"train session {group}") as failure:
            load_plan(fake.root, fake.plan)
        assert failure.value.code == "BENCH_SESSION_POLICY"
    elif (group, field) == ("sampling", "interval_count"):
        with pytest.raises(BenchmarkError, match="interval_schedule must sum") as failure:
            load_plan(fake.root, fake.plan)
        assert failure.value.code == "BENCH_SESSION_POLICY"
    else:
        with pytest.raises(BenchmarkError, match=group + "." + field) as failure:
            load_plan(fake.root, fake.plan)
        assert failure.value.code == "BENCH_MEAS_SELECTION"
    # Then: refusal names the plan input, not a correctness verdict or rewritten default.
    assert require_object(parameters[group], group)[field] == value


def test_should_name_all_mismatches_when_multiple_selected_settings_change(tmp_path: Path) -> None:
    # Given: a fixture with multiple modified selected settings, not outcome failures.
    fake = measurement_support.create_measurement_repository(tmp_path)
    plan = load_json(fake.plan, "plan")
    parameters = copy.deepcopy(require_object(plan["measurement_parameters"], "parameters"))
    require_object(parameters["fitness"], "fitness").update(
        gpu_busy_percent_max="6", mains_required=False
    )
    require_object(parameters["session_time_budget"], "budget").update(
        target_duration_ns=9_000_000, slowdown_ratio_max="1.20"
    )
    digests = require_object(plan["decision_digests"], "digests")
    # When: the same production selected-setting validator receives every valid-shaped input.
    with pytest.raises(BenchmarkError) as failure:
        validate_selected_measurement_parameters(parameters, authenticated_meas(fake.root, digests))
    # Then: every differing setting is named; no numerical judgement is made.
    assert failure.value.code == "BENCH_MEAS_SELECTION"
    for name in (
        "fitness.gpu_busy_percent_max",
        "fitness.mains_required",
        "session_time_budget.target_duration_ns",
        "session_time_budget.slowdown_ratio_max",
    ):
        assert name in str(failure.value)


def test_should_refuse_unbound_policy_when_retained_selected_bytes_change(tmp_path: Path) -> None:
    # Given: the exact installed policy retained through the same authenticated reader as replay.
    root = Path(__file__).resolve().parents[4]
    path = "spec/decisions/MEAS-001.json"
    payload = (root / path).read_bytes()
    retained = tmp_path / path
    retained.parent.mkdir(parents=True)
    retained.write_bytes(payload)
    digests: JsonObject = {"MEAS-001": sha256_bytes(payload)}
    assert authenticated_meas(tmp_path, digests) == authenticated_meas(root, digests)
    # When: an extra byte changes the retained policy without changing its plan binding.
    retained.write_bytes(payload + b"\n")
    with pytest.raises(BenchmarkError) as failure:
        authenticated_meas(tmp_path, digests)
    # Then: selected settings cannot be taken from unbound or ambient replacement bytes.
    assert failure.value.code == "BENCH_DECISION_DRIFT"


def test_should_remain_diagnostic_when_no_reviewed_route_bundle_exists(tmp_path: Path) -> None:
    # Given: no actual accepted-route qualification artifact.
    # When: a diagnostic route binds its explicit missing evidence.
    result = qualification_references(tmp_path, None)
    # Then: engine status is not used to invent acceptance.
    assert result is None


@pytest.mark.parametrize(
    "prefix",
    [
        pytest.param(["python", "\0"], id="nul-argument"),
        pytest.param(["julia", "x" * 4097], id="oversize-argument"),
        pytest.param([], id="empty"),
    ],
)
def test_should_refuse_invalid_arguments_when_a_generic_launch_is_declared(
    prefix: list[str],
) -> None:
    # Given: an invalid bounded argv or empty invocation.
    # When: the common launch admission examines actual argv.
    with pytest.raises(BenchmarkError):
        launch_prefix(list(prefix))
    # Then: no shell or synthesized engine is substituted.
    assert prefix == [] or prefix[-1] == "x" * 4097 or "\0" in prefix[-1]


def test_should_detect_lost_lock_when_real_held_inode_is_unlinked(tmp_path: Path) -> None:
    # Given: an actual kernel-held descriptor, not simulated hardware fitness.
    path = tmp_path / "lock"
    with machine_lock(path) as acquisition:
        before = observe_held_lock(acquisition)
        # When: another actor unlinks and replaces its named path.
        path.unlink()
        path.write_bytes(b"replacement")
        after = observe_held_lock(acquisition)
    # Then: the live descriptor stays identified but has lost its authoritative name/link.
    assert before["valid"] is True and after["valid"] is False
    assert after["link_count"] == 0 and after["path_inode"] != after["inode"]


@pytest.mark.parametrize(
    "engine_status",
    [pytest.param("accepted", id="accepted"), pytest.param("preview", id="preview")],
)
def test_should_admit_synthetic_baseline_when_every_reviewed_record_is_bound(
    tmp_path: Path,
    engine_status: str,
) -> None:
    # Given: labelled synthetic records only; no engine/GPU qualification is asserted.
    binding = synthetic_qualification(tmp_path)
    binding["engine_status"] = engine_status
    # When: the same shared live/replay predicate checks the named records.
    result = accepted_route_evidence_bound(tmp_path, binding)
    # Then: this exercises the real positive predicate, not a permanently false shortcut.
    assert result is True
    assert binding["engine_status"] == engine_status


def test_should_copy_retained_manifest_when_synthetic_source_has_multiple_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: unchanged retained assets with the manifest multiply-linked like shared CAS storage.
    source = tmp_path / "source"
    _case_digest, selected = measurement_support._retain_case1b(source)
    original = Path(measurement_support.__file__).resolve().parents[3]
    status_path = "spec/canonical-reference-status.json"
    status = load_json(original / status_path, "current source status")
    suite_path = str(require_object(status["suite_manifest"], "current suite")["path"])
    # The suite manifest is a stored answer, kept wherever the answers are (placement rule).
    answers = "docs/evidence/goldens/v1"
    origins = {
        status_path: original / status_path,
        suite_path: answer_directory(original, answers) / suite_path.removeprefix(answers + "/"),
    }
    for relative, origin in origins.items():
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, destination)
    manifest = source / selected[0]
    (source / "second-manifest-link").hardlink_to(manifest)
    monkeypatch.setattr(
        measurement_support, "__file__", str(source / "tools/test-harness/tests/support.py")
    )
    with pytest.raises(BenchmarkError, match="cannot read regular descriptor"):
        load_json(manifest, "multiply-linked source")
    # When: the synthetic fixture retains its own copies before strict descriptor admission.
    target = tmp_path / "target"
    binding = synthetic_qualification(target)
    # Then: identical bytes gain no qualification except the labelled synthetic positive control.
    assert (target / selected[0]).stat().st_nlink == 1
    assert (target / selected[0]).read_bytes() == manifest.read_bytes()
    assert accepted_route_evidence_bound(target, binding) is True


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("engine_id", id="engine"),
        pytest.param("route", id="route"),
        pytest.param("source_commit", id="commit"),
        pytest.param("source_tree", id="tree"),
        pytest.param("executable_sha256", id="executable"),
        pytest.param("claimed_role_set_sha256", id="claimed-role-digest"),
        pytest.param("ready_copy", id="ready-commit"),
        pytest.param("landing_record", id="landing-commit"),
        pytest.param("distinct", id="distinct-evidence"),
        pytest.param("role_id", id="verdict-role-set"),
        pytest.param("verdict", id="verdict-pass"),
        pytest.param("roster_id", id="scenario-roster"),
        pytest.param("phase_id", id="scenario-phase"),
        pytest.param("case_manifest_sha256", id="scenario-manifest"),
        pytest.param("claimed_operations", id="forward-relabeled-train"),
    ],
)
def test_should_refuse_synthetic_binding_when_one_guarded_identity_changes(
    tmp_path: Path,
    field: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a synthetic positive with exactly one semantically wrong named binding.
    binding = synthetic_qualification(tmp_path)
    binding["engine_status"] = "preview"
    locator = require_object(binding["qualification"], "locator")
    original_roles = locator["claimed_roles"]
    if field == "distinct":
        locator["full_acceptance"] = locator["two_run_repeat"]
        guard = "_verify_distinct_evidence"
    elif field in {"ready_copy", "landing_record", "role_id", "verdict"}:
        selected = require_object(
            locator[field]
            if field in {"ready_copy", "landing_record"}
            else require_array(locator["claimed_role_verdicts"], "verdicts")[0],
            "reference",
        )
        path = str(selected["path"])
        document = load_json(tmp_path / path, "synthetic record")
        document["source_commit" if field in {"ready_copy", "landing_record"} else field] = "WRONG"
        (tmp_path / path).write_bytes(canonical_json_bytes(document))
        selected.update(reference(tmp_path, path))
        guard = (
            "_verify_qualification_record_bindings"
            if field in {"ready_copy", "landing_record"}
            else "_verify_role_verdicts"
        )
    else:
        locator[field] = (
            {"wrong": True}
            if field == "route"
            else ["train"]
            if field == "claimed_operations"
            else "WRONG"
        )
        for value in qualification_artifacts(locator):
            selected = require_object(value, "reference")
            path = str(selected["path"])
            document = load_json(tmp_path / path, "synthetic record")
            document[field] = locator[field]
            (tmp_path / path).write_bytes(canonical_json_bytes(document))
            selected.update(reference(tmp_path, path))
        if field == "claimed_role_set_sha256":
            guard = "_qualification_roles"
        elif field in {"roster_id", "phase_id", "case_manifest_sha256", "claimed_operations"}:
            guard = "_verify_scenario_claim"
        else:
            guard = "_verify_qualification_identity"

    # When: the genuine predicate, not a fixture-side equality, evaluates it.
    def assert_refused() -> None:
        with pytest.raises(BenchmarkError):
            measurement_routes.accepted_route_evidence_bound(tmp_path, binding)

    assert_refused()
    # Then: deleting only this firing guard makes the same refusal assertion fail.
    monkeypatch.setattr(
        measurement_routes,
        guard,
        lambda *_args: original_roles if guard == "_qualification_roles" else None,
    )
    with pytest.raises(pytest.fail.Exception):
        assert_refused()
