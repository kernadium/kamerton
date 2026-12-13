"""Synthetic record/binding controls, never physical role verdicts or acceptance."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    parse_json_bytes,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_build import (
    build_configuration,
    registered_build_commands,
)
from kamerton_benchmark.measurement.measurement_routes import qualification_references
from kamerton_benchmark.runtime.interpreted_runtime import capture_runtime_identity
from kamerton_canonical.diagnostics.tolerance_comparison_identity import phase_comparison_id
from native_graph_qualification_records import (
    RoleRecordSelection,
    claimed_case_roles,
    retain_role_records,
    scenario_claim,
    selected_route,
)
from native_graph_qualification_transport import GraphCapture, ProducerBinding
from registered_runtimes.test_interpreted_runtime import runtime_control

from native_qualification.test_cpp_hip_qualification_process import (
    COMMIT,
    EXECUTION,
    SOURCE_ROOT,
    TREE,
    manifest_reference,
)

CASE1B_PERSISTED_ROLE_COUNT = 16


def control() -> tuple[GraphCapture, JsonObject, tuple[str, ...]]:
    """Two explicitly synthetic role results exercise custody, not arithmetic."""
    rows: list[JsonValue] = []
    roles = []
    for phase, name in (("forward", "logits"), ("backward", "input_gradient")):
        role: JsonObject = {"stored_name": name, "result": {"passed": True, "host_control": True}}
        rows.append({"phase": phase, "runs": [[role], [role.copy()]]})
        roles.append(
            phase_comparison_id(name, phase="forward" if phase == "forward" else "backward")
        )
    producer: JsonObject = {
        "implementation": {"engine_id": "cpp_hip"},
        "source": {"commit": COMMIT, "tree": TREE},
        "build_artifacts": {"files": [{"path": "synthetic-only", "sha256": "3" * 64}]},
    }
    index: JsonObject = {
        "execution": EXECUTION,
        "producer": producer,
        "case_manifest": manifest_reference(),
    }
    capture = GraphCapture(
        index, ({"host_control": b"synthetic"}, {"host_control": b"synthetic"}), "5" * 64
    )
    judgment: JsonObject = {
        "engine_id": "cpp_hip",
        "capture_sha256": capture.index_sha256,
        "case_manifest_sha256": manifest_reference()["sha256"],
        "phases": rows,
    }
    return capture, judgment, tuple(sorted(roles))


def retain_control(
    directory: Path,
    capture: GraphCapture,
    judgment: JsonObject,
    roles: tuple[str, ...],
    fixture_root: Path,
) -> JsonObject:
    return retain_role_records(
        directory,
        capture=capture,
        judgment=judgment,
        selection=RoleRecordSelection(
            "cpp_hip",
            selected_route(SOURCE_ROOT / "spec/cpp-package-layout.json", EXECUTION),
            ProducerBinding(COMMIT, TREE, "3" * 64),
            roles,
            scenario_claim(fixture_root, manifest_reference()),
        ),
    )


def test_should_bind_complete_case_denominator_when_selected_manifest_is_case1b(
    native_graph_fixture_root: Path,
) -> None:
    # Given: existing retained case1b, not a candidate-selected or newly generated answer.
    # When: the complete claimed set is derived mechanically from its persisted roles.
    roles = claimed_case_roles(native_graph_fixture_root, manifest_reference())
    # Then: all3forward+13backward comparisons are bound once, with no training claim.
    assert len(roles) == CASE1B_PERSISTED_ROLE_COUNT
    assert roles == tuple(sorted(set(roles)))
    assert phase_comparison_id("logits", phase="forward") in roles
    assert phase_comparison_id("loss", phase="backward") in roles
    claim = scenario_claim(native_graph_fixture_root, manifest_reference())
    assert claim["roster_id"] == "1b"
    assert claim["phase_id"] == "phase01"
    assert claim["claimed_operations"] == ["backward-from-cache", "forward"]
    assert "train" not in claim["claimed_operations"]


def test_should_remain_unqualified_when_only_role_and_repeat_records_exist(
    tmp_path: Path, native_graph_fixture_root: Path
) -> None:
    # Given: synthetic verdicts expressly labelled as host controls.
    capture, judgment, roles = control()
    # When: the narrow record adapter binds source, route, executable and complete role set.
    locator = retain_control(tmp_path, capture, judgment, roles, native_graph_fixture_root)
    # Then: missing real acceptance, READY and landing cannot be fabricated.
    assert locator["qualification_complete"] is False
    assert locator["missing_evidence"] == ["full_acceptance", "ready_copy", "landing_record"]
    assert not {"full_acceptance", "ready_copy", "landing_record"} & locator.keys()
    with pytest.raises(BenchmarkError, match="qualification locator"):
        qualification_references(tmp_path, locator)
    assert locator["claimed_role_set_sha256"] == sha256_bytes(canonical_json_bytes(list(roles)))
    keys = (
        "engine_id",
        "route",
        "source_commit",
        "source_tree",
        "executable_sha256",
        "claimed_role_set_sha256",
        "roster_id",
        "phase_id",
        "case_manifest_sha256",
        "claimed_operations",
    )
    for value in [
        *require_array(locator["claimed_role_verdicts"], "roles"),
        locator["two_run_repeat"],
    ]:
        reference = require_object(value, "reference")
        raw = (tmp_path / require_string(reference["path"], "record path")).read_bytes()
        assert reference["byte_count"] == len(raw)
        assert reference["sha256"] == sha256_bytes(raw)
        record = parse_json_bytes(raw, "host-only record")
        assert all(record[key] == locator[key] for key in keys)


def test_should_select_clean_optimized_build_when_hip_registry_drives_harness() -> None:
    # Given: the actual HIP registered argv, not an inferred binary optimization level.
    commands = registered_build_commands(SOURCE_ROOT, "cpp_hip")
    # When: the existing timing build predicate reads only those declared commands.
    configuration = build_configuration(commands, measured=True)
    # Then: Release execution is separate from Debug lint; no actual build PASS is invented.
    assert configuration["optimized"] is True
    assert configuration["instrumented_or_debug"] is False
    assert "build/cpp-hip/gate-device-release" in require_array(commands[0], "configure argv")


def test_should_keep_nonpass_when_an_actual_judge_role_is_unresolved(
    tmp_path: Path, native_graph_fixture_root: Path
) -> None:
    # Given: a synthetic NoEvidence outcome, not a borrowed elementary envelope.
    capture, judgment, roles = control()
    phase = require_object(require_array(judgment["phases"], "phases")[0], "phase")
    run = require_array(require_array(phase["runs"], "runs")[1], "run")
    require_object(run[0], "role")["result"] = {
        "status": "no_evidence",
        "reason_id": "host_control",
    }
    # When: both original outcomes are retained in the role record.
    locator = retain_control(tmp_path, capture, judgment, roles, native_graph_fixture_root)
    # Then: byte repeatability never rescues a missing numerical verdict.
    assert locator["scenario_role_verdicts_passed"] is False
    values = [
        parse_json_bytes((tmp_path / require_string(row["path"], "role path")).read_bytes(), "role")
        for value in require_array(locator["claimed_role_verdicts"], "roles")
        for row in (require_object(value, "reference"),)
    ]
    assert any(row["verdict"] == "NONPASS" for row in values)


def test_should_refuse_subset_when_complete_scenario_role_set_is_selected(
    tmp_path: Path, native_graph_fixture_root: Path
) -> None:
    # Given: a claimed denominator larger than the captured synthetic role inventory.
    capture, judgment, roles = control()
    # When: record retention authenticates the complete selected role set.
    # Then: missing comparisons cannot silently shrink the claimed set.
    with pytest.raises(ValueError, match="complete selected scenario"):
        retain_control(
            tmp_path,
            capture,
            judgment,
            tuple(sorted((*roles, "missing-role"))),
            native_graph_fixture_root,
        )
    assert not (tmp_path / "qualification").exists()


def test_should_refuse_route_when_layout_does_not_bind_selected_provider() -> None:
    # Given: the correct configuration ID with a misleading actual provider.
    # When: route selection checks the layout against the actual provider.
    # Then: the adapter refuses a provider that does not match the layout binding.
    with pytest.raises(ValueError, match="layout and actual"):
        selected_route(
            SOURCE_ROOT / "spec/cpp-package-layout.json",
            EXECUTION | {"provider_id": "unknown_provider_a"},
        )


def test_should_retain_runtime_in_named_records_when_interpreted_build_is_absent(
    tmp_path: Path, native_graph_fixture_root: Path
) -> None:
    # Given: explicitly synthetic verdicts, not a real Triton graph or qualification.
    capture, judgment, roles = control()
    producer, packages = runtime_control(tmp_path)
    runtime = capture_runtime_identity(tmp_path, Path(sys.executable), producer, packages)
    assert runtime["source_commit"] is None
    digest = require_string(require_object(runtime["executable"], "executable")["sha256"], "digest")
    execution = EXECUTION | {
        "engine_id": "python_triton",
        "backend_id": "gpu_triton",
        "provider_id": "project_owned_triton",
        "device_id": "hip_gpu0",
        "configuration_id": "graph_forward_test",
    }
    capture.index.update(producer=producer, execution=execution, runtime_identity=runtime)
    judgment["engine_id"] = "python_triton"
    # When: neutral records preserve the actual interpreted absence and launch tuple.
    locator = retain_role_records(
        tmp_path,
        capture=capture,
        judgment=judgment,
        selection=RoleRecordSelection(
            "python_triton",
            selected_route(SOURCE_ROOT / "spec/python-package-layout.json", execution),
            ProducerBinding(
                None, require_string(runtime["source_tree"], "actual source tree"), digest, runtime
            ),
            roles,
            scenario_claim(native_graph_fixture_root, manifest_reference()),
        ),
    )
    # Then: the closed locator gains no field; named records retain runtime facts without promotion.
    assert "runtime_identity" not in locator and locator["qualification_complete"] is False
    for value in [
        *require_array(locator["claimed_role_verdicts"], "roles"),
        locator["two_run_repeat"],
    ]:
        reference = require_object(value, "reference")
        document = parse_json_bytes(
            (tmp_path / require_string(reference["path"], "path")).read_bytes(), "record"
        )
        assert document["runtime_identity"] == runtime and document["executable_sha256"] == digest
