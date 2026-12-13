"""Real retained assets exercise the adapter only; no host-produced GPU evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    JsonObject,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_canonical.diagnostics import native_graph_comparison
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.protocol.protocol_records import decode_selftest_fixture_manifest
from kamerton_canonical.tensorpack import TensorRecord, encode_tensorpack
from native_graph_qualification_comparison import (
    GraphRoleSelection,
    authenticate_judge,
    compare_graph_capture,
    native_forward_name,
    records,
)
from native_graph_qualification_transport import GraphCapture

SOURCE_ROOT = Path(native_graph_comparison.__file__).resolve().parents[4]
FIXTURE_ROOT = answer_directory(SOURCE_ROOT, "docs/evidence/goldens/v1")
INVENTORY = "tests/conformance/selftest-fixtures/manifest.json"


def host_control(mode: str) -> tuple[GraphCapture, JsonObject]:
    """Copy canonical bytes solely to check transport/judge wiring, never a candidate run."""
    path = SOURCE_ROOT / INVENTORY
    if path.is_symlink() or not path.is_file():
        raise ValueError("current selftest inventory is not a regular file")
    payload = path.read_bytes()
    decode_selftest_fixture_manifest(
        payload, expected_byte_count=len(payload), expected_sha256=sha256_bytes(payload)
    )
    inventory = json.loads(payload)
    template = next(
        row["row"]
        for row in inventory["route_templates"]
        if row["numeric_mode"] == mode and row["row"]["purpose"] == "graph_case1a_forward_backward"
    )
    item = next(row for row in inventory["artifacts"] if row["sha256"] == template["input_sha256"])
    fixture = json.loads(
        (SOURCE_ROOT / "tests/conformance/selftest-fixtures" / item["path"]).read_bytes()
    )
    selected = fixture["source_case_manifests"][0]
    reference = {
        key: selected[key] for key in ("contract_id", "media_type", "path", "byte_count", "sha256")
    }
    reference["name"] = "case_manifest"
    manifest = json.loads((FIXTURE_ROOT / reference["path"]).read_bytes())
    members = {row["role"]: row for row in manifest["artifacts"]}
    forward = records((FIXTURE_ROOT / members["phase01_expected_forward"]["path"]).read_bytes())
    backward = records((FIXTURE_ROOT / members["phase01_expected_backward"]["path"]).read_bytes())
    run = {
        "activation_cache": encode_tensorpack(
            tuple(
                TensorRecord(
                    name=native_forward_name(row.name),
                    dtype=row.dtype,
                    shape=row.shape,
                    payload=row.payload,
                )
                for row in forward
            )
        ),
        "backward": encode_tensorpack(
            tuple(row for row in backward if row.name in ("loss", "input_gradient"))
        ),
        "gradients": encode_tensorpack(
            tuple(row for row in backward if row.name not in ("loss", "input_gradient"))
        ),
    }
    capture = GraphCapture(
        {
            "case_manifest": reference,
            "phase_id": "phase01",
            "execution": {"engine_id": "cpp_hip", "compute_dtype": mode},
        },
        (run, run.copy()),
        sha256_bytes(b"host-only canonical adapter control"),
    )
    return capture, reference


@pytest.mark.parametrize("mode", [pytest.param("fp32", id="fp32"), pytest.param("bf16", id="bf16")])
@pytest.mark.parametrize(
    "engine",
    [
        pytest.param("cpp_hip", id="hip"),
        pytest.param("python_triton", id="triton"),
        pytest.param("rust_burn", id="burn"),
        pytest.param("rust_cubecl", id="cubecl"),
    ],
)
def test_should_retain_every_role_result_when_selected_canonical_judge_runs(
    mode: str, engine: str, native_graph_fixture_root: Path
) -> None:
    # Given: real authenticated fixtures but deliberately canonical host control bytes.
    capture, reference = host_control(mode)
    require_object(capture.index["execution"], "synthetic execution")["engine_id"] = engine
    # When: the adapter invokes the existing canonical judges without HIP envelope fabrication.
    result = compare_graph_capture(
        capture,
        source_root=SOURCE_ROOT,
        fixture_root=native_graph_fixture_root,
        selected_manifest=reference,
        role_selection=GraphRoleSelection(engine, native_forward_name),
    )
    # Then: all mandatory roles in both runs retain their complete verdict fields.
    assert result["qualification_complete"] is False
    assert result["engine_id"] == engine
    assert result["scope"] == "authenticated_scenario_persisted_roles_only"
    phases = [require_object(value, "phase") for value in require_array(result["phases"], "phases")]
    assert {phase["phase"] for phase in phases} == {"forward", "backward"}
    for phase in phases:
        runs = require_array(phase["runs"], "runs")
        assert runs[0] == runs[1]
        assert runs[0]
        for value in require_array(runs[0], "run"):
            verdict = require_object(require_object(value, "role")["result"], "verdict")
            if "passed" in verdict:
                assert {
                    "error_norm",
                    "effective_limit",
                    "failure_reason_ids",
                    "bf16_mismatch_count",
                    "bf16_permitted_mismatch_count",
                } <= verdict.keys()
            else:
                assert verdict["status"] == "no_evidence"
                assert verdict["reason_id"]
    if mode == "fp32":
        assert any(
            require_object(require_object(value, "role")["result"], "verdict").get("status")
            == "no_evidence"
            for phase in phases
            for value in require_array(require_array(phase["runs"], "runs")[0], "run")
        )


def test_should_refuse_foreign_judge_when_source_selection_differs(tmp_path: Path) -> None:
    # Given: an unrelated root rather than the explicitly imported canonical owner.
    # When: judge authentication examines the unrelated source root.
    with pytest.raises(ValueError, match="canonical judge source root differs") as refusal:
        authenticate_judge(tmp_path)
    # Then: no copied or old judge is silently selected for qualification.
    assert refusal.match("canonical judge source root differs")


def test_should_refuse_foreign_case_when_capture_cannot_choose_its_truth() -> None:
    # Given: canonical control bytes paired with a different externally selected manifest.
    capture, reference = host_control("bf16")
    selected = dict(reference)
    selected["sha256"] = "0" * 64
    # When: the comparator authenticates the externally selected manifest.
    with pytest.raises(ValueError, match="selected case manifest") as refusal:
        compare_graph_capture(
            capture,
            source_root=SOURCE_ROOT,
            fixture_root=FIXTURE_ROOT,
            selected_manifest=selected,
            role_selection=GraphRoleSelection("cpp_hip", native_forward_name),
        )
    # Then: the capture cannot redirect the fixture/reference authority.
    assert refusal.match("selected case manifest")


def test_should_refuse_phase_when_selected_graph_capture_names_an_optimizer_apply() -> None:
    # Given: synthetic graph control bytes with an optimizer apply selected in the capture.
    capture, reference = host_control("bf16")
    capture.index["phase_id"] = "apply01"
    # When: the shared selection owner rechecks the graph's externally required phase.
    with pytest.raises(ValueError, match="selected phase differs") as refusal:
        compare_graph_capture(
            capture,
            source_root=SOURCE_ROOT,
            fixture_root=FIXTURE_ROOT,
            selected_manifest=reference,
            role_selection=GraphRoleSelection("cpp_hip", native_forward_name),
        )
    # Then: graph observations cannot redirect comparison to optimizer assets.
    assert refusal.match("selected phase differs")
