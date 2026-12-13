"""Canonical host bytes exercise the cpp_kokkos join, never supply GPU/optimizer PASS."""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
from kamerton_benchmark.jsonio import (
    JsonObject,
    canonical_json_bytes,
    parse_json_bytes,
    require_object,
    sha256_bytes,
)
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.ports import OptimizerError
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.optimizer_composition.optimizer_stored_comparison import (
    compare_stored_optimizer_apply,
    stored_optimizer_members,
    stored_optimizer_result,
)
from native_graph_qualification_comparison import (
    case_members,
    selected_case,
    selected_case1b_manifest,
)
from native_graph_qualification_transport import (
    retained,
)

from native_qualification.cpp_kokkos_optimizer_qualification import judge_optimizer_apply
from native_qualification.cpp_kokkos_optimizer_test_support import (
    SOURCE_ROOT,
    host_members,
    host_selection,
)


@pytest.mark.parametrize(
    "member",
    [pytest.param("state", id="state"), pytest.param("ledger", id="ledger")],
)
def test_should_refuse_inner_component_when_outer_members_are_individually_readable(
    native_graph_fixture_root: Path, member: str
) -> None:
    # Given: changed state/ledger bytes paired with the original complete descriptor.
    selection = host_selection(native_graph_fixture_root)
    observed = host_members(selection)
    observed[member] += b" "
    # When: the canonical judge loads the complete optimizer state.
    with pytest.raises((CanonicalReferenceError, OptimizerError), match="mismatch") as refusal:
        judge_optimizer_apply(selection, observed)
    # Then: it refuses the component identity mismatch.
    assert refusal.match("mismatch")


def test_should_refuse_variant_mismatch_when_descriptor_belongs_to_another_optimizer(
    native_graph_fixture_root: Path,
) -> None:
    # Given: a complete Hybrid checkpoint paired with an AdamW32 case authority.
    selection = host_selection(native_graph_fixture_root)
    observed = host_members(selection)
    foreign = host_members(host_selection(native_graph_fixture_root, variant="hybrid"))
    observed.update({name: foreign[name] for name in ("descriptor", "state", "ledger")})
    # When: the judge joins the foreign checkpoint to the selected optimizer.
    with pytest.raises((CanonicalReferenceError, OptimizerError), match="incompatible") as refusal:
        judge_optimizer_apply(selection, observed)
    # Then: canonical semantic compatibility refuses before comparison.
    assert refusal.match("incompatible")


@pytest.mark.parametrize(
    "field", [pytest.param("scope", id="missing-scope"), pytest.param("unknown", id="extra-field")]
)
def test_should_refuse_argument_closure_when_shared_judge_receives_incomplete_or_unknown_authority(
    field: str,
) -> None:
    # Given: an incomplete or unknown keyword selection, before any stored member is read.
    arguments: dict[str, object] = {
        "configuration_payload": b"",
        "expected": {},
        "observed": {},
        "asset_payload": b"",
        "asset_sha256": "0" * 64,
        "scope": None,
    }
    if field == "unknown":
        arguments[field] = None
    else:
        arguments.pop(field)
    invoke: Callable[..., object] = compare_stored_optimizer_apply
    # When: a dynamically supplied transport invokes the existing closed keyword API.
    with pytest.raises(ValueError, match="arguments are incomplete or unknown") as refusal:
        invoke(**arguments)
    # Then: it fails at authority closure, rather than later on a missing payload or scope.
    assert refusal.match("arguments are incomplete or unknown")


def test_should_refuse_missing_member_when_shared_state_decoder_is_called_directly(
    native_graph_fixture_root: Path,
) -> None:
    # Given: the shared decoder receives an incomplete set without outer custody.
    selection = host_selection(native_graph_fixture_root)
    members = host_members(selection)
    members.pop("ledger")
    configuration = retained(
        selection.fixture_root,
        case_members(selection.fixture_root, selection.manifest)["configuration"],
    )
    # When: the canonical stored-state owner validates the member closure.
    with pytest.raises(ValueError, match="member closure differs") as refusal:
        stored_optimizer_result(configuration, members)
    # Then: the direct API does not assume callers performed the capture check.
    assert refusal.match("member closure differs")


@pytest.mark.parametrize(
    "mode,variant",
    [
        pytest.param("bf16", "adamw32", id="bf16-adamw32"),
        pytest.param("bf16", "hybrid", id="bf16-hybrid"),
        pytest.param("fp32", "adamw32", id="fp32-adamw32"),
        pytest.param("fp32", "hybrid", id="fp32-hybrid"),
    ],
)
def test_should_keep_rust_record_when_embedded_adapter_uses_the_shared_judge(
    native_graph_fixture_root: Path,
    mode: str,
    variant: str,
) -> None:
    # Given: the actual Rust transport bodies and independently selected canonical host controls.
    selection = host_selection(native_graph_fixture_root, mode, variant)
    folder = SOURCE_ROOT / "src/rust/test_support/canonical_comparison"
    bodies = [
        re.search(r'r#"(.*?)"#;', (folder / name).read_text(), re.DOTALL)
        for name in ("authentication.rs", "optimizer.rs")
    ]
    assert all(bodies)
    script = "\n".join(body.group(1) for body in bodies if body is not None)
    observed = host_members(selection)
    request: JsonObject = {
        "manifest_reference": selection.manifest,
        "numeric_mode": mode,
        "phase": selection.phase,
        "include_roles": False,
        "members": [
            {
                "payload_hex": observed[name].hex(),
                "byte_count": str(len(observed[name])),
                "sha256": sha256_bytes(observed[name]),
            }
            for name in ("parameters", "descriptor", "state", "ledger")
        ],
    }
    # When: the existing Rust interpreter adapter invokes the shared canonical comparison owner.
    process = subprocess.run(
        [sys.executable, "-c", script, str(SOURCE_ROOT), str(SOURCE_ROOT)],
        input=canonical_json_bytes(request),
        capture_output=True,
        timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
        check=False,
    )
    # Then: record/configuration custody and the actual NoEvidence verdict are preserved.
    assert process.returncode == 0, process.stderr.decode()
    result = parse_json_bytes(process.stdout, "Rust optimizer judgment")
    cpp_result = judge_optimizer_apply(selection, observed)
    assert canonical_json_bytes(
        require_object(result["result"], "Rust verdict")
    ) == canonical_json_bytes(require_object(cpp_result["result"], "C++ verdict"))
    assert result["manifest_sha256"] == selection.manifest["sha256"]
    assert result["observed_configuration_sha256"] == cpp_result["observed_configuration_sha256"]
    assert result["expected_configuration_sha256"] == cpp_result["expected_configuration_sha256"]
    assert result["observed_sha256"] == [
        sha256_bytes(observed[name]) for name in ("parameters", "descriptor", "state", "ledger")
    ]


@pytest.mark.parametrize(
    "entry",
    [pytest.param("decode", id="state-decoder"), pytest.param("compare", id="shared-comparison")],
)
def test_should_refuse_optimizer_absence_when_shared_adapter_receives_graph_only_configuration(
    native_graph_fixture_root: Path,
    entry: str,
) -> None:
    # Given: a valid graph-only configuration and unchanged stored host controls.
    selection = host_selection(native_graph_fixture_root)
    members = case_members(selection.fixture_root, selection.manifest)
    configuration = parse_json_bytes(
        retained(selection.fixture_root, members["configuration"]), "configuration"
    )
    configuration["optimizer_configuration"] = None
    payload = canonical_json_bytes(configuration)
    observed = host_members(selection)
    own = members[selection.phase + "_optimizer_tolerance"]
    manifest, _ = selected_case(SOURCE_ROOT, selection.fixture_root, selection.manifest)
    scope = CalibratedToleranceScope(
        source_root=SOURCE_ROOT,
        calibration_data_directory=answer_directory(
            SOURCE_ROOT, "docs/evidence/goldens/tolerance-calibration"
        ),
        case_id=manifest.case_id,
        roster_id=manifest.roster_id,
        case_manifest_sha256=str(selection.manifest["sha256"]),
        phase_id=selection.phase,
        numeric_mode="bf16",
        manifest_payload=retained(selection.fixture_root, selection.manifest),
    )
    # When: either shared entry receives a configuration with no optimizer authority.
    with pytest.raises(ValueError, match="requires a training ConfigurationRecord") as refusal:
        if entry == "decode":
            stored_optimizer_result(payload, observed)
        else:
            compare_stored_optimizer_apply(
                configuration_payload=payload,
                expected=observed,
                observed=observed,
                asset_payload=retained(selection.fixture_root, own),
                asset_sha256=str(own["sha256"]),
                scope=scope,
            )
    # Then: it refuses instead of inferring an optimizer from the observed descriptor.
    assert refusal.match("requires a training ConfigurationRecord")


def test_should_refuse_phase_when_shared_judge_is_called_without_capture_custody(
    native_graph_fixture_root: Path,
) -> None:
    # Given: real host controls and a directly supplied nonapply scope.
    selection = host_selection(native_graph_fixture_root)
    members = case_members(selection.fixture_root, selection.manifest)
    observed = host_members(selection)
    own = members[selection.phase + "_optimizer_tolerance"]
    graph_reference = selected_case1b_manifest(selection.fixture_root)
    manifest, _ = selected_case(SOURCE_ROOT, selection.fixture_root, graph_reference)
    scope = CalibratedToleranceScope(
        source_root=SOURCE_ROOT,
        calibration_data_directory=answer_directory(
            SOURCE_ROOT, "docs/evidence/goldens/tolerance-calibration"
        ),
        case_id=manifest.case_id,
        roster_id=manifest.roster_id,
        case_manifest_sha256=str(graph_reference["sha256"]),
        phase_id="phase01",
        numeric_mode="bf16",
        manifest_payload=retained(selection.fixture_root, graph_reference),
    )
    # When: the canonical checking owner receives the unsupported apply selection.
    with pytest.raises(ValueError, match="selected optimizer phase differs") as refusal:
        compare_stored_optimizer_apply(
            configuration_payload=retained(selection.fixture_root, members["configuration"]),
            expected=observed,
            observed=observed,
            asset_payload=retained(selection.fixture_root, own),
            asset_sha256=str(own["sha256"]),
            scope=scope,
        )
    # Then: the shared owner cannot depend solely on either caller's phase check.
    assert refusal.match("selected optimizer phase differs")


def test_should_refuse_phase_when_shared_member_join_is_called_before_asset_read() -> None:
    # Given: an unsupported phase and a reader which must never select any case artifact.
    def forbidden_reader(role: str) -> bytes:
        pytest.fail("unexpected artifact read: " + role)

    # When: the shared four-role owner receives the unsupported phase directly.
    with pytest.raises(ValueError, match="selected optimizer phase differs") as refusal:
        stored_optimizer_members("phase01", forbidden_reader)
    # Then: phase refusal precedes every stored-role or tolerance selection.
    assert refusal.match("selected optimizer phase differs")
