"""Execute the moved Rust transport scripts against retained bytes, without a build/device."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.suite.suite_records import (
    decode_case_manifest,
    decode_suite_manifest,
)

_ROOT = Path(__file__).resolve().parents[3]
_SUPPORT = _ROOT / "src/rust/test_support/canonical_comparison"
# Authored from the approved case1a BF16 control screens, never transport output.
_GRAPH_PASSED_ROLES = frozenset(
    {
        ("forward", "blocks.00000000.next_residual_stream"),
        ("forward", "blocks.00000001.next_residual_stream"),
        ("forward", "prediction"),
        ("backward", "blocks.00000001.down_projection.weight"),
        ("backward", "blocks.00000001.gate_projection.weight"),
        ("backward", "blocks.00000001.up_projection.weight"),
        ("backward", "final_normalization.normalization_scale"),
        ("backward", "loss"),
        ("backward", "output_projection.bias"),
        ("backward", "output_projection.weight"),
    }
)
_LOCALIZED_MEDIAN_GAP = "localized_median_factor1.05:inadequate-localized"
_GRAPH_REQUIRED_CONTROL_GAPS = {
    "blocks.00000000.down_projection.weight": _LOCALIZED_MEDIAN_GAP,
    "blocks.00000000.gate_projection.weight": _LOCALIZED_MEDIAN_GAP,
    "blocks.00000000.normalization_scale": _LOCALIZED_MEDIAN_GAP,
    "blocks.00000000.up_projection.weight": _LOCALIZED_MEDIAN_GAP,
    "blocks.00000001.normalization_scale": _LOCALIZED_MEDIAN_GAP,
    "input_gradient": _LOCALIZED_MEDIAN_GAP,
    "input_projection.weight": _LOCALIZED_MEDIAN_GAP,
}
# Derived: three persisted forward plus thirteen backward roles in the retained CE manifest.
_CROSS_ENTROPY_ROLE_COUNT = 16


def _retained(digest: str) -> bytes:
    payload = (
        answer_directory(_ROOT, "docs/evidence/goldens/v1") / "objects/sha256" / digest[:2] / digest
    ).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == digest
    return payload


def _packet(payload: bytes) -> dict[str, str]:
    return {
        "payload_hex": payload.hex(),
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _current_manifest(roster_id: str) -> str:
    """Authenticate the same authored scenario through its current runtime CAS locator."""
    locator = json.loads((_ROOT / "spec/canonical-reference-status.json").read_bytes())[
        "suite_manifest"
    ]
    suite = decode_suite_manifest(
        (
            answer_directory(_ROOT, "docs/evidence/goldens/v1")
            / locator["path"].removeprefix("docs/evidence/goldens/v1/")
        ).read_bytes(),
        expected_byte_count=int(locator["byte_count"]),
        expected_sha256=locator["sha256"],
    )
    selected = [
        case for case in suite.cases if (case.roster_id, case.numeric_mode) == (roster_id, "bf16")
    ]
    assert len(selected) == 1
    reference = selected[0].manifest
    manifest = decode_case_manifest(
        _retained(reference.sha256),
        expected_byte_count=int(reference.byte_count),
        expected_sha256=reference.sha256,
    )
    assert (manifest.roster_id, manifest.numeric_mode) == (roster_id, "bf16")
    return reference.sha256


def _request(kind: str, roster_id: str | None = None) -> dict[str, Any]:
    digest = _current_manifest(roster_id or ("1a" if kind == "graph" else "1-adv"))
    payload = _retained(digest)
    artifacts = {item["role"]: item for item in json.loads(payload)["artifacts"]}
    request: dict[str, Any] = {
        "manifest_reference": {
            "path": f"objects/sha256/{digest[:2]}/{digest}",
            "byte_count": str(len(payload)),
            "sha256": digest,
        },
        "numeric_mode": "bf16",
    }
    if kind == "graph":
        request["phase_id"] = "phase01"
        for phase in ("forward", "backward"):
            request[phase] = _packet(_retained(artifacts[f"phase01_expected_{phase}"]["sha256"]))
    else:
        request["phase"] = "apply01"
        request["include_roles"] = False
        request["members"] = [
            _packet(_retained(artifacts[f"apply01_next_{role}"]["sha256"]))
            for role in (
                "parameters",
                "optimizer_state",
                "optimizer_state_tensorpack",
                "neuron_reset_ledger",
            )
        ]
    return request


def _run(kind: str, request: dict[str, Any]) -> subprocess.CompletedProcess[str]:
    def literal(name: str) -> str:
        text = (_SUPPORT / f"{name}.rs").read_text(encoding="utf-8")
        _, opening, remainder = text.partition('r#"')
        body, closing, _ = remainder.partition('"#;')
        assert opening and closing, "actual Rust transport script literal is absent"
        return body

    environment = {
        **os.environ,
        "PYTHONPATH": str(_ROOT / "canonical-reference/src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OPENBLAS_CORETYPE": "Haswell",
        "OPENBLAS_L2_SIZE": "2048",
        "NPY_DISABLE_CPU_FEATURES": "X86_V4",
    }
    # Derived diagnostic bound, not a numerical tolerance or device runtime timeout.
    return subprocess.run(
        [sys.executable, "-c", literal("authentication") + literal(kind), str(_ROOT), str(_ROOT)],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
        env=environment,
    )


@pytest.mark.parametrize(
    "kind",
    [pytest.param("graph", id="graph-phases"), pytest.param("optimizer", id="optimizer-members")],
)
def test_should_preserve_actual_transport_judgments_when_retained_positive_controls_cross(
    kind: str,
) -> None:
    # Given: independent authenticated graph/state controls and the actual shared Rust scripts.
    request = _request(kind)
    # When: the same interpreter boundary runs without compiling or executing an engine.
    process = _run(kind, request)
    # Then: retained outcomes stay explicit, including refused required controls, not qualification.
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    if kind == "graph":
        assert [item["phase"] for item in result] == ["forward", "backward"]
        outcomes = {
            (phase["phase"], role["stored_name"]): role["result"]
            for phase in result
            for role in phase["roles"]
        }
        assert len(outcomes) == sum(len(phase["roles"]) for phase in result)
        assert set(outcomes) == _GRAPH_PASSED_ROLES | {
            ("backward", name) for name in _GRAPH_REQUIRED_CONTROL_GAPS
        }
        assert {
            key for key, value in outcomes.items() if value.get("passed") is True
        } == _GRAPH_PASSED_ROLES
        for name, gap in _GRAPH_REQUIRED_CONTROL_GAPS.items():
            assert outcomes["backward", name] == {
                "status": "no_evidence",
                "reason_id": "calibrated_required_control_evidence",
                "unresolved_requirement_ids": [
                    "case1_benign_graph_v1",
                    "1a",
                    "bf16",
                    "phase01",
                    "graph",
                    name,
                    gap,
                ],
            }
    else:
        # This authenticated adversarial selected apply has retained required controls;
        # unlike the benign optimizer fixture it is not a NoEvidence control.
        assert result["result"]["status"] == "pass"
        assert result["result"]["comparisons"]
        assert not result["result"]["exact_failure_reason_ids"]
        assert all(item["passed"] for item in result["result"]["comparisons"])


@pytest.mark.parametrize(
    "mutation,reason",
    [
        pytest.param("manifest", "retained identity differs", id="substituted-manifest"),
        pytest.param("payload", "observed transport identity differs", id="substituted-packet"),
        pytest.param("length", "observed transport identity differs", id="wrong-packet-length"),
        pytest.param("dtype", "manifest numeric mode differs", id="wrong-numeric-mode"),
        pytest.param("missing_phase_id", "graph request fields differ", id="missing-phase-id"),
        pytest.param("extra", "graph request fields differ", id="unexpected-request-field"),
    ],
)
def test_should_refuse_actual_transport_before_judging_when_authenticated_request_is_changed(
    mutation: str,
    reason: str,
) -> None:
    # Given: one contradiction in an otherwise authenticated graph request.
    request = _request("graph")
    if mutation == "manifest":
        request["manifest_reference"]["sha256"] = "0" * 64
    elif mutation == "payload":
        request["forward"]["payload_hex"] = "00" + request["forward"]["payload_hex"][2:]
    elif mutation == "length":
        request["forward"]["byte_count"] = "0"
    elif mutation == "dtype":
        request["numeric_mode"] = "fp32"
    elif mutation == "missing_phase_id":
        request.pop("phase_id")
    else:
        request["peer_route_result"] = {}
    # When: the actual shared transport, not a parallel test implementation, receives it.
    process = _run("graph", request)
    # Then: the intended authentication/closure refusal fires before a numerical result is printed.
    assert process.returncode != 0
    assert reason in process.stderr
    assert not process.stdout


@pytest.mark.parametrize(
    "mutation,reason",
    [
        pytest.param(
            "missing_include_roles",
            "optimizer request fields differ",
            id="missing-include-roles",
        ),
        pytest.param("extra", "optimizer request fields differ", id="unexpected-request-field"),
    ],
)
def test_should_refuse_optimizer_transport_before_judging_when_request_fields_differ(
    mutation: str,
    reason: str,
) -> None:
    # Given: an otherwise authenticated optimizer request whose closed field set is broken.
    request = _request("optimizer")
    if mutation == "missing_include_roles":
        request.pop("include_roles")
    else:
        request["peer_route_result"] = {}
    # When: the actual shared optimizer transport receives the malformed request.
    process = _run("optimizer", request)
    # Then: request field closure fails before any numerical judgment is emitted.
    assert process.returncode != 0
    assert reason in process.stderr
    assert not process.stdout


def test_should_join_selected_ce_roles_when_bf16_sources_are_authenticated() -> None:
    # Given: the selected benign CE cell, not MSE and not a substituted CPU-route answer.
    request = _request("graph", "1b")
    # When: its original persisted forward/backward packs cross the same actual Rust script.
    process = _run("graph", request)
    # Then: every original role joins; existing diagnostics/refusals remain individually visible.
    assert process.returncode == 0, process.stderr
    outcomes = [role["result"] for phase in json.loads(process.stdout) for role in phase["roles"]]
    assert len(outcomes) == _CROSS_ENTROPY_ROLE_COUNT
    diagnostics = [item for item in outcomes if "passed" in item]
    assert diagnostics
    assert all(item["passed"] for item in diagnostics)
    assert all(
        item["reason_id"] and item["unresolved_requirement_ids"]
        for item in outcomes
        if item.get("status") == "no_evidence"
    )
