import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import rfc8785
import torch
from kamerton_benchmark.ordinary.ordinary_requests import capability_request
from public_request_support import run_command

from kamerton_pytorch import command
from kamerton_pytorch.capability import capture
from kamerton_pytorch.package_build import build_fixture_roster, source_checkout
from kamerton_pytorch.routes import route


def _request(target: str) -> dict[str, Any]:
    execution = asdict(route(target, "fp32"))
    return capability_request(
        "request-" + hashlib.sha256(rfc8785.dumps(execution)).hexdigest(), execution
    )


def test_should_report_no_target_and_publish_no_evidence_when_rocm_is_hidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the ROCm build runs in a fresh process with no device visible.
    for name in (
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
    ):
        monkeypatch.setenv(name, "")
    # When: the ordinary command receives the benchmark's own request.
    code = run_command(tmp_path, _request("rocm"))
    # Then: it refuses this particular target rather than running on the CPU.
    directory = tmp_path / "outputs"
    report = json.loads((directory / "report.json").read_bytes())
    capability_refused_exit = 5
    assert code == report["exit_code"] == capability_refused_exit
    assert report["status"] == "capability_refused"
    assert report["refusal"]["reason_code"] == "target_identity_not_observed"
    assert (
        report["refusal"]["capability_predicate_id"]
        == "python_pytorch.pytorch.torch.target_identity_observed"
    )
    assert report["refusal"]["predicate_value"] is False
    assert report["outputs"] == [] and [entry.name for entry in directory.iterdir()] == [
        "report.json"
    ]


def test_should_not_accept_a_request_to_substitute_a_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: substitution would let a request for one device succeed on a different one.
    request = {**_request("cpu"), "allow_substitution": True}
    monkeypatch.setattr(command, "_select", lambda _request: pytest.fail("device was selected"))
    # When: the command examines the request envelope before calling any provider.
    report = command._execute(
        "capabilities", rfc8785.dumps(request), tmp_path / "in", tmp_path / "outputs/report"
    )
    # Then: it names the bad request and publishes no capability evidence.
    assert report.status == "usage_or_configuration_error" and not report.outputs
    assert report.error is not None and "no substitution" in report.error.message


def test_should_publish_executed_observations_and_exact_sidecar_under_a_test_source_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a test-only source rule. This checks publication, not CPU policy or qualification.
    policy = json.loads((source_checkout() / "spec/decisions/PROTOCOL-001.json").read_bytes())
    identity = policy["normative_value"]["capabilities"]["target_identity"]
    identity.update(
        scheme_values=["torch_cpu_capability"],
        scheme_sources=[
            {
                "scheme": "torch_cpu_capability",
                "source": (
                    "torch.backends.cpu.get_cpu_capability() in the executing PyTorch process"
                ),
            }
        ],
    )
    monkeypatch.setattr(
        capture, "operative_decision_payload", lambda _root, _name: rfc8785.dumps(policy)
    )
    directory = tmp_path / "outputs"
    # When: the real CPU observer executes both precisions and the ordinary command publishes.
    result = command._execute(
        "capabilities", rfc8785.dumps(_request("cpu")), tmp_path / "in", directory / "report.json"
    )
    assert result.status == "success", result.error
    record = json.loads((directory / "report.json").read_bytes())
    evidence = (directory / "capability.json").read_bytes()
    document = json.loads(evidence)
    # Then: every positive device, dtype and residency claim joins a real observation.
    assert record["outputs"][0]["sha256"] == hashlib.sha256(evidence).hexdigest()
    assert document["observations"]["target_identity"] == {
        "scheme": "torch_cpu_capability",
        "value": torch.backends.cpu.get_cpu_capability(),
    }
    assert [
        (row["dtype"], row["observed_words"])
        for row in document["observations"]["dtype_observations"]
    ] == [
        ("bf16", [0x3F40, 0xBF40]),
        ("fp32", [0x3F400000, 0xBF400000]),
    ]
    answers = record["capabilities"]
    for row in answers["device_rows"][0]["dtype_capabilities"]:
        assert row["type_present"] is True
        assert (
            row["library_accelerated"] == row["native_matrix_core_on_this_device"] == "not_claimed"
        )
    assert {
        (row["resolved_execution"]["configuration_id"], row["status"])
        for row in answers["resident_forward_sequence"]
    } == {
        ("pytorch_cpu_fp32", "implemented"),
        ("pytorch_cpu_bf16", "implemented"),
        ("pytorch_rocm_fp32", "not_started"),
        ("pytorch_rocm_bf16", "not_started"),
    }
    roster = build_fixture_roster()
    assert (directory / "payloads" / hashlib.sha256(roster).hexdigest()).read_bytes() == roster
