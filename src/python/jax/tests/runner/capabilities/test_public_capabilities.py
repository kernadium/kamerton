"""Public-answer controls with explicit synthetic observations, CPU only."""

import errno
import hashlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import rfc8785
from kamerton_canonical.runner.protocol.report_records import serialize_report
from kamerton_canonical.runner.protocol.request_records import RequestParseError, parse_request
from kamerton_python_shared.capability.payloads import CapturedCapabilityEvidence
from kamerton_python_shared.runner.capability_projection import PublicCapabilityCapture

from kamerton_jax._internal import jax_backend
from kamerton_jax._internal.execution_device import JAX_GPU_ROUTE
from kamerton_jax.engine.capability.capability_observation import CapabilityTargetNotObservedError
from kamerton_jax.runner.__main__ import execute_ordinary_operation
from kamerton_jax.runner.capabilities import (
    _capability_admission,
    public_capabilities,
)
from runner.capabilities.test_capability_evidence import (
    _synthetic_capture,
)
from runner.capabilities.test_current_capability_observation import _capability_request
from runner.capabilities.test_public_capability_capture import _install


class WhenOwnObservationsBecomePublicAnswers:
    def should_name_instruction_gaps_without_promoting_them_to_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a synthetic own-capture seam with executed dtype/HLO structure, not qualification.
        monkeypatch.setattr(
            public_capabilities,
            "capture_public_observations",
            lambda _anchor, _route: _synthetic_capture(),
        )
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        # When: the real public projection serializes its required answer denominator.
        captured = public_capabilities.capture_public_capabilities(
            anchor, JAX_GPU_ROUTE, "capabilities.json", ("structural-only",)
        )
        payload = captured.evidence
        result = cast(dict[str, Any], captured.capabilities)
        retained: dict[str, Any] = json.loads(payload)
        # Then: six dtype answers plus target retain their proof/missing-proof distinction.
        assert b"payload_base64" not in payload
        assert [row["dtype"] for row in result["device_rows"][0]["dtype_capabilities"]] == [
            "bf16",
            "fp32",
        ]
        assert result["device_rows"][0]["instruction_routes"] == []
        for row in result["predicate_rows"]:
            identity = row["predicate_id"]
            if row["predicate_value"] == "not_claimed":
                assert row["evidence_reference"] is None
                assert row["missing_proof"] == retained["missing_proof"][identity]
            else:
                reference = row["evidence_reference"]
                assert reference["evidence_sha256"] == hashlib.sha256(payload).hexdigest()
                assert reference["evidence_byte_count"] == str(len(payload))
                assert retained["predicate_values"][identity] is row["predicate_value"]
                assert (reference["provenance_class"] == "compile_target") == identity.endswith(
                    ".library_accelerated"
                )

    @pytest.mark.parametrize(
        "output_directory",
        (
            pytest.param("outputs", id="top-level-outputs"),
            pytest.param("nested/outputs", id="nested-outputs"),
        ),
    )
    def should_commit_evidence_before_a_success_report_when_capture_is_complete(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output_directory: str
    ) -> None:
        # Given: the same explicit synthetic capture seam, not a hardware claim.
        monkeypatch.setattr(
            public_capabilities,
            "capture_public_observations",
            lambda _anchor, _route: _synthetic_capture(),
        )
        request = _capability_request(tmp_path)
        document = json.loads(request.canonical_json)
        document["output_directory"] = output_directory
        document["expected_outputs"][0]["path"] = f"{output_directory}/capability.json"
        request = parse_request(json.dumps(document).encode())
        # When: the actual ordinary process dispatcher runs the public capabilities owner.
        result = execute_ordinary_operation(
            request.canonical_json, tmp_path, tmp_path / output_directory / "report.json"
        )
        # Then: the report refers to bytes already present and sidecars exist under payloads/.
        assert result.exit_code == 0 and result.capabilities is not None
        output = result.outputs[0]
        evidence_bytes = (tmp_path / output.path).read_bytes()
        assert hashlib.sha256(evidence_bytes).hexdigest() == output.sha256
        assert b"payload_base64" not in evidence_bytes
        evidence_doc = json.loads(evidence_bytes)
        roster_ref = evidence_doc["prepared_build_roster"]
        roster_file = (tmp_path / output.path).parent / roster_ref["path"]
        assert roster_file.is_file() and not roster_file.is_symlink()
        assert hashlib.sha256(roster_file.read_bytes()).hexdigest() == roster_ref["sha256"]
        for obs in evidence_doc["observations"]["dtype_observations"]:
            for item in obs["emitted_files"]:
                emitted_file = (tmp_path / output.path).parent / item["path"]
                assert emitted_file.is_file() and not emitted_file.is_symlink()
                assert hashlib.sha256(emitted_file.read_bytes()).hexdigest() == item["sha256"]
        assert (tmp_path / output_directory / "report.json").is_file()
        capabilities = json.loads(serialize_report(result))["capabilities"]
        references = [
            row["evidence_reference"]
            for row in capabilities["predicate_rows"]
            if row["evidence_reference"] is not None
        ]
        topology = capabilities["device_rows"][0]["topology"]
        slots = [
            topology[name] for name in ("compute_unit_count", "wave_width", "shared_memory_size")
        ]
        slots.extend(
            slot for level in topology["cache_hierarchy"].values() for slot in level.values()
        )
        references.extend(
            slot["provenance"]
            if slot["slot_state"] == "reported"
            else slot["non_exposure_evidence"]
            for slot in slots
        )
        assert references and all(
            (
                reference["evidence_path"],
                reference["evidence_byte_count"],
                reference["evidence_sha256"],
            )
            == (output.path, output.byte_count, output.sha256)
            for reference in references
        )

    def should_refuse_only_target_observation_when_the_selected_device_is_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the owned native observation boundary explicitly reports no observed target.
        def absent(*_arguments: object) -> PublicCapabilityCapture:
            raise CapabilityTargetNotObservedError("selected ROCm target not observed")

        monkeypatch.setattr(_capability_admission, "capture_public_capabilities", absent)
        request = _capability_request(tmp_path)
        # When: the public owner classifies the actual absence signal.
        result = execute_ordinary_operation(
            request.canonical_json, tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: no dtype negative or substituted CPU success is manufactured.
        assert result.exit_code == 5 and result.outputs == () and result.capabilities is None
        assert result.refusal is not None and result.refusal.predicate_value is False
        assert result.refusal.capability_predicate_id.endswith(".target_identity_observed")

    @pytest.mark.parametrize(
        "location",
        (
            pytest.param("requested", id="requested-execution"),
            pytest.param("configuration", id="configuration-execution"),
        ),
    )
    def should_use_the_fixed_recipe_reason_when_fp16_is_requested(
        self, tmp_path: Path, location: str
    ) -> None:
        # Given: a recognized FP16 identifier in the requested training recipe.
        document = json.loads(_capability_request(tmp_path).canonical_json)
        selected = (
            document["requested_execution"]
            if location == "requested"
            else document["configuration"].setdefault("execution_configuration", {})
        )
        selected.update(compute_dtype="fp16", storage_dtype="fp16")
        # When: the process dispatcher rejects it before any device or fixture work.
        result = execute_ordinary_operation(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: exit2 is configuration refusal, not a hardware predicate or capability claim.
        assert result.status == "usage_or_configuration_error" and result.exit_code == 2
        assert (
            result.error is not None and result.error.reason_code == "fp16_not_in_training_recipe"
        )
        assert result.refusal is None and result.outputs == ()

    def should_refuse_an_unknown_selector_before_capability_capture(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an unregistered selector and a capture seam that must never run on invalid input.
        document = json.loads(_capability_request(tmp_path).canonical_json)
        document["requested_execution"].update(execution_mode="strict", compute_dtype="bf16")

        def forbidden(*_arguments: object) -> object:
            raise AssertionError("unknown selector must be refused before capture")

        monkeypatch.setattr(_capability_admission, "capture_public_capabilities", forbidden)
        # When: the public dispatcher authenticates the closed eleven-field request.
        # Then: an unknown field fails parsing before capture, not as a hardware refusal.
        with pytest.raises(RequestParseError, match=r"requested_execution.*unknown"):
            execute_ordinary_operation(
                json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
            )

    @pytest.mark.parametrize(
        "fault,message",
        (
            pytest.param("dtype", "complete required dtype denominator", id="dtype-denominator"),
            pytest.param(
                "library", "complete required dtype denominator", id="library-denominator"
            ),
            pytest.param("nonbool", "library observation must be boolean", id="nonboolean-library"),
            pytest.param(
                "verdict", "storage witness verdict must be boolean", id="nonboolean-witness"
            ),
        ),
    )
    def should_reject_inconsistent_answers_when_owned_observations_are_mutated(
        self, monkeypatch: pytest.MonkeyPatch, fault: str, message: str
    ) -> None:
        # Given: a synthetic capture with an adjacent denominator or nonboolean-library mutation.
        synthetic = _synthetic_capture()
        document = json.loads(synthetic.document_bytes)
        if fault == "dtype":
            document["observations"]["dtype_observations"].reverse()
        elif fault == "library":
            document["library_observations"].pop()
        elif fault == "nonbool":
            document["library_observations"][0]["library_accelerated"] = 0
        else:
            document["observations"]["dtype_observations"][0]["storage_witness_passed"] = 1
        monkeypatch.setattr(
            public_capabilities,
            "capture_public_observations",
            lambda _anchor, _route: CapturedCapabilityEvidence(
                rfc8785.dumps(document), synthetic.payloads
            ),
        )
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        # When: the actual public projection validates the complete closed answers.
        with pytest.raises(ValueError, match=message) as failure:
            public_capabilities.capture_public_capabilities(
                anchor, JAX_GPU_ROUTE, "capabilities.json", ("structural-only",)
            )
        # Then: neither a reordered denominator nor a truthy coercion becomes a capability fact.
        assert message in str(failure.value)

    def should_leave_type_unclaimed_when_the_executed_storage_verdict_is_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: retained synthetic bytes lack the actual completed storage witness verdict.
        synthetic = _synthetic_capture()
        document = json.loads(synthetic.document_bytes)
        document["observations"]["dtype_observations"][0].pop("storage_witness_passed")
        monkeypatch.setattr(
            public_capabilities,
            "capture_public_observations",
            lambda _anchor, _route: CapturedCapabilityEvidence(
                rfc8785.dumps(document), synthetic.payloads
            ),
        )
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        # When: the actual public projection authenticates the required BF16 answer.
        captured = public_capabilities.capture_public_capabilities(
            anchor, JAX_GPU_ROUTE, "capabilities.json", ("structural-only",)
        )
        retained = json.loads(captured.evidence)
        identity = "python_jax.gpu_jax.project_owned_jax.bf16.type_present"
        # Then: missing verdict cannot default true; the answer names the absent witness.
        assert retained["predicate_values"][identity] == "not_claimed"
        assert "verdict was not retained" in retained["missing_proof"][identity]


class WhenCapabilitySidecarsArePublished:
    def should_publish_build_roster_sidecar_without_base64_in_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: real build-roster expansion paired with synthetic device probes.
        _install(monkeypatch)
        monkeypatch.setattr(
            _capability_admission,
            "_capability_anchor",
            lambda: jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32)),
        )
        request = _capability_request(tmp_path)
        # When: ordinary capabilities executes and publishes capability_evidence and sidecars.
        result = execute_ordinary_operation(
            request.canonical_json, tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: the prepared build roster lives in payloads/<sha256> and JSON stays compact.
        assert result.exit_code == 0 and result.capabilities is not None
        evidence_path = tmp_path / result.outputs[0].path
        evidence_bytes = evidence_path.read_bytes()
        assert b"payload_base64" not in evidence_bytes
        assert len(evidence_bytes) < (1 << 20)
        evidence_doc = json.loads(evidence_bytes)
        roster_ref = evidence_doc["prepared_build_roster"]
        roster_file = evidence_path.parent / roster_ref["path"]
        assert roster_ref["path"] == f"payloads/{roster_ref['sha256']}"
        roster_bytes = roster_file.read_bytes()
        assert len(roster_bytes) == int(roster_ref["byte_count"]) > len(evidence_bytes)
        assert hashlib.sha256(roster_bytes).hexdigest() == roster_ref["sha256"]
        assert len(json.loads(roster_bytes)) == 12
        report_doc = json.loads(serialize_report(result))
        assert report_doc["capabilities"]["selftest_fixture_roster_sha256"] == roster_ref["sha256"]

    @pytest.mark.parametrize(
        ("fault", "expected_message"),
        (
            pytest.param("bad-path", "disagrees with its sha256 digest", id="bad-payload-path"),
            pytest.param("extra-payload", "references disagree with staged payloads", id="extra"),
            pytest.param(
                "missing-payload", "references disagree with staged payloads", id="missing"
            ),
            pytest.param("bad-size", "metadata disagrees with staged payload", id="bad-size"),
            pytest.param("bad-digest", "metadata disagrees with staged payload", id="bad-digest"),
        ),
    )
    def should_refuse_inconsistent_sidecar_payloads_through_admission(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fault: str,
        expected_message: str,
    ) -> None:
        # Given: a synthetic capture with one planted sidecar reference or metadata mismatch.
        base = _synthetic_capture()
        doc = json.loads(base.document_bytes)
        payloads = dict(base.payloads)
        if fault == "bad-path":
            payloads["payloads/bad"] = b"forged"
        elif fault == "extra-payload":
            extra = b"unreferenced-sidecar"
            payloads[f"payloads/{hashlib.sha256(extra).hexdigest()}"] = extra
        elif fault == "missing-payload":
            payloads.pop(doc["prepared_build_roster"]["path"])
        elif fault == "bad-size":
            doc["prepared_build_roster"]["byte_count"] = "1"
        else:
            doc["prepared_build_roster"]["sha256"] = "0" * 64
        tampered = CapturedCapabilityEvidence(rfc8785.dumps(doc), payloads)
        monkeypatch.setattr(
            public_capabilities,
            "capture_public_observations",
            lambda _anchor, _route: tampered,
        )
        request = _capability_request(tmp_path)

        # When: ordinary capability admission validates sidecars before publishing.
        result = execute_ordinary_operation(
            request.canonical_json, tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: admission publishes a failure report with exit 1 and writes no sidecars.
        assert result.exit_code == 1 and result.status == "failed" and result.outputs == ()
        assert result.error is not None and expected_message in result.error.message
        assert not (tmp_path / "outputs/payloads").exists()

    def should_remove_created_empty_payloads_directory_on_rollback_and_refuse_symlink(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a valid capture aimed at (a) a pre-existing capability.json, (b) a pre-existing
        # empty payloads dir with colliding report.json, and (c) a symlinked payloads dir.
        monkeypatch.setattr(
            public_capabilities,
            "capture_public_observations",
            lambda _anchor, _route: _synthetic_capture(),
        )
        fresh = tmp_path / "fresh"
        (fresh / "outputs").mkdir(parents=True)
        occupied = fresh / "outputs/capability.json"
        occupied.write_bytes(b"caller-owned")
        request_fresh = _capability_request(fresh)

        existing = tmp_path / "existing"
        (existing / "outputs/payloads").mkdir(parents=True)
        existing_report = existing / "outputs/report.json"
        existing_report.write_bytes(b"prior-report")
        request_existing = _capability_request(existing)

        linked = tmp_path / "linked"
        (linked / "outputs").mkdir(parents=True)
        external = tmp_path / "external"
        external.mkdir()
        (linked / "outputs/payloads").symlink_to(external, target_is_directory=True)
        request_linked = _capability_request(linked)

        # When: publication hits each collision or symlink boundary.
        with pytest.raises(FileExistsError, match="already exists"):
            execute_ordinary_operation(
                request_fresh.canonical_json, fresh, fresh / "outputs/report.json"
            )
        with pytest.raises(FileExistsError, match="already exists"):
            execute_ordinary_operation(request_existing.canonical_json, existing, existing_report)
        with pytest.raises(NotADirectoryError) as symlink_error:
            execute_ordinary_operation(
                request_linked.canonical_json, linked, linked / "outputs/report.json"
            )

        # Then: newly created empty payloads/ is removed on rollback, pre-existing payloads/ stays,
        # and the symlinked payloads directory refuses with ENOTDIR without writing outside.
        assert occupied.read_bytes() == b"caller-owned"
        assert not (fresh / "outputs/payloads").exists()
        assert not (fresh / "outputs/report.json").exists()
        assert existing_report.read_bytes() == b"prior-report"
        assert (existing / "outputs/payloads").is_dir()
        assert symlink_error.value.errno == errno.ENOTDIR
        assert not tuple(external.iterdir())
