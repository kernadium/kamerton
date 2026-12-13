"""Host fail-closed contract tests for shared optimizer selftest execution orchestration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, cast
from unittest.mock import patch

import pytest
import rfc8785
from kamerton_canonical.configuration import ConfigurationRecord
from kamerton_canonical.diagnostics.elementary_envelope import ElementaryEnvelopeCatalog
from kamerton_canonical.optimizer.state_persistence.state_artifact import PayloadIdentity
from kamerton_canonical.runner.protocol.artifact_identity import CaseManifest
from kamerton_python_shared.optimizer.checkpoint.records import OptimizerStateArtifactPayloads
from kamerton_python_shared.selftest import optimizer_execution
from kamerton_python_shared.selftest.optimizer_comparison import JudgedOptimizerCapture
from kamerton_python_shared.selftest.optimizer_execution import (
    NativeOptimizerStep,
    OptimizerSelftestJudging,
    OptimizerSelftestOperations,
    assemble_optimizer_step_capture,
    execute_optimizer_selftest,
    expected_optimizer_parameter_identity,
)
from kamerton_python_shared.selftest.results import tensorpack_identity

from tests.runner.selftest.private_fixture_test_support import selected_execution


@dataclass(frozen=True, slots=True)
class _FakeState:
    payloads: OptimizerStateArtifactPayloads
    descriptor_identity: PayloadIdentity


@dataclass(frozen=True, slots=True)
class _FakeCapture:
    parameters: bytes
    parameter_identity: str
    state: _FakeState


@dataclass(frozen=True, slots=True)
class _FakeArtifact:
    role: str
    byte_count: str
    sha256: str


@dataclass(frozen=True, slots=True)
class _FakeManifest:
    artifacts: tuple[_FakeArtifact, ...]


class _FakeRetainedFixtures:
    def __init__(self, payloads: dict[str, bytes]) -> None:
        self._payloads = payloads
        manifest = _FakeManifest(
            tuple(
                _FakeArtifact(
                    role=role,
                    byte_count=str(len(payload)),
                    sha256=hashlib.sha256(payload).hexdigest(),
                )
                for role, payload in payloads.items()
            )
        )
        self._manifest = cast(CaseManifest, manifest)

    def require_declaration(
        self, declaration: dict[str, Any], execution: object, fixture_id: str
    ) -> None:
        assert declaration["fixture_id"] == fixture_id and execution is not None

    def case(self, roster_id: str, compute_dtype: str) -> CaseManifest:
        assert roster_id in ("2a", "3") and compute_dtype in ("fp32", "bf16")
        return self._manifest

    def case_artifact(self, case: CaseManifest, role: str) -> bytes:
        assert case is self._manifest
        return self._payloads[role]

    def checking_scope(
        self, case: CaseManifest, prefix: str, *, flushes_subnormals: bool = False
    ) -> dict[str, object]:
        assert case is self._manifest
        return {"prefix": prefix, "flushes_subnormals": flushes_subnormals}


def _step_declaration(payloads: dict[str, bytes], ordinal: int) -> dict[str, Any]:
    prefix = f"apply{ordinal:02d}"
    param_id = {
        key: val
        for key, val in tensorpack_identity(
            f"{prefix}_parameters", payloads[f"{prefix}_next_parameters"]
        ).items()
        if key != "name"
    }
    state_id = {
        key: val
        for key, val in tensorpack_identity(
            f"{prefix}_state", payloads[f"{prefix}_next_optimizer_state_tensorpack"]
        ).items()
        if key != "name"
    }
    tol_sha = hashlib.sha256(payloads[f"{prefix}_optimizer_tolerance"]).hexdigest()
    return {
        "apply_index": str(ordinal),
        "groups": [
            {
                "group": "master_parameters",
                "comparisons": [
                    {
                        "comparison_id": f"{prefix}.params",
                        "expected_pack_identity": param_id,
                        "tolerance_asset_identity": {"sha256": tol_sha},
                    }
                ],
            },
            {
                "group": "optimizer_state",
                "comparisons": [
                    {
                        "comparison_id": f"{prefix}.state",
                        "expected_pack_identity": state_id,
                        "tolerance_asset_identity": {"sha256": tol_sha},
                    }
                ],
            },
        ],
    }


def _optimizer_fixture_setup() -> tuple[
    _FakeRetainedFixtures, dict[str, Any], OptimizerSelftestOperations[_FakeRetainedFixtures]
]:
    payloads: dict[str, bytes] = {}
    for ordinal in range(1, 5):
        prefix = f"apply{ordinal:02d}"
        payloads[f"{prefix}_next_parameters"] = f"params-{ordinal}".encode()
        payloads[f"{prefix}_next_optimizer_state"] = f"desc-{ordinal}".encode()
        payloads[f"{prefix}_next_optimizer_state_tensorpack"] = f"state-{ordinal}".encode()
        payloads[f"{prefix}_next_neuron_reset_ledger"] = f"ledger-{ordinal}".encode()
        payloads[f"{prefix}_optimizer_tolerance"] = f"tol-{ordinal}".encode()
    fixtures = _FakeRetainedFixtures(payloads)
    declaration: dict[str, Any] = {
        "fixture_id": "optimizer_apply_kat",
        "comparison": {
            "admitted_route": "python_triton.gpu_triton.project_owned_triton",
            "variants": [
                {
                    "optimizer_variant": name,
                    "steps": [_step_declaration(payloads, idx) for idx in range(1, 5)],
                }
                for name in ("adamw32", "hybrid_blockwise_adamw8bit")
            ],
        },
    }
    dummy_cfg = cast(ConfigurationRecord, object())
    dummy_capture = cast(JudgedOptimizerCapture, object())
    operations: OptimizerSelftestOperations[_FakeRetainedFixtures] = OptimizerSelftestOperations(
        capture=lambda _fx, _rid, ordinal: NativeOptimizerStep(
            dummy_cfg,
            dummy_capture,
            payloads[f"apply{ordinal:02d}_next_parameters"],
            payloads[f"apply{ordinal:02d}_next_optimizer_state_tensorpack"],
        ),
        authenticate_expected=lambda _cfg, _p, _s, _i: dummy_capture,
    )
    return fixtures, declaration, operations


class WhenSharedOptimizerSelftestExecutes:
    def should_assemble_capture_and_authenticate_expected_identity_when_invoked(self) -> None:
        # Given: captured parameter/state payloads and a canonical descriptor stub.
        state_payloads = OptimizerStateArtifactPayloads(
            descriptor_bytes=b'{"parameter_generation_id":"gen-01"}',
            state_tensorpack_bytes=b"state-bytes",
            neuron_reset_generation_ledger_bytes=b"ledger-bytes",
        )
        desc_id = PayloadIdentity(
            byte_count=len(state_payloads.descriptor_bytes),
            sha256=hashlib.sha256(state_payloads.descriptor_bytes).hexdigest(),
        )
        fake_capture = _FakeCapture(
            parameters=b"param-bytes",
            parameter_identity="gen-01",
            state=_FakeState(state_payloads, desc_id),
        )
        dummy_cfg = cast(ConfigurationRecord, object())
        dummy_judged = cast(JudgedOptimizerCapture, object())
        # When: assembling native step capture and resolving expected optimizer parameter identity.
        assembled = assemble_optimizer_step_capture(
            dummy_cfg,
            fake_capture,
            lambda _cfg, _params, _pid, _sp, _did: dummy_judged,
        )
        with patch.object(
            optimizer_execution,
            "decode_optimizer_state_artifact",
            return_value=type("Desc", (), {"parameter_generation_id": "gen-01"})(),
        ):
            expected_id = expected_optimizer_parameter_identity(
                dummy_cfg,
                b"param-bytes",
                state_payloads,
                desc_id,
                lambda _cfg, raw, gen: f"{gen}:{len(raw)}",
            )
        # Then: assembled capture retains exact bytes and decoded generation binds expected id.
        assert assembled.candidate is dummy_judged and assembled.parameters == b"param-bytes"
        assert assembled.state_tensorpack == b"state-bytes" and expected_id == "gen-01:11"

    def should_execute_optimizer_selftest_for_pass_and_no_evidence_when_judged(self) -> None:
        # Given: complete two-variant, four-apply optimizer declarations and injected judge seams.
        fixtures, declaration, operations = _optimizer_fixture_setup()
        judging = OptimizerSelftestJudging((), cast(ElementaryEnvelopeCatalog, object()))
        execution = selected_execution()
        fake_asset = type("Asset", (), {"route_envelope_requirements": ()})()

        def _passing_judge(**kwargs: object) -> bytes:
            scope = cast(dict[str, str], kwargs["scope"])
            prefix = scope["prefix"]
            return rfc8785.dumps(
                {
                    "status": "pass",
                    "comparisons": [
                        {"comparison_id": f"{prefix}.params"},
                        {"comparison_id": f"{prefix}.state"},
                    ],
                }
            )

        # When: executing passing and no_evidence optimizer selftest verdicts.
        with (
            patch.object(optimizer_execution, "require_selftest_route_bindings"),
            patch.object(optimizer_execution, "optimizer_requirement_ids", return_value=()),
            patch.object(
                optimizer_execution, "decode_optimizer_tolerance_asset", return_value=fake_asset
            ),
            patch.object(
                optimizer_execution, "judge_optimizer_capture", side_effect=_passing_judge
            ),
        ):
            passed = execute_optimizer_selftest(
                cast(Any, fixtures), execution, declaration, judging, operations
            )
        with (
            patch.object(optimizer_execution, "require_selftest_route_bindings"),
            patch.object(optimizer_execution, "optimizer_requirement_ids", return_value=()),
            patch.object(
                optimizer_execution, "decode_optimizer_tolerance_asset", return_value=fake_asset
            ),
            patch.object(
                optimizer_execution,
                "judge_optimizer_capture",
                return_value=rfc8785.dumps({"status": "no_evidence", "comparisons": []}),
            ),
        ):
            no_ev = execute_optimizer_selftest(
                cast(Any, fixtures), execution, declaration, judging, operations
            )
        # Then: pass and no_evidence project complete rows with expected identity records.
        assert passed["verdict"] == "pass" and len(passed["expected_identity"]) == 16
        assert no_ev["verdict"] == "no_evidence"

    def should_refuse_tampered_declarations_and_incomplete_verdicts_when_judged(self) -> None:
        # Given: tampered optimizer variant order, step count, digest, and omitted judge groups.
        fixtures, declaration, operations = _optimizer_fixture_setup()
        judging = OptimizerSelftestJudging((), cast(ElementaryEnvelopeCatalog, object()))
        execution = selected_execution()
        fake_asset = type("Asset", (), {"route_envelope_requirements": ()})()
        bad_variants = json.loads(json.dumps(declaration))
        bad_variants["comparison"]["variants"].reverse()
        bad_steps = json.loads(json.dumps(declaration))
        bad_steps["comparison"]["variants"][0]["steps"].pop()
        bad_digest = json.loads(json.dumps(declaration))
        bad_digest["comparison"]["variants"][0]["steps"][0]["groups"][0]["comparisons"][0][
            "tolerance_asset_identity"
        ]["sha256"] = "0" * 64
        # When: executing each tampered declaration and an incomplete passing judge verdict.
        # Then: every tampered declaration or omitted comparison group fails closed.
        with (
            patch.object(optimizer_execution, "require_selftest_route_bindings"),
            patch.object(optimizer_execution, "optimizer_requirement_ids", return_value=()),
            patch.object(
                optimizer_execution, "decode_optimizer_tolerance_asset", return_value=fake_asset
            ),
            patch.object(
                optimizer_execution,
                "judge_optimizer_capture",
                return_value=rfc8785.dumps({"status": "pass", "comparisons": []}),
            ),
        ):
            for doc, pattern in (
                (bad_variants, "both retained variants"),
                (bad_steps, "four retained applies"),
                (bad_digest, "retained expected/asset bytes"),
                (declaration, "omits a declared numerical group/role"),
            ):
                with pytest.raises(ValueError, match=pattern):
                    execute_optimizer_selftest(
                        cast(Any, fixtures), execution, doc, judging, operations
                    )
