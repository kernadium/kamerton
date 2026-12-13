"""Negative controls for each ordinary native-cache producer and consumer admission join."""

import json
from pathlib import Path

import pytest

from kamerton_triton._internal import forward_runtime
from tests.runner.ordinary.cache.ordinary_cache_test_support import (
    assert_cache_refused,
    cache_consumer_document,
    forbid_cache_device,
    rewrite_cache_report,
)


@pytest.mark.parametrize(
    "verb", ("backward-from-cache", "dump-activations"), ids=("backward", "dump")
)
class WhenCacheAuthenticatesTheOriginalReport:
    @pytest.mark.parametrize(
        ("mutation", "exit_code"),
        [
            pytest.param((("status",), "failed"), 4, id="status"),
            pytest.param((("exit_code",), 3), 4, id="exit"),
            pytest.param(
                (
                    ("error",),
                    {"reason_code": "non_finite", "message": "bad"},
                ),
                4,
                id="error",
            ),
            pytest.param(
                (
                    ("refusal",),
                    {
                        "reason_code": "unsupported",
                        "explanation": "bad",
                        "capability_predicate_id": "route",
                        "predicate_value": False,
                    },
                ),
                4,
                id="refusal",
            ),
            pytest.param((("capabilities",), {}), 4, id="capability"),
            pytest.param((("provenance", "train_steps"), [{}]), 4, id="train-provenance"),
            pytest.param((("provenance", "selftest"), {}), 2, id="selftest-provenance"),
            pytest.param((("provenance", "update_evidence"), {}), 4, id="update-provenance"),
            pytest.param(
                (("provenance", "source_state_configuration_sha256"), "a" * 64),
                2,
                id="state-provenance",
            ),
            pytest.param((("inputs", 0, "name"), "wrong-role"), 4, id="input-role"),
            pytest.param((("outputs", 0, "name"), "wrong-role"), 4, id="output-role"),
            pytest.param((("inputs", 0, "contract_id"), "wrong-format"), 2, id="artifact-format"),
            pytest.param((("request_id",), ""), 4, id="request-id"),
            pytest.param((("request_sha256",), "invalid"), 4, id="request-hash"),
            pytest.param((("contract_id",), "unknown"), 4, id="contract"),
            pytest.param((("inputs", 0, "sha256"), "invalid"), 4, id="artifact-hash"),
            pytest.param((("inputs", 0, "byte_count"), "01"), 4, id="artifact-count"),
            pytest.param((("inputs", 0, "byte_count"), True), 4, id="artifact-count-type"),
            pytest.param((("inputs", 0, "path"), ""), 4, id="artifact-path"),
            pytest.param((("provenance",), {}), 4, id="provenance-fields"),
            pytest.param((("provenance", "snapshots"), []), 4, id="missing-snapshot"),
            pytest.param(
                (("provenance", "snapshots", 0, "parameter_generation_id"), "invalid"),
                4,
                id="malformed-generation-digest",
            ),
            pytest.param(
                (("provenance", "snapshots", 0, "producer_identity"), {}), 2, id="other-build"
            ),
            pytest.param((("resolved_execution", "engine_id"), "other"), 2, id="other-engine"),
            pytest.param((("requested_execution", "storage_dtype"), "bf16"), 2, id="other-storage"),
        ],
    )
    def should_refuse_each_report_defect_before_device_work(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        verb: str,
        mutation: tuple[tuple[str | int, ...], object],
        exit_code: int,
    ) -> None:
        # Given: an original forward report with exactly one self-consistently rehashed defect.
        request = cache_consumer_document(tmp_path, monkeypatch, verb=verb)
        path, value = mutation
        report = json.loads((tmp_path / "outputs/report.json").read_bytes())
        selected = report
        for key in path[:-1]:
            selected = selected[key]
        selected[path[-1]] = value
        rewrite_cache_report(tmp_path, request, report)
        monkeypatch.setattr(forward_runtime, "create_device_anchor", forbid_cache_device)
        # When: the consumer authenticates original authority.
        # Then: the exact error class leaves only its failure report.
        assert_cache_refused(tmp_path, request, exit_code)

    @pytest.mark.parametrize(
        "role", ("inputs", "outputs"), ids=("duplicate-input", "duplicate-output")
    )
    def should_refuse_repeated_roles_before_constructing_role_maps(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        verb: str,
        role: str,
    ) -> None:
        # Given: authenticated report bytes contain two entries with exactly the same role.
        request = cache_consumer_document(tmp_path, monkeypatch, verb=verb)
        report = json.loads((tmp_path / "outputs/report.json").read_bytes())
        report[role].append(report[role][0])
        rewrite_cache_report(tmp_path, request, report)
        monkeypatch.setattr(forward_runtime, "create_device_anchor", forbid_cache_device)
        # When: persisted artifact identities are validated before projection into a dictionary.
        # Then: duplicate entries are malformed evidence, never last-writer-wins authority.
        assert_cache_refused(tmp_path, request, 4)


class WhenCacheJoinsCurrentParametersAndConfiguration:
    @pytest.mark.parametrize(
        "mutation",
        ("configuration", "parameters", "fingerprint", "cache-output"),
        ids=("configuration", "parameters", "fingerprint", "cache-output"),
    )
    def should_refuse_a_failed_content_join_before_device_work(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
    ) -> None:
        # Given: valid retained bytes but a different same-shaped request or producer identity.
        request = cache_consumer_document(tmp_path, monkeypatch)
        report = json.loads((tmp_path / "outputs/report.json").read_bytes())
        if mutation == "configuration":
            request["configuration"]["model_configuration"]["rms_epsilon"] = 0.0002
        elif mutation == "parameters":
            next(item for item in request["inputs"] if item["name"] == "parameters")["sha256"] = (
                "a" * 64
            )
        elif mutation == "fingerprint":
            report["provenance"]["snapshots"][0]["parameter_fingerprint_sha256"] = "a" * 64
        else:
            next(item for item in report["outputs"] if item["name"] == "activation_cache")[
                "sha256"
            ] = "a" * 64
        rewrite_cache_report(tmp_path, request, report)
        monkeypatch.setattr(forward_runtime, "create_device_anchor", forbid_cache_device)
        # When: all request, report and parameter snapshot joins are checked.
        # Then: no failing join becomes device or generation authority.
        assert_cache_refused(tmp_path, request, 2)
