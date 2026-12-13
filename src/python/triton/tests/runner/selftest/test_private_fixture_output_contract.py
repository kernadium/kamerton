"""Test-owned raw-output retention, not an engine operation or numerical evaluator."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.report_records import serialize_report
from kamerton_canonical.runner.protocol.request_records import parse_request

from kamerton_triton.data_type import ElementDataType
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner._ordinary_errors import ForwardRequestError, unsupported
from kamerton_triton.runner.selftest import _private_fixture_comparisons, ordinary_selftest
from kamerton_triton.runner.selftest._private_fixture_comparisons import (
    graph_tolerance,
    optimizer_tolerance,
)
from kamerton_triton.runner.selftest._private_fixture_execution import (
    PrivateFixtureExecution,
    execute_private_fixtures,
)
from kamerton_triton.runner.selftest._private_fixture_inputs import PrivateFixtureInputs
from kamerton_triton.runner.selftest._private_fixture_records import (
    KnownAnswerRun,
    NumericalFixtureRun,
    TensorObservation,
)
from kamerton_triton.runner.selftest._selftest_report import create_selftest_report
from kamerton_triton.tensorpack import TensorRecord, read_tensor_pack
from tests.runner.selftest.private_fixture_test_support import (
    selected_execution,
    synthetic_selftest_execution,
)
from tests.runner.selftest.test_private_fixture_execution_contract import (
    _current_projection_inputs,
)
from tests.runner.selftest.test_private_fixture_triton import _retain_actual_outputs


class WhenTheSelectedAssetPolicyIsUnavailable:
    @pytest.mark.parametrize(
        "entry",
        [
            pytest.param("graph", id="graph-comparison"),
            pytest.param("optimizer", id="optimizer-comparison"),
            pytest.param("execution", id="fixture-execution"),
            pytest.param("report", id="report-projection"),
        ],
    )
    def should_refuse_each_projection_when_original_asset_policy_cannot_be_authenticated(
        self,
        entry: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: unit-only decoded metadata; no numerical asset answer or device work is supplied.
        inputs = Mock(spec=PrivateFixtureInputs)
        inputs.read.return_value = b"authored-unit-metadata-not-a-numerical-answer"
        reference = Mock(byte_count="1", sha256="a" * 64)
        decoded = Mock(tolerance_decision_id="TOL-001")
        monkeypatch.setattr(
            _private_fixture_comparisons, "decode_tolerance_asset", lambda *_a, **_k: decoded
        )
        monkeypatch.setattr(
            _private_fixture_comparisons,
            "decode_optimizer_tolerance_asset",
            lambda *_a, **_k: decoded,
        )

        def unavailable() -> str:
            raise unsupported("selftest.numerical_result_projection")

        monkeypatch.setattr(
            _private_fixture_comparisons, "require_current_tolerance_policy", unavailable
        )
        calls: dict[str, Callable[[], object]] = {
            "graph": lambda: graph_tolerance(inputs, reference),
            "optimizer": lambda: optimizer_tolerance(inputs, reference),
            "execution": lambda: execute_private_fixtures(inputs, (selected_execution(),)),
            "report": lambda: create_selftest_report(
                parse_request(_selftest_request()), inputs, PrivateFixtureExecution((), ())
            ),
        }

        # When: comparison, execution or reporting reaches the actual selected-policy gate.
        with pytest.raises(ForwardRequestError, match="not activated") as refusal:
            calls[entry]()
        assert (refusal.value.status, refusal.value.exit_code) == ("failed", 1)
        assert refusal.value.reached_route == "selftest.numerical_result_projection"

        # Then: graph/optimizer may read their asset, but no device work or route proof is invented.
        if entry in {"execution", "report"}:
            inputs.read.assert_not_called()
        else:
            inputs.read.assert_called_once_with(reference)


class WhenPrivateActualOutputBytesAreRetained:
    def should_preserve_supplied_actual_bytes_without_adopting_the_distinct_expected_answer(
        self, tmp_path: Path
    ) -> None:
        # Given: test-owned unequal receipts, without executing or substituting device math.
        actual = TensorRecord("value", ElementDataType.FP32, (1,), b"\x00\x00\x80\x3f")
        expected = replace(actual, payload=b"\x00" * 4)
        graph = NumericalFixtureRun(
            "graph",
            selected_execution(),
            "1" * 64,
            (),
            (),
            (TensorObservation("value", actual, expected),),
            (),
        )
        roles = (
            "parameters",
            "optimizer_state_tensorpack",
            "optimizer_state",
            "neuron_reset_ledger",
        )
        optimizer = replace(
            graph,
            fixture_id="optimizer",
            actual_state_payloads=tuple((role, f"actual-{role}".encode()) for role in roles),
            expected_state_payloads=tuple((role, f"expected-{role}".encode()) for role in roles),
        )
        common = KnownAnswerRun("common", "2" * 64, "not-invoked", b"actual", b"expected")
        result = PrivateFixtureExecution((common,), (graph, optimizer))

        # When: the test-owned retention leaf stores actual raw bytes using the existing codec.
        root = tmp_path / "actual"
        assert _retain_actual_outputs(root, result) == 6
        tensorpack = (root / "graph/observables.tpk").read_bytes()
        restored = read_tensor_pack(
            tensorpack, hashlib.sha256(tensorpack).hexdigest(), FORWARD_RESOURCE_BUDGET
        )

        # Then: actual bytes round-trip unchanged and distinct expected bytes are not adopted.
        assert restored.records == (actual,)
        assert (root / "common.actual").read_bytes() == common.actual != common.expected
        for (role, payload), (_, expected_payload) in zip(
            optimizer.actual_state_payloads, optimizer.expected_state_payloads, strict=True
        ):
            assert (root / "optimizer" / role).read_bytes() == payload != expected_payload
        assert not common.passed
        assert not graph.observations[0].exact_bytes_equal


def _selftest_request(dtype: str = "fp32") -> bytes:
    return rfc8785.dumps(
        {
            "contract_id": "kamerton:engine_protocol:1.0",
            "request_id": "synthetic-selftest-control",
            "verb": "selftest",
            "output_directory": "outputs",
            "requested_execution": asdict(selected_execution(dtype)),
            "allow_substitution": False,
            "configuration": {},
            "inputs": [],
            "expected_outputs": [],
        }
    )


class WhenCurrentReportsBindExecutedCaptures:
    @pytest.mark.parametrize("dtype", ("fp32", "bf16"), ids=("fp32-stores", "bf16-stores"))
    def should_project_every_compared_pack_without_grading_exact_numerical_bytes(
        self, dtype: str
    ) -> None:
        # Given: authenticated answers and deliberately unequal synthetic actual captures.
        inputs = _current_projection_inputs()
        execution = synthetic_selftest_execution(inputs, dtype)

        # When: the prepared adapter projects the selected route's complete selftest rows.
        report = create_selftest_report(parse_request(_selftest_request(dtype)), inputs, execution)
        wire = json.loads(serialize_report(report))
        rows = wire["provenance"]["selftest"]["results"]

        # Then: common rows pass, while all numerical phases/applies remain honest no_evidence.
        assert (report.status, report.exit_code, wire["error"]["reason_code"]) == (
            "failed",
            1,
            "selftest_failed",
        )
        assert report.inputs == report.outputs == () and report.capabilities is None
        assert len(rows) == 6 and [row["fixture_id"] for row in rows] == sorted(
            row["fixture_id"] for row in rows
        )
        common = [row for row in rows if row["comparison_kind"] == "exact_bytes"]
        numerical = [row for row in rows if row["comparison_kind"] == "numerical"]
        assert len(common) == 4 and all(row["verdict"] == "passed" for row in common)
        for row, count, outcomes in zip(numerical, (2, 16), (2, 8), strict=True):
            assert row["verdict"] == "no_evidence"
            assert len(row["expected_identity"]) == len(row["observed_identity"]) == count
            assert len(row["comparison_evidence"]["results"]) == outcomes
            assert all(
                result["status"] == "no_evidence" and result["detail_ids"]
                for result in row["comparison_evidence"]["results"]
            )
            for expected, observed in zip(
                row["expected_identity"], row["observed_identity"], strict=True
            ):
                assert (
                    set(expected)
                    == set(observed)
                    == {"name", "contract_id", "media_type", "byte_count", "sha256"}
                )
                assert expected["sha256"] != observed["sha256"]

    @pytest.mark.parametrize(
        "fault",
        (
            "missing-pack",
            "expected-pack",
            "captured-record",
            "apply-order",
            "wrong-route",
            "duplicate-common",
            "source-identity",
            "tolerance-identity",
        ),
        ids=(
            "missing-pack",
            "expected-pack",
            "captured-record",
            "apply-order",
            "wrong-route",
            "duplicate-common",
            "source-identity",
            "tolerance-identity",
        ),
    )
    def should_refuse_incomplete_or_misbound_observations_before_any_report(
        self, fault: str
    ) -> None:
        # Given: one synthetic complete control whose actual/evidence join is corrupted.
        inputs = _current_projection_inputs()
        execution = synthetic_selftest_execution(inputs)
        graph = execution.numerical[0]
        if fault == "missing-pack":
            graph = replace(graph, actual_graph_payloads=graph.actual_graph_payloads[:1])
        elif fault == "expected-pack":
            graph = replace(graph, expected_graph_payloads=graph.actual_graph_payloads)
        elif fault == "captured-record":
            graph = replace(graph, observations=graph.observations[:-1])
        elif fault == "wrong-route":
            graph = replace(graph, resolved_execution=selected_execution("bf16"))
        elif fault == "source-identity":
            graph = replace(graph, source_artifact_sha256=("0" * 64,) * 4)
        elif fault == "tolerance-identity":
            graph = replace(graph, tolerance_artifact_sha256=("0" * 64,) * 2)
        execution = replace(execution, numerical=(graph, *execution.numerical[1:]))
        if fault == "apply-order":
            execution = replace(execution, numerical=(graph, *reversed(execution.numerical[1:])))
        elif fault == "duplicate-common":
            execution = replace(execution, common=(execution.common[0],) * 4)

        # When: missing or forged capture content reaches the prepared projection.
        with pytest.raises(ValueError, match="selftest") as refusal:
            create_selftest_report(parse_request(_selftest_request()), inputs, execution)

        # Then: the content join is refused instead of becoming a selftest outcome.
        assert "selftest" in str(refusal.value)

    def should_publish_only_the_inline_report_when_the_private_execution_is_supplied(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a synthetic executor result, not a native numerical execution.
        inputs = _current_projection_inputs()
        execution = synthetic_selftest_execution(inputs)
        monkeypatch.setattr(ordinary_selftest, "execute_private_fixtures", lambda *_args: execution)

        # When: the prepared (unactivated) callable publishes through the existing transaction.
        report = ordinary_selftest.execute_ordinary_selftest(
            _selftest_request(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: no answer pack is published and unavailable numerical evidence is not success.
        assert (
            report.status == "failed"
            and report.error is not None
            and report.error.reason_code == "selftest_failed"
        )
        assert list((tmp_path / "outputs").iterdir()) == [tmp_path / "outputs/report.json"]

    @pytest.mark.parametrize(
        "fault, code",
        (("configuration", 2), ("substitution", 2), ("unsupported-route", 1)),
        ids=("invalid-configuration", "forbidden-substitution", "unimplemented-route"),
    )
    def should_refuse_invalid_selection_before_reading_fixture_inputs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, code: int
    ) -> None:
        # Given: a structurally valid request with an unsupported selftest selection.
        document = json.loads(_selftest_request())
        if fault == "configuration":
            document["configuration"] = {"not_empty": True}
        elif fault == "substitution":
            document["allow_substitution"] = True
        else:
            document["requested_execution"]["materialization_permission"] = "allow"
        reached = []
        monkeypatch.setattr(
            ordinary_selftest, "PrivateFixtureInputs", lambda *_args: reached.append("unexpected")
        )

        # When: the prepared callable validates without consuming any fixture or device math.
        report = ordinary_selftest.execute_ordinary_selftest(
            rfc8785.dumps(document), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: a truthful request/route failure is committed without execution evidence.
        assert report.exit_code == code and report.error is not None
        assert (
            not reached and json.loads(serialize_report(report))["provenance"]["selftest"] is None
        )
        if fault == "unsupported-route":
            assert report.error.reason_code == "operation_not_implemented"
            assert report.error.reached_route == "selftest.execution"

    def should_publish_a_format_failure_when_the_retained_inventory_cannot_be_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a missing retained input owner, with no simulated device operation.
        def missing(_root: Path) -> PrivateFixtureInputs:
            raise OSError("synthetic missing retained inventory")

        monkeypatch.setattr(ordinary_selftest, "PrivateFixtureInputs", missing)

        # When: existing error/report publication receives that input failure.
        report = ordinary_selftest.execute_ordinary_selftest(
            _selftest_request(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: exit4 is retained without claiming a failed numerical comparison or outputs.
        assert (report.status, report.exit_code) == ("io_or_format_error", 4)
        assert (
            report.outputs == ()
            and json.loads(serialize_report(report))["provenance"]["selftest"] is None
        )
