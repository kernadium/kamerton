"""Producer evidence failures keep exact exit classes across ordinary consumers."""

import json
import struct
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.report_records import (
    ProtocolError,
    deserialize_report,
    serialize_report,
)

from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.graph import ordinary_forward
from kamerton_triton.runner.training import ordinary_apply_optimizer, ordinary_train_step
from kamerton_triton.tensorpack import encode, read_tensor_pack
from tests.runner.ordinary.apply.ordinary_apply_test_support import (
    apply_document,
    producer_document,
    replace_payload,
    replace_producer,
)
from tests.runner.ordinary.continuation.ordinary_continuation_test_support import (
    continuation_document,
    graph_document,
)
from tests.runner.ordinary.continuation.test_ordinary_continuation_refusals import _producer


def _forbid(*_args: object, **_kwargs: object) -> None:
    pytest.fail("invalid producer evidence reached native execution")


def _consumer_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, consumer: str
) -> tuple[Any, Any, Callable[..., Any]]:
    """Return the persisted document, its producer reference and the consumer under test."""

    if consumer == "apply":
        document = apply_document(tmp_path, monkeypatch)
        reference = next(
            item for item in document["inputs"] if item["name"] == "gradient_snapshot_report"
        )
        return document, reference, ordinary_apply_optimizer.execute_ordinary_apply_optimizer
    current, _ = continuation_document(tmp_path, monkeypatch)
    document = graph_document(current, verb="forward")
    reference = next(
        item for item in document["inputs"] if item["name"] == "parameter_state_report"
    )
    return document, reference, ordinary_forward.execute_ordinary_forward


class WhenPersistedProvenanceHasAClosedSchema:
    @pytest.mark.parametrize("consumer", ("apply", "parameter"), ids=("gradient", "parameter"))
    @pytest.mark.parametrize(
        "case",
        (("inputs", "missing"), ("inputs", "extra"), ("outputs", "missing"), ("outputs", "extra")),
        ids=("missing-input", "extra-input", "missing-output", "extra-output"),
    )
    def should_require_exact_producer_artifact_role_sets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, consumer: str, case: tuple[str, str]
    ) -> None:
        # Given: a successful producer has one missing or extra persisted role.
        document, reference, execute = _consumer_case(tmp_path, monkeypatch, consumer)
        producer = json.loads((tmp_path / reference["path"]).read_bytes())
        side, mutation = case
        if mutation == "missing":
            producer[side].pop()
        else:
            producer[side].append(dict(producer[side][0], name="unknown"))
        replace_payload(tmp_path, reference, rfc8785.dumps(producer))
        monkeypatch.setattr(ordinary_apply_optimizer, "execute_apply", _forbid)
        monkeypatch.setattr(ordinary_forward, "_execute_native", _forbid)
        output = tmp_path / document["output_directory"]
        # When: a closed persisted role set is admitted before artifact joins.
        result = execute(json.dumps(document).encode(), tmp_path, output / "report.json")
        # Then: missing and extra roles have one format classification, never ignored evidence.
        assert result.exit_code == 4 and result.outputs == (), result.error
        assert result.error is not None
        assert result.error.message == (
            "gradient producer artifact roles differ from its route"
            if consumer == "apply"
            else "producer artifact roles do not match its verb and steps"
        )
        assert list(output.iterdir()) == [output / "report.json"]

    @pytest.mark.parametrize("consumer", ("apply", "parameter"), ids=("gradient", "parameter"))
    @pytest.mark.parametrize(
        "case",
        (
            (("snapshots",), {}, "producer snapshots must be an array"),
            (("snapshots", 0), None, "producer object fields are incomplete or unknown"),
            (("snapshots", 0, "unknown"), None, "producer object fields are incomplete or unknown"),
            (
                ("snapshots", 0, "parameter_generation_id"),
                1,
                "producer snapshot digest is malformed",
            ),
            (
                ("snapshots", 0, "input_artifact_identities"),
                None,
                "producer snapshot container type differs",
            ),
            (
                ("snapshots", 0, "target_artifact_identity"),
                [],
                "producer snapshot container type differs",
            ),
            (
                ("snapshots", 0, "snapshot_identity", "phase"),
                1,
                "producer snapshot identity fields must be strings",
            ),
            (
                ("snapshots", 0, "execution_identities", "requested_execution", "engine_id"),
                1,
                "producer snapshot execution fields must be strings",
            ),
            (
                ("update_evidence", "after", "unknown"),
                None,
                "producer object fields are incomplete or unknown",
            ),
            (("update_evidence", "before"), [], "producer object fields are incomplete or unknown"),
            (
                ("update_evidence", "after", "parameters", "byte_count"),
                1,
                "producer artifact identity fields must be strings",
            ),
            (("train_steps",), {}, "producer inline steps must be an array"),
        ),
        ids=(
            "snapshot-array",
            "snapshot-object",
            "snapshot-unknown",
            "snapshot-digest-type",
            "source-array",
            "target-type",
            "snapshot-role-type",
            "snapshot-execution-type",
            "update-unknown",
            "update-object",
            "state-count-type",
            "steps-array",
        ),
    )
    def should_reject_closed_provenance_type_and_field_defects_before_semantic_joins(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        consumer: str,
        case: tuple[tuple[str | int, ...], object, str],
    ) -> None:
        # Given: authentic producer bytes with exactly one closed-schema defect.
        document, reference, execute = _consumer_case(tmp_path, monkeypatch, consumer)
        producer = json.loads((tmp_path / reference["path"]).read_bytes())
        path, value, message = case
        selected: Any = producer["provenance"]
        for key in path[:-1]:
            selected = selected[key]
        selected[path[-1]] = value
        replace_payload(tmp_path, reference, rfc8785.dumps(producer))
        monkeypatch.setattr(ordinary_apply_optimizer, "execute_apply", _forbid)
        monkeypatch.setattr(ordinary_forward, "_execute_native", _forbid)
        output = tmp_path / document["output_directory"]
        # When: a persisted structural defect reaches either consumer.
        result = execute(json.dumps(document).encode(), tmp_path, output / "report.json")
        # Then: the exact format class and own message precede all native computation.
        assert result.exit_code == 4, result.error
        assert result.error is not None and result.error.message == message
        assert result.outputs == ()
        assert list(output.iterdir()) == [output / "report.json"]

    @pytest.mark.parametrize(
        "field,value", (("sha256", "invalid"), ("byte_count", "00")), ids=("digest", "count")
    )
    def should_reject_malformed_gradient_source_content_identity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: str
    ) -> None:
        # Given: one malformed source identity inside otherwise authentic gradient authority.
        document = apply_document(tmp_path, monkeypatch)
        producer = producer_document(tmp_path, document)
        producer["provenance"]["snapshots"][0]["input_artifact_identities"][0][field] = value
        replace_producer(tmp_path, document, producer)
        monkeypatch.setattr(ordinary_apply_optimizer, "execute_apply", _forbid)
        # When: the source identity is decoded before semantic content joins.
        result = ordinary_apply_optimizer.execute_ordinary_apply_optimizer(
            json.dumps(document).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        # Then: malformed digest/count evidence is uniformly format failure.
        assert result.exit_code == 4 and result.outputs == (), result.error
        assert result.error is not None
        assert result.error.message == "gradient source digest/count is malformed"


class WhenProducerEvidenceIsMalformed:
    @pytest.mark.parametrize(
        "consumer", ("apply", "parameter"), ids=("gradient-reader", "parameter-reader")
    )
    @pytest.mark.parametrize(
        "mutation",
        ("status", "exit", "error", "refusal", "capabilities", "digest", "source-digest"),
        ids=(
            "status",
            "exit",
            "error",
            "refusal",
            "capabilities",
            "generation-digest",
            "source-digest",
        ),
    )
    def should_classify_persisted_report_defects_as_format_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, consumer: str, mutation: str
    ) -> None:
        # Given: real producer authority with one rehashed malformed or non-success field.
        if consumer == "apply":
            document = apply_document(tmp_path, monkeypatch)
            producer = producer_document(tmp_path, document)
            reference = next(
                item for item in document["inputs"] if item["name"] == "gradient_snapshot_report"
            )
            execute = ordinary_apply_optimizer.execute_ordinary_apply_optimizer
        else:
            current, _ = continuation_document(tmp_path, monkeypatch)
            document = graph_document(current, verb="forward")
            reference, producer = _producer(tmp_path, document)
            execute = ordinary_forward.execute_ordinary_forward
        if mutation == "status":
            producer["status"] = "failed"
        elif mutation == "exit":
            producer["exit_code"] = 1
        elif mutation == "error":
            producer = json.loads(
                serialize_report(
                    replace(
                        deserialize_report(rfc8785.dumps(producer)),
                        error=ProtocolError(reason_code="failed", message="producer failed"),
                    )
                )
            )
        elif mutation == "refusal":
            producer["refusal"] = {
                "reason_code": "unsupported",
                "explanation": "unavailable",
                "capability_predicate_id": "route",
                "predicate_value": False,
            }
        elif mutation == "capabilities":
            producer["capabilities"] = {}
        elif mutation == "source-digest":
            producer["provenance"]["source_state_configuration_sha256"] = "invalid"
        elif consumer == "apply":
            producer["provenance"]["snapshots"][0]["parameter_generation_id"] = "invalid"
        else:
            producer["provenance"]["update_evidence"]["after"]["parameter_generation_id"] = (
                "invalid"
            )
        replace_payload(tmp_path, reference, rfc8785.dumps(producer))
        monkeypatch.setattr(ordinary_apply_optimizer, "execute_apply", _forbid)
        monkeypatch.setattr(ordinary_forward, "_execute_native", _forbid)
        output = tmp_path / document["output_directory"]
        # When: the consumer authenticates persisted report evidence.
        report = execute(json.dumps(document).encode(), tmp_path, output / "report.json")
        # Then: precisely exit four and report-only publication occur.
        assert report.exit_code == 4, report.error
        if mutation in ("error", "status", "exit", "refusal", "capabilities"):
            assert report.error is not None
            assert report.error.message == (
                "gradient authority requires a successful producer"
                if consumer == "apply"
                else "parameter_state_report must be a successful producer"
            )
        assert report.outputs == ()
        assert list(output.iterdir()) == [output / "report.json"]

    @pytest.mark.parametrize("verb", ("forward", "backward"), ids=("forward", "backward"))
    @pytest.mark.parametrize(
        "producer_kind",
        ("absent", "update", "reset-missing", "reset-held"),
        ids=("event-without-report", "event-with-update", "reset-without-event", "held-reset"),
    )
    def should_enforce_reset_event_and_producer_roles_before_graph_execution(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verb: str, producer_kind: str
    ) -> None:
        # Given: actual later authority paired with an incompatible event/producer combination.
        current, _ = continuation_document(tmp_path, monkeypatch)
        document = graph_document(current, verb=verb, authority=producer_kind != "absent")
        if producer_kind.startswith("reset"):
            reference, producer = _producer(tmp_path, document)
            producer["verb"] = "reset-neurons"
            replace_payload(tmp_path, reference, rfc8785.dumps(producer))
        if producer_kind != "reset-missing":
            reference = dict(
                current["inputs"][-1],
                name="last_reset_event",
                path="reset.json",
                contract_id="kamerton:engine_protocol:1.0",
                media_type="application/json",
            )
            replace_payload(tmp_path, reference, b"{}")
            document["inputs"].append(reference)
        monkeypatch.setattr(ordinary_forward, "_execute_native", _forbid)
        monkeypatch.setattr(ordinary_forward, "_execute_native_backward", _forbid)
        execute = (
            ordinary_forward.execute_ordinary_forward
            if verb == "forward"
            else ordinary_forward.execute_ordinary_backward
        )
        # When: the consumer checks role admission and producer class.
        report = execute(json.dumps(document).encode(), tmp_path, tmp_path / "graph/report.json")
        # Then: incompatible presence and an update report relabeled as reset both refuse.
        assert report.exit_code == 2, report.error
        assert report.outputs == ()
        assert report.error is not None
        if producer_kind == "reset-held":
            assert report.error.reached_route is None
            assert (
                report.error.message
                == "reset producer cannot carry update, snapshot, train or selftest evidence"
            )
        assert list((tmp_path / "graph").iterdir()) == [tmp_path / "graph/report.json"]

    def should_refuse_backward_producer_with_optimizer_update_evidence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a structurally valid backward report improperly claiming optimizer evidence.
        document = apply_document(tmp_path, monkeypatch)
        producer = producer_document(tmp_path, document)
        producer["verb"] = "backward"
        producer["inputs"] = [
            item for item in producer["inputs"] if item["name"] in ("parameters", "input", "target")
        ]
        producer["outputs"] = [
            item
            for item in producer["outputs"]
            if item["name"] in ("backward_output", "gradient_snapshot")
        ]
        replace_producer(tmp_path, document, producer)
        monkeypatch.setattr(ordinary_apply_optimizer, "execute_apply", _forbid)
        # When: backward-specific provenance admission runs.
        report = ordinary_apply_optimizer.execute_ordinary_apply_optimizer(
            json.dumps(document).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        # Then: the optimizer-evidence mismatch is exactly exit two.
        assert report.exit_code == 2 and report.outputs == (), report.error
        assert report.error is not None
        assert report.error.message == "backward gradient producer cannot carry optimizer evidence"

    def should_refuse_later_parameter_report_paired_with_zero_count_state(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a real later report whose output byte identity joins a rehashed zero-count state.
        document, _ = continuation_document(tmp_path, monkeypatch)
        references = {item["name"]: item for item in document["inputs"]}
        state = references["optimizer_state_tensorpack"]
        records = list(
            read_tensor_pack(
                (tmp_path / state["path"]).read_bytes(), state["sha256"], FORWARD_RESOURCE_BUDGET
            ).records
        )
        records = [
            replace(item, payload=struct.pack("<Q", 0))
            if item.name == "optimizer_state.update_count"
            else item
            for item in records
        ]
        replace_payload(tmp_path, state, encode(records, FORWARD_RESOURCE_BUDGET))
        descriptor = references["optimizer_state"]
        value = json.loads((tmp_path / descriptor["path"]).read_bytes())
        value["state_tensorpack"] = {key: state[key] for key in ("byte_count", "sha256")}
        replace_payload(tmp_path, descriptor, rfc8785.dumps(value))
        reference, producer = _producer(tmp_path, document)
        for role in ("optimizer_state_tensorpack", "optimizer_state"):
            for item in producer["outputs"]:
                if item["name"] == "next_" + role:
                    item.update({key: references[role][key] for key in ("byte_count", "sha256")})
            producer["provenance"]["update_evidence"]["after"][role].update(
                {key: references[role][key] for key in ("byte_count", "sha256")}
            )
        replace_payload(tmp_path, reference, rfc8785.dumps(producer))
        monkeypatch.setattr(ordinary_train_step, "execute_native_training", _forbid)
        # When: output joins pass but persisted state count disagrees with producer count.
        report = ordinary_train_step.execute_ordinary_train_step(
            json.dumps(document).encode(), tmp_path, tmp_path / "continued/report.json"
        )
        # Then: count-zero cannot masquerade as an authenticated later transaction.
        assert report.exit_code == 2 and report.outputs == (), report.error
        assert report.error is not None
        assert (
            report.error.message
            == "producer counter or initialization lineage differs from current state"
        )
