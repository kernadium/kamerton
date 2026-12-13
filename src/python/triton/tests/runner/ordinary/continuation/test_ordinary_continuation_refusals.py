"""Current producer authority never falls back to a graph-only or unrelated state generation."""

import json
from pathlib import Path
from typing import Any

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.report_records import serialize_report

from kamerton_triton.runner.graph import ordinary_forward
from kamerton_triton.runner.training import ordinary_train_step
from kamerton_triton.runner.training.ordinary_apply_optimizer import (
    execute_ordinary_apply_optimizer,
)
from tests.runner.ordinary.apply.ordinary_apply_test_support import replace_payload
from tests.runner.ordinary.continuation.ordinary_continuation_test_support import (
    apply_from_backward,
    continuation_document,
    graph_document,
)


def _forbid(*_args: object, **_kwargs: object) -> object:
    pytest.fail("invalid continuation reached native execution")


def _producer(directory: Path, document: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    reference = next(
        item for item in document["inputs"] if item["name"] == "parameter_state_report"
    )
    return reference, json.loads((directory / reference["path"]).read_bytes())


class WhenGraphAdoptsAProducerGeneration:
    @pytest.mark.parametrize("verb", ["forward", "backward"], ids=("forward", "backward"))
    @pytest.mark.parametrize(
        "mutation",
        [
            "status",
            "exit_code",
            "verb",
            "generation",
            "count",
            "unknown",
            "output",
            "fingerprint",
            "reset",
            "noncanonical",
        ],
        ids=(
            "status",
            "exit-code",
            "verb",
            "generation",
            "count",
            "unknown",
            "output",
            "fingerprint",
            "reset",
            "noncanonical",
        ),
    )
    def should_refuse_invalid_authority_without_graph_only_fallback(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        verb: str,
        mutation: str,
    ) -> None:
        # Given: a real update report with one rehashed authority defect
        document, _ = continuation_document(tmp_path, monkeypatch)
        graph = graph_document(document, verb=verb)
        reference, report = _producer(tmp_path, graph)
        update = report["provenance"]["update_evidence"]
        if mutation in ("status", "exit_code", "verb", "reset"):
            key = "verb" if mutation == "reset" else mutation
            report[key] = {
                "status": "failed",
                "exit_code": 1,
                "verb": "forward",
                "reset": "reset-neurons",
            }[mutation]
        elif mutation == "generation":
            update["after"]["parameter_generation_id"] = update["before"]["parameter_generation_id"]
        elif mutation == "count":
            update["after"]["update_count"] = "00"
        elif mutation == "unknown":
            update["after"]["unknown"] = None
        elif mutation == "output":
            next(item for item in report["outputs"] if item["name"] == "next_parameters")[
                "sha256"
            ] = "00" * 32
            update["after"]["parameters"]["sha256"] = "00" * 32
        elif mutation == "fingerprint":
            report["provenance"]["snapshots"].append(
                {
                    "parameter_generation_id": update["after"]["parameter_generation_id"],
                    "parameter_fingerprint_sha256": "00" * 32,
                }
            )
        payload = rfc8785.dumps(report) + (b" " if mutation == "noncanonical" else b"")
        replace_payload(tmp_path, reference, payload)
        monkeypatch.setattr(ordinary_forward, "_execute_native", _forbid)
        monkeypatch.setattr(ordinary_forward, "_execute_native_backward", _forbid)
        # When: an optional supplied report is authenticated rather than ignored
        execute = (
            ordinary_forward.execute_ordinary_forward
            if verb == "forward"
            else ordinary_forward.execute_ordinary_backward
        )
        result = execute(json.dumps(graph).encode(), tmp_path, tmp_path / "graph/report.json")
        # Then: malformed evidence is exit four; incompatible roles or joins are exit two.
        assert result.exit_code == (
            4
            if mutation
            in ("status", "exit_code", "count", "noncanonical", "unknown", "fingerprint")
            else 2
        ), result.error
        if mutation in ("unknown", "fingerprint"):
            assert result.error is not None
            assert result.error.message == "producer object fields are incomplete or unknown"
        assert result.outputs == ()

    def should_not_adopt_graph_only_gradients_into_a_later_training_generation(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: later parameter bytes but deliberately no producer authority on backward
        document, _ = continuation_document(tmp_path, monkeypatch)
        graph = graph_document(document, verb="backward", authority=False)
        report = ordinary_forward.execute_ordinary_backward(
            json.dumps(graph).encode(), tmp_path, tmp_path / "graph/report.json"
        )
        assert report.status == "success", report.error
        # When: the valid graph-only gradient is offered to later optimizer state
        apply = apply_from_backward(tmp_path, document, report)
        result = execute_ordinary_apply_optimizer(
            json.dumps(apply).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        # Then: identical parameter bytes do not substitute for the required training generation
        assert result.exit_code == 2 and result.outputs == ()


class WhenTrainingJoinsAllCurrentStateArtifacts:
    @pytest.mark.parametrize(
        "role",
        [
            "parameters",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "neuron_reset_ledger",
            "initialization_record",
        ],
        ids=("parameters", "state", "state-pack", "ledger", "initialization"),
    )
    def should_refuse_self_consistent_producer_outputs_for_unrelated_current_state(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        role: str,
    ) -> None:
        # Given: report-local evidence is self-consistent, but differs from a current artifact
        document, _ = continuation_document(tmp_path, monkeypatch)
        reference, report = _producer(tmp_path, document)
        update = report["provenance"]["update_evidence"]
        if role == "initialization_record":
            next(item for item in report["inputs"] if item["name"] == role)["sha256"] = "00" * 32
        else:
            next(item for item in report["outputs"] if item["name"] == "next_" + role)["sha256"] = (
                "00" * 32
            )
            update["after"][role]["sha256"] = "00" * 32
            if role == "neuron_reset_ledger":
                next(item for item in report["inputs"] if item["name"] == role)["sha256"] = (
                    "00" * 32
                )
                update["before"][role]["sha256"] = "00" * 32
        replace_payload(tmp_path, reference, rfc8785.dumps(report))
        monkeypatch.setattr(ordinary_train_step, "execute_native_training", _forbid)
        # When: all four state outputs and initialization lineage join to current bytes
        result = ordinary_train_step.execute_ordinary_train_step(
            json.dumps(document).encode(), tmp_path, tmp_path / "continued/report.json"
        )
        # Then: no unrelated generation/state association reaches the optimizer
        assert result.exit_code == 2 and result.outputs == (), result.error

    def should_require_authority_for_later_state_even_when_reports_are_omitted(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: valid later parameters/descriptor/counter but their report is absent
        document, _ = continuation_document(tmp_path, monkeypatch)
        document["inputs"] = [
            item for item in document["inputs"] if item["name"] != "parameter_state_report"
        ]
        monkeypatch.setattr(ordinary_train_step, "execute_native_training", _forbid)
        # When: initial-only exception is considered
        report = ordinary_train_step.execute_ordinary_train_step(
            json.dumps(document).encode(), tmp_path, tmp_path / "continued/report.json"
        )
        # Then: the later counter prevents that exception
        assert report.exit_code == 2 and report.outputs == ()

    def should_preserve_source_configuration_while_publishing_a_compatible_target(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a learning-rate change that does not alter persisted state compatibility
        document, preceding = continuation_document(tmp_path, monkeypatch)
        source_descriptor = next(
            item for item in preceding.outputs if item.name == "next_optimizer_state"
        )
        source = json.loads((tmp_path / source_descriptor.path).read_bytes())
        document["configuration"]["optimizer_configuration"]["learning_rate"] = 0.03125
        # When: the producer's historical full configuration differs from the new target
        report = ordinary_train_step.execute_ordinary_train_step(
            json.dumps(document).encode(), tmp_path, tmp_path / "continued/report.json"
        )
        # Then: compatibility permits the update, preserving the source hash and writing the target
        assert report.status == "success", report.error
        body = json.loads(serialize_report(report))
        assert (
            body["provenance"]["source_state_configuration_sha256"]
            == source["configuration_sha256"]
        )
        output = next(item for item in report.outputs if item.name == "next_optimizer_state")
        target = json.loads((tmp_path / output.path).read_bytes())
        assert target["configuration_sha256"] != source["configuration_sha256"]
