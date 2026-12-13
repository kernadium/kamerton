"""Actual isolated apply agrees with native train-step and refuses counterfeit authority."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT

from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.configuration import OptimizerVariant
from kamerton_jax.runner._ordinary_state_roles import STATE_OUTPUT_FORMATS
from runner.graph.test_current_ordinary_graph import _standing
from runner.training.test_current_ordinary_training import (
    TrainingSettings,
    _initial,
    _put,
    _run,
    _training_document,
)


def _apply_document(
    directory: Path, variant: OptimizerVariant | str
) -> tuple[dict[str, Any], dict[str, RequestArtifactReference]]:
    initial = _initial(directory, variant)
    training = _training_document(directory, initial, settings=TrainingSettings(variant=variant))
    producer = _run(directory, training)
    assert producer.exit_code == 0, (directory / "trained/report.json").read_text()
    inputs = [asdict(item) for item in initial]
    inputs.append(next(item for item in training["inputs"] if item["name"] == "freeze_selection"))
    inputs.append(
        asdict(next(item for item in producer.outputs if item.name == "gradient_snapshot"))
    )
    inputs.append(
        _put(
            directory,
            "gradient_snapshot_report",
            (directory / "trained/report.json").read_bytes(),
            PROTOCOL_FORMAT,
        )
    )
    document = {
        **training,
        "request_id": "apply",
        "verb": "apply-optimizer",
        "output_directory": "apply",
        "inputs": inputs,
        "expected_outputs": [
            {
                "name": name,
                "contract_id": contract,
                "media_type": media,
                "path": f"apply/{name}.bin",
            }
            for name, (contract, media) in STATE_OUTPUT_FORMATS.items()
        ],
    }
    return document, {item.name: item for item in producer.outputs}


class WhenOrdinaryApplyUsesAuthenticatedGradients:
    @pytest.mark.parametrize(
        "variant",
        ("adamw32", "hybrid_blockwise_adamw8bit"),
        ids=(
            "adamw32",
            "hybrid_blockwise_adamw8bit",
        ),
    )
    def should_match_training_when_isolated_apply_consumes_its_incoming_gradient(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variant: OptimizerVariant
    ) -> None:
        # Given: actual native train-step gradients bound to its incoming complete state
        _standing(monkeypatch)
        document, expected = _apply_document(tmp_path, variant)

        # When: actual process restores only authenticated storage and applies once
        report = _run(tmp_path, document)

        # Then: every state byte and transaction generation equals resident training
        assert report.exit_code == 0, (tmp_path / "apply/report.json").read_text()
        assert len(report.outputs) == 4
        for item in report.outputs:
            assert (tmp_path / item.path).read_bytes() == (
                tmp_path / expected[item.name].path
            ).read_bytes()

    @pytest.mark.parametrize(
        "field",
        ("parameter_generation_id", "parameter_fingerprint_sha256"),
        ids=(
            "parameter_generation_id",
            "parameter_fingerprint_sha256",
        ),
    )
    def should_refuse_before_upload_when_gradient_snapshot_authority_is_tampered(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str
    ) -> None:
        # Given: authentic bytes but a counterfeit self-consistently serialized report
        _standing(monkeypatch)
        document, _ = _apply_document(tmp_path, "adamw32")
        producer = json.loads((tmp_path / "trained/report.json").read_bytes())
        producer["provenance"]["snapshots"][0][field] = "0" * 64
        reference = next(
            item for item in document["inputs"] if item["name"] == "gradient_snapshot_report"
        )
        reference.update(
            _put(tmp_path, "gradient_snapshot_report", rfc8785.dumps(producer), PROTOCOL_FORMAT)
        )
        monkeypatch.setattr(
            ordinary_runtime,
            "create_device_anchor",
            lambda: pytest.fail("tampered gradient allocated"),
        )

        # When: process compares producer, generation and parameter-content authority
        report = _run(tmp_path, document)

        # Then: only the truthful refusal report is published
        assert report.exit_code == 2 and not report.outputs
        assert tuple(item.name for item in (tmp_path / "apply").iterdir()) == ("report.json",)
