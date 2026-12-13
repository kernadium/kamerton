"""Actual reset publications connected to existing ordinary training host receipts."""

import json
from pathlib import Path
from typing import Any

import pytest
from kamerton_canonical.engine import NeuronResetSliceAddress, materialize_neuron_reset_weights
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_material import reset_slice_sha256
from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report

from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.runner.reset.reset_neurons import execute_reset_neurons
from tests.optimizer.reset.optimizer_reset_test_support import canonical_model_configuration
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_input,
)
from tests.runner.ordinary.continuation.ordinary_continuation_test_support import advance_document
from tests.runner.ordinary.train.ordinary_train_sequence_test_support import train_sequence_document
from tests.runner.ordinary.train.ordinary_train_step_test_support import configuration_for
from tests.runner.reset.reset_neurons_test_support import (
    install_structural_reset_boundary,
    reset_from_state,
)


def assert_canonical_event_material(document: dict[str, Any], event: dict[str, Any]) -> None:
    """Compare each event digest to canonical numerical reset material as a test-only oracle."""

    configuration = canonical_model_configuration(configuration_for(document))
    for selected in event["selected_slices"]:
        block = int(selected["block_number"])
        material = materialize_neuron_reset_weights(
            configuration=configuration,
            initialization_input=initialization_input(int(event["parameter_seed"][2:], 16)),
            slice_address=NeuronResetSliceAddress(
                block_number=block,
                intermediate_index=int(selected["intermediate_index"]),
                neuron_reset_generation=selected["neuron_reset_generation"],
            ),
        )
        for role, slice_role in (
            ("up_projection", "up_projection_row"),
            ("gate_projection", "gate_projection_row"),
            ("down_projection", "down_projection_column"),
        ):
            assert selected["reset_slice_sha256"][slice_role] == reset_slice_sha256(
                f"blocks.{block:08d}.{role}.weight", getattr(material, slice_role)
            )


def relocate_outputs(document: dict[str, Any], destination: str) -> dict[str, Any]:
    return dict(
        document,
        output_directory=destination,
        expected_outputs=[
            dict(item, path=destination + "/" + Path(item["path"]).name)
            for item in document["expected_outputs"]
        ],
    )


def reset_training_document(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    dtype: NumericDataType = NumericDataType.FP32,
    variant: OptimizerVariant = OptimizerVariant.ADAMW32,
) -> tuple[dict[str, Any], EngineReport]:
    """Run a real initial reset and return its state as a train-step input document."""

    _, single = train_sequence_document(directory, monkeypatch, dtype=dtype, variant=variant)
    install_structural_reset_boundary(monkeypatch)
    reset = reset_from_state(directory, single)
    report = execute_reset_neurons(
        json.dumps(reset).encode(), directory, directory / "reset/report.json"
    )
    assert report.status == "success", report.error
    return adopt_reset_training_document(directory, single, report, "reset", "after-reset"), report


def adopt_reset_training_document(
    directory: Path,
    document: dict[str, Any],
    report: EngineReport,
    source_directory: str,
    destination: str,
) -> dict[str, Any]:
    """Attach an actual reset's four state outputs, original report and new event to training."""

    current = advance_document(
        directory, dict(document, output_directory=source_directory), report, destination
    )
    current["inputs"] = [item for item in current["inputs"] if item["name"] != "last_reset_event"]
    event = next(
        item
        for item in json.loads(serialize_report(report))["outputs"]
        if item["name"] == "neuron_reset_event"
    )
    current["inputs"].append(dict(event, name="last_reset_event"))
    return current
