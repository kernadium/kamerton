"""Actual reset process, resumed reset history and reset-selection precedence controls."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT
from optimizer.state.optimizer_state_test_support import optimizer_configuration

from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.configuration import OptimizerVariant, serialize_configuration
from kamerton_jax.runner._ordinary_errors import OrdinaryRequestError
from kamerton_jax.runner._ordinary_state_roles import RESET_OUTPUT_FORMATS
from kamerton_jax.runner._update_evidence import _reader
from kamerton_jax.runner.reset._reset_inputs import _coordinates
from runner.graph.test_current_ordinary_graph import _standing
from runner.training.test_current_ordinary_training import (
    _initial,
    _later_sources,
    _put,
    _run,
    _training_document,
)


def _selection_bytes(*coordinates: tuple[str, str]) -> bytes:
    document = {
        "selected_coordinates": [
            {"block_number": block, "intermediate_index": index} for block, index in coordinates
        ]
    }
    return json.dumps(document, separators=(",", ":"), sort_keys=True).encode("utf-8")


class WhenResetCoordinatesAreParsed:
    def should_preserve_native_encoding_and_model_bound_refusal_stages(self) -> None:
        # Given: a 4-block, width-4 model and valid, malformed, out-of-model, and duplicate inputs.
        model = replace(
            optimizer_configuration("adamw32").model_configuration,
            block_count=4,
            intermediate_width=4,
        )
        assert _coordinates(model, _selection_bytes(("1", "3"))) == ((1, 3),)

        # When: the native reset-selection decoder invokes the shared bounded parser.
        with pytest.raises(OrdinaryRequestError) as malformed:
            _coordinates(model, _selection_bytes(("01", "0")))
        with pytest.raises(OrdinaryRequestError) as outside_model:
            _coordinates(model, _selection_bytes(("4", "0")))
        with pytest.raises(OrdinaryRequestError) as over_long:
            _coordinates(model, _selection_bytes(("10", "0")))
        with pytest.raises(OrdinaryRequestError) as block_before_index:
            _coordinates(model, _selection_bytes(("4", "01")))
        with pytest.raises(OrdinaryRequestError) as unordered:
            _coordinates(model, _selection_bytes(("1", "2"), ("1", "2")))

        # Then: malformed, out-of-model (incl. over-long), and duplicate inputs refuse cleanly.
        assert (
            str(malformed.value) == "reset coordinate must be a canonical unsigned decimal string"
        )
        assert str(outside_model.value) == "reset coordinate is outside the authenticated model"
        assert str(over_long.value) == "reset coordinate is outside the authenticated model"
        assert (
            str(block_before_index.value) == "reset coordinate is outside the authenticated model"
        )
        assert str(unordered.value) == "reset coordinates must be ascending and unique"
        assert (
            malformed.value.exit_code
            == outside_model.value.exit_code
            == over_long.value.exit_code
            == block_before_index.value.exit_code
            == unordered.value.exit_code
            == 2
        )
        assert (
            malformed.value.status
            == outside_model.value.status
            == over_long.value.status
            == block_before_index.value.status
            == unordered.value.status
            == "usage_or_configuration_error"
        )


def _reset_document(
    directory: Path,
    sources: tuple[RequestArtifactReference, ...],
    destination: str,
    variant: OptimizerVariant | str,
) -> dict[str, Any]:
    configuration = replace(optimizer_configuration(variant), workload_configuration=None)
    configuration = replace(
        configuration,
        execution_configuration=replace(
            configuration.execution_configuration, configuration_id="jax_grad"
        ),
    )
    return {
        "contract_id": "kamerton:engine_protocol:1.0",
        "request_id": destination,
        "verb": "reset-neurons",
        "output_directory": destination,
        "requested_execution": asdict(configuration.execution_configuration),
        "allow_substitution": False,
        "configuration": json.loads(serialize_configuration(configuration)),
        "inputs": [
            *(asdict(item) for item in sources),
            _put(
                directory,
                "reset_selection",
                b'{"selected_coordinates":[{"block_number":"0","intermediate_index":"1"}]}',
                PROTOCOL_FORMAT,
            ),
        ],
        "expected_outputs": [
            {
                "name": name,
                "contract_id": contract,
                "media_type": media,
                "path": f"{destination}/{name}.bin",
            }
            for name, (contract, media) in RESET_OUTPUT_FORMATS.items()
        ],
    }


class WhenOrdinaryResetPublishesCompleteState:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param("adamw32", id="adamw32"),
            pytest.param("hybrid_blockwise_adamw8bit", id="hybrid_blockwise_adamw8bit"),
        ),
    )
    def should_preserve_counter_when_reset_train_then_reset_consumes_historical_event(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variant: OptimizerVariant
    ) -> None:
        # Given: actual initial parameters/state and one bounded reset coordinate
        _standing(monkeypatch)
        initial = _initial(tmp_path, variant)

        # When: actual process resets, trains, then resets its independently advanced state
        first = _run(tmp_path, _reset_document(tmp_path, initial, "reset", variant))
        assert first.exit_code == 0, (tmp_path / "reset/report.json").read_text()
        event = replace(
            next(item for item in first.outputs if item.name == "neuron_reset_event"),
            name="last_reset_event",
        )
        reset_sources = (*_later_sources(initial, first, tmp_path / "reset/report.json"), event)
        training_document = _training_document(tmp_path, reset_sources, destination="trained")
        training_document["configuration"]["optimizer_configuration"] = json.loads(
            serialize_configuration(optimizer_configuration(variant))
        )["optimizer_configuration"]
        trained = _run(tmp_path, training_document)
        assert trained.exit_code == 0, (tmp_path / "trained/report.json").read_text()
        sources = (*_later_sources(initial, trained, tmp_path / "trained/report.json"), event)
        second = _run(tmp_path, _reset_document(tmp_path, sources, "reset-again", variant))

        # Then: old event authenticates history without equating its generation to later updates
        assert second.exit_code == 0, (tmp_path / "reset-again/report.json").read_text()
        assert len(first.outputs) == len(second.outputs) == 5
        first_event = json.loads((tmp_path / event.path).read_bytes())
        next_event = json.loads(
            (
                tmp_path
                / next(item.path for item in second.outputs if item.name == "neuron_reset_event")
            ).read_bytes()
        )
        authority = _reader.update_authority(
            json.loads((tmp_path / "trained/report.json").read_bytes())
        )
        assert authority.after_count == 1
        assert next_event["pre_parameter_generation_id"] == authority.after_generation
        assert first_event["post_parameter_generation_id"] != authority.after_generation

    @pytest.mark.parametrize(
        ("payload", "exit_code"),
        (
            pytest.param(b'{"selected_coordinates":[]}', 2, id="empty_coordinates"),
            pytest.param(
                b'{"selected_coordinates":[{"block_number":"00","intermediate_index":"1"}]}',
                2,
                id="noncanonical_block_number",
            ),
            pytest.param(
                b'{"selected_coordinates":[{"block_number":"1","intermediate_index":"1"}]}',
                2,
                id="foreign_block",
            ),
            pytest.param(
                b'{"selected_coordinates":[],"selected_coordinates":[]}', 4, id="duplicate_member"
            ),
            pytest.param(b'{ "selected_coordinates":[]}', 4, id="noncanonical_json"),
        ),
    )
    def should_refuse_before_upload_when_reset_selection_is_not_admitted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, payload: bytes, exit_code: int
    ) -> None:
        # Given: authentic initial state and deliberately invalid selection bytes
        _standing(monkeypatch)
        initial = _initial(tmp_path, "adamw32")
        document = _reset_document(tmp_path, initial, "refused", "adamw32")
        document["inputs"][-1] = _put(tmp_path, "reset_selection", payload, PROTOCOL_FORMAT)
        monkeypatch.setattr(
            ordinary_runtime, "create_device_anchor", lambda: pytest.fail("invalid reset allocated")
        )

        # When: the real process follows byte/selection/state/PRNG admission precedence
        report = _run(tmp_path, document)

        # Then: no numerical execution or partial state publication occurs
        assert report.exit_code == exit_code and not report.outputs
        assert tuple(item.name for item in (tmp_path / "refused").iterdir()) == ("report.json",)
