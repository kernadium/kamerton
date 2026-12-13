"""Actual init→train-step→later-state/train process chains with explicit CPU standing."""

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Never

import numpy as np
import pytest
import rfc8785
from kamerton_canonical.configuration import WorkloadConfiguration
from kamerton_canonical.runner.protocol.report_records import EngineReport, deserialize_report
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_canonical.tensorpack import encode_tensor_records
from kamerton_python_shared.runner.artifact_formats import TENSORPACK_FORMAT
from optimizer.state.optimizer_state_test_support import optimizer_configuration

from kamerton_jax.configuration import OptimizerVariant, serialize_configuration
from kamerton_jax.engine.program_owner import ProgramOwner
from kamerton_jax.runner.__main__ import execute_ordinary_operation, main
from kamerton_jax.runner._ordinary_admission import ORDINARY_BUDGET
from kamerton_jax.runner._ordinary_graph import tensor_records
from kamerton_jax.runner._ordinary_state_roles import STATE_OUTPUT_FORMATS, TRAIN_OUTPUT_FORMATS
from kamerton_jax.runner._update_evidence import _reader
from kamerton_jax.runner.training import ordinary_training, prepared_training
from kamerton_jax.tensorpack import TensorDType, TensorRecord
from runner.graph.test_current_ordinary_graph import _execute_host_source, _standing
from runner.test_current_ordinary_init import _document


def _put(directory: Path, name: str, payload: bytes, formats: tuple[str, str]) -> dict[str, str]:
    path = directory / (name + ".bin")
    path.write_bytes(payload)
    return {
        "name": name,
        "path": path.name,
        "contract_id": formats[0],
        "media_type": formats[1],
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _source(directory: Path, name: str, role: str, loss: str, value: float) -> dict[str, str]:
    dtype, shape = (
        (TensorDType.UINT32, (2,))
        if role == "target" and loss == "softmax_cross_entropy"
        else (TensorDType.FP32, (2, 2))
    )
    values = (
        np.array([0, 1], dtype="<u4")
        if dtype is TensorDType.UINT32
        else np.full(shape, value, dtype="<f4")
    )
    payload = encode_tensor_records(
        (TensorRecord(name=role, dtype=dtype, shape=shape, payload=values.tobytes()),),
        ORDINARY_BUDGET,
    )
    return _put(directory, name, payload, TENSORPACK_FORMAT)


def _initial(
    directory: Path, variant: OptimizerVariant | str
) -> tuple[RequestArtifactReference, ...]:
    report = execute_ordinary_operation(
        json.dumps(_document(directory, variant)).encode(),
        directory,
        directory / "outputs/init-report.json",
    )
    assert report.exit_code == 0
    return tuple(replace(item, name=item.name.removeprefix("initial_")) for item in report.outputs)


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    variant: OptimizerVariant | str = OptimizerVariant.ADAMW32
    loss: Literal["mean_squared_error", "softmax_cross_entropy"] = "mean_squared_error"
    compute: Literal["fp32", "bf16"] = "fp32"
    steps: int = 1
    mode: Literal["jax_grad"] = "jax_grad"


def _training_document(
    directory: Path,
    sources: tuple[RequestArtifactReference, ...],
    *,
    verb: str = "train-step",
    destination: str = "trained",
    settings: TrainingSettings | None = None,
) -> dict[str, Any]:
    settings = TrainingSettings() if settings is None else settings
    variant, loss, compute, steps = (
        settings.variant,
        settings.loss,
        settings.compute,
        settings.steps,
    )
    configuration = optimizer_configuration(variant)
    configuration = replace(
        configuration,
        workload_configuration=WorkloadConfiguration(batch_size=2, loss_identity=loss),
        execution_configuration=replace(
            configuration.execution_configuration,
            compute_dtype=compute,
            storage_dtype=compute,
            configuration_id=settings.mode,
        ),
    )
    inputs = [asdict(item) for item in sources]
    inputs.append(
        _put(
            directory,
            "freeze_selection",
            b'{"frozen_cohort_ordinals":[]}',
            ("kamerton:engine_protocol:1.0", "application/json"),
        )
    )
    for ordinal in range(steps):
        for role in ("input", "target"):
            name = role if verb == "train-step" else f"step_{ordinal:08d}_{role}"
            inputs.append(_source(directory, name, role, loss, 0.25 if role == "input" else 0.125))
    formats = TRAIN_OUTPUT_FORMATS if verb == "train-step" else STATE_OUTPUT_FORMATS
    return {
        "contract_id": "kamerton:engine_protocol:1.0",
        "request_id": destination,
        "verb": verb,
        "output_directory": destination,
        "requested_execution": asdict(configuration.execution_configuration),
        "allow_substitution": False,
        "configuration": json.loads(serialize_configuration(configuration)),
        "inputs": inputs,
        "expected_outputs": [
            {
                "name": name,
                "contract_id": contract,
                "media_type": media,
                "path": f"{destination}/{name}.bin",
            }
            for name, (contract, media) in formats.items()
        ],
    }


def _run(directory: Path, document: dict[str, Any]) -> EngineReport:
    source = directory / (str(document["request_id"]) + "-request.json")
    source.write_bytes(json.dumps(document).encode())
    path = directory / str(document["output_directory"]) / "report.json"
    exit_code = (
        _execute_host_source(document, directory, path).exit_code
        if document["requested_execution"]["compute_dtype"] == "bf16"
        else main([str(document["verb"]), "--request", str(source), "--report", str(path)])
    )
    report = deserialize_report(path.read_bytes())
    assert exit_code == report.exit_code
    return report


def _later_sources(
    initial: tuple[RequestArtifactReference, ...], report: EngineReport, path: Path
) -> tuple[RequestArtifactReference, ...]:
    payload = path.read_bytes()
    return (
        next(item for item in initial if item.name == "initialization_record"),
        *(
            replace(item, name=item.name.removeprefix("next_"))
            for item in report.outputs
            if item.name.startswith("next_")
        ),
        RequestArtifactReference(
            name="parameter_state_report",
            contract_id="kamerton:engine_protocol:1.0",
            media_type="application/json",
            path=path.parent.name + "/report.json",
            byte_count=str(len(payload)),
            sha256=hashlib.sha256(payload).hexdigest(),
        ),
    )


def _observed_program_closures(monkeypatch: pytest.MonkeyPatch) -> list[ProgramOwner]:
    """Observe the real public lifetime method without replacing its release behavior."""
    closed: list[ProgramOwner] = []
    original = ProgramOwner.close

    def close(owner: ProgramOwner) -> None:
        original(owner)
        closed.append(owner)

    monkeypatch.setattr(ProgramOwner, "close", close)
    return closed


class WhenOrdinaryTrainingProcessesComplete:
    @pytest.mark.parametrize("verb", ("train", "train-step"), ids=("train", "train-step"))
    def should_close_its_program_owner_when_the_actual_runner_publishes_training(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, verb: str
    ) -> None:
        # Given: actual initial state and an observer of the real model-owned close method.
        _standing(monkeypatch)
        initial = _initial(tmp_path, "adamw32")
        closed = _observed_program_closures(monkeypatch)
        document = _training_document(
            tmp_path,
            initial,
            verb=verb,
            settings=TrainingSettings(steps=2 if verb == "train" else 1),
        )
        # When: ordinary dispatch executes the complete resident training/publication path.
        report = _run(tmp_path, document)
        # Then: removing the runner's context/close would leave zero observed closed owners.
        assert report.exit_code == 0 and report.outputs
        assert len(closed) == 1
        with pytest.raises(RuntimeError, match="closed"):
            closed[0].require_open()

    @pytest.mark.parametrize("verb", ("train", "train-step"), ids=("train", "train-step"))
    def should_close_its_program_owner_when_actual_training_state_capture_fails(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, verb: str
    ) -> None:
        # Given: actual initial state and a planted failure after real native training work.
        _standing(monkeypatch)
        initial = _initial(tmp_path, "adamw32")
        closed = _observed_program_closures(monkeypatch)

        def fail_capture(*_arguments: object, **_keywords: object) -> Never:
            raise RuntimeError("planted completed-training capture failure")

        capture_owner, capture_name = (
            (ordinary_training, "capture_training_state")
            if verb == "train-step"
            else (prepared_training, "capture_resident_state")
        )
        monkeypatch.setattr(capture_owner, capture_name, fail_capture)
        document = _training_document(tmp_path, initial, verb=verb)
        # When: the real runner unwinds its model lifetime and publishes the failure report.
        report = _run(tmp_path, document)
        # Then: failure cannot retain compiled programs or publish a partial next state.
        assert report.exit_code == 1 and not report.outputs
        assert len(closed) == 1
        with pytest.raises(RuntimeError, match="closed"):
            closed[0].require_open()

    def should_advance_transaction_without_changing_parameter_bytes_when_every_cohort_is_frozen(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: complete init state and the exact selection of all eleven model cohorts
        _standing(monkeypatch)
        initial = _initial(tmp_path, "adamw32")
        document = _training_document(tmp_path, initial)
        freeze = next(item for item in document["inputs"] if item["name"] == "freeze_selection")
        freeze.update(
            _put(
                tmp_path,
                "freeze_selection",
                rfc8785.dumps({"frozen_cohort_ordinals": [str(value) for value in range(11)]}),
                ("kamerton:engine_protocol:1.0", "application/json"),
            )
        )

        # When: ordinary train-step consumes gradients but freezes every native parameter cohort
        report = _run(tmp_path, document)

        # Then: byte fingerprint is unchanged, but the update transaction and counter advance
        assert report.exit_code == 0, (tmp_path / "trained/report.json").read_text()
        outputs = {item.name: item for item in report.outputs}
        sources = {item.name: item for item in initial}
        assert (tmp_path / outputs["next_parameters"].path).read_bytes() == (
            tmp_path / sources["parameters"].path
        ).read_bytes()
        before = tensor_records(
            (tmp_path / sources["optimizer_state_tensorpack"].path).read_bytes(),
            sources["optimizer_state_tensorpack"].sha256,
        )
        after = tensor_records(
            (tmp_path / outputs["next_optimizer_state_tensorpack"].path).read_bytes(),
            outputs["next_optimizer_state_tensorpack"].sha256,
        )
        assert tuple(
            item for item in before if item.name != "optimizer_state.update_count"
        ) == tuple(item for item in after if item.name != "optimizer_state.update_count")
        authority = _reader.update_authority(
            json.loads((tmp_path / "trained/report.json").read_bytes())
        )
        assert (
            authority.before_generation != authority.after_generation and authority.after_count == 1
        )
        # And: the unchanged bytes cannot demote later authority to the initial fingerprint.
        later = _run(
            tmp_path,
            _training_document(
                tmp_path,
                _later_sources(initial, report, tmp_path / "trained/report.json"),
                destination="later-active",
            ),
        )
        assert later.exit_code == 0, (tmp_path / "later-active/report.json").read_text()
