"""Cyclic train_sequence_control session parity and refusals for python_jax (CPU standing)."""

import json
from io import BytesIO
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.request_records import parse_request
from kamerton_python_shared.runner.ordinary_session import PreparedSession, serve_session
from kamerton_python_shared.runner.session_wire import SessionError, SessionOpen, read_frame

from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.engine._tensor_record import output_record
from kamerton_jax.runner import ordinary_session
from kamerton_jax.runner._ordinary_admission import OrdinaryAdmission
from kamerton_jax.runner._ordinary_errors import OrdinaryRequestError
from kamerton_jax.runner._ordinary_publication import OrdinaryPublication
from kamerton_jax.runner._state_inputs import adopt_state
from kamerton_jax.runner.training import _training_inputs, prepared_training
from kamerton_jax.runner.training._training_inputs import (
    admit_training,
    authenticate_training_inputs,
)
from kamerton_jax.runner.training.ordinary_training import _execute_training
from kamerton_jax.runner.training.prepared_training import CapturedTrainingResult
from runner.graph.test_current_ordinary_graph import _standing
from runner.training.test_current_ordinary_training import (
    TrainingSettings,
    _initial,
    _put,
    _run,
    _source,
    _training_document,
)

_NONCE = "0123456789abcdef0123456789abcdef"


def _frame(document: dict[str, object]) -> bytes:
    payload = rfc8785.dumps(cast(Any, document))
    return len(payload).to_bytes(4, "big") + payload


def _session_frames(document: dict[str, Any], limit: int, run_counts: tuple[int, ...]) -> BytesIO:
    chunks = [
        _frame(
            {
                "kind": "open",
                "request": document,
                "sequence": 0,
                "session_id": _NONCE,
                "session_work_limit": limit,
            }
        )
    ]
    for sequence, count in enumerate(run_counts, start=1):
        chunks.append(_frame({"kind": "run", "sequence": sequence, "work_count": count}))
    chunks.append(_frame({"kind": "finish", "sequence": len(run_counts) + 1}))
    return BytesIO(b"".join(chunks))


def _serve_train_session(
    tmp_path: Path,
    report_path: Path,
    document: dict[str, Any],
    limit: int,
    run_counts: tuple[int, ...],
) -> tuple[int, list[dict[str, Any]], dict[str, Any]]:
    wire_out = BytesIO()
    seen_partial: list[bool] = []

    def prepare(opening: SessionOpen) -> PreparedSession:
        prepared = ordinary_session._prepare("train", opening, tmp_path, report_path)
        seen_partial.append(prepared.allow_partial_finish)
        return prepared

    exit_code = serve_session(_session_frames(document, limit, run_counts), wire_out, prepare)
    assert seen_partial == [True]
    wire_out.seek(0)
    frames = [json.loads(read_frame(wire_out)) for _ in range(len(run_counts) + 2)]
    return exit_code, frames, json.loads(report_path.read_bytes())


def _cyclic_document(
    directory: Path,
    *,
    pair_count: int,
    step_count: int,
    destination: str = "cyclic-trained",
    duplicate_pair: bool = False,
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    initial = _initial(directory, "adamw32")
    document = _training_document(
        directory,
        initial,
        verb="train",
        destination=destination,
        settings=TrainingSettings(compute="bf16", steps=pair_count),
    )
    by_name = {item["name"]: item for item in document["inputs"]}
    for ordinal in range(pair_count):
        base_value = 0.0 if duplicate_pair else float(ordinal)
        by_name[f"step_{ordinal:08d}_input"].update(
            _source(
                directory,
                f"cyclic_in_{ordinal}",
                "input",
                "mean_squared_error",
                0.25 + 0.125 * base_value,
            )
        )
        by_name[f"step_{ordinal:08d}_input"]["name"] = f"step_{ordinal:08d}_input"
        by_name[f"step_{ordinal:08d}_target"].update(
            _source(
                directory,
                f"cyclic_tgt_{ordinal}",
                "target",
                "mean_squared_error",
                0.5 + 0.125 * base_value,
            )
        )
        by_name[f"step_{ordinal:08d}_target"]["name"] = f"step_{ordinal:08d}_target"
    control = _put(
        directory,
        "train_sequence_control",
        rfc8785.dumps({"schema": "kamerton.train-sequence-control/v1", "step_count": step_count}),
        ("kamerton:engine_protocol:1.0", "application/json"),
    )
    document["inputs"].append(control)
    return document


def _unrolled_reference(
    directory: Path, cyclic_document: dict[str, Any], total_steps: int
) -> CapturedTrainingResult:
    by_name = {item["name"]: item for item in cyclic_document["inputs"]}
    pair_count = sum(1 for name in by_name if name.startswith("step_") and name.endswith("_input"))
    unrolled = json.loads(json.dumps(cyclic_document))
    unrolled["request_id"] = "unrolled-ref"
    unrolled["output_directory"] = "unrolled-ref"
    unrolled["inputs"] = [
        item
        for item in unrolled["inputs"]
        if item["name"] != "train_sequence_control" and not item["name"].startswith("step_")
    ]
    for ordinal in range(total_steps):
        pair = ordinal % pair_count
        for role in ("input", "target"):
            unrolled["inputs"].append(
                dict(by_name[f"step_{pair:08d}_{role}"], name=f"step_{ordinal:08d}_{role}")
            )
    for out in unrolled["expected_outputs"]:
        out["path"] = f"unrolled-ref/{out['name']}.bin"
    request = parse_request(rfc8785.dumps(unrolled))
    publication = OrdinaryPublication(
        request.output_directory, directory, directory / "unrolled-ref/report.json"
    )
    admission: OrdinaryAdmission = admit_training(request, directory, publication)
    inputs = authenticate_training_inputs(request, admission, directory)
    return _execute_training(admission, inputs)


def test_should_match_unrolled_bf16_training_and_defer_loss_when_cyclic_session_wraps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: K=2 distinct BF16 pairs, L=10 cyclic control, and an unrolled 4-step reference.
    _standing(monkeypatch)
    monkeypatch.setattr(ordinary_session, "_source", lambda _directory: {"test_source": "fixed"})
    document = _cyclic_document(tmp_path, pair_count=2, step_count=10)
    expected = _unrolled_reference(tmp_path, document, 4)
    expected_payloads = expected.payloads
    expected_gen = expected.parameter_generation_id
    expected_steps = expected.train_steps
    report_path = tmp_path / "cyclic-trained/report.json"
    out_dir = tmp_path / "cyclic-trained"
    original_run = prepared_training.PreparedTraining.run
    wrote_during_run: list[bool] = []

    def observe_run(self: prepared_training.PreparedTraining, count: int) -> None:
        original_run(self, count)
        wrote_during_run.append(out_dir.exists() and any(out_dir.iterdir()))

    # When: Serving RUN(2)+RUN(2)+early FINISH (ending on non-zero pair 1) while observing writes.
    with (
        patch.object(prepared_training, "output_record", wraps=output_record) as loss_read,
        patch.object(prepared_training.PreparedTraining, "run", observe_run),
    ):
        exit_code, frames, report = _serve_train_session(
            tmp_path, report_path, document, 10, (2, 2)
        )
    # Then: Early FINISH matches unrolled step 4 on pair 1 with zero mid-RUN files and 1 loss read.
    assert exit_code == 0 and loss_read.call_count == 1 and wrote_during_run == [False, False]
    assert [frame["kind"] for frame in frames] == ["ready", "completed", "completed", "finished"]
    assert frames[0]["session_work_limit"] == 10
    assert frames[2]["completed_total_work"] == frames[3]["completed_total_work"] == 4
    assert report["status"] == "success"
    update = report["provenance"]["update_evidence"]
    assert update["after"]["update_count"] == "4"
    assert update["after"]["parameter_generation_id"] == expected_gen
    steps = report["provenance"]["train_steps"]
    assert steps == [
        {
            **expected_steps[-1],
            "step_ordinal": "00000001",
            "input_artifact_identity": expected_steps[1]["input_artifact_identity"],
            "target_artifact_identity": expected_steps[1]["target_artifact_identity"],
            "outgoing_parameter_generation_id": expected_gen,
        }
    ]
    assert all(
        (tmp_path / ref["path"]).read_bytes() == expected_payloads[ref["name"]]
        for ref in report["outputs"]
    )


def test_should_join_initial_generation_when_cyclic_session_finishes_after_one_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: K=2 pairs with the maximum 2_147_483_647 step limit and a single RUN(1)+FINISH.
    _standing(monkeypatch)
    monkeypatch.setattr(ordinary_session, "_source", lambda _directory: {"test_source": "fixed"})
    document = _cyclic_document(tmp_path, pair_count=2, step_count=2_147_483_647)
    report_path = tmp_path / "cyclic-trained/report.json"
    # When: Completing exactly one step below the 31-bit safety maximum and finishing early.
    exit_code, _frames, report = _serve_train_session(
        tmp_path, report_path, document, 2_147_483_647, (1,)
    )
    update = report["provenance"]["update_evidence"]
    steps = report["provenance"]["train_steps"]
    # Then: Update count advances to 1 and the single step joins before and after generations.
    assert exit_code == 0 and update["after"]["update_count"] == "1" and len(steps) == 1
    assert steps[0]["step_ordinal"] == "00000000"
    assert (
        steps[0]["incoming_parameter_generation_id"] == update["before"]["parameter_generation_id"]
    )
    assert (
        steps[0]["outgoing_parameter_generation_id"] == update["after"]["parameter_generation_id"]
    )
    noncyclic_dir = tmp_path / "noncyclic"
    noncyclic_dir.mkdir()
    noncyclic_doc = _training_document(
        noncyclic_dir,
        _initial(noncyclic_dir, "adamw32"),
        verb="train",
        destination="noncyclic-out",
        settings=TrainingSettings(compute="bf16", steps=2),
    )
    noncyclic_partial: list[bool] = []

    def prepare_noncyclic(opening: SessionOpen) -> PreparedSession:
        prepared = ordinary_session._prepare(
            "train", opening, noncyclic_dir, noncyclic_dir / "noncyclic-out/report.json"
        )
        noncyclic_partial.append(prepared.allow_partial_finish)
        return prepared

    with pytest.raises(SessionError, match="complete authenticated"):
        serve_session(_session_frames(noncyclic_doc, 2, (1,)), BytesIO(), prepare_noncyclic)
    assert noncyclic_partial == [False]


def test_should_refuse_one_shot_cyclic_train_mismatched_limit_and_repeated_pairs_when_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Cyclic documents tested against one-shot train, wrong work limit, and duplicate pairs.
    _standing(monkeypatch)
    monkeypatch.setattr(ordinary_session, "_source", lambda _directory: {"test_source": "fixed"})
    valid_doc = _cyclic_document(tmp_path, pair_count=2, step_count=4, destination="oneshot-bad")
    dup_doc = _cyclic_document(
        tmp_path / "dup", pair_count=2, step_count=4, duplicate_pair=True, destination="dup-bad"
    )
    # When: Executing one-shot train or opening invalid cyclic sessions.
    with patch.object(
        ordinary_runtime,
        "create_device_anchor",
        side_effect=AssertionError("refused cyclic request loaded device state"),
    ):
        one_shot = _run(tmp_path, valid_doc)
        with pytest.raises(OrdinaryRequestError, match="session_work_limit"):
            ordinary_session._prepare(
                "train",
                SessionOpen(rfc8785.dumps(valid_doc), _NONCE, 5),
                tmp_path,
                tmp_path / "oneshot-bad/mismatch-report.json",
            )
        with pytest.raises(OrdinaryRequestError, match="distinct input/target"):
            ordinary_session._prepare(
                "train",
                SessionOpen(rfc8785.dumps(dup_doc), _NONCE, 4),
                tmp_path / "dup",
                tmp_path / "dup/dup-bad/report.json",
            )
    # Then: All invalid cases fail closed with exit 2 before any device allocation.
    assert one_shot.exit_code == 2 and not one_shot.outputs
    assert one_shot.error is not None and "only for session train" in one_shot.error.message
    with (
        patch.object(
            _training_inputs,
            "adopt_state",
            side_effect=lambda *args: (adopt_state(*args)[0], (1 << 64) - 3),
        ),
        pytest.raises(OrdinaryRequestError, match="overflow UINT64 update_count"),
    ):
        ordinary_session._prepare(
            "train",
            SessionOpen(rfc8785.dumps(valid_doc), _NONCE, 4),
            tmp_path,
            tmp_path / "oneshot-bad/overflow-report.json",
        )
    missing_step_doc = json.loads(json.dumps(valid_doc))
    missing_step_doc["output_directory"] = "precedence-bad"
    for out in missing_step_doc["expected_outputs"]:
        out["path"] = f"precedence-bad/{out['name']}.bin"
    for item in missing_step_doc["inputs"]:
        if item["name"] == "step_00000000_input":
            item["path"] = "missing-step-input.tpk"
    precedence_one_shot = _run(tmp_path, missing_step_doc)
    assert precedence_one_shot.exit_code == 2 and precedence_one_shot.error is not None
    assert "only for session train" in precedence_one_shot.error.message
    with pytest.raises(OrdinaryRequestError, match="session_work_limit"):
        ordinary_session._prepare(
            "train",
            SessionOpen(rfc8785.dumps(missing_step_doc), _NONCE, 5),
            tmp_path,
            tmp_path / "precedence-bad/precedence-report.json",
        )
    with pytest.raises(SessionError, match="positive completed prefix"):
        serve_session(
            _session_frames(valid_doc, 4, ()),
            BytesIO(),
            lambda opening: ordinary_session._prepare(
                "train", opening, tmp_path, tmp_path / "oneshot-bad/zero-report.json"
            ),
        )


def test_should_refuse_train_sequence_control_on_train_step_when_jax_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A valid train-step document carrying an illicit train_sequence_control artifact.
    _standing(monkeypatch)
    step_dir = tmp_path / "train-step-ctrl"
    step_dir.mkdir()
    document = _training_document(
        step_dir,
        _initial(step_dir, "adamw32"),
        verb="train-step",
        destination="step-bad",
        settings=TrainingSettings(compute="bf16", steps=1),
    )
    control = _put(
        step_dir,
        "train_sequence_control",
        rfc8785.dumps({"schema": "kamerton.train-sequence-control/v1", "step_count": 2}),
        ("kamerton:engine_protocol:1.0", "application/json"),
    )
    document["inputs"].append(control)
    # When: Executing ordinary train-step admission on the request with cyclic control attached.
    with patch.object(
        ordinary_runtime,
        "create_device_anchor",
        side_effect=AssertionError("refused train-step loaded device state"),
    ):
        report = _run(step_dir, document)
    # Then: train-step fails closed with exit 2 and the shared session-train control message.
    assert report.exit_code == 2 and not report.outputs and report.error is not None
    assert report.error.message == "train_sequence_control is admitted only for session train"
