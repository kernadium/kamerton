"""Cyclic train_sequence_control session parity and refusals for python_triton (CPU seam)."""

import hashlib
import json
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.request_records import parse_request
from kamerton_python_shared.runner.ordinary_session import PreparedSession, serve_session
from kamerton_python_shared.runner.session_wire import SessionError, SessionOpen, read_frame

from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.runner import ordinary_session
from kamerton_triton.runner._ordinary_errors import ForwardRequestError
from kamerton_triton.runner._ordinary_execution import output_record
from kamerton_triton.runner._ordinary_publication import ForwardPublication
from kamerton_triton.runner.training import (
    _train_sequence_execution,
    _train_sequence_inputs,
    ordinary_train,
)
from kamerton_triton.runner.training._train_inputs import authenticate_training_material
from kamerton_triton.runner.training._train_sequence_admission import admit_train
from kamerton_triton.runner.training._train_sequence_execution import execute_training_sequence
from kamerton_triton.runner.training._train_sequence_inputs import authenticate_train_sequence
from tests.runner.ordinary.train.ordinary_train_sequence_test_support import (
    assert_failed_train,
    execute_train_document,
    forbid_train_execution,
    sequence_from_step,
    synthetic_producer_facts,
)
from tests.runner.ordinary.train.test_ordinary_train_sequence_contract import (
    _prepared_training_documents,
)

_NONCE = "0123456789abcdef0123456789abcdef"


def _wire(frame: dict[str, object]) -> bytes:
    body = rfc8785.dumps(cast(Any, frame))
    return len(body).to_bytes(4, "big") + body


def _session_stream(document: dict[str, Any], work_limit: int, counts: tuple[int, ...]) -> BytesIO:
    frames = [
        _wire(
            {
                "kind": "open",
                "request": document,
                "sequence": 0,
                "session_id": _NONCE,
                "session_work_limit": work_limit,
            }
        ),
        *(
            _wire({"kind": "run", "sequence": idx, "work_count": count})
            for idx, count in enumerate(counts, start=1)
        ),
        _wire({"kind": "finish", "sequence": len(counts) + 1}),
    ]
    return BytesIO(b"".join(frames))


def _triton_cyclic_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, step_count: int
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    base_doc, single, _programs = _prepared_training_documents(
        tmp_path, monkeypatch, (NumericDataType.BF16, OptimizerVariant.ADAMW32), False, False
    )
    monkeypatch.setattr(ordinary_session, "_source", lambda _directory: {"test_source": "fixed"})
    monkeypatch.setattr(ordinary_session, "producer_facts", synthetic_producer_facts)
    cyclic_doc = _attach_cyclic_control(tmp_path, base_doc, pair_count=2, step_count=step_count)
    return base_doc, single, cyclic_doc


def _attach_cyclic_control(
    directory: Path, document: dict[str, Any], *, pair_count: int, step_count: int
) -> dict[str, Any]:
    trimmed: dict[str, Any] = cast(dict[str, Any], json.loads(json.dumps(document)))
    kept_steps = {
        f"step_{ordinal:08d}_{role}"
        for ordinal in range(pair_count)
        for role in ("input", "target")
    }
    trimmed["inputs"] = [
        item
        for item in trimmed["inputs"]
        if not item["name"].startswith("step_") or item["name"] in kept_steps
    ]
    payload = rfc8785.dumps(
        {"schema": "kamerton.train-sequence-control/v1", "step_count": step_count}
    )
    control_path = directory / f"train-control-{step_count}.json"
    control_path.write_bytes(payload)
    trimmed["inputs"].append(
        {
            "name": "train_sequence_control",
            "contract_id": "kamerton:engine_protocol:1.0",
            "media_type": "application/json",
            "path": control_path.name,
            "byte_count": str(len(payload)),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    )
    return trimmed


def _unrolled_triton_reference(
    directory: Path, single: dict[str, Any], source_doc: dict[str, Any], total_steps: int
) -> tuple[dict[Path, bytes], list[dict[str, object]]]:
    by_name = {item["name"]: item for item in source_doc["inputs"]}
    unrolled = sequence_from_step(single, count=total_steps)
    for item in unrolled["inputs"]:
        name = str(item["name"])
        if name.startswith("step_"):
            ordinal, role = int(name.split("_")[1]), name.rsplit("_", 1)[1]
            item.update(dict(by_name[f"step_{ordinal % 2:08d}_{role}"], name=name))
    request = parse_request(rfc8785.dumps(unrolled))
    publication = ForwardPublication(
        request.output_directory, directory, directory / "sequence/unrolled-report.json"
    )
    admission = admit_train(request, directory, publication)
    inputs = authenticate_train_sequence(request, admission, directory)
    captured, steps = execute_training_sequence(request, admission, inputs)
    return captured.artifacts, steps


class WhenTritonRunsCyclicTrainSessions:
    def should_match_unrolled_training_and_defer_loss_when_triton_cyclic_session_wraps(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: Two distinct BF16 pairs behind Triton's host-receipt seam and L=10 cyclic control.
        base_doc, single, cyclic_doc = _triton_cyclic_setup(tmp_path, monkeypatch, step_count=10)
        expected_artifacts, expected_steps = _unrolled_triton_reference(
            tmp_path, single, base_doc, 4
        )
        report_path = tmp_path / "sequence/report.json"
        wire_out = BytesIO()
        original_run = _train_sequence_execution.PreparedTraining.run
        wrote_during_run: list[bool] = []

        def observe_run(self: _train_sequence_execution.PreparedTraining, count: int) -> None:
            original_run(self, count)
            wrote_during_run.append(
                report_path.exists() or any(path.exists() for path in expected_artifacts)
            )

        # When: Running two chunks ending on non-zero pair 1 (completed=4) while observing writes.
        cyclic_partial: list[bool] = []

        def prepare_cyclic(opening: SessionOpen) -> PreparedSession:
            prepared = ordinary_session._prepare("train", opening, tmp_path, report_path)
            cyclic_partial.append(prepared.allow_partial_finish)
            return prepared

        with (
            patch.object(
                _train_sequence_execution, "output_record", wraps=output_record
            ) as loss_read,
            patch.object(_train_sequence_execution.PreparedTraining, "run", observe_run),
        ):
            rc = serve_session(_session_stream(cyclic_doc, 10, (1, 3)), wire_out, prepare_cyclic)
        wire_out.seek(0)
        frames = [json.loads(read_frame(wire_out)) for _ in range(4)]
        report = json.loads(report_path.read_bytes())
        # Then: Final outputs match unrolled step 4 on pair 1 with zero mid-RUN files & 1 loss read.
        assert rc == 0 and cyclic_partial == [True] and loss_read.call_count == 1
        assert wrote_during_run == [False, False]
        assert [frame["kind"] for frame in frames] == [
            "ready",
            "completed",
            "completed",
            "finished",
        ]
        assert frames[0]["session_work_limit"] == 10
        assert frames[1]["completed_total_work"] == 1 and frames[3]["completed_total_work"] == 4
        update = report["provenance"]["update_evidence"]
        steps = report["provenance"]["train_steps"]
        assert update["after"]["update_count"] == "4" and len(steps) == 1
        assert steps[0]["step_ordinal"] == "00000001"
        assert steps[0]["input_artifact_identity"] == expected_steps[1]["input_artifact_identity"]
        assert steps[0]["target_artifact_identity"] == expected_steps[1]["target_artifact_identity"]
        assert steps[0]["loss"] == expected_steps[-1]["loss"]
        assert (
            steps[0]["incoming_parameter_generation_id"]
            == expected_steps[-1]["incoming_parameter_generation_id"]
        )
        assert (
            steps[0]["outgoing_parameter_generation_id"]
            == update["after"]["parameter_generation_id"]
        )
        assert all(path.read_bytes() == payload for path, payload in expected_artifacts.items())

    def should_admit_max_step_count_and_join_before_gen_when_triton_finishes_at_one_step(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: Two distinct pairs with L=2_147_483_647 and a single RUN(1)+FINISH wire sequence.
        _base_doc, _single, cyclic_doc = _triton_cyclic_setup(
            tmp_path, monkeypatch, step_count=2_147_483_647
        )
        report_path = tmp_path / "sequence/max-report.json"
        # When: Serving one step under the 31-bit safety limit and finishing immediately.
        exit_code = serve_session(
            _session_stream(cyclic_doc, 2_147_483_647, (1,)),
            BytesIO(),
            lambda opening: ordinary_session._prepare("train", opening, tmp_path, report_path),
        )
        report = json.loads(report_path.read_bytes())
        update = report["provenance"]["update_evidence"]
        steps = report["provenance"]["train_steps"]
        # Then: One-step provenance joins before and after generations cleanly.
        assert exit_code == 0 and update["after"]["update_count"] == "1" and len(steps) == 1
        assert (
            steps[0]["incoming_parameter_generation_id"]
            == update["before"]["parameter_generation_id"]
        )
        assert (
            steps[0]["outgoing_parameter_generation_id"]
            == update["after"]["parameter_generation_id"]
        )

    def should_refuse_one_shot_cyclic_control_and_keep_noncyclic_exact_when_triton_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: Both a cyclic train document and a plain non-cyclic 3-step train document.
        base_doc, _single, cyclic_doc = _triton_cyclic_setup(tmp_path, monkeypatch, step_count=6)
        monkeypatch.setattr(ordinary_train, "execute_training_sequence", forbid_train_execution)
        # When: Running one-shot cyclic train, bad session limit, and non-cyclic early finish.
        one_shot = execute_train_document(tmp_path, cyclic_doc)
        # Then: One-shot cyclic train fails pre-execution with exit 2, and non-cyclic stays exact.
        assert_failed_train(tmp_path, cyclic_doc, one_shot, 2)
        assert one_shot.error is not None and "only for session train" in one_shot.error.message
        with pytest.raises(ForwardRequestError, match="session_work_limit"):
            ordinary_session._prepare(
                "train",
                SessionOpen(rfc8785.dumps(cyclic_doc), _NONCE, 5),
                tmp_path,
                tmp_path / "sequence/bad-limit.json",
            )
        with (
            patch.object(
                _train_sequence_inputs,
                "authenticate_training_material",
                side_effect=lambda *args: replace(
                    authenticate_training_material(*args), update_count=(1 << 64) - 3
                ),
            ),
            pytest.raises(ForwardRequestError, match="overflow UINT64 update_count"),
        ):
            ordinary_session._prepare(
                "train",
                SessionOpen(rfc8785.dumps(cyclic_doc), _NONCE, 6),
                tmp_path,
                tmp_path / "sequence/overflow.json",
            )
        missing_step_doc = json.loads(json.dumps(cyclic_doc))
        for item in missing_step_doc["inputs"]:
            if item["name"] == "step_00000000_input":
                item["path"] = "missing-step-input.tpk"
        precedence_one_shot = ordinary_train.execute_ordinary_train(
            rfc8785.dumps(missing_step_doc),
            tmp_path,
            tmp_path / "sequence/precedence-oneshot.json",
        )
        assert precedence_one_shot.exit_code == 2 and not precedence_one_shot.outputs
        assert (
            precedence_one_shot.error is not None
            and "only for session train" in precedence_one_shot.error.message
        )
        with pytest.raises(ForwardRequestError, match="session_work_limit"):
            ordinary_session._prepare(
                "train",
                SessionOpen(rfc8785.dumps(missing_step_doc), _NONCE, 5),
                tmp_path,
                tmp_path / "sequence/precedence-limit.json",
            )
        noncyclic_partial: list[bool] = []

        def prepare_noncyclic(opening: SessionOpen) -> PreparedSession:
            prepared = ordinary_session._prepare(
                "train", opening, tmp_path, tmp_path / "sequence/noncyclic-early.json"
            )
            noncyclic_partial.append(prepared.allow_partial_finish)
            return prepared

        with pytest.raises(SessionError, match="complete authenticated"):
            serve_session(_session_stream(base_doc, 3, (1,)), BytesIO(), prepare_noncyclic)
        assert noncyclic_partial == [False]
