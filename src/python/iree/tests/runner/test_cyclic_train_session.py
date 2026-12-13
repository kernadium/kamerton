"""Live CPU local-task cyclic train_sequence_control session and refusal tests for python_iree."""

from __future__ import annotations

import json
import subprocess
import sys
from contextlib import AbstractContextManager
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import rfc8785
from kamerton_canonical.configuration import ConfigurationRecord
from kamerton_canonical.runner.protocol.request_records import parse_request
from kamerton_canonical.tensorpack import TensorDType
from kamerton_python_shared.runner.ordinary_session import PreparedSession, serve_session
from kamerton_python_shared.runner.session_wire import SessionError, SessionOpen
from runner.test_runner_cli import (
    _decode_session_frames,
    _encode_session_frame,
    _protocol_request,
    _run_init_fixture,
    _run_protocol,
    _small_config,
    _subprocess_env,
    _tensorpack_bytes,
    _write_file,
    _write_session_source_binding,
)

from kamerton_iree.engine.jax_exported.session import ExportedResidentSession
from kamerton_iree.runner import ordinary_session, ordinary_state_codec
from kamerton_iree.runner.ordinary_admission import (
    AdmittedRequest,
    AuthenticatedSource,
    admit_configuration,
)
from kamerton_iree.runner.ordinary_identity import current_producer_facts
from kamerton_iree.runner.ordinary_lifecycle import PreparedExportedTraining
from kamerton_iree.runner.ordinary_route import GraphAdmissionError, private_route_expectation
from kamerton_iree.runner.ordinary_state_codec import prepare_training_inputs

_SESSION_ID = "0123456789abcdef0123456789abcdef"
_TPK = {
    "contract_id": "kamerton:tensorpack:1.0",
    "media_type": "application/vnd.kamerton.tensorpack.v1",
}
_PROTO_JSON = {"contract_id": "kamerton:engine_protocol:1.0", "media_type": "application/json"}
_STATE_OUTPUT_FILES = ("next-params.tpk", "next-opt.tpk", "next-opt.json", "next-ledger.json")
_STATE_OUTPUT_DECLS: tuple[dict[str, str], ...] = (
    {"name": "next_parameters", "path": "outputs/next-params.tpk", **_TPK},
    {"name": "next_optimizer_state_tensorpack", "path": "outputs/next-opt.tpk", **_TPK},
    {
        "name": "next_optimizer_state",
        "path": "outputs/next-opt.json",
        "contract_id": "kamerton:optimizer_state:1.0",
        "media_type": "application/json",
    },
    {
        "name": "next_neuron_reset_ledger",
        "path": "outputs/next-ledger.json",
        "contract_id": "kamerton:optimizer_state:1.0",
        "media_type": "application/json",
    },
)


def _base_state_inputs(init_dir: Path, train_dir: Path) -> list[dict[str, str]]:
    copied = (
        ("parameters", "params.tpk", _TPK),
        ("optimizer_state_tensorpack", "opt-state.tpk", _TPK),
        (
            "optimizer_state",
            "opt-state.json",
            {"contract_id": "kamerton:optimizer_state:1.0", "media_type": "application/json"},
        ),
        (
            "neuron_reset_ledger",
            "ledger.json",
            {"contract_id": "kamerton:optimizer_state:1.0", "media_type": "application/json"},
        ),
        (
            "initialization_record",
            "init-record.json",
            {"contract_id": "kamerton:initialization:1.0", "media_type": "application/json"},
        ),
    )
    inputs = [
        {
            "name": role,
            **fmt,
            **_write_file(train_dir, name, (init_dir / "outputs" / name).read_bytes()),
        }
        for role, name, fmt in copied
    ]
    freeze_meta = _write_file(train_dir, "freeze.json", b'{"frozen_cohort_ordinals":[]}')
    inputs.append({"name": "freeze_selection", **_PROTO_JSON, **freeze_meta})
    return inputs


def _write_train_request(
    init_dir: Path,
    train_dir: Path,
    *,
    pair_specs: tuple[tuple[float, float], ...],
    step_count: int | None,
) -> Path:
    train_dir.mkdir(parents=True, exist_ok=True)
    inputs = _base_state_inputs(init_dir, train_dir)
    if step_count is not None:
        control_bytes = rfc8785.dumps(
            {"schema": "kamerton.train-sequence-control/v1", "step_count": step_count}
        )
        control_meta = _write_file(train_dir, "train_sequence_control.json", control_bytes)
        inputs.append({"name": "train_sequence_control", **_PROTO_JSON, **control_meta})
    for ordinal, (in_val, tgt_val) in enumerate(pair_specs):
        in_meta = _write_file(
            train_dir,
            f"in_{ordinal}.tpk",
            _tensorpack_bytes("input", np.full((2, 4), in_val, dtype=np.float32), TensorDType.FP32),
        )
        tgt_meta = _write_file(
            train_dir,
            f"tgt_{ordinal}.tpk",
            _tensorpack_bytes(
                "target", np.full((2, 2), tgt_val, dtype=np.float32), TensorDType.FP32
            ),
        )
        inputs.append({"name": f"step_{ordinal:08d}_input", **_TPK, **in_meta})
        inputs.append({"name": f"step_{ordinal:08d}_target", **_TPK, **tgt_meta})
    request_bytes = _protocol_request(
        "iree-train-cyclic",
        "train",
        configuration=_small_config(with_loss=True, with_optimizer=True),
        inputs=inputs,
        expected_outputs=list(_STATE_OUTPUT_DECLS),
    )
    req_path = train_dir / "request.json"
    req_path.write_bytes(request_bytes)
    return req_path


def _wire_frames(req_path: Path, limit: int, run_counts: tuple[int, ...]) -> bytes:
    request_obj: dict[str, Any] = json.loads(req_path.read_bytes())
    parts = [
        _encode_session_frame(
            {
                "kind": "open",
                "request": request_obj,
                "sequence": 0,
                "session_id": _SESSION_ID,
                "session_work_limit": limit,
            }
        ),
        *(
            _encode_session_frame({"kind": "run", "sequence": idx, "work_count": count})
            for idx, count in enumerate(run_counts, start=1)
        ),
        _encode_session_frame({"kind": "finish", "sequence": len(run_counts) + 1}),
    ]
    return b"".join(parts)


def test_should_execute_cyclic_train_session_and_match_unrolled_when_cpu_runs(
    tmp_path: Path,
) -> None:
    # Given: CPU local-task state, K=2 distinct pairs, L=6 control, and unrolled 4-step ref.
    init_dir = _run_init_fixture(tmp_path)
    pairs = ((0.25, 0.5), (-0.5, 0.125))
    cyclic_dir = (tmp_path / "cyclic_session").resolve()
    cyclic_req_path = _write_train_request(init_dir, cyclic_dir, pair_specs=pairs, step_count=6)
    unrolled_dir = (tmp_path / "unrolled").resolve()
    unrolled_req_path = _write_train_request(
        init_dir, unrolled_dir, pair_specs=(pairs[0], pairs[1], pairs[0], pairs[1]), step_count=None
    )
    unrolled_rc, unrolled_report = _run_protocol(
        "train", unrolled_req_path, unrolled_dir / "outputs/report.json"
    )
    assert unrolled_rc == 0, unrolled_report

    # When: Driving `train --session` over binary wire frames with RUN(1), RUN(3), FINISH (pair 1).
    binding_ref = _write_session_source_binding(cyclic_dir)
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "kamerton_iree.runner",
            "train",
            "--session",
            "--report",
            str(cyclic_dir / "outputs/report.json"),
        ],
        cwd=cyclic_dir,
        input=_wire_frames(cyclic_req_path, 6, (1, 3)),
        env={**_subprocess_env(), "KAMERTON_SOURCE_BINDING_REFERENCE": binding_ref},
        capture_output=True,
        timeout=180,
        check=False,
    )

    # Then: All four outputs and non-zero pair 1 provenance match unrolled step 4 bit-for-bit.
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    frames = _decode_session_frames(proc.stdout)
    assert [frame["kind"] for frame in frames] == ["ready", "completed", "completed", "finished"]
    assert frames[0]["session_work_limit"] == 6
    assert frames[1]["completed_total_work"] == 1 and frames[3]["completed_total_work"] == 4
    report = json.loads((cyclic_dir / "outputs/report.json").read_text(encoding="utf-8"))
    assert report["status"] == "success"
    update = report["provenance"]["update_evidence"]
    steps = report["provenance"]["train_steps"]
    unrolled_steps = unrolled_report["provenance"]["train_steps"]
    assert update["after"]["update_count"] == "4" and len(steps) == 1
    assert steps[0]["step_ordinal"] == "00000001"
    assert steps[0]["input_artifact_identity"] == unrolled_steps[1]["input_artifact_identity"]
    assert steps[0]["target_artifact_identity"] == unrolled_steps[1]["target_artifact_identity"]
    assert steps[0]["loss"] == unrolled_steps[-1]["loss"]
    assert (
        steps[0]["incoming_parameter_generation_id"]
        == unrolled_steps[-1]["incoming_parameter_generation_id"]
    )
    assert (
        steps[0]["outgoing_parameter_generation_id"] == update["after"]["parameter_generation_id"]
    )
    for filename in _STATE_OUTPUT_FILES:
        assert (cyclic_dir / "outputs" / filename).read_bytes() == (
            unrolled_dir / "outputs" / filename
        ).read_bytes()


def test_should_defer_loss_avoid_mid_run_files_and_join_max_limit_when_cyclic_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: PreparedExportedTraining on CPU local-task with K=2 pairs, L=6 and L=2^31-1.
    init_dir = _run_init_fixture(tmp_path)
    cyclic_dir = (tmp_path / "cyclic_direct").resolve()
    cyclic_req_path = _write_train_request(
        init_dir, cyclic_dir, pair_specs=((0.25, 0.5), (-0.5, 0.125)), step_count=6
    )
    payload = cyclic_req_path.read_bytes()
    parsed = parse_request(payload)
    admitted = admit_configuration(payload, "train", private_route_expectation(parsed))
    inputs = prepare_training_inputs(
        admitted, cyclic_dir, current_producer_facts(), session_work_limit=6
    )
    # When: Running 2 steps (ending on pair 1) before finish_session, then L=2^31-1 RUN(1).
    with (
        patch.object(
            ExportedResidentSession,
            "step_train_resident",
            autospec=True,
            side_effect=ExportedResidentSession.step_train_resident,
        ) as resident_calls,
        patch.object(
            ExportedResidentSession,
            "read_last_loss",
            autospec=True,
            side_effect=ExportedResidentSession.read_last_loss,
        ) as loss_reads,
        PreparedExportedTraining(inputs) as prepared,
    ):
        prepared.run(2)
        during_run_reads = loss_reads.call_count
        wrote_during_run = (cyclic_dir / "outputs").exists()
        capture = prepared.finish_session()
    with pytest.raises(RuntimeError, match="prepared IREE training is closed or finalized"):
        prepared.run(1)
    max_dir = (tmp_path / "cyclic_max").resolve()
    max_req = _write_train_request(
        init_dir,
        max_dir,
        pair_specs=((0.25, 0.5), (-0.5, 0.125)),
        step_count=2_147_483_647,
    )
    monkeypatch.setattr(ordinary_session, "_source", lambda _dir: {"source": "fixed"})
    max_report_path = max_dir / "outputs/max-report.json"
    cyclic_partial: list[bool] = []

    def prepare_cyclic(opening: SessionOpen) -> PreparedSession:
        bound = ordinary_session._prepare("train", opening, max_dir, max_report_path)
        cyclic_partial.append(bound.allow_partial_finish)
        return bound

    max_rc = serve_session(
        BytesIO(_wire_frames(max_req, 2_147_483_647, (1,))), BytesIO(), prepare_cyclic
    )
    max_report = json.loads(max_report_path.read_bytes())
    max_update = max_report["provenance"]["update_evidence"]
    max_steps = max_report["provenance"]["train_steps"]
    # Then: Loss readback is deferred, zero mid-RUN files appear, and L=2^31-1 joins step 1 cleanly.
    assert resident_calls.call_count == 2 and during_run_reads == 0 and not wrote_during_run
    assert loss_reads.call_count == 1 and capture.after_update_count == 2
    assert len(capture.train_steps) == 1 and capture.train_steps[0]["step_ordinal"] == "00000001"
    assert max_rc == 0 and cyclic_partial == [True] and max_update["after"]["update_count"] == "1"
    assert len(max_steps) == 1
    assert (
        max_steps[0]["incoming_parameter_generation_id"]
        == max_update["before"]["parameter_generation_id"]
    )
    assert (
        max_steps[0]["outgoing_parameter_generation_id"]
        == max_update["after"]["parameter_generation_id"]
    )


def _patch_previous_updates(previous_updates: int) -> AbstractContextManager[object]:
    real_decode = ordinary_state_codec._decode_state_and_freeze

    def _decode(
        configuration: ConfigurationRecord, sources: dict[str, AuthenticatedSource]
    ) -> tuple[object, ...]:
        desc, _prev, recs, arrays, act = real_decode(configuration, sources)
        return desc, previous_updates, recs, arrays, act

    return patch.object(ordinary_state_codec, "_decode_state_and_freeze", _decode)


def _admit_verb(raw: bytes, verb: str) -> AdmittedRequest:
    return admit_configuration(raw, verb, private_route_expectation(parse_request(raw)))


def test_should_refuse_invalid_cyclic_zero_finish_and_u64_overflow_when_iree_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Cyclic and one-shot IREE train requests for refusal, zero-FINISH, and UINT64 overflow.
    init_dir = _run_init_fixture(tmp_path)
    bad_dir = (tmp_path / "bad_cyclic").resolve()
    req_path = _write_train_request(
        init_dir, bad_dir, pair_specs=((0.25, 0.5), (-0.5, 0.125)), step_count=4
    )
    oneshot_dir = (tmp_path / "oneshot_overflow").resolve()
    oneshot_req = _write_train_request(
        init_dir, oneshot_dir, pair_specs=((0.25, 0.5), (-0.5, 0.125)), step_count=None
    )
    # When: Running one-shot cyclic, wrong session limit, zero-step FINISH, and UINT64 overflows.
    rc, report = _run_protocol("train", req_path, bad_dir / "outputs/oneshot-report.json")
    binding_ref = _write_session_source_binding(bad_dir)
    sess_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "kamerton_iree.runner",
            "train",
            "--session",
            "--report",
            str(bad_dir / "outputs/session-report.json"),
        ],
        cwd=bad_dir,
        input=_encode_session_frame(
            {
                "kind": "open",
                "request": json.loads(req_path.read_bytes()),
                "sequence": 0,
                "session_id": _SESSION_ID,
                "session_work_limit": 5,
            }
        ),
        env={**_subprocess_env(), "KAMERTON_SOURCE_BINDING_REFERENCE": binding_ref},
        capture_output=True,
        timeout=180,
        check=False,
    )
    monkeypatch.setattr(ordinary_session, "_source", lambda _dir: {"source": "fixed"})
    with pytest.raises(SessionError, match="positive completed prefix"):
        serve_session(
            BytesIO(_wire_frames(req_path, 4, ())),
            BytesIO(),
            lambda opening: ordinary_session._prepare(
                "train", opening, bad_dir, bad_dir / "outputs/zero-finish.json"
            ),
        )
    with (
        _patch_previous_updates((1 << 64) - 3),
        pytest.raises(GraphAdmissionError, match="overflow UINT64 update_count"),
    ):
        prepare_training_inputs(
            _admit_verb(req_path.read_bytes(), "train"),
            bad_dir,
            current_producer_facts(),
            session_work_limit=4,
        )
    with (
        _patch_previous_updates((1 << 64) - 1),
        pytest.raises(GraphAdmissionError, match="overflow UINT64 update_count"),
    ):
        prepare_training_inputs(
            _admit_verb(oneshot_req.read_bytes(), "train"),
            oneshot_dir,
            current_producer_facts(),
        )
    # Then: Every refusal fails closed with exit 2 and publishes zero next-state artifacts.
    assert (
        rc == 2 and report["status"] == "usage_or_configuration_error" and report["outputs"] == []
    )
    assert "only for session train" in report["error"]["message"]
    assert sess_proc.returncode == 2
    sess_report = json.loads((bad_dir / "outputs/session-report.json").read_text(encoding="utf-8"))
    assert sess_report["status"] == "usage_or_configuration_error" and sess_report["outputs"] == []
    assert "session_work_limit" in sess_report["error"]["message"]


def _build_step_and_apply_requests(
    init_dir: Path, tmp_path: Path
) -> tuple[tuple[Path, bytes, bytes], tuple[Path, bytes]]:
    cfg = _small_config(with_loss=True, with_optimizer=True)
    step_dir = (tmp_path / "step_overflow").resolve()
    step_dir.mkdir()
    step_inputs = _base_state_inputs(init_dir, step_dir)
    in_meta = _write_file(
        step_dir,
        "in.tpk",
        _tensorpack_bytes("input", np.full((2, 4), 0.25, dtype=np.float32), TensorDType.FP32),
    )
    tgt_meta = _write_file(
        step_dir,
        "tgt.tpk",
        _tensorpack_bytes("target", np.full((2, 2), 0.5, dtype=np.float32), TensorDType.FP32),
    )
    ctrl_bytes = rfc8785.dumps({"schema": "kamerton.train-sequence-control/v1", "step_count": 4})
    ctrl_meta = _write_file(step_dir, "ctrl.json", ctrl_bytes)
    step_outs = [
        {"name": "output", "path": "outputs/output.tpk", **_TPK},
        {"name": "backward_output", "path": "outputs/backward-output.tpk", **_TPK},
        {"name": "gradient_snapshot", "path": "outputs/gradients.tpk", **_TPK},
        *_STATE_OUTPUT_DECLS,
    ]
    base_step_in = [
        *step_inputs,
        {"name": "input", **_TPK, **in_meta},
        {"name": "target", **_TPK, **tgt_meta},
    ]
    step_req = _protocol_request(
        "iree-step-overflow",
        "train-step",
        configuration=cfg,
        inputs=base_step_in,
        expected_outputs=step_outs,
    )
    step_with_ctrl = _protocol_request(
        "iree-step-ctrl",
        "train-step",
        configuration=cfg,
        inputs=[*base_step_in, {"name": "train_sequence_control", **_PROTO_JSON, **ctrl_meta}],
        expected_outputs=step_outs,
    )
    apply_dir = (tmp_path / "apply_overflow").resolve()
    apply_dir.mkdir()
    apply_inputs = _base_state_inputs(init_dir, apply_dir)
    grad_meta = _write_file(apply_dir, "grad.tpk", b"dummy")
    grad_rep_meta = _write_file(apply_dir, "grad-rep.json", b"{}")
    apply_req = _protocol_request(
        "iree-apply-overflow",
        "apply-optimizer",
        configuration=cfg,
        inputs=[
            *apply_inputs,
            {"name": "gradient_snapshot", **_TPK, **grad_meta},
            {"name": "gradient_snapshot_report", **_PROTO_JSON, **grad_rep_meta},
        ],
        expected_outputs=list(_STATE_OUTPUT_DECLS),
    )
    return (step_dir, step_req, step_with_ctrl), (apply_dir, apply_req)


def test_should_refuse_non_train_control_precedence_and_step_apply_overflow_when_iree_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: train-step, apply-optimizer, non-cyclic train, and missing-tensor cyclic requests.
    init_dir = _run_init_fixture(tmp_path)
    (step_dir, step_req, step_with_ctrl), (apply_dir, apply_req) = _build_step_and_apply_requests(
        init_dir, tmp_path
    )
    prec_dir = (tmp_path / "precedence").resolve()
    prec_req_path = _write_train_request(
        init_dir, prec_dir, pair_specs=((0.25, 0.5), (-0.5, 0.125)), step_count=4
    )
    (prec_dir / "in_0.tpk").unlink()
    linear_dir = (tmp_path / "linear_partial").resolve()
    linear_req_path = _write_train_request(
        init_dir, linear_dir, pair_specs=((0.25, 0.5), (-0.5, 0.125)), step_count=None
    )
    monkeypatch.setattr(ordinary_session, "_source", lambda _dir: {"source": "fixed"})
    noncyclic_partial: list[bool] = []

    def prepare_linear(opening: SessionOpen) -> PreparedSession:
        bound = ordinary_session._prepare(
            "train", opening, linear_dir, linear_dir / "outputs/linear-early.json"
        )
        noncyclic_partial.append(bound.allow_partial_finish)
        return bound

    # When: Probing non-train control, missing-tensor control precedence, linear session & overflow.
    with pytest.raises(SessionError, match="complete authenticated"):
        serve_session(BytesIO(_wire_frames(linear_req_path, 2, ())), BytesIO(), prepare_linear)
    assert noncyclic_partial == [False]
    with pytest.raises(GraphAdmissionError, match="only for session train"):
        prepare_training_inputs(
            _admit_verb(step_with_ctrl, "train-step"), step_dir, current_producer_facts()
        )
    with pytest.raises(GraphAdmissionError, match="session_work_limit"):
        prepare_training_inputs(
            _admit_verb(prec_req_path.read_bytes(), "train"),
            prec_dir,
            current_producer_facts(),
            session_work_limit=5,
        )
    # Then: Both train-step and apply-optimizer refuse UINT64 overflow before publish.
    with (
        _patch_previous_updates((1 << 64) - 1),
        patch.object(
            ordinary_state_codec,
            "authenticate_apply_state_and_gradients",
            lambda _adm, _src, dec, _facts: (dec.parameters, {}),
        ),
    ):
        for raw, verb, work_dir in (
            (step_req, "train-step", step_dir),
            (apply_req, "apply-optimizer", apply_dir),
        ):
            with pytest.raises(GraphAdmissionError, match="overflow UINT64 update_count"):
                prepare_training_inputs(_admit_verb(raw, verb), work_dir, current_producer_facts())
