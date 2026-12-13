"""Shared cyclic train_sequence_control admission and positive-prefix session control tests."""

import hashlib
import json
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    RequestedExecution,
    RequestOutputDeclaration,
)
from kamerton_python_shared.runner import ordinary_session as family_session
from kamerton_python_shared.runner.ordinary_session import BoundSession, serve_session
from kamerton_python_shared.runner.session_wire import SessionError, SessionOpen, read_frame
from kamerton_python_shared.training.train_sequence import (
    CyclicTrainSequenceTracker,
    LinearTrainSequenceTracker,
    parse_train_step_count,
    require_update_count_bound,
    train_sequence_roles,
    train_step_record,
)

from tests.runner.ordinary.session_test_support import (
    REQUEST,
    SESSION_ID,
    PreparedOperation,
    session_input,
)

_TENSORPACK = ("kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1")
_PROTOCOL_JSON = ("kamerton:engine_protocol:1.0", "application/json")


def _ref(
    name: str,
    digest: str,
    *,
    formats: tuple[str, str] = _TENSORPACK,
    byte_count: str = "16",
) -> RequestArtifactReference:
    return RequestArtifactReference(
        name=name,
        contract_id=formats[0],
        media_type=formats[1],
        path=f"{name}.bin",
        byte_count=byte_count,
        sha256=digest,
    )


def _train_request(
    pairs: int,
    *,
    with_control: bool = True,
    control_formats: tuple[str, str] = _PROTOCOL_JSON,
    pair_mode: str = "distinct",
) -> ParsedRequest:
    shared_inputs = [
        _ref("parameters", "a" * 64),
        _ref("optimizer_state_tensorpack", "b" * 64),
        _ref(
            "optimizer_state",
            "c" * 64,
            formats=("kamerton:optimizer_state:1.0", "application/json"),
        ),
        _ref(
            "neuron_reset_ledger",
            "d" * 64,
            formats=("kamerton:neuron_reset_ledger:1.0", "application/json"),
        ),
        _ref("initialization_record", "e" * 64, formats=_PROTOCOL_JSON),
        _ref("freeze_selection", "f" * 64, formats=_PROTOCOL_JSON),
    ]
    if with_control:
        shared_inputs.append(_ref("train_sequence_control", "1" * 64, formats=control_formats))
    for ordinal in range(pairs):
        in_hex = f"{0 if pair_mode == 'shared-input' else ordinal:064x}"
        tgt_hex = f"{ordinal + 10000:064x}"
        if pair_mode == "duplicate" and ordinal == pairs - 1:
            in_hex = f"{0:064x}"
            tgt_hex = f"{10000:064x}"
        shared_inputs.append(_ref(f"step_{ordinal:08d}_input", in_hex))
        shared_inputs.append(_ref(f"step_{ordinal:08d}_target", tgt_hex))
    outputs = tuple(
        RequestOutputDeclaration(
            name=name, contract_id=formats[0], media_type=formats[1], path=f"out/{name}"
        )
        for name, formats in (
            ("next_parameters", _TENSORPACK),
            ("next_optimizer_state_tensorpack", _TENSORPACK),
            ("next_optimizer_state", ("kamerton:optimizer_state:1.0", "application/json")),
            (
                "next_neuron_reset_ledger",
                ("kamerton:neuron_reset_ledger:1.0", "application/json"),
            ),
        )
    )
    execution = RequestedExecution(
        engine_id="python_triton",
        backend_id="gpu_triton",
        provider_id="project_owned_triton",
        configuration_id="cfg",
        target_id="gpu",
        device_id="hip_gpu0",
        master_dtype="fp32",
        compute_dtype="bf16",
        accumulation_dtype="fp32",
        storage_dtype="bf16",
        materialization_permission="none",
    )
    return ParsedRequest(
        contract_id="kamerton:engine_protocol:1.0",
        request_id="cyclic-req",
        verb="train",
        output_directory="out",
        requested_execution=execution,
        allow_substitution=False,
        configuration_json=b"{}",
        configuration_is_object=True,
        inputs=tuple(shared_inputs),
        expected_outputs=outputs,
        canonical_json=b"{}",
        request_sha256="0" * 64,
    )


class WhenCyclicTrainControlIsAdmitted:
    def should_admit_cyclic_train_roles_and_step_count_when_session_control_is_canonical(
        self,
    ) -> None:
        # Given: Cyclic train sharing one input across distinct targets and canonical control JSON.
        request = _train_request(2, with_control=True, pair_mode="shared-input")
        payload = rfc8785.dumps(
            {"schema": "kamerton.train-sequence-control/v1", "step_count": 2_147_483_647}
        )
        # When: Shared train role admission, count parsing, and step-record projection execute.
        roles = train_sequence_roles(request, session_work_limit=2_147_483_647)
        max_k_roles = train_sequence_roles(
            _train_request(2045, with_control=True), session_work_limit=2045
        )
        step_count = parse_train_step_count(
            payload, len(roles.pairs), session_work_limit=2_147_483_647
        )
        record = train_step_record(
            0,
            roles.pairs[0],
            0.5,
            incoming_generation="1" * 64,
            outgoing_generation="2" * 64,
        )
        # Then: Distinct 4-tuple pairs, K=2045, safety maximum, and closed step fields are accepted.
        assert roles.cyclic and roles.control is not None
        assert roles.control.session_work_limit == 2_147_483_647
        assert len(roles.pairs) == 2 and len(max_k_roles.pairs) == 2045
        assert step_count == 2_147_483_647
        assert record["step_ordinal"] == "00000000" and record["loss"] == 0.5
        assert record["incoming_parameter_generation_id"] == "1" * 64
        assert record["outgoing_parameter_generation_id"] == "2" * 64
        require_update_count_bound((1 << 64) - 3, 2)
        with pytest.raises(ValueError, match="update sequence would overflow UINT64"):
            require_update_count_bound((1 << 64) - 3, 3)
        with pytest.raises(ValueError, match="session_work_limit"):
            parse_train_step_count(payload, len(roles.pairs), session_work_limit=4)

    @pytest.mark.parametrize(
        ("payload", "pair_count"),
        (
            pytest.param(b"not-json", 1, id="malformed-json"),
            pytest.param(b"[" * 2000 + b"]" * 2000, 1, id="deep-nesting-recursion"),
            pytest.param(
                b'{"schema": "kamerton.train-sequence-control/v1", "step_count": 2}',
                1,
                id="noncanonical-space",
            ),
            pytest.param(
                b'{"step_count":2,"schema":"kamerton.train-sequence-control/v1"}',
                1,
                id="noncanonical-order",
            ),
            pytest.param(
                b'{"schema":"kamerton.train-sequence-control/v1","step_count":2,"step_count":2}',
                1,
                id="duplicate-key",
            ),
            pytest.param(
                b'{"schema":"kamerton.train-sequence-control/v1","step_count":2,"extra":1}',
                1,
                id="unknown-field",
            ),
            pytest.param(
                b'{"schema":"kamerton.forward-sequence-control/v1","step_count":2}',
                1,
                id="wrong-schema",
            ),
            pytest.param(
                b'{"schema":"kamerton.train-sequence-control/v1","step_count":true}',
                1,
                id="bool-count",
            ),
            pytest.param(
                b'{"schema":"kamerton.train-sequence-control/v1","step_count":2.0}',
                1,
                id="float-count",
            ),
            pytest.param(
                b'{"schema":"kamerton.train-sequence-control/v1","step_count":1}',
                2,
                id="below-pair-count",
            ),
            pytest.param(
                rfc8785.dumps(
                    {"schema": "kamerton.train-sequence-control/v1", "step_count": 2_147_483_648}
                ),
                1,
                id="above-safety-bound",
            ),
        ),
    )
    def should_refuse_invalid_train_control_payload_when_malformed_or_out_of_bounds(
        self, payload: bytes, pair_count: int
    ) -> None:
        # Given: One invalid or out-of-range train_sequence_control JSON payload.
        raw_bytes = payload
        # When: Shared train step-count admission parses the payload with a required limit.
        with pytest.raises(ValueError, match="train control requires") as caught:
            parse_train_step_count(raw_bytes, pair_count, session_work_limit=pair_count)
        # Then: Schema/bounds refusal precedes session_work_limit checks for every bad input.
        assert "train control requires" in str(caught.value)

    def should_refuse_cyclic_roles_when_one_shot_repeated_pair_bad_media_or_over_limit(
        self,
    ) -> None:
        # Given: Cyclic train requests violating session, distinct-pair, media-type, or K bounds.
        one_shot = _train_request(2, with_control=True)
        repeated = _train_request(2, with_control=True, pair_mode="duplicate")
        bad_media = _train_request(
            2, with_control=True, control_formats=("kamerton:engine_protocol:1.0", "text/plain")
        )
        over_limit = _train_request(2046, with_control=True)
        dup_control = replace(
            one_shot,
            inputs=(
                *one_shot.inputs,
                _ref("train_sequence_control", "2" * 64, formats=_PROTOCOL_JSON),
            ),
        )
        # When: Shared train role admission inspects each invalid request.
        errors: list[str] = []
        for request, work_limit, expected_reason in (
            (one_shot, None, "only for session train"),
            (repeated, 4, "distinct input/target"),
            (bad_media, 4, "protocol JSON identity"),
            (over_limit, 2046, "resource bound exceeded"),
            (dup_control, 4, "must be unique"),
        ):
            with pytest.raises(ValueError, match=expected_reason) as caught:
                train_sequence_roles(request, session_work_limit=work_limit)
            errors.append(str(caught.value))
        # Then: Every violation is refused with its exact reason before opening any artifact bytes.
        assert "only for session train" in errors[0]
        assert "distinct input/target" in errors[1]
        assert "protocol JSON identity" in errors[2]
        assert "resource bound exceeded" in errors[3]
        assert "must be unique" in errors[4]

    def should_enforce_cyclic_train_session_bounds_and_partial_finish_when_served(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: A cyclic train request opening and a BoundSession with allow_partial_finish=True.
        cyclic_req = _train_request(2, with_control=True)
        monkeypatch.setattr(family_session, "parse_request", Mock(return_value=cyclic_req))
        with pytest.raises(ValueError, match="safety bound"):
            family_session.parse_session_request(
                SessionOpen(REQUEST, SESSION_ID, 2_147_483_648),
                "train",
                ValueError,
            )
        report_path = tmp_path / "report.json"
        payload = rfc8785.dumps({"status": "success"})
        operation = Mock(work_limit=2_147_483_647, completed_work=0)

        def advance(count: int) -> None:
            operation.completed_work += count

        operation.run.side_effect = advance
        operation.finish_session.return_value = "cyclic-done"
        source: dict[str, object] = {"source_tree": "a" * 40}

        def publish(result: str) -> None:
            assert result == "cyclic-done"
            report_path.write_bytes(payload)

        bound = BoundSession(
            operation,
            source,
            lambda: dict(source),
            publish,
            report_path,
            tmp_path,
            finalize=operation.finish_session,
            allow_partial_finish=True,
        )
        outgoing = BytesIO()
        incoming = session_input(
            ({"kind": "run", "sequence": 1, "work_count": 1}, {"kind": "finish", "sequence": 2}),
            count=2_147_483_647,
        )
        # When: The shared loop serves one cyclic step followed by early FINISH below the maximum.
        assert serve_session(incoming, outgoing, lambda _opening: bound) == 0
        outgoing.seek(0)
        ready, completed, finished = (json.loads(read_frame(outgoing)) for _ in range(3))
        # Then: READY keeps the declared limit, early FINISH succeeds, and non-cyclic stays exact.
        assert ready["session_work_limit"] == 2_147_483_647
        assert completed["completed_total_work"] == finished["completed_total_work"] == 1
        assert finished["report"]["sha256"] == hashlib.sha256(payload).hexdigest()
        operation.finish_session.assert_called_once_with()
        operation.finish.assert_not_called()
        with pytest.raises(SessionError, match="positive completed prefix"):
            serve_session(
                session_input(({"kind": "finish", "sequence": 1},), count=4),
                BytesIO(),
                lambda _opening: BoundSession(
                    Mock(work_limit=4, completed_work=0),
                    source,
                    lambda: dict(source),
                    publish,
                    report_path,
                    tmp_path,
                    finalize=operation.finish_session,
                    allow_partial_finish=True,
                ),
            )
        non_cyclic = PreparedOperation()
        with pytest.raises(SessionError, match="complete authenticated"):
            serve_session(
                session_input(
                    (
                        {"kind": "run", "sequence": 1, "work_count": 1},
                        {"kind": "finish", "sequence": 2},
                    )
                ),
                BytesIO(),
                non_cyclic.prepare,
            )

    def should_enforce_linear_and_cyclic_tracker_boundaries_when_recording_steps(self) -> None:
        # Given: Linear and cyclic trackers with a spy loss reader over two distinct pairs.
        roles = train_sequence_roles(_train_request(2, with_control=True), session_work_limit=4)
        linear_reads: list[float] = []
        cyclic_reads: list[float] = []

        def _read_linear(val: float) -> float:
            linear_reads.append(val)
            return val

        def _read_cyclic(val: float) -> float:
            cyclic_reads.append(val)
            return val

        linear = LinearTrainSequenceTracker(roles.pairs, step_count=2, read_loss=_read_linear)
        cyclic = CyclicTrainSequenceTracker(roles.pairs, step_count=4, read_loss=_read_cyclic)
        # When: Probing constructor bounds, zero-step/partial refusals, and deferred loss reads.
        with pytest.raises(ValueError, match="step_count equal to pair count"):
            LinearTrainSequenceTracker(roles.pairs, step_count=4, read_loss=_read_linear)
        with pytest.raises(ValueError, match="integer K <= L"):
            CyclicTrainSequenceTracker(roles.pairs, step_count=1, read_loss=_read_cyclic)
        with pytest.raises(ValueError, match="positive completed prefix within the step limit"):
            cyclic.require_finalizable(partial=True)
        with pytest.raises(ValueError, match="positive completed prefix within the step limit"):
            cyclic.finalize_steps(outgoing_generation="2" * 64)
        with pytest.raises(ValueError, match="admitted cyclic session"):
            linear.require_finalizable(partial=True)
        with pytest.raises(ValueError, match="complete admitted sequence"):
            linear.require_finalizable(partial=False)
        linear.record_step(0, 0.25, incoming_generation="0" * 64, outgoing_generation="1" * 64)
        cyclic.record_step(0, 0.25, incoming_generation="0" * 64, outgoing_generation="1" * 64)
        cyclic.record_step(1, 0.5, incoming_generation="1" * 64, outgoing_generation="2" * 64)
        # Then: Linear reads immediately on record; cyclic defers reading until finalize_steps.
        assert linear_reads == [0.25] and cyclic_reads == []
        steps = cyclic.finalize_steps(outgoing_generation="2" * 64)
        assert cyclic_reads == [0.5] and len(steps) == 1 and steps[0]["step_ordinal"] == "00000001"
