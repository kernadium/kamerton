"""Unit, refusal, and supervised-worker tests for cyclic train_sequence_control sessions."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest
from benchmark_train_support import create_training_repository
from cyclic_train_session_support import fake_cyclic_engine_source, prepare_cyclic_work_dir
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    descriptor_identity,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_completion import verify_recorded_training
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.ordinary.ordinary_session import SessionState
from kamerton_benchmark.ordinary.ordinary_train import consume_completion
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.session_client import OrdinarySessionClient, SessionDeclaration
from kamerton_benchmark.supervision.session_evidence import read_session_evidence
from kamerton_benchmark.supervision.session_request import require_session_request_work
from kamerton_benchmark.supervision.worker import WorkerClient
from kamerton_benchmark.time_budget.train_sequence_inputs import (
    MAXIMUM_CYCLIC_TRAIN_PAIRS,
    MAXIMUM_SESSION_TRAIN_STEPS,
    TRAIN_SEQUENCE_CONTROL_ROLE,
    train_cycle_steps,
    train_sequence_control,
    validate_train_cycle,
    verify_cyclic_train_work,
)
from ordinary_preparation_support import prepare_training, tiny_profile_reference
from ordinary_session_test_support import SOURCE_BINDING

_BEFORE_GEN = "a" * 64
_PREV_GEN = "b" * 64
_AFTER_GEN = "c" * 64
_NONCE = "0123456789abcdef0123456789abcdef"
_CYCLE_PAIR_COUNT = 2
_COMPLETED_PREFIX_STEPS = 5
_BOUNDED_TIMEOUT_MS = 300_000


def _step_ref(name: str, payload: bytes) -> JsonObject:
    return {
        "name": name,
        "contract_id": "kamerton:tensorpack:1.0",
        "media_type": "application/vnd.kamerton.tensorpack.v1",
        "path": f"inputs/{name}.ktp",
        "byte_count": str(len(payload)),
        "sha256": sha256_bytes(payload),
    }


def _control_ref(step_count: int, cycle_length: int) -> JsonObject:
    payload = train_sequence_control(step_count, cycle_length=cycle_length)
    return {
        "name": TRAIN_SEQUENCE_CONTROL_ROLE,
        "contract_id": "kamerton:engine_protocol:1.0",
        "media_type": "application/json",
        "path": "inputs/train_sequence_control.json",
        "byte_count": str(len(payload)),
        "sha256": sha256_bytes(payload),
    }


def _shared_state_ref(
    name: str, payload: bytes, media_type: str = "application/json"
) -> JsonObject:
    return {
        "name": name,
        "contract_id": "kamerton:engine_protocol:1.0",
        "media_type": media_type,
        "path": f"inputs/{name}.dat",
        "byte_count": str(len(payload)),
        "sha256": sha256_bytes(payload),
    }


def _content_id(ref: JsonObject) -> JsonObject:
    return {key: ref[key] for key in ("name", "contract_id", "media_type", "byte_count", "sha256")}


def _cyclic_inputs_and_report(
    *, pair_count: int = 2, completed: int = 5, step_limit: int = 10
) -> tuple[dict[str, JsonObject], JsonObject]:
    inputs: dict[str, JsonObject] = {
        "parameters": _shared_state_ref(
            "parameters", b"params-0", "application/vnd.kamerton.tensorpack.v1"
        ),
        "optimizer_state_tensorpack": _shared_state_ref(
            "optimizer_state_tensorpack", b"opt-tp-0", "application/vnd.kamerton.tensorpack.v1"
        ),
        "optimizer_state": _shared_state_ref("optimizer_state", b'{"step":0}'),
        "neuron_reset_ledger": _shared_state_ref("neuron_reset_ledger", b'{"resets":0}'),
        "freeze_selection": _shared_state_ref("freeze_selection", b'{"frozen":[]}'),
        "initialization_record": _shared_state_ref("initialization_record", b'{"seed":1}'),
        TRAIN_SEQUENCE_CONTROL_ROLE: _control_ref(step_limit, pair_count),
    }
    for ordinal in range(pair_count):
        inputs[f"step_{ordinal:08d}_input"] = _step_ref(
            f"step_{ordinal:08d}_input", f"in-{ordinal}".encode()
        )
        inputs[f"step_{ordinal:08d}_target"] = _step_ref(
            f"step_{ordinal:08d}_target", f"tg-{ordinal}".encode()
        )
    outputs = [
        _shared_state_ref("next_parameters", b"params-1", "application/vnd.kamerton.tensorpack.v1"),
        _shared_state_ref(
            "next_optimizer_state_tensorpack", b"opt-tp-1", "application/vnd.kamerton.tensorpack.v1"
        ),
        _shared_state_ref("next_optimizer_state", b'{"step":5}'),
        _shared_state_ref("next_neuron_reset_ledger", b'{"resets":0}'),
    ]
    out_map = {str(item["name"]): item for item in outputs}
    final_ordinal = (completed - 1) % pair_count
    report: JsonObject = {
        "outputs": list(outputs),
        "provenance": {
            "train_steps": [
                {
                    "step_ordinal": f"{final_ordinal:08d}",
                    "loss": 0.5,
                    "incoming_parameter_generation_id": (
                        _BEFORE_GEN if completed == 1 else _PREV_GEN
                    ),
                    "outgoing_parameter_generation_id": _AFTER_GEN,
                    "input_artifact_identity": _content_id(
                        inputs[f"step_{final_ordinal:08d}_input"]
                    ),
                    "target_artifact_identity": _content_id(
                        inputs[f"step_{final_ordinal:08d}_target"]
                    ),
                }
            ],
            "update_evidence": {
                "before": {
                    "update_count": "0",
                    "parameter_generation_id": _BEFORE_GEN,
                    "parameters": _content_id(inputs["parameters"]),
                    "optimizer_state_tensorpack": _content_id(inputs["optimizer_state_tensorpack"]),
                    "optimizer_state": _content_id(inputs["optimizer_state"]),
                    "neuron_reset_ledger": _content_id(inputs["neuron_reset_ledger"]),
                },
                "after": {
                    "update_count": str(completed),
                    "parameter_generation_id": _AFTER_GEN,
                    "parameters": _content_id(out_map["next_parameters"]),
                    "optimizer_state_tensorpack": _content_id(
                        out_map["next_optimizer_state_tensorpack"]
                    ),
                    "optimizer_state": _content_id(out_map["next_optimizer_state"]),
                    "neuron_reset_ledger": _content_id(out_map["next_neuron_reset_ledger"]),
                },
            },
        },
    }
    return inputs, report


def test_should_validate_train_sequence_control_when_bounds_or_cycles_vary() -> None:
    # Given: valid cyclic bounds and a cyclic profile
    pair_a: JsonObject = {
        "input": {"byte_count": 4, "sha256": "1" * 64},
        "target": {"byte_count": 4, "sha256": "2" * 64},
    }
    pair_b: JsonObject = {
        "input": {"byte_count": 4, "sha256": "3" * 64},
        "target": {"byte_count": 4, "sha256": "4" * 64},
    }
    profile: JsonObject = {"steps": [pair_a, pair_b, pair_a, pair_b]}

    # When: encoding valid control payloads and validating cyclic profile steps
    payload = train_sequence_control(10, cycle_length=2)
    max_payload = train_sequence_control(MAXIMUM_SESSION_TRAIN_STEPS, cycle_length=2)
    cycle_steps = train_cycle_steps(profile)
    validated = validate_train_cycle(profile, _CYCLE_PAIR_COUNT)

    # Then: valid payloads match canonical JSON and out-of-range K or step_count fail closed
    assert payload == canonical_json_bytes(
        {"schema": "kamerton.train-sequence-control/v1", "step_count": 10}
    )
    assert max_payload
    assert len(cycle_steps) == _CYCLE_PAIR_COUNT
    assert len(validated) == _CYCLE_PAIR_COUNT
    for steps, cycle, fragment in (
        (1, 2, "train step count"),
        (MAXIMUM_SESSION_TRAIN_STEPS + 1, 2, "train step count"),
        (5, 0, "cyclic train pair count"),
        (5, MAXIMUM_CYCLIC_TRAIN_PAIRS + 1, "cyclic train pair count"),
    ):
        with pytest.raises(BenchmarkError, match=fragment) as err_bound:
            train_sequence_control(steps, cycle_length=cycle)
        assert err_bound.value.code == "BENCH_SCHEMA_TYPE"

    with pytest.raises(BenchmarkError) as err_wrap:
        validate_train_cycle({"steps": [pair_a, pair_b, pair_b]}, _CYCLE_PAIR_COUNT)
    assert err_wrap.value.code == "BENCH_TRAIN_INPUTS"


def test_should_verify_cyclic_train_work_when_valid_or_single_defect_occurs() -> None:
    # Given: valid cyclic train work inputs at completed=1, 5 (K=2), 5 (K=3), and max steps
    valid_cases = [
        _cyclic_inputs_and_report(
            pair_count=pair_count,
            completed=completed,
            step_limit=max(pair_count, completed),
        )
        for pair_count, completed in ((2, 1), (2, 5), (3, 5), (2, MAXIMUM_SESSION_TRAIN_STEPS))
    ]

    # When: verifying each valid cyclic train work report
    for inputs, report in valid_cases:
        observed = verify_cyclic_train_work(inputs, report)
        assert verify_cyclic_train_work(inputs, report, expected_completed=observed) == observed

    # Then: planted update_count mismatch against acknowledged completed_total_work fails closed
    in_short, rep_short = _cyclic_inputs_and_report(pair_count=2, completed=5, step_limit=10)
    with pytest.raises(BenchmarkError, match="differs from acknowledged work") as err_mismatch:
        verify_cyclic_train_work(in_short, rep_short, expected_completed=10)
    assert err_mismatch.value.code == "BENCH_TRAIN_COUNT"

    # And: single defects refuse fail-closed with exact error codes
    inputs_bad, report_bad = _cyclic_inputs_and_report(pair_count=2, completed=5)
    provenance = require_object(report_bad["provenance"], "provenance")
    step = require_object(require_array(provenance["train_steps"], "steps")[0], "step")
    step["step_ordinal"] = "00000001"
    with pytest.raises(BenchmarkError) as err_ord:
        verify_cyclic_train_work(inputs_bad, report_bad)
    assert err_ord.value.code == "BENCH_TRAIN_COUNT"

    inputs_stall, report_stall = _cyclic_inputs_and_report(pair_count=2, completed=5)
    stall_prov = require_object(report_stall["provenance"], "provenance")
    stall_step = require_object(require_array(stall_prov["train_steps"], "steps")[0], "step")
    stall_step["incoming_parameter_generation_id"] = _BEFORE_GEN
    with pytest.raises(BenchmarkError) as err_stall:
        verify_cyclic_train_work(inputs_stall, report_stall)
    assert err_stall.value.code == "BENCH_TRAIN_STATE"

    # And: non-canonical update_count and wrong artifact formats fail closed
    for bad_count in ("+5", "005", " 5 ", "five"):
        in_cnt, rep_cnt = _cyclic_inputs_and_report(pair_count=2, completed=5)
        ue = require_object(require_object(rep_cnt["provenance"], "p")["update_evidence"], "ue")
        require_object(ue["after"], "after")["update_count"] = bad_count
        with pytest.raises(BenchmarkError, match="canonical unsigned integer") as err_cnt:
            verify_cyclic_train_work(in_cnt, rep_cnt)
        assert err_cnt.value.code == "BENCH_TRAIN_COUNT"

    in_fmt, rep_fmt = _cyclic_inputs_and_report(pair_count=2, completed=5)
    in_fmt[TRAIN_SEQUENCE_CONTROL_ROLE]["media_type"] = "application/octet-stream"
    with pytest.raises(BenchmarkError, match="contract_id or media_type differs") as err_fmt:
        verify_cyclic_train_work(in_fmt, rep_fmt)
    assert err_fmt.value.code == "BENCH_TRAIN_INPUTS"

    in_step_fmt, rep_step_fmt = _cyclic_inputs_and_report(pair_count=2, completed=5)
    in_step_fmt["step_00000000_input"]["contract_id"] = "kamerton:wrong:1.0"
    with pytest.raises(BenchmarkError, match="contract_id or media_type differs") as err_sfmt:
        verify_cyclic_train_work(in_step_fmt, rep_step_fmt)
    assert err_sfmt.value.code == "BENCH_TRAIN_INPUTS"


def test_should_support_positive_prefix_when_train_session_carries_sequence_control() -> None:
    # Given: a cyclic ordinary train request payload carrying train_sequence_control
    cyclic_bytes = canonical_json_bytes(
        {"verb": "train", "inputs": [{"name": TRAIN_SEQUENCE_CONTROL_ROLE}]}
    )
    plain_bytes = canonical_json_bytes({"verb": "train", "inputs": []})

    # When: positive_prefix=True opens up to 2^31-1 and FINISHes after any positive prefix
    state = SessionState.for_request(
        cyclic_bytes, _NONCE, SOURCE_BINDING, MAXIMUM_SESSION_TRAIN_STEPS, positive_prefix=True
    )
    state.accept_ready(
        {
            "kind": "ready",
            "sequence": 0,
            "session_id": _NONCE,
            "initial_request_sha256": sha256_bytes(cyclic_bytes),
            "source_binding": SOURCE_BINDING,
            "session_work_limit": MAXIMUM_SESSION_TRAIN_STEPS,
        }
    )

    # Then: non-cyclic positive_prefix refuses, zero-work FINISH refuses, and positive FINISH works
    with pytest.raises(BenchmarkError, match="train_sequence_control") as err_no_ctrl:
        SessionState.for_request(plain_bytes, _NONCE, SOURCE_BINDING, 10, positive_prefix=True)
    assert err_no_ctrl.value.code == "BENCH_SESSION_OPERATION"
    with pytest.raises(BenchmarkError) as err_zero:
        state.command("finish")
    assert err_zero.value.code == "BENCH_SESSION_WORK"

    state.command("run", 3)
    state.acknowledge(
        {
            "kind": "completed",
            "sequence": 1,
            "session_id": _NONCE,
            "completed_work": 3,
            "completed_total_work": 3,
        }
    )
    finish_frame = state.command("finish")
    assert b'"kind":"finish"' in finish_frame

    # And: limits above 2^31-1 or positive_prefix=False above 2045 are refused
    with pytest.raises(BenchmarkError):
        SessionState.for_request(
            cyclic_bytes,
            _NONCE,
            SOURCE_BINDING,
            MAXIMUM_SESSION_TRAIN_STEPS + 1,
            positive_prefix=True,
        )
    with pytest.raises(BenchmarkError):
        SessionState.for_request(
            plain_bytes, _NONCE, SOURCE_BINDING, MAXIMUM_CYCLIC_TRAIN_PAIRS + 1
        )


def test_should_authenticate_cyclic_request_work_when_control_matches_or_differs(
    tmp_path: Path,
) -> None:
    # Given: an on-disk cyclic train request with K=2 distinct pairs and control step_count=10
    control_bytes = train_sequence_control(10, cycle_length=2)
    inputs_dir = tmp_path / "inputs"
    inputs_dir.mkdir()
    (inputs_dir / "train_sequence_control.json").write_bytes(control_bytes)
    inputs, _report = _cyclic_inputs_and_report(pair_count=2, completed=5, step_limit=10)
    request: JsonObject = {"verb": "train", "inputs": list(inputs.values())}

    work_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        # When: work matches control step_count=10
        require_session_request_work(work_fd, request, 10)

        # Then: mismatched work_limit=9 or tampered control bytes refuse fail-closed
        with pytest.raises(BenchmarkError) as err_limit:
            require_session_request_work(work_fd, request, 9)
        assert err_limit.value.code == "BENCH_SESSION_WORK"

        (inputs_dir / "train_sequence_control.json").write_bytes(
            train_sequence_control(9, cycle_length=2)
        )
        with pytest.raises(BenchmarkError) as err_tamper:
            require_session_request_work(work_fd, request, 10)
        assert err_tamper.value.code == "BENCH_SESSION_WORK"
    finally:
        os.close(work_fd)


def test_should_run_supervised_cyclic_train_session_when_observing_steady_memory(
    tmp_path: Path,
) -> None:
    # Given: a supervised fake engine implementing cyclic train_sequence_control positive-prefix
    source_parent = tmp_path / "repo"
    source_parent.mkdir()
    fake = create_training_repository(source_parent)
    executable = (
        fake.root
        / "build/dotnet/bin/Kamerton.Educational.Runner/Release/net11.0"
        / "kamerton-engine-dotnet_educational"
    )
    executable.write_text(
        fake_cyclic_engine_source(executable.read_text(encoding="utf-8")),
        encoding="utf-8",
    )
    executable.chmod(0o755)
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    _count, digest = descriptor_identity(descriptor)
    store = FileStore(tmp_path / "state")
    bundle = store.create_directory(Path("cyclic-control"))
    cell = load_plan(fake.root, fake.plan).cells[0]
    try:
        with pytest.MonkeyPatch.context() as env:
            env.setenv("FAKE_BENCH_LOG", os.fspath(fake.log))
            with WorkerClient(descriptor, digest, bundle, measure=False) as client:
                client.disable_utilization_for_qualification()
                prepare_training(
                    fake.root,
                    store,
                    bundle,
                    replace(cell, training_profile=tiny_profile_reference(fake.root)),
                    client,
                )
                work = store.create_directory(Path("cyclic-control/cyclic/outputs")).parent
                source_binding, source_ref = prepare_cyclic_work_dir(
                    store, bundle, work, cell.requested_execution
                )
                declaration = SessionDeclaration(
                    "cyclic",
                    "train",
                    10,
                    10,
                    source_binding,
                    source_ref,
                    positive_prefix=True,
                    open_timeout_seconds=15,
                )
                # When: warm RUN(2), measured RUN(3) with steady memory, and positive-prefix FINISH
                with client.ordinary_session(declaration) as session:
                    session.empty()
                    warm_ack = session.run(2)
                    assert "steady_step_memory" not in warm_ack
                    with pytest.raises(BenchmarkError) as err_gpu:
                        session.run(1, observe_gpu_memory=True)
                    assert err_gpu.value.code == "BENCH_SESSION_ORDER"
                    measured_ack = session.run(
                        3, observe_steady_memory=True, allow_session_overrun=True
                    )
                    finish_ack = session.finish(allow_session_overrun=True)

        # Then: steady VmHWM is observed, bound in evidence, and cyclic completion authenticates
        steady = require_object(measured_ack["steady_step_memory"], "steady_step_memory")
        assert steady["figures_summed"] is False
        assert steady["gpu_memory"] is None
        main = require_object(steady["main_memory"], "main_memory")
        assert main["status"] == "observed"
        assert main["clear_refs_reset_applied"] is True
        assert isinstance(main["value_bytes"], int) and main["value_bytes"] > 0
        assert finish_ack["completed_total_work"] == _COMPLETED_PREFIX_STEPS
        evidence = read_session_evidence(work, sealed=True)
        assert evidence[3].record["steady_step_memory"] == steady
        replayed = consume_completion(work, generic=True)
        prov = require_object(replayed["provenance"], "provenance")
        after = require_object(
            require_object(prov["update_evidence"], "update_evidence")["after"], "after"
        )
        assert after["update_count"] == "5"
    finally:
        store.close()
        os.close(descriptor)


def test_should_enforce_recorded_cyclic_work_when_overrun_commands_run(
    tmp_path: Path,
) -> None:
    # Given: a cyclic train report claiming 5 updates under session_work_limit=10
    inputs, report = _cyclic_inputs_and_report(pair_count=2, completed=5, step_limit=10)
    full_report: JsonObject = {
        **report,
        "verb": "train",
        "inputs": list(inputs.values()),
    }
    good_record: JsonObject = {
        "step_count": 10,
        "last_training_loss": {"status": "observed", "value": 0.5},
        "worker_response": {"session_time_budget": {"completed_total_work": 5}},
    }
    mismatched_record: JsonObject = {
        **good_record,
        "worker_response": {"session_time_budget": {"completed_total_work": 7}},
    }

    # When: the retained training check compares matching and mismatched recorded totals
    verify_recorded_training(good_record, full_report)
    with pytest.raises(BenchmarkError, match="differs from acknowledged work") as err_rec:
        verify_recorded_training(mismatched_record, full_report)

    # Then: planted mismatch refuses and finite overrun timeouts bind up to 3600 s
    assert err_rec.value.code == "BENCH_TRAIN_COUNT"
    captured: list[JsonObject] = []
    step_limit_seconds = 3600
    step_limit_ms = step_limit_seconds * 1000

    def fake_exchange(req: JsonObject) -> JsonObject:
        captured.append(req)
        if req["command"] == "finish":
            return {"kind": "session_ack", "ordinary_completion": {"status": "succeeded"}}
        return {"kind": "session_ack"}

    decl = SessionDeclaration("work", "train", 300, 10, SOURCE_BINDING, {})
    client = OrdinarySessionClient(fake_exchange, decl, {}, tmp_path)
    client.run(4)
    client.run(1, timeout_seconds=step_limit_seconds, allow_session_overrun=True)
    client.finish(allow_session_overrun=True)
    assert captured[1]["timeout_milliseconds"] == _BOUNDED_TIMEOUT_MS
    assert captured[2]["timeout_milliseconds"] == step_limit_ms
    assert captured[2]["allow_session_overrun"] is True
    assert captured[3]["timeout_milliseconds"] == _BOUNDED_TIMEOUT_MS
    assert captured[3]["allow_session_overrun"] is True
    with pytest.raises(BenchmarkError, match="command timeout") as err_over:
        client.run(1, timeout_seconds=step_limit_seconds + 1, allow_session_overrun=True)
    assert err_over.value.code == "BENCH_SCHEMA_TYPE"
