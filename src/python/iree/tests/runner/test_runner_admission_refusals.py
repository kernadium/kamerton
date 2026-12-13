"""Planted PROTOCOL-001 admission, fresh-state, explicit-loss, and later-apply refusal tests."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from engine.capability.test_capability_contracts import _CAP_OUTPUT, _publication_fixture
from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    plan_parameter_shapes,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_canonical.tensorpack import (
    WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT,
    TensorDType,
    TensorPackFormatError,
    TensorRecord,
    decode_tensorpack,
    encode_tensorpack,
)
from kamerton_python_shared.runner.ordinary_session import serve_session
from kamerton_python_shared.runner.request_transport import read_regular_request
from runner.test_runner_cli import (
    _CPU_EXECUTION,
    _decode_session_frames,
    _encode_session_frame,
    _protocol_request,
    _run_init_fixture,
    _small_config,
    _subprocess_env,
    _write_forward_session_request,
    _write_session_source_binding,
)
from runner.test_runner_cli import _write_file as _write
from runner.test_runner_provenance_refusals import (
    _assert_exit2,
    _chained_state_inputs,
    _rewrite_initial_lineage,
    _run_apply_request,
    _run_later_backward,
    _run_step_request,
)
from runner.test_runner_training_verbs import (
    _replace_input,
    _run_backward_request,
    _state_inputs,
)

from kamerton_iree.engine.capability.capability_publication import prepare_capability_publication
from kamerton_iree.runner import ordinary_capabilities, ordinary_session
from kamerton_iree.runner.__main__ import _MAXIMUM_REQUEST_BYTES, main
from kamerton_iree.runner.ordinary_admission import (
    decode_tensorpack_map,
    decode_tensorpack_records,
    encode_records,
    parameter_budget,
)
from kamerton_iree.runner.ordinary_capabilities import execute_ordinary_capabilities
from kamerton_iree.runner.ordinary_provenance import _decode_gradient_records
from kamerton_iree.tensorpack import GRAPH_RESOURCE_BUDGET


def _non_canonical_fresh_state_tpk(raw_tpk: bytes) -> bytes:
    records = decode_tensorpack(
        raw_tpk,
        expected_sha256=hashlib.sha256(raw_tpk).hexdigest(),
        resource_budget=GRAPH_RESOURCE_BUDGET,
    )
    mutated: list[TensorRecord] = []
    for record in records:
        if record.name == "optimizer_state.first_beta_product":
            count = len(record.payload) // 4
            mutated.append(
                TensorRecord(
                    name=record.name,
                    dtype=record.dtype,
                    shape=record.shape,
                    payload=struct.pack("<f", 0.5) * count,
                )
            )
        else:
            mutated.append(record)
    return encode_tensorpack(mutated)


def test_should_refuse_non_canonical_fresh_state_and_missing_loss_when_step_runs(
    tmp_path: Path,
) -> None:
    # Given: a self-consistent update-0 state with mutated first_beta_product and a no-loss config.
    init_a = _run_init_fixture(tmp_path, name="init_a", seed="0x0000000000000042")
    full_config = _small_config(with_loss=True, with_optimizer=True)
    no_loss_config = _small_config(with_loss=False, with_optimizer=True)
    init_doc = json.loads((init_a / "outputs/init-record.json").read_text(encoding="utf-8"))
    mutated_tpk = _non_canonical_fresh_state_tpk((init_a / "outputs/opt-state.tpk").read_bytes())
    mutated_identity = {
        "byte_count": str(len(mutated_tpk)),
        "sha256": hashlib.sha256(mutated_tpk).hexdigest(),
    }
    fresh_dir = tmp_path / "non_canonical_fresh"
    fresh_inputs = _rewrite_initial_lineage(
        fresh_dir,
        init_a,
        init_updates={
            "initial_state_tensorpack_or_null": {
                **init_doc["initial_state_tensorpack_or_null"],
                **mutated_identity,
            }
        },
        desc_updates={"state_tensorpack": mutated_identity},
    )
    fresh_inputs = _replace_input(
        fresh_inputs,
        "optimizer_state_tensorpack",
        _write(fresh_dir, "opt-state.tpk", mutated_tpk),
    )
    no_loss_dir = tmp_path / "missing_loss"
    no_loss_dir.mkdir()
    no_loss_inputs, _ = _state_inputs(init_a, no_loss_dir)

    # When: running train-step on the non-canonical update-0 state and on the no-loss config.
    fresh_rc, fresh_report = _run_step_request(
        fresh_dir, "step-non-canonical-fresh", full_config, fresh_inputs
    )
    loss_rc, loss_report = _run_step_request(
        no_loss_dir, "step-missing-loss", no_loss_config, no_loss_inputs
    )

    # Then: both fail closed with exit 2 and publish no next-state artifacts.
    _assert_exit2(
        fresh_rc,
        fresh_report,
        "train-step initial optimizer_state_tensorpack differs from canonical initial values",
    )
    _assert_exit2(loss_rc, loss_report, "train-step requires a workload with an explicit loss")
    assert not (fresh_dir / "outputs/next-params.tpk").exists()
    assert not (no_loss_dir / "outputs/next-params.tpk").exists()


def test_should_refuse_extra_state_report_and_stale_gradients_when_later_apply_runs(
    tmp_path: Path,
) -> None:
    # Given: committed gen1 state (update 1), gen1/gen0/unadopted backward reports.
    init_a = _run_init_fixture(tmp_path, name="init_a", seed="0x0000000000000042")
    config = _small_config(with_loss=True, with_optimizer=True)
    step1_dir = tmp_path / "step1"
    step1_dir.mkdir()
    step1_inputs, _ = _state_inputs(init_a, step1_dir)
    s1_rc, s1_report = _run_step_request(step1_dir, "step-1", config, step1_inputs)
    assert s1_rc == 0 and s1_report["status"] == "success", s1_report
    gen0_params = (init_a / "outputs/params.tpk").read_bytes()
    gen1_params = (step1_dir / "outputs/next-params.tpk").read_bytes()

    bwd_g1 = tmp_path / "bwd_gen1"
    _run_later_backward(bwd_g1, config, gen1_params, step1_dir)
    bwd_g0 = tmp_path / "bwd_gen0"
    g0_rc, g0_rep = _run_backward_request(bwd_g0, "bwd-gen0", config, gen0_params)
    assert g0_rc == 0 and g0_rep["status"] == "success", g0_rep
    bwd_bare = tmp_path / "bwd_bare_gen1_params"
    bare_rc, bare_rep = _run_backward_request(bwd_bare, "bwd-bare", config, gen1_params)
    assert bare_rc == 0 and bare_rep["status"] == "success", bare_rep

    extra_rep_dir = tmp_path / "apply_extra_report"
    stale_g0_dir = tmp_path / "apply_gen0_grad"
    bare_gen_dir = tmp_path / "apply_bare_grad"
    for directory in (extra_rep_dir, stale_g0_dir, bare_gen_dir):
        directory.mkdir()

    # When: running later-state apply-optimizer with extra parameter_state_report,
    # with gen0 gradients against gen1 state, and with unadopted-generation gradients.
    extra_rc, extra_report = _run_apply_request(
        extra_rep_dir,
        "apply-extra-report",
        config,
        _chained_state_inputs(
            extra_rep_dir, init_a, step1_dir, param_bytes=gen1_params, include_report=True
        ),
        bwd_g1,
    )
    stale_rc, stale_report = _run_apply_request(
        stale_g0_dir,
        "apply-stale-gen0",
        config,
        _chained_state_inputs(
            stale_g0_dir, init_a, step1_dir, param_bytes=gen1_params, include_report=False
        ),
        bwd_g0,
    )
    bare_apply_rc, bare_apply_report = _run_apply_request(
        bare_gen_dir,
        "apply-bare-gen",
        config,
        _chained_state_inputs(
            bare_gen_dir, init_a, step1_dir, param_bytes=gen1_params, include_report=False
        ),
        bwd_bare,
    )

    # Then: all three fail closed with exit 2 and publish no next-state artifacts.
    _assert_exit2(extra_rc, extra_report, "apply-optimizer artifact roles differ from PROTOCOL-001")
    _assert_exit2(stale_rc, stale_report, "gradient producer artifacts differ")
    _assert_exit2(
        bare_apply_rc,
        bare_apply_report,
        "gradient source generation differs from the optimizer descriptor",
    )
    assert not (extra_rep_dir / "outputs/next-params.tpk").exists()
    assert not (stale_g0_dir / "outputs/next-params.tpk").exists()
    assert not (bare_gen_dir / "outputs/next-params.tpk").exists()


def test_should_serve_forward_session_in_process_and_refuse_inspect_over_cli_when_invoked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: initialized CPU parameters, a forward-sequence session request, and an inspect request.
    init_dir = _run_init_fixture(tmp_path)
    fwd_dir = (tmp_path / "fwd_inproc").resolve()
    fwd_req_path = _write_forward_session_request(init_dir, fwd_dir)
    binding_ref = _write_session_source_binding(fwd_dir)
    monkeypatch.setenv("KAMERTON_SOURCE_BINDING_REFERENCE", binding_ref)
    wire_input = b"".join(
        (
            _encode_session_frame(
                {
                    "kind": "open",
                    "request": json.loads(fwd_req_path.read_bytes()),
                    "sequence": 0,
                    "session_id": "0123456789abcdef0123456789abcdef",
                    "session_work_limit": 3,
                }
            ),
            _encode_session_frame({"kind": "run", "sequence": 1, "work_count": 1}),
            _encode_session_frame({"kind": "run", "sequence": 2, "work_count": 2}),
            _encode_session_frame({"kind": "finish", "sequence": 3}),
        )
    )
    inspect_dir = tmp_path / "inspect_cli"
    inspect_dir.mkdir()
    inspect_req = inspect_dir / "request.json"
    inspect_req.write_bytes(_protocol_request("inspect-cli-001", "inspect"))
    inspect_report_path = inspect_dir / "outputs/report.json"

    # When: serving forward --session in-process and running the CLI subprocess on inspect.
    wire_out = BytesIO()
    fwd_report_path = fwd_dir / "outputs/report.json"
    fwd_rc = serve_session(
        BytesIO(wire_input),
        wire_out,
        lambda opening: ordinary_session._prepare("forward", opening, fwd_dir, fwd_report_path),
    )
    cli_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "kamerton_iree.runner",
            "inspect",
            "--request",
            str(inspect_req),
            "--report",
            str(inspect_report_path),
        ],
        env=_subprocess_env(),
        capture_output=True,
        timeout=60,
        check=False,
    )

    # Then: in-process forward session succeeds and CLI subprocess keeps stdout silent on refusal.
    frames = _decode_session_frames(wire_out.getvalue())
    assert fwd_rc == 0 and [frame["kind"] for frame in frames] == [
        "ready",
        "completed",
        "completed",
        "finished",
    ]
    assert frames[1]["completed_total_work"] == 1 and frames[3]["completed_total_work"] == 3
    assert json.loads(fwd_report_path.read_text(encoding="utf-8"))["status"] == "success"
    assert (fwd_dir / "outputs/output.tpk").is_file()
    assert cli_proc.returncode == 1 and cli_proc.stdout == b""
    cli_report = json.loads(inspect_report_path.read_text(encoding="utf-8"))
    assert cli_report["error"]["reason_code"] == "operation_not_implemented"


def test_should_refuse_symlink_nonregular_and_oversize_requests_when_shared_reader_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: exact-bound, symlink, FIFO, and oversize request paths beside an IREE CLI target.
    exact_file = tmp_path / "exact.json"
    exact_bytes = b"0123456789abcdef"
    exact_file.write_bytes(exact_bytes)
    linked_request = tmp_path / "linked-request.json"
    linked_request.symlink_to(exact_file)
    fifo_request = tmp_path / "fifo-request.json"
    os.mkfifo(fifo_request)
    small_over_file = tmp_path / "small-over.json"
    small_over_file.write_bytes(exact_bytes + b"!")
    sparse_over = tmp_path / "oversize-request.json"
    with sparse_over.open("wb") as stream:
        stream.truncate(_MAXIMUM_REQUEST_BYTES + 1)
    symlink_report = tmp_path / "outputs/symlink-report.json"
    oversize_report = tmp_path / "outputs/oversize-report.json"

    # When: exercising read_regular_request directly and invoking kamerton_iree.runner.main.
    admitted_exact = read_regular_request(exact_file, len(exact_bytes))
    with pytest.raises(OSError, match=re.escape(os.strerror(errno.ELOOP))) as symlink_error:
        read_regular_request(linked_request, len(exact_bytes))
    with pytest.raises(OSError, match="request is not a bounded regular file"):
        read_regular_request(fifo_request, len(exact_bytes))
    with pytest.raises(OSError, match="request is not a bounded regular file"):
        read_regular_request(small_over_file, len(exact_bytes))

    real_fstat = os.fstat
    monkeypatch.setattr(
        os,
        "fstat",
        lambda fd: SimpleNamespace(st_mode=real_fstat(fd).st_mode, st_size=0),
    )
    with pytest.raises(OSError, match="request exceeds the implementation byte ceiling"):
        read_regular_request(small_over_file, len(exact_bytes))
    monkeypatch.undo()

    symlink_rc = main(
        ["inspect", "--request", str(linked_request), "--report", str(symlink_report)]
    )
    symlink_streams = capsys.readouterr()
    oversize_rc = main(["inspect", "--request", str(sparse_over), "--report", str(oversize_report)])
    oversize_streams = capsys.readouterr()

    # Then: exact-bound reads succeed; symlink, FIFO, and oversize paths fail closed (rc 4).
    assert admitted_exact == exact_bytes
    assert symlink_error.value.errno == errno.ELOOP
    assert symlink_rc == 4 and symlink_streams.out == "" and symlink_streams.err != ""
    assert not symlink_report.exists()
    assert oversize_rc == 4 and oversize_streams.out == ""
    assert "request is not a bounded regular file" in oversize_streams.err
    assert not oversize_report.exists()


def test_should_stream_tensorpacks_above_sixteen_mib_and_keep_refusals_when_decoding() -> None:
    # Given: a canonical model parameter/gradient TensorPack exceeding the 16 MiB whole-bytes cap.
    config = ConfigurationRecord(
        contract_id="kamerton:configuration:1.0",
        execution_configuration=ExecutionConfiguration(**cast(Any, _CPU_EXECUTION)),
        model_configuration=ModelConfiguration(
            input_width=16,
            model_width=1408,
            intermediate_width=1024,
            block_count=1,
            output_width=1,
            output_bias=False,
            rms_epsilon=1.0e-5,
        ),
        optimizer_configuration=None,
        workload_configuration=None,
    )
    plan = plan_parameter_shapes(config.model_configuration)
    records = tuple(
        TensorRecord(
            name=item.name.canonical_name,
            dtype=TensorDType.FP32,
            shape=item.shape.dimensions,
            payload=bytes(4 * item.shape.checked_element_count),
        )
        for item in plan
    )
    budget = parameter_budget(config)
    payload = encode_records(records, budget)
    digest = hashlib.sha256(payload).hexdigest()
    reference = RequestArtifactReference(
        name="gradient_snapshot",
        contract_id="kamerton:tensorpack:1.0",
        media_type="application/vnd.kamerton.tensorpack.v1",
        path="outputs/gradients.tpk",
        byte_count=str(len(payload)),
        sha256=digest,
    )
    tight_budget = replace(budget, maximum_file_byte_count=len(payload) - 1)

    # When: decoding via both IREE streaming admission/provenance paths and probing refusal cases.
    decoded_map = decode_tensorpack_map(payload, budget)
    decoded_gradients = _decode_gradient_records(config, reference, payload)

    # Then: >16 MiB packs decode identically while whole-bytes, digest, length, and budget refuse.
    assert len(payload) > WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT
    assert tuple(decoded_map[item.name] for item in records) == records
    assert tuple(decoded_gradients) == tuple(sorted(records, key=lambda item: item.name))
    with pytest.raises(CanonicalReferenceError, match="whole-bytes adapter limit"):
        decode_tensorpack(payload, expected_sha256=digest, resource_budget=budget)
    with pytest.raises(TensorPackFormatError):
        decode_tensorpack_map(payload, tight_budget)
    with pytest.raises(TensorPackFormatError):
        decode_tensorpack_records(payload, budget, expected_file_byte_count=len(payload) - 1)
    with pytest.raises(TensorPackFormatError):
        decode_tensorpack_records(payload, budget, expected_sha256="0" * 64)
    with pytest.raises(TensorPackFormatError):
        decode_tensorpack_map(payload[:-1], budget)
    with pytest.raises(TensorPackFormatError):
        _decode_gradient_records(config, replace(reference, sha256="0" * 64), payload)
    with pytest.raises(TensorPackFormatError):
        _decode_gradient_records(
            config, replace(reference, byte_count=str(len(payload) - 1)), payload
        )


def test_should_accept_empty_object_and_refuse_nonempty_config_when_capabilities_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a prepared IREE capability capture beside empty-object and non-empty requests.
    capture = prepare_capability_publication(*_publication_fixture())
    monkeypatch.setattr(
        ordinary_capabilities, "capture_ordinary_capabilities", lambda _req: capture
    )
    empty_req = _protocol_request(
        "cap-empty", "capabilities", configuration={}, expected_outputs=[_CAP_OUTPUT]
    )
    bad_reqs = [
        _protocol_request(
            f"cap-bad-{idx}", "capabilities", configuration=cfg, expected_outputs=[_CAP_OUTPUT]
        )
        for idx, cfg in enumerate(({"a": 1}, []))
    ]

    # When: ordinary capabilities admission handles empty `{}` and non-empty/non-null configs.
    ok_dir = tmp_path / "empty"
    ok_rep = execute_ordinary_capabilities(empty_req, ok_dir, ok_dir / "outputs/r.json")
    bad_reps = [
        execute_ordinary_capabilities(
            req, tmp_path / f"bad_{idx}", tmp_path / f"bad_{idx}/outputs/r.json"
        )
        for idx, req in enumerate(bad_reqs)
    ]

    # Then: empty `{}` publishes capability_evidence while non-empty/non-null configs fail closed.
    assert ok_rep.exit_code == 0 and ok_rep.status == "success" and ok_rep.capabilities is not None
    assert (ok_dir / _CAP_OUTPUT["path"]).is_file()
    for idx, rep in enumerate(bad_reps):
        assert rep.exit_code == 2 and rep.status == "usage_or_configuration_error"
        assert rep.error is not None and "envelope differs" in rep.error.message
        assert not (tmp_path / f"bad_{idx}" / _CAP_OUTPUT["path"]).exists()
