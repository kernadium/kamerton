"""Protocol-level tests for python_iree training, optimizer, and backward runner verbs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import rfc8785
from kamerton_canonical.tensorpack import TensorDType
from runner.test_runner_cli import (
    _protocol_request,
    _run_init_fixture,
    _run_protocol,
    _small_config,
    _tensorpack_bytes,
    _write_file,
)

from kamerton_iree.runner.ordinary_admission import decode_tensorpack_map
from kamerton_iree.tensorpack import GRAPH_RESOURCE_BUDGET

_TPK = {
    "contract_id": "kamerton:tensorpack:1.0",
    "media_type": "application/vnd.kamerton.tensorpack.v1",
}
_JSON_PROTOCOL = {
    "contract_id": "kamerton:engine_protocol:1.0",
    "media_type": "application/json",
}
_JSON_STATE = {
    "contract_id": "kamerton:optimizer_state:1.0",
    "media_type": "application/json",
}
_JSON_INIT = {
    "contract_id": "kamerton:initialization:1.0",
    "media_type": "application/json",
}
_EMPTY_FREEZE = rfc8785.dumps(cast(Any, {"frozen_cohort_ordinals": []}))


def _state_inputs(init_dir: Path, work_dir: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    params = _write_file(work_dir, "params.tpk", (init_dir / "outputs/params.tpk").read_bytes())
    opt_state = _write_file(
        work_dir, "opt-state.json", (init_dir / "outputs/opt-state.json").read_bytes()
    )
    opt_tpk = _write_file(
        work_dir, "opt-state.tpk", (init_dir / "outputs/opt-state.tpk").read_bytes()
    )
    ledger = _write_file(work_dir, "ledger.json", (init_dir / "outputs/ledger.json").read_bytes())
    init_rec = _write_file(
        work_dir, "init-record.json", (init_dir / "outputs/init-record.json").read_bytes()
    )
    freeze = _write_file(work_dir, "freeze.json", _EMPTY_FREEZE)
    refs = [
        {"name": "parameters", **_TPK, **params},
        {"name": "optimizer_state", **_JSON_STATE, **opt_state},
        {"name": "optimizer_state_tensorpack", **_TPK, **opt_tpk},
        {"name": "neuron_reset_ledger", **_JSON_STATE, **ledger},
        {"name": "initialization_record", **_JSON_INIT, **init_rec},
        {"name": "freeze_selection", **_JSON_PROTOCOL, **freeze},
    ]
    descriptor = cast(
        dict[str, Any],
        json.loads((init_dir / "outputs/opt-state.json").read_text(encoding="utf-8")),
    )
    return refs, descriptor


def _state_outputs() -> list[dict[str, str]]:
    return [
        {"name": "next_parameters", "path": "outputs/next-params.tpk", **_TPK},
        {"name": "next_optimizer_state", "path": "outputs/next-opt-state.json", **_JSON_STATE},
        {"name": "next_optimizer_state_tensorpack", "path": "outputs/next-opt-state.tpk", **_TPK},
        {"name": "next_neuron_reset_ledger", "path": "outputs/next-ledger.json", **_JSON_STATE},
    ]


def _step_inputs(
    work_dir: Path, prefix: str, fill_in: float, fill_tgt: float
) -> tuple[dict[str, str], dict[str, str]]:
    inp = _write_file(
        work_dir,
        f"{prefix}in.tpk",
        _tensorpack_bytes("input", np.full((2, 4), fill_in, dtype=np.float32), TensorDType.FP32),
    )
    tgt = _write_file(
        work_dir,
        f"{prefix}tgt.tpk",
        _tensorpack_bytes("target", np.full((2, 2), fill_tgt, dtype=np.float32), TensorDType.FP32),
    )
    return inp, tgt


def _config_sha256(config: dict[str, Any]) -> str:
    return hashlib.sha256(rfc8785.dumps(cast(Any, config))).hexdigest()


def _expected_generation_id(incoming: str, config_sha256: str, update_count: int) -> str:
    material = (
        f"kamerton.python_iree.parameter_generation.v1:{incoming}:{config_sha256}:{update_count}"
    )
    return hashlib.sha256(material.encode("ascii")).hexdigest()


def _assert_refusal(
    rc: int,
    report: dict[str, Any],
    *,
    expected_code: int,
    expected_status: str,
    message_fragment: str,
) -> None:
    assert rc == expected_code, report
    assert report["status"] == expected_status, report
    assert report["exit_code"] == expected_code, report
    assert report["error"]["reason_code"] == expected_status, report
    assert message_fragment in report["error"]["message"], report


def _replace_input(
    inputs: list[dict[str, str]], name: str, meta: dict[str, str]
) -> list[dict[str, str]]:
    return [{**item, **meta} if item["name"] == name else item for item in inputs]


def _tampered_tpk_bytes(original: bytes) -> bytes:
    records = decode_tensorpack_map(original, GRAPH_RESOURCE_BUDGET)
    first_name = next(iter(records))
    return _tensorpack_bytes(first_name, np.zeros((1,), dtype=np.float32), TensorDType.FP32)


def test_should_execute_backward_and_refuse_tampered_parameters_when_protocol_runs(
    tmp_path: Path,
) -> None:
    # Given: initialized parameters and valid input/target artifacts beside a tampered copy.
    init_dir = _run_init_fixture(tmp_path)
    bwd_dir = tmp_path / "backward_ok"
    bwd_dir.mkdir()
    params = _write_file(bwd_dir, "params.tpk", (init_dir / "outputs/params.tpk").read_bytes())
    inp, tgt = _step_inputs(bwd_dir, "", 0.25, 0.5)
    config = _small_config(with_loss=True, with_optimizer=False)
    expected_out = [
        {"name": "backward_output", "path": "outputs/backward-output.tpk", **_TPK},
        {"name": "gradient_snapshot", "path": "outputs/gradients.tpk", **_TPK},
    ]
    req_path = bwd_dir / "request.json"
    req_path.write_bytes(
        _protocol_request(
            "bwd-001",
            "backward",
            configuration=config,
            inputs=[
                {"name": "parameters", **_TPK, **params},
                {"name": "input", **_TPK, **inp},
                {"name": "target", **_TPK, **tgt},
            ],
            expected_outputs=expected_out,
        )
    )
    bad_dir = tmp_path / "backward_bad"
    bad_dir.mkdir()
    bad_params = _write_file(
        bad_dir, "params.tpk", _tampered_tpk_bytes((init_dir / "outputs/params.tpk").read_bytes())
    )
    bad_in, bad_tgt = _step_inputs(bad_dir, "", 0.25, 0.5)
    bad_req = bad_dir / "request.json"
    bad_req.write_bytes(
        _protocol_request(
            "bwd-bad-001",
            "backward",
            configuration=config,
            inputs=[
                {"name": "parameters", **_TPK, **bad_params},
                {"name": "input", **_TPK, **bad_in},
                {"name": "target", **_TPK, **bad_tgt},
            ],
            expected_outputs=expected_out,
        )
    )
    # When: running the backward protocol verb on valid and tampered parameter inputs.
    ok_rc, ok_report = _run_protocol("backward", req_path, bwd_dir / "outputs/report.json")
    bad_rc, bad_report = _run_protocol("backward", bad_req, bad_dir / "outputs/report.json")
    # Then: valid backward publishes finite loss and gradients; tampered parameters fail closed.
    assert ok_rc == 0 and ok_report["status"] == "success", ok_report
    bwd_records = decode_tensorpack_map(
        (bwd_dir / "outputs/backward-output.tpk").read_bytes(), GRAPH_RESOURCE_BUDGET
    )
    grad_records = decode_tensorpack_map(
        (bwd_dir / "outputs/gradients.tpk").read_bytes(), GRAPH_RESOURCE_BUDGET
    )
    assert set(bwd_records) == {"loss", "input_gradient"}
    assert set(grad_records) == set(
        decode_tensorpack_map((init_dir / "outputs/params.tpk").read_bytes(), GRAPH_RESOURCE_BUDGET)
    )
    _assert_refusal(
        bad_rc,
        bad_report,
        expected_code=4,
        expected_status="io_or_format_error",
        message_fragment="parameter tensorpack names differ",
    )
    assert not (bad_dir / "outputs/gradients.tpk").exists()


def _run_backward_request(
    work_dir: Path,
    request_id: str,
    config: dict[str, Any],
    param_bytes: bytes,
) -> tuple[int, dict[str, Any]]:
    work_dir.mkdir()
    params = _write_file(work_dir, "params.tpk", param_bytes)
    inp, tgt = _step_inputs(work_dir, "", 0.25, 0.5)
    req = work_dir / "request.json"
    req.write_bytes(
        _protocol_request(
            request_id,
            "backward",
            configuration=config,
            inputs=[
                {"name": "parameters", **_TPK, **params},
                {"name": "input", **_TPK, **inp},
                {"name": "target", **_TPK, **tgt},
            ],
            expected_outputs=[
                {"name": "backward_output", "path": "outputs/backward-output.tpk", **_TPK},
                {"name": "gradient_snapshot", "path": "outputs/gradients.tpk", **_TPK},
            ],
        )
    )
    return _run_protocol("backward", req, work_dir / "outputs/report.json")


def _run_cache_backward_request(
    work_dir: Path,
    config: dict[str, Any],
    param_bytes: bytes,
    cache_bytes: bytes,
    report_bytes: bytes,
) -> tuple[int, dict[str, Any]]:
    work_dir.mkdir()
    params = _write_file(work_dir, "params.tpk", param_bytes)
    _, tgt = _step_inputs(work_dir, "", 0.25, 0.5)
    cache = _write_file(work_dir, "cache.tpk", cache_bytes)
    cache_rep = _write_file(work_dir, "cache-report.json", report_bytes)
    req = work_dir / "request.json"
    req.write_bytes(
        _protocol_request(
            f"bfc-{work_dir.name}",
            "backward-from-cache",
            configuration=config,
            inputs=[
                {"name": "parameters", **_TPK, **params},
                {"name": "target", **_TPK, **tgt},
                {"name": "activation_cache", **_TPK, **cache},
                {"name": "activation_cache_report", **_JSON_PROTOCOL, **cache_rep},
            ],
            expected_outputs=[
                {"name": "backward_output", "path": "outputs/backward-output.tpk", **_TPK},
                {"name": "gradient_snapshot", "path": "outputs/gradients.tpk", **_TPK},
            ],
        )
    )
    return _run_protocol("backward-from-cache", req, work_dir / "outputs/report.json")


def test_should_execute_backward_from_cache_and_refuse_tampered_cache_when_protocol_runs(
    tmp_path: Path,
) -> None:
    # Given: a forward run emitting activation_cache beside a tampered cache TensorPack.
    init_dir = _run_init_fixture(tmp_path)
    config = _small_config(with_loss=True, with_optimizer=False)
    fwd_dir = tmp_path / "fwd_cache"
    fwd_dir.mkdir()
    fwd_params = _write_file(fwd_dir, "params.tpk", (init_dir / "outputs/params.tpk").read_bytes())
    fwd_in, fwd_tgt = _step_inputs(fwd_dir, "", 0.25, 0.5)
    fwd_req = fwd_dir / "request.json"
    fwd_req.write_bytes(
        _protocol_request(
            "fwd-cache-001",
            "forward",
            configuration=config,
            inputs=[
                {"name": "parameters", **_TPK, **fwd_params},
                {"name": "input", **_TPK, **fwd_in},
                {"name": "target", **_TPK, **fwd_tgt},
            ],
            expected_outputs=[
                {"name": "output", "path": "outputs/output.tpk", **_TPK},
                {"name": "loss", "path": "outputs/loss.tpk", **_TPK},
                {"name": "activation_cache", "path": "outputs/cache.tpk", **_TPK},
            ],
        )
    )
    fwd_rc, fwd_report = _run_protocol("forward", fwd_req, fwd_dir / "outputs/report.json")
    assert fwd_rc == 0 and fwd_report["status"] == "success", fwd_report
    param_raw = (init_dir / "outputs/params.tpk").read_bytes()
    cache_raw = (fwd_dir / "outputs/cache.tpk").read_bytes()
    fwd_rep_raw = (fwd_dir / "outputs/report.json").read_bytes()
    plain_dir = tmp_path / "plain_bwd"
    # When: running backward-from-cache, plain backward, and a tampered cache TensorPack.
    plain_rc, plain_report = _run_backward_request(plain_dir, "bwd-ref-001", config, param_raw)
    ok_rc, ok_report = _run_cache_backward_request(
        tmp_path / "bfc_ok", config, param_raw, cache_raw, fwd_rep_raw
    )
    bad_rc, bad_report = _run_cache_backward_request(
        tmp_path / "bfc_bad", config, param_raw, _tampered_tpk_bytes(cache_raw), fwd_rep_raw
    )
    # Then: cache backward matches plain backward byte for byte; tampered cache fails closed.
    assert plain_rc == 0 and plain_report["status"] == "success", plain_report
    assert ok_rc == 0 and ok_report["status"] == "success", ok_report
    assert (tmp_path / "bfc_ok/outputs/backward-output.tpk").read_bytes() == (
        plain_dir / "outputs/backward-output.tpk"
    ).read_bytes()
    assert (tmp_path / "bfc_ok/outputs/gradients.tpk").read_bytes() == (
        plain_dir / "outputs/gradients.tpk"
    ).read_bytes()
    _assert_refusal(
        bad_rc,
        bad_report,
        expected_code=2,
        expected_status="usage_or_configuration_error",
        message_fragment="cache bytes are not the original producer output",
    )
    assert not (tmp_path / "bfc_bad/outputs/gradients.tpk").exists()


def test_should_execute_apply_optimizer_and_refuse_tampered_state_when_protocol_runs(
    tmp_path: Path,
) -> None:
    # Given: initialized state plus authenticated gradient_snapshot and gradient_snapshot_report.
    init_dir = _run_init_fixture(tmp_path)
    opt_config = _small_config(with_loss=True, with_optimizer=True)
    grad_dir = tmp_path / "grad_source"
    g_rc, g_rep = _run_backward_request(
        grad_dir, "grad-for-apply", opt_config, (init_dir / "outputs/params.tpk").read_bytes()
    )
    assert g_rc == 0 and g_rep["status"] == "success", g_rep
    grad_raw = (grad_dir / "outputs/gradients.tpk").read_bytes()
    grad_report_raw = (grad_dir / "outputs/report.json").read_bytes()

    def _run_apply(work_dir: Path, *, tamper_state: bool) -> tuple[int, dict[str, Any], str]:
        work_dir.mkdir()
        inputs, descriptor = _state_inputs(init_dir, work_dir)
        if tamper_state:
            tampered = _write_file(
                work_dir,
                "opt-state.tpk",
                _tampered_tpk_bytes((init_dir / "outputs/opt-state.tpk").read_bytes()),
            )
            inputs = _replace_input(inputs, "optimizer_state_tensorpack", tampered)
        grad_meta = _write_file(work_dir, "gradients.tpk", grad_raw)
        grad_rep_meta = _write_file(work_dir, "gradients-report.json", grad_report_raw)
        req = work_dir / "request.json"
        req.write_bytes(
            _protocol_request(
                f"apply-{work_dir.name}",
                "apply-optimizer",
                configuration=opt_config,
                inputs=[
                    *inputs,
                    {"name": "gradient_snapshot", **_TPK, **grad_meta},
                    {"name": "gradient_snapshot_report", **_JSON_PROTOCOL, **grad_rep_meta},
                ],
                expected_outputs=_state_outputs(),
            )
        )
        rc, rep = _run_protocol("apply-optimizer", req, work_dir / "outputs/report.json")
        return rc, rep, str(descriptor["parameter_generation_id"])

    # When: invoking apply-optimizer with valid state and with a tampered state TensorPack.
    ok_rc, ok_report, gen0 = _run_apply(tmp_path / "apply_ok", tamper_state=False)
    bad_rc, bad_report, _ = _run_apply(tmp_path / "apply_bad", tamper_state=True)
    # Then: valid apply advances generation id and parameters; tampered state fails closed.
    assert ok_rc == 0 and ok_report["status"] == "success", ok_report
    expected_gen1 = _expected_generation_id(gen0, _config_sha256(opt_config), 1)
    assert len(expected_gen1) == 64 and expected_gen1 == expected_gen1.lower()
    assert expected_gen1 != gen0
    next_desc = json.loads((tmp_path / "apply_ok/outputs/next-opt-state.json").read_text("utf-8"))
    assert next_desc["parameter_generation_id"] == expected_gen1
    assert ok_report["provenance"]["update_evidence"]["after"]["parameter_generation_id"] == (
        expected_gen1
    )
    assert ok_report["provenance"]["update_evidence"]["after"]["update_count"] == "1"
    assert (tmp_path / "apply_ok/outputs/next-params.tpk").read_bytes() != (
        init_dir / "outputs/params.tpk"
    ).read_bytes()
    _assert_refusal(
        bad_rc,
        bad_report,
        expected_code=2,
        expected_status="usage_or_configuration_error",
        message_fragment="optimizer_state_tensorpack bytes differ",
    )
    assert not (tmp_path / "apply_bad/outputs/next-params.tpk").exists()


def test_should_execute_train_step_and_refuse_tampered_state_when_protocol_runs(
    tmp_path: Path,
) -> None:
    # Given: initialized state and one batch beside a tampered optimizer_state descriptor.
    init_dir = _run_init_fixture(tmp_path)
    config = _small_config(with_loss=True, with_optimizer=True)

    def _run_step(work_dir: Path, *, tamper_descriptor: bool) -> tuple[int, dict[str, Any], str]:
        work_dir.mkdir()
        inputs, descriptor = _state_inputs(init_dir, work_dir)
        if tamper_descriptor:
            corrupted = {**descriptor, "parameter_generation_id": "not-a-valid-hex-digest"}
            bad_desc = _write_file(work_dir, "opt-state.json", rfc8785.dumps(cast(Any, corrupted)))
            inputs = _replace_input(inputs, "optimizer_state", bad_desc)
        inp, tgt = _step_inputs(work_dir, "", 0.25, 0.5)
        req = work_dir / "request.json"
        req.write_bytes(
            _protocol_request(
                f"step-{work_dir.name}",
                "train-step",
                configuration=config,
                inputs=[
                    *inputs,
                    {"name": "input", **_TPK, **inp},
                    {"name": "target", **_TPK, **tgt},
                ],
                expected_outputs=[
                    {"name": "output", "path": "outputs/output.tpk", **_TPK},
                    {"name": "backward_output", "path": "outputs/backward-output.tpk", **_TPK},
                    {"name": "gradient_snapshot", "path": "outputs/gradients.tpk", **_TPK},
                    *_state_outputs(),
                ],
            )
        )
        rc, rep = _run_protocol("train-step", req, work_dir / "outputs/report.json")
        return rc, rep, str(descriptor["parameter_generation_id"])

    # When: executing train-step on valid state and on a tampered generation-id descriptor.
    ok_rc, ok_report, gen0 = _run_step(tmp_path / "step_ok", tamper_descriptor=False)
    bad_rc, bad_report, _ = _run_step(tmp_path / "step_bad", tamper_descriptor=True)
    # Then: valid train-step commits exact generation id and outputs; tampered descriptor fails.
    assert ok_rc == 0 and ok_report["status"] == "success", ok_report
    expected_gen1 = _expected_generation_id(gen0, _config_sha256(config), 1)
    assert len(expected_gen1) == 64 and expected_gen1 == expected_gen1.lower()
    assert expected_gen1 != gen0
    assert ok_report["provenance"]["update_evidence"]["before"]["parameter_generation_id"] == gen0
    assert ok_report["provenance"]["update_evidence"]["after"]["parameter_generation_id"] == (
        expected_gen1
    )
    assert ok_report["provenance"]["update_evidence"]["after"]["update_count"] == "1"
    assert (tmp_path / "step_ok/outputs/output.tpk").is_file()
    assert (tmp_path / "step_ok/outputs/gradients.tpk").is_file()
    _assert_refusal(
        bad_rc,
        bad_report,
        expected_code=4,
        expected_status="io_or_format_error",
        message_fragment="invalid optimizer_state descriptor",
    )
    assert not (tmp_path / "step_bad/outputs/next-params.tpk").exists()


def test_should_execute_train_and_refuse_tampered_ledger_when_protocol_runs(tmp_path: Path) -> None:
    # Given: initialized state and two training batches beside a tampered neuron_reset_ledger.
    init_dir = _run_init_fixture(tmp_path)
    config = _small_config(with_loss=True, with_optimizer=True)

    def _run_train(work_dir: Path, *, tamper_ledger: bool) -> tuple[int, dict[str, Any], str]:
        work_dir.mkdir()
        inputs, descriptor = _state_inputs(init_dir, work_dir)
        if tamper_ledger:
            bad_ledger = _write_file(work_dir, "ledger.json", b'{"tampered":true}')
            inputs = _replace_input(inputs, "neuron_reset_ledger", bad_ledger)
        in0, tgt0 = _step_inputs(work_dir, "s0_", 0.25, 0.5)
        in1, tgt1 = _step_inputs(work_dir, "s1_", -0.25, 0.25)
        req = work_dir / "request.json"
        req.write_bytes(
            _protocol_request(
                f"train-{work_dir.name}",
                "train",
                configuration=config,
                inputs=[
                    *inputs,
                    {"name": "step_00000000_input", **_TPK, **in0},
                    {"name": "step_00000000_target", **_TPK, **tgt0},
                    {"name": "step_00000001_input", **_TPK, **in1},
                    {"name": "step_00000001_target", **_TPK, **tgt1},
                ],
                expected_outputs=_state_outputs(),
            )
        )
        rc, rep = _run_protocol("train", req, work_dir / "outputs/report.json")
        return rc, rep, str(descriptor["parameter_generation_id"])

    # When: running two-step train on valid state and on a tampered ledger bound in optimizer_state.
    ok_rc, ok_report, gen0 = _run_train(tmp_path / "train_ok", tamper_ledger=False)
    bad_rc, bad_report, _ = _run_train(tmp_path / "train_bad", tamper_ledger=True)
    # Then: valid train chains exact step generation ids through update 2; tampered ledger fails.
    assert ok_rc == 0 and ok_report["status"] == "success", ok_report
    cfg_sha = _config_sha256(config)
    gen1 = _expected_generation_id(gen0, cfg_sha, 1)
    gen2 = _expected_generation_id(gen1, cfg_sha, 2)
    assert len({gen0, gen1, gen2}) == 3
    assert all(len(val) == 64 and val == val.lower() for val in (gen0, gen1, gen2))
    steps = ok_report["provenance"]["train_steps"]
    assert len(steps) == 2
    assert steps[0]["incoming_parameter_generation_id"] == gen0
    assert steps[0]["outgoing_parameter_generation_id"] == gen1
    assert steps[1]["incoming_parameter_generation_id"] == gen1
    assert steps[1]["outgoing_parameter_generation_id"] == gen2
    assert ok_report["provenance"]["update_evidence"]["after"]["parameter_generation_id"] == gen2
    assert ok_report["provenance"]["update_evidence"]["after"]["update_count"] == "2"
    _assert_refusal(
        bad_rc,
        bad_report,
        expected_code=2,
        expected_status="usage_or_configuration_error",
        message_fragment="neuron_reset_ledger bytes differ",
    )
    assert not (tmp_path / "train_bad/outputs/next-params.tpk").exists()
